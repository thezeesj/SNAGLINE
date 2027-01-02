# Copyright 2026 SNAGLINE contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Extension point: the AlertSink protocol, plus shared sink plumbing.

Sinks consume ``FailureRisk`` and escalate it (console, webhook, Slack, a
CONTINUUM ``REQUIRES_REVIEW`` event). They must never receive raw content: the
``FailureRisk`` carries no ``metadata`` field by design (project.md §11).
"""

from __future__ import annotations

import math
import threading
import urllib.error
import urllib.request
from typing import Any, Protocol
from urllib.parse import urlsplit

from snagline.risk import (
    SEVERITY_CRITICAL,
    SEVERITY_INFO,
    SEVERITY_WARNING,
    FailureRisk,
)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse to follow a 3xx, so a redirect cannot silently drop the payload.

    urllib honours a ``301``/``302``/``303`` by re-issuing the request to the
    ``Location`` URL **as a GET with no body** (see
    ``HTTPRedirectHandler.redirect_request``), and returns the final 2xx to the
    caller. A sink that hits a redirect therefore reports a successful delivery
    while its payload travelled with the POST the server rejected, and went to a
    destination the server chose. A trailing-slash hop, an HTTP->HTTPS or proxy
    canonicalisation, or -- worst -- an auth redirect from an expired
    credential, all land here, and the last one turns a visible 401 into a
    silent misrouting (issue #389).

    Returning ``None`` makes ``http_error_30x`` give up, which falls through to
    ``HTTPDefaultErrorHandler`` and raises ``HTTPError`` for the 3xx; the sinks
    already log that fail-open. A ``307``/``308`` raises ``HTTPError`` already,
    because urllib preserves the method for those and refuses to rewrite a POST
    -- so this handler also makes the failure mode consistent across redirect
    codes instead of silent for exactly the common ones.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


# One shared opener: handlers carry no per-request state, so this is safe across
# the sink threads. Built rather than reusing the default opener so the policy
# is ours and not whatever the host process installed globally; proxies are
# still read from the environment by ``build_opener`` itself.
_opener = urllib.request.build_opener(_NoRedirect)


class AlertSink(Protocol):
    """Protocol every sink (core or third-party) must satisfy."""

    def emit(self, risk: FailureRisk) -> None:
        """Emit one risk. Must be fire-and-forget and never block ingest()."""
        ...


def describe_destination(destination: object) -> str:
    """How a rejected webhook URL or routing key is named in a setup error.

    An empty or whitespace-only string is shown as written; there is nothing
    in it to leak. Anything that is not a string is named by its type only
    (issue #1039): a destination is a credential, and a bytes URL or a
    mapping holding one must not be copied into a message that gets logged.
    """
    if isinstance(destination, str):
        return repr(destination)
    return "None" if destination is None else type(destination).__name__


def validate_min_severity(min_severity: str | None) -> None:
    """Validate an optional sink severity threshold."""
    levels = (SEVERITY_INFO, SEVERITY_WARNING, SEVERITY_CRITICAL)
    if min_severity is not None and min_severity not in levels:
        raise ValueError(
            f"invalid min_severity {min_severity!r}; must be one of {sorted(levels)}"
        )


def _finite_float(value: object) -> bool:
    """Return whether value is a finite number representable as a float.

    ``math.isfinite`` converts an ``int`` to ``float`` first, so a finite but
    huge integer such as ``10**400`` raises ``OverflowError`` instead of
    returning ``False`` (issue #900). A deadline, interval, rate or cooldown
    that no float can represent can never be joined, waited or compared
    against, so it is rejected the same way the non-finite values already
    are. Callers reject ``bool`` and non-numeric types ahead of this check.
    """
    try:
        return math.isfinite(value)  # type: ignore[arg-type]
    except OverflowError:
        return False


def validate_log_level(level: int) -> None:
    """Validate a Python logging level before configuring a sink."""
    if isinstance(level, bool) or not isinstance(level, int) or level < 0:
        raise ValueError(
            f"level must be a non-negative integer; got {type(level).__name__}"
        )


def validate_timeout(timeout: float) -> None:
    """Validate a sink POST wall-clock deadline (issue #805).

    ``bounded_post`` joins the delivery worker with this deadline. A value of 0
    or less aborts the join before anything is sent, so every alert fails as a
    ``TimeoutError`` and the fire-and-forget sink never fires, while a ``nan``
    deadline makes ``Thread.join`` raise a ``ValueError`` that the sink's
    fail-open handler swallows into a per-alert log line. Both are operator
    configuration errors and must fail loudly at construction, once, like the
    Monitor's sibling ``halt_timeout_s`` knob does.

    A ``bool`` is the last slip-through (issue #877): ``True`` is finite and
    positive, so it is stored as a 1 s deadline -- almost certainly a caller
    bug, and one that fails silently rather than loudly. ``False`` was already
    rejected as the 0 it folds to. Reject both ahead of the finite check, like
    the other numeric validators in this codebase.

    A finite integer too large for any float (issue #900) fails the same way:
    no float deadline can represent it, so ``Thread.join`` could never be
    given it as a timeout, and it belongs in the rejection rather than an
    ``OverflowError`` from the finite check itself.

    A non-numeric value (issue #914) raised a bare ``TypeError`` from
    ``math.isfinite`` instead of the ``ValueError`` every other invalid value
    gets for this knob, which configuration code handles uniformly. Reject it
    here, ahead of the finite check, with the same message.
    """
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not _finite_float(timeout)
        or timeout <= 0
    ):
        raise ValueError(
            f"timeout must be a positive finite number of seconds; got {timeout!r}. "
            "A deadline of 0 or less aborts the POST before anything is sent, so "
            "every alert fails, and a non-finite one cannot be joined against"
        )


def format_sink_repr(type_name: str, **fields: object) -> str:
    """Build a compact, secret-free ``__repr__`` for a sink (issue #463).

    Sinks previously fell back to ``object.__repr__`` and printed as an opaque
    ``<...object at 0x...>``, which is useless when an operator inspects a
    monitor's sink list. Callers pass only the salient *non-secret* config:
    destination URLs and routing keys are credentials (issues #390/#404) and
    must never reach a repr, which can end up in a log line.
    """
    body = ", ".join(f"{name}={value!r}" for name, value in fields.items())
    return f"{type_name}({body})"


def redacted_destination(url: str) -> str:
    """Return the destination URL without the parts that are the credential.

    A Slack incoming-webhook URL embeds its secret as the final path segment
    (``https://hooks.slack.com/services/T.../B.../<secret>``) and arbitrary
    webhook URLs routinely carry basic-auth credentials
    (``https://user:pass@host/``). Both are the credential itself, and a sink
    that cannot reach its destination is exactly the moment an operator goes
    looking in the logs -- so the raw URL must not reach them (issue #390).

    Only the scheme, host and port survive: enough to tell two sinks apart,
    not enough to authenticate as either.
    """
    try:
        parts = urlsplit(url)
    except ValueError:
        # An unbalanced bracket in the authority (``https://[::1``) makes
        # ``urlsplit`` itself raise, so the validity check below would never
        # run and the exception would escape through a sink's ``__repr__`` or
        # its fail-open log line -- the two callers this helper exists to keep
        # safe. Report the failure without echoing the input back.
        return "<invalid destination url>"
    if not parts.scheme or not parts.hostname:
        # Not a usable destination at all; report it without echoing it back.
        return "<invalid destination url>"
    netloc = parts.netloc
    if "@" in netloc:
        # Drop the userinfo (``user:pass@``) -- it is the credential.
        netloc = netloc.rsplit("@", 1)[1]
    return f"{parts.scheme}://{netloc}/"


def describe_failure(exc: BaseException) -> str:
    """Name a sink POST failure without repeating the exception's own text.

    ``URLError`` embeds the destination in its reason for some failures
    (``no host given: <url>``, ``unknown url type: <url>``), so a
    ``logger.exception`` call writes the credential into the log via the
    traceback -- including from inside the fail-open ``except`` block, where
    a second failure would be the last thing the operator is told (issue
    #390). The class name carries everything an operator can act on from a
    fire-and-forget sink, and an ``HTTPError``'s status code is an int, so it
    travels too.
    """
    if isinstance(exc, urllib.error.HTTPError):
        return f"HTTP {exc.code}"
    return type(exc).__name__


# ``bounded_post`` gives up on a POST at its deadline but cannot cancel it: the
# worker thread -- and the socket it holds -- lives on until the exchange
# resolves on its own. Against an endpoint that is merely slow that is fine
# (the thread drains and exits shortly after), but against one that is *dead* --
# a black hole that neither answers nor resets -- every alert spawns a worker
# that never returns, and a monitor under load would accumulate one parked
# thread (and file descriptor) per emit without bound (issue #423).
#
# Cap the number that may be parked at once. The cap is deliberately generous:
# a healthy POST finishes well inside its short timeout and frees its slot at
# once, a transient resolver hiccup parks only a handful, and only a genuinely
# dead endpoint under sustained load ever walks it up to the ceiling. When it
# is full a POST is dropped rather than queued: holding an alert behind a wall
# of dead ones helps no one, and dropping keeps the caller's ingest step fast.
_MAX_INFLIGHT_POSTS = 64
_inflight_posts = threading.BoundedSemaphore(_MAX_INFLIGHT_POSTS)

# Per-sink cap, applied to one network destination only (issue #559). The pool
# above is *process-global*, and every network sink plus the Monitor's halt
# webhook drew from it, so a single dead endpoint -- one that accepts the
# connection and never replies -- parked enough workers to fill it and every
# *other* network sink then failed with ``SinkBusyError`` against a healthy
# destination of its own. Worse, the enforcement webhook shares that pool, so a
# stalled user-configured sink could suppress the halt directive. Scoping the
# cap to one sink means a dead endpoint can only exhaust its own delivery
# budget.
#
# RESOURCE TRADEOFF (explicit, per the #559 review): the process-wide ceiling of
# #423 is no longer a hard bound. Each network sink now parks up to this many
# workers of its own, so the worst case is ``_MAX_SINK_INFLIGHT_POSTS * <number
# of network sinks>`` threads and file descriptors rather than the fixed 64. A
# monitor with the four built-in network POST paths (webhook, slack, pagerduty,
# halt) reproduces the old ceiling exactly, since this is a quarter of it; an
# operator who wires many more sinks buys isolation with that exactness. That is
# the deliberate trade, and the mitigation is the per-sink ceiling itself: no
# one destination can grow past it, so the total scales with *configured* sinks,
# which the operator controls, rather than with stalled endpoints, which they do
# not.
_MAX_SINK_INFLIGHT_POSTS = _MAX_INFLIGHT_POSTS // 4


class _PostPool(threading.BoundedSemaphore):
    """A bounded in-flight POST pool scoped to one sink (issue #559).

    A plain ``BoundedSemaphore`` would do, but the ``SinkBusyError`` message
    names the ceiling so an operator reading it can tell capacity exhaustion
    from a dead endpoint, and the stdlib keeps its own limit in a private
    attribute.
    """

    def __init__(self, limit: int = _MAX_SINK_INFLIGHT_POSTS) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"limit must be a positive integer; got {limit!r}")
        super().__init__(limit)
        self.limit = limit


def make_post_pool(limit: int | None = None) -> _PostPool:
    """Build a private in-flight POST pool for one sink or the halt webhook.

    Each network sink holds one of these rather than drawing on the
    process-global ``_inflight_posts``, so a dead destination cannot starve a
    healthy one (issue #559).

    Resource note for an operator wiring many sinks: the per-sink pools are
    additive, so the process-wide parked-thread and file-descriptor bound of
    #423 is a per-destination bound now. See ``_MAX_SINK_INFLIGHT_POSTS``.

    The default is resolved at call time so a test can shrink it by patching
    ``_MAX_SINK_INFLIGHT_POSTS``.
    """
    return _PostPool(_MAX_SINK_INFLIGHT_POSTS if limit is None else limit)


def _pool_limit(pool: threading.BoundedSemaphore) -> int:
    """The ceiling of a pool, private-attribute-safe for a plain semaphore."""
    limit = getattr(pool, "limit", None)
    return _MAX_INFLIGHT_POSTS if not isinstance(limit, int) else limit


# Cap on how many reply-body bytes a network sink will read (issue #560). The
# sinks discard the reply, so ``bounded_post`` used to be called with
# ``max_bytes=None`` and read the whole thing first -- the wall-clock deadline
# bounds *time*, not *memory*, and a fast endless or chunked stream allocates
# without bound well inside a 2 s budget. The URL is operator-supplied, so this
# is a misconfigured or hostile endpoint driving allocation in the monitor's
# own process. 64 KiB matches the halt webhook's ``_MAX_HALT_RESPONSE_BYTES``
# (monitor.py): it is orders above any ack a sane endpoint returns, and the
# body is thrown away either way, so the cap is behaviour-preserving.
_MAX_SINK_RESPONSE_BYTES = 65_536


class SinkBusyError(RuntimeError):
    """Raised when the in-flight sink-POST cap is full, so no POST was started.

    Distinct from ``TimeoutError`` -- which means a POST *ran* and overran its
    deadline -- a ``SinkBusyError`` means the POST was never attempted because
    too many earlier ones are still parked on a stalled endpoint. Callers log
    it fail-open exactly like any other delivery failure; ``describe_failure``
    names it by class, so it carries no destination URL into the log.
    """


def bounded_post(
    request: urllib.request.Request,
    timeout: float,
    max_bytes: int | None = None,
    pool: threading.BoundedSemaphore | None = None,
) -> bytes:
    """POST ``request`` and return the reply body, bounded by a wall-clock deadline.

    ``urllib.request.urlopen``'s ``timeout=`` is applied per socket operation,
    and only *after* ``socket.create_connection`` has finished name
    resolution. Two gaps follow, and both leave the caller parked far past the
    budget it asked for: name resolution is not covered at all, so a slow or
    black-holed resolver holds the call for as long as it likes; and a server
    that trickles its body one byte every interval just under the timeout
    never trips a single read timeout. Issue #395 measured a 2.0 s budget
    taking 36.2 s on exactly that trickle, on a request the sink reported as
    successful. The network sinks are dispatched from the ingest path, so the
    stall is the host agent's step while the monitor believes its sink is
    fire-and-forget.

    Bound the whole exchange instead: run it on a short-lived daemon thread
    and give up when the deadline passes. An abandoned in-flight request is
    precisely the failure mode a fire-and-forget sink is built for, and a
    daemon thread dies with the process rather than joining it at shutdown.
    Bounding name resolution in pure stdlib would mean reimplementing the HTTP
    exchange by hand, which is far more new code to get wrong.

    Redirects are refused rather than followed, for the same reason: a followed
    3xx is reported as a 2xx delivery whose payload never arrived (see
    ``_NoRedirect``). For the halt webhook this is sharper still -- the reply
    is parsed into an enforcement directive, so a followed redirect would let
    the decision come from a server the operator never configured (issue #416).

    ``max_bytes`` caps the read, so a malicious or broken endpoint cannot make
    the exchange unbounded by streaming an endless body. The sinks pass
    ``_MAX_SINK_RESPONSE_BYTES`` because they discard the reply anyway; the
    halt webhook passes its own response cap.

    ``pool`` bounds how many POSTs may be parked at once (issue #423). It
    defaults to the process-global pool, but a network sink passes its own so a
    dead destination cannot exhaust a budget every other sink shares (issue
    #559).

    Raises whatever the exchange raised once that is known, or ``TimeoutError``
    if the deadline passed first. Raises ``SinkBusyError`` without starting the
    POST at all when too many earlier ones are still parked (see
    ``_MAX_INFLIGHT_POSTS``). Callers catch and log.
    """
    if pool is None:
        pool = _inflight_posts
    if not pool.acquire(blocking=False):
        # Every slot is occupied by a POST still parked on a stalled endpoint.
        # Refuse this one now rather than adding another abandoned thread; the
        # caller logs it fail-open and its ingest step stays fast.
        raise SinkBusyError(
            f"snagline sink POST pool is full ({_pool_limit(pool)} in flight); "
            "dropping this delivery (fail-open)"
        )
    # Bind the pool we acquired from so the worker releases *that* object, not
    # whatever it was drawn from: an abandoned worker can outlive any
    # reassignment of the global, and a release aimed at a different semaphore
    # than the acquire would corrupt both counts.
    acquired = pool
    outcome: dict[str, Any] = {}

    def _post() -> None:
        try:
            with _opener.open(request, timeout=timeout) as resp:
                outcome["body"] = (
                    resp.read(max_bytes) if max_bytes is not None else resp.read()
                )
        except Exception as exc:  # reported to the caller below
            outcome["error"] = exc
        finally:
            # Free the slot the moment this worker is done -- whether it
            # succeeded, failed, or was abandoned by a timed-out caller long
            # ago. Releasing here (not in the caller) is what bounds the parked
            # threads to the cap: an abandoned worker keeps its slot until it
            # actually finishes, so the ceiling counts live threads, not calls.
            acquired.release()

    # A recognisable name so a parked sink thread is identifiable in a
    # py-spy snapshot of a stuck agent, which is how this gets found.
    worker = threading.Thread(target=_post, daemon=True, name="snagline-sink-post")
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        raise TimeoutError(
            f"snagline sink POST did not finish within {timeout}s; abandoning it"
        )
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("body", b"")
