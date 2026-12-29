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

"""Canonical event schema for SNAGLINE.

This is the only wire format detectors and sinks ever see. Framework-specific
adapters translate their host runtime's events into ``StepEvent`` instances and
pass them to ``Monitor.ingest``. No core code imports a framework.

Design constraints honored here (see project.md §1):
  * Zero third-party dependencies (stdlib only).
  * No raw content retention: detectors reason on hashes, timings, counts,
    and booleans. ``action_signature`` is a one-way SHA-256 digest.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any


def _validate_episode_id(episode_id: object) -> None:
    if not isinstance(episode_id, str) or not episode_id.strip():
        raise ValueError("episode_id must be a non-empty string")


def _validate_clock(clock: object) -> None:
    if clock is not None and not callable(clock):
        raise ValueError(f"clock must be callable or None, got {clock!r}")


@dataclass(frozen=True, slots=True)
class StepEvent:
    """A single observed step in an agent's execution stream.

    Only five fields are load-bearing for tier-1 detection: ``step_id``,
    ``episode_id``, ``timestamp``, ``action_signature``, and ``error``.
    Everything else is optional and improves detector quality but nothing in
    core requires it. ``metadata`` is explicitly NEVER read by detectors and
    must not be forwarded by sinks (see project.md §11).

    ``side_effect`` (issue #88) marks a step whose action is known to be
    non-idempotent (a payment, a send, a deploy). It is a plain boolean the
    host sets deliberately: adapters only forward it and never derive it,
    because guessing wrong either hides duplicate charges or flags harmless
    reads. Detectors may read this boolean (it is a flag, not content).

    Instances are hashable by their immutable fields. ``metadata`` is mutable
    and therefore excluded from the hash, though it still takes part in
    equality (issue #1064).
    """

    step_id: str
    episode_id: str
    # Monotonic, process-local seconds from :func:`step_clock` -- the default
    # and what every auto-instrumented adapter stamps (issue #155:
    # ``time.time`` ticks at ~15.6 ms on Windows and quantizes sub-tick
    # intervals away). The time-axis detectors consume this as a *delta*,
    # which is only meaningful inside one clock domain (issue #532).
    #
    # Not universal: the CONTINUUM adapter deliberately stamps unix epoch,
    # because it pairs a claim's observed time with its terminal record to
    # compute a real claim-to-terminal duration, and that pairing is only
    # meaningful in one shared domain (ledger times on both sides). Mixing
    # that with a perf_counter is exactly the mismatch
    # :func:`snagline.monitor.Monitor` re-anchors around. Hosts that replay a
    # timeline across processes should rebase onto one clock rather than
    # interleaving domains.
    timestamp: float
    action_type: (
        str  # "tool_call" | "message" | "plan_step" | "observation" | adapter-defined
    )
    action_signature: str  # normalized hash -- see make_signature()

    tool_name: str | None = None
    latency_ms: float | None = None
    error: bool = False
    error_type: str | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    # Mutable and never read by detectors, so it is excluded from the hash:
    # hashing the dict made every instance unhashable (issue #1064), and a
    # metadata mutation would otherwise invalidate any set the event sits in.
    # Equality still compares metadata, so two events that differ only there
    # are unequal -- they just share a hash.
    metadata: dict = field(
        default_factory=dict, hash=False
    )  # adapter-specific; detectors never read this
    side_effect: bool = False  # host-declared non-idempotent action (issue #88)
    intent: str | None = (
        None  # host-declared task/intent or high-level purpose (issue #603)
    )

    def __post_init__(self) -> None:
        if not isinstance(self.step_id, str) or not self.step_id.strip():
            raise ValueError("step_id must be a non-empty string")
        _validate_episode_id(self.episode_id)
        for label, value in (
            ("tool_name", self.tool_name),
            ("error_type", self.error_type),
            ("intent", self.intent),
        ):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(
                    f"{label} must be a non-empty, non-whitespace string or None; "
                    f"got {type(value).__name__}"
                )
        # Numeric and container fields are typed here, not at first use: a
        # wrong-typed value otherwise survives construction and either raises
        # ``TypeError`` deep inside a detector or is folded into the detection
        # math -- ``BaselineProfile.add_event`` sums a string ``latency_ms``
        # without complaint (issue #1063). ``timestamp`` is deliberately left
        # to the ingest-time checks: non-strict ingestion documents tolerating
        # an unusable timestamp without consuming detector state (issue #887).
        # Only the type name travels in the message; a wrong-typed value can
        # be an arbitrary object whose ``repr`` may be huge or carry a
        # credential.
        if self.latency_ms is not None and (
            isinstance(self.latency_ms, bool)
            or not isinstance(self.latency_ms, (int, float))
        ):
            raise ValueError(
                "latency_ms must be a number or None; "
                f"got {type(self.latency_ms).__name__}"
            )
        for label, count in (
            ("tokens_in", self.tokens_in),
            ("tokens_out", self.tokens_out),
        ):
            if count is None:
                continue
            if isinstance(count, bool) or not isinstance(count, int):
                raise ValueError(
                    f"{label} must be an integer or None; got {type(count).__name__}"
                )
        if not isinstance(self.metadata, dict):
            raise ValueError(
                f"metadata must be a dict; got {type(self.metadata).__name__}"
            )
        for label, flag in (("error", self.error), ("side_effect", self.side_effect)):
            if not isinstance(flag, bool):
                raise ValueError(
                    f"{label} must be a boolean; got {type(flag).__name__}"
                )


@dataclass(frozen=True, slots=True)
class EpisodeMeta:
    """Lightweight descriptor for a run/episode, not used in detection math."""

    episode_id: str
    agent_name: str | None = None
    started_at: float | None = None
    tags: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Same contract as StepEvent (issue #1190): messages carry the type name
        # of a wrong-typed value, never the value itself.
        _validate_episode_id(self.episode_id)
        if self.agent_name is not None and (
            not isinstance(self.agent_name, str) or not self.agent_name.strip()
        ):
            raise ValueError("agent_name must be a non-empty string or None")
        if self.started_at is not None:
            if isinstance(self.started_at, bool) or not isinstance(
                self.started_at, (int, float)
            ):
                raise ValueError(
                    "started_at must be a number or None; "
                    f"got {type(self.started_at).__name__}"
                )
            try:
                usable = math.isfinite(self.started_at) and self.started_at >= 0
            except OverflowError:  # an integer outside float range
                usable = False
            if not usable:
                raise ValueError("started_at must be finite and non-negative")
        if not isinstance(self.tags, dict):
            raise ValueError(f"tags must be a dict; got {type(self.tags).__name__}")


def _freeze_sig_part(part: str | bytes | bytearray | None) -> str | bytes | None:
    """Convert mutable bytearray parts to immutable bytes for lru_cache keying."""
    if isinstance(part, bytearray):
        return bytes(part)
    return part


def _encode_sig_part(part: str | bytes | None) -> str | list[str]:
    """Encode a signature part for canonical JSON serialization."""
    if isinstance(part, bytes):
        return ["bytes", part.hex()]
    return part if part is not None else ""


def make_signature(
    action_type: str | bytes | bytearray,
    tool_name: str | bytes | bytearray | None,
    *stable_parts: str | bytes | bytearray,
) -> str:
    """Build a loop-detectable, one-way signature for an action.

    Rules for adapter authors:
      * Include the logical action (tool name, target element, endpoint) --
        the things that make two actions "the same attempt."
      * EXCLUDE volatile fields: timestamps, request/session ids, nonces,
        retry counters. Including these defeats loop detection by making
        every retry look unique.
      * Hashing already-sensitive values is fine (SHA-256 is one-way), but
        prefer hashing only the minimum needed to detect repetition, not the
        full payload, to keep signatures meaningful.

    The parts are serialized as a canonical JSON array before hashing. JSON
    array encoding is unambiguous (``["a", "b||c"]`` can never be confused
    with ``["a||b", "c"]``), and the full 64-character SHA-256 digest is
    returned -- truncating to 16 hex chars invited collisions between
    distinct actions (issue #15).

    The function is memoized (issue #313): real traffic repeats a small
    palette of signatures heavily -- the same few tools over a long episode --
    so the JSON+SHA-256 work is skipped on repeats. The cache is keyed on the
    argument tuple and bounded, so the output is unchanged (a pure function of
    its inputs) and memory cannot grow without limit on a hostile stream. A
    cache miss still pays the full canonical-JSON cost, so a cold or
    high-cardinality stream sees the original ~1.2 us/step and no
    compatibility break: the wire format is untouched.
    """
    return _make_signature(
        _freeze_sig_part(action_type),
        _freeze_sig_part(tool_name),
        *(_freeze_sig_part(p) for p in stable_parts),
    )


@lru_cache(maxsize=1024)
def _make_signature(
    action_type: str | bytes | None,
    tool_name: str | bytes | None,
    *stable_parts: str | bytes | None,
) -> str:
    import json

    parts = [
        _encode_sig_part(action_type),
        _encode_sig_part(tool_name),
        *(_encode_sig_part(p) for p in stable_parts),
    ]
    raw = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _clear_signature_cache() -> None:
    """Drop every memoized signature (test hook; not part of the public API)."""
    _make_signature.cache_clear()


# Keys that identify one object instance or run, never the logical action.
# langchain-core 1.9 puts a fresh ``id`` on every message and includes it in
# the message repr, so hashing ``str(messages)`` gave every repeated prompt a
# unique signature and defeated loop detection (issue #853). They are only
# stripped from framework envelopes; user tool arguments keep every key, so
# business identifiers like ``id="record-0"`` stay part of the signature
# (issue #1003).
_VOLATILE_SIGNATURE_KEYS = frozenset({"id", "run_id", "runId"})

# Keys that mark a mapping as a framework message/run envelope rather than a
# user tool-argument mapping. With ``preserve_keys=True`` (tool arguments),
# business ids must survive, but a nested envelope's generated ids still
# change nothing about the logical action, so envelope-shaped mappings keep
# the volatile-key stripping even then (issue #1003 review).
#
# The test is structural on purpose. Neither a generic key such as ``type`` nor
# a role-like value such as ``type="human"`` is framework evidence: a record
# lookup may take ``{"id": "record-0", "type": "human"}`` as ordinary
# business data, and treating that as an envelope collapsed every record into
# one signature (issue #1003 review follow-ups). Only keys that a framework
# message dump always carries count.
_ENVELOPE_STRUCTURE_KEYS = frozenset(
    {
        "additional_kwargs",
        "response_metadata",
        "usage_metadata",
        "tool_call_id",
        "tool_calls",
        "kwargs",
        "generations",
        "llm_output",
    }
)


def _is_framework_envelope(value: dict) -> bool:
    return bool(_VOLATILE_SIGNATURE_KEYS & value.keys()) and bool(
        _ENVELOPE_STRUCTURE_KEYS & value.keys()
    )


def _stable_signature_value(value: Any, *, preserve_keys: bool = False) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        strip_volatile = not preserve_keys or _is_framework_envelope(value)
        return {
            str(key): _stable_signature_value(value[key], preserve_keys=preserve_keys)
            for key in sorted(value, key=str)
            if not strip_volatile or key not in _VOLATILE_SIGNATURE_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [
            _stable_signature_value(item, preserve_keys=preserve_keys) for item in value
        ]
    if isinstance(value, (set, frozenset)):
        return sorted(
            (
                _stable_signature_value(item, preserve_keys=preserve_keys)
                for item in value
            ),
            key=repr,
        )
    # Message-like objects (duck-typed, no framework import): keep only the
    # semantic role and content, never the object's repr, which may carry a
    # volatile per-instance id.
    content = getattr(value, "content", None)
    message_type = getattr(value, "type", None)
    if content is not None and isinstance(message_type, str):
        stable: dict[str, Any] = {
            "type": message_type,
            "content": _stable_signature_value(content, preserve_keys=preserve_keys),
        }
        name = getattr(value, "name", None)
        if name:
            stable["name"] = name
        tool_calls = getattr(value, "tool_calls", None)
        if tool_calls:
            stable["tool_calls"] = _stable_signature_value(
                tool_calls, preserve_keys=preserve_keys
            )
        return stable
    return str(value)


def stable_signature_text(value: Any, *, preserve_keys: bool = False) -> str:
    """Serialize ``value`` for ``make_signature`` without volatile ids.

    Converts nested messages, content blocks, and mappings to a canonical
    JSON string with instance/run identifiers removed and keys sorted, so
    two logically identical calls produce identical text (issue #853).
    Plain strings pass through the same normalization as nested content.

    Pass ``preserve_keys=True`` for user tool arguments: their keys are
    business data, not framework metadata, so ``{"id": "record-0"}`` and
    ``{"id": "record-1"}`` must keep distinct signatures (issue #1003).
    """
    return json.dumps(
        _stable_signature_value(value, preserve_keys=preserve_keys),
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )


def sanitize_optional_string(value: Any) -> str | None:
    """Return a valid optional string value, or ``None`` for anything else.

    Adapter boundaries use this so host-supplied telemetry cannot raise out of
    monitoring while ``StepEvent`` itself stays strict (issue #1189).
    """
    return value if isinstance(value, str) and value.strip() else None


def sanitize_optional_int(value: Any) -> int | None:
    """Return a valid optional integer value, or ``None`` for anything else.

    The counterpart of :func:`sanitize_optional_string` for provider-reported
    counts such as token usage (issue #1230). A bool is not a count.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def step_clock() -> float:
    """The canonical clock for ``StepEvent.timestamp`` (issue #532).

    The default for live instrumentation: read the timestamp field from this
    helper rather than ``time.time()``, so a host's own events stay in the
    same clock domain as the shipped adapters. ``time.time`` is wall-clock
    epoch (~1.79e9) while this is monotonic and process-local (~1e3-1e5), so
    mixing the two makes a single mixed-adapter step report a
    ~1.79-billion-second gap and latches a fabricated, unrecoverable
    ``wall_clock_budget`` breach plus a bogus ``idle_gap``.

    An adapter that derives times from an external record (the CONTINUUM
    ledger, a replayed file) may legitimately stamp its own domain instead;
    that is a real measurement rather than a host clock read. The monitor
    re-anchors rather than scoring a span past ``_IMPLAUSIBLE_STEP_SECONDS``,
    so such a mix degrades to a dropped interval instead of a false alarm.

    Monotonic (not epoch) because the detectors consume *deltas*, never
    absolute times, and monotonic time cannot jump backwards under NTP or a
    clock adjustment (issue #155).
    """
    return time.perf_counter()
