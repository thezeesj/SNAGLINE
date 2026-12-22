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

"""Batched, optionally rate-limited sink dispatch (ATTACH_ANY_SYSTEM P1 item 5).

A network sink (webhook/Slack/PagerDuty) can be slow or rate-limited. Emitting
every risk synchronously inside ``ingest()`` couples detector throughput to
the sink's latency. ``BatchingSink`` decouples them: ``emit`` just enqueues
(cheap, non-blocking), and a background thread flushes the queue on an interval
or once it reaches ``max_batch``. An optional ``max_per_second`` rate limit
paces the actual deliveries so a burst of risk does not trip the destination's
rate limiter.

``max_batch`` is what bounds the queue between interval ticks, so reaching it
wakes the flusher immediately rather than delivering on the caller's thread --
``emit`` stays non-blocking even when the wrapped sink is slow.

Fail-open: a delivery error is swallowed (never blocks ingest or the queue).
``close()`` drains the queue before returning, so a clean shutdown inside one
``flush_interval`` of a detection still delivers the alert. Once shutdown starts,
``emit`` raises ``RuntimeError`` rather than accepting work it cannot guarantee to deliver.
"""

from __future__ import annotations

import collections
import contextlib
import logging
import math
import threading
import time

from snagline.risk import FailureRisk
from snagline.sinks.base import AlertSink, _finite_float, format_sink_repr

logger = logging.getLogger("snagline")


def _delivery_gap(max_per_second: float | None) -> float:
    """Convert a validated rate into a delay the delivery thread can use."""
    if max_per_second is None:
        return 0.0
    gap = 1.0 / max_per_second
    # Even a finite reciprocal can overflow the platform's timeout range.
    if not math.isfinite(gap) or gap > threading.TIMEOUT_MAX:
        raise ValueError("max_per_second is too small for a supported delivery gap")
    return gap


class BatchingSink:
    """Buffer ``FailureRisk`` emits and flush them on a background thread."""

    def __init__(
        self,
        sink: AlertSink,
        max_batch: int = 100,
        flush_interval: float = 5.0,
        max_per_second: float | None = None,
    ) -> None:
        # The wrapper exists to deliver alerts through the wrapped sink; with
        # none, emit() can only queue risks whose flush thread then dies on
        # None.emit inside its fail-open suppress, so every alert is silently
        # dropped forever with no error at the call site. A missing wrapped
        # sink is a setup-time configuration error of the same kind #805 fixed
        # for timeouts, so it fails loudly once here, ahead of all other
        # setup (issue #916); any real AlertSink keeps working exactly as
        # today, and runtime fail-open for genuine emit-time errors is
        # unchanged.
        if sink is None:
            raise ValueError(
                "sink is required: BatchingSink needs an AlertSink to batch "
                "deliveries to; got None"
            )
        if not callable(getattr(sink, "emit", None)):
            raise ValueError(
                f"sink must provide a callable emit method; got {type(sink).__name__}"
            )
        self._sink = sink
        # ``max_batch`` bounds the queue between interval ticks. A ``bool`` or
        # fractional value is not a valid request: ``True`` folds to a batch
        # size of 1 (one delivery per tick -- the batching the caller asked
        # for is silently gone) and ``2.5`` can never be reached by a queue
        # length (``len()`` is an ``int``), so the threshold would only fire
        # on the interval and the bound the caller asked for is silently
        # gone too. Every other integer knob in the detectors and sinks
        # (``LoopDetector``, ``ErrorCascadeDetector``, ...) rejects these
        # explicitly, so reject them rather than storing them (issue #915).
        # ``max_batch=0`` or negative used to be clamped to 1, which silently
        # turns batching off; like ``flush_interval <= 0`` and
        # ``max_per_second <= 0`` it is a caller bug, so reject it too
        # (issue #1107).
        if isinstance(max_batch, bool) or not isinstance(max_batch, int):
            raise ValueError(f"max_batch must be an integer; got {max_batch!r}")
        if max_batch < 1:
            raise ValueError(f"max_batch must be >= 1; got {max_batch!r}")
        self._max_batch = max_batch
        if (
            isinstance(flush_interval, bool)
            or not isinstance(flush_interval, (int, float))
            or not _finite_float(flush_interval)
            or flush_interval <= 0.0
        ):
            # A non-positive interval makes _wake.wait return immediately, so
            # the flusher busy-spins on an empty queue (~780k passes/sec, a
            # full core, for the life of the process) while still delivering
            # alerts -- nothing else looks wrong (issue #358). Reject it here
            # rather than clamping: unlike max_batch there is no size that
            # still paces, and the join in close() uses this same value as its
            # timeout, so a negative one also starves the shutdown drain.
            #
            # A non-finite interval is worse in both directions (issue #432):
            # inf means _wake.wait never returns on the timer, so alerts sit in
            # the queue until max_batch fills or close() drains them, and that
            # same inf reaches thread.join as its timeout and raises
            # OverflowError, so a clean shutdown dies too; nan busy-spins like
            # the non-positive case and then makes close() raise ValueError.
            # Neither paces anything, so they join the same rejection.
            #
            # ``bool`` is an ``int`` subclass, so ``True`` passes both checks
            # above and is stored as a 1 s interval (issue #875) -- almost
            # certainly a caller bug, and one that fails silently rather than
            # loudly, so it joins this rejection ahead of the finite check;
            # ``False`` was already rejected as the 0 it folds to.
            raise ValueError(
                f"flush_interval must be a finite positive number; "
                f"got {flush_interval!r}"
            )
        self._flush_interval = flush_interval
        if max_per_second is not None and (
            isinstance(max_per_second, bool)
            or not isinstance(max_per_second, (int, float))
            or not _finite_float(max_per_second)
            or max_per_second <= 0.0
        ):
            # A negative rate inverts the gate below (``wait`` is always
            # negative, so delivery is never paced), NaN makes every
            # comparison False with the same effect, and 0.0 makes the
            # truthiness of ``max_per_second`` itself fold to "no limit",
            # silently discarding the throttle the caller asked for
            # (issue #771). None is the one form of "unpaced" this sink
            # supports, so anything else must be a real finite rate; reject
            # rather than clamp -- a rate has no meaningful floor here. A
            # ``bool`` rate is the same caller bug as a ``bool`` interval
            # (issue #875): ``True`` passes both checks and paces at exactly
            # one per second, so it is rejected ahead of them instead;
            # ``False`` already failed the positive check as 0.0.
            raise ValueError(
                f"max_per_second must be a finite positive number or None; "
                f"got {max_per_second!r}"
            )
        self._min_gap = _delivery_gap(max_per_second)
        self._queue: collections.deque[FailureRisk] = collections.deque()
        self._lock = threading.Lock()
        # Delivery pacing is shared across every batch and flush path. Keep it
        # separate from the queue lock so sleeping or calling the wrapped sink
        # never blocks ``emit``.
        self._delivery_lock = threading.Lock()
        self._last_delivery: float | None = None
        self._stop = threading.Event()
        # Set when the queue reaches ``max_batch`` (or on close) so the flusher
        # can wake early instead of sitting out the rest of the interval.
        self._wake = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def __repr__(self) -> str:
        """Repr without the inner sink's credentials (issue #463)."""
        return format_sink_repr(
            "BatchingSink",
            inner=self._sink,
            max_batch=self._max_batch,
            flush_interval=self._flush_interval,
        )

    def emit(self, risk: FailureRisk) -> None:
        # Non-blocking enqueue; the background thread does the actual delivery.
        with self._lock:
            if self._stop.is_set():
                raise RuntimeError("BatchingSink is closed")
            self._queue.append(risk)
            full = len(self._queue) >= self._max_batch
        if full:
            # Threshold reached. Wake the flusher rather than delivering here:
            # ``emit`` runs on the caller's thread (inside ``ingest``) and must
            # stay non-blocking even when the wrapped sink is slow.
            self._wake.set()

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                # Whichever comes first: the interval elapsing or a full batch.
                self._wake.wait(self._flush_interval)
                self._wake.clear()
                if self._stop.is_set():
                    break
                self._flush()
        finally:
            # Drain anything enqueued before the stop so a clean shutdown does
            # not silently lose alerts.
            self._flush()

    def _flush(self) -> None:
        with self._lock:
            if not self._queue:
                return
            batch = list(self._queue)
            self._queue.clear()
        self._deliver(batch)

    def _deliver(self, batch: list[FailureRisk]) -> None:
        with self._delivery_lock:
            for risk in batch:
                if self._min_gap:
                    now = time.monotonic()
                    if self._last_delivery is not None:
                        wait = self._min_gap - (now - self._last_delivery)
                        if wait > 0:
                            time.sleep(wait)
                    # Record the actual delivery start, including failed
                    # attempts, so failures cannot create an unpaced burst.
                    self._last_delivery = time.monotonic()
                with contextlib.suppress(Exception):
                    # Fail-open: a delivery failure must not poison the queue.
                    self._sink.emit(risk)

    def flush_now(self) -> None:
        """Force an immediate flush (used at shutdown and in tests)."""
        self._flush()

    def close(self) -> None:
        """Stop the flusher and deliver whatever is still queued."""
        with self._lock:
            self._stop.set()
        self._wake.set()  # unblock the interval wait so the drain happens now
        self._thread.join(timeout=self._flush_interval + 1.0)
        if not self._thread.is_alive():
            # The flusher drained and exited. ``_flush`` is a no-op on an empty queue.
            self._flush()
            return
        # The flusher is still inside ``_deliver`` -- the wrapped sink is hung
        # (a network sink whose ``urlopen`` never returns, e.g. an unresolvable
        # host against a black-holed resolver; ``emit``'s timeout does not
        # bound DNS). It already cleared the queue, but alerts kept arriving,
        # so the fallback flush has real work. Wait once more for a
        # slow-but-progressing delivery instead of hanging forever, and make an
        # undelivered shutdown observable rather than silent (issue #393).
        #
        # The acquire is a readiness probe -- "the flusher is no longer inside
        # _deliver" -- and must be released *before* the flush. ``_flush`` ->
        # ``_deliver`` re-acquires this lock, and ``Lock`` is not reentrant, so
        # holding it across the call makes that re-acquire block forever with
        # no timeout covering it: shutdown hangs on exactly the path this
        # method exists to bound. ``_flush``'s snapshot-and-clear under the
        # queue lock keeps the two flush paths from double-delivering.
        if self._delivery_lock.acquire(timeout=self._flush_interval + 1.0):
            self._delivery_lock.release()
            self._flush()
        else:
            logger.warning(
                "snagline BatchingSink: shutdown timed out after %.1fs with "
                "%d alert(s) undelivered; the wrapped sink did not return",
                self._flush_interval + 1.0,
                len(self._queue),
            )
