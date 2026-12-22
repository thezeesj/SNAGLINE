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

"""ML ensemble detector (next phase, step 3).

An orchestrator that combines the signals of several base detectors into a
single, stronger failure risk.

The default combiner is a transparent, dependency-free *noisy-OR* over the
base detectors' scores (``1 - prod(1 - score_i)``), which boosts confidence
when multiple independent detectors agree. A real ML model can be slotted in
via the ``model`` argument: a callable ``(List[float]) -> float`` that maps
the per-detector scores to a combined score. Installing the ``ml`` extra and
passing a callable that wraps a fitted scikit-learn pipeline through ``model``
is the intended upgrade path (the pipeline object itself is not callable, so
it is rejected at construction); scikit-learn is never imported here, so the
zero-dep default holds.

When ``Config.ml_ensemble_enabled`` is set, ``Monitor.default()`` wraps the
base detectors in a single ``MLOrchestrator`` instead of exposing them
individually, so there is no double counting.

Fail-open isolation is this class's own responsibility. ``Monitor.ingest``
guards every detector slot individually, but wrapping the base detectors
collapses them into one slot, so the Monitor's guard has nothing left to
isolate: without the per-base guards below, one raising detector would block
all the others and the Monitor would swallow the evidence. Every delegation
loop here therefore logs the fault once and moves on to the next detector.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from typing import Any

from snagline.config import Config
from snagline.detectors.base import has_sync_callable_method, has_valid_timestamp
from snagline.events import StepEvent
from snagline.risk import FailureRisk

logger = logging.getLogger("snagline")


class MLOrchestrator:
    name = "ml_ensemble"

    def __init__(
        self,
        detectors: Sequence[Any],
        config: Config | None = None,
        model: Callable[[list[float]], float] | None = None,
    ) -> None:
        # A bare string is a caller bug: list("xy") would store one character
        # per component and every observe() would fail inside the fail-open
        # isolation, leaving the ensemble permanently silent (issue #950).
        # Reject it at construction naming the parameter.
        if isinstance(detectors, (str, bytes)):
            raise ValueError(
                "detectors must be a list or tuple of detector instances, "
                f"not a single {type(detectors).__name__}"
            )
        # A non-callable model (a path string, say) used to be stored raw and
        # then raise from _combine on every event, which the per-slot fail-open
        # swallowed once: the whole ensemble was silently dead (issue #1007).
        if model is not None and not callable(model):
            raise ValueError("model must be callable or None")
        self._base = list(detectors)
        for index, detector in enumerate(self._base):
            if not has_sync_callable_method(detector, "observe"):
                raise ValueError(
                    f"detectors[{index}] must provide a synchronous callable observe method"
                )
        self._cfg = config or Config()
        self._model = model
        # A faulty base detector must not spam the logs on every step; mirror
        # Monitor._log_fault_once and report each distinct fault exactly once.
        self._fault_logged: set[str] = set()

    @staticmethod
    def _base_name(det: Any) -> str:
        return str(getattr(det, "name", type(det).__name__))

    def _log_fault_once(self, det: Any, phase: str) -> None:
        key = f"{self._base_name(det)}:{phase}"
        if key in self._fault_logged:
            return
        self._fault_logged.add(key)
        logger.warning(
            "snagline: ml_ensemble base detector %s %s raised; ignoring (fail-open)",
            self._base_name(det),
            phase,
        )

    def observe(self, event: StepEvent) -> FailureRisk | None:
        if not has_valid_timestamp(event, self.name):
            return None
        scores: list[float] = []
        for det in self._base:
            try:
                risk = det.observe(event)
            except Exception:
                self._log_fault_once(det, "observe")
                continue
            if risk is not None and 0.0 < risk.score <= 1.0:
                scores.append(risk.score)
        if not scores:
            return None
        combined = self._combine(scores)
        # The injected combiner faulted: no risk, not a fake critical.
        if combined is None:
            return None
        if combined < self._cfg.ml_ensemble_score_threshold:
            return None
        return FailureRisk(
            event.episode_id,
            event.step_id,
            min(1.0, combined),
            "ml_ensemble",
            "ensemble of detector signals",
            event.timestamp,
        )

    def _combine(self, scores: list[float]) -> float | None:
        """The combined score, or None when the injected model faulted.

        A fitted pipeline returns NaN for an all-NaN or unseen-category row,
        and ``min(1.0, nan)`` keeps 1.0, so a non-finite score used to become a
        critical alert out of a base score of 0.1 (issue #1007).
        """
        if self._model is not None:
            try:
                combined = self._model(scores)
            except Exception:
                self._log_fault_once(self, "model")
                return None
            # A score is a number. float() would read True as 1.0 (a critical
            # risk) and "0.9" as 0.9; numpy.bool_ is not a bool subclass, so it
            # is recognised by its type name rather than by importing numpy.
            if isinstance(combined, (bool, str, bytes, bytearray)) or type(
                combined
            ).__name__ in ("bool_", "bool"):
                self._log_fault_once(self, "model")
                return None
            try:
                value = float(combined)
            except (TypeError, ValueError, OverflowError):
                # OverflowError: an int too large for a float
                self._log_fault_once(self, "model")
                return None
            if not math.isfinite(value):
                self._log_fault_once(self, "model")
                return None
            return value
        return self._noisy_or(scores)

    @staticmethod
    def _noisy_or(scores: list[float]) -> float:
        p_no_failure = 1.0
        for s in scores:
            p_no_failure *= 1.0 - s
        return 1.0 - p_no_failure

    def reset(self, episode_id: str) -> None:
        for det in self._base:
            reset = getattr(det, "reset", None)
            if not callable(reset):
                continue
            try:
                reset(episode_id)
            except Exception:
                # A leaked reset strands that episode's state forever and
                # defeats the retention cap (issue #184); it must never also
                # strand every sibling's state.
                self._log_fault_once(det, "reset")

    def finalize(self, episode_id: str) -> FailureRisk | None:
        # Passthrough for EpisodeFinalizer bases (issue #86): Monitor.end_episode
        # only sees top-level detectors, so an orchestrated completion check
        # would otherwise never be consulted. First non-None verdict wins; a
        # finished episode yields at most one end-of-run judgment.
        for det in self._base:
            finalize = getattr(det, "finalize", None)
            if callable(finalize):
                try:
                    risk = finalize(episode_id)
                except Exception:
                    self._log_fault_once(det, "finalize")
                    continue
                if risk is not None:
                    return risk
        return None

    def dump_state(self) -> dict[str, Any] | None:
        # Delegate so snapshot()/restore() reach through the wrapper (issue #91).
        merged: dict[str, Any] = {}
        for det in self._base:
            dump = getattr(det, "dump_state", None)
            if not callable(dump):
                continue
            try:
                state = dump()
            except Exception:
                # Losing one base detector's state is recoverable (it restarts
                # cold); losing the whole snapshot is not.
                self._log_fault_once(det, "dump_state")
                continue
            if state is not None:
                merged[self._base_name(det)] = state
        return merged or None

    def load_state(self, state: dict[str, Any]) -> None:
        for det in self._base:
            load = getattr(det, "load_state", None)
            if not callable(load):
                continue
            sub = state.get(self._base_name(det))
            if sub is not None:
                try:
                    load(sub)
                except Exception:
                    # Skipping one entry leaves that detector cold rather than
                    # leaving every later sibling silently unrestored.
                    self._log_fault_once(det, "load_state")
