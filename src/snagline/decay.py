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

"""Risk score decay and half-life smoothing."""

from __future__ import annotations

import math
from collections.abc import Mapping


def _is_finite(value: int | float) -> bool:
    """Return whether ``value`` is finite and representable as a float.

    ``math.isfinite`` converts an ``int`` to ``float`` first, so a huge int
    such as ``10**400`` raises ``OverflowError`` instead of returning ``False``
    (issue #900). A value no float can represent can never be decayed, so it is
    rejected the same way a non-finite float is.
    """
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


class ScoreDecay:
    @staticmethod
    def _validate_half_life(half_life_seconds: float) -> None:
        if (
            isinstance(half_life_seconds, bool)
            or not isinstance(half_life_seconds, (int, float))
            or not _is_finite(half_life_seconds)
            or half_life_seconds <= 0.0
        ):
            # NaN and Inf compare False in every ordering check, so they would
            # otherwise pass the positive test and poison every downstream
            # score; a bool subclasses int and becomes a 1-second half-life.
            # A finite int too large for a float (issue #900) is rejected here
            # rather than leaking OverflowError from the decay math.
            raise ValueError("half_life_seconds must be a finite positive number")

    def __init__(self, half_life_seconds: float = 300.0) -> None:
        self._validate_half_life(half_life_seconds)
        self.half_life = half_life_seconds

    def _validate_elapsed(self, elapsed_seconds: float) -> None:
        if (
            isinstance(elapsed_seconds, bool)
            or not isinstance(elapsed_seconds, (int, float))
            or not _is_finite(elapsed_seconds)
            or elapsed_seconds < 0.0
        ):
            # NaN skips the negative check (comparisons with NaN are False)
            # and propagates into the returned score; Inf would collapse the
            # score to 0 or, through a nan half-life, to nan.
            raise ValueError("elapsed_seconds must be a finite non-negative number")

    @staticmethod
    def _validate_score(score: float) -> None:
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not _is_finite(score)
        ):
            raise ValueError("score must be a finite number")

    def decay_score(self, score: float, elapsed_seconds: float) -> float:
        # Re-validate half_life here, not only in __init__: it is a public
        # attribute, and reassigning it to NaN after construction would
        # otherwise poison every later decay (items carried from PR #838).
        self._validate_half_life(self.half_life)
        self._validate_score(score)
        self._validate_elapsed(elapsed_seconds)
        if elapsed_seconds == 0.0:
            return score
        decay_factor = math.pow(0.5, elapsed_seconds / self.half_life)
        return score * decay_factor

    def decay_batch(
        self, scores: Mapping[str, float], elapsed_seconds: float
    ) -> dict[str, float]:
        """Apply half-life decay across active score mappings."""
        # Validate even for an empty batch: a bad elapsed value is a caller
        # bug whether or not there are scores to decay.
        self._validate_elapsed(elapsed_seconds)
        if not isinstance(scores, Mapping):
            raise ValueError(f"scores must be a mapping; got {type(scores).__name__}")
        return {k: self.decay_score(v, elapsed_seconds) for k, v in scores.items()}
