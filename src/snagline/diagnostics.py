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

"""Telemetry diagnostics and metric collectors for SNAGLINE monitor.

Provides in-memory performance profiling and event step rate counters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Real

DEFAULT_WINDOW_SECONDS = 120
DEFAULT_MAX_SAMPLES = 1000


def _is_invalid_sample(value: float) -> bool:
    try:
        return isinstance(value, bool) or not math.isfinite(value) or value < 0
    except (TypeError, ValueError, OverflowError):
        return True


def _validate_metric_name(name: str, field_name: str = "metric") -> None:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{field_name} name must be a non-empty string")


@dataclass
class DiagnosticMetrics:
    """In-memory telemetry metric container with counter and timing series."""

    counters: dict[str, int] = field(default_factory=dict)
    timings: dict[str, list[float]] = field(default_factory=dict)
    max_samples: int = DEFAULT_MAX_SAMPLES

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_samples, bool)
            or not isinstance(self.max_samples, int)
            or self.max_samples <= 0
        ):
            raise ValueError("max_samples must be a positive integer")
        if not isinstance(self.counters, dict):
            raise ValueError("counters must be a dict")
        if not isinstance(self.timings, dict):
            raise ValueError("timings must be a dict")

        for name, value in self.counters.items():
            _validate_metric_name(name, "counters")
            if _is_invalid_sample(value):
                raise ValueError(
                    "values in counters must be non-negative finite numbers"
                )
        for name, series in self.timings.items():
            _validate_metric_name(name, "timings")
            if not isinstance(series, list) or any(
                _is_invalid_sample(sample) for sample in series
            ):
                raise ValueError(
                    "values in timings must be lists of non-negative finite numbers"
                )

    def record_counter(self, name: str, increment: int = 1) -> None:
        """Increment named counter by specified non-negative amount."""
        _validate_metric_name(name)
        if _is_invalid_sample(increment):
            raise ValueError("increment must be a non-negative finite number")
        self.counters[name] = self.counters.get(name, 0) + increment

    def record_timing(self, name: str, value: float) -> None:
        """Record sample value into named latency series with capacity cap."""
        _validate_metric_name(name)
        if _is_invalid_sample(value):
            raise ValueError("timing value must be a non-negative finite number")
        if name not in self.timings:
            self.timings[name] = []
        series = self.timings[name]
        while len(series) >= self.max_samples and series:
            series.pop(0)
        series.append(value)

    def percentile(self, name: str, p: float) -> float | None:
        """Compute p-th percentile from recorded timing values via linear interpolation."""
        series = self.timings.get(name)
        if (
            not series
            or isinstance(p, bool)
            or not isinstance(p, Real)
            or not 0.0 <= p <= 100.0
        ):
            return None
        sorted_vals = sorted(series)
        k = (len(sorted_vals) - 1) * (p / 100.0)
        f = int(k)
        c = min(f + 1, len(sorted_vals) - 1)
        if f == c:
            return float(sorted_vals[f])
        return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)
