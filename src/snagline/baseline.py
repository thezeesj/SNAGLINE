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

"""Healthy-run baseline fitting (project.md §5 / the `snagline baseline` CLI).

Fits a per-tool profile (latency mean/std/min/max and error rate) from a
JSONL trajectory of a *known-healthy* agent run. The profile is persisted as
JSON so later build phases (the `goal_drift` and `ml_ensemble` detectors) have
a reference to compare live traffic against.

This is intentionally dependency-free: the basic statistics are computed with
Welford-style online accumulators, so `snagline baseline` works with no extra
installed. Heavier model-based baselines (the `ml` extra) can build on top of
the same persisted profile later.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import IO, Any

from snagline._input import open_input as _open_input
from snagline.events import StepEvent


def _usable_latency(latency_ms: float) -> bool:
    """Whether a latency sample is fit to enter the running moments (#438).

    A non-finite sample is not a measurement: NaN poisons the running sum
    (``mean_latency`` becomes NaN, ``std_latency`` collapses to 0.0 because
    ``max(0.0, NaN)`` is 0.0 in CPython) and the corrupted profile is then
    *persisted*, shared by every monitor and detector that loads it. A
    negative latency is not physical either. Both are dropped from the
    latency statistics while still counting the call and its error, so a
    single bad line in a healthy trajectory costs one sample, not the whole
    profile -- the fail-soft handling ``fit_baseline_from_jsonl``'s docstring
    already promises for malformed lines.
    """
    if isinstance(latency_ms, bool) or not isinstance(latency_ms, (int, float)):
        return False
    try:
        return math.isfinite(latency_ms) and latency_ms >= 0.0
    except OverflowError:  # an integer outside float range (#1193)
        return False


def _validate_moments(mean: Any, std: Any) -> tuple[float, float]:
    """Coerce persisted latency moments, rejecting values that poison consumers.

    The live fit path drops unusable samples via ``_usable_latency`` (issues
    #350/#438); the *load* path used on-disk numbers verbatim, so a profile
    written by hand, by an older version, or by a crashed fit carried NaN or
    negative moments straight into the detectors (issue #592). A NaN mean makes
    ``latency - mean`` NaN and every CUSUM comparison False, arming nothing;
    a negative mean makes every healthy latency look like an anomaly and pages
    on step 0. A negative std is not a spread at all. Coerce to float and
    reject loudly at load so the diagnostic names the profile, not a detector.
    """
    try:
        mean_f = float(mean)
    except OverflowError as exc:
        raise ValueError(
            "baseline mean_latency must be representable as a float"
        ) from exc
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"baseline moments must be numeric; got mean={mean!r}, std={std!r}"
        ) from exc
    try:
        std_f = float(std)
    except OverflowError as exc:
        raise ValueError(
            "baseline std_latency must be representable as a float"
        ) from exc
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"baseline moments must be numeric; got mean={mean!r}, std={std!r}"
        ) from exc
    if not math.isfinite(mean_f):
        raise ValueError(f"baseline mean_latency must be finite; got {mean_f!r}")
    if math.isfinite(std_f):
        if std_f < 0.0:
            raise ValueError(f"baseline std_latency must be >= 0; got {std_f!r}")
    else:
        raise ValueError(f"baseline std_latency must be finite; got {std_f!r}")
    if mean_f < 0.0:
        raise ValueError(f"baseline mean_latency must be >= 0; got {mean_f!r}")
    return mean_f, std_f


def _validate_count(
    value: Any, field: str, *, tool: str, limit: int | None = None
) -> int:
    """Validate a persisted count, rejecting values that poison the rate channels.

    Sibling of ``_validate_moments`` for the *count* fields (issue #722): the
    live ``add()`` path only ever raises them, so a negative, non-finite, or
    non-integer value proves the file was hand-edited, written by an older
    version, or corrupted. A NaN ``count`` makes ``error_rate`` NaN, which
    flattens every ``error_rate`` comparison to False and silently disables
    the channel; a negative ``error_count`` moves the healthy reference rate
    below zero, so any healthy live rate pages critical. ``error_count`` and
    ``latency_count`` are subsets of ``count`` on every path that produces
    them, so a value above it is not a count of anything. Only real integers
    pass: ``int()`` would load ``2.5`` as 2 and ``True`` as 1 (issue #1192).
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"baseline tool {tool!r}: {field} must be an integer; got {value!r}"
        )
    if value < 0:
        raise ValueError(f"baseline tool {tool!r}: {field} must be >= 0; got {value!r}")
    if limit is not None and value > limit:
        raise ValueError(
            f"baseline tool {tool!r}: {field} must be <= count ({limit}); got {value!r}"
        )
    return value


def _optional_latency(value: Any, field: str, *, tool: str) -> float | None:
    """Validate a persisted optional latency bound, or None when absent.

    ``min_latency`` / ``max_latency`` are absent on legacy profiles and on tools
    that never saw a latency-bearing call, so ``None`` stays ``None``. A present
    bound must satisfy the same contract a live sample does (#438): non-finite
    and negative values are not measurements, and they are what the detectors
    clamp against (issue #592).
    """
    if value is None:
        return None
    if not _usable_latency(value):
        raise ValueError(
            f"baseline tool {tool!r}: {field} latency bound must be a finite, "
            f"non-negative number; got {value!r}"
        )
    return float(value)


def _is_finite_number(value: Any) -> bool:
    """Whether a persisted value is a real number that fits in a float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # an integer outside float range
        return False


def _profile_count(data: dict, name: str) -> int:
    """Read an optional whole-number field of a persisted profile."""
    value = data.get(name, 0)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(
            f"baseline {name} must be a non-negative integer; got {value!r}"
        )
    return value


@dataclass
class ToolBaseline:
    """Per-tool healthy-run statistics.

    ``count`` covers every observed tool_call; ``latency_count`` is the subset
    that carried ``latency_ms``. Keeping them separate lets error rates be
    measured even on streams whose steps report no timing (auto-calibration,
    issue #101), without skewing the latency moments.

    Use ``mean_latency`` and ``std_latency`` for statistics. The legacy raw
    totals can exceed float range even when both moments are finite.
    """

    tool_name: str
    count: int = 0
    latency_count: int = 0
    latency_sum: float = 0.0
    latency_sum_sq: float = 0.0
    error_count: int = 0
    min_latency: float | None = None
    max_latency: float | None = None
    _moments: tuple[float, float] | None = field(default=None, init=False, repr=False)
    _mean_residual: float = field(default=0.0, init=False, repr=False)

    def add(self, latency_ms: float | None, error: bool) -> None:
        self.count += 1
        if latency_ms is not None and _usable_latency(latency_ms):
            n = self.latency_count + 1
            mean = self.mean_latency
            delta = (latency_ms - mean) - self._mean_residual
            # Welford's update divided by n - 1. Keep the sample deviation
            # itself since squaring a finite delta can overflow even when
            # both moments are representable.
            std = 0.0
            if n > 1:
                std = math.hypot(
                    self.std_latency * math.sqrt((n - 2) / (n - 1)),
                    delta / math.sqrt(n),
                )
            # Carry increments smaller than the spacing between adjacent floats.
            step = self._mean_residual + delta / n
            updated = mean + step
            self._mean_residual = math.fsum((mean, -updated, step))
            self._moments = updated, std
            self.latency_count = n
            # Retain the public totals for callers using the original fields.
            self.latency_sum += latency_ms
            self.latency_sum_sq += float(latency_ms) * latency_ms
            if self.min_latency is None or latency_ms < self.min_latency:
                self.min_latency = latency_ms
            if self.max_latency is None or latency_ms > self.max_latency:
                self.max_latency = latency_ms
        if error:
            self.error_count += 1

    @property
    def mean_latency(self) -> float:
        if self._moments is not None:
            return self._moments[0]
        return self.latency_sum / self.latency_count if self.latency_count else 0.0

    @property
    def std_latency(self) -> float:
        if self.latency_count < 2:
            return 0.0
        if self._moments is not None:
            return self._moments[1]
        # Legacy instances constructed directly from the public totals.
        var = (self.latency_sum_sq - self.latency_sum * self.mean_latency) / (
            self.latency_count - 1
        )
        return max(0.0, var) ** 0.5

    @property
    def error_rate(self) -> float:
        return self.error_count / self.count if self.count else 0.0

    def to_dict(self) -> dict:
        data = {
            "tool_name": self.tool_name,
            "count": self.count,
            "latency_count": self.latency_count,
            "mean_latency": self.mean_latency,
            "std_latency": self.std_latency,
            "min_latency": self.min_latency,
            "max_latency": self.max_latency,
            "error_count": self.error_count,
            "error_rate": self.error_rate,
        }
        if self._mean_residual:
            data["mean_latency_residual"] = self._mean_residual
        return data

    @classmethod
    def from_dict(cls, data: dict, name: str | None = None) -> ToolBaseline:
        # ``to_dict`` writes ``tool_name`` inside the entry, but a profile
        # hand-edited or written by an older version may name its tools only
        # via the outer ``tools`` map. Accept the containing key as a fallback
        # so such a profile loads and the #592 moment validation gets the
        # chance to run, instead of a bare KeyError from the load path.
        tool_name = data.get("tool_name", name)
        if not tool_name:
            raise ValueError(
                "baseline tool entry has no tool_name and was loaded without a "
                "key name to fall back on"
            )
        tb = cls(tool_name=tool_name)
        # Issue #722: the counts were restored verbatim while the moments got
        # validated (#592), so the same hand-edited or corrupted profile that
        # #592 closed the latency door on still walked in through the rate
        # door. A NaN ``count`` makes ``error_rate`` NaN and every comparison
        # against it False, silently disabling the error channel; a negative
        # ``error_count`` puts the healthy rate below zero and pages critical
        # on healthy traffic; a non-numeric ``count`` loaded fine and then
        # raised TypeError inside the first detector that read the rate.
        # Validate here, naming the tool, instead of trusting the file.
        tb.count = _validate_count(data.get("count"), "count", tool=tool_name)
        # Profiles written before latency_count existed counted only
        # latency-bearing calls, which was also the error-rate denominator;
        # defaulting latency_count to count reproduces those statistics.
        tb.latency_count = _validate_count(
            data.get("latency_count", tb.count),
            "latency_count",
            tool=tool_name,
            limit=tb.count,
        )
        mean = data.get("mean_latency", 0.0)
        std = data.get("std_latency", 0.0)
        # Issue #592: the load path used on-disk moments verbatim, so a
        # hand-edited or corrupted profile reached the detectors unvalidated.
        # A NaN mean makes ``latency > mean + k*std`` False forever -- the
        # latency CUSUM silently never arms -- and a negative mean makes the
        # error-rate and latency pages critical on step 0 of every episode,
        # because a healthy call's latency is above a negative baseline by
        # definition. Validate here rather than in every consumer; the live
        # fit path already rejects these at add_event (issues #350/#438).
        mean, std = _validate_moments(mean, std)
        residual = data.get("mean_latency_residual", 0.0)
        # Older writers omit the correction. A stored rounding error must
        # leave the reported mean unchanged when added back in float precision.
        if (
            type(residual) not in (int, float)
            or abs(residual) > math.ulp(mean) / 2
            or mean + residual != mean
        ):
            raise ValueError("invalid baseline mean_latency_residual")
        if tb.latency_count:
            tb._mean_residual = residual
            tb._moments = mean, std if tb.latency_count > 1 else 0.0
            tb.latency_sum = mean * tb.latency_count
            tb.latency_sum_sq = (
                tb.std_latency * tb.std_latency * (tb.latency_count - 1)
                + mean * tb.latency_sum
            )
        tb.error_count = _validate_count(
            data.get("error_count", 0),
            "error_count",
            tool=tool_name,
            limit=tb.count,
        )
        tb.min_latency = _optional_latency(
            data.get("min_latency"), "min_latency", tool=tool_name
        )
        tb.max_latency = _optional_latency(
            data.get("max_latency"), "max_latency", tool=tool_name
        )
        return tb


@dataclass
class BaselineProfile:
    """Aggregated healthy-run profile across all tools.

    The embedding fields are optional and only written by the semantic
    goal-drift fitter (``snagline.drift``, the ``drift`` extra, issue #81).
    They carry an averaged unit-independent reference vector over healthy
    steps, never any text: profiles stay content-free on disk. Legacy JSON
    without these keys loads unchanged, and profiles fitted structurally
    serialize exactly as before (byte-identical zero-dep preset).
    """

    tools: dict[str, ToolBaseline] = field(default_factory=dict)
    total_steps: int = 0
    fitted_at: float = (
        0.0  # unix seconds when the profile was fitted; 0.0 means unknown (schema-v1)
    )
    # Semantic reference (optional, drift extra): mean of per-step embeddings
    # over the healthy trajectory, how many steps contributed, and which
    # model produced them (provenance only; never logged with content).
    embedding_centroid: list[float] | None = None
    embedding_count: int = 0
    embedding_model: str | None = None
    # Non-empty trajectory lines the fitter skipped as malformed (#1085).
    # Provenance for the fit, so a partially corrupt trajectory does not
    # read as a clean one; only persisted when non-zero.
    skipped_lines: int = 0

    def add_event(self, event: StepEvent) -> None:
        # Coerce the numeric fields *before* any accumulator is touched. A
        # StepEvent built straight from JSON carries no type guarantees -- a
        # wrong-typed ``"latency_ms": "120ms"`` parses and constructs cleanly,
        # then dies in ToolBaseline.add's arithmetic (issue #540). Validating
        # up front means such an event is rejected whole rather than leaving
        # the profile half-updated (total_steps counted, tool stats missing).
        latency_ms = event.latency_ms
        if latency_ms is not None:
            latency_ms = float(latency_ms)
        error = bool(event.error)
        self.total_steps += 1
        if event.action_type == "tool_call":
            name = event.tool_name or "default"
            tb = self.tools.get(name)
            if tb is None:
                tb = ToolBaseline(tool_name=name)
                self.tools[name] = tb
            tb.add(latency_ms, error)

    def to_dict(self) -> dict:
        data: dict = {
            "version": 1,
            "total_steps": self.total_steps,
            "tools": {name: tb.to_dict() for name, tb in sorted(self.tools.items())},
        }
        if self.fitted_at:
            data["fitted_at"] = self.fitted_at
        if self.skipped_lines:
            data["skipped_lines"] = self.skipped_lines
        # Emit semantic keys only when actually fitted so legacy structural
        # profiles keep their exact historical byte layout.
        if self.embedding_centroid is not None:
            data["embedding_model"] = self.embedding_model
            data["embedding_centroid"] = list(self.embedding_centroid)
            data["embedding_count"] = self.embedding_count
        return data

    @classmethod
    def from_dict(cls, data: dict) -> BaselineProfile:
        # Name the bad field at load instead of leaking an AttributeError or
        # handing a wrong-typed value to the detectors (issue #1191).
        fitted_at = data.get("fitted_at", 0.0)
        if not _is_finite_number(fitted_at) or fitted_at < 0:
            raise ValueError(
                f"baseline fitted_at must be a finite, non-negative number; "
                f"got {fitted_at!r}"
            )
        tools = data.get("tools", {})
        if not isinstance(tools, Mapping):
            raise ValueError(
                f"baseline tools must be a mapping; got {type(tools).__name__}"
            )
        centroid = data.get("embedding_centroid")
        if centroid is not None and (
            not isinstance(centroid, list)
            or not all(_is_finite_number(v) for v in centroid)
        ):
            raise ValueError(
                "baseline embedding_centroid must be a list of finite numbers or None"
            )
        embedding_count = _profile_count(data, "embedding_count")
        embedding_model = data.get("embedding_model")
        if embedding_model is not None and (
            not isinstance(embedding_model, str) or not embedding_model.strip()
        ):
            raise ValueError(
                f"baseline embedding_model must be a non-empty string or None; "
                f"got {embedding_model!r}"
            )
        profile = cls(
            total_steps=_profile_count(data, "total_steps"),
            fitted_at=float(fitted_at),
            skipped_lines=_profile_count(data, "skipped_lines"),
        )
        for name, tb in tools.items():
            # Issue #1233: only the outer ``tools`` map was checked, so a
            # non-mapping entry went straight into ``ToolBaseline.from_dict``
            # and leaked ``AttributeError: 'list' object has no attribute
            # 'get'``, and a blank or non-string key restored a tool that no
            # later lookup could reach. Name the offending entry here.
            if not isinstance(name, str) or not name.strip():
                raise ValueError(
                    f"baseline tool key must be a non-empty string; got {name!r}"
                )
            if not isinstance(tb, Mapping):
                raise ValueError(
                    f"baseline entry for tool {name!r} must be a mapping; "
                    f"got {type(tb).__name__}"
                )
            profile.tools[name] = ToolBaseline.from_dict(dict(tb), name)
        if centroid is not None:
            profile.embedding_centroid = [float(v) for v in centroid]
            profile.embedding_count = embedding_count
            profile.embedding_model = embedding_model
        return profile


def fit_baseline_from_jsonl(path: str) -> BaselineProfile:
    """Fit a ``BaselineProfile`` from a JSONL trajectory (mirrors replay's
    fail-soft line handling: malformed lines are skipped, not fatal).

    Raises ``ValueError`` when no line fits an event at all (#1085): an
    empty profile persisted as if the fit had succeeded leaves every
    detector comparing against nothing while the pipeline reads success.
    Skipping individual bad lines stays fail-soft; fitting zero events
    does not.
    """
    profile = BaselineProfile(fitted_at=time.time())
    with _open_input(path) as fh:
        for _lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                event = StepEvent(**obj)
                # add_event is inside the try on purpose: StepEvent validates
                # identity fields in __post_init__, while a line with a
                # wrong-typed numeric field still parses and only fails here.
                # The arithmetic must be covered too, not just parsing (#540).
                profile.add_event(event)
            except (json.JSONDecodeError, OverflowError, TypeError, ValueError):
                # Fail-soft, like replay(): a bad line must not abort the
                # fit, but count it so the caller can report how much of
                # the trajectory was dropped (#1085).
                profile.skipped_lines += 1
                continue
    if profile.total_steps == 0 or not profile.tools:
        raise ValueError(
            f"no usable events in {path}: no tool events fitted, so there "
            "is nothing to fit a baseline from"
        )
    return profile


def save_baseline(profile: BaselineProfile, path: str) -> None:
    """Persist a ``BaselineProfile`` to ``path`` as JSON (round-trips with
    ``load_baseline`` via ``BaselineProfile.to_dict``). The written profile is
    content-free -- only aggregate per-tool statistics, never event payloads."""
    with open(path, "w", encoding="utf-8") as fh:
        _write_json(fh, profile.to_dict())


def load_baseline(path: str) -> BaselineProfile:
    """Load a ``BaselineProfile`` previously written by ``save_baseline``
    (the inverse of ``save_baseline``, via ``BaselineProfile.from_dict``)."""
    with _open_input(path) as fh:
        return BaselineProfile.from_dict(json.load(fh))


def _write_json(stream: IO[str], data: dict) -> None:
    json.dump(data, stream, indent=2, sort_keys=True)
    stream.write("\n")
