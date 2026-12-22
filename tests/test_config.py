"""Numeric boundaries checked by the Config constructor."""

import math
from typing import Any

import pytest

from snagline.config import Config

_FRACTIONS = (
    "warn_fraction",
    "token_budget_warn_fraction",
    "stagnation_min_novelty",
    "goal_drift_score_threshold",
    "ml_ensemble_score_threshold",
)
_POSITIVE_FLOATS = (
    *_FRACTIONS,
    "max_episode_wall_seconds",
    "idle_warn_seconds",
    "halt_timeout_s",
    "cusum_h",
    "token_cusum_h",
    "semantic_drift_cusum_h",
)
_POSITIVE_COUNTS = (
    "max_window",
    "max_live_episodes",
    "episode_token_budget",
    "stagnation_window_size",
    "stagnation_patience",
    "side_effect_allowed_repeats",
    "cascade_consecutive_threshold",
    "cascade_error_threshold",
    "loop_repeat_threshold",
    "loop_stall_steps",
    "cusum_min_samples",
    "token_min_samples",
    "loop_cycle_window_size",
    "semantic_drift_window_size",
    "meltdown_rearm_steps",
)
_ZERO_ALLOWED = (
    "loop_window_size",
    "cascade_window_size",
    "window_scale_steps",
    "cusum_refit_every",
    "episode_ttl_seconds",
    "min_severity_for_halt",
    "semantic_drift_tolerance",
    "semantic_drift_cusum_k",
    "cusum_k",
    "token_cusum_k",
    "cusum_sigma_floor_abs",
    "cusum_sigma_floor_rel",
    "goal_drift_error_tolerance",
    "goal_drift_latency_k",
    "meltdown_low_entropy",
    "meltdown_high_entropy",
)


@pytest.mark.parametrize(
    "field",
    [*_POSITIVE_FLOATS, *_POSITIVE_COUNTS, *_ZERO_ALLOWED, "meltdown_window_size"],
)
@pytest.mark.parametrize("value", [True, False, math.nan, -math.inf, -1, -0.5])
def test_invalid_number_names_field(field: str, value: float) -> None:
    kwargs: dict[str, Any] = {field: value}
    with pytest.raises(ValueError, match=rf"\b{field}\b"):
        Config(**kwargs)


# Only these fields reject +inf with ValueError. Other fields accept it, except
# side_effect_allowed_repeats, where int(math.inf) raises OverflowError.
@pytest.mark.parametrize(
    "field",
    [
        *_FRACTIONS,
        "halt_timeout_s",
        "cascade_error_threshold",
        "loop_repeat_threshold",
        "min_severity_for_halt",
        "semantic_drift_tolerance",
        "cusum_refit_every",
        "episode_ttl_seconds",
        "meltdown_low_entropy",
        "meltdown_high_entropy",
    ],
)
def test_rejects_positive_infinity(field: str) -> None:
    kwargs: dict[str, Any] = {field: math.inf}
    with pytest.raises(ValueError, match=rf"\b{field}\b"):
        Config(**kwargs)


@pytest.mark.parametrize(
    ("field", "accepted", "rejected"),
    [
        *((name, math.nextafter(0.0, 1.0), 0.0) for name in _POSITIVE_FLOATS),
        *((name, 1, 0) for name in _POSITIVE_COUNTS),
        *((name, 0, -1) for name in _ZERO_ALLOWED),
        ("meltdown_window_size", 3, 2),
        *(
            (name, 1.0, math.nextafter(1.0, math.inf))
            for name in (*_FRACTIONS, "min_severity_for_halt")
        ),
        ("semantic_drift_tolerance", math.nextafter(2.0, 0.0), 2.0),
        ("cusum_refit_every", 1, 0.5),
        ("side_effect_allowed_repeats", 1, 1.5),
    ],
)
def test_numeric_boundary(field: str, accepted: float, rejected: float) -> None:
    kwargs: dict[str, Any] = {field: accepted}
    assert getattr(Config(**kwargs), field) == accepted

    kwargs[field] = rejected
    with pytest.raises(ValueError, match=rf"\b{field}\b"):
        Config(**kwargs)


# test_loop_cycle_period_validation_986.py already covers True, 0, -1 and 1.5.
@pytest.mark.parametrize("field", ["loop_cycle_min_period", "loop_cycle_max_period"])
@pytest.mark.parametrize("value", [False, math.nan, math.inf, -math.inf, -0.5])
def test_enabled_cycle_rejects_invalid_period(field: str, value: float) -> None:
    kwargs: dict[str, Any] = {field: value}
    with pytest.raises(ValueError, match=rf"{field} must be an integer >= 1"):
        Config(loop_cycle_enabled=True, **kwargs)


def test_enabled_cycle_accepts_period_one() -> None:
    cfg = Config(
        loop_cycle_enabled=True, loop_cycle_min_period=1, loop_cycle_max_period=1
    )
    assert cfg.loop_cycle_min_period == cfg.loop_cycle_max_period == 1
