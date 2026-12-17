"""Issue #986: cycle-mode periods must be integers >= 1 when the scan is on.

The detector clamps both ends of the band up to 1, so a 0, a negative, or a
bool used to be accepted by ``Config`` and then silently rewritten into a
period-1 scan. The checks apply only when cycle mode is enabled; a disabled
scan keeps whatever value the operator set.
"""

from typing import Any

import pytest

from snagline.config import Config


@pytest.mark.parametrize("knob", ["loop_cycle_min_period", "loop_cycle_max_period"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_cycle_period_below_one_or_non_integer_rejected(
    knob: str, value: object
) -> None:
    with pytest.raises(ValueError, match=rf"{knob} must be an integer >= 1"):
        Config(**{"loop_cycle_enabled": True, knob: value})  # type: ignore[arg-type]


def test_valid_cycle_period_range_still_constructs() -> None:
    cfg = Config(
        loop_cycle_enabled=True,
        loop_cycle_window_size=12,
        loop_cycle_min_period=2,
        loop_cycle_max_period=6,
    )
    assert cfg.loop_cycle_min_period == 2
    assert cfg.loop_cycle_max_period == 6


@pytest.mark.parametrize("knob", ["loop_cycle_min_period", "loop_cycle_max_period"])
@pytest.mark.parametrize("value", [0, -1])
def test_cycle_period_unconstrained_when_cycle_disabled(knob: str, value: int) -> None:
    kwargs: dict[str, Any] = {"loop_cycle_enabled": False, knob: value}
    cfg = Config(**kwargs)
    assert getattr(cfg, knob) == value


@pytest.mark.parametrize("knob", ["loop_cycle_min_period", "loop_cycle_max_period"])
def test_cycle_period_bool_rejected_when_cycle_disabled(knob: str) -> None:
    """A bool is never a period, even while the scan is off."""
    with pytest.raises(ValueError, match=rf"{knob} must be an integer >= 1"):
        Config(**{"loop_cycle_enabled": False, knob: True})  # type: ignore[arg-type]
