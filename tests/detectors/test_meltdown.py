"""Tests for the meltdown entropy detector (issue #85)."""

from __future__ import annotations

import pytest

from snagline.config import Config
from snagline.detectors.meltdown import MeltdownDetector
from snagline.events import StepEvent


def _event(step_id: int, tool: str, action_type: str = "tool_call") -> StepEvent:
    # Distinct signatures prove identity comes from tool_name, not the hash,
    # so args-varying repetition is still caught.
    return StepEvent(
        step_id=str(step_id),
        episode_id="ep",
        timestamp=float(step_id),
        action_type=action_type,
        action_signature=f"sig-{step_id}",
        tool_name=tool,
    )


def _run(d: MeltdownDetector, events: list[StepEvent]) -> list:
    return [r for e in events if (r := d.observe(e)) is not None]


def test_low_entropy_collapse_fires_once():
    d = MeltdownDetector(window_size=8)
    events = [_event(i, "search") for i in range(20)]  # same tool, varying args
    risks = _run(d, events)
    assert len(risks) == 1, "sustained collapse must escalate exactly once"
    assert risks[0].trigger == "meltdown"
    assert risks[0].score == 0.7
    assert "collapsed" in risks[0].detail


def test_rearm_after_recovery_allows_second_collapse():
    d = MeltdownDetector(window_size=8, rearm_steps=4)
    step = 0
    step += len(_run(d, [_event(step, "search") for _ in range(8)]))  # fires
    # In-band mixed work (two tools -> H = 1.0 bit) for >= rearm_steps full windows.
    for _ in range(6):
        step += len(_run(d, [_event(step, "read"), _event(step + 1, "write")]))
        step += 1
    second = _run(d, [_event(900 + i, "search") for i in range(8)])
    assert len(second) == 1, "a second independent collapse must re-alert"


def test_healthy_alternation_stays_silent():
    d = MeltdownDetector(window_size=8)
    tools = ("search", "read", "write", "list", "get")  # H ~ 2.32 bits, in band
    risks = []
    for i in range(60):
        risks.extend(_run(d, [_event(i * 5 + j, tools[j]) for j in range(5)]))
    assert risks == [], f"healthy purposeful alternation false-positive: {risks}"


def test_high_entropy_churn_fires():
    d = MeltdownDetector(window_size=8, high_entropy=2.2)
    tools = [f"tool{i}" for i in range(12)]  # any window of 8: H = 3.0 bits
    risks = []
    for i in range(16):
        risks.extend(_run(d, [_event(i, tools[i % 12])]))
    assert len(risks) == 1
    assert risks[0].score == 0.6
    assert "spiked" in risks[0].detail


def test_non_tool_steps_do_not_feed_window():
    d = MeltdownDetector(window_size=4)
    for i in range(10):
        assert d.observe(_event(i, "ignored", action_type="message")) is None
    assert all(len(w.window) == 0 for w in d._eps.values()) or not d._eps
    # Window never fills on non-tool traffic alone.
    assert _run(d, [_event(i, "x", action_type="plan_step") for i in range(10)]) == []


def test_reset_clears_state():
    d = MeltdownDetector(window_size=4)
    _run(d, [_event(i, "search") for i in range(4)])  # collapses and fires
    d.reset("ep")
    # The prior verdict must be forgotten: a fresh rote window may alert again.
    second = _run(d, [_event(i, "other") for i in range(4)])
    assert len(second) == 1, "reset must clear both window and fired flag"


def test_healthy_eight_tool_round_robin_stays_silent():
    """Regression for #180: uniform 8-tool rotation must not fire at default."""
    d = MeltdownDetector()  # default high 3.4, low 0.4, window 20
    tools = [f"tool_{i}" for i in range(8)]
    risks = []
    for i in range(60):
        risks.extend(_run(d, [_event(i, tools[i % 8])]))
    assert risks == [], (
        f"healthy 8-tool agent false-positive: {risks[0].detail if risks else ''}"
    )


def test_twelve_tool_churn_still_fires():
    """12+ distinct in one window must still fire after retuning."""
    d = MeltdownDetector()
    tools = [f"tool_{i}" for i in range(12)]
    risks = []
    for i in range(24):
        risks.extend(_run(d, [_event(i, tools[i % 12])]))
    assert len(risks) == 1
    assert "spiked" in risks[0].detail
    assert risks[0].trigger == "meltdown"


def test_inverted_thresholds_rejected():
    with pytest.raises(ValueError):
        MeltdownDetector(low_entropy=2.0, high_entropy=1.0)


def test_state_round_trip():
    d1 = MeltdownDetector(window_size=4)
    _run(d1, [_event(i, "search") for i in range(3)])  # partial window
    d2 = MeltdownDetector(window_size=4)
    d2.load_state(d1.dump_state())
    rest = [_event(i, "search") for i in range(3, 6)]
    r1 = [(r.trigger, r.score) for r in _run(d1, rest)]
    r2 = [(r.trigger, r.score) for r in _run(d2, rest)]
    assert r1 == r2 and r1, "restored detector must behave identically"


def test_scaling_does_not_delay_readiness_past_the_base_window():
    """Issue #477: with window scaling on and window_size > scale_steps the
    scaled target grows faster than the fill count, so a target-based gate never
    opens. A genuine collapse from step 1 must still fire once the base window
    fills, not be postponed to max_window (or suppressed for shorter episodes)."""
    cfg = Config(meltdown_enabled=True, window_scale_steps=10, max_window=512)
    d = MeltdownDetector(window_size=20, config=cfg)
    # 300 identical tool calls: entropy 0.0, an unambiguous collapse.
    fires = [i for i in range(300) if d.observe(_event(i, "search")) is not None]
    assert fires, "a full-collapse episode must fire even with scaling on"
    # Fires as soon as the base window has filled (step index 19), not at 511.
    assert fires[0] == 19, f"readiness must open at the base window, got {fires[0]}"
    assert len(fires) == 1, "still edge-triggered: one finding per collapse"


def test_scaling_off_readiness_is_unchanged():
    """Control: with scaling disabled the gate is byte-identical to before --
    target == base, so the base-window gate is the same comparison."""
    d = MeltdownDetector(window_size=20)  # window_scale_steps defaults to 0
    fires = [i for i in range(40) if d.observe(_event(i, "search")) is not None]
    assert fires == [19]


def test_scaling_retains_more_history_after_readiness_opens():
    """The scaled target still governs how much history the window holds: after
    the base window fills, the window keeps growing toward target rather than
    capping at window_size, so scaling's retain-more-history purpose survives."""
    cfg = Config(meltdown_enabled=True, window_scale_steps=10, max_window=512)
    d = MeltdownDetector(window_size=20, config=cfg)
    for i in range(80):
        d.observe(_event(i, "search"))
    # After 80 steps target == 20*ceil(80/10) == 160, capped by the 80 items
    # actually seen: the window holds all 80, not just the base 20.
    assert len(d._eps["ep"].window) == 80


def _fallback_event(step_id: int, signature: str) -> StepEvent:
    # tool_name absent -> _identity falls back to the raw action_signature.
    # This is the generic-endpoint case: HTTP-style instrumentation with no
    # discrete tool name and a free-form (non-hashed) signature.
    return StepEvent(
        step_id=str(step_id),
        episode_id="ep",
        timestamp=float(step_id),
        action_type="tool_call",
        action_signature=signature,
        tool_name=None,
    )


def test_prefix_colliding_signatures_stay_distinct_identities():
    """Regression for #493: the identity fallback must not truncate.

    Two *distinct* endpoint-style signatures sharing a 16-char prefix
    (`search:database:` here) are healthy 1-bit alternation. Truncating the
    identity to `[:16]` collapsed them to one, deflating the window entropy to
    0 and firing a false meltdown -- exactly the collision issue #15 removed
    from `make_signature`. On the full signature they read as two identities.
    """
    d = MeltdownDetector(window_size=6)
    risks = []
    for i in range(12):
        sig = "search:database:alpha" if i % 2 == 0 else "search:database:omega"
        risks.extend(_run(d, [_fallback_event(i, sig)]))
    assert risks == [], (
        "distinct actions sharing a 16-char prefix must not collapse into one "
        f"identity and fire a false meltdown: {risks[0].detail if risks else ''}"
    )


def test_repeated_fallback_signature_still_collapses():
    """Guard: dropping the truncation must not disable collapse on the fallback.

    A genuinely repeated fallback signature (one identity, zero entropy) is a
    real collapse and must still fire -- the fix widens the identity, it does
    not stop counting.
    """
    d = MeltdownDetector(window_size=6)
    risks = _run(d, [_fallback_event(i, "search:database:alpha") for i in range(12)])
    assert len(risks) == 1, "a repeated single action must still read as collapse"
    assert risks[0].trigger == "meltdown"
    assert "collapsed" in risks[0].detail


@pytest.mark.parametrize("knob", ["window_size", "rearm_steps"])
@pytest.mark.parametrize("bad", [3.5, True, "4"])
def test_integer_knobs_reject_non_integer_kwargs(knob: str, bad: object) -> None:
    """Issue #929: an explicit fractional, bool or string count is refused."""
    with pytest.raises(ValueError, match=knob):
        MeltdownDetector(**{knob: bad})  # type: ignore[arg-type]


@pytest.mark.parametrize("knob", ["low_entropy", "high_entropy"])
@pytest.mark.parametrize("bad", [True, "1.5"])
def test_entropy_knobs_reject_bool_and_string_kwargs(knob: str, bad: object) -> None:
    """Issue #929: bool and non-numeric entropy thresholds are refused."""
    with pytest.raises(ValueError, match=knob):
        MeltdownDetector(**{knob: bad})  # type: ignore[arg-type]


def test_valid_explicit_knobs_still_construct() -> None:
    d = MeltdownDetector(window_size=8, rearm_steps=2, low_entropy=0, high_entropy=2.5)
    assert (d.window_size, d.rearm_steps, d.low_entropy, d.high_entropy) == (
        8,
        2,
        0,
        2.5,
    )
