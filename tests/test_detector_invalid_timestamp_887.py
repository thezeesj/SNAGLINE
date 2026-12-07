"""Regression tests for issue #887: invalid event timestamps must not consume detector fire state."""

from __future__ import annotations

import math
from typing import Any

import pytest

from snagline import Config, Monitor
from snagline.baseline import BaselineProfile
from snagline.detectors.compaction_tripwire import CompactionTripwireDetector
from snagline.detectors.error_cascade import ErrorCascadeDetector
from snagline.detectors.goal_drift import GoalDriftDetector
from snagline.detectors.latency_anomaly import LatencyAnomalyDetector
from snagline.detectors.loop import LoopDetector
from snagline.detectors.meltdown import MeltdownDetector
from snagline.detectors.ml_ensemble import MLOrchestrator
from snagline.detectors.side_effect_guard import SideEffectGuardDetector
from snagline.detectors.silent_abort import SilentAbortDetector
from snagline.detectors.stagnation import StagnationDetector
from snagline.detectors.token_runaway import TokenRunawayDetector
from snagline.drift.goal_drift import SemanticGoalDriftDetector
from snagline.events import StepEvent, make_signature
from snagline.risk import FailureRisk
from snagline.sinks.base import AlertSink


class _MemorySink(AlertSink):
    def __init__(self) -> None:
        self.risks: list[FailureRisk] = []

    def emit(self, risk: FailureRisk) -> None:
        self.risks.append(risk)


def _ev(
    i: int,
    ts: Any,
    *,
    tool_name: str = "search",
    args: str = "q",
    action_type: str = "tool_call",
    error: bool = False,
    latency_ms: float | None = 1.0,
    tokens_in: int | None = None,
    tokens_out: int | None = None,
    side_effect: bool = False,
    metadata: dict[str, Any] | None = None,
) -> StepEvent:
    return StepEvent(
        step_id=f"s-{i}",
        episode_id="ep",
        timestamp=ts,
        action_type=action_type,
        action_signature=make_signature(action_type, tool_name, args),
        tool_name=tool_name,
        error=error,
        latency_ms=latency_ms,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        side_effect=side_effect,
        metadata=metadata or {},
    )


@pytest.mark.parametrize("bad_ts", [float("nan"), float("inf"), float("-inf"), True])
def test_loop_detector_plain_invalid_timestamp_does_not_consume_state(bad_ts: Any):
    d = LoopDetector(window_size=5, repeat_threshold=3)
    for i in range(1, 5):
        assert d.observe(_ev(i, bad_ts)) is None

    # Valid repeats must still fire on the 3rd valid repeat, then dedupe on the 4th.
    assert d.observe(_ev(5, 1000.0)) is None
    assert d.observe(_ev(6, 1001.0)) is None
    risk = d.observe(_ev(7, 1002.0))
    assert risk is not None
    assert risk.trigger == "loop"
    assert risk.timestamp == 1002.0
    assert d.observe(_ev(8, 1003.0)) is None


def test_loop_detector_hardened_modes_ignore_invalid_timestamp():
    # Near-duplicate mode
    d_near = LoopDetector(
        window_size=5,
        repeat_threshold=3,
        config=Config(loop_near_duplicate_enabled=True),
        normalizer=lambda _: "normalized",
    )
    for i in range(1, 5):
        assert d_near.observe(_ev(i, float("nan"), args=f"id={i}")) is None
    assert d_near.observe(_ev(5, 100.0, args="id=5")) is None
    assert d_near.observe(_ev(6, 101.0, args="id=6")) is None
    risk_near = d_near.observe(_ev(7, 102.0, args="id=7"))
    assert risk_near is not None
    assert risk_near.trigger == "near_duplicate_loop"

    # Cycle mode
    d_cycle = LoopDetector(
        window_size=10,
        repeat_threshold=10,
        config=Config(
            loop_cycle_enabled=True,
            loop_cycle_window_size=4,
            loop_cycle_min_period=2,
            loop_cycle_max_period=2,
        ),
    )
    for i, tool in enumerate(["a", "b", "a", "b"], start=1):
        assert d_cycle.observe(_ev(i, float("nan"), tool_name=tool)) is None
    for i, tool in enumerate(["a", "b", "a"], start=5):
        assert d_cycle.observe(_ev(i, 200.0 + i, tool_name=tool)) is None
    risk_cycle = d_cycle.observe(_ev(8, 208.0, tool_name="b"))
    assert risk_cycle is not None
    assert risk_cycle.trigger == "cycle"

    # Stall mode
    d_stall = LoopDetector(
        window_size=10,
        repeat_threshold=10,
        config=Config(loop_stall_enabled=True, loop_stall_steps=3),
    )
    for i in range(1, 5):
        assert d_stall.observe(_ev(i, float("nan"))) is None
    assert d_stall.observe(_ev(5, 300.0)) is None
    assert d_stall.observe(_ev(6, 301.0)) is None
    risk_stall = d_stall.observe(_ev(7, 302.0))
    assert risk_stall is not None
    assert risk_stall.trigger == "stall"


@pytest.mark.parametrize("bad_ts", [float("nan"), float("inf"), True])
def test_error_cascade_invalid_timestamp_does_not_consume_state(bad_ts: Any):
    d = ErrorCascadeDetector(window_size=5, error_threshold=3, consecutive_threshold=3)
    for i in range(1, 5):
        assert d.observe(_ev(i, bad_ts, error=True)) is None

    assert d.observe(_ev(5, 100.0, error=True)) is None
    assert d.observe(_ev(6, 101.0, error=True)) is None
    risk = d.observe(_ev(7, 102.0, error=True))
    assert risk is not None
    assert risk.trigger == "error_cascade"
    assert d.observe(_ev(8, 103.0, error=True)) is None


def test_side_effect_guard_invalid_timestamp_does_not_consume_edge():
    d = SideEffectGuardDetector(allowed_repeats=1)
    for i in range(1, 4):
        assert d.observe(_ev(i, float("nan"), side_effect=True)) is None

    # Occurrences are counted regardless of timestamp validity, so the
    # first valid duplicate after the invalid ones fires.
    risk = d.observe(_ev(4, 100.0, side_effect=True))
    assert risk is not None
    assert risk.trigger == "side_effect_duplicate"


def test_compaction_tripwire_invalid_timestamp_does_not_consume_state():
    d = CompactionTripwireDetector(grace_steps=2)
    # Invalid-timestamp compaction and step must not open or advance state
    assert (
        d.observe(
            _ev(
                1,
                float("nan"),
                action_type="compaction",
                metadata={"pinned": ["pin-1"]},
            )
        )
        is None
    )
    assert d.observe(_ev(2, True)) is None

    assert (
        d.observe(
            _ev(
                3,
                100.0,
                action_type="compaction",
                metadata={"pinned": ["pin-1"]},
            )
        )
        is None
    )
    assert d.observe(_ev(4, 101.0)) is None
    risk = d.observe(_ev(5, 102.0))
    assert risk is not None
    assert risk.trigger == "governance_decay"


def test_goal_drift_invalid_timestamp_does_not_consume_state():
    baseline = BaselineProfile()
    for i in range(5):
        baseline.add_event(_ev(i, float(i), tool_name="read", latency_ms=10.0))
    cfg = Config(goal_drift_min_samples=2, goal_drift_score_threshold=0.2)
    d = GoalDriftDetector(baseline=baseline, config=cfg)

    for i in range(1, 5):
        assert (
            d.observe(
                _ev(i, float("nan"), tool_name="bash", error=True, latency_ms=500.0)
            )
            is None
        )

    assert (
        d.observe(_ev(5, 100.0, tool_name="bash", error=True, latency_ms=500.0)) is None
    )
    risk = d.observe(_ev(6, 101.0, tool_name="bash", error=True, latency_ms=500.0))
    assert risk is not None
    assert risk.trigger == "goal_drift"


def test_latency_anomaly_invalid_timestamp_does_not_consume_state():
    d = LatencyAnomalyDetector(
        min_samples=3, k=0.5, h=1.0, sigma_floor_abs=1.0, sigma_floor_rel=0.01
    )
    for i in range(1, 5):
        assert d.observe(_ev(i, float("nan"), latency_ms=10.0)) is None

    # Warm-up takes 3 valid samples; 4th valid sample with huge latency fires.
    assert d.observe(_ev(5, 100.0, latency_ms=10.0)) is None
    assert d.observe(_ev(6, 101.0, latency_ms=10.0)) is None
    assert d.observe(_ev(7, 102.0, latency_ms=10.0)) is None
    risk = d.observe(_ev(8, 103.0, latency_ms=1000.0))
    assert risk is not None
    assert risk.trigger == "latency_anomaly"


def test_meltdown_invalid_timestamp_does_not_consume_state():
    d = MeltdownDetector(window_size=3, low_entropy=0.5, high_entropy=2.0)
    for i in range(1, 5):
        assert d.observe(_ev(i, float("nan"), tool_name="bash")) is None

    assert d.observe(_ev(5, 100.0, tool_name="bash")) is None
    assert d.observe(_ev(6, 101.0, tool_name="bash")) is None
    risk = d.observe(_ev(7, 102.0, tool_name="bash"))
    assert risk is not None
    assert risk.trigger == "meltdown"


def test_stagnation_invalid_timestamp_does_not_consume_state():
    d = StagnationDetector(window_size=3, min_novelty=0.5, patience=1)
    # Invalid-timestamp events must not populate seen_all_time or flags
    for i in range(1, 4):
        assert d.observe(_ev(i, float("nan"), args="same")) is None

    # First valid "same" is still novel; need 3 steps with <50% novelty in window of 3
    assert d.observe(_ev(4, 100.0, args="same")) is None
    assert d.observe(_ev(5, 101.0, args="same")) is None
    risk = d.observe(_ev(6, 102.0, args="same"))
    assert risk is not None
    assert risk.trigger == "stagnation"


def test_token_runaway_invalid_timestamp_does_not_consume_state():
    d = TokenRunawayDetector(budget_total_tokens=100, warn_fraction=0.5)
    for i in range(1, 4):
        assert d.observe(_ev(i, float("nan"), tokens_in=200, tokens_out=0)) is None

    risk = d.observe(_ev(4, 100.0, tokens_in=120, tokens_out=0))
    assert risk is not None
    assert risk.trigger == "budget_breach"


def test_silent_abort_invalid_timestamp_does_not_poison_finalize():
    d = SilentAbortDetector()
    assert d.observe(_ev(1, 100.0, action_type="tool_call")) is None
    # The invalid-timestamp message is still the episode's final event:
    # completion is preserved, so finalize must not report a silent abort.
    assert d.observe(_ev(2, float("nan"), action_type="message")) is None
    assert d.finalize("ep") is None

    # An invalid-timestamp non-output final event suppresses the risk at
    # finalize instead of constructing one with an unusable timestamp.
    assert d.observe(_ev(3, 100.0, action_type="tool_call")) is None
    assert d.observe(_ev(4, float("nan"), action_type="tool_call")) is None
    assert d.finalize("ep") is None


def test_ml_orchestrator_invalid_timestamp_returns_none():
    orch = MLOrchestrator([LoopDetector(window_size=5, repeat_threshold=3)])
    for i in range(1, 4):
        assert orch.observe(_ev(i, float("nan"))) is None

    # Later valid events still fire: invalid ones consumed no fire state.
    assert orch.observe(_ev(4, 100.0)) is None
    assert orch.observe(_ev(5, 101.0)) is None
    risk = orch.observe(_ev(6, 102.0))
    assert risk is not None
    assert math.isfinite(risk.timestamp)


def test_semantic_goal_drift_invalid_timestamp_does_not_consume_state():
    def embed(ev: StepEvent) -> list[float]:
        return [1.0, 0.0] if ev.tool_name == "read" else [0.0, 1.0]

    cfg = Config(
        semantic_drift_min_samples=2,
        semantic_drift_tolerance=0.1,
        semantic_drift_cusum_k=0.0,
        semantic_drift_cusum_h=0.5,
    )
    baseline = BaselineProfile(embedding_centroid=[1.0, 0.0])
    d = SemanticGoalDriftDetector(baseline=baseline, config=cfg, embedder=embed)
    for i in range(1, 4):
        assert d.observe(_ev(i, float("nan"), tool_name="bash")) is None

    assert d.observe(_ev(4, 100.0, tool_name="bash")) is None
    risk = d.observe(_ev(5, 101.0, tool_name="bash"))
    assert risk is not None
    assert risk.trigger == "goal_drift"
    assert math.isfinite(risk.timestamp)


def test_monitor_ingest_invalid_timestamp_does_not_drop_later_valid_loop():
    sink = _MemorySink()
    monitor = Monitor(
        detectors=[LoopDetector(window_size=5, repeat_threshold=3)], sinks=[sink]
    )
    for i in range(1, 4):
        monitor.ingest(_ev(i, float("nan")))
    assert sink.risks == []

    for i in range(4, 7):
        monitor.ingest(_ev(i, 1000.0 + i))
    assert len(sink.risks) == 1
    assert sink.risks[0].trigger == "loop"
