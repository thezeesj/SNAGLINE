"""Tests for the soak benchmark (issue #1321).

The soak run enables every shipped detector together on one long synthetic
stream, which is exactly the combination the per-scenario benchmarks miss.
These tests pin the report shape and the failure behaviour, not the timings:
a microsecond figure is machine-dependent and has no place as a literal.
"""

from __future__ import annotations

import pytest


def test_soak_report_covers_the_whole_stream():
    from benchmarks.soak_benchmark import run_soak

    stats = run_soak(n=2_000, block=500)

    assert stats["n"] == 2_000
    assert stats["events_ingested"] == 2_000
    # Percentiles come from individual steps after the 500-step warm-up,
    # not from a handful of block averages.
    assert stats["latency_samples"] == 1_500
    assert stats["median_us"] > 0
    assert stats["p95_us"] >= stats["median_us"]
    assert stats["p99_us"] >= stats["p95_us"]
    assert stats["peak_memory_bytes"] > 0
    # Every risk the monitor emitted reached the in-memory sink, and the
    # stream really produced some: a soak whose detectors never fire
    # would pass the equality above at zero.
    assert stats["risks"] > 0
    assert stats["risks"] == stats["sink_risks"]
    assert {
        "loop",
        "stall",
        "error_cascade",
        "token_runaway",
        "budget_breach",
        "silent_abort",
    } <= set(stats["risks_by_trigger"])
    assert stats["detector_errors"] == 0
    assert stats["sink_errors"] == 0
    assert stats["passed"] is True


def test_soak_enables_the_opt_in_detectors():
    from benchmarks.soak_benchmark import run_soak

    stats = run_soak(n=500, block=250)

    enabled = set(stats["detectors"])
    # The tier-1 detectors plus the opt-in ones Monitor.default only wires
    # when their config flags are on. A soak that quietly ran the default
    # three would miss the combinations this benchmark exists to cover.
    assert {
        "LoopDetector",
        "ErrorCascadeDetector",
        "LatencyAnomalyDetector",
        "StagnationDetector",
        "GoalDriftDetector",
        "TokenRunawayDetector",
        "MeltdownDetector",
        "SilentAbortDetector",
        "SideEffectGuardDetector",
        "CompactionTripwireDetector",
    } <= enabled
    # Optional extras are reported, never silently dropped. Semantic
    # goal-drift always skips here: the synthetic baseline carries no
    # fitted embedding centroid.
    assert any(
        name.startswith("SemanticGoalDriftDetector") for name in stats["skipped"]
    )


def test_soak_stream_is_deterministic():
    from benchmarks.soak_benchmark import _make_event

    first = [_make_event(i) for i in range(200)]
    second = [_make_event(i) for i in range(200)]
    assert first == second


def test_soak_fails_clearly_when_a_detector_raises(monkeypatch):
    import benchmarks.soak_benchmark as soak

    class ExplodingDetector:
        def observe(self, event):
            raise RuntimeError("detector exploded")

        def reset(self, episode_id=None):
            pass

    monkeypatch.setattr(
        soak, "_build_detectors", lambda config: ([ExplodingDetector()], [])
    )
    with pytest.raises(RuntimeError, match="detector exploded"):
        soak.run_soak(n=100, block=50)


def test_soak_preserves_caller_tracemalloc():
    import tracemalloc

    from benchmarks.soak_benchmark import run_soak

    tracemalloc.start()
    try:
        run_soak(n=200, block=100)
        # The memory leg must not stop a tracer it did not start.
        assert tracemalloc.is_tracing()
    finally:
        tracemalloc.stop()
