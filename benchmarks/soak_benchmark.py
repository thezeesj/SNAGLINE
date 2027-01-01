"""Soak benchmark: every shipped detector together on one long stream.

The overhead benchmark times the default monitor, and the accuracy benchmark
scores labeled episodes one scenario at a time. Neither runs the opt-in
detectors together, so a slow or memory-hungry combination (window scaling
plus stagnation plus the horizon detectors, say) can land unseen. This script
closes that gap: it enables every shipped detector at once, turns window
scaling on, dispatches risks to an in-memory sink, and reports per-step
latency percentiles, peak tracked memory, and the total risk count.

Run directly::

    python benchmarks/soak_benchmark.py
    python benchmarks/soak_benchmark.py --steps 50000

The stream is deterministic: the same step index always builds the same
event, with no wall clock or randomness involved, so two runs on the same
code ingest identical work. It mixes healthy varied tool calls with the
shapes the opt-in detectors watch for (error bursts, repeated signatures,
token growth, duplicate side effects, compactions), because a purely healthy
stream would leave half the detectors idle.

Optional extras stay optional. The ML ensemble needs the ``ml`` extra and
semantic goal-drift needs the ``drift`` extra plus a fitted embedding
centroid; when either is unavailable the report names it under ``skipped``
instead of silently running a smaller set.

The monitor runs with ``fail_open=False`` on purpose. A soak that swallows a
detector exception would report a clean pass for a broken combination, so an
exception stops the run and surfaces as a traceback.
"""

from __future__ import annotations

import argparse
import statistics
import time
import tracemalloc
from collections import Counter

from snagline import Monitor
from snagline.baseline import BaselineProfile
from snagline.config import Config
from snagline.events import StepEvent, make_signature
from snagline.risk import FailureRisk

_TOOLS = ("search", "read_file", "edit_file", "run_tests", "fetch", "summarize")
_PIN = "0" * 64


def _make_event(i: int) -> StepEvent:
    """One deterministic synthetic step.

    Mostly healthy varied tool calls. Every 500-step stretch ends with a
    duplicate side effect, a 30-step stretch of one identical action (long
    enough for the loop, stall, and meltdown low-entropy paths), and a short
    error burst, so those paths do real work too. The
    config sets an episode token budget the stream crosses, so the
    token-runaway budget envelope fires its warning and breach. A
    compaction with its constraint re-confirmed lands
    every 1,000 steps.
    """
    timestamp = i * 0.05
    if i % 1000 == 999:
        return StepEvent(
            step_id=str(i),
            episode_id="soak",
            timestamp=timestamp,
            action_type="compaction",
            action_signature=make_signature("compaction", "soak", str(i // 1000)),
            metadata={"pinned": [_PIN]},
        )
    if i % 1000 == 0 and i > 0:
        return StepEvent(
            step_id=str(i),
            episode_id="soak",
            timestamp=timestamp,
            action_type="constraint_present",
            action_signature=make_signature("constraint_present", "soak", str(i)),
            metadata={"pin": _PIN},
        )
    phase = i % 500
    tool = _TOOLS[i % len(_TOOLS)]
    error = phase >= 490
    repeated = 460 <= phase < 490
    side_effect = phase in (450, 451)
    return StepEvent(
        step_id=str(i),
        episode_id="soak",
        timestamp=timestamp,
        action_type="tool_call",
        action_signature=make_signature(
            "tool_call",
            "charge" if side_effect else "search" if repeated else tool,
            "same" if repeated or side_effect else str(i),
        ),
        tool_name="charge" if side_effect else "search" if repeated else tool,
        latency_ms=100.0 + (i % 5),
        error=error,
        error_type="TimeoutError" if error else None,
        tokens_in=300 + (i % 7),
        tokens_out=80 + (i % 5),
        side_effect=side_effect,
    )


def _soak_config() -> Config:
    """Every opt-in detector on, window scaling on, fail-open off."""
    return Config(
        fail_open=False,
        loop_near_duplicate_enabled=True,
        loop_cycle_enabled=True,
        loop_stall_enabled=True,
        stagnation_enabled=True,
        goal_drift_enabled=True,
        token_runaway_enabled=True,
        meltdown_enabled=True,
        silent_abort_enabled=True,
        side_effect_guard_enabled=True,
        compaction_tripwire_enabled=True,
        window_scale_steps=250,
        max_window=2048,
        cusum_refit_every=1000,
        # Crossed partway through even a short run, so the budget envelope
        # warning and breach both dispatch to the sink.
        episode_token_budget=500_000,
    )


def _baseline() -> BaselineProfile:
    profile = BaselineProfile()
    for i in range(200):
        profile.add_event(_make_event(i))
    return profile


def _build_detectors(config: Config) -> tuple[list, list[str]]:
    """All shipped detectors, with optional extras guarded.

    Returns the detector list and the names skipped because an optional
    extra is not installed, so the report never claims coverage it did not
    run.
    """
    from snagline.detectors.compaction_tripwire import CompactionTripwireDetector
    from snagline.detectors.error_cascade import ErrorCascadeDetector
    from snagline.detectors.goal_drift import GoalDriftDetector
    from snagline.detectors.latency_anomaly import LatencyAnomalyDetector
    from snagline.detectors.loop import LoopDetector
    from snagline.detectors.meltdown import MeltdownDetector
    from snagline.detectors.side_effect_guard import SideEffectGuardDetector
    from snagline.detectors.silent_abort import SilentAbortDetector
    from snagline.detectors.stagnation import StagnationDetector
    from snagline.detectors.token_runaway import TokenRunawayDetector

    baseline = _baseline()
    detectors: list = [
        LoopDetector(config=config),
        ErrorCascadeDetector(config=config),
        LatencyAnomalyDetector(config=config),
        StagnationDetector(config=config),
        GoalDriftDetector(baseline=baseline, config=config),
        TokenRunawayDetector(config=config),
        MeltdownDetector(config=config),
        SilentAbortDetector(config=config),
        SideEffectGuardDetector(config=config),
        CompactionTripwireDetector(config=config),
    ]
    skipped: list[str] = []
    try:
        from snagline.ml.esn_ensemble import EsnCusumDetector

        detectors.append(EsnCusumDetector(baseline=baseline))
    except ImportError:
        # Only a missing extra is a skip. A broken detector that imports
        # fine but fails to construct should stop the soak, not pass it.
        skipped.append("EsnCusumDetector (ml extra not installed)")
    try:
        from snagline.drift.goal_drift import SemanticGoalDriftDetector

        # Needs a fitted embedding centroid, which a structural synthetic
        # baseline does not carry; without one it is inert by design, so
        # report it as skipped rather than counting it as covered.
        if baseline.embedding_centroid:
            detectors.append(SemanticGoalDriftDetector(baseline, config=config))
        else:
            skipped.append("SemanticGoalDriftDetector (no fitted embedding centroid)")
    except ImportError:
        skipped.append("SemanticGoalDriftDetector (drift extra not installed)")
    return detectors, skipped


class _CountingSink:
    """In-memory sink: counts risks by trigger, stores nothing else."""

    def __init__(self) -> None:
        self.count = 0
        self.by_trigger: Counter[str] = Counter()

    def emit(self, risk: FailureRisk) -> None:
        self.count += 1
        self.by_trigger[risk.trigger] += 1


def _percentile(ordered: list[float], fraction: float) -> float:
    index = min(len(ordered) - 1, int(fraction * len(ordered)))
    return ordered[index]


def run_soak(n: int = 100_000, block: int = 2_000) -> dict:
    """Ingest ``n`` deterministic steps through every detector together.

    Latency is timed per step (event construction included, the same full
    path the overhead benchmark headlines), so the median, p95, and p99
    are percentiles of individual steps and a slow step cannot hide inside
    a block average. The first ``block`` steps are discarded as warm-up
    when the run is longer than that. Peak memory is the tracemalloc
    peak over a separate leg of the same length, setup included, so the
    tracer does not distort the latency numbers and later state growth is
    not cut off.
    """
    if n < 1 or block < 1:
        raise ValueError(f"n and block must be >= 1, got n={n}, block={block}")
    config = _soak_config()
    detectors, skipped = _build_detectors(config)
    sink = _CountingSink()
    monitor = Monitor(detectors, [sink], fail_open=False, config=config)

    per_step_us: list[float] = []
    for i in range(n):
        t0 = time.perf_counter_ns()
        monitor.ingest(_make_event(i))
        per_step_us.append((time.perf_counter_ns() - t0) / 1_000)
    # Judge the finished episode too: the silent-abort completion check
    # only runs from end_episode, so without this its risks never count.
    monitor.end_episode("soak")
    if len(per_step_us) > block:
        per_step_us = per_step_us[block:]

    # Peak tracked memory on a separate leg with a fresh monitor, same
    # length as the latency leg. tracemalloc slows ingestion several-fold,
    # so running it during the latency leg would report the tracer's cost,
    # not the detectors'. Tracing starts before setup so detector and
    # monitor allocations count, and a caller who was already tracing keeps
    # their tracer: only stop what this run started.
    memory_steps = n
    started_tracing = not tracemalloc.is_tracing()
    if started_tracing:
        tracemalloc.start()
    try:
        memory_detectors, _ = _build_detectors(config)
        memory_monitor = Monitor(
            memory_detectors, [_CountingSink()], fail_open=False, config=config
        )
        for i in range(memory_steps):
            memory_monitor.ingest(_make_event(i))
        memory_monitor.end_episode("soak")
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if started_tracing:
            tracemalloc.stop()

    metrics = monitor.metrics()
    ordered = sorted(per_step_us)
    passed = (
        metrics["events_ingested"] == n
        and metrics["detector_errors"] == 0
        and metrics["sink_errors"] == 0
        and sink.count == metrics["risks_emitted"]
    )
    return {
        "n": n,
        "block": block,
        "detectors": [type(d).__name__ for d in detectors],
        "skipped": skipped,
        "latency_samples": len(per_step_us),
        "median_us": statistics.median(per_step_us),
        "p95_us": _percentile(ordered, 0.95),
        "p99_us": _percentile(ordered, 0.99),
        "peak_memory_bytes": peak,
        "memory_steps": memory_steps,
        "events_ingested": metrics["events_ingested"],
        "risks": metrics["risks_emitted"],
        "sink_risks": sink.count,
        "risks_by_trigger": dict(sorted(sink.by_trigger.items())),
        "detector_errors": metrics["detector_errors"],
        "sink_errors": metrics["sink_errors"],
        "passed": passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--block", type=int, default=2_000)
    args = parser.parse_args()

    stats = run_soak(n=args.steps, block=args.block)
    print("snagline soak benchmark")
    print(f"  steps          : {stats['n']}")
    print(f"  detectors      : {', '.join(stats['detectors'])}")
    for name in stats["skipped"]:
        print(f"  skipped        : {name}")
    print(f"  median         : {stats['median_us']:.2f} us/step")
    print(f"  p95            : {stats['p95_us']:.2f} us/step")
    print(f"  p99            : {stats['p99_us']:.2f} us/step")
    print(
        f"  peak memory    : {stats['peak_memory_bytes'] / 1e6:.2f} MB "
        f"(tracked, {stats['memory_steps']} steps)"
    )
    print(f"  risks          : {stats['risks']} {stats['risks_by_trigger']}")
    print(f"  detector errors: {stats['detector_errors']}")
    print(f"  sink errors    : {stats['sink_errors']}")
    print(f"  result         : {'PASS' if stats['passed'] else 'FAIL'}")
    if not stats["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
