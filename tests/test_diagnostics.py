from decimal import Decimal
from fractions import Fraction
from typing import Any

import pytest

from snagline.diagnostics import DiagnosticMetrics


def test_diagnostic_metrics_counters():
    metrics = DiagnosticMetrics()
    metrics.record_counter("step_count")
    metrics.record_counter("step_count", 2)
    assert metrics.counters["step_count"] == 3


@pytest.mark.parametrize("bad_name", ["", "   ", "\t", 123, None])
def test_record_counter_rejects_invalid_name(bad_name: Any) -> None:
    metrics = DiagnosticMetrics()
    with pytest.raises(ValueError, match="^metric name must be a non-empty string$"):
        metrics.record_counter(bad_name)
    assert metrics.counters == {}


def test_record_counter_preserves_finite_fractional_increment() -> None:
    metrics = DiagnosticMetrics()
    metrics.record_counter("steps", 2)

    # Fractional increments were already accepted at runtime before issue #913.
    metrics.record_counter("steps", 0.5)  # type: ignore[arg-type]

    assert metrics.counters["steps"] == 2.5


def test_diagnostic_metrics_timings():
    metrics = DiagnosticMetrics()
    metrics.record_timing("step_latency_ms", 12.5)
    metrics.record_timing("step_latency_ms", 18.0)
    assert len(metrics.timings["step_latency_ms"]) == 2


@pytest.mark.parametrize("bad_name", ["", "   ", "\t", 123, None])
def test_record_timing_rejects_invalid_name(bad_name: Any) -> None:
    metrics = DiagnosticMetrics()
    with pytest.raises(ValueError, match="^metric name must be a non-empty string$"):
        metrics.record_timing(bad_name, 1.0)
    assert metrics.timings == {}


@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf"), float("-inf")])
def test_diagnostic_metrics_rejects_invalid_timing(value: float) -> None:
    metrics = DiagnosticMetrics(max_samples=1)
    metrics.record_timing("latency", 0)
    with pytest.raises(
        ValueError, match="^timing value must be a non-negative finite number$"
    ):
        metrics.record_timing("latency", value)
    assert metrics.timings["latency"] == [0]


@pytest.mark.parametrize("bad", [True, False])
def test_record_timing_rejects_bool_value(bad: bool) -> None:
    metrics = DiagnosticMetrics()
    with pytest.raises(ValueError, match="timing value must be"):
        metrics.record_timing("latency", bad)
    assert metrics.timings.get("latency", []) == []


def test_diagnostic_metrics_ring_buffer_cap():
    metrics = DiagnosticMetrics(max_samples=3)
    for i in range(5):
        metrics.record_timing("latency", float(i))
    assert metrics.timings["latency"] == [2.0, 3.0, 4.0]


def test_diagnostic_metrics_percentile():
    metrics = DiagnosticMetrics()
    for val in [10.0, 20.0, 30.0, 40.0, 50.0]:
        metrics.record_timing("lat", val)
    assert metrics.percentile("lat", 50.0) == 30.0
    assert metrics.percentile("lat", 0.0) == 10.0
    assert metrics.percentile("lat", 100.0) == 50.0
    assert metrics.percentile("missing", 50.0) is None


@pytest.mark.parametrize("p", ["50", None, [50]])
def test_percentile_rejects_non_numeric_input(p: Any) -> None:
    metrics = DiagnosticMetrics()
    metrics.record_timing("latency", 10.0)
    assert metrics.percentile("latency", p) is None


def test_percentile_interpolates_fractional_input() -> None:
    metrics = DiagnosticMetrics()
    metrics.record_timing("latency", 10.0)
    metrics.record_timing("latency", 30.0)
    percentile: Any = Fraction(25, 2)
    assert metrics.percentile("latency", percentile) == 12.5


def test_diagnostic_metrics_percentile_rejects_bool() -> None:
    metrics = DiagnosticMetrics()
    for val in [10.0, 20.0, 30.0]:
        metrics.record_timing("latency", val)
    # bool is an int subclass, so True used to pass the range check as 1
    assert metrics.percentile("latency", True) is None
    assert metrics.percentile("latency", False) is None
    # int percentiles still compute
    assert metrics.percentile("latency", 1) == pytest.approx(10.2)
    assert metrics.percentile("latency", 0) == 10.0
    assert metrics.percentile("latency", 100) == 30.0


def test_diagnostic_metrics_invalid_max_samples():
    for invalid_val in [
        0,
        -1,
        -100,
        float("nan"),
        float("inf"),
        float("-inf"),
        3.14,
        True,
        False,
        "1000",
        None,
    ]:
        with pytest.raises(ValueError, match="max_samples must be a positive integer"):
            DiagnosticMetrics(max_samples=invalid_val)  # type: ignore


def test_diagnostic_metrics_valid_max_samples_boundary():
    metrics = DiagnosticMetrics(max_samples=1)
    metrics.record_timing("lat", 10.0)
    metrics.record_timing("lat", 20.0)
    assert metrics.timings["lat"] == [20.0]


@pytest.mark.parametrize(
    "bad", [float("nan"), float("inf"), float("-inf"), -1, True, False]
)
def test_record_counter_rejects_non_finite_or_negative_increment(bad) -> None:
    metrics = DiagnosticMetrics()
    metrics.record_counter("steps")
    with pytest.raises(ValueError, match="increment must be"):
        metrics.record_counter("steps", bad)
    metrics.record_counter("steps", 5)
    assert metrics.counters["steps"] == 6


@pytest.mark.parametrize("bad", [True, False])
def test_record_counter_rejects_bool_increment(bad: bool) -> None:
    metrics = DiagnosticMetrics()
    with pytest.raises(ValueError, match="increment must be"):
        metrics.record_counter("steps", bad)
    assert metrics.counters.get("steps", 0) == 0


@pytest.mark.parametrize("bad", ["5", None])
def test_diagnostic_metrics_reject_non_numeric_samples(bad: str | None) -> None:
    metrics = DiagnosticMetrics(max_samples=1)
    metrics.record_counter("steps", 2)
    metrics.record_timing("latency", 1.5)

    with pytest.raises(
        ValueError, match="^increment must be a non-negative finite number$"
    ):
        metrics.record_counter("steps", bad)  # type: ignore[arg-type]
    with pytest.raises(
        ValueError, match="^timing value must be a non-negative finite number$"
    ):
        metrics.record_timing("latency", bad)  # type: ignore[arg-type]

    assert metrics.counters["steps"] == 2
    assert metrics.timings["latency"] == [1.5]


def test_diagnostic_metrics_rejects_huge_integer_samples() -> None:
    metrics = DiagnosticMetrics()
    metrics.record_counter("steps", 2)
    metrics.record_timing("latency", 1.5)

    with pytest.raises(
        ValueError, match="^increment must be a non-negative finite number$"
    ):
        metrics.record_counter("steps", 10**400)
    with pytest.raises(
        ValueError, match="^timing value must be a non-negative finite number$"
    ):
        metrics.record_timing("latency", 10**400)

    assert metrics.counters["steps"] == 2
    assert metrics.timings["latency"] == [1.5]


@pytest.mark.parametrize("bad", [[], (), "invalid", 0, None])
def test_diagnostic_metrics_rejects_non_dict_counters(bad: Any) -> None:
    with pytest.raises(ValueError, match="counters must be a dict"):
        DiagnosticMetrics(counters=bad)


@pytest.mark.parametrize("bad", [[], (), "invalid", 0, None])
def test_diagnostic_metrics_rejects_non_dict_timings(bad: Any) -> None:
    with pytest.raises(ValueError, match="timings must be a dict"):
        DiagnosticMetrics(timings=bad)


def test_diagnostic_metrics_preserves_supplied_dicts() -> None:
    counters = {"steps": 2}
    timings = {"latency": [1.0]}
    metrics = DiagnosticMetrics(counters=counters, timings=timings)
    metrics.record_counter("steps")
    metrics.record_timing("latency", 2.0)
    assert counters == {"steps": 3}
    assert timings == {"latency": [1.0, 2.0]}


@pytest.mark.parametrize("name", ["", "  ", 123])
def test_diagnostic_metrics_rejects_invalid_initial_names(name: Any) -> None:
    with pytest.raises(ValueError, match="counters"):
        DiagnosticMetrics(counters={name: 1})
    with pytest.raises(ValueError, match="timings"):
        DiagnosticMetrics(timings={name: []})


@pytest.mark.parametrize(
    "bad", ["bad", True, -1, float("nan"), float("inf"), 10**400, Decimal("sNaN")]
)
def test_diagnostic_metrics_rejects_invalid_initial_samples(bad: Any) -> None:
    with pytest.raises(ValueError, match="counters"):
        DiagnosticMetrics(counters={"ok": 1, "steps": bad})
    with pytest.raises(ValueError, match="timings"):
        DiagnosticMetrics(timings={"latency": [0.5, bad]})


@pytest.mark.parametrize("series", ["bad", (1.5,), None])
def test_diagnostic_metrics_requires_initial_lists(series: Any) -> None:
    with pytest.raises(ValueError, match="timings"):
        DiagnosticMetrics(timings={"latency": series})


def test_diagnostic_metrics_accepts_initial_fraction_and_empty_series() -> None:
    counters: Any = {"steps": 0.5}
    metrics = DiagnosticMetrics(counters=counters, timings={"latency": []})
    metrics.record_counter("steps")
    metrics.record_timing("latency", 0.0)
    assert counters["steps"] == 1.5
    assert metrics.percentile("latency", 50) == 0.0
