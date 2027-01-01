"""Tests for the sidecar HTTP benchmark (issue #1347).

These pin the shape and failure behavior of the benchmark, not its timing
numbers: latency is machine-dependent, while the endpoint set, status
validation and bounded execution are contracts the script must keep.
"""

from __future__ import annotations

import pytest
from benchmarks import sidecar_http_benchmark as bench


def test_run_benchmark_covers_all_endpoints_with_bounded_iterations() -> None:
    stats = bench.run_benchmark(iterations=3)

    assert stats["iterations"] == 3
    assert stats["duration"] is None
    endpoints = [(row["method"], row["path"]) for row in stats["results"]]
    assert endpoints == [
        ("GET", "/health"),
        ("GET", "/metrics"),
        ("POST", "/events"),
        ("GET", "/risks"),
    ]
    for row in stats["results"]:
        assert row["requests"] == 3
        assert row["rps"] > 0
        assert row["mean_ms"] >= 0
        assert row["p50_ms"] <= row["p95_ms"] <= row["p99_ms"]


def test_run_benchmark_duration_mode_runs_at_least_one_request() -> None:
    stats = bench.run_benchmark(duration=0.05)

    assert stats["duration"] == 0.05
    assert stats["iterations"] is None
    assert len(stats["results"]) == 4
    for row in stats["results"]:
        assert row["requests"] >= 1
        assert row["rps"] > 0


def test_run_benchmark_rejects_invalid_mode_arguments() -> None:
    with pytest.raises(ValueError, match="either iterations or duration"):
        bench.run_benchmark(iterations=1, duration=0.1)
    with pytest.raises(ValueError, match="iterations must be positive"):
        bench.run_benchmark(iterations=0)
    with pytest.raises(ValueError, match="duration must be positive"):
        bench.run_benchmark(duration=0)
    with pytest.raises(ValueError, match="iterations must be an integer"):
        bench.run_benchmark(iterations=True)
    with pytest.raises(ValueError, match="iterations must be an integer"):
        bench.run_benchmark(iterations=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="duration must be a positive finite number"):
        bench.run_benchmark(duration=float("nan"))
    with pytest.raises(ValueError, match="duration must be a positive finite number"):
        bench.run_benchmark(duration=float("inf"))
    with pytest.raises(ValueError, match="duration must be a positive finite number"):
        bench.run_benchmark(duration=True)


def test_unexpected_status_fails_clearly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        bench,
        "_ENDPOINTS",
        (("GET", "/health", 201, False),),
    )

    with pytest.raises(bench.BenchmarkError, match=r"GET /health returned HTTP 200"):
        bench.run_benchmark(iterations=1)


def test_main_reports_benchmark_failure_with_nonzero_exit(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail(**kwargs: object) -> dict[str, object]:
        raise bench.BenchmarkError("GET /health returned HTTP 500")

    monkeypatch.setattr(bench, "run_benchmark", fail)

    assert bench.main(["--iterations", "1"]) == 1
    captured = capsys.readouterr()
    assert "sidecar HTTP benchmark failed" in captured.err
    assert "HTTP 500" in captured.err


def test_main_prints_summary_table(capsys: pytest.CaptureFixture[str]) -> None:
    assert bench.main(["--iterations", "2"]) == 0
    captured = capsys.readouterr()
    assert "snagline sidecar HTTP benchmark" in captured.out
    assert "GET /health" in captured.out
    assert "GET /metrics" in captured.out
    assert "POST /events" in captured.out
    assert "GET /risks" in captured.out
