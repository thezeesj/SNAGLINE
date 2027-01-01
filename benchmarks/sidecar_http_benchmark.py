"""Sidecar HTTP throughput and latency benchmark (issue #1347).

Measures the in-process sidecar request path -- routing, body parsing, JSON
serialization, auth checks, metrics rendering and response writing -- across
``GET /health``, ``GET /metrics``, ``POST /events`` and ``GET /risks``.

Run directly::

    PYTHONPATH=src python3 benchmarks/sidecar_http_benchmark.py

or from an installed package::

    python3 benchmarks/sidecar_http_benchmark.py

The script is stdlib-only and binds the sidecar to an ephemeral localhost port
(port 0). It uses an in-memory no-op sink, so the default run is quiet and
bounded for CI-like environments. Choose either a fixed number of requests per
endpoint (``--iterations``) or a time budget per endpoint (``--duration``).
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import statistics
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

from snagline.config import Config
from snagline.events import StepEvent, make_signature
from snagline.monitor import Monitor
from snagline.risk import FailureRisk
from snagline.server.http_server import make_server

DEFAULT_ITERATIONS = 200
DEFAULT_HOST = "127.0.0.1"
DEFAULT_TIMEOUT_S = 10.0

_ENDPOINTS: tuple[tuple[str, str, int, bool], ...] = (
    ("GET", "/health", 200, False),
    ("GET", "/metrics", 200, False),
    ("POST", "/events", 202, True),
    ("GET", "/risks", 200, False),
)


class BenchmarkError(RuntimeError):
    """Raised when the sidecar returns an unexpected HTTP status code."""


class _NoopSink:
    """In-memory sink that discards risks so the benchmark stays quiet."""

    def emit(self, risk: FailureRisk) -> None:
        return None


def _event_payload(index: int) -> bytes:
    """Build one valid ``StepEvent`` JSON body for ``POST /events``."""
    event = StepEvent(
        step_id=f"bench-{index}",
        episode_id="sidecar-bench",
        timestamp=float(index + 1),
        action_type="tool_call",
        action_signature=make_signature("tool_call", "bench", str(index)),
        tool_name="bench",
        latency_ms=100.0,
    )
    payload = {
        "step_id": event.step_id,
        "episode_id": event.episode_id,
        "timestamp": event.timestamp,
        "action_type": event.action_type,
        "action_signature": event.action_signature,
        "tool_name": event.tool_name,
        "latency_ms": event.latency_ms,
    }
    return json.dumps(payload).encode("utf-8")


def _request(
    host: str,
    port: int,
    method: str,
    path: str,
    body: bytes | None,
    headers: dict[str, str],
) -> tuple[int, bytes]:
    connection = http.client.HTTPConnection(host, port, timeout=DEFAULT_TIMEOUT_S)
    try:
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        data = response.read()
        return response.status, data
    finally:
        connection.close()


def _percentile_ms(latencies: list[float], percentile: float) -> float:
    """Nearest-rank percentile in milliseconds."""
    ordered = sorted(latencies)
    index = math.ceil(percentile / 100.0 * len(ordered)) - 1
    index = max(0, min(len(ordered) - 1, index))
    return ordered[index] * 1000.0


def _measure_endpoint(
    host: str,
    port: int,
    method: str,
    path: str,
    expected_status: int,
    *,
    iterations: int | None,
    duration: float | None,
    payload_builder: Callable[[int], bytes] | None,
) -> dict[str, Any]:
    latencies: list[float] = []
    headers = {"Content-Type": "application/json"} if payload_builder else {}
    started = time.perf_counter()
    deadline = started + duration if duration is not None else None
    index = 0
    while True:
        if duration is None and iterations is not None and index >= iterations:
            break
        body = payload_builder(index) if payload_builder is not None else None
        t0 = time.perf_counter()
        status, response_body = _request(host, port, method, path, body, headers)
        t1 = time.perf_counter()
        if status != expected_status:
            detail = response_body[:200].decode("utf-8", errors="replace")
            raise BenchmarkError(
                f"{method} {path} returned HTTP {status} "
                f"(expected {expected_status}){': ' + detail if detail else ''}"
            )
        latencies.append(t1 - t0)
        index += 1
        if deadline is not None and time.perf_counter() >= deadline:
            break

    elapsed = time.perf_counter() - started
    requests = len(latencies)
    return {
        "method": method,
        "path": path,
        "requests": requests,
        "rps": requests / elapsed if elapsed > 0 else 0.0,
        "p50_ms": _percentile_ms(latencies, 50.0),
        "p95_ms": _percentile_ms(latencies, 95.0),
        "p99_ms": _percentile_ms(latencies, 99.0),
        "mean_ms": statistics.fmean(latencies) * 1000.0,
    }


def run_benchmark(
    iterations: int | None = None,
    duration: float | None = None,
    host: str = DEFAULT_HOST,
) -> dict[str, Any]:
    """Run sequential HTTP requests against an in-process sidecar.

    Pass ``iterations`` for a fixed request count per endpoint or ``duration``
    for a time budget per endpoint. With neither, the bounded default of
    ``DEFAULT_ITERATIONS`` requests per endpoint is used.
    """
    if iterations is not None and duration is not None:
        raise ValueError("specify either iterations or duration, not both")
    if duration is not None:
        if isinstance(duration, bool) or not isinstance(duration, (int, float)):
            raise ValueError("duration must be a positive finite number")
        if not math.isfinite(duration):
            raise ValueError("duration must be a positive finite number")
        if duration <= 0:
            raise ValueError("duration must be positive")
    else:
        if iterations is None:
            iterations = DEFAULT_ITERATIONS
        if isinstance(iterations, bool) or not isinstance(iterations, int):
            raise ValueError("iterations must be an integer")
        if iterations <= 0:
            raise ValueError("iterations must be positive")

    monitor = Monitor.default(config=Config(), sinks=[_NoopSink()])
    server = make_server(
        monitor,
        host=host,
        port=0,
        metrics_format="prometheus",
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = int(server.server_address[1])
        results: list[dict[str, Any]] = []
        for method, path, expected_status, needs_payload in _ENDPOINTS:
            results.append(
                _measure_endpoint(
                    host,
                    port,
                    method,
                    path,
                    expected_status,
                    iterations=iterations,
                    duration=duration,
                    payload_builder=_event_payload if needs_payload else None,
                )
            )
        return {
            "host": host,
            "port": port,
            "iterations": iterations,
            "duration": duration,
            "results": results,
        }
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=DEFAULT_TIMEOUT_S)


def format_summary(stats: dict[str, Any]) -> str:
    lines = [
        "snagline sidecar HTTP benchmark",
        f"  address: {stats['host']}:{stats['port']}",
    ]
    if stats["duration"] is not None:
        lines.append(f"  mode: duration={stats['duration']}s per endpoint")
    else:
        lines.append(f"  mode: iterations={stats['iterations']} per endpoint")
    lines.append("")
    header = (
        f"{'endpoint':<20} {'requests':>8} {'rps':>10} "
        f"{'p50 ms':>9} {'p95 ms':>9} {'p99 ms':>9}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for row in stats["results"]:
        endpoint = f"{row['method']} {row['path']}"
        lines.append(
            f"{endpoint:<20} {row['requests']:>8d} {row['rps']:>10.1f} "
            f"{row['p50_ms']:>9.3f} {row['p95_ms']:>9.3f} "
            f"{row['p99_ms']:>9.3f}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark the in-process SNAGLINE sidecar HTTP endpoints."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--iterations",
        type=int,
        default=None,
        help=(
            "requests per endpoint "
            f"(default: {DEFAULT_ITERATIONS} when --duration is not given)"
        ),
    )
    mode.add_argument(
        "--duration",
        type=float,
        default=None,
        help="time budget in seconds per endpoint",
    )
    args = parser.parse_args(argv)
    try:
        stats = run_benchmark(iterations=args.iterations, duration=args.duration)
    except (BenchmarkError, ValueError) as exc:
        print(f"snagline sidecar HTTP benchmark failed: {exc}", file=sys.stderr)
        return 1
    print(format_summary(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
