"""Tests for the optional OpenTelemetry sink (issue #1319).

All tests use lightweight stubs and never require OpenTelemetry to be
installed, keeping the default CI dependency-free.
"""

from __future__ import annotations

import logging
import sys
import types
from typing import Any

import pytest

from snagline.risk import FailureRisk
from snagline.sinks.otel import OpenTelemetrySink

EXACT_KEYS = {"episode_id", "step_id", "trigger", "severity", "score", "timestamp"}


class _Span:
    def __init__(self, name: str, attributes: dict[str, object]) -> None:
        self.name = name
        self.attributes: dict[str, object] = dict(attributes)
        self.ended = False

    def set_attribute(self, key: str, value: object) -> None:
        self.attributes[key] = value

    def end(self) -> None:
        self.ended = True


class _Tracer:
    def __init__(self, fail: bool = False) -> None:
        self.spans: list[_Span] = []
        self.fail = fail

    def start_span(self, name: str, attributes: dict[str, object] | None = None) -> Any:
        if self.fail:
            raise RuntimeError("exporter exploded")
        span = _Span(name, attributes or {})
        self.spans.append(span)
        return span


class _Exporter:
    def __init__(self, fail: bool = False) -> None:
        self.spans: list[Any] = []
        self.fail = fail

    def export(self, spans: list[Any]) -> None:
        if self.fail:
            raise RuntimeError("export failed")
        self.spans.extend(spans)

    def shutdown(self) -> None:
        """Allow the optional SDK to close this test exporter at interpreter exit."""


class _Provider:
    def __init__(self, tracer: Any | None = None, fail: bool = False) -> None:
        self.tracer = tracer if tracer is not None else _Tracer()
        self.fail = fail
        self.requested: list[str] = []

    def get_tracer(self, name: str) -> Any:
        self.requested.append(name)
        if self.fail:
            raise RuntimeError("provider broken")
        return self.tracer


def _risk(**overrides: Any) -> FailureRisk:
    fields: dict[str, Any] = {
        "episode_id": "ep-1",
        "step_id": "step-7",
        "score": 0.85,
        "trigger": "loop",
        "detail": "sensitive detail that must not be exported",
        "timestamp": 1724600000.5,
    }
    fields.update(overrides)
    return FailureRisk(**fields)


def test_import_and_construction_work_without_opentelemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "opentelemetry", None)
    sink = OpenTelemetrySink()
    assert "OpenTelemetrySink" in repr(sink)


def test_emit_exports_structural_attributes_via_tracer() -> None:
    tracer = _Tracer()
    sink = OpenTelemetrySink(tracer=tracer)
    risk = _risk()
    sink.emit(risk)
    assert len(tracer.spans) == 1
    span = tracer.spans[0]
    assert span.name == "snagline.failure_risk"
    assert span.ended is True
    assert set(span.attributes) == EXACT_KEYS
    assert span.attributes["episode_id"] == "ep-1"
    assert span.attributes["step_id"] == "step-7"
    assert span.attributes["trigger"] == "loop"
    assert span.attributes["severity"] == "critical"
    assert span.attributes["score"] == 0.85
    assert span.attributes["timestamp"] == 1724600000.5


def test_payload_is_content_free() -> None:
    tracer = _Tracer()
    sink = OpenTelemetrySink(tracer=tracer)
    sink.emit(_risk(detail="TOP-SECRET-PROMPT-CONTENT"))
    attributes = tracer.spans[0].attributes
    assert set(attributes) == EXACT_KEYS
    assert "detail" not in attributes
    assert all("TOP-SECRET" not in str(value) for value in attributes.values())


def test_missing_optional_dependency_is_fail_open(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    for name in (
        "opentelemetry",
        "opentelemetry.trace",
        "opentelemetry.sdk",
        "opentelemetry.sdk.trace",
        "opentelemetry.sdk.trace.export",
        "opentelemetry.exporter",
    ):
        monkeypatch.setitem(sys.modules, name, None)
    sink = OpenTelemetrySink()
    with caplog.at_level(logging.WARNING, logger="snagline"):
        sink.emit(_risk())  # must not raise
    assert any("OpenTelemetry" in rec.message for rec in caplog.records)
    assert any("snagline[otel]" in rec.message for rec in caplog.records)
    # A second emit is a quiet no-op, not another warning.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="snagline"):
        sink.emit(_risk())
    assert caplog.records == []


def test_exporter_error_during_emit_is_swallowed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sink = OpenTelemetrySink(tracer=_Tracer(fail=True))
    with caplog.at_level(logging.WARNING, logger="snagline"):
        sink.emit(_risk())  # must not raise
    assert any("export failed" in rec.message for rec in caplog.records)


def test_exporter_error_via_injected_exporter_is_swallowed(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setitem(sys.modules, "opentelemetry", None)
    monkeypatch.setitem(sys.modules, "opentelemetry.sdk", None)
    monkeypatch.setitem(sys.modules, "opentelemetry.sdk.trace", None)
    monkeypatch.setitem(sys.modules, "opentelemetry.sdk.trace.export", None)
    exporter = _Exporter(fail=True)
    sink = OpenTelemetrySink(exporter=exporter)
    with caplog.at_level(logging.WARNING, logger="snagline"):
        sink.emit(_risk())  # must not raise
    assert any("export failed" in rec.message for rec in caplog.records)


def test_injected_exporter_exports_span_without_sdk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "opentelemetry", None)
    monkeypatch.setitem(sys.modules, "opentelemetry.sdk", None)
    monkeypatch.setitem(sys.modules, "opentelemetry.sdk.trace", None)
    monkeypatch.setitem(sys.modules, "opentelemetry.sdk.trace.export", None)
    exporter = _Exporter()
    sink = OpenTelemetrySink(exporter=exporter)
    sink.emit(_risk())
    assert len(exporter.spans) == 1
    span = exporter.spans[0]
    assert span.name == "snagline.failure_risk"
    assert set(span.attributes) == EXACT_KEYS


def test_provider_error_during_setup_is_fail_open(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sink = OpenTelemetrySink(tracer_provider=_Provider(fail=True))
    with caplog.at_level(logging.WARNING, logger="snagline"):
        sink.emit(_risk())  # must not raise
    assert any("setup failed" in rec.message for rec in caplog.records)


def test_provider_used_for_lazy_tracer() -> None:
    tracer = _Tracer()
    provider = _Provider(tracer=tracer)
    sink = OpenTelemetrySink(provider=provider, service_name="checkout")
    sink.emit(_risk())
    assert provider.requested == ["checkout"]
    assert len(tracer.spans) == 1


def test_min_severity_filters_emits() -> None:
    tracer = _Tracer()
    sink = OpenTelemetrySink(tracer=tracer, min_severity="warning")
    sink.emit(_risk(score=0.2))  # info
    sink.emit(_risk(score=0.85))  # critical
    assert len(tracer.spans) == 1
    assert tracer.spans[0].attributes["severity"] == "critical"


@pytest.mark.parametrize("service_name", ["", "   ", None, 42, b"snagline"])
def test_invalid_service_name_rejected(service_name: Any) -> None:
    with pytest.raises(ValueError, match="service_name"):
        OpenTelemetrySink(service_name=service_name)


@pytest.mark.parametrize("endpoint", ["", "   ", 42, b"http://localhost"])
def test_invalid_endpoint_rejected(endpoint: Any) -> None:
    with pytest.raises(ValueError, match="endpoint"):
        OpenTelemetrySink(endpoint=endpoint)


@pytest.mark.parametrize(
    "timeout",
    [0.0, -1.0, float("nan"), float("inf"), True, False, "2", None],
)
def test_invalid_timeout_rejected(timeout: Any) -> None:
    with pytest.raises(ValueError, match="timeout must be"):
        OpenTelemetrySink(timeout=timeout)


def test_invalid_min_severity_rejected() -> None:
    with pytest.raises(ValueError, match="invalid min_severity"):
        OpenTelemetrySink(min_severity="fatal")


@pytest.mark.parametrize("collaborator", [object(), 42, "tracer"])
def test_invalid_tracer_rejected(collaborator: Any) -> None:
    with pytest.raises(ValueError, match="tracer must provide"):
        OpenTelemetrySink(tracer=collaborator)


@pytest.mark.parametrize("collaborator", [object(), 42, "exporter"])
def test_invalid_exporter_rejected(collaborator: Any) -> None:
    with pytest.raises(ValueError, match="exporter must provide"):
        OpenTelemetrySink(exporter=collaborator)


@pytest.mark.parametrize("collaborator", [object(), 42, "provider"])
def test_invalid_provider_rejected(collaborator: Any) -> None:
    with pytest.raises(ValueError, match="tracer_provider must provide"):
        OpenTelemetrySink(tracer_provider=collaborator)


def test_both_provider_aliases_rejected() -> None:
    with pytest.raises(ValueError, match="either provider or tracer_provider"):
        OpenTelemetrySink(provider=_Provider(), tracer_provider=_Provider())


def test_repr_redacts_endpoint_credentials() -> None:
    sink = OpenTelemetrySink(endpoint="https://user:pass@collector.example/v1")
    assert "pass" not in repr(sink)
    assert "collector.example" in repr(sink)


def _register_fake_module(
    monkeypatch: pytest.MonkeyPatch, name: str, attrs: dict[str, Any]
) -> types.ModuleType:
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)
    parent_name, _, child = name.rpartition(".")
    if parent_name:
        parent = sys.modules.get(parent_name)
        if parent is not None:
            setattr(parent, child, module)
    return module


def test_global_tracer_loaded_lazily(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracer = _Tracer()
    trace_module = types.ModuleType("opentelemetry.trace")
    requested: list[str] = []

    def get_tracer(name: str) -> Any:
        requested.append(name)
        return tracer

    trace_module.get_tracer = get_tracer  # type: ignore[attr-defined]
    package = types.ModuleType("opentelemetry")
    package.trace = trace_module  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "opentelemetry", package)
    monkeypatch.setitem(sys.modules, "opentelemetry.trace", trace_module)

    sink = OpenTelemetrySink(service_name="svc")
    sink.emit(_risk())
    assert requested == ["svc"]
    assert len(tracer.spans) == 1


def test_endpoint_builds_sdk_tracer_and_exporter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracer = _Tracer()
    created: dict[str, Any] = {}

    class FakeProvider:
        def add_span_processor(self, processor: Any) -> None:
            created["processor"] = processor

        def get_tracer(self, name: str) -> Any:
            created["service_name"] = name
            return tracer

    class FakeProcessor:
        def __init__(self, exporter: Any) -> None:
            self.exporter = exporter
            created["exporter"] = exporter

    class FakeExporter:
        def __init__(self, endpoint: str, timeout: float = 0.0) -> None:
            self.endpoint = endpoint
            self.timeout = timeout

    sdk = _register_fake_module(monkeypatch, "opentelemetry.sdk", {})
    _register_fake_module(monkeypatch, "opentelemetry", {"sdk": sdk})
    trace_sdk = _register_fake_module(
        monkeypatch, "opentelemetry.sdk.trace", {"TracerProvider": FakeProvider}
    )
    sdk.trace = trace_sdk  # type: ignore[attr-defined]
    export_sdk = _register_fake_module(
        monkeypatch,
        "opentelemetry.sdk.trace.export",
        {"SimpleSpanProcessor": FakeProcessor},
    )
    trace_sdk.export = export_sdk  # type: ignore[attr-defined]
    exporter_mod = _register_fake_module(
        monkeypatch,
        "opentelemetry.exporter.otlp.proto.http.trace_exporter",
        {"OTLPSpanExporter": FakeExporter},
    )
    _register_fake_module(monkeypatch, "opentelemetry.exporter", {})
    _register_fake_module(monkeypatch, "opentelemetry.exporter.otlp", {})
    _register_fake_module(monkeypatch, "opentelemetry.exporter.otlp.proto", {})
    _register_fake_module(
        monkeypatch,
        "opentelemetry.exporter.otlp.proto.http",
        {"trace_exporter": exporter_mod},
    )

    sink = OpenTelemetrySink(
        endpoint="https://collector.example/v1/traces",
        timeout=3.0,
        service_name="checkout",
    )
    sink.emit(_risk())
    assert created["service_name"] == "checkout"
    assert created["exporter"].endpoint == "https://collector.example/v1/traces"
    assert created["exporter"].timeout == 3.0
    assert len(tracer.spans) == 1
    assert tracer.spans[0].attributes["trigger"] == "loop"


def test_endpoint_exporter_constructor_without_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracer = _Tracer()
    created: dict[str, Any] = {}

    class FakeProvider:
        def add_span_processor(self, processor: Any) -> None:
            pass

        def get_tracer(self, name: str) -> Any:
            return tracer

    class FakeProcessor:
        def __init__(self, exporter: Any) -> None:
            created["exporter"] = exporter

    class FakeExporter:
        def __init__(self, endpoint: str) -> None:
            self.endpoint = endpoint

    sdk = _register_fake_module(monkeypatch, "opentelemetry.sdk", {})
    _register_fake_module(monkeypatch, "opentelemetry", {"sdk": sdk})
    trace_sdk = _register_fake_module(
        monkeypatch, "opentelemetry.sdk.trace", {"TracerProvider": FakeProvider}
    )
    sdk.trace = trace_sdk  # type: ignore[attr-defined]
    export_sdk = _register_fake_module(
        monkeypatch,
        "opentelemetry.sdk.trace.export",
        {"SimpleSpanProcessor": FakeProcessor},
    )
    trace_sdk.export = export_sdk  # type: ignore[attr-defined]
    exporter_mod = _register_fake_module(
        monkeypatch,
        "opentelemetry.exporter.otlp.proto.http.trace_exporter",
        {"OTLPSpanExporter": FakeExporter},
    )
    _register_fake_module(monkeypatch, "opentelemetry.exporter", {})
    _register_fake_module(monkeypatch, "opentelemetry.exporter.otlp", {})
    _register_fake_module(monkeypatch, "opentelemetry.exporter.otlp.proto", {})
    _register_fake_module(
        monkeypatch,
        "opentelemetry.exporter.otlp.proto.http",
        {"trace_exporter": exporter_mod},
    )

    sink = OpenTelemetrySink(endpoint="https://collector.example/v1/traces")
    sink.emit(_risk())
    assert created["exporter"].endpoint == "https://collector.example/v1/traces"
    assert len(tracer.spans) == 1


class _ContextTracer:
    def __init__(self) -> None:
        self.spans: list[_Span] = []

    def start_as_current_span(
        self, name: str, attributes: dict[str, object] | None = None
    ) -> Any:
        import contextlib

        @contextlib.contextmanager
        def _cm() -> Any:
            span = _Span(name, attributes or {})
            self.spans.append(span)
            yield span

        return _cm()


class _SetAttributesSpan:
    def __init__(self, name: str, attributes: dict[str, object]) -> None:
        self.name = name
        self.attributes = dict(attributes)

    def set_attributes(self, attributes: dict[str, object]) -> None:
        self.attributes.update(attributes)


class _SetAttributesTracer:
    def __init__(self) -> None:
        self.spans: list[_SetAttributesSpan] = []

    def start_span(
        self, name: str, attributes: dict[str, object] | None = None
    ) -> _SetAttributesSpan:
        span = _SetAttributesSpan(name, attributes or {})
        self.spans.append(span)
        return span


def test_tracer_with_only_start_as_current_span_exports() -> None:
    tracer = _ContextTracer()
    sink = OpenTelemetrySink(tracer=tracer)
    sink.emit(_risk())
    assert len(tracer.spans) == 1
    assert set(tracer.spans[0].attributes) == EXACT_KEYS


def test_span_with_set_attributes_receives_payload() -> None:
    tracer = _SetAttributesTracer()
    sink = OpenTelemetrySink(tracer=tracer)
    sink.emit(_risk())
    assert len(tracer.spans) == 1
    assert tracer.spans[0].attributes["episode_id"] == "ep-1"


def test_positional_tracer_provider_exporter_and_endpoint() -> None:
    tracer = _Tracer()
    OpenTelemetrySink(tracer).emit(_risk())
    assert len(tracer.spans) == 1

    exporter = _Exporter()
    OpenTelemetrySink(exporter).emit(_risk())
    assert len(exporter.spans) == 1

    provider = _Provider()
    OpenTelemetrySink(provider).emit(_risk())
    assert len(provider.requested) == 1

    endpoint_sink = OpenTelemetrySink("https://collector.example/v1/traces")
    assert endpoint_sink._endpoint == "https://collector.example/v1/traces"


def test_positional_conflicts_rejected() -> None:
    tracer = _Tracer()
    exporter = _Exporter()
    provider = _Provider()
    with pytest.raises(ValueError, match="positional tracer"):
        OpenTelemetrySink(tracer, tracer=tracer)
    with pytest.raises(ValueError, match="positional exporter"):
        OpenTelemetrySink(exporter, exporter=exporter)
    with pytest.raises(ValueError, match="positional provider"):
        OpenTelemetrySink(provider, provider=provider)


def test_non_callable_positional_endpoint_rejected() -> None:
    with pytest.raises(ValueError, match="endpoint must be"):
        OpenTelemetrySink(object())


def test_global_tracer_without_get_tracer_is_fail_open(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    trace_module = types.ModuleType("opentelemetry.trace")
    package = types.ModuleType("opentelemetry")
    package.trace = trace_module  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "opentelemetry", package)
    monkeypatch.setitem(sys.modules, "opentelemetry.trace", trace_module)
    sink = OpenTelemetrySink()
    with caplog.at_level(logging.WARNING, logger="snagline"):
        sink.emit(_risk())
    assert any("unavailable" in rec.message for rec in caplog.records)


def test_grpc_exporter_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracer = _Tracer()
    created: dict[str, Any] = {}

    class FakeProvider:
        def add_span_processor(self, processor: Any) -> None:
            pass

        def get_tracer(self, name: str) -> Any:
            return tracer

    class FakeProcessor:
        def __init__(self, exporter: Any) -> None:
            created["exporter"] = exporter

    class FakeGrpcExporter:
        def __init__(self, endpoint: str, timeout: float = 0.0) -> None:
            self.endpoint = endpoint

    sdk = _register_fake_module(monkeypatch, "opentelemetry.sdk", {})
    _register_fake_module(monkeypatch, "opentelemetry", {"sdk": sdk})
    trace_sdk = _register_fake_module(
        monkeypatch, "opentelemetry.sdk.trace", {"TracerProvider": FakeProvider}
    )
    sdk.trace = trace_sdk  # type: ignore[attr-defined]
    export_sdk = _register_fake_module(
        monkeypatch,
        "opentelemetry.sdk.trace.export",
        {"SimpleSpanProcessor": FakeProcessor},
    )
    trace_sdk.export = export_sdk  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "opentelemetry.exporter.otlp.proto.http.trace_exporter", None
    )
    grpc_mod = _register_fake_module(
        monkeypatch,
        "opentelemetry.exporter.otlp.proto.grpc.trace_exporter",
        {"OTLPSpanExporter": FakeGrpcExporter},
    )
    _register_fake_module(monkeypatch, "opentelemetry.exporter", {})
    _register_fake_module(monkeypatch, "opentelemetry.exporter.otlp", {})
    _register_fake_module(monkeypatch, "opentelemetry.exporter.otlp.proto", {})
    _register_fake_module(
        monkeypatch,
        "opentelemetry.exporter.otlp.proto.grpc",
        {"trace_exporter": grpc_mod},
    )

    sink = OpenTelemetrySink(endpoint="https://collector.example:4317")
    sink.emit(_risk())
    assert created["exporter"].endpoint == "https://collector.example:4317"


def test_missing_exporter_with_endpoint_is_fail_open(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    for name in (
        "opentelemetry",
        "opentelemetry.sdk",
        "opentelemetry.sdk.trace",
        "opentelemetry.sdk.trace.export",
        "opentelemetry.exporter",
        "opentelemetry.exporter.otlp",
        "opentelemetry.exporter.otlp.proto",
        "opentelemetry.exporter.otlp.proto.http",
        "opentelemetry.exporter.otlp.proto.http.trace_exporter",
        "opentelemetry.exporter.otlp.proto.grpc",
        "opentelemetry.exporter.otlp.proto.grpc.trace_exporter",
    ):
        monkeypatch.setitem(sys.modules, name, None)
    sink = OpenTelemetrySink(endpoint="https://collector.example/v1/traces")
    with caplog.at_level(logging.WARNING, logger="snagline"):
        sink.emit(_risk())
    assert any("unavailable" in rec.message for rec in caplog.records)
