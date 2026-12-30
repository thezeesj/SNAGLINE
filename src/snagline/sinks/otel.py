# Copyright 2026 SNAGLINE contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Optional OpenTelemetry sink for ``FailureRisk`` alerts (issue #1319).

The core package stays zero-dependency: OpenTelemetry is imported lazily the
first time the sink emits, so importing this module never requires the optional
extra. A tracer, tracer provider or span exporter may be injected by the host;
otherwise the sink lazily builds one from an OTLP ``endpoint`` or uses the
process-global OpenTelemetry tracer. If OpenTelemetry (or its exporter) is
missing or setup fails, the sink logs once and becomes a no-op rather than
breaking the host agent.

Privacy: only the structural ``FailureRisk`` fields ``episode_id``, ``step_id``,
``trigger``, ``severity``, ``score`` and ``timestamp`` are exported. Detector
metadata, content and ``detail`` are never read (project.md §11).
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from snagline.risk import (
    SEVERITY_CRITICAL,
    SEVERITY_INFO,
    SEVERITY_WARNING,
    FailureRisk,
)
from snagline.sinks.base import (
    describe_destination,
    describe_failure,
    format_sink_repr,
    redacted_destination,
    validate_min_severity,
    validate_timeout,
)

logger = logging.getLogger("snagline")

_SPAN_NAME = "snagline.failure_risk"

_SEVERITY_ORDER = {
    SEVERITY_INFO: 0,
    SEVERITY_WARNING: 1,
    SEVERITY_CRITICAL: 2,
}


def _order(severity: str) -> int:
    return _SEVERITY_ORDER.get(severity, 1)


def _is_tracer(candidate: object) -> bool:
    return callable(getattr(candidate, "start_span", None)) or callable(
        getattr(candidate, "start_as_current_span", None)
    )


def _is_exporter(candidate: object) -> bool:
    return callable(getattr(candidate, "export", None))


def _is_provider(candidate: object) -> bool:
    return callable(getattr(candidate, "get_tracer", None))


def _structural_attributes(risk: FailureRisk) -> dict[str, object]:
    """Build the content-free attribute set exported for one risk."""
    return {
        "episode_id": risk.episode_id,
        "step_id": risk.step_id,
        "trigger": risk.trigger,
        "severity": risk.severity,
        "score": risk.score,
        "timestamp": risk.timestamp,
    }


def _load_global_tracer(service_name: str) -> Any:
    try:
        from opentelemetry import trace as trace_api
    except ImportError as exc:
        raise ImportError(
            "OpenTelemetrySink needs the 'opentelemetry-api' package; install "
            "the 'snagline[otel]' extra"
        ) from exc
    get_tracer = getattr(trace_api, "get_tracer", None)
    if not callable(get_tracer):
        raise ImportError("opentelemetry.trace.get_tracer is unavailable")
    return get_tracer(service_name)


def _load_sdk() -> tuple[Any, Any]:
    try:
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    except ImportError as exc:
        raise ImportError(
            "OpenTelemetrySink needs the 'opentelemetry-sdk' package; install "
            "the 'snagline[otel]' extra"
        ) from exc
    return TracerProvider, SimpleSpanProcessor


def _load_otlp_exporter() -> Any:
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )
    except ImportError:
        try:
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
                OTLPSpanExporter,
            )
        except ImportError as exc:
            raise ImportError(
                "OpenTelemetrySink needs an OTLP span exporter; install the "
                "'snagline[otel]' extra"
            ) from exc
    return OTLPSpanExporter


def _set_attributes(span: Any, attributes: dict[str, object]) -> None:
    set_attribute = getattr(span, "set_attribute", None)
    if callable(set_attribute):
        for key, value in attributes.items():
            set_attribute(key, value)
        return
    set_attributes = getattr(span, "set_attributes", None)
    if callable(set_attributes):
        set_attributes(attributes)


class _ExportSpan:
    """Minimal span-shaped object for an injected exporter without the SDK."""

    def __init__(self, name: str, attributes: dict[str, object]) -> None:
        self.name = name
        self.attributes = dict(attributes)


class OpenTelemetrySink:
    """Export each ``FailureRisk`` as a content-free OpenTelemetry span.

    ``endpoint``, ``tracer``, ``tracer_provider``/``provider`` and ``exporter``
    are all optional; with none supplied the process-global OpenTelemetry tracer
    is used lazily. Missing OpenTelemetry, a missing exporter or a broken
    exporter never raises out of ``emit()`` (fire-and-forget fail-open contract).
    """

    def __init__(
        self,
        endpoint: Any | None = None,
        *,
        service_name: str = "snagline",
        timeout: float = 2.0,
        min_severity: str | None = None,
        tracer: Any | None = None,
        tracer_provider: Any | None = None,
        provider: Any | None = None,
        exporter: Any | None = None,
    ) -> None:
        if endpoint is not None and not isinstance(endpoint, str):
            if _is_tracer(endpoint):
                if tracer is not None:
                    raise ValueError("pass either tracer or a positional tracer")
                tracer = endpoint
                endpoint = None
            elif _is_exporter(endpoint):
                if exporter is not None:
                    raise ValueError("pass either exporter or a positional exporter")
                exporter = endpoint
                endpoint = None
            elif _is_provider(endpoint):
                if tracer_provider is not None or provider is not None:
                    raise ValueError(
                        "pass either tracer_provider or a positional provider"
                    )
                tracer_provider = endpoint
                endpoint = None
            else:
                raise ValueError(
                    "endpoint must be a non-empty string; "
                    f"got {describe_destination(endpoint)}"
                )

        if not isinstance(service_name, str) or not service_name.strip():
            raise ValueError(
                "service_name must be a non-empty string; "
                f"got {describe_destination(service_name)}"
            )
        if endpoint is not None and (
            not isinstance(endpoint, str) or not endpoint.strip()
        ):
            raise ValueError(
                "endpoint must be a non-empty string; "
                f"got {describe_destination(endpoint)}"
            )
        validate_timeout(timeout)
        validate_min_severity(min_severity)
        if tracer is not None and not _is_tracer(tracer):
            raise ValueError(
                "tracer must provide a callable start_span or "
                "start_as_current_span method"
            )
        if exporter is not None and not _is_exporter(exporter):
            raise ValueError("exporter must provide a callable export method")
        if provider is not None:
            if tracer_provider is not None:
                raise ValueError("pass either provider or tracer_provider, not both")
            tracer_provider = provider
        if tracer_provider is not None and not _is_provider(tracer_provider):
            raise ValueError(
                "tracer_provider must provide a callable get_tracer method"
            )

        self._endpoint = endpoint
        self._service_name = service_name
        self._timeout = timeout
        self._min = min_severity
        self._tracer = tracer
        self._tracer_provider = tracer_provider
        self._exporter = exporter
        self._init_attempted = tracer is not None
        self._init_lock = threading.Lock()

    def __repr__(self) -> str:
        return format_sink_repr(
            "OpenTelemetrySink",
            service_name=self._service_name,
            endpoint=(
                redacted_destination(self._endpoint)
                if self._endpoint is not None
                else None
            ),
            min_severity=self._min,
        )

    def _build_otlp_exporter(self) -> Any:
        exporter_cls = _load_otlp_exporter()
        try:
            return exporter_cls(endpoint=self._endpoint, timeout=self._timeout)
        except TypeError:
            return exporter_cls(endpoint=self._endpoint)

    def _build_sdk_tracer(self, exporter: Any) -> Any:
        provider_cls, processor_cls = _load_sdk()
        provider_obj = provider_cls()
        provider_obj.add_span_processor(processor_cls(exporter))
        return provider_obj.get_tracer(self._service_name)

    def _resolve_tracer(self) -> Any | None:
        if self._tracer is not None:
            return self._tracer
        with self._init_lock:
            if self._tracer is not None:
                return self._tracer
            if self._init_attempted:
                return None
            self._init_attempted = True
            try:
                if self._exporter is not None:
                    try:
                        self._tracer = self._build_sdk_tracer(self._exporter)
                    except ImportError:
                        # An injected exporter is still useful without the SDK:
                        # hand it one span-shaped object per risk, fail-open.
                        self._tracer = self
                elif self._tracer_provider is not None:
                    self._tracer = self._tracer_provider.get_tracer(self._service_name)
                elif self._endpoint is not None:
                    self._tracer = self._build_sdk_tracer(self._build_otlp_exporter())
                else:
                    self._tracer = _load_global_tracer(self._service_name)
            except ImportError as exc:
                logger.warning(
                    "snagline OpenTelemetry sink unavailable (%s); install the "
                    "'snagline[otel]' extra; ignoring alerts (fail-open)",
                    describe_failure(exc),
                )
                self._tracer = None
            except Exception as exc:
                logger.warning(
                    "snagline OpenTelemetry sink setup failed (%s); ignoring "
                    "alerts (fail-open)",
                    describe_failure(exc),
                )
                self._tracer = None
            return self._tracer

    def _start_span(self, start_span: Any, attributes: dict[str, object]) -> Any:
        try:
            return start_span(_SPAN_NAME, attributes=attributes)
        except TypeError:
            return start_span(_SPAN_NAME)

    def _export(self, tracer: Any, attributes: dict[str, object]) -> None:
        if tracer is self and self._exporter is not None:
            self._exporter.export([_ExportSpan(_SPAN_NAME, attributes)])
            return
        start_span = getattr(tracer, "start_span", None)
        if callable(start_span):
            span = self._start_span(start_span, attributes)
            try:
                _set_attributes(span, attributes)
            finally:
                end = getattr(span, "end", None)
                if callable(end):
                    end()
            return
        start_as_current_span = getattr(tracer, "start_as_current_span", None)
        if callable(start_as_current_span):
            try:
                context = start_as_current_span(_SPAN_NAME, attributes=attributes)
            except TypeError:
                context = start_as_current_span(_SPAN_NAME)
            with context as span:
                _set_attributes(span, attributes)
            return
        raise TypeError("tracer does not provide start_span")

    def emit(self, risk: FailureRisk) -> None:
        if self._min is not None and _order(risk.severity) < _order(self._min):
            return
        try:
            tracer = self._resolve_tracer()
            if tracer is None:
                return
            self._export(tracer, _structural_attributes(risk))
        except Exception as exc:
            logger.warning(
                "snagline OpenTelemetry sink export failed (%s); ignoring (fail-open)",
                describe_failure(exc),
            )
