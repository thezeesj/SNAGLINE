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

"""Show the span a single synthetic risk produces, offline by default."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from importlib import import_module
from typing import Any


class MemoryExporter:
    """Accept SDK spans and the sink's lightweight spans without the SDK."""

    def __init__(self) -> None:
        self.spans: list[dict[str, object]] = []

    def export(self, spans: Sequence[Any]) -> None:
        for span in spans:
            self.spans.append({"name": span.name, "attributes": dict(span.attributes)})

    def shutdown(self) -> None:
        """The SDK calls this on exit. There is nothing to flush."""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--endpoint", help="Send the demo span to this OTLP/HTTP traces URL instead."
    )
    args = parser.parse_args()

    from snagline.risk import FailureRisk
    from snagline.sinks.otel import OpenTelemetrySink

    risk = FailureRisk(
        episode_id="example-1",
        step_id="step-3",
        score=0.85,
        severity="warning",
        trigger="loop",
        detail="This explanation stays in the process.",
        timestamp=1724600000.5,
    )
    if args.endpoint is not None:
        if not args.endpoint.strip():
            parser.error("--endpoint needs an OTLP/HTTP traces URL")
        try:
            import_module("opentelemetry.sdk.trace")
            import_module("opentelemetry.exporter.otlp.proto.http.trace_exporter")
        except ImportError:
            parser.error("OTLP export requires pip install 'snagline[otel]'")
        OpenTelemetrySink(endpoint=args.endpoint).emit(risk)
        print(
            "Check your collector for snagline.failure_risk and the logs for setup errors."
        )
        return

    exporter = MemoryExporter()
    OpenTelemetrySink(exporter=exporter, min_severity="warning").emit(risk)
    if not exporter.spans:
        parser.error("The in-memory exporter received no spans")
    print(json.dumps(exporter.spans, sort_keys=True))


if __name__ == "__main__":
    main()
