# Inspect a risk span with OpenTelemetry

From a checkout, run the [example](../examples/otel_sink_example.py) with the core package installed.

```sh
python -m pip install -e .
python examples/otel_sink_example.py
```

The example sends one synthetic loop warning to an in-memory exporter and prints the span as JSON. It works offline with or without the OpenTelemetry SDK. Run it with `--help` to see the options without emitting a span.

## What leaves the process

The sink gives each `snagline.failure_risk` span six attributes.

| Attribute | Value in the example |
| --- | --- |
| `episode_id` | `example-1` |
| `step_id` | `step-3` |
| `trigger` | `loop` |
| `severity` | `warning` |
| `score` | `0.85` |
| `timestamp` | `1724600000.5` |

The risk's `detail`, prompts and tool payloads are omitted. Use opaque IDs because the sink passes identifiers through as supplied. Your SDK or collector may add its own resource metadata.

## Send the example to a collector

Install the extra and point the example at the collector's full OTLP/HTTP **traces** URL. The following command assumes a local collector listening on port 4318.

```sh
python -m pip install 'snagline[otel]'
python examples/otel_sink_example.py --endpoint http://localhost:4318/v1/traces
```

Look for `snagline.failure_risk` at the collector. If it is missing, check the logs. Setup can fail before the sink sends a request, and the example can still exit successfully.

## Connect an application

```python
from snagline.sinks.otel import OpenTelemetrySink

sink = OpenTelemetrySink(
    endpoint="http://localhost:4318/v1/traces",
    min_severity="warning",
)
# Call sink.emit(risk) with a FailureRisk from your application.
```

If your application already configures tracing, choose one of these alternatives.

| Constructor | What the sink uses |
| --- | --- |
| `OpenTelemetrySink(tracer=tracer)` | An existing tracer that starts spans. |
| `OpenTelemetrySink(tracer_provider=provider)` | A provider's `get_tracer` method. `provider=provider` is an alias. |
| `OpenTelemetrySink(exporter=exporter)` | A span exporter. With the SDK, the sink attaches a simple span processor. Without it, the exporter gets lightweight objects with `name` and `attributes`. |
| `OpenTelemetrySink()` | The process-global tracer. Delivery depends on the application's tracing setup. |

Set `min_severity` to skip risks below a threshold. Omit it to let all severities through. The sink resolves tracing on the first qualifying emission. It logs setup or export errors and lets the caller continue. If setup fails, construct a new sink after fixing the configuration. Invalid constructor arguments can still raise immediately.
