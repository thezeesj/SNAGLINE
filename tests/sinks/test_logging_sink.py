"""Tests for the structured JSON-lines logging sink (issue #99).

Every emitted line must parse as JSON with exactly seven structural keys,
escaping must survive hostile detail strings, serialization failures must
fail open, and a healthy agent stream must stay completely silent.
"""

from __future__ import annotations

import io
import json
import logging

import pytest

from snagline.config import Config
from snagline.events import StepEvent, make_signature
from snagline.monitor import Monitor
from snagline.risk import FailureRisk
from snagline.sinks import LoggingSink
from snagline.sinks.logging_sink import JsonRiskFormatter

EXACT_KEYS = {"ts", "episode_id", "step_id", "trigger", "severity", "score", "detail"}
SORTED_KEYS = ["detail", "episode_id", "score", "severity", "step_id", "trigger", "ts"]


class _Cap(logging.Handler):
    """Minimal capturing handler: collects records, formats nothing."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _capture_logger() -> tuple[logging.Logger, _Cap]:
    lg = logging.getLogger("snagline.test.logging_sink")
    cap = _Cap()
    lg.addHandler(cap)
    return lg, cap


def _risk(**overrides) -> FailureRisk:
    fields: dict = {
        "episode_id": "ep-99",
        "step_id": "step-7",
        "score": 0.85,  # >= 0.8 maps to "critical" per risk.py's documented rule
        "trigger": "loop",
        "detail": "signature repeated 3x in window",
        "timestamp": 1724600000.5,
    }
    fields.update(overrides)
    return FailureRisk(**fields)


def _event(step_id: int, sig: str) -> StepEvent:
    return StepEvent(
        step_id=str(step_id),
        episode_id="ep",
        timestamp=float(step_id),
        action_type="tool_call",
        action_signature=sig,
    )


def test_emit_produces_exactly_one_parseable_line_with_exact_keys():
    lg, cap = _capture_logger()
    try:
        sink = LoggingSink(logger=lg)
        sink.emit(_risk())
    finally:
        lg.removeHandler(cap)
    assert len(cap.records) == 1
    line = cap.records[0].getMessage()
    payload = json.loads(line)  # raises the test if not parseable
    assert set(payload.keys()) == EXACT_KEYS
    assert len(payload) == 7


def test_output_is_single_line_sorted_and_compact():
    lg, cap = _capture_logger()
    try:
        sink = LoggingSink(logger=lg)
        sink.emit(_risk(detail="plain"))
    finally:
        lg.removeHandler(cap)
    line = cap.records[0].getMessage()
    # One line only: no raw newline may leak into the stream.
    assert "\n" not in line
    # sort_keys=True: key order is alphabetical regardless of dict insertion.
    pairs = json.loads(line, object_pairs_hook=list)
    assert [key for key, _ in pairs] == SORTED_KEYS
    # Compact separators: no whitespace padding between items or keys.
    assert ", " not in line
    assert ": " not in line


def test_hostile_detail_round_trips_through_json():
    hostile = 'quote " backslash \\ newline\n tab\t unicode café 日本語'
    lg, cap = _capture_logger()
    try:
        sink = LoggingSink(logger=lg)
        sink.emit(_risk(detail=hostile))
    finally:
        lg.removeHandler(cap)
    line = cap.records[0].getMessage()
    assert "\n" not in line  # escaped as \\n, never a literal break
    assert json.loads(line)["detail"] == hostile
    # ensure_ascii=False: non-ASCII characters are emitted raw, not \\uXXXX.
    assert "café" in line


def test_severity_and_trigger_match_the_input_risk():
    lg, cap = _capture_logger()
    try:
        sink = LoggingSink(logger=lg)
        # Score < 0.5 derives severity "info"; 0.85 derives "critical".
        sink.emit(_risk(trigger="error_cascade", score=0.3))
        sink.emit(_risk())
    finally:
        lg.removeHandler(cap)
    assert len(cap.records) == 2
    first = json.loads(cap.records[0].getMessage())
    second = json.loads(cap.records[1].getMessage())
    assert first["trigger"] == "error_cascade"
    assert first["severity"] == "info"
    assert first["score"] == 0.3
    assert second["trigger"] == "loop"
    assert second["severity"] == "critical"
    assert second["ts"] == 1724600000.5


def test_formatter_sabotage_swallowed_with_plain_fallback(monkeypatch):
    lg, cap = _capture_logger()

    def _boom(*args, **kwargs):
        raise RuntimeError("formatter sabotaged")

    monkeypatch.setattr("snagline.sinks.logging_sink.json.dumps", _boom)
    try:
        sink = LoggingSink(logger=lg)
        sink.emit(_risk())  # must not raise, even with dumps broken
    finally:
        lg.removeHandler(cap)
    assert len(cap.records) == 1
    fallback = cap.records[0].getMessage()
    # Plain structural fallback, ids only, clearly marked as non-JSON.
    assert fallback.startswith("snagline risk (json encoding failed)")
    assert "ep-99" in fallback
    assert "step-7" in fallback
    with pytest.raises(ValueError):
        json.loads(fallback)


def test_custom_broken_formatter_never_propagates():
    class _Broken:
        def render(self, risk: FailureRisk) -> str:
            raise RuntimeError("broken custom formatter")

    lg, cap = _capture_logger()
    try:
        sink = LoggingSink(logger=lg)
        sink._formatter = _Broken()  # type: ignore[assignment]
        sink.emit(_risk())  # fail-open: swallowed, alert dropped
    finally:
        lg.removeHandler(cap)
    assert cap.records == []


def test_default_logger_is_named_snagline(caplog):
    sink = LoggingSink()
    with caplog.at_level(logging.WARNING, logger="snagline"):
        sink.emit(_risk())
    assert caplog.records[-1].name == "snagline"


def test_sink_exported_from_sinks_package():
    # Both import paths must resolve to the same class.
    from snagline.sinks.logging_sink import LoggingSink as Direct

    assert LoggingSink is Direct
    # The default formatter is wired and renders JSON for a real risk.
    lg, cap = _capture_logger()
    try:
        LoggingSink(logger=lg).emit(_risk())
    finally:
        lg.removeHandler(cap)
    assert json.loads(cap.records[0].getMessage())["episode_id"] == "ep-99"


def _plain_record() -> logging.LogRecord:
    return logging.LogRecord(
        name="snagline",
        level=logging.WARNING,
        pathname=__file__,
        lineno=1,
        msg="%s",
        args=("ordinary log line",),
        exc_info=None,
    )


def _risk_record() -> logging.LogRecord:
    record = _plain_record()
    record.snagline_risk = _risk()  # type: ignore[attr-defined]
    return record


def test_formatter_record_path_renders_json_for_risk_records():
    # Handler-side entry point documented on JsonRiskFormatter: records
    # carrying ``snagline_risk`` render as the same compact JSON line.
    payload = json.loads(JsonRiskFormatter().format(_risk_record()))
    assert set(payload.keys()) == EXACT_KEYS
    assert payload["episode_id"] == "ep-99"
    assert payload["trigger"] == "loop"


def test_formatter_leaves_plain_records_on_default_formatting():
    # Records without an attached risk must pass through default formatting
    # untouched, so sharing one handler across sources stays safe.
    assert JsonRiskFormatter().format(_plain_record()) == "ordinary log line"


def test_format_returns_a_published_line_verbatim():
    """Issue #558: the sink publishes the exact line it computed -- possibly the
    ASCII-escaped variant it fell back to -- and ``format`` must return it
    rather than re-render from the risk."""
    record = _risk_record()
    record.snagline_rendered = "pre-computed line"  # type: ignore[attr-defined]
    assert JsonRiskFormatter().format(record) == "pre-computed line"


def test_ensure_ascii_flag_escapes_on_the_handler_side():
    """For a handler that is NOT fed by ``LoggingSink`` -- records carrying a
    bare ``snagline_risk`` from anywhere else -- the documented ``format`` entry
    point can be asked to escape upfront, since it has no sink to do it."""
    record = _risk_record()
    record.snagline_risk = _risk(detail="café naïve")  # type: ignore[attr-defined]

    escaped = JsonRiskFormatter(ensure_ascii=True).format(record)
    assert escaped.encode("ascii"), "ensure_ascii=True must be byte-safe"
    assert json.loads(escaped)["detail"] == "café naïve"

    raw = JsonRiskFormatter().format(record)
    assert "café" in raw, "the default keeps the UTF-8 case readable (issue #431)"


def test_formatter_handler_survives_a_narrow_codepage_stream():
    """Issue #558 (the reported repro): with ``JsonRiskFormatter`` installed on
    the handler, ``logging`` called ``handler.format(record)``, which
    re-rendered from ``record.snagline_risk`` with ``ensure_ascii=False`` and
    discarded the ASCII-escaped line the sink had computed. ``StreamHandler.emit``
    then raised ``UnicodeEncodeError``, ``logging``'s own ``handleError``
    absorbed it and printed a traceback, and the alert was dropped -- the exact
    #431 failure mode the sink-side guard exists to prevent."""
    buf = io.TextIOWrapper(io.BytesIO(), encoding="ascii", newline="\n")
    lg = logging.getLogger("snagline.test.narrow")
    handler = logging.StreamHandler(buf)
    handler.setFormatter(JsonRiskFormatter())
    lg.addHandler(handler)
    lg.setLevel(logging.DEBUG)
    try:
        LoggingSink(logger=lg).emit(_risk(detail="café naïve café"))
        buf.flush()
    finally:
        lg.removeHandler(handler)

    out = buf.buffer.getvalue().decode("ascii")
    assert out, "the alert was dropped by the narrow-codepage stream"
    assert json.loads(out)["detail"] == "café naïve café"


def test_custom_formatter_injection_controls_output():
    class _Prefixed(JsonRiskFormatter):
        def render(self, risk: FailureRisk) -> str:
            return "PREFIX " + super().render(risk)

    lg, cap = _capture_logger()
    try:
        sink = LoggingSink(logger=lg, formatter=_Prefixed())
        sink.emit(_risk())
    finally:
        lg.removeHandler(cap)
    line = cap.records[0].getMessage()
    assert line.startswith("PREFIX {")
    assert json.loads(line[len("PREFIX") :].strip())["step_id"] == "step-7"


# --- Healthy vs failing streams through a real Monitor -----------------------


def test_healthy_stream_produces_zero_records():
    lg, cap = _capture_logger()
    try:
        monitor = Monitor.default(sinks=[LoggingSink(logger=lg)])
        for i in range(20):
            monitor.ingest(_event(i, make_signature("tool_call", "t", f"a{i}")))
    finally:
        lg.removeHandler(cap)
    assert cap.records == []


def test_injected_loop_stream_fires_loop_records():
    lg, cap = _capture_logger()
    try:
        monitor = Monitor.default(sinks=[LoggingSink(logger=lg)])
        repeated = make_signature("tool_call", "t", "retry-me")
        for i in range(5):
            monitor.ingest(_event(100 + i, repeated))
    finally:
        lg.removeHandler(cap)
    assert cap.records, "expected the injected loop to reach the sink"
    triggers = [json.loads(r.getMessage())["trigger"] for r in cap.records]
    assert all(t == "loop" for t in triggers)


# --- Config wiring (12-factor key SNAGLINE_LOG_FORMAT) ----------------------


def test_config_log_format_defaults_to_text():
    cfg = Config()
    assert cfg.log_format == "text"


def test_config_log_format_from_env():
    cfg = Config.from_env({"SNAGLINE_LOG_FORMAT": "json"})
    assert cfg.log_format == "json"
    # Unset keeps the built-in default.
    assert Config.from_env({}).log_format == "text"


def test_config_log_format_from_file(tmp_path):
    path = tmp_path / "snagline.json"
    path.write_text('{"log_format": "json", "unknown_key": 1}', encoding="utf-8")
    cfg = Config.load_file(str(path))
    assert cfg.log_format == "json"


# --- min_severity filter (the console pair honours --min-severity, #248) -----


def test_logging_sink_min_severity_drops_below_threshold():
    lg, cap = _capture_logger()
    try:
        sink = LoggingSink(logger=lg, min_severity="critical")
        sink.emit(_risk(step_id="warn", score=0.6))  # warning: dropped
        sink.emit(_risk(step_id="info", score=0.2))  # info: dropped
        assert cap.records == []
        sink.emit(_risk(step_id="crit", score=0.9))  # critical: kept
        assert len(cap.records) == 1
        assert '"step_id":"crit"' in cap.records[0].getMessage()
    finally:
        lg.removeHandler(cap)


def test_logging_sink_without_min_severity_emits_everything():
    lg, cap = _capture_logger()
    try:
        sink = LoggingSink(logger=lg)
        sink.emit(_risk(step_id="info", score=0.1))
        assert len(cap.records) == 1
    finally:
        lg.removeHandler(cap)


# --------------------------------------------------------------------------
# Constructor validation of the logger collaborator (issue #957)
#
# A string or an int used to construct fine and then raise AttributeError on
# the first emit -- ``_stream_encodings`` reads ``logger.handlers`` -- and
# Monitor dispatch swallows that fail-open, so every risk vanished instead of
# reaching the configured log. The wrong type is a setup-time programming
# error and fails at construction now.
# --------------------------------------------------------------------------


def test_a_string_logger_is_refused_at_construction() -> None:
    with pytest.raises(ValueError, match="logging.Logger"):
        LoggingSink(logger="not-a-logger")  # type: ignore[arg-type]


def test_an_int_logger_is_refused_at_construction() -> None:
    with pytest.raises(ValueError, match="logging.Logger"):
        LoggingSink(logger=7)  # type: ignore[arg-type]


def test_a_logger_adapter_is_refused_at_construction() -> None:
    # A LoggerAdapter has no ``handlers`` attribute, so it fails the same way a
    # string does; accepting it would just move the AttributeError to emit().
    adapter = logging.LoggerAdapter(logging.getLogger("snagline.test.adapter"), {})
    with pytest.raises(ValueError, match="logging.Logger"):
        LoggingSink(logger=adapter)  # type: ignore[arg-type]


def test_the_refusal_names_the_type_without_echoing_the_value() -> None:
    secret = "https://hooks.example/T00/B00/very-secret-token"
    with pytest.raises(ValueError) as excinfo:
        LoggingSink(logger=secret)  # type: ignore[arg-type]
    message = str(excinfo.value)
    assert "str" in message
    assert "very-secret-token" not in message


def test_the_default_logger_is_still_accepted() -> None:
    sink = LoggingSink()
    assert sink._logger.name == "snagline"


def test_the_root_logger_is_accepted() -> None:
    # RootLogger subclasses Logger, so the guard must not reject it.
    LoggingSink(logger=logging.getLogger())


def test_a_real_logger_still_records_an_emitted_risk() -> None:
    lg, cap = _capture_logger()
    try:
        sink = LoggingSink(logger=lg)
        sink.emit(_risk())
    finally:
        lg.removeHandler(cap)
    assert len(cap.records) == 1
    assert json.loads(cap.records[0].getMessage())["trigger"] == "loop"


@pytest.mark.parametrize("formatter", ["not-a-formatter", object()])
def test_logging_sink_rejects_formatter_without_render(formatter: object) -> None:
    with pytest.raises(ValueError, match="formatter"):
        LoggingSink(formatter=formatter)  # type: ignore[arg-type]
