"""The single most important test file in the project (project.md §10 / §13).

Property under test: the fail-open guarantee. A monitoring library that can
crash or stall the thing it monitors is a non-starter for adoption, so:

  * With ``fail_open=True`` (the default), an exception raised inside a
    detector's ``observe`` or a sink's ``emit`` MUST NOT propagate out of
    ``Monitor.ingest``. It is logged and swallowed.
  * With ``fail_open=False``, those same exceptions MUST propagate, so a
    caller can opt into strict behavior (tests, debugging).

Written before any real detector exists -- it uses deliberately-broken
stub detectors/sinks, exercising only ``events.py`` + ``monitor.py``.
"""

from __future__ import annotations

import logging

import pytest

from snagline.events import StepEvent
from snagline.monitor import Monitor
from snagline.risk import FailureRisk


def _event(step_id: str = "s1", episode_id: str = "ep1") -> StepEvent:
    return StepEvent(
        step_id=step_id,
        episode_id=episode_id,
        timestamp=1.0,
        action_type="tool_call",
        action_signature="deadbeef",
    )


class RaisingDetector:
    """A detector that raises on every observe() call."""

    name = "raising_detector"

    def observe(self, event: StepEvent) -> FailureRisk | None:
        raise RuntimeError("boom in detector")

    def reset(self, episode_id: str) -> None:
        raise RuntimeError("boom in reset")


class RaisingSink:
    """A sink that raises on every emit() call."""

    def emit(self, risk: FailureRisk) -> None:
        raise RuntimeError("boom in sink")


class QuietDetector:
    """A detector that returns a fixed risk on the first call only."""

    name = "quiet_detector"

    def __init__(self) -> None:
        self._fired = False

    def observe(self, event: StepEvent) -> FailureRisk | None:
        if self._fired:
            return None
        self._fired = True
        return FailureRisk(
            event.episode_id,
            event.step_id,
            0.5,
            "loop",
            "synthetic risk",
            event.timestamp,
        )

    def reset(self, episode_id: str) -> None:
        self._fired = False


class RecordingSink:
    """A sink that records everything it receives."""

    def __init__(self) -> None:
        self.received: list[FailureRisk] = []

    def emit(self, risk: FailureRisk) -> None:
        self.received.append(risk)


class _HostileEventMeta(type):
    def __getattribute__(cls, name):
        if name == "__name__":
            raise RuntimeError("blocked class name")
        return super().__getattribute__(name)


class _HostileEvent(metaclass=_HostileEventMeta):
    def __getattribute__(self, name):
        if name == "__class__":
            raise RuntimeError("blocked instance class")
        return super().__getattribute__(name)


def test_fail_open_default_swallows_detector_exception():
    monitor = Monitor(detectors=[RaisingDetector()], sinks=[RecordingSink()])
    # Must NOT raise.
    monitor.ingest(_event())
    monitor.ingest(_event("s2"))


def test_fail_open_default_swallows_sink_exception():
    monitor = Monitor(detectors=[QuietDetector()], sinks=[RaisingSink()])
    # QuietDetector produces a risk that RaisingSink chokes on; ingest must
    # still not raise.
    monitor.ingest(_event())


def test_fail_open_true_explicit_swallows_detector_exception():
    monitor = Monitor(
        detectors=[RaisingDetector()], sinks=[RecordingSink()], fail_open=True
    )
    monitor.ingest(_event())


def test_fail_open_false_propagates_detector_exception():
    monitor = Monitor(
        detectors=[RaisingDetector()], sinks=[RecordingSink()], fail_open=False
    )
    with pytest.raises(RuntimeError):
        monitor.ingest(_event())


def test_fail_open_false_propagates_sink_exception():
    monitor = Monitor(
        detectors=[QuietDetector()], sinks=[RaisingSink()], fail_open=False
    )
    with pytest.raises(RuntimeError):
        monitor.ingest(_event())


def test_fail_open_one_bad_detector_does_not_block_others():
    good = RecordingSink()
    monitor = Monitor(
        detectors=[RaisingDetector(), QuietDetector()],
        sinks=[good],
        fail_open=True,
    )
    monitor.ingest(_event())
    # The good detector's risk still reached the good sink despite the bad
    # detector raising.
    assert len(good.received) == 1


def test_fail_open_logs_the_exception(caplog):
    monitor = Monitor(detectors=[RaisingDetector()], sinks=[RecordingSink()])
    with caplog.at_level(logging.ERROR, logger="snagline"):
        monitor.ingest(_event())
    assert any("raising_detector" in r.message for r in caplog.records)
    assert any("fail-open" in r.message for r in caplog.records)


def test_ingest_does_not_raise_on_a_nonstring_episode_id(caplog):
    """Issue #479: episode_id keys the per-episode LRU/lock before the detector
    fail-open guard, so an unhashable id (a list/dict from an untrusted POST
    body, since StepEvent is unvalidated) raised TypeError right out of ingest
    -- violating the "never raises under fail_open=True" contract and dropping
    the sidecar handler thread. It must now be dropped, logged, and counted."""
    monitor = Monitor(detectors=[RaisingDetector()], sinks=[RecordingSink()])
    bad = StepEvent(
        step_id="s1",
        episode_id="ep-valid",
        timestamp=1.0,
        action_type="tool_call",
        action_signature="deadbeef",
    )
    object.__setattr__(bad, "episode_id", [])
    with caplog.at_level(logging.ERROR, logger="snagline"):
        monitor.ingest(bad)  # must not raise
    assert monitor.metrics()["events_dropped"] == 1
    assert monitor.metrics()["events_ingested"] == 0
    assert any("episode_id" in r.message for r in caplog.records)


def test_ingest_raises_on_a_nonstring_episode_id_under_strict():
    """fail_open=False must still surface the malformed id loudly."""
    monitor = Monitor(
        detectors=[QuietDetector()], sinks=[RecordingSink()], fail_open=False
    )
    bad = StepEvent(
        step_id="s1",
        episode_id="ep-valid",
        timestamp=1.0,
        action_type="tool_call",
        action_signature="deadbeef",
    )
    object.__setattr__(bad, "episode_id", {})
    with pytest.raises(TypeError):
        monitor.ingest(bad)


@pytest.mark.parametrize(
    ("bad_event", "type_name"),
    [
        (None, "NoneType"),
        ({}, "dict"),
        (object(), "object"),
    ],
)
def test_ingest_drops_non_step_event_under_fail_open(caplog, bad_event, type_name):
    """Non-StepEvent inputs are dropped, counted, and logged once under fail_open=True."""
    sink = RecordingSink()
    monitor = Monitor(detectors=[QuietDetector()], sinks=[sink], fail_open=True)
    with caplog.at_level(logging.WARNING, logger="snagline"):
        monitor.ingest(bad_event)
        monitor.ingest(bad_event)
    assert monitor.metrics()["events_dropped"] == 2
    assert monitor.metrics()["events_ingested"] == 0
    assert sink.received == []
    matching = [r for r in caplog.records if f"got {type_name}" in r.message]
    assert len(matching) == 1


@pytest.mark.parametrize(
    ("bad_event", "type_name"),
    [
        (None, "NoneType"),
        ({}, "dict"),
        (object(), "object"),
    ],
)
def test_ingest_raises_type_error_for_non_step_event_under_strict(bad_event, type_name):
    """fail_open=False surfaces a clear TypeError for non-StepEvent inputs."""
    sink = RecordingSink()
    monitor = Monitor(detectors=[QuietDetector()], sinks=[sink], fail_open=False)
    with pytest.raises(
        TypeError, match=f"ingest expected a StepEvent, got {type_name}"
    ):
        monitor.ingest(bad_event)
    assert monitor.metrics()["events_dropped"] == 1
    assert monitor.metrics()["events_ingested"] == 0
    assert sink.received == []


@pytest.mark.parametrize("fail_open", [True, False])
def test_ingest_handles_hostile_proxy_type_under_both_modes(caplog, fail_open):
    """Malformed proxies cannot escape fail-open or produce misleading logs."""
    monitor = Monitor(detectors=[], sinks=[], fail_open=fail_open)
    with caplog.at_level(logging.ERROR, logger="snagline"):
        if fail_open:
            monitor.ingest(_HostileEvent())  # type: ignore[arg-type]
        else:
            with pytest.raises(
                TypeError, match="ingest expected a StepEvent, got _HostileEvent"
            ):
                monitor.ingest(_HostileEvent())  # type: ignore[arg-type]

    assert monitor.metrics()["events_dropped"] == 1
    assert monitor.metrics()["events_ingested"] == 0
    if fail_open:
        assert any(
            "_HostileEvent; dropping event (fail-open)" in r.message
            for r in caplog.records
        )
    else:
        assert not any("dropping event" in r.message for r in caplog.records)


def test_ingest_accepts_valid_step_event_after_type_guard():
    """Valid StepEvent instances continue to be ingested and dispatched normally."""
    sink = RecordingSink()
    monitor = Monitor(detectors=[QuietDetector()], sinks=[sink], fail_open=True)
    monitor.ingest(None)  # type: ignore[arg-type]
    monitor.ingest(_event())
    assert monitor.metrics()["events_dropped"] == 1
    assert monitor.metrics()["events_ingested"] == 1
    assert len(sink.received) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
