import pytest

from snagline.adapters.anthropic import observe_anthropic_call
from snagline.adapters.langgraph_adapter import watch_graph
from snagline.adapters.openai import observe_openai_call
from snagline.events import StepEvent


class _RecordingMonitor:
    def __init__(self):
        self.events = []

    def ingest(self, event):
        self.events.append(event)

    def end_episode(self, episode_id):
        pass


def _event(**kwargs):
    return StepEvent("s", "e", 1.0, "tool_call", "sig", **kwargs)


@pytest.mark.parametrize("field", ["tool_name", "error_type", "intent"])
@pytest.mark.parametrize("value", [123, "", "   ", ["a"], {"a": 1}])
def test_step_event_rejects_invalid_optional_string_fields(field, value):
    with pytest.raises(ValueError, match=field):
        _event(**{field: value})


@pytest.mark.parametrize("field", ["tool_name", "error_type", "intent"])
def test_step_event_accepts_none_and_non_blank_strings(field):
    assert getattr(_event(**{field: None}), field) is None
    assert getattr(_event(**{field: "Read"}), field) == "Read"


@pytest.mark.parametrize("observe", [observe_openai_call, observe_anthropic_call])
@pytest.mark.parametrize("model", ["   ", 123])
@pytest.mark.parametrize("error_type", ["   ", 456])
@pytest.mark.parametrize("intent", ["   ", 789])
def test_adapters_stay_fail_open_on_invalid_optional_strings(
    observe, model, error_type, intent
):
    monitor = _RecordingMonitor()
    event = observe(
        monitor,
        episode_id="ep",
        model=model,
        error=True,
        error_type=error_type,
        intent=intent,
    )
    assert event.tool_name == (
        "openai" if observe is observe_openai_call else "anthropic"
    )
    assert event.error_type is None
    assert event.intent is None
    assert monitor.events == [event]


@pytest.mark.parametrize("error", ["   ", "\t\n"])
def test_watch_graph_continues_on_blank_error_text(error):
    monitor = _RecordingMonitor()
    stream = [{"node": {"error": error}}, {"node": {"ok": True}}]
    out = list(watch_graph(monitor, "ep", iter(stream)))
    assert out == stream
    assert len(monitor.events) == 2
    assert monitor.events[0].error is True
    assert monitor.events[0].error_type is None
