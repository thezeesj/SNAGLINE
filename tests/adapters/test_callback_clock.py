"""A bad clock should fail at adapter setup, not on the host's first event (#1301)."""

from typing import Any

import pytest

from snagline import Monitor
from snagline.adapters.autogen import SnaglineAutogenHandler
from snagline.adapters.claude_code import HookTracker
from snagline.adapters.crewai import observe_crewai_step, snagline_step_callback
from snagline.adapters.langchain_adapter import SnaglineCallbackHandler
from snagline.adapters.langgraph_adapter import watch_graph

BAD_CLOCKS = ["bad", "", 0, 1.5, object()]
CALLBACKS = [snagline_step_callback, SnaglineAutogenHandler, SnaglineCallbackHandler]


@pytest.mark.parametrize("clock", BAD_CLOCKS)
@pytest.mark.parametrize("factory", CALLBACKS)
def test_callback_rejects_non_callable_clock(factory: Any, clock: Any) -> None:
    with pytest.raises(ValueError, match="clock must be callable"):
        factory(Monitor.default(), "ep", clock=clock)


@pytest.mark.parametrize("clock", BAD_CLOCKS)
def test_hook_tracker_rejects_non_callable_clock(clock: Any) -> None:
    with pytest.raises(ValueError, match="clock must be callable"):
        HookTracker(clock=clock)


@pytest.mark.parametrize("clock", BAD_CLOCKS)
def test_graph_rejects_non_callable_clock_before_iteration(clock: Any) -> None:
    stream = iter([{"node": {"ok": True}}])
    with pytest.raises(ValueError, match="clock must be callable"):
        watch_graph(Monitor.default(), "ep", stream, clock=clock)
    assert next(stream) == {"node": {"ok": True}}


@pytest.mark.parametrize("clock", BAD_CLOCKS)
def test_manual_crewai_step_rejects_non_callable_clock(clock: Any) -> None:
    with pytest.raises(ValueError, match="clock must be callable"):
        observe_crewai_step(Monitor.default(), "ep", {"tool": "search"}, clock=clock)


@pytest.mark.parametrize("clock", [None, lambda: 1.0])
def test_none_and_callable_clocks_are_accepted(clock: Any) -> None:
    for factory in CALLBACKS:
        factory(Monitor.default(), "ep", clock=clock)
    HookTracker(clock=clock)
    stream = iter([{"node": {"ok": True}}])
    assert list(watch_graph(Monitor.default(), "ep", stream, clock=clock)) == [
        {"node": {"ok": True}}
    ]
