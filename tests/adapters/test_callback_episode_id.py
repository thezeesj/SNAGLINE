"""Bad episode IDs should fail at adapter setup, before the host runs a step."""

from typing import Any

import pytest

from snagline import Monitor
from snagline.adapters.autogen import SnaglineAutogenHandler
from snagline.adapters.crewai import snagline_step_callback
from snagline.adapters.langchain_adapter import SnaglineCallbackHandler
from snagline.adapters.langgraph_adapter import watch_graph
from snagline.adapters.raw import watch


@pytest.mark.parametrize("episode_id", ["", " \t", None, 42])
@pytest.mark.parametrize(
    "factory", [snagline_step_callback, SnaglineAutogenHandler, SnaglineCallbackHandler]
)
def test_callback_rejects_invalid_episode_id(factory: Any, episode_id: Any) -> None:
    with pytest.raises(ValueError, match="episode_id"):
        factory(Monitor.default(), episode_id)


@pytest.mark.parametrize("episode_id", ["", " \t", None, 42])
def test_raw_rejects_invalid_episode_id_before_the_loop(episode_id: Any) -> None:
    with pytest.raises(ValueError, match="episode_id"):
        with watch(Monitor.default(), episode_id):
            pytest.fail("entered the host loop")


@pytest.mark.parametrize("episode_id", ["", " \t", None, 42])
def test_graph_rejects_invalid_episode_id_before_iteration(episode_id: Any) -> None:
    stream = iter([{"node": {"ok": True}}])
    with pytest.raises(ValueError, match="episode_id"):
        watch_graph(Monitor.default(), episode_id, stream)
    assert next(stream) == {"node": {"ok": True}}
