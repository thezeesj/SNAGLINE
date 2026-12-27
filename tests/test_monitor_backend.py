"""State backends must supply the lock used by ingest."""

from contextlib import nullcontext
from typing import Any

import pytest

from snagline import Monitor
from snagline.events import StepEvent


class BrokenBackend:
    episode_lock = 42


@pytest.mark.parametrize("backend", [object(), BrokenBackend(), False])
@pytest.mark.parametrize("use_default", [False, True])
def test_invalid_backend_fails_at_setup(backend: Any, use_default: bool) -> None:
    with pytest.raises(ValueError, match="state_backend"):
        if use_default:
            Monitor.default(state_backend=backend)
        else:
            Monitor([], [], state_backend=backend)


@pytest.mark.parametrize("use_default", [False, True])
def test_falsy_backend_supplies_episode_lock(use_default: bool) -> None:
    locked = []

    class Backend:
        def __bool__(self) -> bool:
            return False

        def episode_lock(self, episode_id: str) -> nullcontext[None]:
            locked.append(episode_id)
            return nullcontext()

    backend: Any = Backend()
    monitor = (
        Monitor.default(state_backend=backend)
        if use_default
        else Monitor([], [], state_backend=backend)
    )
    monitor.ingest(
        StepEvent(
            step_id="s",
            episode_id="ep",
            timestamp=1.0,
            action_type="tool_call",
            action_signature="sig",
        )
    )
    assert locked == ["ep"]
