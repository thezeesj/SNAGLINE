from typing import Any

import pytest

from snagline.buffer import BoundedEventBuffer


def test_buffer_capacity_eviction() -> None:
    buf = BoundedEventBuffer(capacity=2)
    assert not buf.push("a")
    assert not buf.push("b")
    assert buf.push("c")
    assert buf.items == ["b", "c"]


@pytest.mark.parametrize("bad_capacity", [True, False, 1.5, 0, -1, "2", None])
def test_buffer_rejects_invalid_capacity(bad_capacity: Any) -> None:
    with pytest.raises(ValueError, match="capacity must be a positive integer"):
        BoundedEventBuffer(capacity=bad_capacity)
