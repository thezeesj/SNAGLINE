"""Delivery rates must result in a representable sleep interval."""

from unittest.mock import patch

import pytest

from snagline.sinks.batching import BatchingSink
from snagline.sinks.console import ConsoleSink


@pytest.mark.parametrize(
    "rate", [1e-323, 1e-308], ids=["infinite-gap", "oversized-gap"]
)
def test_unusable_delivery_gap_is_rejected_before_thread_start(rate: float) -> None:
    with patch("snagline.sinks.batching.threading.Thread") as thread:
        with pytest.raises(ValueError, match="max_per_second"):
            BatchingSink(ConsoleSink(), max_per_second=rate)
        thread.assert_not_called()


def test_low_rate_with_supported_delivery_gap_is_valid() -> None:
    sink = BatchingSink(ConsoleSink(), max_per_second=1e-6)
    try:
        assert sink._min_gap == pytest.approx(1e6)
    finally:
        sink.close()
