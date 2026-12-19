import logging

import pytest

from snagline.sinks.console import ConsoleSink
from snagline.sinks.logging_sink import LoggingSink


@pytest.mark.parametrize("sink_type", [ConsoleSink, LoggingSink])
@pytest.mark.parametrize("level", ["WARNING", True, -1, 1.5])
def test_sink_rejects_invalid_log_levels(
    sink_type: type[ConsoleSink] | type[LoggingSink], level: object
) -> None:
    with pytest.raises(ValueError, match="level must be a non-negative integer"):
        sink_type(level=level)  # type: ignore[arg-type]


@pytest.mark.parametrize("sink_type", [ConsoleSink, LoggingSink])
@pytest.mark.parametrize("level", [logging.NOTSET, logging.INFO, logging.WARNING, 25])
def test_sink_accepts_non_negative_integer_log_levels(
    sink_type: type[ConsoleSink] | type[LoggingSink], level: int
) -> None:
    sink_type(level=level)
