"""PagerDutySink rejects an unusable incident source at construction."""

# Issue #1117: ``source`` was assigned without validation, so an empty,
# whitespace only, or non-string source was sent to PagerDuty in every
# payload. It is the same setup mistake as a bad routing key (#917, #1039)
# and must fail the same way, once, at construction.

from __future__ import annotations

from typing import Any

import pytest

from snagline.sinks.pagerduty import PagerDutySink

# (source, how the error names it): strings as written, other types by name.
BAD_SOURCES: list[tuple[Any, str]] = [
    ("", "''"),
    ("   ", "'   '"),
    (123, "int"),
    (None, "None"),
    (b"snagline", "bytes"),
]


@pytest.mark.parametrize(("source", "shown"), BAD_SOURCES)
def test_pagerduty_rejects_bad_source(source: Any, shown: str) -> None:
    with pytest.raises(ValueError) as excinfo:
        PagerDutySink("routing-key", source=source)
    assert str(excinfo.value).startswith(
        f"source must be a non-empty PagerDuty incident source; got {shown}. "
    )


def test_pagerduty_default_and_named_source_still_construct() -> None:
    assert PagerDutySink("routing-key")._source == "snagline"
    assert PagerDutySink("routing-key", source="checkout-api")._source == (
        "checkout-api"
    )
