"""Alert sinks reject non-positive and non-finite POST timeouts at construction."""

# Issue #877: ``bool`` is an ``int`` subclass, so ``True`` passed the finite
# and positive checks and was stored as a 1 s deadline; ``False`` was already
# rejected as 0. Both now fail at construction, in all three sinks.

from __future__ import annotations

from collections.abc import Callable

import pytest

from snagline.sinks.base import AlertSink
from snagline.sinks.pagerduty import PagerDutySink
from snagline.sinks.slack import SlackSink
from snagline.sinks.webhook import WebhookSink


@pytest.fixture(params=["webhook", "slack", "pagerduty"])
def make_sink(request: pytest.FixtureRequest) -> Callable[[float], AlertSink]:
    factories: dict[str, Callable[[float], AlertSink]] = {
        "webhook": lambda timeout: WebhookSink("http://localhost", timeout=timeout),
        "slack": lambda timeout: SlackSink(
            "https://hooks.slack.com/services/T000/B000/secret", timeout=timeout
        ),
        "pagerduty": lambda timeout: PagerDutySink("test-key", timeout=timeout),
    }
    return factories[request.param]


@pytest.mark.parametrize(
    "timeout",
    [0.0, -0.5, -1.0, float("nan"), float("inf"), float("-inf"), True, False, 10**400],
)
def test_invalid_timeout_rejected_at_construction(
    make_sink: Callable[[float], AlertSink], timeout: float
) -> None:
    with pytest.raises(ValueError, match="timeout must be"):
        make_sink(timeout)


@pytest.mark.parametrize("timeout", [0.25, 2.0, 60.0])
def test_valid_timeout_accepted(
    make_sink: Callable[[float], AlertSink], timeout: float
) -> None:
    make_sink(timeout)


# Issue #914: non-numeric values reached ``math.isfinite`` and raised a bare
# ``TypeError`` instead of the ``ValueError`` every other invalid value gets
# for this knob.
@pytest.mark.parametrize("timeout", ["0.5", "2", None])
def test_non_numeric_timeout_rejected_at_construction(
    make_sink: Callable[[float], AlertSink], timeout: object
) -> None:
    with pytest.raises(ValueError, match="timeout must be"):
        make_sink(timeout)  # type: ignore[arg-type]
