"""Callback adapters validate side_effect_tools at construction (#1340)."""

from __future__ import annotations

from typing import Any

import pytest

from snagline import Monitor
from snagline.adapters.autogen import SnaglineAutogenHandler
from snagline.adapters.crewai import snagline_step_callback
from snagline.adapters.langchain_adapter import SnaglineCallbackHandler

CALLBACKS = [snagline_step_callback, SnaglineAutogenHandler, SnaglineCallbackHandler]
BAD_VALUES = [
    "Bash",
    b"Bash",
    123,
    3.5,
    object(),
    {"Bash": 1},
    ["", 123],
    ["Bash", " "],
    ("Bash", "\t"),
    [None],
    [1],
    frozenset({"Bash", ""}),
]
VALID_VALUES = [
    (None, set()),
    (set(), set()),
    ([], set()),
    ((), set()),
    (frozenset(), set()),
    ({"charge_card"}, {"charge_card"}),
    (["charge_card", "search"], {"charge_card", "search"}),
    (("charge_card",), {"charge_card"}),
    (frozenset({"charge_card"}), {"charge_card"}),
]


@pytest.mark.parametrize("value", BAD_VALUES)
@pytest.mark.parametrize("factory", CALLBACKS)
def test_callback_rejects_invalid_side_effect_tools(factory: Any, value: Any) -> None:
    with pytest.raises(ValueError, match="side_effect_tools"):
        factory(Monitor.default(), "ep", side_effect_tools=value)


@pytest.mark.parametrize(("value", "expected"), VALID_VALUES)
@pytest.mark.parametrize("factory", CALLBACKS)
def test_callback_accepts_valid_side_effect_tools(
    factory: Any, value: Any, expected: set[str]
) -> None:
    handler = factory(Monitor.default(), "ep", side_effect_tools=value)
    assert handler._side_effect_tools == expected
