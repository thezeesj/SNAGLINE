# Copyright 2026 SNAGLINE contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared contracts for authorization rules and payload inspection."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol

Decision = Literal["allow", "ask", "deny"]

#: Cap on a retained structural value. A policy matches on paths and patterns;
#: nobody writes one against a 4 MB search expression, and this object is built
#: once per tool call, so an unbounded value is a per-call memory hazard.
_MAX_RESOURCE_CHARS = 4096


class RuleRequest(Protocol):
    """Fields inspected by payload authorization rules."""

    @property
    def resource(self) -> str | None: ...

    @property
    def tool_input(self) -> Mapping[str, Any]: ...

    @property
    def action(self) -> str: ...


@dataclass(frozen=True, slots=True)
class RuleVerdict:
    """One rule's answer. ``decision=None`` means "I have no opinion"."""

    rule_id: str
    decision: Decision | None = None
    reason: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.rule_id, str) or not self.rule_id.strip():
            raise ValueError("rule_id must be a non-empty, non-whitespace string")
        if self.decision is not None and self.decision not in ("allow", "ask", "deny"):
            raise ValueError("decision must be 'allow', 'ask', 'deny', or None")


def _is_truncated(value: Any) -> bool:
    """Detect oversized or truncated values in a retained request payload."""
    if isinstance(value, str):
        return value.endswith("...<truncated>") or len(value) > _MAX_RESOURCE_CHARS
    if isinstance(value, (bytes, bytearray)):
        return len(value) > _MAX_RESOURCE_CHARS
    if isinstance(value, Mapping):
        return any(_is_truncated(item) for item in value.values())
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_is_truncated(item) for item in value)
    return False
