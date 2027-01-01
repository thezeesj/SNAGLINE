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

"""Shared validation for callback adapter constructor arguments."""

from __future__ import annotations

from typing import Any


def validate_side_effect_tools(side_effect_tools: Any) -> set[str]:
    """Validate and normalize the host-declared side-effect tool allowlist.

    Accepts ``None`` or a set, list, tuple or frozenset of non-empty,
    non-whitespace strings. A bare ``str``/``bytes``, any other non-iterable
    or container, or any invalid entry raises ``ValueError`` naming
    ``side_effect_tools`` (issue #1340, keeping the #1169 bare-string guard).
    """
    if side_effect_tools is None:
        return set()
    if isinstance(side_effect_tools, (str, bytes)):
        raise ValueError(
            "side_effect_tools must be a set, list or tuple of tool names, "
            f"not a single {type(side_effect_tools).__name__}"
        )
    if not isinstance(side_effect_tools, (set, list, tuple, frozenset)):
        raise ValueError(
            "side_effect_tools must be a set, list, tuple or frozenset of tool names, "
            f"not {type(side_effect_tools).__name__}"
        )
    tools: set[str] = set()
    for entry in side_effect_tools:
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError(
                "side_effect_tools must contain only non-empty, non-whitespace strings; "
                f"got {entry!r}"
            )
        tools.add(entry)
    return tools
