"""``EpisodeMeta`` rejects unusable fields at construction (issue #1190)."""

from __future__ import annotations

from typing import Any

import pytest

from snagline.events import EpisodeMeta


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("episode_id", ""),
        ("episode_id", "  "),
        ("episode_id", 7),
        ("episode_id", None),
        ("agent_name", ""),
        ("agent_name", " "),
        ("agent_name", 123),
        ("started_at", "yesterday"),
        ("started_at", True),
        ("started_at", -1.0),
        ("started_at", float("nan")),
        ("started_at", float("inf")),
        ("started_at", 10**400),
        ("tags", []),
        ("tags", None),
    ],
)
def test_unusable_field_is_rejected_by_name(field: str, value: object) -> None:
    fields: dict[str, Any] = {"episode_id": "ep", field: value}
    with pytest.raises(ValueError, match=field):
        EpisodeMeta(**fields)


def test_valid_fields_are_kept() -> None:
    meta = EpisodeMeta("ep", agent_name="bot", started_at=0, tags={"team": "a"})
    assert (meta.agent_name, meta.started_at, meta.tags) == ("bot", 0, {"team": "a"})
    assert EpisodeMeta("ep").agent_name is None
    assert EpisodeMeta("ep").started_at is None
