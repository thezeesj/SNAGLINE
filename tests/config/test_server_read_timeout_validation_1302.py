"""server_read_timeout rejects strings, bools, non-positives, non-finites, and oversized ints (issue #1302)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from snagline.config import Config


@pytest.mark.parametrize("good", [1, 30, 0.5, 12.5, 1e6])
def test_server_read_timeout_accepts_positive_finite_numbers(good: int | float) -> None:
    cfg = Config(server_read_timeout=good)
    assert cfg.server_read_timeout == good


@pytest.mark.parametrize(
    "bad",
    [
        "30",
        None,
        True,
        False,
        0,
        0.0,
        -1,
        -0.5,
        float("nan"),
        float("inf"),
        float("-inf"),
        10**400,
    ],
)
def test_server_read_timeout_rejects_invalid_values(bad: object) -> None:
    with pytest.raises(ValueError, match="server_read_timeout"):
        Config(server_read_timeout=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("raw_env", ["0", "-5", "-0.1"])
def test_server_read_timeout_resolve_rejects_invalid_env(raw_env: str) -> None:
    with pytest.raises(ValueError, match="server_read_timeout"):
        Config.resolve(environ={"SNAGLINE_SERVER_READ_TIMEOUT": raw_env})


def test_server_read_timeout_resolve_accepts_valid_env() -> None:
    cfg = Config.resolve(environ={"SNAGLINE_SERVER_READ_TIMEOUT": "15.5"})
    assert cfg.server_read_timeout == 15.5


@pytest.mark.parametrize("bad_val", [-1, 0, -0.5])
def test_server_read_timeout_resolve_rejects_invalid_file(
    tmp_path: Path, bad_val: object
) -> None:
    cfg_file = tmp_path / "snagline.json"
    cfg_file.write_text(json.dumps({"server_read_timeout": bad_val}), encoding="utf-8")
    with pytest.raises(ValueError, match="server_read_timeout"):
        Config.resolve(path=str(cfg_file), environ={})
