"""HeartbeatSink: external liveness evidence (issue #92).

Properties under test: the liveness file is created on first touch and its
mtime advances on every later touch; a missing directory is handled fail-open;
an unwritable path never raises into the host (logged once instead).
"""

from __future__ import annotations

import os
import time

import pytest

from snagline.sinks.heartbeat import HeartbeatSink


def test_touch_creates_file_then_advances_mtime(tmp_path) -> None:
    hb_path = tmp_path / "hb"
    hb = HeartbeatSink(str(hb_path))
    hb.touch()
    assert hb_path.exists()
    first = os.stat(hb_path).st_mtime_ns
    time.sleep(0.01)
    hb.touch()
    second = os.stat(hb_path).st_mtime_ns
    assert second > first


def test_missing_directory_created_fail_open(tmp_path) -> None:
    nested = tmp_path / "var" / "run" / "snagline" / "hb"
    hb = HeartbeatSink(str(nested))
    hb.touch()  # must not raise
    assert nested.exists()


def test_unwritable_path_never_raises(tmp_path) -> None:
    # A directory where the file should be: every touch fails at the OS level.
    blocker = tmp_path / "blocker"
    blocker.mkdir()
    hb = HeartbeatSink(str(blocker))
    for _ in range(3):
        hb.touch()  # logged once, swallowed forever; never raises


def test_emit_is_also_a_touch(tmp_path) -> None:
    hb_path = tmp_path / "hb"
    hb = HeartbeatSink(str(hb_path))

    from snagline.risk import FailureRisk

    hb.emit(FailureRisk("ep", "s", 0.5, "loop", "", 0.0))
    assert hb_path.exists()


def test_no_content_ever_written(tmp_path) -> None:
    hb_path = tmp_path / "hb"
    HeartbeatSink(str(hb_path)).touch()
    assert hb_path.read_bytes() == b""


def test_a_missing_path_is_refused_at_construction() -> None:
    """A None path used to construct fine and then leave no liveness evidence."""
    with pytest.raises(ValueError):
        HeartbeatSink(None)  # type: ignore[arg-type]


def test_an_empty_path_is_refused_at_construction() -> None:
    with pytest.raises(ValueError):
        HeartbeatSink("")


def test_a_non_path_value_is_refused_at_construction() -> None:
    with pytest.raises(ValueError):
        HeartbeatSink(42)  # type: ignore[arg-type]


def test_a_pathlike_is_accepted(tmp_path) -> None:
    hb_path = tmp_path / "hb"
    HeartbeatSink(hb_path).touch()
    assert hb_path.exists()


class _TextWrapper:
    """A path-like that is not a ``Path`` subclass, only a ``__fspath__``."""

    def __init__(self, value: str) -> None:
        self._value = value

    def __fspath__(self) -> str:
        return self._value


class _BytesWrapper:
    def __init__(self, value: bytes) -> None:
        self._value = value

    def __fspath__(self) -> bytes:
        return self._value


class _StripBypassStr(str):
    def strip(self, chars: str | None = None) -> str:
        return "not-blank"


@pytest.mark.parametrize(
    "path",
    [
        "",
        "   ",
        b" \t",
        os.fsencode("\u00a0"),
        _StripBypassStr("   "),
        _TextWrapper("\n"),
        _BytesWrapper(b"  "),
    ],
)
def test_a_blank_path_is_refused_at_construction(
    path: str | bytes | _TextWrapper | _BytesWrapper,
) -> None:
    with pytest.raises(ValueError, match="non-empty path"):
        HeartbeatSink(path)


def test_a_nonblank_path_preserves_spaces() -> None:
    assert HeartbeatSink(" heartbeat ")._path == " heartbeat "


def test_a_duck_typed_path_like_is_accepted(tmp_path) -> None:
    # ``os.PathLike`` is an ABC whose ``__subclasshook__`` accepts any object
    # defining ``__fspath__``, which is the acceptance ``os.utime`` has.
    hb_path = tmp_path / "hb"
    HeartbeatSink(_TextWrapper(str(hb_path))).touch()
    assert hb_path.exists()


def test_a_bytes_path_is_accepted(tmp_path) -> None:
    # ``os.utime(b"/run/hb")`` is a genuine path, so the guard must not narrow
    # the accepted types to ``str``.
    hb_path = tmp_path / "hb"
    HeartbeatSink(os.fsencode(hb_path)).touch()
    assert hb_path.exists()


def test_a_bytes_returning_path_like_is_accepted(tmp_path) -> None:
    hb_path = tmp_path / "hb"
    HeartbeatSink(_BytesWrapper(os.fsencode(hb_path))).touch()
    assert hb_path.exists()
