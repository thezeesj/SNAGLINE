"""Monitor construction guards for string/bytes component collections (issue #926).

A bare string passed as ``detectors`` or ``sinks`` used to be accepted by
``list(...)`` and stored as a list of one-character components, leaving the
monitor permanently deaf with AttributeErrors inside the fail-open handlers.
It must now fail loudly at construction, naming the parameter.
"""

from __future__ import annotations

import pytest

from snagline.detectors.loop import LoopDetector
from snagline.monitor import Monitor
from snagline.risk import FailureRisk


class _RecordingSink:
    def __init__(self) -> None:
        self.risks: list[FailureRisk] = []

    def emit(self, risk: FailureRisk) -> None:
        self.risks.append(risk)


def test_string_detectors_rejected_at_construction() -> None:
    with pytest.raises(ValueError, match="detectors"):
        Monitor("xy", [_RecordingSink()])  # type: ignore[arg-type]


def test_bytes_detectors_rejected_at_construction() -> None:
    with pytest.raises(ValueError, match="detectors"):
        Monitor(b"xy", [_RecordingSink()])  # type: ignore[arg-type]


def test_string_sinks_rejected_at_construction() -> None:
    with pytest.raises(ValueError, match="sinks"):
        Monitor([LoopDetector()], "z")  # type: ignore[arg-type]


def test_bytes_sinks_rejected_at_construction() -> None:
    with pytest.raises(ValueError, match="sinks"):
        Monitor([LoopDetector()], b"z")  # type: ignore[arg-type]


def test_none_still_fails_at_construction() -> None:
    with pytest.raises(TypeError):
        Monitor(None, [_RecordingSink()])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Monitor([LoopDetector()], None)  # type: ignore[arg-type]


def test_list_and_tuple_controls_keep_working() -> None:
    detector = LoopDetector()
    sink = _RecordingSink()
    assert Monitor([detector], [sink])._detectors == [detector]
    assert Monitor((detector,), (sink,))._sinks == [sink]  # type: ignore[arg-type]
    # Empty collections remain valid.
    assert Monitor([], [])._detectors == []
    assert Monitor([], [])._sinks == []
