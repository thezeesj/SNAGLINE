from typing import Any

import pytest

from snagline.risk import (
    SEVERITY_CRITICAL,
    SEVERITY_INFO,
    SEVERITY_WARNING,
    FailureRisk,
)


@pytest.mark.parametrize(
    "bad_score",
    [float("nan"), float("inf"), float("-inf"), -0.1, 1.1, True, False],
)
def test_failure_risk_rejects_invalid_score(bad_score: Any) -> None:
    with pytest.raises(
        ValueError, match=r"score must be a finite number in \[0\.0, 1\.0\]"
    ):
        FailureRisk("ep-1", "step-1", bad_score, "loop", "detail", 1.0)


@pytest.mark.parametrize(
    ("score", "expected_severity"),
    [
        (0.0, SEVERITY_INFO),
        (0.5, SEVERITY_WARNING),
        (0.8, SEVERITY_CRITICAL),
        (1.0, SEVERITY_CRITICAL),
    ],
)
def test_failure_risk_accepts_boundary_scores(
    score: float, expected_severity: str
) -> None:
    risk = FailureRisk("ep-1", "step-1", score, "loop", "detail", 1.0)
    assert risk.score == score
    assert risk.severity == expected_severity


@pytest.mark.parametrize(
    "bad_timestamp",
    [float("nan"), float("inf"), float("-inf"), True, False, "1.0", None],
)
def test_failure_risk_rejects_invalid_timestamp(bad_timestamp: Any) -> None:
    with pytest.raises(ValueError, match=r"timestamp must be a finite number"):
        FailureRisk("ep-1", "step-1", 0.5, "loop", "detail", bad_timestamp)


@pytest.mark.parametrize(
    "timestamp",
    [0.0, 0, 1.0, 1_700_000_000.123, -1.0],
)
def test_failure_risk_accepts_valid_timestamps(timestamp: float) -> None:
    risk = FailureRisk("ep-1", "step-1", 0.5, "loop", "detail", timestamp)
    assert risk.timestamp == timestamp


def test_failure_risk_accepts_huge_integer_timestamp() -> None:
    risk = FailureRisk("ep-1", "step-1", 0.5, "loop", "detail", 10**400)
    assert risk.timestamp == 10**400


def test_failure_risk_rejects_huge_integer_score_with_value_error() -> None:
    with pytest.raises(ValueError, match=r"score must be a finite number"):
        FailureRisk("ep-1", "step-1", 10**400, "loop", "detail", 1.0)


@pytest.mark.parametrize(
    "bad_severity",
    ["bogus", "INFO", "info ", 123, None, ["info"], "warning "],
)
def test_failure_risk_rejects_invalid_explicit_severity(
    bad_severity: Any,
) -> None:
    with pytest.raises(ValueError, match=r"invalid severity"):
        FailureRisk("ep-1", "step-1", 0.5, "loop", "detail", 1.0, severity=bad_severity)


@pytest.mark.parametrize(
    "severity",
    [SEVERITY_INFO, SEVERITY_WARNING, SEVERITY_CRITICAL],
)
def test_failure_risk_keeps_explicit_legal_severity(severity: str) -> None:
    # Score 0.1 derives "info", so an explicit warning/critical surviving
    # construction proves the caller's value is kept, not re-derived.
    risk = FailureRisk("ep-1", "step-1", 0.1, "loop", "detail", 1.0, severity=severity)
    assert risk.severity == severity


@pytest.mark.parametrize(
    "bad_detail",
    [123, ["oops"], None, True, False],
)
def test_failure_risk_rejects_non_string_detail(bad_detail: Any) -> None:
    with pytest.raises(ValueError, match=r"detail must be a string"):
        FailureRisk("ep-1", "step-1", 0.5, "loop", bad_detail, 1.0)


@pytest.mark.parametrize(
    "detail",
    ["", "loop detected"],
)
def test_failure_risk_accepts_valid_detail(detail: str) -> None:
    risk = FailureRisk("ep-1", "step-1", 0.5, "loop", detail, 1.0)
    assert risk.detail == detail
