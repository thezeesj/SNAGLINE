from typing import Any

import pytest

from snagline.risk import (
    SEVERITY_CRITICAL,
    SEVERITY_INFO,
    SEVERITY_WARNING,
    FailureRisk,
    TriggerType,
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


@pytest.mark.parametrize(
    "bad_trigger",
    [
        "",
        "LOOP",
        "loop ",
        " loop",
        "loop-now",
        "loop now",
        "loop!",
        "_loop",
        "loop_",
        "loop__now",
        "9loop",
        123,
        None,
        ["loop"],
    ],
)
def test_failure_risk_rejects_invalid_trigger(bad_trigger: Any) -> None:
    with pytest.raises(ValueError, match=r"invalid trigger"):
        FailureRisk("ep-1", "step-1", 0.5, bad_trigger, "detail", 1.0)


@pytest.mark.parametrize(
    "trigger",
    [
        "loop",
        "error_cascade",
        "latency_anomaly",
        "goal_drift",
        "ml_ensemble",
        "stagnation",
        "token_runaway",
        "budget_breach",
        "meltdown",
        "silent_abort",
        "governance_decay",
        "idle_gap",
        "wall_clock_budget",
        "near_duplicate_loop",
        "cycle",
        "stall",
        "side_effect_duplicate",
    ],
)
def test_failure_risk_accepts_each_legal_trigger(trigger: TriggerType) -> None:
    risk = FailureRisk("ep-1", "step-1", 0.5, trigger, "detail", 1.0)
    assert risk.trigger == trigger


@pytest.mark.parametrize("field_name", ["supersedes", "superseded_by"])
def test_failure_risk_rejects_invalid_superseding_trigger(field_name: str) -> None:
    kwargs: dict[str, Any] = {field_name: ("Bad Trigger",)}
    with pytest.raises(ValueError, match=rf"invalid {field_name} trigger"):
        FailureRisk("ep-1", "step-1", 0.5, "loop", "detail", 1.0, **kwargs)


def test_failure_risk_accepts_custom_trigger() -> None:
    risk = FailureRisk(
        "ep-1",
        "step-1",
        0.5,
        "custom_flag",  # type: ignore[arg-type]
        "detail",
        1.0,
        supersedes=("custom_flag",),  # type: ignore[arg-type]
        superseded_by=("healthy",),  # type: ignore[arg-type]
    )
    assert risk.trigger == "custom_flag"
    assert risk.supersedes == ("custom_flag",)
    assert risk.superseded_by == ("healthy",)


@pytest.mark.parametrize("field_name", ["supersedes", "superseded_by"])
def test_failure_risk_copies_mutable_superseding_triggers(field_name: str) -> None:
    values = ["custom_flag"]
    kwargs: dict[str, Any] = {field_name: values}
    risk = FailureRisk("ep-1", "step-1", 0.5, "loop", "detail", 1.0, **kwargs)
    values.append("Bad Trigger")
    assert getattr(risk, field_name) == ("custom_flag",)


@pytest.mark.parametrize("bad_ids", [(123,), (123, "step-9"), b"step-9"])
def test_failure_risk_rejects_invalid_superseded_step_ids(bad_ids: Any) -> None:
    with pytest.raises(ValueError, match=r"superseded_step_ids"):
        FailureRisk(
            "ep-1",
            "step-1",
            0.5,
            "loop",
            "detail",
            1.0,
            superseded_step_ids=bad_ids,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("bad_ids", [[""], ["   "], 123, None, {}])
def test_failure_risk_rejects_blank_or_non_container_superseded_step_ids(
    bad_ids: Any,
) -> None:
    with pytest.raises(ValueError, match=r"superseded_step_ids"):
        FailureRisk(
            "ep-1",
            "step-1",
            0.5,
            "loop",
            "detail",
            1.0,
            superseded_step_ids=bad_ids,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("bare_ids", ["step-9", b"step-9"])
def test_failure_risk_rejects_bare_string_superseded_step_ids(bare_ids: Any) -> None:
    with pytest.raises(
        ValueError, match=r"superseded_step_ids must be a tuple or list"
    ):
        FailureRisk(
            "ep-1",
            "step-1",
            0.5,
            "loop",
            "detail",
            1.0,
            superseded_step_ids=bare_ids,  # type: ignore[arg-type]
        )


def test_failure_risk_accepts_valid_superseded_step_ids() -> None:
    risk = FailureRisk(
        "ep-1",
        "step-1",
        0.5,
        "loop",
        "detail",
        1.0,
        superseded_step_ids=("step-2", "step-3"),
    )
    assert risk.superseded_step_ids == ("step-2", "step-3")


def test_failure_risk_copies_mutable_superseded_step_ids() -> None:
    values = ["step-2"]
    risk = FailureRisk(
        "ep-1",
        "step-1",
        0.5,
        "loop",
        "detail",
        1.0,
        superseded_step_ids=values,  # type: ignore[arg-type]
    )
    values.append("step-3")
    assert risk.superseded_step_ids == ("step-2",)


@pytest.mark.parametrize("field_name", ["supersedes", "superseded_by"])
def test_failure_risk_rejects_bare_string_superseding_triggers(field_name: str) -> None:
    kwargs: dict[str, Any] = {field_name: "loop"}  # type: ignore[dict-item]
    with pytest.raises(ValueError, match=rf"{field_name} must be a list or tuple"):
        FailureRisk("ep-1", "step-1", 0.5, "loop", "detail", 1.0, **kwargs)


def test_failure_risk_rejects_bare_bytes_superseding_triggers() -> None:
    with pytest.raises(ValueError, match="supersedes must be a list or tuple"):
        FailureRisk(
            "ep-1",
            "step-1",
            0.5,
            "loop",
            "detail",
            1.0,
            supersedes=b"loop",  # type: ignore[arg-type]
        )


def test_failure_risk_rejects_non_string_and_empty_ids() -> None:
    for field in ("episode_id", "step_id"):
        for bad_id in (123, None, "", "   ", "\t", "\n"):
            kwargs: dict[str, Any] = {
                "episode_id": "ep-1",
                "step_id": "step-1",
                "score": 0.5,
                "trigger": "loop",
                "detail": "detail",
                "timestamp": 1.0,
            }
            kwargs[field] = bad_id
            with pytest.raises(
                ValueError, match=rf"{field} must be a non-empty string"
            ):
                FailureRisk(**kwargs)


def test_failure_risk_accepts_valid_ids() -> None:
    risk = FailureRisk("ep-1", "step-1", 0.5, "loop", "detail", 1.0)
    assert risk.episode_id == "ep-1" and risk.step_id == "step-1"
