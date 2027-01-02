import logging
from decimal import Decimal

import pytest

from snagline.authorize import Policy, ToolRequest
from snagline.security_scoring import (
    SecurityScoringEngine,
)


def test_security_scoring_baseline_sensitivity():
    engine = SecurityScoringEngine(ask_threshold=40.0, deny_threshold=75.0)

    # Benign read tool
    res_read = engine.evaluate(tool_name="Read")
    assert res_read.score == 5.0
    assert res_read.decision == "allow"
    assert len(res_read.factors) == 1
    assert res_read.factors[0].name == "tool_sensitivity"

    # Shell execution tool
    res_bash = engine.evaluate(tool_name="Bash")
    assert res_bash.score == 35.0
    assert res_bash.decision == "allow"


def test_security_scoring_action_fallback():
    """Issue #753: an unrecognized tool name falls back to the action-word
    sensitivity instead of the unknown-tool baseline."""
    engine = SecurityScoringEngine()

    # A mutating tool the caller declares as "delete" scores 30, not the 25 baseline.
    res = engine.evaluate(tool_name="cleanup_files", action="delete")
    assert res.score == 30.0
    assert res.factors[0].name == "tool_sensitivity"
    assert "action 'delete'" in res.factors[0].reason

    # A reader with an unrecognized name scores like a read, not like an unknown tool.
    assert engine.evaluate(tool_name="fetch_weather", action="read").score == 5.0

    # The tool name still wins when it has its own entry.
    assert engine.evaluate(tool_name="read_file", action="read").score == 5.0
    assert engine.evaluate(tool_name="rm", action="delete").score == 30.0

    # With neither a known name nor a known action, the baseline still applies.
    res_unknown = engine.evaluate(tool_name="CustomTool")
    assert res_unknown.score == 25.0
    assert res_unknown.factors[0].name == "unknown_tool_penalty"


def test_security_scoring_findings_impact():
    engine = SecurityScoringEngine(ask_threshold=40.0, deny_threshold=75.0)

    # Bash tool (35) + medium finding (25) = 60 -> ask
    res = engine.evaluate(
        tool_name="Bash",
        findings=[
            {
                "rule_id": "rule_suspicious_redirect",
                "severity": "medium",
                "reason": "Redirect detected",
            }
        ],
    )
    assert res.score >= 50.0
    assert res.decision == "ask"
    assert "rule_suspicious_redirect" in res.rule_ids

    # Bash tool (35) + critical finding (80) = raw 115 -> clamped/scaled > 75 -> deny
    res_crit = engine.evaluate(
        tool_name="Bash",
        findings=[
            {
                "rule_id": "rule_destructive",
                "severity": "critical",
                "reason": "Destructive rm command",
            }
        ],
    )
    assert res_crit.score >= 75.0
    assert res_crit.decision == "deny"


def test_security_scoring_threshold_boundaries():
    with pytest.raises(ValueError, match="Invalid thresholds"):
        SecurityScoringEngine(ask_threshold=80.0, deny_threshold=40.0)

    with pytest.raises(ValueError, match="Invalid thresholds"):
        SecurityScoringEngine(ask_threshold=-5.0)

    engine = SecurityScoringEngine(ask_threshold=30.0, deny_threshold=70.0)
    assert engine.ask_threshold == 30.0
    assert engine.deny_threshold == 70.0


def test_security_scoring_explainability():
    engine = SecurityScoringEngine()
    res = engine.evaluate(
        tool_name="CustomTool",
        findings=[
            {"rule_id": "r1", "severity": "low", "reason": "Minor note"},
            {"rule_id": "r2", "severity": "high", "reason": "Dangerous operation"},
        ],
    )
    d = res.to_dict()
    assert "score" in d
    assert "factors" in d
    assert len(d["factors"]) == 3
    assert any(f["name"] == "unknown_tool_penalty" for f in d["factors"])
    assert any(f["rule_id"] == "r1" for f in d["factors"])
    assert any(f["rule_id"] == "r2" for f in d["factors"])


def test_security_scoring_policy_integration():
    engine = SecurityScoringEngine(ask_threshold=30.0, deny_threshold=70.0)
    policy = Policy(rules=(engine.as_authorize_rule(),), default_decision="allow")

    # Read tool scores 5 -> below ask threshold (30) -> allow
    req_read = ToolRequest("Read", "read", tool_input={"path": "test.py"})
    assert policy.decide(req_read).decision == "allow"

    # Bash tool scores 35 -> above ask threshold (30) -> ask
    req_bash = ToolRequest("Bash", "execute", tool_input={"command": "ls -la"})
    res_bash = policy.decide(req_bash)
    assert res_bash.decision == "ask"
    assert "Security risk score" in res_bash.reason


def test_security_scoring_rejects_nonfinite_unknown_tool_sensitivity():
    """A NaN sensitivity makes the composite score NaN, every threshold
    comparison on it is False, and the engine silently returns "allow" (issue
    #738); reject it at the constructor like the sinks did for #432."""
    with pytest.raises(ValueError, match="unknown_tool_sensitivity must be finite"):
        SecurityScoringEngine(unknown_tool_sensitivity=float("nan"))
    with pytest.raises(ValueError, match="unknown_tool_sensitivity must be finite"):
        SecurityScoringEngine(unknown_tool_sensitivity=float("inf"))
    with pytest.raises(ValueError, match="unknown_tool_sensitivity must be finite"):
        SecurityScoringEngine(unknown_tool_sensitivity=float("-inf"))


def test_security_scoring_rejects_nonfinite_tool_sensitivity():
    with pytest.raises(
        ValueError, match=r"tool_sensitivities\['bash'\] must be finite"
    ):
        SecurityScoringEngine(tool_sensitivities={"bash": float("nan")})
    with pytest.raises(
        ValueError, match=r"tool_sensitivities\['bash'\] must be finite"
    ):
        SecurityScoringEngine(tool_sensitivities={"bash": float("inf")})


def test_security_scoring_rejects_out_of_range_sensitivities():
    """Negative sensitivities must not cancel findings into a 0.0 allow score,
    and values above 100.0 exceed the documented 0-100 scale (issue #802)."""
    for bad in (-100.0, -0.01, 100.01):
        with pytest.raises(
            ValueError,
            match=r"unknown_tool_sensitivity must be within \[0\.0, 100\.0\]",
        ):
            SecurityScoringEngine(unknown_tool_sensitivity=bad)

        with pytest.raises(
            ValueError,
            match=r"tool_sensitivities\['bash'\] must be within \[0\.0, 100\.0\]",
        ):
            SecurityScoringEngine(tool_sensitivities={"bash": bad})


def test_security_scoring_accepts_boundary_sensitivities():
    engine = SecurityScoringEngine(
        unknown_tool_sensitivity=0.0,
        tool_sensitivities={"bash": 100.0, "read": 0.0},
    )
    assert engine.unknown_tool_sensitivity == 0.0
    assert engine.tool_sensitivities["bash"] == 100.0
    assert engine.tool_sensitivities["read"] == 0.0

    # Zero sensitivity does not cancel a critical finding
    res = engine.evaluate(
        "mystery_tool",
        findings=[
            {
                "rule_id": "secret_exposure",
                "severity": "critical",
                "reason": "exposed key",
            }
        ],
    )
    assert res.score >= 70.0
    assert res.decision in ("ask", "deny")


def test_security_scoring_rejects_bool_thresholds_and_sensitivities():
    """Bool thresholds silently coerce to 0.0/1.0, misconfiguring the engine
    (issue #983); reject them the same way config.validate_halt_timeout_s does."""
    with pytest.raises(ValueError, match="not bool"):
        SecurityScoringEngine(ask_threshold=True)
    with pytest.raises(ValueError, match="not bool"):
        SecurityScoringEngine(deny_threshold=False)
    with pytest.raises(ValueError, match="not bool"):
        SecurityScoringEngine(ask_threshold=False, deny_threshold=True)
    with pytest.raises(ValueError, match="not bool"):
        SecurityScoringEngine(unknown_tool_sensitivity=True)
    with pytest.raises(ValueError, match="not bool"):
        SecurityScoringEngine(tool_sensitivities={"bash": False})


def _finding_impact(engine, severity):
    res = engine.evaluate(
        tool_name="Read",
        findings=[{"rule_id": "rule_x", "severity": severity, "reason": "r"}],
    )
    finding = next(f for f in res.factors if f.name == "finding_rule_x")
    assert res.score == 5.0 + finding.impact
    return finding.impact


def test_security_scoring_info_and_warning_severities():
    """Issue #781: info and warning have their own rungs on the severity ladder."""
    engine = SecurityScoringEngine()
    assert _finding_impact(engine, "info") == 10.0
    assert _finding_impact(engine, "warning") == 35.0
    assert _finding_impact(engine, "WARNING") == 35.0


def test_security_scoring_unknown_severity_logs_warning(caplog):
    """Issue #781: an unknown severity keeps the 25.0 default but is logged."""
    engine = SecurityScoringEngine()
    with caplog.at_level(logging.WARNING, logger="snagline"):
        assert _finding_impact(engine, "sev-bogus") == 25.0
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "sev-bogus" in warnings[0].getMessage()
    assert "rule_x" in warnings[0].getMessage()


def test_security_scoring_known_severity_does_not_warn(caplog):
    engine = SecurityScoringEngine()
    with caplog.at_level(logging.WARNING, logger="snagline"):
        _finding_impact(engine, "medium")
    assert not caplog.records


def test_security_scoring_accepts_integer_thresholds():
    """Issue #983: integer thresholds and sensitivities must be accepted."""
    engine = SecurityScoringEngine(
        ask_threshold=50,
        deny_threshold=80,
    )
    assert engine.ask_threshold == 50.0
    assert engine.deny_threshold == 80.0


@pytest.mark.parametrize("bad", ["40", b"40", bytearray(b"40"), None, object(), 40j])
def test_security_scoring_rejects_non_numeric_thresholds(bad):
    """Issue #1008: a threshold typo used to raise TypeError from the chained
    range comparison, so a caller's `except ValueError` guard missed it."""
    with pytest.raises(ValueError, match="ask_threshold must be a number"):
        SecurityScoringEngine(ask_threshold=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="deny_threshold must be a number"):
        SecurityScoringEngine(deny_threshold=bad)  # type: ignore[arg-type]


def test_security_scoring_rejects_non_mapping_tool_sensitivities():
    """Issue #1008: a bare string used to reach `.items()` and raise AttributeError."""
    with pytest.raises(ValueError, match="tool_sensitivities must be a mapping"):
        SecurityScoringEngine(tool_sensitivities="read")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tool_sensitivities must be a mapping"):
        SecurityScoringEngine(tool_sensitivities=[("bash", 50.0)])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tool_sensitivities must be a mapping"):
        SecurityScoringEngine(tool_sensitivities=b"bash")  # type: ignore[arg-type]


def test_security_scoring_numeric_thresholds_and_mappings_are_unchanged():
    """Controls: numbers keep their old behaviour, including the range check,
    and a real Mapping (not only a dict) still works."""
    from types import MappingProxyType

    engine = SecurityScoringEngine(
        ask_threshold=40,
        deny_threshold=75.5,
        tool_sensitivities=MappingProxyType({"bash": 80}),
    )
    assert engine.ask_threshold == 40.0
    assert engine.deny_threshold == 75.5
    assert engine.tool_sensitivities["bash"] == 80.0

    with pytest.raises(ValueError, match="Invalid thresholds"):
        SecurityScoringEngine(ask_threshold=80.0, deny_threshold=40.0)
    with pytest.raises(ValueError, match="Invalid thresholds"):
        SecurityScoringEngine(ask_threshold=-5.0)


def test_security_scoring_keeps_decimal_and_fraction_thresholds():
    """Review of #1011: `numbers.Real` rejected Decimal, which worked before."""
    from decimal import Decimal
    from fractions import Fraction

    engine = SecurityScoringEngine(
        ask_threshold=Decimal("40"),  # type: ignore[arg-type]
        deny_threshold=Fraction(151, 2),  # type: ignore[arg-type]
    )
    assert engine.ask_threshold == 40.0
    assert engine.deny_threshold == 75.5
    assert isinstance(engine.ask_threshold, float)
    assert isinstance(engine.deny_threshold, float)


def test_security_scoring_out_of_range_thresholds_raise_value_error():
    """A threshold just above 100 must not round onto the boundary, and an int
    too large for a float must raise ValueError, not OverflowError."""
    from decimal import Decimal
    from fractions import Fraction

    just_above = Fraction(100 * 10**30 + 1, 10**30)
    assert float(just_above) == 100.0
    with pytest.raises(ValueError, match="Invalid thresholds"):
        SecurityScoringEngine(deny_threshold=just_above)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid thresholds"):
        SecurityScoringEngine(deny_threshold=Decimal("100.0000000000000000001"))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="deny_threshold must be within"):
        SecurityScoringEngine(deny_threshold=10**400)
    with pytest.raises(ValueError, match="ask_threshold must be within"):
        SecurityScoringEngine(ask_threshold=-(10**400))
    for not_a_number in (float("nan"), Decimal("NaN")):
        with pytest.raises(ValueError):
            SecurityScoringEngine(ask_threshold=not_a_number)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", ["50", b"50", bytearray(b"50"), None, object()])
def test_security_scoring_rejects_non_number_tool_sensitivity(bad):
    """A string, bytes or None sensitivity is rejected, not coerced (#1014)."""
    with pytest.raises(
        ValueError, match=r"tool_sensitivities\['bash'\] must be a number"
    ):
        SecurityScoringEngine(tool_sensitivities={"bash": bad})


@pytest.mark.parametrize("bad", ["25", b"25", None])
def test_security_scoring_rejects_non_number_unknown_tool_sensitivity(bad):
    with pytest.raises(ValueError, match="unknown_tool_sensitivity must be a number"):
        SecurityScoringEngine(unknown_tool_sensitivity=bad)


@pytest.mark.parametrize("bad_key", [1, None, b"bash", ("bash",)])
def test_security_scoring_rejects_non_string_tool_names(bad_key):
    """A non-str key raises ValueError, not AttributeError from .lower() (#1014)."""
    with pytest.raises(ValueError, match="tool_sensitivities keys must be strings"):
        SecurityScoringEngine(tool_sensitivities={bad_key: 50})


@pytest.mark.parametrize("bad_key", ["", "   ", "\t\n"])
def test_security_scoring_rejects_blank_tool_names(bad_key):
    with pytest.raises(ValueError, match="tool_sensitivities keys must be non-empty"):
        SecurityScoringEngine(tool_sensitivities={bad_key: 10})


def test_security_scoring_normalizes_padded_tool_names():
    engine = SecurityScoringEngine(tool_sensitivities={"  Deploy ": 12})

    assert engine.tool_sensitivities["deploy"] == 12.0
    assert "  deploy " not in engine.tool_sensitivities
    assert engine.evaluate("deploy").score == 12.0


def test_security_scoring_rejects_duplicate_normalized_tool_names():
    # " Deploy " and "deploy" are the same key after normalization, so the
    # second value would silently overwrite the first.
    with pytest.raises(ValueError, match="must be unique after"):
        SecurityScoringEngine(tool_sensitivities={" Deploy ": 90, "deploy": 5})


def test_security_scoring_keeps_numeric_sensitivities_working():
    engine = SecurityScoringEngine(
        tool_sensitivities={
            "bash": 50.0,
            "read": Decimal("12.5"),  # type: ignore[dict-item]
            "grep": 7,
        },
        unknown_tool_sensitivity=Decimal("30"),  # type: ignore[arg-type]
    )

    assert engine.tool_sensitivities["bash"] == 50.0
    assert engine.tool_sensitivities["read"] == 12.5
    assert engine.tool_sensitivities["grep"] == 7.0
    assert engine.unknown_tool_sensitivity == 30.0


def test_security_scoring_huge_int_sensitivity_is_out_of_range():
    with pytest.raises(
        ValueError, match=r"tool_sensitivities\['bash'\] must be within"
    ):
        SecurityScoringEngine(tool_sensitivities={"bash": 10**400})


def test_evaluate_rejects_invalid_tool_name_and_action() -> None:
    engine = SecurityScoringEngine()
    with pytest.raises(
        ValueError, match="tool_name must be a non-empty, non-whitespace string"
    ):
        engine.evaluate(None)  # type: ignore[arg-type]
    with pytest.raises(
        ValueError, match="tool_name must be a non-empty, non-whitespace string"
    ):
        engine.evaluate("   ")
    with pytest.raises(ValueError, match="action must be a string"):
        engine.evaluate("Read", action=123)  # type: ignore[arg-type]


@pytest.mark.parametrize("findings", ["bad", "", {}, {"rule_id": "r"}, 5, 0])
def test_evaluate_rejects_findings_that_are_not_a_list(findings: object) -> None:
    with pytest.raises(ValueError, match="findings must be a list"):
        SecurityScoringEngine().evaluate("Read", findings=findings)  # type: ignore[arg-type]


@pytest.mark.parametrize("item", [123, "bad", None, ["rule_id"]])
def test_evaluate_names_the_finding_that_is_not_a_mapping(item: object) -> None:
    findings = [{"rule_id": "r"}, item]
    with pytest.raises(ValueError, match=r"findings\[1\] must be a mapping"):
        SecurityScoringEngine().evaluate("Read", findings=findings)  # type: ignore[arg-type]


def test_evaluate_scores_a_tuple_of_findings_like_a_list() -> None:
    engine = SecurityScoringEngine()
    finding = {"rule_id": "r", "severity": "high"}
    as_tuple = engine.evaluate("Read", findings=(finding,))  # type: ignore[arg-type]
    assert as_tuple == engine.evaluate("Read", findings=[finding])
    assert engine.evaluate("Read", findings=[]) == engine.evaluate("Read")


@pytest.mark.parametrize("bad", ["false", "true", 0, 1, None, []])
def test_security_scoring_rejects_non_boolean_fail_closed_issue_1259(
    bad: object,
) -> None:
    with pytest.raises(ValueError, match=r"fail_closed must be a boolean"):
        SecurityScoringEngine(fail_closed=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [True, False])
def test_security_scoring_accepts_boolean_fail_closed_issue_1259(value: bool) -> None:
    assert SecurityScoringEngine(fail_closed=value).fail_closed is value


@pytest.mark.parametrize("bad_rule_id", [123, ["x"], None, "", "   ", {"id": 1}])
def test_evaluate_rejects_invalid_finding_rule_id(bad_rule_id: object) -> None:
    engine = SecurityScoringEngine()
    with pytest.raises(ValueError) as excinfo:
        engine.evaluate(
            "Read",
            findings=[{"severity": "high", "rule_id": bad_rule_id}],  # type: ignore[list-item]
        )
    assert "findings[0].rule_id" in str(excinfo.value)


@pytest.mark.parametrize("bad_reason", [123, None, ["bad"], {"msg": "x"}, True])
def test_evaluate_rejects_invalid_finding_reason(bad_reason: object) -> None:
    engine = SecurityScoringEngine()
    with pytest.raises(ValueError) as excinfo:
        engine.evaluate(
            "Read",
            findings=[
                {"severity": "low", "rule_id": "ok_rule"},
                {"severity": "high", "rule_id": "r2", "reason": bad_reason},  # type: ignore[dict-item]
            ],
        )
    assert "findings[1].reason" in str(excinfo.value)


def test_evaluate_finding_defaults_and_valid_fields_unchanged() -> None:
    engine = SecurityScoringEngine()
    result = engine.evaluate(
        "Read",
        findings=[
            {"severity": "high"},
            {
                "severity": "medium",
                "rule_id": "custom_rule",
                "reason": "Explicit reason",
            },
        ],
    )
    payload = result.to_dict()
    assert payload["rule_ids"] == ["unspecified_rule", "custom_rule"]
    assert payload["factors"][1]["reason"] == "Security finding from unspecified_rule"
    assert payload["factors"][2]["reason"] == "Explicit reason"
