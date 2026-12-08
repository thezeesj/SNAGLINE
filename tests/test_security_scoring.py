import logging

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
