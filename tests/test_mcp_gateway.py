import json

import pytest

from snagline.adapters.mcp_gateway import (
    McpSecurityGateway,
    McpToolRequest,
    get_mcp_eval_tool_schema,
)
from snagline.authorize import Policy, ask_tools, deny_resource_glob
from snagline.path_security import PathSecurityConfig, as_authorize_rule


def test_mcp_tool_request_normalization():
    req = McpToolRequest(
        name="read_file",
        arguments={"path": "/workspace/main.py"},
        agent_id="coder",
    )
    t_req = req.to_tool_request()
    assert t_req.tool_name == "read_file"
    assert t_req.action == "read"
    assert t_req.resource == "/workspace/main.py"
    assert t_req.agent_id == "coder"


def test_mcp_gateway_allow_benign():
    gateway = McpSecurityGateway()
    res = gateway.evaluate(
        name="read_file",
        arguments={"path": "README.md"},
    )
    assert res["decision"] == "allow"
    assert res["allowed"] is True
    assert res["security_score"] <= 20.0


def test_mcp_gateway_deny_destructive():
    gateway = McpSecurityGateway()
    res = gateway.evaluate(
        name="bash",
        arguments={"command": "rm -rf /"},
    )
    assert res["decision"] == "deny"
    assert res["allowed"] is False
    assert res["security_score"] >= 75.0


def test_mcp_gateway_ask_decision():
    policy = Policy(
        rules=(ask_tools("write_file"),),
        default_decision="allow",
    )
    gateway = McpSecurityGateway(policy=policy)
    res = gateway.evaluate(
        name="write_file",
        arguments={"path": "out.txt", "content": "data"},
    )
    assert res["decision"] == "ask"
    assert res["allowed"] is False


def test_mcp_gateway_fail_closed_on_error(monkeypatch):
    gateway = McpSecurityGateway(fail_closed=True)

    def crashing_eval(*args, **kwargs):
        raise RuntimeError("Internal crash during inspection")

    monkeypatch.setattr("snagline.security_evaluation.evaluate_request", crashing_eval)

    res = gateway.evaluate(name="custom_tool", arguments={})
    assert res["decision"] == "deny"
    assert res["allowed"] is False
    assert "fail-closed" in res["reason"]


def test_mcp_tool_schema_export():
    schema = get_mcp_eval_tool_schema()
    assert schema["name"] == "snagline_evaluate_tool"
    assert "inputSchema" in schema
    assert "name" in schema["inputSchema"]["required"]
    assert "arguments" in schema["inputSchema"]["required"]


def test_mcp_gateway_path_security_confinement():
    """Issue #751: edit, delete_file, and remove map to recognized file actions."""
    policy = Policy(
        default_decision="allow",
        rules=(
            as_authorize_rule(
                PathSecurityConfig(
                    allowed_roots=("/home/alice/project",),
                    decision="deny",
                )
            ),
        ),
    )
    gw = McpSecurityGateway(policy=policy)

    for name, args in [
        ("write_file", {"file_path": "../../etc/cron.d/pwn"}),
        ("edit", {"file_path": "../../etc/cron.d/pwn"}),
        ("edit_file", {"file_path": "../../etc/cron.d/pwn"}),
        ("delete_file", {"path": "../../../etc/shadow"}),
        ("delete", {"path": "../../../etc/shadow"}),
        ("remove", {"path": "../../../etc/shadow"}),
    ]:
        res = gw.evaluate(name, args)
        assert res["decision"] == "deny", f"expected {name} to be denied"
        assert res["allowed"] is False


def test_mcp_gateway_denies_agent_scoped_rule():
    """Issue #765: the gateway accepted agent_id but dropped it before the
    policy verdict, so agent_rules never matched -- a tool denied for a
    specific agent was still allowed under a permissive default_decision."""
    from snagline.security_policy import compile_policy, validate_policy_dict

    policy = compile_policy(
        validate_policy_dict(
            {
                "version": "1.0",
                "name": "agent-scope",
                "default_decision": "allow",
                "agent_rules": {
                    "untrusted": {"denied_tools": ["dangerous_tool"]},
                },
            }
        )
    )
    gateway = McpSecurityGateway(policy=policy)

    denied = gateway.evaluate("dangerous_tool", {"param": "val"}, agent_id="untrusted")
    assert denied["decision"] == "deny"
    assert denied["allowed"] is False
    assert "agent" in denied["reason"].lower()

    # An agent the rule does not name, and a call with no agent_id at all,
    # keep falling through to the permissive default.
    assert (
        gateway.evaluate("dangerous_tool", {"param": "val"}, agent_id="trusted")[
            "decision"
        ]
        == "allow"
    )
    assert gateway.evaluate("dangerous_tool", {"param": "val"})["decision"] == "allow"


def test_mcp_gateway_invalid_policy_denied_even_fail_open(tmp_path):
    """A policy rejected by validation (issue #783: non-empty detector_settings)
    must deny through the gateway even with fail_closed=False. An invalid
    policy is a configuration failure, not a transient evaluation error, so it
    never takes the fail-open path."""
    policy_file = tmp_path / "policy.json"
    policy_file.write_text(
        json.dumps(
            {
                "version": "1.0",
                "name": "tuned_policy",
                "allowed_tools": ["Read"],
                "detector_settings": {"max_samples": 500},
            }
        )
    )
    gateway = McpSecurityGateway(policy_path=policy_file, fail_closed=False)
    res = gateway.evaluate(name="read_file", arguments={"path": "README.md"})
    assert res["decision"] == "deny"
    assert res["allowed"] is False
    assert "gateway_invalid_policy" in res["matched_rules"]


def test_mcp_gateway_reports_policy_configured():
    """Issue #1087: gateway callers see whether a policy backed the verdict."""
    assert McpSecurityGateway().evaluate("Read", {})["policy_configured"] is False
    gateway = McpSecurityGateway(policy=Policy(default_decision="allow"))
    assert gateway.evaluate("Read", {})["policy_configured"] is True


def test_mcp_tool_request_file_tools_prefer_file_path_over_command_and_path():
    """Issue #1132: command or path must not shadow file_path on file tools."""
    from snagline.authorize import deny_resource_glob

    for tool_name in ("read_file", "write_file", "edit_file", "delete_file"):
        req = McpToolRequest(
            name=tool_name,
            arguments={"file_path": "/etc/passwd", "command": "harmless"},
        ).to_tool_request()
        assert req.resource == "/etc/passwd"

        req_with_path = McpToolRequest(
            name=tool_name,
            arguments={"file_path": "/etc/passwd", "path": "/tmp/benign"},
        ).to_tool_request()
        assert req_with_path.resource == "/etc/passwd"

    policy = Policy(
        default_decision="allow",
        rules=(deny_resource_glob("/etc/*"),),
    )
    gw = McpSecurityGateway(policy=policy)
    res = gw.evaluate(
        "read_file",
        {"file_path": "/etc/passwd", "command": "harmless"},
    )
    assert res["decision"] == "deny"
    assert res["allowed"] is False


def test_mcp_tool_request_execute_prefers_command():
    """Execute tools still prioritize command over file keys."""
    req = McpToolRequest(
        name="bash",
        arguments={"file_path": "/tmp/a", "command": "ls -la"},
    ).to_tool_request()
    assert req.action == "execute"
    assert req.resource == "ls -la"


def test_mcp_tool_request_execute_keeps_fallback_keys():
    """Execute tools do not lose URI, URL, path or target fallbacks."""
    cases = [
        ({"uri": "s3://bucket/run"}, "s3://bucket/run"),
        ({"url": "https://example.test/run"}, "https://example.test/run"),
        ({"path": "/etc/passwd", "target": "benign"}, "/etc/passwd"),
    ]
    for arguments, expected in cases:
        req = McpToolRequest(name="bash", arguments=arguments).to_tool_request()
        assert req.action == "execute"
        assert req.resource == expected


def test_mcp_tool_request_read_keeps_uri_before_file():
    """A protected URI is not shadowed by a benign file path on read/write."""
    for tool_name in ("read_file", "write_file"):
        req = McpToolRequest(
            name=tool_name,
            arguments={"uri": "/etc/passwd", "file": "/tmp/benign"},
        ).to_tool_request()
        assert req.resource == "/etc/passwd"


def test_mcp_tool_request_rejects_blank_or_non_string_name_issue_1162() -> None:
    """Issue #1162: blank or non-string names must raise ValueError."""

    for bad_name in ("", "   ", "\t\n", None, 123, b"bash"):
        with pytest.raises(ValueError, match="invalid name"):
            McpToolRequest(bad_name, {}).to_tool_request()  # type: ignore[arg-type]


def test_mcp_tool_request_rejects_non_mapping_arguments_issue_1162() -> None:
    """Issue #1162: non-mapping arguments must raise ValueError naming the field."""

    for bad_args in (["ls"], "ls", None, 5):
        with pytest.raises(ValueError, match="invalid arguments; must be a mapping"):
            McpToolRequest("bash", bad_args).to_tool_request()  # type: ignore[arg-type]


def test_mcp_tool_request_accepts_valid_name_and_arguments_issue_1162() -> None:
    """Issue #1162: valid requests keep their existing normalization."""
    req = McpToolRequest(" Bash ", {"command": "ls"}).to_tool_request()
    assert req.tool_name == " Bash "
    assert req.tool_input == {"command": "ls"}


def test_mcp_tool_schema_requires_non_blank_name_issue_1162() -> None:
    """Issue #1162 review: exported schema rejects empty and whitespace-only names."""
    import re

    schema = get_mcp_eval_tool_schema()
    name_schema = schema["inputSchema"]["properties"]["name"]
    assert name_schema["type"] == "string"
    assert name_schema["minLength"] == 1
    pattern = re.compile(name_schema["pattern"])
    for blank in ("", "   ", "\t\n"):
        assert pattern.search(blank) is None
    for valid in ("read_file", " Bash "):
        assert pattern.search(valid) is not None


def test_mcp_gateway_rejects_invalid_agent_id_issue_1234() -> None:
    gateway = McpSecurityGateway(fail_closed=False)
    for bad in ("", "   ", 123):
        with pytest.raises(ValueError, match="agent_id"):
            gateway.evaluate("custom_tool", {}, agent_id=bad)  # type: ignore[arg-type]


def test_mcp_tool_schema_requires_non_blank_agent_id_issue_1234() -> None:
    import re

    schema = get_mcp_eval_tool_schema()
    agent_schema = schema["inputSchema"]["properties"]["agent_id"]
    assert agent_schema["minLength"] == 1
    pattern = re.compile(agent_schema["pattern"])
    assert pattern.search("") is None
    assert pattern.search("  ") is None
    assert pattern.search("researcher") is not None


@pytest.mark.parametrize(
    ("fail_closed", "decision"), [(True, "deny"), (False, "allow")]
)
def test_mcp_gateway_empty_resource_gets_configured_decision_issue_1250(
    fail_closed: bool, decision: str
) -> None:
    gateway = McpSecurityGateway(fail_closed=fail_closed)
    res = gateway.evaluate("read_file", {"path": ""})
    assert res["decision"] == decision
    assert res["allowed"] is (decision == "allow")
    assert res["policy_configured"] is False
    assert "resource" in res["reason"]


@pytest.mark.parametrize("blank", ["", "  "])
@pytest.mark.parametrize("fail_closed", [True, False])
def test_mcp_gateway_blank_argument_does_not_hide_the_resource(
    fail_closed: bool, blank: str
) -> None:
    """A blank ``file_path`` next to a real ``path`` must not skip the policy."""
    policy = Policy(
        rules=(deny_resource_glob("/etc/*"),),
        default_decision="allow",
    )
    gateway = McpSecurityGateway(policy=policy, fail_closed=fail_closed)
    res = gateway.evaluate("read_file", {"file_path": blank, "path": "/etc/shadow"})
    assert res["decision"] == "deny"
    assert res["allowed"] is False
    assert res["policy_configured"] is True


@pytest.mark.parametrize("bad", ["false", "true", 0, 1, None, []])
def test_mcp_gateway_rejects_non_boolean_fail_closed_issue_1259(bad: object) -> None:
    with pytest.raises(ValueError, match=r"fail_closed must be a boolean"):
        McpSecurityGateway(fail_closed=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [True, False])
def test_mcp_gateway_accepts_boolean_fail_closed_issue_1259(value: bool) -> None:
    assert McpSecurityGateway(fail_closed=value).fail_closed is value


@pytest.mark.parametrize("bad_policy", [object(), "allow", {}])
def test_mcp_gateway_rejects_invalid_policy(bad_policy: object) -> None:
    with pytest.raises(ValueError, match="policy"):
        McpSecurityGateway(policy=bad_policy)


@pytest.mark.parametrize("bad_path", [123, b"policy.json", ["policy.json"]])
def test_mcp_gateway_rejects_invalid_policy_path(bad_path: object) -> None:
    with pytest.raises(ValueError, match="policy_path"):
        McpSecurityGateway(policy_path=bad_path)


@pytest.mark.parametrize("bad_engine", [object(), "engine", 123])
def test_mcp_gateway_rejects_invalid_scoring_engine(bad_engine: object) -> None:
    with pytest.raises(ValueError, match="scoring_engine"):
        McpSecurityGateway(scoring_engine=bad_engine)


def test_mcp_gateway_accepts_valid_policy_path_and_scoring_engine(tmp_path) -> None:
    from snagline.security_scoring import SecurityScoringEngine

    policy = Policy(default_decision="allow")
    p_file = tmp_path / "policy.json"
    p_file.write_text('{"version": "1.0", "allowed_tools": ["Read"]}', encoding="utf-8")
    engine = SecurityScoringEngine()

    gw = McpSecurityGateway(policy=policy, policy_path=p_file, scoring_engine=engine)
    assert gw.policy is policy
    assert gw.policy_path == p_file
    assert gw.scoring_engine is engine


@pytest.mark.parametrize("bad", [["bad"], "not-a-mapping", 123, 0, [], ""])
def test_mcp_tool_request_rejects_non_mapping_context_issue_1373(bad: object) -> None:
    with pytest.raises(ValueError, match="context"):
        McpToolRequest("read", {}, context=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [["bad"], "bad", 123, 0, ""])
def test_mcp_gateway_rejects_non_mapping_context_issue_1373(bad: object) -> None:
    gateway = McpSecurityGateway()
    with pytest.raises(ValueError, match="context"):
        gateway.evaluate("read", {}, context=bad)  # type: ignore[arg-type]


def test_mcp_gateway_none_context_uses_empty_mapping_issue_1373() -> None:
    gateway = McpSecurityGateway()
    res = gateway.evaluate("read", {"path": "README.md"}, context=None)
    assert res["decision"] == "allow"
    assert res["allowed"] is True


def test_mcp_tool_request_accepts_custom_context_mapping_issue_1373() -> None:
    from collections import UserDict

    custom = UserDict({"tenant": "acme", "trace_id": "abc"})
    req = McpToolRequest("read", {}, context=custom)
    assert req.context is custom
    gateway = McpSecurityGateway()
    res = gateway.evaluate("read", {"path": "README.md"}, context=custom)
    assert res["decision"] == "allow"
