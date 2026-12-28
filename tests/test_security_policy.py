import json
import logging
import sys
from pathlib import Path

import pytest

from snagline.authorize import ToolRequest
from snagline.path_security import PathSecurityConfig
from snagline.security_policy import (
    AgentRuleSpec,
    PolicyValidationError,
    SecurityPolicySchema,
    compile_policy,
    load_security_policy,
    validate_policy_dict,
)


def test_valid_security_policy_schema():
    raw = {
        "version": "1.0",
        "name": "prod_guard",
        "profile": "fail_closed",
        "default_decision": "deny",
        "allowed_tools": ["Read", "Grep"],
        "denied_tools": ["Bash", "Delete"],
        "ask_tools": ["Write"],
        "allowed_roots": ["/var/data"],
        "agent_rules": {
            "researcher": {
                "allowed_tools": ["Read"],
                "denied_tools": ["Bash"],
                "ask_tools": [],
            }
        },
        "detector_settings": {},
    }
    schema = validate_policy_dict(raw)
    assert schema.name == "prod_guard"
    assert schema.profile == "fail_closed"
    assert schema.default_decision == "deny"
    assert schema.allowed_tools == ["Read", "Grep"]
    assert schema.detector_settings == {}
    assert "researcher" in schema.agent_rules


def test_reject_unknown_policy_fields():
    raw = {
        "version": "1.0",
        "name": "test",
        "unknown_extra_field": "danger",
    }
    with pytest.raises(PolicyValidationError, match="Unknown field in security policy"):
        validate_policy_dict(raw)


def test_reject_nonempty_detector_settings_until_implemented():
    """Issue #783: the field validated and round-tripped but compile_policy
    never consumed it, so tuning was silently dropped. Until it is wired
    through, a non-empty block must fail loudly, like an unknown field."""
    with pytest.raises(PolicyValidationError, match="not implemented yet"):
        validate_policy_dict(
            {"version": "1.0", "detector_settings": {"max_samples": 500}}
        )


def test_empty_detector_settings_block_still_valid():
    """An absent or explicitly empty detector_settings block stays valid."""
    schema = validate_policy_dict({"version": "1.0", "detector_settings": {}})
    assert schema.detector_settings == {}


def test_compile_policy_rejects_direct_schema_with_detector_settings():
    """A SecurityPolicySchema built directly, bypassing validate_policy_dict,
    must hit the same #783 guard in compile_policy - otherwise the settings
    are silently dropped, the original hole."""
    schema = SecurityPolicySchema(detector_settings={"max_samples": 500})
    with pytest.raises(PolicyValidationError, match="not implemented yet"):
        compile_policy(schema)


def test_documented_example_policy_validates_and_compiles():
    """The example in docs/SECURITY_POLICY.md must load and compile, so the
    doc and the validator cannot drift independently (issue #783)."""
    pytest.importorskip("yaml")
    doc = Path(__file__).resolve().parent.parent / "docs" / "SECURITY_POLICY.md"
    text = doc.read_text(encoding="utf-8")
    block = text.split("```yaml", 1)[1].split("```", 1)[0]
    schema = load_security_policy(block)
    assert schema.name == "production_sandbox_policy"
    policy = compile_policy(schema)
    assert policy.policy_id == "production_sandbox_policy"

    # Compiled behaviour derived from the documented rules, so the doc and
    # the validator cannot drift into a compiled-but-wrong policy (#783).
    assert policy.decide(ToolRequest("Read", "read")).decision == "allow"
    assert policy.decide(ToolRequest("Write", "write")).decision == "ask"
    assert policy.decide(ToolRequest("Bash", "execute")).decision == "deny"
    assert policy.decide(ToolRequest("Deploy", "push")).decision == "deny"
    subagent_write = ToolRequest("Write", "write", agent_id="untrusted_subagent")
    assert policy.decide(subagent_write).decision == "deny"


def test_reject_invalid_field_types():
    with pytest.raises(PolicyValidationError, match="must be a list of strings"):
        validate_policy_dict({"version": "1.0", "allowed_tools": "Read"})

    with pytest.raises(PolicyValidationError, match="Invalid default_decision"):
        validate_policy_dict({"version": "1.0", "default_decision": "invalid_choice"})

    with pytest.raises(PolicyValidationError, match="Invalid profile"):
        validate_policy_dict({"version": "1.0", "profile": "unsupported_profile"})


def test_reject_conflicting_tool_rules():
    raw = {
        "version": "1.0",
        "allowed_tools": ["Bash", "Read"],
        "denied_tools": ["Bash"],
    }
    with pytest.raises(PolicyValidationError, match="Conflicting tool rules"):
        validate_policy_dict(raw)


def test_compile_policy_execution():
    raw = {
        "version": "1.0",
        "default_decision": "ask",
        "allowed_tools": ["Read"],
        "denied_tools": ["Bash"],
        "ask_tools": ["Deploy"],
        "agent_rules": {
            "untrusted_agent": {
                "denied_tools": ["Read"],
                "allowed_tools": [],
                "ask_tools": [],
            }
        },
    }
    schema = validate_policy_dict(raw)
    policy = compile_policy(schema)

    # General requests
    assert policy.decide(ToolRequest("Read", "read")).decision == "allow"
    assert policy.decide(ToolRequest("Bash", "execute")).decision == "deny"
    assert policy.decide(ToolRequest("Deploy", "push")).decision == "ask"
    assert policy.decide(ToolRequest("Custom", "other")).decision == "ask"

    # Per-agent override: untrusted_agent is denied Read
    req_agent = ToolRequest("Read", "read", agent_id="untrusted_agent")
    assert policy.decide(req_agent).decision == "deny"


def test_load_security_policy_json(tmp_path: Path):
    data = {
        "version": "1.0",
        "name": "json_policy",
        "allowed_tools": ["Grep"],
        "default_decision": "allow",
    }
    file_path = tmp_path / "policy.json"
    file_path.write_text(json.dumps(data), encoding="utf-8")

    schema = load_security_policy(file_path)
    assert schema.name == "json_policy"
    assert schema.allowed_tools == ["Grep"]


def test_reject_conflicting_agent_tool_rules():
    """Issue #741: the per-agent conflict check must reject all three pairs, like the global one."""
    with pytest.raises(PolicyValidationError, match=r"in both denied and ask"):
        validate_policy_dict(
            {
                "version": "1.0",
                "agent_rules": {
                    "worker": {"denied_tools": ["Bash"], "ask_tools": ["Bash"]}
                },
            }
        )

    with pytest.raises(PolicyValidationError, match=r"in both allowed and ask"):
        validate_policy_dict(
            {
                "version": "1.0",
                "agent_rules": {
                    "worker": {
                        "allowed_tools": ["Bash"],
                        "ask_tools": ["Bash"],
                    }
                },
            }
        )

    with pytest.raises(PolicyValidationError, match=r"in both allowed and denied"):
        validate_policy_dict(
            {
                "version": "1.0",
                "agent_rules": {
                    "worker": {
                        "allowed_tools": ["Bash"],
                        "denied_tools": ["Bash"],
                    }
                },
            }
        )

    # The message names the agent and both lists
    with pytest.raises(PolicyValidationError, match=r"'worker'.*'Bash'.*allowed.*ask"):
        validate_policy_dict(
            {
                "version": "1.0",
                "agent_rules": {
                    "worker": {
                        "allowed_tools": ["Bash"],
                        "ask_tools": ["Bash"],
                    }
                },
            }
        )


def test_agent_list_conflicts_with_global_list_still_valid():
    """Issue #741: the new checks are scoped per agent.

    A tool shared between an agent's list and a *global* list is not a
    conflict at validation time (see #782 for how the two combine).
    """
    raw = {
        "version": "1.0",
        "allowed_tools": ["Read"],
        "denied_tools": ["Bash"],
        "ask_tools": ["Write"],
        "agent_rules": {
            "researcher": {
                "allowed_tools": ["Bash"],
                "ask_tools": ["Read"],
                "denied_tools": ["Write"],
            }
        },
    }
    schema = validate_policy_dict(raw)
    assert schema.agent_rules["researcher"].allowed_tools == ["Bash"]


def _shadow_warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        r
        for r in caplog.records
        if r.name == "snagline" and "agent-level allow has no effect" in r.getMessage()
    ]


def test_agent_allow_shadowed_by_global_deny_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Issue #782: a global deny beats an agent allow; say so at compile time."""
    schema = validate_policy_dict(
        {
            "version": "1.0",
            "denied_tools": ["Bash"],
            "agent_rules": {"researcher": {"allowed_tools": ["Bash"]}},
        }
    )
    with caplog.at_level(logging.WARNING, logger="snagline"):
        policy = compile_policy(schema)

    warnings = _shadow_warnings(caplog)
    assert len(warnings) == 1
    assert warnings[0].levelno == logging.WARNING
    message = warnings[0].getMessage()
    assert "'researcher'" in message
    assert "'Bash'" in message
    # Strictest-wins is unchanged: the global deny still decides.
    req = ToolRequest("Bash", "execute", agent_id="researcher")
    assert policy.decide(req).decision == "deny"


def test_agent_allow_shadowed_by_global_ask_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    schema = validate_policy_dict(
        {
            "version": "1.0",
            "ask_tools": ["Write"],
            "agent_rules": {"researcher": {"allowed_tools": ["Write"]}},
        }
    )
    with caplog.at_level(logging.WARNING, logger="snagline"):
        policy = compile_policy(schema)

    warnings = _shadow_warnings(caplog)
    assert len(warnings) == 1
    assert "'researcher'" in warnings[0].getMessage()
    assert "'Write'" in warnings[0].getMessage()
    req = ToolRequest("Write", "write", agent_id="researcher")
    assert policy.decide(req).decision == "ask"


def test_agent_allow_without_conflict_does_not_warn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    schema = validate_policy_dict(
        {
            "version": "1.0",
            "default_decision": "deny",
            "denied_tools": ["Bash"],
            "agent_rules": {"researcher": {"allowed_tools": ["Read"]}},
        }
    )
    with caplog.at_level(logging.WARNING, logger="snagline"):
        policy = compile_policy(schema)

    assert _shadow_warnings(caplog) == []
    req = ToolRequest("Read", "read", agent_id="researcher")
    assert policy.decide(req).decision == "allow"


def test_agent_deny_over_global_allow_does_not_warn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    schema = validate_policy_dict(
        {
            "version": "1.0",
            "allowed_tools": ["Read"],
            "agent_rules": {"researcher": {"denied_tools": ["Read"]}},
        }
    )
    with caplog.at_level(logging.WARNING, logger="snagline"):
        policy = compile_policy(schema)

    assert _shadow_warnings(caplog) == []
    req = ToolRequest("Read", "read", agent_id="researcher")
    assert policy.decide(req).decision == "deny"


def test_compile_policy_enforces_allowed_roots():
    raw = {
        "version": "1.0",
        "name": "roots",
        "default_decision": "allow",
        "allowed_tools": ["Read"],
        "allowed_roots": ["/var/data"],
    }
    policy = compile_policy(validate_policy_dict(raw))

    # A read inside the only configured root is allowed by the tool rule
    inside = ToolRequest.from_tool_input("Read", {"file_path": "/var/data/notes.txt"})
    assert policy.decide(inside).decision == "allow"

    # ... the same read escaping it is confined by the path rule, not by the
    # tool lists, so default_decision="allow" cannot paper over the escape.
    outside = ToolRequest.from_tool_input("Read", {"file_path": "/etc/passwd"})
    verdict = policy.decide(outside)
    assert verdict.decision == "deny"
    assert "allowed_roots" in verdict.reason


def test_compile_policy_without_allowed_roots_leaves_paths_unconfined():
    raw = {
        "version": "1.0",
        "name": "no_roots",
        "default_decision": "allow",
        "allowed_tools": ["Read"],
    }
    policy = compile_policy(validate_policy_dict(raw))
    outside = ToolRequest.from_tool_input("Read", {"file_path": "/etc/passwd"})
    assert policy.decide(outside).decision == "allow"


def test_yaml_policy_without_pyyaml_raises_clear_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #735: without pyyaml a YAML policy must fail with a clear error.

    The old inline key-value parser could not express lists or nested
    mappings, so a schema-valid YAML file was type-corrupted and then
    reported as the operator's validation error (or as an unknown field
    when a nested agent_rules block leaked in as a top-level key).
    """
    monkeypatch.setitem(sys.modules, "yaml", None)
    yaml_doc = (
        'version: "1.0"\n'
        'name: "needs_yaml"\n'
        "allowed_tools:\n"
        '  - "Read"\n'
        "agent_rules:\n"
        "  untrusted_subagent:\n"
        "    denied_tools:\n"
        '      - "Bash"\n'
    )
    with pytest.raises(PolicyValidationError, match="requires pyyaml"):
        load_security_policy(yaml_doc)


def test_json_policy_still_loads_without_pyyaml(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #735: JSON policies use the stdlib, so pyyaml must not be required."""
    monkeypatch.setitem(sys.modules, "yaml", None)
    schema = load_security_policy(
        json.dumps({"version": "1.0", "allowed_tools": ["Read"]})
    )
    assert schema.allowed_tools == ["Read"]


def test_yaml_policy_loads_when_pyyaml_available() -> None:
    """Issue #735: the documented YAML form loads correctly when pyyaml exists."""
    pytest.importorskip("yaml")
    yaml_doc = (
        'version: "1.0"\n'
        'name: "production_sandbox_policy"\n'
        "allowed_tools:\n"
        '  - "Read"\n'
        '  - "Grep"\n'
        "agent_rules:\n"
        "  untrusted_subagent:\n"
        "    denied_tools:\n"
        '      - "Bash"\n'
    )
    schema = load_security_policy(yaml_doc)
    assert schema.name == "production_sandbox_policy"
    assert schema.allowed_tools == ["Read", "Grep"]
    assert "untrusted_subagent" in schema.agent_rules
    assert schema.agent_rules["untrusted_subagent"].denied_tools == ["Bash"]


def test_load_security_policy_missing_file_raises_filenotfound(tmp_path: Path):
    missing_path = tmp_path / "non_existent_policy.yaml"
    with pytest.raises(FileNotFoundError, match="Security policy file not found"):
        load_security_policy(missing_path)


def test_load_security_policy_directory_raises_filenotfound(tmp_path: Path):
    policy_dir = tmp_path / "policy_dir"
    policy_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="Security policy file not found"):
        load_security_policy(policy_dir)


def test_empty_or_whitespace_allowed_roots_rejected() -> None:
    for bad_root in ("", "   "):
        with pytest.raises(
            PolicyValidationError,
            match="Field 'allowed_roots' must not contain an empty entry",
        ):
            validate_policy_dict({"allowed_roots": [bad_root]})

        with pytest.raises(
            ValueError, match="allowed_roots must not contain an empty entry"
        ):
            PathSecurityConfig(allowed_roots=(bad_root,))

    policy = compile_policy(validate_policy_dict({"allowed_roots": ["/workspace"]}))
    assert (
        policy.decide(ToolRequest("read_file", resource="/etc/passwd")).decision
        == "deny"
    )
    assert (
        policy.decide(ToolRequest("read_file", resource="/workspace/app.py")).decision
        == "allow"
    )
    with pytest.raises(
        PolicyValidationError,
        match="Field 'allowed_tools' must not contain an empty or whitespace-only entry",
    ):
        validate_policy_dict({"allowed_tools": [" "]})


def test_reject_blank_or_whitespace_tool_names() -> None:
    for field in ("allowed_tools", "denied_tools", "ask_tools"):
        with pytest.raises(
            PolicyValidationError, match="empty or whitespace-only entry"
        ):
            validate_policy_dict({field: ["   "]})
    with pytest.raises(PolicyValidationError, match="empty or whitespace-only entry"):
        validate_policy_dict({"agent_rules": {"a": {"allowed_tools": [""]}}})


@pytest.mark.parametrize("agent_id", ["", "   ", 123, None])
def test_reject_unusable_agent_rules_keys(agent_id: object) -> None:
    with pytest.raises(PolicyValidationError, match="agent_rules key") as excinfo:
        validate_policy_dict({"agent_rules": {agent_id: {"denied_tools": ["Read"]}}})
    assert repr(agent_id) in str(excinfo.value)


def test_agent_rules_keys_match_without_surrounding_whitespace() -> None:
    """Same shape as ``allow_agent_tools``, which strips the configured id."""
    schema = validate_policy_dict(
        {"agent_rules": {" bot ": {"denied_tools": ["Read"]}}}
    )
    assert list(schema.agent_rules) == ["bot"]

    request = ToolRequest("Read", "read", agent_id="bot")
    assert compile_policy(schema).decide(request).decision == "deny"


def test_reject_agent_rules_keys_that_differ_only_in_whitespace() -> None:
    rules = {"bot": {"denied_tools": ["Read"]}, "bot ": {"allowed_tools": ["Read"]}}
    with pytest.raises(PolicyValidationError, match="Duplicate agent_rules key 'bot '"):
        validate_policy_dict({"agent_rules": rules})


@pytest.mark.parametrize(
    ("kwargs", "field_name"),
    [
        ({"allowed_tools": "Read", "default_decision": "deny"}, "allowed_tools"),
        ({"denied_tools": "Bash"}, "denied_tools"),
        ({"ask_tools": "Write"}, "ask_tools"),
        ({"allowed_roots": "/var/data"}, "allowed_roots"),
    ],
)
def test_compile_policy_rejects_bare_string_list_fields(
    kwargs: dict[str, object], field_name: str
) -> None:
    schema = SecurityPolicySchema(**kwargs)  # type: ignore[arg-type]
    with pytest.raises(PolicyValidationError, match=field_name):
        compile_policy(schema)


def test_compile_policy_rejects_bare_string_in_agent_rule_spec() -> None:
    schema = SecurityPolicySchema(
        agent_rules={"bot": AgentRuleSpec(allowed_tools="Read")}  # type: ignore[arg-type]
    )
    with pytest.raises(PolicyValidationError, match="allowed_tools"):
        compile_policy(schema)


@pytest.mark.parametrize(
    ("kwargs", "field_name"),
    [
        ({"name": 123}, "name"),
        ({"name": "   "}, "name"),
        ({"version": 1}, "version"),
        ({"version": ""}, "version"),
    ],
)
def test_compile_policy_rejects_invalid_identifier_fields(
    kwargs: dict[str, object], field_name: str
) -> None:
    schema = SecurityPolicySchema(**kwargs)  # type: ignore[arg-type]
    with pytest.raises(PolicyValidationError, match=field_name):
        compile_policy(schema)


def test_compile_policy_allows_valid_direct_schemas_and_tuples() -> None:
    default_policy = compile_policy(SecurityPolicySchema())
    assert default_policy.policy_id == "default_security_policy"
    assert default_policy.decide(ToolRequest("Read", "read")).decision == "allow"

    tuple_schema = SecurityPolicySchema(
        name="tuple_policy",
        version="2.0",
        default_decision="deny",
        allowed_tools=("Read",),  # type: ignore[arg-type]
        agent_rules={"helper": AgentRuleSpec(ask_tools=("Write",))},  # type: ignore[arg-type]
    )
    compiled = compile_policy(tuple_schema)
    assert compiled.policy_id == "tuple_policy"
    assert compiled.decide(ToolRequest("Read", "read")).decision == "allow"
    assert (
        compiled.decide(ToolRequest("Write", "write", agent_id="helper")).decision
        == "ask"
    )
