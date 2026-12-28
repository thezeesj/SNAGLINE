# Copyright 2026 SNAGLINE contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Security policy schema and validation layer.

Provides strict, deterministic schema definitions for security policies, validating
fields, types, tool restrictions, and detector parameters while rejecting unknown keys.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any

from snagline.authorize import Decision

logger = logging.getLogger("snagline")


class PolicyValidationError(ValueError):
    """Raised when a security policy configuration fails schema validation."""

    pass


@dataclass
class AgentRuleSpec:
    """Per-agent execution constraints."""

    allowed_tools: list[str] = field(default_factory=list)
    denied_tools: list[str] = field(default_factory=list)
    ask_tools: list[str] = field(default_factory=list)


@dataclass
class SecurityPolicySchema:
    """Validated security policy specification."""

    version: str = "1.0"
    name: str = "default_security_policy"
    profile: str | None = None
    default_decision: Decision = "allow"
    allowed_tools: list[str] = field(default_factory=list)
    denied_tools: list[str] = field(default_factory=list)
    ask_tools: list[str] = field(default_factory=list)
    allowed_roots: list[str] = field(default_factory=list)
    agent_rules: dict[str, AgentRuleSpec] = field(default_factory=dict)
    detector_settings: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


KNOWN_POLICY_FIELDS: set[str] = {
    "version",
    "name",
    "profile",
    "default_decision",
    "allowed_tools",
    "denied_tools",
    "ask_tools",
    "allowed_roots",
    "agent_rules",
    "detector_settings",
}

KNOWN_AGENT_FIELDS: set[str] = {
    "allowed_tools",
    "denied_tools",
    "ask_tools",
}


def _reject_unimplemented_detector_settings(detector_settings: dict[str, Any]) -> None:
    """Reject a non-empty detector_settings block until the field is wired through.

    Issue #783: a non-empty block was validated, persisted and then silently
    dropped, since compile_policy never reads it -- the exact failure mode
    this strict schema exists to prevent. Until the field is wired through,
    reject it loudly the way an unknown field is rejected. An absent or
    explicitly empty block stays valid. Shared by validate_policy_dict and
    compile_policy so a directly-built schema cannot bypass the guard.
    """
    if detector_settings:
        raise PolicyValidationError(
            "'detector_settings' is validated but not implemented yet: "
            "compile_policy never consumes it, so a non-empty block is "
            "rejected instead of being silently dropped (issue #783). "
            "Remove the block or leave it empty."
        )


def _validate_identifier_value(val: Any, field_name: str) -> str:
    """Validate that *val* for *field_name* is a non-empty string."""
    if not isinstance(val, str):
        raise PolicyValidationError(
            f"Field {field_name!r} must be a non-empty string; got {type(val).__name__}"
        )
    if not val.strip():
        raise PolicyValidationError(
            f"Field {field_name!r} must be a non-empty string; got {val!r}"
        )
    return val


def _validate_identifier(raw: dict[str, Any], field_name: str, default: str) -> str:
    """Return the policy's ``name`` or ``version``, which must be a real string.

    Neither is coerced with str() (issue #1047): a templating mistake used to
    yield a policy named "None" or a version "1", accepted in silence. An
    absent key keeps its default. Whitespace-only counts as empty:
    compile_policy uses the name as the policy_id, and a blank one is as hard
    to find as "None".
    """
    if field_name not in raw:
        return default
    return _validate_identifier_value(raw[field_name], field_name)


def _validate_non_empty_roots(roots: list[str]) -> None:
    """Reject empty or whitespace-only entries in ``allowed_roots``."""
    for item in roots:
        if not item.strip():
            raise PolicyValidationError(
                "Field 'allowed_roots' must not contain an empty entry"
            )


def _validate_profile_and_decision(profile: Any, default_decision: Any) -> None:
    """Validate optional ``profile`` and ``default_decision`` enum fields."""
    if profile is not None and profile not in ("fail_closed", "permissive", "strict"):
        raise PolicyValidationError(
            f"Invalid profile {profile!r}; expected 'fail_closed', 'permissive', or 'strict'"
        )
    if default_decision not in ("allow", "ask", "deny"):
        raise PolicyValidationError(
            f"Invalid default_decision {default_decision!r}; expected 'allow', 'ask', or 'deny'"
        )


def _validate_string_sequence(
    val: Any,
    field_name: str,
    *,
    allow_tuple: bool = False,
) -> list[str]:
    """Validate a string list/sequence without accepting bare strings."""
    seq_types: tuple[type[Any], ...] = (list, tuple) if allow_tuple else (list,)
    if not isinstance(val, seq_types) or not all(isinstance(x, str) for x in val):
        raise PolicyValidationError(f"Field {field_name!r} must be a list of strings")
    return list(val)


def _validate_tool_sequence(
    val: Any,
    field_name: str,
    *,
    allow_tuple: bool = False,
) -> list[str]:
    """Validate tool name sequences and reject blank tool entries."""
    items = _validate_string_sequence(val, field_name, allow_tuple=allow_tuple)
    if any(not x.strip() for x in items):
        raise PolicyValidationError(
            f"Field {field_name!r} must not contain an empty or whitespace-only entry"
        )
    return items


def _check_tool_conflicts(
    allowed: list[str],
    denied: list[str],
    ask: list[str],
    *,
    agent_id: str | None = None,
) -> None:
    """Reject overlapping tool names across allowed, denied, and ask lists."""
    allow_set, deny_set, ask_set = set(allowed), set(denied), set(ask)
    for left, right, left_name, right_name in (
        (allow_set, deny_set, "allowed", "denied"),
        (allow_set, ask_set, "allowed", "ask"),
        (deny_set, ask_set, "denied", "ask"),
    ):
        if overlap := left.intersection(right):
            if agent_id is None:
                raise PolicyValidationError(
                    f"Conflicting tool rules: {sorted(overlap)} in both "
                    f"{left_name} and {right_name}"
                )
            raise PolicyValidationError(
                f"Conflicting tools for agent {agent_id!r}: "
                f"{sorted(overlap)} in both {left_name} and {right_name}"
            )


def _validate_schema_for_compile(schema: SecurityPolicySchema) -> None:
    """Validate a directly constructed SecurityPolicySchema before compilation."""
    if not isinstance(schema, SecurityPolicySchema):
        raise PolicyValidationError(
            f"Policy schema must be a SecurityPolicySchema; got {type(schema).__name__}"
        )

    _validate_identifier_value(schema.version, "version")
    _validate_identifier_value(schema.name, "name")
    _validate_profile_and_decision(schema.profile, schema.default_decision)

    allowed_tools = _validate_tool_sequence(
        schema.allowed_tools, "allowed_tools", allow_tuple=True
    )
    denied_tools = _validate_tool_sequence(
        schema.denied_tools, "denied_tools", allow_tuple=True
    )
    ask_tools = _validate_tool_sequence(schema.ask_tools, "ask_tools", allow_tuple=True)
    allowed_roots = _validate_string_sequence(
        schema.allowed_roots, "allowed_roots", allow_tuple=True
    )
    _validate_non_empty_roots(allowed_roots)
    _check_tool_conflicts(allowed_tools, denied_tools, ask_tools)

    if not isinstance(schema.agent_rules, dict):
        raise PolicyValidationError(
            "'agent_rules' must be a mapping of agent_id to rules"
        )
    for agent_id, spec in schema.agent_rules.items():
        if not isinstance(agent_id, str) or not agent_id.strip():
            raise PolicyValidationError(
                f"agent_rules key {agent_id!r} must be a non-empty string"
            )
        if not isinstance(spec, AgentRuleSpec):
            raise PolicyValidationError(
                f"Rule for agent {agent_id!r} must be an AgentRuleSpec; "
                f"got {type(spec).__name__}"
            )
        a_allowed = _validate_tool_sequence(
            spec.allowed_tools,
            f"agent_rules[{agent_id!r}].allowed_tools",
            allow_tuple=True,
        )
        a_denied = _validate_tool_sequence(
            spec.denied_tools,
            f"agent_rules[{agent_id!r}].denied_tools",
            allow_tuple=True,
        )
        a_ask = _validate_tool_sequence(
            spec.ask_tools, f"agent_rules[{agent_id!r}].ask_tools", allow_tuple=True
        )
        _check_tool_conflicts(a_allowed, a_denied, a_ask, agent_id=agent_id)

    if not isinstance(schema.detector_settings, dict):
        raise PolicyValidationError("'detector_settings' must be a mapping")
    _reject_unimplemented_detector_settings(schema.detector_settings)


def validate_policy_dict(raw: dict[str, Any]) -> SecurityPolicySchema:
    """Strictly validate a raw policy dictionary against the security schema."""
    if not isinstance(raw, dict):
        raise PolicyValidationError(
            f"Policy must be a mapping; got {type(raw).__name__}"
        )

    # 1. Unknown fields check
    for k in raw:
        if k not in KNOWN_POLICY_FIELDS:
            raise PolicyValidationError(f"Unknown field in security policy: {k!r}")

    # 2. Version and name validation
    version = _validate_identifier(raw, "version", "1.0")
    name = _validate_identifier(raw, "name", "default_security_policy")

    # 3. Profile & Default decision validation
    profile = raw.get("profile")
    default_decision = raw.get("default_decision", "allow")
    _validate_profile_and_decision(profile, default_decision)

    # 4. List fields validation
    allowed_tools = _validate_tool_sequence(
        raw.get("allowed_tools", []), "allowed_tools"
    )
    denied_tools = _validate_tool_sequence(raw.get("denied_tools", []), "denied_tools")
    ask_tools = _validate_tool_sequence(raw.get("ask_tools", []), "ask_tools")
    allowed_roots = _validate_string_sequence(
        raw.get("allowed_roots", []), "allowed_roots"
    )
    _validate_non_empty_roots(allowed_roots)

    # 5. Conflict checks
    _check_tool_conflicts(allowed_tools, denied_tools, ask_tools)

    # 6. Agent rules validation
    agent_rules_raw = raw.get("agent_rules", {})
    if not isinstance(agent_rules_raw, dict):
        raise PolicyValidationError(
            "'agent_rules' must be a mapping of agent_id to rules"
        )

    agent_rules: dict[str, AgentRuleSpec] = {}
    for raw_agent_id, spec_dict in agent_rules_raw.items():
        # A blank or non-string key never equals a request's agent_id, so its
        # rules would silently never apply (issue #1196). Surrounding
        # whitespace is stripped, as allow_agent_tools does.
        if not isinstance(raw_agent_id, str) or not raw_agent_id.strip():
            raise PolicyValidationError(
                f"agent_rules key {raw_agent_id!r} must be a non-empty string"
            )
        agent_id = raw_agent_id.strip()
        if agent_id in agent_rules:
            raise PolicyValidationError(f"Duplicate agent_rules key {raw_agent_id!r}")
        if not isinstance(spec_dict, dict):
            raise PolicyValidationError(
                f"Rule for agent {agent_id!r} must be a mapping"
            )
        for ak in spec_dict:
            if ak not in KNOWN_AGENT_FIELDS:
                raise PolicyValidationError(
                    f"Unknown field in agent {agent_id!r} rule: {ak!r}"
                )

        a_allowed = spec_dict.get("allowed_tools", [])
        a_denied = spec_dict.get("denied_tools", [])
        a_ask = spec_dict.get("ask_tools", [])

        if not all(
            isinstance(x, list) and all(isinstance(s, str) for s in x)
            for x in (a_allowed, a_denied, a_ask)
        ):
            raise PolicyValidationError(
                f"Tool lists for agent {agent_id!r} must be lists of strings"
            )
        if any(not s.strip() for x in (a_allowed, a_denied, a_ask) for s in x):
            raise PolicyValidationError(
                f"Tool lists for agent {agent_id!r} must not contain an empty or whitespace-only entry"
            )

        # Mirror the global conflict check: the three tool lists are mutually
        # exclusive per agent too, not just allowed vs denied.
        a_allow_set, a_deny_set, a_ask_set = (
            set(a_allowed),
            set(a_denied),
            set(a_ask),
        )
        for left, right, left_name, right_name in (
            (a_allow_set, a_deny_set, "allowed", "denied"),
            (a_allow_set, a_ask_set, "allowed", "ask"),
            (a_deny_set, a_ask_set, "denied", "ask"),
        ):
            if overlap := left.intersection(right):
                raise PolicyValidationError(
                    f"Conflicting tools for agent {agent_id!r}: "
                    f"{sorted(overlap)} in both {left_name} and {right_name}"
                )

        agent_rules[agent_id] = AgentRuleSpec(
            allowed_tools=list(a_allowed),
            denied_tools=list(a_denied),
            ask_tools=list(a_ask),
        )

    # 7. Detector settings validation
    detector_settings = raw.get("detector_settings", {})
    if not isinstance(detector_settings, dict):
        raise PolicyValidationError("'detector_settings' must be a mapping")
    _reject_unimplemented_detector_settings(detector_settings)

    return SecurityPolicySchema(
        version=version,
        name=name,
        profile=profile,
        default_decision=default_decision,
        allowed_tools=allowed_tools,
        denied_tools=denied_tools,
        ask_tools=ask_tools,
        allowed_roots=allowed_roots,
        agent_rules=agent_rules,
        detector_settings=dict(detector_settings),
    )


def load_security_policy(source: str | Any) -> SecurityPolicySchema:
    """Load and strictly validate security policy from JSON/YAML or mapping."""
    import json
    from pathlib import Path

    raw: dict[str, Any]
    if isinstance(source, dict):
        raw = source
    elif isinstance(source, (str, Path)):
        if isinstance(source, Path):
            if not source.exists() or not source.is_file():
                raise FileNotFoundError(f"Security policy file not found: {source}")
            content = source.read_text(encoding="utf-8")
        else:
            p = Path(source)
            try:
                if p.exists() and p.is_file():
                    content = p.read_text(encoding="utf-8")
                else:
                    content = str(source)
            except OSError:
                content = str(source)

        content = content.strip()
        if content.startswith("{"):
            try:
                raw = json.loads(content)
            except Exception as err:
                raise PolicyValidationError(
                    f"Invalid JSON in policy source: {err}"
                ) from err
        else:
            # YAML loading needs pyyaml, which is a dev-only dependency: the
            # core package is intentionally dependency-free (pyproject.toml:
            # "core: zero required dependencies, non-negotiable"). A hand-rolled
            # subset parser cannot express this schema's lists or nested
            # mappings -- list items are skipped outright and a nested
            # agent_rules block leaks in as a top-level key -- so a schema-valid
            # policy it "parses" is then reported as the operator's validation
            # error. Refuse to guess; JSON policies need no dependency.
            try:
                import yaml  # type: ignore

                raw = yaml.safe_load(content)
            except ImportError as err:
                raise PolicyValidationError(
                    "loading a YAML security policy requires pyyaml; install it "
                    "with 'pip install pyyaml', or load the policy as JSON, "
                    "which needs no extra dependency"
                ) from err
            except Exception as err:
                raise PolicyValidationError(
                    f"Invalid YAML in policy source: {err}"
                ) from err
    else:
        raise PolicyValidationError(
            f"Unsupported policy source type: {type(source).__name__}"
        )

    return validate_policy_dict(raw)


def _warn_shadowed_agent_allows(schema: SecurityPolicySchema) -> None:
    """Warn about agent-level allows that a global deny/ask cancels (#782).

    ``Policy.decide`` is strictest-wins, so an agent's ``allowed_tools`` entry
    cannot override a global ``denied_tools`` or ``ask_tools`` entry for the
    same tool. Such an allow is dead configuration that reads as a loosening;
    say so instead of letting it fail silently.
    """
    global_denied = set(schema.denied_tools)
    global_ask = set(schema.ask_tools)
    for agent_id, a_spec in schema.agent_rules.items():
        for tool in dict.fromkeys(a_spec.allowed_tools):
            if tool in global_denied:
                winner = "deny"
            elif tool in global_ask:
                winner = "ask"
            else:
                continue
            logger.warning(
                "snagline: agent %r allows tool %r, but the global %s rule for "
                "that tool is stricter and wins; the agent-level allow has no effect",
                agent_id,
                tool,
                winner,
            )


def compile_policy(schema: SecurityPolicySchema) -> Any:
    """Compile a validated SecurityPolicySchema into an executable Authorization Policy."""
    # A schema built directly (not via validate_policy_dict) must hit the
    # same validation guards: never split bare strings or drop detector_settings.
    _validate_schema_for_compile(schema)
    from snagline.authorize import (
        Policy,
        Rule,
        RuleVerdict,
        allow_tools,
        ask_tools,
        deny_tools,
    )

    _warn_shadowed_agent_allows(schema)

    rules: list[Rule] = []
    # 1. Per-agent rules. These add to the global rules below; they cannot
    #    loosen them, because Policy.decide takes the strictest verdict.
    if schema.agent_rules:
        for agent_id, a_spec in schema.agent_rules.items():
            if a_spec.denied_tools:
                d_names = frozenset(a_spec.denied_tools)

                def _make_agent_deny(aid: str, names: frozenset[str]) -> Rule:
                    return lambda req: RuleVerdict(
                        rule_id=f"agent_{aid}_deny",
                        decision="deny"
                        if req.agent_id == aid and req.tool_name in names
                        else None,
                        reason=f"Tool {req.tool_name!r} denied for agent {aid!r}",
                    )

                rules.append(_make_agent_deny(agent_id, d_names))
            if a_spec.ask_tools:
                ask_names = frozenset(a_spec.ask_tools)

                def _make_agent_ask(aid: str, names: frozenset[str]) -> Rule:
                    return lambda req: RuleVerdict(
                        rule_id=f"agent_{aid}_ask",
                        decision="ask"
                        if req.agent_id == aid and req.tool_name in names
                        else None,
                        reason=f"Tool {req.tool_name!r} requires approval for agent {aid!r}",
                    )

                rules.append(_make_agent_ask(agent_id, ask_names))
            if a_spec.allowed_tools:
                a_names = frozenset(a_spec.allowed_tools)

                def _make_agent_allow(aid: str, names: frozenset[str]) -> Rule:
                    return lambda req: RuleVerdict(
                        rule_id=f"agent_{aid}_allow",
                        decision="allow"
                        if req.agent_id == aid and req.tool_name in names
                        else None,
                        reason=f"Tool {req.tool_name!r} explicitly allowed for agent {aid!r}",
                    )

                rules.append(_make_agent_allow(agent_id, a_names))

    # 2. Filesystem confinement. `allowed_roots` is a validated schema field
    #    (the canonical example in docs/SECURITY_POLICY.md lists it), and
    #    validation accepting a field the compiler silently drops is a
    #    downgrade with no diagnostic -- so route it through the same
    #    path-security rule authorize's own policy loader builds instead of
    #    leaving the boundary unenforced.
    if schema.allowed_roots:
        from snagline.path_security import PathSecurityConfig, as_authorize_rule

        rules.append(
            as_authorize_rule(
                PathSecurityConfig(allowed_roots=tuple(schema.allowed_roots))
            )
        )

    # 3. Global explicit rules
    if schema.denied_tools:
        rules.append(deny_tools(*schema.denied_tools))
    if schema.ask_tools:
        rules.append(ask_tools(*schema.ask_tools))
    if schema.allowed_tools:
        rules.append(allow_tools(*schema.allowed_tools))

    return Policy(
        rules=tuple(rules),
        default_decision=schema.default_decision,
        profile=schema.profile,
        policy_id=schema.name,
    )
