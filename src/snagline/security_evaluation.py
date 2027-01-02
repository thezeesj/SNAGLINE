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

"""Security evaluation engine for inspecting proposed tool requests.

Evaluates pre-execution requests across all security inspectors (shell security,
secret exposure, prompt injection, policy rules, and risk scoring) without executing
the underlying tool.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from snagline.authorize import (
    Decision,
    Policy,
    ToolRequest,
)
from snagline.prompt_injection import inspect_text as inspect_injection
from snagline.prompt_injection import inspect_tool_input as inspect_input_injection
from snagline.security_policy import compile_policy, load_security_policy
from snagline.security_scoring import SecurityScoringEngine


def _resolve_policy(
    policy: Policy | None, policy_path: str | os.PathLike[str] | None
) -> tuple[Policy, bool]:
    """Resolve the active policy and whether one was configured (#1087).

    Without a policy the verdict defaults to allow and only the
    inspectors/score can still block. That state must be visible in the
    result: a caller reading "allow" from POST /security/eval otherwise
    cannot tell a policy-backed allow from "no policy was ever
    configured".
    """
    if policy is not None:
        return policy, True
    if policy_path is not None:
        return compile_policy(load_security_policy(Path(policy_path))), True
    return Policy(default_decision="allow"), False


def evaluate_request(
    tool_name: str,
    action: str = "unknown",
    resource: str | None = None,
    tool_input: Mapping[str, Any] | None = None,
    agent_id: str | None = None,
    policy: Policy | None = None,
    policy_path: str | os.PathLike[str] | None = None,
    scoring_engine: SecurityScoringEngine | None = None,
) -> dict[str, Any]:
    """Inspect and evaluate a proposed tool invocation against security controls."""
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise ValueError("tool_name must be a non-empty, non-whitespace string")
    if not isinstance(action, str) or not action.strip():
        raise ValueError("action must be a non-empty, non-whitespace string")
    if resource is not None and (not isinstance(resource, str) or resource == ""):
        raise ValueError(
            f"resource must be None or a non-empty string, got {type(resource).__name__}"
        )
    if agent_id is not None:
        if not isinstance(agent_id, str) or not agent_id.strip():
            raise ValueError(
                "agent_id must be None or a non-empty, non-whitespace string"
            )
        # Policy agent keys are stored stripped; normalize so a padded id still
        # matches its agent-scoped rules, as ToolRequest.from_tool_input does.
        agent_id = agent_id.strip()

    # A non-mapping leaks a raw dict() TypeError/ValueError that does not
    # name the field; reject it up front (issue #1161).
    if tool_input is not None and not isinstance(tool_input, Mapping):
        raise ValueError(
            f"tool_input must be a mapping; got {type(tool_input).__name__}"
        )

    if policy is not None and not isinstance(policy, Policy):
        raise ValueError(
            f"policy must be a Policy instance; got {type(policy).__name__}"
        )
    if policy_path is not None:
        if not isinstance(policy_path, (str, os.PathLike)):
            raise ValueError(
                "policy_path must be None, a str, or an os.PathLike; "
                f"got {type(policy_path).__name__}"
            )
        fspath = os.fspath(policy_path)
        if not isinstance(fspath, str):
            raise ValueError(
                "policy_path must be None, a str, or an os.PathLike[str]; "
                f"got {type(fspath).__name__}"
            )
        policy_path = fspath
    if scoring_engine is not None and not isinstance(
        scoring_engine, SecurityScoringEngine
    ):
        raise ValueError(
            "scoring_engine must be a SecurityScoringEngine instance; "
            f"got {type(scoring_engine).__name__}"
        )

    input_map = dict(tool_input or {})
    res_str = resource

    # 1. Resolve Policy
    active_policy, policy_configured = _resolve_policy(policy, policy_path)

    # 2. Run Inspector Findings
    findings: list[dict[str, Any]] = []

    # Prompt injection inspection
    if res_str:
        for f in inspect_injection(res_str):
            findings.append(f.to_dict())
    if input_map:
        for f in inspect_input_injection(input_map):
            findings.append(f.to_dict())

    # Shell threat inspection
    try:
        from snagline.shell_security import inspect_command, is_shell_request

        # An uninformative action label must not suppress shell inspection
        # (issue #734): the CLI's `eval` defaults --action to "unknown", so a
        # tool name or a "command" key still marks the request as shell work.
        if is_shell_request(tool_name, action, input_map):
            cmd_text = res_str
            if not cmd_text:
                cmd_text = str(input_map.get("command") or input_map.get("cmd") or "")
            if cmd_text:
                for sf in inspect_command(cmd_text):
                    findings.append(
                        {
                            "rule_id": sf.rule_id,
                            "severity": sf.severity,
                            "reason": sf.reason,
                            "command_signature": sf.command_signature,
                        }
                    )
    except ImportError:
        pass

    # Secret exposure inspection
    try:
        from snagline.secret_security import SecretFinding
        from snagline.secret_security import inspect_text as inspect_secret
        from snagline.secret_security import (
            inspect_tool_input as inspect_secrets_in_input,
        )

        # Same coverage as the prompt-injection pass above: scan every value in
        # tool_input, not just the extracted resource, so a secret pasted into a
        # non-resource argument (e.g. ``content``) is still caught.
        secret_hits: list[SecretFinding] = []
        if res_str:
            secret_hits.extend(inspect_secret(res_str))
        if input_map:
            secret_hits.extend(inspect_secrets_in_input(input_map))
        # Deduplicate by (rule_id, signature): the resource is usually also a
        # value in tool_input, and the same secret must not be scored twice.
        seen_secrets: set[tuple[str, str]] = set()
        for match in secret_hits:
            key = (match.rule_id, match.secret_signature)
            if key in seen_secrets:
                continue
            seen_secrets.add(key)
            findings.append(
                {
                    "rule_id": match.rule_id,
                    "severity": match.severity,
                    "reason": f"Secret pattern matched: {match.rule_id}",
                }
            )
    except ImportError:
        pass

    # 3. Authorization Verdict
    request = ToolRequest(
        tool_name=tool_name,
        action=action,
        resource=res_str,
        tool_input=input_map,
        agent_id=agent_id,
    )
    verdict = active_policy.decide(request)

    # 4. Security Risk Score
    engine = scoring_engine or SecurityScoringEngine()
    score_result = engine.evaluate(
        tool_name=tool_name,
        action=action,
        resource=res_str,
        findings=findings,
    )

    # Combine decisions: strictest wins
    rank = {"allow": 0, "ask": 1, "deny": 2}
    final_decision: Decision
    if rank.get(verdict.decision, 0) >= rank.get(score_result.decision, 0):
        final_decision = verdict.decision
        decision_reason = verdict.reason
    else:
        final_decision = score_result.decision
        decision_reason = f"Security risk score ({score_result.score:.1f}/100) triggered {score_result.decision}"

    return {
        "tool_name": tool_name,
        "action": action,
        "decision": final_decision,
        "policy_configured": policy_configured,
        "policy_decision": verdict.decision,
        "score_decision": score_result.decision,
        "security_score": score_result.score,
        "reason": decision_reason,
        "matched_rules": list(verdict.matched_rules) + score_result.rule_ids,
        "factors": [f.to_dict() for f in score_result.factors],
        "findings": findings,
    }
