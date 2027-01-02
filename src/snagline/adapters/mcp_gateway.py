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

"""Model Context Protocol (MCP) security gateway for SNAGLINE.

Normalizes MCP tool requests and evaluates them through the pre-execution security
pipeline before the host executes them.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from snagline.authorize import ToolRequest
from snagline.security_policy import PolicyValidationError

ACTION_MAP: dict[str, str] = {
    "read_file": "read",
    "read": "read",
    "view": "read",
    "cat": "read",
    "write_file": "write",
    "write": "write",
    "edit": "write",
    "edit_file": "write",
    "create": "write",
    "bash": "execute",
    "sh": "execute",
    "terminal": "execute",
    "execute_command": "execute",
    "run_command": "execute",
    "delete_file": "write",
    "delete": "write",
    "remove": "write",
}

RESOURCE_KEYS = ("command", "path", "file_path", "uri", "url", "file", "target")

ACTION_RESOURCE_KEYS: dict[str, tuple[str, ...]] = {
    "read": ("file_path", "path", "uri", "url", "file", "target"),
    "write": ("file_path", "path", "uri", "url", "file", "target"),
    # Execute tools keep the original fallback order: command first, then the
    # same path, URI, file and target keys the unscoped list has always used.
    "execute": RESOURCE_KEYS,
}


@dataclass
class McpToolRequest:
    """Standardized MCP tool request container."""

    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    agent_id: str | None = None
    context: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"invalid name {self.name!r}; must be a non-empty string")
        if not isinstance(self.arguments, Mapping):
            raise ValueError(
                "invalid arguments; must be a mapping, "
                f"got {type(self.arguments).__name__}"
            )
        if self.agent_id is not None and (
            not isinstance(self.agent_id, str) or not self.agent_id.strip()
        ):
            raise ValueError(
                "agent_id must be None or a non-empty, non-whitespace string"
            )
        if not isinstance(self.context, Mapping):
            raise ValueError(
                f"invalid context; must be a mapping, got {type(self.context).__name__}"
            )

    def to_tool_request(self) -> ToolRequest:
        """Normalize MCP tool request into canonical SNAGLINE ToolRequest."""
        lower_name = self.name.lower().replace("-", "_")
        action = ACTION_MAP.get(lower_name, "unknown")

        # Extract primary resource string from arguments, scoped by normalized action
        resource: str | None = None
        candidate_keys = ACTION_RESOURCE_KEYS.get(action, RESOURCE_KEYS)
        for key in candidate_keys:
            value = self.arguments.get(key)
            if not isinstance(value, str):
                continue
            if value.strip():
                resource = value
                break
            # Keep a blank value only when no other argument names a resource:
            # it must not hide the path the policy has to check.
            if resource is None:
                resource = value

        return ToolRequest(
            tool_name=self.name,
            action=action,
            resource=resource,
            tool_input=dict(self.arguments),
            agent_id=self.agent_id,
        )


class McpSecurityGateway:
    """Evaluates incoming MCP tool calls against SNAGLINE security authorization controls."""

    def __init__(
        self,
        policy: Any = None,
        policy_path: Any = None,
        scoring_engine: Any = None,
        fail_closed: bool = True,
    ) -> None:
        if not isinstance(fail_closed, bool):
            raise ValueError(
                f"fail_closed must be a boolean; got {type(fail_closed).__name__}"
            )
        from snagline.authorize import Policy
        from snagline.security_scoring import SecurityScoringEngine

        if policy is not None and not isinstance(policy, Policy):
            raise ValueError(
                f"policy must be a Policy instance; got {type(policy).__name__}"
            )
        normalized_policy_path: str | Path | None
        if policy_path is None or isinstance(policy_path, (str, Path)):
            normalized_policy_path = policy_path
        elif isinstance(policy_path, os.PathLike) and isinstance(
            fspath := os.fspath(policy_path), str
        ):
            normalized_policy_path = fspath
        else:
            raise ValueError(
                f"policy_path must be a str or os.PathLike[str]; got {type(policy_path).__name__}"
            )
        if scoring_engine is not None and not isinstance(
            scoring_engine, SecurityScoringEngine
        ):
            raise ValueError(
                "scoring_engine must be a SecurityScoringEngine instance; "
                f"got {type(scoring_engine).__name__}"
            )
        self.policy = policy
        self.policy_path = normalized_policy_path
        self.scoring_engine = scoring_engine
        self.fail_closed = fail_closed

    def evaluate(
        self,
        name: str,
        arguments: Mapping[str, Any],
        agent_id: str | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Evaluate MCP tool call and return structured decision."""
        from snagline.security_evaluation import evaluate_request

        mcp_req = McpToolRequest(
            name=name,
            arguments=arguments,
            agent_id=agent_id,
            context={} if context is None else context,
        )
        # Callers must see whether a policy backed the verdict (issue
        # #1087), including on the error paths below.
        policy_configured = self.policy is not None or self.policy_path is not None

        try:
            # Conversion validates the resource, so it belongs to the guarded
            # path: an empty path must get the configured decision, not escape
            # as a ValueError (issue #1250).
            tool_req = mcp_req.to_tool_request()
            eval_res = evaluate_request(
                tool_name=tool_req.tool_name,
                action=tool_req.action,
                resource=tool_req.resource,
                tool_input=tool_req.tool_input,
                agent_id=tool_req.agent_id,
                policy=self.policy,
                policy_path=self.policy_path,
                scoring_engine=self.scoring_engine,
            )
            decision = eval_res["decision"]
            allowed = decision == "allow"
            return {
                "decision": decision,
                "allowed": allowed,
                "policy_configured": eval_res["policy_configured"],
                "reason": eval_res["reason"],
                "tool_name": name,
                "security_score": eval_res["security_score"],
                "findings": eval_res["findings"],
                "matched_rules": eval_res["matched_rules"],
            }
        except PolicyValidationError as err:
            # An invalid policy is a configuration failure, not a transient
            # evaluation error: it must never take the fail-open path, or a
            # rejected policy would grant the call it was meant to block
            # (issue #783 review).
            return {
                "decision": "deny",
                "allowed": False,
                "policy_configured": policy_configured,
                "reason": f"Invalid security policy, call denied: {err}",
                "tool_name": name,
                "security_score": 100.0,
                "findings": [],
                "matched_rules": ["gateway_invalid_policy"],
            }
        except Exception as err:
            if self.fail_closed:
                return {
                    "decision": "deny",
                    "allowed": False,
                    "policy_configured": policy_configured,
                    "reason": f"Security gateway evaluation error (fail-closed): {err}",
                    "tool_name": name,
                    "security_score": 100.0,
                    "findings": [],
                    "matched_rules": ["gateway_error_fail_closed"],
                }
            return {
                "decision": "allow",
                "allowed": True,
                "policy_configured": policy_configured,
                "reason": f"Security gateway evaluation error (fail-open): {err}",
                "tool_name": name,
                "security_score": 0.0,
                "findings": [],
                "matched_rules": [],
            }


def get_mcp_eval_tool_schema() -> dict[str, Any]:
    """Return MCP tools/list compatible definition for snagline_evaluate_tool."""
    return {
        "name": "snagline_evaluate_tool",
        "description": "Pre-execution security inspection for tool requests; returns allow/ask/deny decision.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "minLength": 1,
                    "pattern": r"\S",
                    "description": "Target tool name to evaluate",
                },
                "arguments": {
                    "type": "object",
                    "description": "Arguments to pass to target tool",
                },
                "agent_id": {
                    "type": "string",
                    "minLength": 1,
                    "pattern": r"\S",
                    "description": "Optional agent identifier for policy lookup",
                },
            },
            "required": ["name", "arguments"],
        },
    }
