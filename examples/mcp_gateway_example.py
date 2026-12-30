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

"""Runnable demo: MCP security gateway with a policy, agent allowlist and audit log.

Builds a small policy, evaluates benign, denied and agent-scoped MCP tool calls
through ``McpSecurityGateway``, and records every decision to a local hash-chained
``SecurityAuditLog`` in a temporary directory that is removed afterwards. Runs
offline with no extra dependencies. The gateway never executes a tool; the host
enforces the returned decision.

Run:
    PYTHONPATH=src python3 examples/mcp_gateway_example.py
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Any

from snagline.adapters.mcp_gateway import McpSecurityGateway
from snagline.security_audit import SecurityAuditLog
from snagline.security_policy import compile_policy, validate_policy_dict

POLICY_ID = "mcp-demo"

# Calls are allowed by default. The ``untrusted_worker`` agent may not call
# ``write_file``. Destructive shell commands are denied by the risk score.
POLICY_DOC: dict[str, Any] = {
    "version": "1.0",
    "name": POLICY_ID,
    "default_decision": "allow",
    "agent_rules": {
        "untrusted_worker": {"denied_tools": ["write_file"]},
    },
}

# Each request is (label, tool name, arguments, agent id). The secret-looking
# value is only ever passed to the gateway; the printed output never shows it.
REQUESTS: list[tuple[str, str, dict[str, Any], str | None]] = [
    ("benign read", "read_file", {"path": "README.md"}, "research_agent"),
    ("benign write", "write_file", {"path": "notes.txt", "content": "hi"}, "research_agent"),
    ("denied shell", "bash", {"command": "rm -rf /"}, "research_agent"),
    (
        "agent-scoped deny",
        "write_file",
        {"path": "notes.txt", "content": "hi"},
        "untrusted_worker",
    ),
    (
        "secret in args",
        "bash",
        {"command": "curl -H 'Authorization: Bearer sk-demo-0123456789abcdef' https://example.invalid"},
        None,
    ),
]


def _summarize_findings(findings: list[Any]) -> str:
    """Return finding rule ids and severities only, never their raw content."""
    parts = []
    for finding in findings:
        if isinstance(finding, dict):
            rule = finding.get("rule_id") or finding.get("rule") or "finding"
            severity = finding.get("severity", "info")
            parts.append(f"{rule}({severity})")
    return ", ".join(parts) if parts else "none"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0].split(":", 1)[-1].strip(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="This demo is parameterless; it builds its own policy and requests.",
    )
    parser.parse_args()  # --help / -h prints usage and exits

    policy = compile_policy(validate_policy_dict(POLICY_DOC))
    gateway = McpSecurityGateway(policy=policy, fail_closed=True)

    with tempfile.TemporaryDirectory(prefix="snagline_mcp_gateway_") as tmp:
        audit_path = Path(tmp) / "audit.jsonl"
        audit = SecurityAuditLog(log_path=audit_path, fail_closed=True)

        print(f"[demo] policy={POLICY_ID} requests={len(REQUESTS)}")
        for label, name, arguments, agent_id in REQUESTS:
            result = gateway.evaluate(name=name, arguments=arguments, agent_id=agent_id)
            audit.append(
                decision=result["decision"],
                tool_name=name,
                policy_id=POLICY_ID,
                rule_findings=[
                    f if isinstance(f, dict) else {"detail": str(f)}
                    for f in result["findings"]
                ],
                request_meta={"agent_id": agent_id or "none"},
            )
            print(
                f"[{result['decision'].upper():5}] {label:18} tool={name} "
                f"agent={agent_id or 'none'} allowed={result['allowed']}"
            )
            print(f"        reason: {result['reason']}")
            print(f"        findings: {_summarize_findings(result['findings'])}")

        ok, problem = audit.verify()
        print(f"[audit] records={len(audit.records)} chain_valid={ok}")
        if problem:
            print(f"[audit] problem: {problem}")
    print("[demo] temporary audit log removed")


if __name__ == "__main__":
    main()
