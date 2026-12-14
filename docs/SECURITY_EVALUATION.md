# Security Evaluation API and CLI

The security evaluation system enables offline and remote inspection of proposed tool requests against SNAGLINE's security policies, prompt injection heuristics, shell threat rules, and composite risk scoring without executing the requested tool.

## CLI Commands

### 1. Evaluate a Tool Request (`snagline eval`)

```bash
# Basic evaluation
snagline eval --tool Bash --action execute --resource "cat /etc/passwd"

# Evaluate with custom policy and JSON output
snagline eval --tool Read --action read --resource "src/main.py" --policy policy.yaml --json

# Include the agent identity when evaluating agent-scoped policy rules
snagline eval --tool Read --agent-id worker --policy policy.yaml --json
```

`--agent-id` selects the matching `agent_rules` in the policy. When omitted,
no agent identity is supplied, so agent-scoped rules do not match.

**JSON Output Format:**
```json
{
  "tool_name": "Bash",
  "action": "execute",
  "decision": "deny",
  "security_score": 85.0,
  "reason": "Destructive filesystem operation detected",
  "matched_rules": ["rule_destructive"],
  "factors": [
    {
      "name": "tool_sensitivity",
      "impact": 35.0,
      "reason": "Base sensitivity for tool 'Bash' is 35.0"
    }
  ],
  "findings": []
}
```

### 2. Validate Security Policy Schema (`snagline validate-policy`)

```bash
snagline validate-policy config/security_policy.yaml
```

Exits `0` if the policy strictly satisfies the schema, or `2` with validation errors on unknown fields or conflicts.

## Sidecar HTTP Endpoint (`POST /security/eval`)

The SNAGLINE sidecar server exposes `POST /security/eval` on its default port,
`8787`. Start it with a policy file to apply global and per-agent rules:

```bash
snagline serve --policy config/security_policy.yaml
```

**Request:**
```http
POST /security/eval HTTP/1.1
Host: 127.0.0.1:8787
Content-Type: application/json

{
  "agent_id": "worker",
  "tool_name": "Bash",
  "action": "execute",
  "resource": "rm -rf /tmp/test",
  "tool_input": {"command": "rm -rf /tmp/test"}
}
```

`agent_id` is optional. When supplied, it selects the matching `agent_rules`
entry in the policy loaded with `snagline serve --policy`; when omitted, only
global policy rules and the default decision apply. The request body accepts
`agent_id` as a string alongside `tool_name`, `action`, `resource`, and
`tool_input`.

**Response (`200 OK`):**
Returns the same evaluation payload as `snagline eval --json`.

Without `--policy`, no policy rules apply: the verdict defaults to `allow`
unless an inspector or the risk score blocks, `snagline serve` warns about
this at startup, and every response carries `"policy_configured": false`
(`true` when a policy is configured), so a policy-less allow is never
mistaken for a policy-backed one.

---
*Licensed under the Apache License, Version 2.0. Contributions are welcome.*
