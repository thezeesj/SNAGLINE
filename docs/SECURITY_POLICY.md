# Security Policy Schema & Validation Specification

The `snagline.security_policy` module defines a strict, deterministic schema and validation layer for SNAGLINE authorization policies.

## Validation Principles

- **Strict Field Validation**: Any unknown fields in policy definitions raise `PolicyValidationError` immediately instead of being silently ignored.
- **Conflict Prevention**: A tool cannot be simultaneously assigned to multiple conflicting lists (e.g., both allowed and denied).
- **Per-Agent Granularity**: Policies can specify agent-level rules that add to the global rules. They can tighten what an agent may do but cannot loosen a global rule: `Policy.decide` takes the strictest verdict, so a global `deny` or `ask` for a tool beats an agent-level `allow` for the same tool. `compile_policy` logs a warning on the `snagline` logger, naming the agent and the tool, for every agent-level allow that a global deny or ask cancels out.
- **Fail-Closed Security**: Invalid configurations cannot silently downgrade security restrictions.

## Example Policy (YAML/JSON)

> **Note:** loading a YAML policy requires `pyyaml` (install with `pip install pyyaml`, or the `dev` extra). SNAGLINE's core is dependency-free, so without it the loader declines YAML with a clear error rather than mis-parsing the policy. JSON policies need no extra dependency.

```yaml
version: "1.0"
name: "production_sandbox_policy"
profile: "fail_closed"
default_decision: "deny"

allowed_tools:
  - "Read"
  - "Grep"

ask_tools:
  - "Write"
  - "Edit"

denied_tools:
  - "Bash"
  - "Terminal"

allowed_roots:
  - "/workspace/app"

agent_rules:
  untrusted_subagent:
    allowed_tools:
      - "Read"
    denied_tools:
      - "Write"
      - "Edit"
      - "Bash"
```

> **Note:** `detector_settings` is a reserved field. It validates as a mapping, but nothing consumes it yet, so a non-empty block is rejected with `PolicyValidationError` instead of being silently dropped (issue #783). Leave it out (or empty) until it is wired through `compile_policy`.

## Compilation & Usage

```python
from snagline.security_policy import load_security_policy, compile_policy

schema = load_security_policy("config/security_policy.yaml")
policy = compile_policy(schema)

# Evaluate incoming requests
result = policy.decide(request)
```

---
*Licensed under the Apache License, Version 2.0. Contributions are welcome.*
