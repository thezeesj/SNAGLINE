"""The audit ledger masks credentials in values, not only under sensitive keys (#778).

Fake credentials are assembled at runtime so no literal one sits in the tree.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from snagline.authorize import Policy, ToolRequest
from snagline.security_audit import SecurityAuditLog, verify_audit_log_file

ANTHROPIC_KEY = "sk-ant-" + "api03-" + "Q7vX2mN9pL4kR8tW1yZ6bC3dF5gH0jS"
SHORT_TOKEN = "sk-ant-" + "api03-" + "REALSECRET"
KEY_SHAPED_TOOL = "sk-" + "a1B2c3D4e5F6g7H8i9J0k1L2"
OPAQUE_TOKEN = "9f8e7d6c5b4a" + "39281706"
JWT = "eyJ" + "hbGciOiJIUzI1" + ".eyJ" + "zdWIiOiIxMjM0" + "." + "SflKxwRJSMeKKF2QT4"
DB_PASSWORD = "hunter2" + "Prod"
CLI_PASSWORD = "s3cr3t" + "Pass"


def _ledger_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_the_issue_repro_leaves_no_secret_in_the_ledger(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    policy = Policy(default_decision="ask", audit_log=SecurityAuditLog(log_path=path))

    policy.decide(
        ToolRequest(
            tool_name="bash",
            action="execute",
            resource=f'curl -H "Authorization: Bearer {SHORT_TOKEN}" https://api.internal/pay',
            tool_input={"command": f'export TOKEN="{SHORT_TOKEN}"'},
        )
    )

    text = _ledger_text(path)
    assert "REALSECRET" not in text
    resource = json.loads(text)["request_meta"]["resource"]
    assert resource == (
        'curl -H "Authorization: Bearer [REDACTED:authorization_header]" '
        "https://api.internal/pay"
    )


@pytest.mark.parametrize(
    ("resource", "secret"),
    [
        (f"curl https://api.example.com -H 'X-Api-Key: {OPAQUE_TOKEN}'", OPAQUE_TOKEN),
        (f'{{"headers": {{"Authorization": "Bearer {OPAQUE_TOKEN}"}}}}', OPAQUE_TOKEN),
        (f"curl -u admin:{CLI_PASSWORD} https://intranet/api", CLI_PASSWORD),
        (f"psql postgres://app:{DB_PASSWORD}@db.internal/prod", DB_PASSWORD),
        (f"export GITHUB_TOKEN={OPAQUE_TOKEN} && make release", OPAQUE_TOKEN),
        (f'DB_PASSWORD="{DB_PASSWORD}" ./migrate', DB_PASSWORD),
        (f"python call.py --key {ANTHROPIC_KEY}", ANTHROPIC_KEY),
        (f"echo {JWT}", JWT),
    ],
)
def test_a_credential_in_the_resource_string_is_masked(
    resource: str, secret: str
) -> None:
    record = SecurityAuditLog().append(
        "ask", "bash", request_meta={"action": "execute", "resource": resource}
    )

    stored = record.request_meta["resource"]
    assert secret not in stored
    assert "[REDACTED:" in stored


def test_a_secret_under_a_benign_key_is_masked() -> None:
    record = SecurityAuditLog().append(
        "allow", "http", request_meta={"value": ANTHROPIC_KEY, "body": f"k={JWT}"}
    )

    assert ANTHROPIC_KEY not in json.dumps(record.request_meta)
    assert JWT not in json.dumps(record.request_meta)


def test_secrets_inside_lists_and_tuples_are_masked() -> None:
    meta: dict[str, Any] = {
        "headers": [{"authorization": f"Bearer {OPAQUE_TOKEN}"}, {"accept": "*/*"}],
        "args": ["--key", ANTHROPIC_KEY],
        "pair": ("user", f"postgres://app:{DB_PASSWORD}@db/prod"),
    }

    record = SecurityAuditLog().append("allow", "http", request_meta=meta)

    clean = record.request_meta
    assert clean["headers"][0]["authorization"] == "[REDACTED]"
    assert clean["headers"][1] == {"accept": "*/*"}
    assert clean["args"][0] == "--key"
    assert ANTHROPIC_KEY not in clean["args"][1]
    assert DB_PASSWORD not in clean["pair"][1]


def test_a_secret_three_levels_deep_is_masked() -> None:
    meta = {"a": {"b": {"c": [{"note": f"Bearer {OPAQUE_TOKEN}"}]}}}

    record = SecurityAuditLog().append("allow", "tool", request_meta=meta)

    assert OPAQUE_TOKEN not in json.dumps(record.request_meta)


def test_text_without_credentials_is_kept_as_it_was() -> None:
    meta: dict[str, Any] = {
        "action": "execute",
        "resource": "ls -la /tmp && python train.py --max_tokens=1000",
        "count": 3,
        "flag": True,
        "missing": None,
        "reason": "authorization: denied",
    }

    record = SecurityAuditLog().append("allow", "bash", request_meta=meta)

    assert record.request_meta == meta


def test_a_rule_reason_that_quotes_a_secret_is_masked() -> None:
    findings: list[dict[str, Any]] = [
        {
            "rule_id": "custom",
            "decision": "deny",
            "reason": f"blocked curl with Authorization: Bearer {OPAQUE_TOKEN}",
            "raw": OPAQUE_TOKEN,
        }
    ]

    record = SecurityAuditLog().append("deny", "bash", rule_findings=findings)

    assert record.rule_findings == [
        {
            "rule_id": "custom",
            "decision": "deny",
            "reason": (
                "blocked curl with Authorization: Bearer "
                "[REDACTED:authorization_header]"
            ),
        }
    ]


def test_a_redacted_ledger_still_verifies(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    log = SecurityAuditLog(log_path=path)
    log.append("ask", "bash", request_meta={"resource": f"curl -u a:{CLI_PASSWORD} x"})
    log.append("deny", "bash", request_meta={"resource": f"echo {ANTHROPIC_KEY}"})

    assert verify_audit_log_file(path)[0] is True
    assert SecurityAuditLog(log_path=path).verify() == (True, None)


def test_no_persisted_line_contains_any_input_secret(tmp_path: Path) -> None:
    secrets = [ANTHROPIC_KEY, OPAQUE_TOKEN, JWT, DB_PASSWORD, CLI_PASSWORD]
    resources = [
        f"curl -H 'Authorization: Bearer {OPAQUE_TOKEN}' https://x",
        f"curl -u root:{CLI_PASSWORD} https://x",
        f"mysql://root:{DB_PASSWORD}@localhost/db",
        f"token: {JWT}",
        f"run --api-key {ANTHROPIC_KEY}",
    ]
    path = tmp_path / "audit.jsonl"
    policy = Policy(default_decision="ask", audit_log=SecurityAuditLog(log_path=path))

    for resource in resources:
        policy.decide(ToolRequest(tool_name="bash", action="run", resource=resource))

    text = _ledger_text(path)
    assert [s for s in secrets if s in text] == []


OPAQUE_PASSWORD = "Zq8Wn4Lx" + "7Rv2"


@pytest.mark.parametrize(
    "resource",
    [
        f"curl -uadmin:{OPAQUE_PASSWORD} https://host",
        f"curl --proxy-user admin:{OPAQUE_PASSWORD} https://host",
        f'curl -u "admin:{OPAQUE_PASSWORD} with space" https://host',
        f"curl -u 'admin:{OPAQUE_PASSWORD} with space' https://host",
        f'{{"Authorization": "Basic {OPAQUE_PASSWORD}"}}',
        f'{{"Authorization": "Bearer {OPAQUE_PASSWORD}"}}',
        f"curl -H 'Cookie: session={OPAQUE_PASSWORD}; theme=dark' https://host",
        f"curl -b session={OPAQUE_PASSWORD} https://host",
        f"curl --cookie 'session={OPAQUE_PASSWORD}' https://host",
        f"amqp://user:{OPAQUE_PASSWORD}@broker/vhost",
        f"run --api-key={OPAQUE_PASSWORD}",
        f"run --api-key {OPAQUE_PASSWORD} --verbose",
        f"export PASSWORD={OPAQUE_PASSWORD}",
        "export PASSWORD=12345678",
        f'{{"password": "{OPAQUE_PASSWORD}"}}',
        f"x-api-key: {OPAQUE_PASSWORD}",
        f'{{"X-Api-Key": "{OPAQUE_PASSWORD}"}}',
    ],
)
def test_more_credential_shapes_are_masked(resource: str) -> None:
    record = SecurityAuditLog().append(
        "ask", "bash", request_meta={"resource": resource}
    )

    stored = record.request_meta["resource"]
    assert OPAQUE_PASSWORD not in stored
    assert "12345678" not in stored
    assert "[REDACTED:" in stored


def test_token_counts_are_not_masked() -> None:
    meta = {"resource": "run --max_tokens=1000 --max-tokens 200 num_tokens=5"}

    record = SecurityAuditLog().append("allow", "bash", request_meta=meta)

    assert record.request_meta == meta


def test_sensitive_top_level_finding_fields_are_masked() -> None:
    findings: list[dict[str, Any]] = [
        {"rule_id": "custom", "token": OPAQUE_PASSWORD, "cookie": OPAQUE_PASSWORD}
    ]

    record = SecurityAuditLog().append("deny", "bash", rule_findings=findings)

    assert record.rule_findings == [
        {"rule_id": "custom", "token": "[REDACTED]", "cookie": "[REDACTED]"}
    ]


@pytest.mark.parametrize(
    "key",
    [
        "key",
        "api_key",
        "apiKey",
        "API-KEY",
        "x-api-key",
        "apikey",
        "private_key",
        "ssh_key",
    ],
)
def test_keys_that_name_a_credential_are_masked(key: str) -> None:
    record = SecurityAuditLog().append(
        "allow", "bash", request_meta={key: OPAQUE_PASSWORD}
    )

    assert record.request_meta[key] == "[REDACTED]"


@pytest.mark.parametrize("key", ["monkey", "keyboard", "turkey", "hockey"])
def test_benign_keys_containing_key_keep_their_values(key: str) -> None:
    record = SecurityAuditLog().append("allow", "bash", request_meta={key: "banana"})

    assert record.request_meta == {key: "banana"}


def test_a_finding_keeps_the_tool_name_and_action_it_is_about() -> None:
    # A tool literally named like a provider key stays readable; the reason is
    # still scanned and the raw field is still dropped.
    findings: list[dict[str, Any]] = [
        {
            "rule_id": "custom",
            "decision": "deny",
            "tool_name": KEY_SHAPED_TOOL,
            "action": "execute",
            "reason": f"blocked curl with Authorization: Bearer {OPAQUE_TOKEN}",
            "raw": OPAQUE_TOKEN,
        }
    ]

    record = SecurityAuditLog().append("deny", "bash", rule_findings=findings)

    assert record.rule_findings == [
        {
            "rule_id": "custom",
            "decision": "deny",
            "tool_name": KEY_SHAPED_TOOL,
            "action": "execute",
            "reason": (
                "blocked curl with Authorization: Bearer "
                "[REDACTED:authorization_header]"
            ),
        }
    ]


def test_a_pathologically_deep_request_is_masked_not_dropped() -> None:
    deep: dict[str, Any] = {}
    cursor = deep
    for _ in range(2000):
        cursor["next"] = {}
        cursor = cursor["next"]
    cursor["leaf"] = f"Authorization: Bearer {OPAQUE_TOKEN}"

    record = SecurityAuditLog().append("allow", "bash", request_meta={"resource": deep})

    assert OPAQUE_TOKEN not in json.dumps(record.request_meta)
    assert "[REDACTED:too_deep]" in json.dumps(record.request_meta)
