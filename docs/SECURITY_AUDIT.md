# Security Authorization Audit Log

The `SecurityAuditLog` provides an append-only, tamper-evident record of all pre-execution authorization decisions made by SNAGLINE's policy engine (`snagline.authorize`).

## Key Properties

- **SHA-256 Hash Chaining**: Every audit entry records a deterministic SHA-256 hash of its canonical JSON representation and cryptographically links to the preceding entry's hash.
- **Tamper Evidence**: Any modification to historical entries, reordering of records, or interior deletion breaks the hash chain and is immediately flagged by `verify()` or `verify_audit_log_file()`. Tail truncation — deleting the most recent entries, the easiest way to erase a record — is flagged against the sidecar manifest witness (see below): a log shorter than its manifest, or whose last entry hash differs from the manifest's, fails verification. A log with no manifest keeps the chain-only guarantee: interior modifications are detected, a clean tail cut is not.
- **Secret Redaction Before Persistence**: Credentials are masked before a record is written. A value under a key whose name marks it as sensitive (`token`, `secret`, `password`, `key`, `auth`, `credential`) is replaced with `[REDACTED]`. Every other string in `request_meta` and in `rule_findings`, at any depth of dicts, lists and tuples, is scanned, and each credential found in it is replaced with `[REDACTED:<rule_id>]` while the text around it is kept. That covers the built-in patterns of `snagline.secret_security` (provider API keys, private keys, JWTs, database URIs and URLs with a password) plus credentials marked by their surroundings: `Authorization`, `X-Api-Key` and `Cookie` headers (also as JSON fields), `Bearer` tokens, `curl -u user:password` and `--proxy-user`, passwords inside URLs such as `amqp://user:password@host`, flags such as `--api-key`, and assignments such as `GITHUB_TOKEN=...`. Counts such as `--max-tokens 200` are left alone. See [Redaction limits](#redaction-limits).
- **Thread Safety**: Appends are guarded by re-entrant mutexes, supporting high-throughput concurrent agent loops.
- **Fail-Open / Fail-Closed Flexibility**: Operates in fail-open mode by default to avoid interrupting host processes, or fail-closed mode when strict compliance is enforced.

## Log Entry Schema

Each record contains:

```json
{
  "index": 0,
  "timestamp": "2026-10-31T22:30:00+00:00",
  "decision": "deny",
  "tool_name": "Bash",
  "policy_id": "production_default",
  "rule_findings": [
    {
      "rule_id": "rule_destructive",
      "decision": "deny",
      "reason": "Destructive filesystem operation detected"
    }
  ],
  "request_meta": {
    "action": "execute",
    "resource": "/var/data"
  },
  "previous_hash": "0000000000000000000000000000000000000000000000000000000000000000",
  "entry_hash": "a4f8...b12c"
}
```

## Security Boundary & Threat Model

> [!IMPORTANT]
> A local hash chain is **tamper-evident**, not **tamper-proof**. An adversary with local filesystem write access can modify records and recalculate the chain if they rewrite the entire file. For non-repudiation against host compromise, stream audit logs to an external append-only sink or cloud SIEM.

### Redaction limits

Redaction recognizes credentials by their format or by the text around them. A secret with neither, such as a bare random string passed as a positional argument, is persisted as written. Treat the log as sensitive data and keep secrets out of tool resources where you can. A record written before this redaction existed keeps whatever it held: rewriting it would break the hash chain.

## Verification

Audit log integrity can be verified from the command line:

```bash
snagline verify-audit var/log/snagline_audit.jsonl
snagline verify-audit var/log/snagline_audit.jsonl --json
```

The command exits `0` when the log and its manifest witness verify, `1` when
an existing log fails verification (tampered, truncated, malformed or
manifest-mismatched) with the reason printed, and `2` for usage errors or a
missing or unreadable path. With `--json` it prints a JSON object containing
`valid`, `error` and the log `path`; file content is never included. The
command is read-only and leaves the log and its manifest untouched.

Audit log integrity can also be verified programmatically:

```python
from snagline.security_audit import verify_audit_log_file

is_valid, error = verify_audit_log_file("var/log/snagline_audit.jsonl")
if not is_valid:
    print(f"Audit log integrity violation: {error}")
```

### The manifest witness

A hash chain over the records alone can never detect tail truncation: the
prefix of a valid chain is itself a valid chain, so deleting the last entries
leaves every remaining record's index and link consistent. `SecurityAuditLog`
therefore keeps a sidecar witness at `<log>.manifest` recording how many
entries exist and the hash of the last one — a high-water mark, rewritten
atomically (a securely created temporary file plus rename) after every append
and after every load of an intact log, and never lowered: an append onto a
truncated prefix leaves the higher witness in place, so the truncation stays
visible. Verification (`verify_audit_log_file` and `SecurityAuditLog.verify`)
reads the manifest before the log — an append landing between the two readings
only grows the log, which the check tolerates — and then checks:

- fewer entries than the manifest records — a cut tail — fails with
  `Audit log truncated`;
- an entry at the position the manifest's count points at whose hash is not
  the manifest's — the tail cut and replaced with fresh, correctly chained
  entries, of any length — fails with `Audit log rewritten`;
- a manifest that exists but cannot be parsed, or whose count is not a
  non-negative integer or whose hash is not 64 hex characters, fails
  verification: a witness present but unreadable must not be ignored;
- a log that is missing while its manifest remains is an integrity fault at
  startup: fail-closed refuses to start, fail-open warns and starts an empty
  log without touching the witness.

More entries than the manifest records verify as long as the witnessed
position still matches: an append writes the log line before the manifest, so
a crash between the two leaves the witness behind, and the next append or load
catches it up. A log line that failed to persist advances no witness — the
manifest never counts an entry the log does not hold.

A log written before the witness existed, or whose manifest has been deleted,
keeps the chain-only guarantee: interior modifications are detected, a clean
tail cut is not. Deleting or rewriting the manifest together with the log is
within the same local-write threat as rewriting the log itself — for
non-repudiation at that level, stream to an external append-only sink. The
ledger is thread-safe within one process; two processes appending to the same
log are not coordinated (no cross-process locking), so run one writer per log.

---
*Licensed under the Apache License, Version 2.0. Contributions are welcome.*
