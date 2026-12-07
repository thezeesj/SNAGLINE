# Security Authorization Audit Log

The `SecurityAuditLog` provides an append-only, tamper-evident record of all pre-execution authorization decisions made by SNAGLINE's policy engine (`snagline.authorize`).

## Key Properties

- **SHA-256 Hash Chaining**: Every audit entry records a deterministic SHA-256 hash of its canonical JSON representation and cryptographically links to the preceding entry's hash.
- **Tamper Evidence**: Any modification to historical entries, reordering of records, or interior deletion breaks the hash chain and is immediately flagged by `verify()` or `verify_audit_log_file()`. Tail truncation — deleting the most recent entries, the easiest way to erase a record — is flagged against the sidecar manifest witness (see below): a log shorter than its manifest, or whose last entry hash differs from the manifest's, fails verification. A log with no manifest keeps the chain-only guarantee: interior modifications are detected, a clean tail cut is not.
- **Zero-Secret Persistence**: Sensitive credentials, auth headers, and API keys are automatically redacted prior to disk persistence.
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

## Verification

Audit log integrity can be verified programmatically:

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
atomically (temp file plus rename) after every append and after every load of
an intact log. Verification compares the file against it:

- fewer entries than the manifest records — a cut tail — fails with
  `Audit log truncated`;
- the same count but a different last entry hash — the tail cut and replaced
  with fresh, correctly chained entries — fails with `Audit log rewritten`;
- more entries than the manifest records verifies: an append writes the log
  line before the manifest, so a crash between the two leaves the witness one
  behind, and the next append or load catches it up;
- a manifest that exists but cannot be parsed fails verification: a witness
  present but unreadable must not be ignored.

A log written before the witness existed, or whose manifest has been deleted,
keeps the chain-only guarantee: interior modifications are detected, a clean
tail cut is not. Deleting or rewriting the manifest together with the log is
within the same local-write threat as rewriting the log itself — for
non-repudiation at that level, stream to an external append-only sink.

---
*Licensed under the Apache License, Version 2.0. Contributions are welcome.*
