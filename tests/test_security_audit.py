import concurrent.futures
import json
import os
import stat
from pathlib import Path

import pytest

from snagline.authorize import Policy, ToolRequest, allow_tools, deny_tools
from snagline.security_audit import (
    GENESIS_HASH,
    AuditLogError,
    AuditRecord,
    SecurityAuditLog,
    verify_audit_log_file,
)


def test_audit_record_hash_determinism():
    rec1 = AuditRecord(
        index=0,
        timestamp="2026-10-31T12:00:00Z",
        decision="allow",
        tool_name="Read",
        policy_id="default",
        rule_findings=[],
        request_meta={"file": "test.txt"},
        previous_hash=GENESIS_HASH,
    )
    rec2 = AuditRecord(
        index=0,
        timestamp="2026-10-31T12:00:00Z",
        decision="allow",
        tool_name="Read",
        policy_id="default",
        rule_findings=[],
        request_meta={"file": "test.txt"},
        previous_hash=GENESIS_HASH,
    )
    assert rec1.compute_hash() == rec2.compute_hash()
    assert len(rec1.compute_hash()) == 64


@pytest.mark.parametrize("bad_path", [[], {}, 123, object()])
def test_security_audit_log_rejects_invalid_log_path(bad_path: object) -> None:
    with pytest.raises(ValueError, match="log_path"):
        SecurityAuditLog(bad_path)  # type: ignore[arg-type]


def test_security_audit_log_accepts_none_empty_and_pathlike() -> None:
    assert SecurityAuditLog().log_path is None
    assert SecurityAuditLog("").log_path is None
    assert SecurityAuditLog(Path("audit.jsonl")).log_path == Path("audit.jsonl")


def test_append_rejects_invalid_decision_and_blank_identifiers():
    """append() must reject invalid input before writing anything (#1164)."""
    log = SecurityAuditLog()
    with pytest.raises(ValueError, match="decision"):
        log.append("bogus", "Read")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tool_name"):
        log.append("allow", "   ")
    with pytest.raises(ValueError, match="tool_name"):
        log.append("allow", None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="policy_id"):
        log.append("allow", "Read", policy_id="")
    with pytest.raises(ValueError, match="policy_id"):
        log.append("allow", "Read", policy_id=7)  # type: ignore[arg-type]
    # Nothing was written: the first valid record is still index 0.
    assert log.append("allow", "Read").index == 0


@pytest.mark.parametrize("bad_meta", [[1], [], "token=abc", 5, ("k", "v")])
def test_append_rejects_non_mapping_request_meta(bad_meta: object) -> None:
    """request_meta must be None or a mapping, never a list, string or other
    sequence, and a rejected call must not write a record (#1204)."""
    log = SecurityAuditLog()
    with pytest.raises(ValueError, match="request_meta"):
        log.append("allow", "Read", request_meta=bad_meta)  # type: ignore[arg-type]
    assert log.records == []


@pytest.mark.parametrize("bad_findings", ["bad", [123], [{"rule": "x"}, "bad"]])
def test_append_rejects_invalid_rule_findings_shapes(bad_findings: object) -> None:
    """rule_findings must be None or a list/tuple of mappings; non-list
    values and non-mapping items raise ValueError naming the field (#1204)."""
    log = SecurityAuditLog()
    with pytest.raises(ValueError, match="rule_findings"):
        log.append("allow", "Read", rule_findings=bad_findings)  # type: ignore[arg-type]
    assert log.records == []


def test_append_rejects_bad_metadata_before_any_write(tmp_path: Path) -> None:
    """A bad request_meta or rule_findings does not append to memory or disk,
    and a tuple of mappings is accepted and stored as a list (#1204)."""
    log_file = tmp_path / "audit.jsonl"
    log = SecurityAuditLog(log_path=log_file)
    log.append("allow", "Read", request_meta={"file": "a.txt"})
    before = log_file.read_bytes()

    with pytest.raises(ValueError, match="request_meta"):
        log.append("allow", "Read", request_meta=[1])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="rule_findings"):
        log.append(
            "allow",
            "Read",
            rule_findings=[{"rule": "x"}, 7],  # type: ignore[list-item]
        )

    assert len(log.records) == 1
    assert log_file.read_bytes() == before
    ok, reason = verify_audit_log_file(log_file)
    assert ok, reason

    record = log.append(
        "deny",
        "Bash",
        rule_findings=(({"rule": "cmd"}),),  # type: ignore[arg-type]
    )
    assert record.index == 1
    assert record.rule_findings == [{"rule": "cmd"}]


def _record_dict(**overrides) -> dict:
    data = {
        "index": 0,
        "timestamp": "2026-10-31T12:00:00Z",
        "decision": "allow",
        "tool_name": "Read",
        "policy_id": "default",
        "rule_findings": [],
        "request_meta": {},
        "previous_hash": GENESIS_HASH,
        "entry_hash": "0" * 64,
    }
    data.update(overrides)
    return data


def test_audit_record_from_dict_round_trips():
    record = AuditRecord(
        index=3,
        timestamp="2026-10-31T12:00:00Z",
        decision="ask",
        tool_name="Write",
        policy_id="p1",
        previous_hash="ab" * 32,
    )
    record.entry_hash = record.compute_hash()
    assert AuditRecord.from_dict(record.to_dict()) == record


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("index", True),
        ("index", "1"),
        ("index", 1.5),
        ("timestamp", 1),
        ("timestamp", None),
        ("decision", "bogus"),
        ("decision", 1),
        ("tool_name", None),
        ("tool_name", 1),
        ("policy_id", None),
        ("rule_findings", "abc"),
        ("request_meta", "abc"),
        ("previous_hash", None),
        ("entry_hash", 1),
    ],
)
def test_audit_record_from_dict_rejects_wrong_typed_fields(field, value):
    """Wrong-typed fields and invalid decisions must raise, not coerce (#1165)."""
    with pytest.raises(ValueError, match=field):
        AuditRecord.from_dict(_record_dict(**{field: value}))


def test_audit_record_from_dict_rejects_non_object_line():
    with pytest.raises(ValueError, match="JSON object"):
        AuditRecord.from_dict(["index", 0])  # type: ignore[arg-type]


def test_verify_audit_log_file_rejects_malformed_record_fields(tmp_path: Path):
    """A wrong-typed field in a line fails verification loudly, naming the
    field, instead of loading as a coerced record (#1165)."""
    log_file = tmp_path / "audit.jsonl"
    lines = _append_five(log_file)
    lines[2] = json.dumps({**json.loads(lines[2]), "decision": "bogus"})
    log_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    is_valid, err = verify_audit_log_file(log_file)
    assert is_valid is False
    assert err is not None and "decision" in err


def test_security_audit_log_append_and_verify():
    log = SecurityAuditLog()
    rec1 = log.append("allow", "Read", policy_id="p1")
    rec2 = log.append("deny", "Bash", policy_id="p1", rule_findings=[{"rule_id": "r1"}])
    rec3 = log.append("ask", "Write", policy_id="p1")

    assert len(log.records) == 3
    assert rec1.previous_hash == GENESIS_HASH
    assert rec2.previous_hash == rec1.entry_hash
    assert rec3.previous_hash == rec2.entry_hash

    is_valid, err = log.verify()
    assert is_valid is True
    assert err is None


def test_security_audit_log_tampering_detection():
    log = SecurityAuditLog()
    log.append("allow", "Read")
    log.append("deny", "Bash")
    log.append("allow", "Grep")

    # Tamper with second record's decision
    log.records[1].decision = "allow"
    # Note: log._records is the internal list
    log._records[1].decision = "allow"

    is_valid, err = log.verify()
    assert is_valid is False
    assert err is not None and "Tampered content at entry 1" in err


def test_security_audit_log_file_persistence_and_verification(tmp_path: Path):
    log_file = tmp_path / "audit.jsonl"
    log = SecurityAuditLog(log_path=log_file)
    log.append("allow", "Read")
    log.append("deny", "Bash", rule_findings=[{"rule_id": "destructive"}])
    log.append("ask", "Deploy")

    assert log_file.exists()
    lines = log_file.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 3

    # Verify via standalone file verifier
    is_valid, err = verify_audit_log_file(log_file)
    assert is_valid is True
    assert err is None

    # Load existing in fresh log instance
    loaded_log = SecurityAuditLog(log_path=log_file)
    assert len(loaded_log.records) == 3
    is_valid, err = loaded_log.verify()
    assert is_valid is True

    # Tamper with file
    lines[1] = json.dumps({**json.loads(lines[1]), "decision": "allow"})
    tampered_file = tmp_path / "tampered.jsonl"
    tampered_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    is_valid, err = verify_audit_log_file(tampered_file)
    assert is_valid is False
    assert err is not None and ("Hash mismatch" in err or "Tampered" in err)


def test_audit_log_blank_lines_do_not_break_file_verification(tmp_path: Path):
    """Blank lines are legal fill the loader skips; the file verifier must
    count records, not physical lines (issue #737)."""
    log_file = tmp_path / "audit.jsonl"
    log = SecurityAuditLog(log_path=log_file)
    log.append("allow", "Read")
    log.append("deny", "Bash")
    log.append("ask", "Deploy")

    blanked_file = tmp_path / "blanked.jsonl"
    blanked_file.write_text(
        "\n\n".join(log_file.read_text(encoding="utf-8").splitlines()) + "\n",
        encoding="utf-8",
    )

    # The loader accepts the same file and the live chain verifies ...
    loaded_log = SecurityAuditLog(log_path=blanked_file)
    assert len(loaded_log.records) == 3
    is_valid, err = loaded_log.verify()
    assert is_valid is True and err is None

    # ... so the standalone verifier must agree instead of reporting phantom
    # broken indexes offset by the blank lines.
    is_valid, err = verify_audit_log_file(blanked_file)
    assert is_valid is True, err

    # A genuine break after a blank line is still caught.
    lines = blanked_file.read_text(encoding="utf-8").splitlines()
    lines[4] = json.dumps({**json.loads(lines[4]), "index": 99})
    broken_file = tmp_path / "broken.jsonl"
    broken_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    is_valid, err = verify_audit_log_file(broken_file)
    assert is_valid is False and "Broken index" in (err or "")


def test_security_audit_log_secret_redaction():
    log = SecurityAuditLog()
    record = log.append(
        "allow",
        "Http",
        request_meta={
            "url": "https://api.internal/v1",
            "api_key": "sk-secret-123456",
            "auth_token": "bearer-xyz",
            "nested": {"password": "supersecretpassword", "safe_val": 42},
        },
    )
    meta = record.request_meta
    assert meta["url"] == "https://api.internal/v1"
    assert meta["api_key"] == "[REDACTED]"
    assert meta["auth_token"] == "[REDACTED]"
    assert meta["nested"]["password"] == "[REDACTED]"
    assert meta["nested"]["safe_val"] == 42


def test_security_audit_log_concurrency():
    log = SecurityAuditLog()

    def worker(i: int):
        for j in range(25):
            log.append("allow", f"Tool_{i}_{j}", policy_id="concurrent")

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(worker, i) for i in range(4)]
        concurrent.futures.wait(futures)

    assert len(log.records) == 100
    is_valid, err = log.verify()
    assert is_valid is True
    assert err is None


def test_security_audit_log_policy_integration():
    audit_log = SecurityAuditLog()
    policy = Policy(
        rules=(allow_tools("Read"), deny_tools("Bash")),
        default_decision="ask",
        audit_log=audit_log,
        policy_id="test-pol",
    )

    req1 = ToolRequest("Read", "read", tool_input={"path": "a.py"})
    req2 = ToolRequest("Bash", "execute", tool_input={"command": "rm -rf /"})
    req3 = ToolRequest("Grep", "search", tool_input={"pattern": "foo"})

    assert policy.decide(req1).decision == "allow"
    assert policy.decide(req2).decision == "deny"
    assert policy.decide(req3).decision == "ask"

    assert len(audit_log.records) == 3
    assert audit_log.records[0].decision == "allow"
    assert audit_log.records[0].tool_name == "Read"
    assert audit_log.records[1].decision == "deny"
    assert audit_log.records[1].tool_name == "Bash"
    assert audit_log.records[2].decision == "ask"
    assert audit_log.records[2].tool_name == "Grep"

    is_valid, err = audit_log.verify()
    assert is_valid is True


def _tampered_first_record(log_file: Path, tmp_path: Path) -> Path:
    """Rewrite the first record's hashed content, keeping its stored hashes."""
    lines = log_file.read_text(encoding="utf-8").splitlines()
    lines[0] = json.dumps({**json.loads(lines[0]), "tool_name": "Rm"})
    tampered = tmp_path / "tampered.jsonl"
    tampered.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tampered


def test_load_existing_detects_tampered_chain_fail_closed(tmp_path: Path):
    """_load_existing documents 'Load and verify'; a rewritten first record
    must not pass silently in the mode advertised for tamper evidence (#736)."""
    log_file = tmp_path / "audit.jsonl"
    log = SecurityAuditLog(log_path=log_file)
    log.append("allow", "Read")
    log.append("deny", "Bash")

    tampered = _tampered_first_record(log_file, tmp_path)
    with pytest.raises(AuditLogError, match="chain verification"):
        SecurityAuditLog(log_path=tampered, fail_closed=True)


def test_load_existing_accepts_valid_chain_fail_closed(tmp_path: Path):
    log_file = tmp_path / "audit.jsonl"
    log = SecurityAuditLog(log_path=log_file)
    log.append("allow", "Read")
    log.append("deny", "Bash")

    loaded = SecurityAuditLog(log_path=log_file, fail_closed=True)
    assert len(loaded.records) == 2
    is_valid, err = loaded.verify()
    assert is_valid is True and err is None


def test_load_existing_logs_broken_chain_fail_open(tmp_path: Path, caplog):
    """Fail-open keeps loading (matching malformed-line behavior) but now says
    why, so an operator is not told an edited history is intact."""
    log_file = tmp_path / "audit.jsonl"
    log = SecurityAuditLog(log_path=log_file)
    log.append("allow", "Read")
    log.append("deny", "Bash")

    tampered = _tampered_first_record(log_file, tmp_path)
    with caplog.at_level("WARNING", logger="snagline.security_audit"):
        loaded = SecurityAuditLog(log_path=tampered)  # fail_open default

    assert len(loaded.records) == 2
    is_valid, err = loaded.verify()
    assert is_valid is False and err is not None
    assert "chain verification" in caplog.text


def _append_five(log_file: Path) -> list[str]:
    log = SecurityAuditLog(log_path=log_file)
    for _ in range(5):
        log.append(decision="deny", tool_name="Bash", policy_id="prod")
    return log_file.read_text(encoding="utf-8").splitlines()


def test_audit_log_tail_truncation_detected_by_manifest(tmp_path: Path):
    """Deleting the last entries leaves a consistent prefix, which the chain
    alone cannot tell from the whole log; the manifest witness can (#780)."""
    log_file = tmp_path / "audit.jsonl"
    lines = _append_five(log_file)

    is_valid, err = verify_audit_log_file(log_file)
    assert is_valid is True and err is None

    truncated = tmp_path / "truncated.jsonl"
    truncated.write_text("\n".join(lines[:-2]) + "\n", encoding="utf-8")
    (tmp_path / "truncated.jsonl.manifest").write_text(
        (tmp_path / "audit.jsonl.manifest").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    is_valid, err = verify_audit_log_file(truncated)
    assert is_valid is False
    assert err is not None and "truncated" in err
    assert "5 entries" in err and "3" in err


def test_audit_log_tail_rewrite_same_count_detected(tmp_path: Path):
    """Cutting the tail and re-appending different entries can leave a file the
    chain check fully accepts, with the same entry count; only the manifest's
    last hash shows the tail was replaced (#780)."""
    log_file = tmp_path / "audit.jsonl"
    lines = _append_five(log_file)
    original_manifest = (tmp_path / "audit.jsonl.manifest").read_text(encoding="utf-8")

    rewritten = tmp_path / "rewritten.jsonl"
    rewritten.write_text("\n".join(lines[:3]) + "\n", encoding="utf-8")
    rewriter = SecurityAuditLog(log_path=rewritten)  # loads the 3-entry prefix
    rewriter.append("ask", "Write")  # two fresh, correctly chained entries
    rewriter.append("allow", "Grep")
    assert len(rewriter.records) == 5
    is_valid, err = verify_audit_log_file(rewritten)
    assert is_valid is True and err is None  # a valid chain, witness agrees

    (tmp_path / "rewritten.jsonl.manifest").write_text(
        original_manifest, encoding="utf-8"
    )
    is_valid, err = verify_audit_log_file(rewritten)
    assert is_valid is False
    assert err is not None and "rewritten" in err


def test_audit_log_manifest_absent_keeps_chain_only_guarantee(tmp_path: Path):
    """A log without a manifest (written before the witness existed, or with
    the sidecar deleted) keeps the documented chain-only guarantee: interior
    tampering detected, a clean tail cut not (#780)."""
    log_file = tmp_path / "audit.jsonl"
    lines = _append_five(log_file)
    (tmp_path / "audit.jsonl.manifest").unlink()

    truncated = tmp_path / "legacy.jsonl"
    truncated.write_text("\n".join(lines[:-2]) + "\n", encoding="utf-8")
    is_valid, err = verify_audit_log_file(truncated)
    assert is_valid is True and err is None


def test_audit_log_crash_window_tolerated_and_repaired(tmp_path: Path):
    """An append writes the log line before the manifest, so a crash between
    the two leaves the witness behind; the extra entries are chain-verified,
    the file verifies, and loading catches the manifest up."""
    log_file = tmp_path / "audit.jsonl"
    _append_five(log_file)
    manifest = tmp_path / "audit.jsonl.manifest"

    behind = SecurityAuditLog(log_path=log_file)
    # The genuine crash state: the witness as it stood after five appends, and
    # a sixth log line whose append never reached the manifest.
    five_entry_manifest = manifest.read_text(encoding="utf-8")
    behind.append("ask", "Write")  # file at 6, manifest at 6
    manifest.write_text(five_entry_manifest, encoding="utf-8")  # wind it back to 5

    is_valid, err = verify_audit_log_file(log_file)
    assert is_valid is True and err is None

    SecurityAuditLog(log_path=log_file)
    healed = json.loads(manifest.read_text(encoding="utf-8"))
    assert healed["entries"] == 6
    assert healed["last_hash"] == behind.records[-1].entry_hash


def test_load_existing_refuses_truncated_tail_fail_closed(tmp_path: Path):
    log_file = tmp_path / "audit.jsonl"
    lines = _append_five(log_file)

    truncated = tmp_path / "truncated.jsonl"
    truncated.write_text("\n".join(lines[:-2]) + "\n", encoding="utf-8")
    (tmp_path / "truncated.jsonl.manifest").write_text(
        (tmp_path / "audit.jsonl.manifest").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    with pytest.raises(AuditLogError, match="truncated"):
        SecurityAuditLog(log_path=truncated, fail_closed=True)


def test_load_existing_warns_on_truncated_tail_fail_open(tmp_path: Path, caplog):
    log_file = tmp_path / "audit.jsonl"
    lines = _append_five(log_file)

    truncated = tmp_path / "truncated.jsonl"
    truncated.write_text("\n".join(lines[:-2]) + "\n", encoding="utf-8")
    (tmp_path / "truncated.jsonl.manifest").write_text(
        (tmp_path / "audit.jsonl.manifest").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    with caplog.at_level("WARNING", logger="snagline.security_audit"):
        loaded = SecurityAuditLog(log_path=truncated)  # fail_open default

    assert len(loaded.records) == 3  # a consistent prefix loads, as before
    assert "truncated" in caplog.text


def test_audit_log_malformed_manifest_fails_verification(tmp_path: Path):
    """A witness that is present but unreadable must not be ignored: that is
    how an attacker would blunt it."""
    log_file = tmp_path / "audit.jsonl"
    _append_five(log_file)
    (tmp_path / "audit.jsonl.manifest").write_text("{not json", encoding="utf-8")

    is_valid, err = verify_audit_log_file(log_file)
    assert is_valid is False
    assert err is not None and "manifest" in err


def test_audit_log_manifest_written_after_appends(tmp_path: Path):
    """The witness names the entry count and the last entry's hash, and no
    temporary file is left behind by the atomic write."""
    log_file = tmp_path / "audit.jsonl"
    log = SecurityAuditLog(log_path=log_file)
    log.append("allow", "Read")
    log.append("deny", "Bash")

    manifest_path = tmp_path / "audit.jsonl.manifest"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["entries"] == 2
    assert manifest["last_hash"] == log.records[-1].entry_hash
    assert not list(tmp_path.glob("*.tmp"))


def test_audit_log_manifest_write_is_atomic(tmp_path: Path, monkeypatch):
    """The witness is replaced by rename, never written in place: when the
    rename fails the old manifest survives untouched (#780)."""
    import os as _os

    log_file = tmp_path / "audit.jsonl"
    log = SecurityAuditLog(log_path=log_file)
    log.append("allow", "Read")
    manifest_path = tmp_path / "audit.jsonl.manifest"
    before = manifest_path.read_text(encoding="utf-8")

    real_replace = _os.replace

    def failing_replace(src, dst):
        if str(dst).endswith(".manifest"):
            raise OSError("rename failed")
        return real_replace(src, dst)

    monkeypatch.setattr(_os, "replace", failing_replace)
    log.append(
        "deny", "Bash"
    )  # fail-open: the append survives, the witness does not move

    assert manifest_path.read_text(encoding="utf-8") == before  # not written in place
    assert len(log_file.read_text(encoding="utf-8").splitlines()) == 2
    assert not list(tmp_path.glob("*.tmp"))  # the failed temporary file is cleaned up


def test_audit_log_tail_rewrite_with_more_entries_detected(tmp_path: Path):
    """A tail cut followed by enough fresh entries to outgrow the manifest must
    still fail: the entry at the witnessed position is not the one the witness
    recorded (#780)."""
    log_file = tmp_path / "audit.jsonl"
    lines = _append_five(log_file)
    original_manifest = (tmp_path / "audit.jsonl.manifest").read_text(encoding="utf-8")

    rewritten = tmp_path / "rewritten.jsonl"
    rewritten.write_text("\n".join(lines[:3]) + "\n", encoding="utf-8")
    rewriter = SecurityAuditLog(log_path=rewritten)  # loads the 3-entry prefix
    rewriter.append("ask", "Write")  # three fresh, correctly chained entries
    rewriter.append("allow", "Grep")
    rewriter.append("deny", "Deploy")
    assert len(rewriter.records) == 6  # longer now than the 5-entry witness
    is_valid, err = verify_audit_log_file(rewritten)
    assert is_valid is True and err is None  # its own witness agrees

    (tmp_path / "rewritten.jsonl.manifest").write_text(
        original_manifest, encoding="utf-8"
    )
    is_valid, err = verify_audit_log_file(rewritten)
    assert is_valid is False
    assert err is not None and "rewritten" in err
    assert "entry 4" in err  # the position the witness points at


def test_verify_checks_the_witness_not_just_the_chain(tmp_path: Path, caplog):
    """A chain-valid prefix loaded from a truncated file fails verify() exactly
    as verify_audit_log_file fails on the same file (#780)."""
    log_file = tmp_path / "audit.jsonl"
    lines = _append_five(log_file)

    truncated = tmp_path / "truncated.jsonl"
    truncated.write_text("\n".join(lines[:-2]) + "\n", encoding="utf-8")
    (tmp_path / "truncated.jsonl.manifest").write_text(
        (tmp_path / "audit.jsonl.manifest").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    with caplog.at_level("WARNING", logger="snagline.security_audit"):
        loaded = SecurityAuditLog(log_path=truncated)  # fail_open default
    is_valid, err = loaded.verify()
    assert is_valid is False
    assert err is not None and "truncated" in err
    is_valid, err = verify_audit_log_file(truncated)
    assert is_valid is False and "truncated" in (err or "")
    assert loaded.verify()[0] == verify_audit_log_file(truncated)[0]  # same verdict


def test_append_never_lowers_the_witness(tmp_path: Path):
    """Appending onto a fail-open truncated prefix must not replace the higher
    witness that exposes the truncation (#780)."""
    log_file = tmp_path / "audit.jsonl"
    lines = _append_five(log_file)

    truncated = tmp_path / "truncated.jsonl"
    truncated.write_text("\n".join(lines[:-2]) + "\n", encoding="utf-8")
    manifest = tmp_path / "truncated.jsonl.manifest"
    manifest.write_text(
        (tmp_path / "audit.jsonl.manifest").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    loaded = SecurityAuditLog(log_path=truncated)  # fail-open: 3 records, witness at 5
    loaded.append("allow", "Read")  # persisted, but the witness must stay at 5
    assert json.loads(manifest.read_text(encoding="utf-8"))["entries"] == 5

    is_valid, err = verify_audit_log_file(truncated)
    assert is_valid is False and "truncated" in (err or "")  # 4 < 5


def test_failed_log_write_advances_no_witness(tmp_path: Path):
    """When the log line itself fails to persist (fail-open), the manifest must
    not count the unsaved entry, or the next verification would report a
    truncation that never happened (#780)."""
    log_file = tmp_path / "audit.jsonl"
    log = SecurityAuditLog(log_path=log_file)
    log.append("allow", "Read")
    log.append("deny", "Bash")
    manifest_path = tmp_path / "audit.jsonl.manifest"
    before = manifest_path.read_text(encoding="utf-8")

    log_file.chmod(0o444)  # the next append cannot persist its line
    try:
        log.append("ask", "Write")  # fail-open: kept in memory only
    finally:
        log_file.chmod(0o644)

    assert manifest_path.read_text(encoding="utf-8") == before  # no false witness
    is_valid, err = verify_audit_log_file(log_file)
    assert is_valid is True and err is None  # the persisted log still verifies
    reloaded = SecurityAuditLog(log_path=log_file)
    assert len(reloaded.records) == 2  # the disk log is the record of truth


def test_deleted_log_with_orphaned_manifest_is_an_integrity_fault(
    tmp_path: Path, caplog
):
    """A manifest whose log is gone is evidence of deletion: fail-closed
    refuses to start, fail-open warns and never overwrites the witness (#780)."""
    log_file = tmp_path / "audit.jsonl"
    _append_five(log_file)
    manifest = tmp_path / "audit.jsonl.manifest"
    log_file.unlink()

    with pytest.raises(AuditLogError, match="missing while its manifest"):
        SecurityAuditLog(log_path=log_file, fail_closed=True)

    with caplog.at_level("WARNING", logger="snagline.security_audit"):
        loaded = SecurityAuditLog(log_path=log_file)  # fail_open default
    assert len(loaded.records) == 0
    assert "missing while its manifest" in caplog.text

    loaded.append("allow", "Read")  # must not replace the 5-entry witness
    assert json.loads(manifest.read_text(encoding="utf-8"))["entries"] == 5
    is_valid, err = verify_audit_log_file(log_file)
    assert is_valid is False and "truncated" in (err or "")


def test_audit_log_manifest_rejects_malformed_values(tmp_path: Path):
    """A count that is negative, fractional or boolean, or a hash that is not
    64 hex characters, is not a witness this code wrote (#780)."""
    log_file = tmp_path / "audit.jsonl"
    _append_five(log_file)
    manifest = tmp_path / "audit.jsonl.manifest"

    for payload in (
        '{"entries": -1, "last_hash": "%s"}' % ("0" * 64),
        '{"entries": 4.5, "last_hash": "%s"}' % ("0" * 64),
        '{"entries": true, "last_hash": "%s"}' % ("0" * 64),
        '{"entries": 5, "last_hash": "not-a-hash"}',
        '{"entries": 5, "last_hash": "%s"}' % ("0" * 63),
    ):
        manifest.write_text(payload, encoding="utf-8")
        is_valid, err = verify_audit_log_file(log_file)
        assert is_valid is False, payload
        assert err is not None and "manifest" in err, payload


def test_audit_log_path_ending_in_manifest_suffix_is_rejected(tmp_path: Path):
    """`audit.jsonl.manifest` is the witness of `audit.jsonl`; a log there would
    have its own witness collide with it (#780)."""
    with pytest.raises(ValueError, match="reserved for the manifest witness"):
        SecurityAuditLog(log_path=tmp_path / "audit.jsonl.manifest")


def test_failed_write_in_fail_open_mode_does_not_advance_the_chain(
    tmp_path: Path,
) -> None:
    """A record that never reached the disk must not move the chain (#1137).

    With ``fail_closed=False`` the decision is still returned to the caller, but
    the next record written after the failure continues from the last record the
    file actually holds, so verification still passes.
    """
    blocker = tmp_path / "blocked"
    blocker.write_text("not a dir", encoding="utf-8")
    log = SecurityAuditLog(log_path=blocker / "audit.jsonl", fail_closed=False)

    unpersisted = log.append("allow", "Bash", request_meta={"cmd": "ls"})
    assert unpersisted.index == 0
    assert log.records == []

    log.log_path = tmp_path / "audit.jsonl"
    persisted = log.append("deny", "Bash", request_meta={"cmd": "rm -rf /"})

    assert persisted.index == 0
    assert persisted.previous_hash == GENESIS_HASH
    assert [r.index for r in log.records] == [0]

    ok, reason = verify_audit_log_file(tmp_path / "audit.jsonl")
    assert ok, reason


def _half_writing_open(log_file: Path, monkeypatch):
    """Make the next append to ``log_file`` write half its bytes, then fail.

    A flush that runs out of space writes part of the buffer before it raises,
    which is the failure a permission-denied test cannot produce (#1137).
    """
    import builtins

    real_open = builtins.open

    class HalfWriter:
        def __init__(self, handle):
            self._handle = handle

        def __enter__(self):
            self._handle.__enter__()
            return self

        def __exit__(self, *exc_info):
            return self._handle.__exit__(*exc_info)

        def write(self, text):
            self._handle.write(text[: len(text) // 2])
            self._handle.flush()
            raise OSError(28, "No space left on device")

    def failing_open(path, mode="r", *args, **kwargs):
        handle = real_open(path, mode, *args, **kwargs)
        if Path(path) == log_file and "a" in mode:
            return HalfWriter(handle)
        return handle

    monkeypatch.setattr(builtins, "open", failing_open)


def test_partial_write_in_fail_open_mode_cuts_the_tail_back(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """Half a line on disk is worse than the append that failed: the next append
    would extend it and verification would reject the whole log (#1137)."""
    log_file = tmp_path / "audit.jsonl"
    log = SecurityAuditLog(log_path=log_file)
    log.append("allow", "Read")
    before = log_file.read_bytes()

    _half_writing_open(log_file, monkeypatch)
    with caplog.at_level("WARNING", logger="snagline.security_audit"):
        unpersisted = log.append("deny", "Bash", request_meta={"cmd": "rm -rf /"})
    monkeypatch.undo()

    assert unpersisted.index == 1
    assert log_file.read_bytes() == before  # the half line is gone
    assert [r.index for r in log.records] == [0]
    assert "not in the audit trail" in caplog.text

    persisted = log.append("deny", "Bash")
    assert persisted.index == 1  # the chain continues where the file ends
    ok, reason = verify_audit_log_file(log_file)
    assert ok, reason


def test_partial_write_in_fail_closed_mode_cuts_the_tail_back(
    tmp_path: Path, monkeypatch
) -> None:
    """Fail-closed raises, but it must not leave the half line it raised on."""
    log_file = tmp_path / "audit.jsonl"
    log = SecurityAuditLog(log_path=log_file, fail_closed=True)
    log.append("allow", "Read")
    before = log_file.read_bytes()

    _half_writing_open(log_file, monkeypatch)
    with pytest.raises(AuditLogError, match="Failed to write to audit log"):
        log.append("deny", "Bash")
    monkeypatch.undo()

    assert log_file.read_bytes() == before
    ok, reason = verify_audit_log_file(log_file)
    assert ok, reason


def test_failed_append_in_fail_open_mode_warns_that_the_decision_is_missing(
    tmp_path: Path, caplog
) -> None:
    """The decision is dropped from disk, so the operator has to hear about it:
    nothing else in the log will show that it is missing."""
    blocker = tmp_path / "blocked"
    blocker.write_text("not a dir", encoding="utf-8")
    log = SecurityAuditLog(log_path=blocker / "audit.jsonl", fail_closed=False)

    with caplog.at_level("WARNING", logger="snagline.security_audit"):
        log.append("deny", "Bash")

    assert "not in the audit trail" in caplog.text
    assert "audit.jsonl" in caplog.text


def test_complete_write_that_fails_on_close_cuts_the_line_back(
    tmp_path: Path, monkeypatch
) -> None:
    """The line can land in full and the flush at close still fail. The record
    was not persisted, so it must not stay in the file the chain does not count
    (#1137)."""
    import builtins

    log_file = tmp_path / "audit.jsonl"
    log = SecurityAuditLog(log_path=log_file)
    log.append("allow", "Read")
    before = log_file.read_bytes()

    real_open = builtins.open

    class FailingClose:
        def __init__(self, handle):
            self._handle = handle

        def __enter__(self):
            self._handle.__enter__()
            return self

        def __exit__(self, *exc_info):
            self._handle.__exit__(*exc_info)
            raise OSError(5, "Input/output error")

        def write(self, text):
            return self._handle.write(text)

    def failing_open(path, mode="r", *args, **kwargs):
        handle = real_open(path, mode, *args, **kwargs)
        if Path(path) == log_file and "a" in mode:
            return FailingClose(handle)
        return handle

    monkeypatch.setattr(builtins, "open", failing_open)
    unpersisted = log.append("deny", "Bash")
    monkeypatch.undo()

    assert unpersisted.index == 1
    assert log_file.read_bytes() == before
    ok, reason = verify_audit_log_file(log_file)
    assert ok, reason


def test_complete_write_then_close_failure_in_fail_closed_mode_cuts_it_back(
    tmp_path: Path, monkeypatch
) -> None:
    """Fail-closed raises on a close failure, and the fully written line still
    has to come back out: the chain never counted it, so a log that keeps it
    fails verification (#1137)."""
    import builtins

    log_file = tmp_path / "audit.jsonl"
    log = SecurityAuditLog(log_path=log_file, fail_closed=True)
    log.append("allow", "Read")
    before = log_file.read_bytes()

    real_open = builtins.open

    class FailingClose:
        def __init__(self, handle):
            self._handle = handle

        def __enter__(self):
            self._handle.__enter__()
            return self

        def __exit__(self, *exc_info):
            self._handle.__exit__(*exc_info)
            raise OSError(5, "Input/output error")

        def write(self, text):
            return self._handle.write(text)

    def failing_open(path, *args, **kwargs):
        handle = real_open(path, *args, **kwargs)
        return FailingClose(handle) if Path(path) == log_file else handle

    monkeypatch.setattr(builtins, "open", failing_open)
    with pytest.raises(AuditLogError, match="Failed to write to audit log"):
        log.append("deny", "Bash")
    monkeypatch.undo()

    assert log_file.read_bytes() == before
    ok, reason = verify_audit_log_file(log_file)
    assert ok, reason


@pytest.mark.parametrize("bad", ["false", "true", 0, 1, None, []])
def test_security_audit_rejects_non_boolean_fail_closed_issue_1259(
    tmp_path: Path, bad: object
) -> None:
    with pytest.raises(ValueError, match=r"fail_closed must be a boolean"):
        SecurityAuditLog(log_path=tmp_path / "invalid.jsonl", fail_closed=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [True, False])
def test_security_audit_accepts_boolean_fail_closed_issue_1259(value: bool) -> None:
    assert SecurityAuditLog(fail_closed=value).fail_closed is value


def test_load_existing_non_utf8_fail_closed_names_file_and_decode(
    tmp_path: Path,
) -> None:
    """A log with invalid UTF-8 must raise AuditLogError, not a raw
    UnicodeDecodeError, in fail-closed mode (#1339)."""
    log_file = tmp_path / "audit.jsonl"
    log_file.write_bytes(b"\xff\xfe not utf8\n")

    with pytest.raises(AuditLogError) as excinfo:
        SecurityAuditLog(log_path=log_file, fail_closed=True)
    message = str(excinfo.value)
    assert str(log_file) in message
    assert "UTF-8" in message


def test_load_existing_non_utf8_fail_open_warns_and_loads(
    tmp_path: Path, caplog
) -> None:
    """Fail-open mode logs a warning and continues instead of raising on
    invalid UTF-8, matching malformed-line handling (#1339)."""
    log_file = tmp_path / "audit.jsonl"
    log_file.write_bytes(b"\xff\xfe not utf8\n")

    with caplog.at_level("WARNING", logger="snagline.security_audit"):
        loaded = SecurityAuditLog(log_path=log_file, fail_closed=False)

    assert loaded.records == []
    assert "UTF-8" in caplog.text
    assert str(log_file) in caplog.text


def test_load_existing_non_utf8_after_valid_lines_keeps_prefix(
    tmp_path: Path, caplog
) -> None:
    """Invalid bytes after valid entries must not discard the readable prefix
    or lower the manifest witness in fail-open mode (#1339)."""
    log_file = tmp_path / "audit.jsonl"
    log = SecurityAuditLog(log_path=log_file)
    log.append("allow", "Read")
    log.append("deny", "Bash")
    manifest = tmp_path / "audit.jsonl.manifest"
    before = manifest.read_text(encoding="utf-8")
    log_file.write_bytes(log_file.read_bytes() + b"\xff\xfe not utf8\n")

    with caplog.at_level("WARNING", logger="snagline.security_audit"):
        loaded = SecurityAuditLog(log_path=log_file, fail_closed=False)

    assert [r.tool_name for r in loaded.records] == ["Read", "Bash"]
    assert loaded.verify() == (True, None)
    assert manifest.read_text(encoding="utf-8") == before
    assert "UTF-8" in caplog.text

    with pytest.raises(AuditLogError, match="UTF-8"):
        SecurityAuditLog(log_path=log_file, fail_closed=True)


def test_verify_audit_log_file_non_utf8_returns_false(tmp_path: Path) -> None:
    """Standalone verification returns (False, reason) on invalid UTF-8
    instead of letting UnicodeDecodeError escape (#1339)."""
    log_file = tmp_path / "audit.jsonl"
    log_file.write_bytes(b"\xff\xfe not utf8\n")

    is_valid, reason = verify_audit_log_file(log_file)
    assert is_valid is False
    assert reason is not None
    assert "UTF-8" in reason


@pytest.mark.skipif(os.name != "posix", reason="mode bits are not enforced on Windows")
def test_new_audit_log_and_manifest_are_owner_only(tmp_path: Path) -> None:
    """A newly created audit log is 0600 on POSIX, like its manifest (#1343)."""
    log_file = tmp_path / "audit.jsonl"
    log = SecurityAuditLog(log_file)
    log.append("allow", "Read")
    manifest = tmp_path / "audit.jsonl.manifest"
    assert stat.S_IMODE(log_file.stat().st_mode) == 0o600
    assert stat.S_IMODE(manifest.stat().st_mode) == 0o600
    # Appending again keeps the mode and the chain still verifies.
    log.append("deny", "Write")
    assert stat.S_IMODE(log_file.stat().st_mode) == 0o600
    ok, problem = verify_audit_log_file(log_file)
    assert ok, problem


@pytest.mark.skipif(os.name != "posix", reason="mode bits are not enforced on Windows")
def test_existing_audit_log_mode_is_left_unchanged(tmp_path: Path) -> None:
    """An existing log keeps its permissions; append does not chmod it (#1343)."""
    log_file = tmp_path / "audit.jsonl"
    log_file.touch()
    log_file.chmod(0o644)
    SecurityAuditLog(log_file).append("allow", "Read")
    assert stat.S_IMODE(log_file.stat().st_mode) == 0o644


@pytest.mark.parametrize(
    "bad_path", [123, None, ["audit.jsonl"], b"audit.jsonl", object()]
)
def test_verify_audit_log_file_rejects_invalid_path_types(bad_path: object) -> None:
    """Invalid file_path types raise ValueError naming file_path before touching disk (#1377)."""
    with pytest.raises(ValueError, match="file_path"):
        verify_audit_log_file(bad_path)  # type: ignore[arg-type]


def test_verify_audit_log_file_rejects_bytes_pathlike() -> None:
    """An os.PathLike returning bytes raises ValueError naming file_path (#1377)."""

    class _BytesPath:
        def __fspath__(self) -> bytes:
            return b"audit.jsonl"

    with pytest.raises(ValueError, match="file_path"):
        verify_audit_log_file(_BytesPath())  # type: ignore[arg-type]


def test_verify_audit_log_file_accepts_str_and_pathlike(tmp_path: Path) -> None:
    """verify_audit_log_file accepts str, Path, and custom os.PathLike[str] (#1377)."""
    log_file = tmp_path / "audit.jsonl"
    log = SecurityAuditLog(log_path=log_file)
    log.append("allow", "Read")

    class _CustomPath:
        def __init__(self, target: Path) -> None:
            self._target = target

        def __fspath__(self) -> str:
            return str(self._target)

    for candidate in (str(log_file), log_file, _CustomPath(log_file)):
        ok, reason = verify_audit_log_file(candidate)
        assert ok is True
        assert reason is None

    ok, reason = verify_audit_log_file(str(tmp_path / "missing.jsonl"))
    assert ok is False
    assert reason is not None
    assert "not found" in reason
