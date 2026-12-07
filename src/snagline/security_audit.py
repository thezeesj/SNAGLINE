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

"""Tamper-evident security authorization audit log schema.

Maintains an append-only, SHA-256 hash-chained ledger of security authorization
decisions, rule findings, and request metadata.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)

Decision = Literal["allow", "ask", "deny"]
GENESIS_HASH: str = "0" * 64
MANIFEST_SUFFIX: str = ".manifest"


def _manifest_path(log_path: Path) -> Path:
    """Sidecar witness file for an audit log: ``audit.jsonl.manifest``."""
    return log_path.with_name(log_path.name + MANIFEST_SUFFIX)


def _write_manifest(manifest_path: Path, entries: int, last_hash: str) -> None:
    """Atomically write the high-water-mark witness (entry count, last entry hash).

    A plain overwrite is not atomic: a crash mid-write would leave a manifest
    that under-reports or garbles the count, so the new content is written to a
    temporary file and renamed over the old one.
    """
    payload = json.dumps({"entries": entries, "last_hash": last_hash})
    tmp = manifest_path.with_name(manifest_path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(payload + "\n")
    os.replace(tmp, manifest_path)


def _read_manifest(manifest_path: Path) -> tuple[int, str] | None:
    """``(entries, last_hash)`` from the manifest, ``None`` when it does not exist.

    Raises :class:`ValueError` when it exists but cannot be read or parsed: a
    witness that is present and unreadable must not be silently ignored.
    """
    try:
        with open(manifest_path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError) as err:
        raise ValueError(
            f"audit log manifest {manifest_path} is unreadable: {err}"
        ) from err
    if not isinstance(data, dict):
        raise ValueError(f"audit log manifest {manifest_path} is not a JSON object")
    try:
        entries = int(data["entries"])
        last_hash = str(data["last_hash"])
    except (KeyError, TypeError, ValueError) as err:
        raise ValueError(
            f"audit log manifest {manifest_path} is malformed: {err}"
        ) from err
    return entries, last_hash


def _manifest_problem(manifest_path: Path, count: int, last_hash: str) -> str | None:
    """Why a log with ``count`` entries ending in ``last_hash`` disagrees with its
    manifest witness, or ``None`` when it agrees — or when no manifest exists, which
    keeps the chain-only guarantee (interior tampering detected, a clean tail cut not).

    More entries than the manifest records are tolerated: an append writes the
    log line before the manifest, so a crash between the two leaves the witness
    one behind, and the extra entries are still chain-verified. The next append
    or load catches the manifest up.
    """
    try:
        manifest = _read_manifest(manifest_path)
    except ValueError as err:
        return str(err)
    if manifest is None:
        return None
    entries, manifest_last = manifest
    if count < entries:
        return (
            f"Audit log truncated: the manifest records {entries} entries, "
            f"the file has {count}"
        )
    if count == entries and last_hash != manifest_last:
        return (
            f"Audit log rewritten: the manifest's entry {entries - 1} hash is "
            f"{manifest_last}, the file's is {last_hash}"
        )
    return None


class AuditLogError(Exception):
    """Raised when an audit log write or verification fails in fail-closed mode."""

    pass


@dataclass
class AuditRecord:
    """A single immutable entry in the tamper-evident authorization audit log."""

    index: int
    timestamp: str
    decision: Decision
    tool_name: str
    policy_id: str
    rule_findings: list[dict[str, Any]] = field(default_factory=list)
    request_meta: dict[str, Any] = field(default_factory=dict)
    previous_hash: str = GENESIS_HASH
    entry_hash: str = ""

    def canonical_payload(self) -> str:
        """Produce deterministic canonical JSON representation of record fields."""
        data = {
            "index": self.index,
            "timestamp": self.timestamp,
            "decision": self.decision,
            "tool_name": self.tool_name,
            "policy_id": self.policy_id,
            "rule_findings": self.rule_findings,
            "request_meta": self.request_meta,
            "previous_hash": self.previous_hash,
        }
        return json.dumps(data, sort_keys=True, separators=(",", ":"))

    def compute_hash(self) -> str:
        """Compute SHA-256 hash of the canonical payload."""
        payload = self.canonical_payload().encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Serialize record to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AuditRecord:
        """Construct record from dictionary."""
        return cls(
            index=int(data["index"]),
            timestamp=str(data["timestamp"]),
            decision=data["decision"],
            tool_name=str(data["tool_name"]),
            policy_id=str(data["policy_id"]),
            rule_findings=list(data.get("rule_findings", [])),
            request_meta=dict(data.get("request_meta", {})),
            previous_hash=str(data.get("previous_hash", GENESIS_HASH)),
            entry_hash=str(data.get("entry_hash", "")),
        )


class SecurityAuditLog:
    """Thread-safe append-only tamper-evident audit ledger."""

    def __init__(
        self,
        log_path: str | Path | None = None,
        fail_closed: bool = False,
    ) -> None:
        self.log_path = Path(log_path) if log_path else None
        self.fail_closed = fail_closed
        self._lock = threading.Lock()
        self._records: list[AuditRecord] = []
        self._last_hash = GENESIS_HASH

        if self.log_path and self.log_path.exists():
            self._load_existing()

    def _load_existing(self) -> None:
        """Load existing records from log_path and verify their hash chain.

        Malformed lines are skipped unless ``fail_closed=True``. The parsed
        records must also form an untampered chain: a history edit changes the
        hashed content while leaving the stored hashes in place, so JSON
        decoding alone cannot tell a pristine log from a rewritten one. A
        broken chain raises :class:`AuditLogError` under ``fail_closed=True``
        (tamper evidence is the ledger's purpose) and is logged but still
        loaded in the fail-open mode, exactly as malformed lines are.
        """
        if not self.log_path:
            return
        try:
            with open(self.log_path, encoding="utf-8") as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        raw = json.loads(line)
                        record = AuditRecord.from_dict(raw)
                        self._records.append(record)
                        self._last_hash = record.entry_hash
                    except Exception as err:
                        if self.fail_closed:
                            raise AuditLogError(
                                f"Malformed audit log entry at line {line_num}: {err}"
                            ) from err
        except OSError as err:
            if self.fail_closed:
                raise AuditLogError(
                    f"Failed to read audit log {self.log_path}: {err}"
                ) from err

        is_valid, fault = self.verify()
        manifest_fault: str | None = None
        if is_valid:
            # The chain is intact as far as records go; only a witness outside the
            # records can say whether the tail was cut off (#780).
            assert self.log_path is not None
            manifest_fault = _manifest_problem(
                _manifest_path(self.log_path), len(self._records), self._last_hash
            )
        if is_valid and manifest_fault is None:
            # Catch the manifest up (a crash between the log write and the manifest
            # write leaves it behind) and establish it for logs written before the
            # witness existed, so tail truncation becomes detectable from now on.
            if self.log_path:
                try:
                    _write_manifest(
                        _manifest_path(self.log_path),
                        len(self._records),
                        self._last_hash,
                    )
                except OSError as err:
                    if self.fail_closed:
                        raise AuditLogError(
                            f"Failed to write audit log manifest "
                            f"{_manifest_path(self.log_path)}: {err}"
                        ) from err
                    logger.warning(
                        "Snagline could not refresh the audit log manifest for %s (%s); "
                        "tail truncation of the log is not detectable until it is written",
                        self.log_path,
                        err,
                    )
            return
        fault = fault or manifest_fault
        if self.fail_closed:
            raise AuditLogError(
                f"Loaded audit log {self.log_path} fails chain verification: {fault}"
            )
        logger.warning(
            "Snagline audit log %s fails chain verification (%s); loading it "
            "anyway because fail_open is enabled. Call verify() on the log "
            "before trusting its history.",
            self.log_path,
            fault,
        )

    def append(
        self,
        decision: Decision,
        tool_name: str,
        policy_id: str = "default",
        rule_findings: list[dict[str, Any]] | None = None,
        request_meta: dict[str, Any] | None = None,
    ) -> AuditRecord:
        """Append an authorization decision to the audit log."""
        with self._lock:
            clean_meta = self._sanitize_meta(request_meta or {})
            clean_findings = self._sanitize_findings(rule_findings or [])

            timestamp = datetime.now(timezone.utc).isoformat()
            index = len(self._records)
            prev_hash = self._last_hash

            record = AuditRecord(
                index=index,
                timestamp=timestamp,
                decision=decision,
                tool_name=tool_name,
                policy_id=policy_id,
                rule_findings=clean_findings,
                request_meta=clean_meta,
                previous_hash=prev_hash,
            )
            record.entry_hash = record.compute_hash()

            if self.log_path:
                try:
                    self.log_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(self.log_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(record.to_dict()) + "\n")
                except OSError as err:
                    if self.fail_closed:
                        raise AuditLogError(
                            f"Failed to write to audit log {self.log_path}: {err}"
                        ) from err

            self._records.append(record)
            self._last_hash = record.entry_hash

            # Witness how many entries exist, so a later tail cut is detectable
            # (#780). Written after the log line: a crash in between leaves the
            # witness one behind, which the next append or load repairs.
            if self.log_path:
                try:
                    _write_manifest(
                        _manifest_path(self.log_path),
                        len(self._records),
                        self._last_hash,
                    )
                except OSError as err:
                    if self.fail_closed:
                        raise AuditLogError(
                            f"Failed to write audit log manifest "
                            f"{_manifest_path(self.log_path)}: {err}"
                        ) from err
                    logger.warning(
                        "Snagline could not write the audit log manifest for %s (%s); "
                        "tail truncation of the log is not detectable until it is written",
                        self.log_path,
                        err,
                    )
            return record

    @staticmethod
    def _sanitize_meta(meta: dict[str, Any]) -> dict[str, Any]:
        """Redact sensitive credentials, authorization tokens, and secrets from meta."""
        sanitized: dict[str, Any] = {}
        for k, v in meta.items():
            k_lower = str(k).lower()
            if any(
                s in k_lower
                for s in ("token", "secret", "password", "key", "auth", "credential")
            ):
                sanitized[k] = "[REDACTED]"
            elif isinstance(v, dict):
                sanitized[k] = SecurityAuditLog._sanitize_meta(v)
            else:
                sanitized[k] = v
        return sanitized

    @staticmethod
    def _sanitize_findings(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Sanitize findings to ensure raw secrets or credentials are not preserved."""
        cleaned = []
        for f in findings:
            item = dict(f)
            if "raw" in item:
                del item["raw"]
            cleaned.append(item)
        return cleaned

    def verify(self) -> tuple[bool, str | None]:
        """Verify the integrity of the hash chain across all records."""
        with self._lock:
            expected_prev = GENESIS_HASH
            for i, record in enumerate(self._records):
                if record.index != i:
                    return (
                        False,
                        f"Broken sequence index at entry {i}: expected {i}, got {record.index}",
                    )
                if record.previous_hash != expected_prev:
                    return False, (
                        f"Hash chain broken at entry {i}: expected previous_hash {expected_prev}, "
                        f"got {record.previous_hash}"
                    )
                computed = record.compute_hash()
                if record.entry_hash != computed:
                    return False, (
                        f"Tampered content at entry {i}: recorded hash {record.entry_hash} "
                        f"does not match computed hash {computed}"
                    )
                expected_prev = record.entry_hash
            return True, None

    @property
    def records(self) -> list[AuditRecord]:
        """Return copy of recorded entries."""
        with self._lock:
            return list(self._records)


def verify_audit_log_file(file_path: str | Path) -> tuple[bool, str | None]:
    """Standalone utility to verify hash-chain integrity of an audit log file on disk.

    Blank lines are tolerated (they are by :class:`SecurityAuditLog`'s loader
    too) and are not counted as records, so a file the loader accepts verifies
    with the same verdict as an in-memory :meth:`SecurityAuditLog.verify`.

    When the sidecar manifest witness exists (``<file>.manifest``, written by
    :class:`SecurityAuditLog` after every append and load), the file is also
    checked against it: a log shorter than its manifest — a cut tail, the
    easiest way to erase recent entries — or whose last entry hash differs
    from the manifest's fails verification (#780). A log with more entries
    than its manifest verifies: an append writes the log line before the
    manifest, so a crash between the two leaves the witness one behind. A log
    with no manifest keeps the chain-only guarantee: interior tampering is
    detected, a clean tail cut is not.
    """
    path = Path(file_path)
    if not path.exists():
        return False, f"Audit log file not found: {path}"

    expected_prev = GENESIS_HASH
    try:
        with open(path, encoding="utf-8") as f:
            # Count records, not physical lines: a blank line is legal fill the
            # loader skips, but ``enumerate(f)`` would charge every subsequent
            # record with it and report phantom broken indexes.
            record_num = 0
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    record = AuditRecord.from_dict(data)
                except Exception as err:
                    return False, f"Malformed JSON at line {line_num}: {err}"

                if record.index != record_num:
                    return (
                        False,
                        f"Broken index at line {line_num}: expected {record_num}, got {record.index}",
                    )
                if record.previous_hash != expected_prev:
                    return False, (
                        f"Broken chain link at line {line_num}: expected previous {expected_prev}, "
                        f"got {record.previous_hash}"
                    )
                computed = record.compute_hash()
                if record.entry_hash != computed:
                    return False, (
                        f"Hash mismatch at line {line_num}: computed {computed}, "
                        f"recorded {record.entry_hash}"
                    )
                expected_prev = record.entry_hash
                record_num += 1
        problem = _manifest_problem(_manifest_path(path), record_num, expected_prev)
        if problem:
            return False, problem
        return True, None
    except OSError as err:
        return False, f"Failed reading audit log: {err}"
