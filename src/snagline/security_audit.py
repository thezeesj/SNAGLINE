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

import contextlib
import hashlib
import json
import logging
import os
import re
import tempfile
import threading
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from snagline.secret_security import SecretMatch, SecretRuleFn, redact_secrets

logger = logging.getLogger(__name__)

Decision = Literal["allow", "ask", "deny"]
GENESIS_HASH: str = "0" * 64
MANIFEST_SUFFIX: str = ".manifest"

#: Key names whose whole value is replaced before persistence.
_SENSITIVE_KEY_PARTS: tuple[str, ...] = (
    "token",
    "secret",
    "password",
    "passwd",
    "auth",
    "credential",
    "cookie",
)

#: Compound names that end in ``key`` and carry a credential. A bare ``key``
#: only counts as a whole word, so ``monkey`` and ``keyboard`` stay readable.
_SENSITIVE_KEY_COMPOUNDS: tuple[str, ...] = (
    "apikey",
    "accesskey",
    "privatekey",
    "signingkey",
    "encryptionkey",
    "sshkey",
    "sessionkey",
    "masterkey",
    "passkey",
)

_NAME = r"(?:token|secret|passw(?:or)?d|api[_-]?key|credential)"
_QUOTE_OR_END = r"[\"']?"
#: A value after ``=``/``:``: double-quoted, single-quoted, or one bare word.
_VALUE = r"(?:\"([^\"]+)\"|'([^']+)'|([^\s\"';&|,]+))"

#: Credential shapes the audit log masks on top of the built-in secret
#: patterns of :mod:`snagline.secret_security`. These have no prefix of their
#: own (an opaque token after ``Bearer``, a password after ``curl -u user:``),
#: so only their surroundings mark them, and a request's ``resource`` is where
#: they travel for shell and HTTP tools (#778). Each pattern's first matching
#: group is the credential; the text around it is kept for the operator.
_AUDIT_CREDENTIAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "authorization_header",
        re.compile(
            r"(?i)\b(?:proxy-)?authorization" + _QUOTE_OR_END + r"\s*[:=]\s*[\"']?"
            r"(?:(?:bearer|basic|token|digest|negotiate|ntlm)\s+([^\s\"',;]+)"
            r"|([^\s\"',;]{8,}))"
        ),
    ),
    (
        "bearer_token",
        re.compile(r"(?i)\bbearer\s+([A-Za-z0-9._~+/=-]{8,})"),
    ),
    (
        "api_key_header",
        re.compile(
            r"(?i)\b(?:x-[a-z0-9-]*(?:key|token|secret|auth)[a-z0-9-]*|api-?key)"
            + _QUOTE_OR_END
            + r"\s*:\s*[\"']?([^\s\"',;]+)"
        ),
    ),
    (
        "cookie",
        re.compile(
            r"(?i)\b(?:set-)?cookie" + _QUOTE_OR_END + r"\s*[:=]\s*[\"']?"
            r"([^\"'\r\n]+)"
        ),
    ),
    (
        "cookie_flag",
        re.compile(r"(?:^|\s)(?:-b|--cookie)(?:\s+|=)[\"']?([^\s\"']*=[^\s\"']*)"),
    ),
    (
        "cli_user_password",
        re.compile(
            r"(?:^|\s)(?:--proxy-user|--user|-U|-u)(?:\s*=\s*|\s+)?"
            r"(?:\"[^\":]*:([^\"]*)\"|'[^':]*:([^']*)'|[^\s:\"']+:([^\s\"']+))"
        ),
    ),
    (
        "url_userinfo",
        re.compile(r"\b[a-z][a-z0-9+.-]*://[^:\s/@\"']+:([^@\s/\"']+)@"),
    ),
)

#: ``NAME=value``, ``"name": "value"`` and ``--name value`` forms.
_ASSIGNMENT = re.compile(
    r"(?i)(?<![A-Za-z0-9])(?P<name>[a-z0-9_]*"
    + _NAME
    + r"[a-z0-9_]*)"
    + _QUOTE_OR_END
    + r"\s*=\s*"
    + _VALUE
)
_JSON_PAIR = re.compile(
    r"(?i)[\"'](?P<name>[a-z0-9_.-]*" + _NAME + r"[a-z0-9_.-]*)[\"']\s*:\s*" + _VALUE
)
_FLAG = re.compile(
    r"(?i)(?:^|\s)--(?P<name>[a-z0-9_-]*" + _NAME + r"[a-z0-9_-]*)"
    r"(?:\s*=\s*|\s+)(?!-)" + _VALUE
)


def _is_count_name(name: str) -> bool:
    """``max_tokens``-style names hold a number of tokens, not a credential."""
    return bool(re.search(r"(?i)tokens\b", name))


def _named_credential_rule(text: str) -> list[SecretMatch]:
    """Mask the value of a variable, JSON field or flag named like a credential."""
    hits: list[SecretMatch] = []
    for pattern in (_ASSIGNMENT, _JSON_PAIR, _FLAG):
        for match in pattern.finditer(text):
            group = next((i for i in (2, 3, 4) if match.group(i)), None)
            if group is None:
                continue
            value = match.group(group)
            if _is_count_name(match.group("name")) and value.isdigit():
                continue
            hits.append(
                SecretMatch(
                    rule_id="credential_variable",
                    severity="critical",
                    start=match.start(group),
                    end=match.end(group),
                    raw_secret=value,
                    match_type="Credential in audit metadata",
                )
            )
    return hits


def _pattern_rule(rule_id: str, pattern: re.Pattern[str]) -> SecretRuleFn:
    """A secret rule that masks the first group of ``pattern`` that matched."""

    def rule(text: str) -> list[SecretMatch]:
        hits: list[SecretMatch] = []
        for match in pattern.finditer(text):
            group = next(
                (i for i in range(1, pattern.groups + 1) if match.group(i)), None
            )
            if group is None:
                continue
            hits.append(
                SecretMatch(
                    rule_id=rule_id,
                    severity="critical",
                    start=match.start(group),
                    end=match.end(group),
                    raw_secret=match.group(group),
                    match_type="Credential in audit metadata",
                )
            )
        return hits

    return rule


_AUDIT_RULES: tuple[tuple[str, SecretRuleFn], ...] = (
    *(
        (rule_id, _pattern_rule(rule_id, pattern))
        for rule_id, pattern in _AUDIT_CREDENTIAL_PATTERNS
    ),
    ("credential_variable", _named_credential_rule),
)


def _is_sensitive_key(key: Any) -> bool:
    text = str(key)
    # Split camelCase and separators: "apiKey" and "api_key" give "api", "key".
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text).lower()
    words = re.split(r"[^a-z0-9]+", spaced)
    if "key" in words or "keys" in words:
        return True
    flat = "".join(words)
    return any(part in flat for part in _SENSITIVE_KEY_PARTS) or any(
        part in flat for part in _SENSITIVE_KEY_COMPOUNDS
    )


# Nesting deeper than this is masked whole, so a pathological request cannot
# exhaust the Python stack inside append() and drop the decision from the ledger.
_MAX_REDACT_DEPTH = 64


def _sanitize_mapping(
    mapping: dict[Any, Any],
    *,
    drop: frozenset[str] = frozenset(),
    keep: frozenset[str] = frozenset(),
    depth: int = 0,
) -> dict[Any, Any]:
    """Mask a mapping: sensitive keys wholesale, every other value by content.

    Keys in ``drop`` are left out. Keys in ``keep`` are written as they are,
    for fields that name what a record is about rather than carry a secret.
    """
    sanitized: dict[Any, Any] = {}
    for k, v in mapping.items():
        if k in drop:
            continue
        if k in keep:
            sanitized[k] = v
        elif _is_sensitive_key(k):
            sanitized[k] = "[REDACTED]"
        else:
            sanitized[k] = _redact_value(v, depth + 1)
    return sanitized


def _redact_value(value: Any, depth: int = 0) -> Any:
    """Mask every credential a value carries, however deeply it is nested.

    Strings are scanned for the built-in secret patterns and the audit
    patterns above. Mappings go through the key-name check as well, and lists
    and tuples are walked item by item, so a secret inside
    ``{"headers": [{"authorization": ...}]}`` is masked too. A value nested
    deeper than ``_MAX_REDACT_DEPTH`` is masked whole.
    """
    if isinstance(value, str):
        return redact_secrets(value, extra_rules=_AUDIT_RULES)
    if not isinstance(value, (dict, list, tuple)):
        return value
    if depth > _MAX_REDACT_DEPTH:
        return "[REDACTED:too_deep]"
    if isinstance(value, dict):
        return _sanitize_mapping(value, depth=depth)
    if isinstance(value, list):
        return [_redact_value(item, depth + 1) for item in value]
    return tuple(_redact_value(item, depth + 1) for item in value)


def _manifest_path(log_path: Path) -> Path:
    """Sidecar witness file for an audit log: ``audit.jsonl.manifest``."""
    return log_path.with_name(log_path.name + MANIFEST_SUFFIX)


def _write_manifest(manifest_path: Path, entries: int, last_hash: str) -> None:
    """Atomically write the high-water-mark witness (entry count, last entry hash).

    A plain overwrite is not atomic: a crash mid-write would leave a manifest
    that under-reports or garbles the count, so the new content is written to a
    temporary file and renamed over the old one. The temporary file is created
    with :func:`tempfile.mkstemp`, never following a path an attacker could have
    placed (a symlink at a predictable name), and is removed when the rename
    fails.
    """
    payload = json.dumps({"entries": entries, "last_hash": last_hash}) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        dir=manifest_path.parent, prefix=manifest_path.name + ".", suffix=".tmp"
    )
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
        os.replace(tmp, manifest_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


_HEX = frozenset("0123456789abcdef")


def _read_manifest(manifest_path: Path) -> tuple[int, str] | None:
    """``(entries, last_hash)`` from the manifest, ``None`` when it does not exist.

    Raises :class:`ValueError` when it exists but cannot be read, parsed or
    validated: a witness that is present and unreadable must not be silently
    ignored, and a count that is negative, fractional or boolean — or a hash
    that is not 64 lowercase hex characters — is not a witness this code wrote.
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
    entries = data.get("entries")
    last_hash = data.get("last_hash")
    if isinstance(entries, bool) or not isinstance(entries, int) or entries < 0:
        raise ValueError(
            f"audit log manifest {manifest_path} is malformed: entries {entries!r} "
            "is not a non-negative integer"
        )
    if (
        not isinstance(last_hash, str)
        or len(last_hash) != 64
        or any(c not in _HEX for c in last_hash)
    ):
        raise ValueError(
            f"audit log manifest {manifest_path} is malformed: last_hash "
            f"{last_hash!r} is not a 64-character hex hash"
        )
    return entries, last_hash


def _manifest_problem(
    manifest: tuple[int, str] | None, count: int, hash_at: Callable[[int], str]
) -> str | None:
    """Why a log of ``count`` entries disagrees with its ``manifest`` witness, or
    ``None`` when it agrees — or when no manifest exists, which keeps the
    chain-only guarantee (interior tampering detected, a clean tail cut not).

    ``hash_at(i)`` is the entry hash at index ``i``. The entry the manifest's
    count points at must still carry the manifest's hash, however many entries
    follow it: a tail cut that re-appends fresh, correctly chained entries can
    match the count, but the entry at the witnessed position is not the one the
    witness recorded. A log with more entries than the manifest records agrees
    as long as that position matches — an append writes the log line before the
    manifest, so a crash between the two leaves the witness behind, and the
    extra entries are still chain-verified.
    """
    if manifest is None:
        return None
    entries, manifest_last = manifest
    if count < entries:
        return (
            f"Audit log truncated: the manifest records {entries} entries, "
            f"the log has {count}"
        )
    # The position the manifest's count points at — the entry before the first,
    # for a witness taken while the log was still empty, is the genesis hash.
    witnessed = GENESIS_HASH if entries == 0 else hash_at(entries - 1)
    if witnessed != manifest_last:
        return (
            f"Audit log rewritten: the manifest's entry {entries - 1} hash is "
            f"{manifest_last}, the log's is {witnessed}"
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
        """Construct a record from a parsed log line, validating its fields.

        A log line is untrusted input. The old loader coerced it into place:
        a boolean ``index`` became 1, a numeric ``timestamp`` became ``"1"``,
        ``tool_name: null`` became ``"None"``, and an invalid ``decision`` was
        accepted, so a malformed line loaded as a record instead of failing
        verification loudly. Validate here, like the baseline counts/moments
        loaders, so the failure names the field (issue #1165).
        """
        if not isinstance(data, dict):
            raise ValueError(
                f"audit record must be a JSON object; got {type(data).__name__}"
            )
        index = data.get("index")
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError(f"audit record index must be an integer; got {index!r}")
        timestamp = data.get("timestamp")
        if not isinstance(timestamp, str):
            raise ValueError(
                f"audit record timestamp must be a string; got {timestamp!r}"
            )
        decision = data.get("decision")
        if decision not in ("allow", "ask", "deny"):
            raise ValueError(
                f"audit record decision must be one of 'allow', 'ask', 'deny'; "
                f"got {decision!r}"
            )
        tool_name = data.get("tool_name")
        if not isinstance(tool_name, str):
            raise ValueError(
                f"audit record tool_name must be a string; got {tool_name!r}"
            )
        policy_id = data.get("policy_id")
        if not isinstance(policy_id, str):
            raise ValueError(
                f"audit record policy_id must be a string; got {policy_id!r}"
            )
        rule_findings = data.get("rule_findings", [])
        if not isinstance(rule_findings, list):
            raise ValueError(
                f"audit record rule_findings must be a list; got {rule_findings!r}"
            )
        request_meta = data.get("request_meta", {})
        if not isinstance(request_meta, dict):
            raise ValueError(
                f"audit record request_meta must be a mapping; got {request_meta!r}"
            )
        previous_hash = data.get("previous_hash", GENESIS_HASH)
        if not isinstance(previous_hash, str):
            raise ValueError(
                f"audit record previous_hash must be a string; got {previous_hash!r}"
            )
        entry_hash = data.get("entry_hash", "")
        if not isinstance(entry_hash, str):
            raise ValueError(
                f"audit record entry_hash must be a string; got {entry_hash!r}"
            )
        return cls(
            index=index,
            timestamp=timestamp,
            decision=decision,
            tool_name=tool_name,
            policy_id=policy_id,
            rule_findings=rule_findings,
            request_meta=request_meta,
            previous_hash=previous_hash,
            entry_hash=entry_hash,
        )


class SecurityAuditLog:
    """Thread-safe append-only tamper-evident audit ledger."""

    def __init__(
        self,
        log_path: str | Path | None = None,
        fail_closed: bool = False,
    ) -> None:
        if not isinstance(fail_closed, bool):
            raise ValueError(
                f"fail_closed must be a boolean; got {type(fail_closed).__name__}"
            )
        if log_path is not None and not isinstance(log_path, (str, os.PathLike)):
            raise ValueError(
                "log_path must be None, a string or an os.PathLike; "
                f"got {type(log_path).__name__}"
            )
        self.log_path = Path(log_path) if log_path else None
        if self.log_path and self.log_path.name.endswith(MANIFEST_SUFFIX):
            # `audit.jsonl.manifest` is the witness of `audit.jsonl`; a log at
            # that path would have its own witness collide with it (#780).
            raise ValueError(
                f"audit log path {self.log_path} ends with {MANIFEST_SUFFIX}, "
                "which is reserved for the manifest witness"
            )
        self.fail_closed = fail_closed
        self._lock = threading.Lock()
        self._records: list[AuditRecord] = []
        self._last_hash = GENESIS_HASH

        if self.log_path and self.log_path.exists():
            self._load_existing()
        elif self.log_path:
            self._check_orphaned_manifest(self.log_path)

    def _check_orphaned_manifest(self, log_path: Path) -> None:
        """A manifest whose log is gone is evidence the log was deleted.

        The witness is left in place (an append never lowers it), so the
        deletion stays visible to verification; starting an empty log on top of
        it silently would erase exactly the record the witness keeps (#780).
        """
        try:
            manifest = _read_manifest(_manifest_path(log_path))
        except ValueError as err:
            fault: str | None = str(err)
        else:
            fault = (
                f"the audit log {log_path} is missing while its manifest "
                f"records {manifest[0]} entries"
                if manifest is not None
                else None
            )
        if fault is None:
            return
        if self.fail_closed:
            raise AuditLogError(f"Audit log integrity fault at startup: {fault}")
        logger.warning(
            "Snagline audit log integrity fault: %s; starting an empty log "
            "anyway because fail_open is enabled. Delete the manifest too if "
            "the log was removed on purpose.",
            fault,
        )

    def _load_existing(self) -> None:
        """Load existing records from log_path and verify their hash chain.

        Malformed lines are skipped unless ``fail_closed=True``. A line that
        is not valid UTF-8 is treated the same way. The parsed records must
        also form an untampered chain: a history edit changes the hashed
        content while leaving the stored hashes in place, so JSON decoding
        alone cannot tell a pristine log from a rewritten one. A broken chain
        raises :class:`AuditLogError` under ``fail_closed=True`` (tamper
        evidence is the ledger's purpose) and is logged but still loaded in
        the fail-open mode, exactly as malformed lines are.
        """
        if not self.log_path:
            return
        try:
            with open(self.log_path, "rb") as f:
                for line_num, raw_line in enumerate(f, 1):
                    try:
                        line = raw_line.decode("utf-8").strip()
                    except UnicodeDecodeError as err:
                        if self.fail_closed:
                            raise AuditLogError(
                                f"Failed to decode audit log {self.log_path} as UTF-8: {err}"
                            ) from err
                        logger.warning(
                            "Snagline audit log %s is not valid UTF-8 (%s); "
                            "skipping the undecodable line and continuing "
                            "because fail_open is enabled.",
                            self.log_path,
                            err,
                        )
                        continue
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
        if is_valid:
            # Catch the manifest up (a crash between the log write and the
            # manifest write leaves it behind) and establish it for logs written
            # before the witness existed, without ever lowering a higher one.
            self._refresh_manifest()
            return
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

    def _refresh_manifest(self) -> None:
        """Publish the current state as the manifest witness, never lowering it.

        A witness that already records at least as many entries as this log
        holds is left exactly as it is: lowering it (an append onto a truncated
        prefix, a load of a rewritten file) would erase the very discrepancy it
        witnesses. An unreadable manifest is left in place for the same reason.
        """
        if not self.log_path:
            return
        manifest_path = _manifest_path(self.log_path)
        try:
            existing = _read_manifest(manifest_path)
        except ValueError:
            return  # verification already flags it; do not paper over it
        if existing is not None and existing[0] >= len(self._records):
            return
        try:
            _write_manifest(manifest_path, len(self._records), self._last_hash)
        except OSError as err:
            if self.fail_closed:
                raise AuditLogError(
                    f"Failed to write audit log manifest {manifest_path}: {err}"
                ) from err
            logger.warning(
                "Snagline could not write the audit log manifest for %s (%s); "
                "tail truncation of the log is not detectable until it is written",
                self.log_path,
                err,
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
        # An invalid decision or blank identifier would be persisted and later
        # verified as a valid record, breaking the Decision contract the type
        # annotation promises. Reject them before writing anything (#1164).
        if decision not in ("allow", "ask", "deny"):
            raise ValueError(
                f"decision={decision!r} is not a decision; "
                "expected one of 'allow', 'ask', 'deny'"
            )
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise ValueError(f"tool_name must be a non-empty string; got {tool_name!r}")
        if not isinstance(policy_id, str) or not policy_id.strip():
            raise ValueError(f"policy_id must be a non-empty string; got {policy_id!r}")
        # Audit metadata is persisted straight into the ledger. Reject the
        # wrong shapes here rather than inside the sanitizers, so a bad call
        # fails with a field-specific ValueError before any record is written
        # instead of leaking an AttributeError or storing an empty fallback
        # (#1204).
        if request_meta is not None and not isinstance(request_meta, Mapping):
            raise ValueError(
                "request_meta must be a mapping or None; "
                f"got {type(request_meta).__name__}"
            )
        if rule_findings is not None and not isinstance(rule_findings, (list, tuple)):
            raise ValueError(
                "rule_findings must be a list of mappings or None; "
                f"got {type(rule_findings).__name__}"
            )
        findings_items = [] if rule_findings is None else list(rule_findings)
        for item in findings_items:
            if not isinstance(item, Mapping):
                raise ValueError(
                    f"rule_findings items must be mappings; got {type(item).__name__}"
                )
        meta = dict(request_meta) if request_meta is not None else {}
        findings = [dict(item) for item in findings_items]
        with self._lock:
            clean_meta = self._sanitize_meta(meta)
            clean_findings = self._sanitize_findings(findings)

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

            # Witness how many entries exist, so a later tail cut is detectable
            # (#780). Only the log line's successful write may be witnessed: a
            # record that never reached the disk would make the manifest count
            # an entry the log does not hold, and the next verification would
            # report a truncation that never happened. The witness is written
            # after the log line, so a crash in between leaves it behind — the
            # next append or load repairs it, and it is never lowered.
            persisted = True
            if self.log_path:
                start_size: int | None = None
                try:
                    self.log_path.parent.mkdir(parents=True, exist_ok=True)
                    start_size = (
                        self.log_path.stat().st_size if self.log_path.exists() else 0
                    )
                    # Create the log owner-only on POSIX: it records tool
                    # names, policy ids and decisions, so other local users
                    # must not read it on a shared host. The mode applies
                    # only when the file is created; an existing log keeps
                    # the permissions it already has, rather than being
                    # chmodded silently. On Windows the mode bits are not
                    # enforced and the same call is safe (#1343).
                    with contextlib.suppress(FileExistsError):
                        os.close(
                            os.open(
                                self.log_path,
                                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                                0o600,
                            )
                        )
                    with open(self.log_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(record.to_dict()) + "\n")
                except OSError as err:
                    persisted = False
                    # The flush at close can put part of the line on disk before
                    # it fails (ENOSPC, EIO), so a failed append can leave half a
                    # line behind. Cut the file back to the size it had before
                    # the write: the next append would otherwise extend that half
                    # line, and verification rejects a log it cannot parse
                    # (#1137).
                    restored = self._cut_back_to(start_size, err)
                    if self.fail_closed:
                        raise AuditLogError(
                            f"Failed to write to audit log {self.log_path}: {err}"
                        ) from err
                    logger.warning(
                        "Snagline audit log %s: the append failed (%s), so the "
                        "decision is not in the audit trail%s.",
                        self.log_path,
                        err,
                        ""
                        if restored
                        else " and the log tail could not be cut back; repair it "
                        "before the next verification",
                    )

            if not persisted:
                # Fail-open: the caller keeps the decision, but the record never
                # reached the disk, so it must not move the chain the next
                # persisted record continues. Keeping it in `_records` would give
                # the next record an index the log file does not hold, and
                # verification would report a broken chain (#1137).
                return record

            self._records.append(record)
            self._last_hash = record.entry_hash

            if self.log_path:
                self._refresh_manifest()
            return record

    def _cut_back_to(self, start_size: int | None, err: OSError) -> bool:
        """Restore the log to the size it had before a failed append.

        Returns ``False`` when the tail could not be cut back, so the caller can
        say so: a half-written line left in place is what makes the whole log
        unreadable, and it is worse than the append that failed.
        """
        if start_size is None or not self.log_path:
            return True
        try:
            if self.log_path.exists():
                os.truncate(self.log_path, start_size)
        except OSError as trunc_err:
            logger.warning(
                "Snagline could not cut audit log %s back to %d bytes after a "
                "failed append (%s): %s",
                self.log_path,
                start_size,
                err,
                trunc_err,
            )
            return False
        return True

    @staticmethod
    def _sanitize_meta(meta: dict[str, Any]) -> dict[str, Any]:
        """Redact credentials from request metadata before it is persisted.

        A value under a key whose name marks it as sensitive is replaced whole.
        Every other value is scanned, at any depth of dicts, lists and tuples,
        and each credential it carries is masked: the policy engine records the
        request's ``resource``, which for shell, HTTP and database tools is
        exactly where secrets travel (#778).
        """
        return _sanitize_mapping(meta)

    @staticmethod
    def _sanitize_findings(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Sanitize findings to ensure raw secrets or credentials are not preserved.

        The ``raw`` field is dropped, and the other values are scanned like
        request metadata, since a rule's reason may quote the request. The
        ``tool_name`` and ``action`` fields are kept as they are, so a finding
        still says which tool and action it was about.
        """
        return [
            _sanitize_mapping(
                f, drop=frozenset({"raw"}), keep=frozenset({"tool_name", "action"})
            )
            for f in findings
        ]

    def verify(self) -> tuple[bool, str | None]:
        """Verify the integrity of the hash chain, and of the witness when there is one.

        The chain check covers the in-memory records: interior edits, reorders
        and deletions break it. When the log has a manifest witness, the records
        are also checked against it, so a chain-valid prefix loaded from a
        truncated or rewritten file fails exactly as
        :func:`verify_audit_log_file` fails on the same file (#780). A log
        written before the witness existed keeps the chain-only guarantee.
        """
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
            if self.log_path is None:
                return True, None
            try:
                manifest = _read_manifest(_manifest_path(self.log_path))
            except ValueError as err:
                return False, str(err)
            problem = _manifest_problem(
                manifest,
                len(self._records),
                lambda i: self._records[i].entry_hash,
            )
            if problem is not None:
                return False, problem
            return True, None

    @property
    def records(self) -> list[AuditRecord]:
        """Return copy of recorded entries."""
        with self._lock:
            return list(self._records)


def verify_audit_log_file(file_path: str | os.PathLike[str]) -> tuple[bool, str | None]:
    """Standalone utility to verify hash-chain integrity of an audit log file on disk.

    Blank lines are tolerated (they are by :class:`SecurityAuditLog`'s loader
    too) and are not counted as records, so a file the loader accepts verifies
    with the same verdict as an in-memory :meth:`SecurityAuditLog.verify`.

    When the sidecar manifest witness exists (``<file>.manifest``, written by
    :class:`SecurityAuditLog` after every append and load), the file is also
    checked against it, and the manifest is read before the log: an append that
    lands between the two readings only grows the log, which the check
    tolerates, while the opposite order would compare a log from before the
    append with a manifest from after it and report a truncation that never
    happened (#780):

    - fewer entries than the manifest records — a cut tail, the easiest way to
      erase recent entries — fails with ``Audit log truncated``;
    - an entry at the position the manifest's count points at whose hash is not
      the manifest's — the tail cut and replaced with fresh, correctly chained
      entries — fails with ``Audit log rewritten``;
    - a manifest that exists but cannot be parsed or validated fails
      verification: a witness present but unreadable must not be ignored.

    A log with no manifest keeps the chain-only guarantee: interior tampering
    is detected, a clean tail cut is not.
    """
    if not isinstance(file_path, (str, os.PathLike)):
        raise ValueError(
            "file_path must be a string or an os.PathLike; "
            f"got {type(file_path).__name__}"
        )
    fspath = os.fspath(file_path)
    if not isinstance(fspath, str):
        raise ValueError(
            "file_path must be a string or an os.PathLike[str]; "
            f"got {type(fspath).__name__}"
        )
    path = Path(fspath)
    if not path.exists():
        return False, f"Audit log file not found: {path}"

    try:
        manifest = _read_manifest(_manifest_path(path))
    except ValueError as err:
        return False, str(err)

    expected_prev = GENESIS_HASH
    try:
        with open(path, encoding="utf-8") as f:
            # Count records, not physical lines: a blank line is legal fill the
            # loader skips, but ``enumerate(f)`` would charge every subsequent
            # record with it and report phantom broken indexes.
            record_num = 0
            hashes: list[str] = []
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
                hashes.append(record.entry_hash)
                record_num += 1
        problem = _manifest_problem(manifest, record_num, lambda i: hashes[i])
        if problem:
            return False, problem
        return True, None
    except OSError as err:
        return False, f"Failed reading audit log: {err}"
    except UnicodeDecodeError as err:
        return False, f"Failed decoding audit log as UTF-8: {err}"
