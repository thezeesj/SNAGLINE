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

"""Data Loss Prevention (DLP) checks for outbound tool payloads (issue #641).

Inspects content and structured parameters supplied to outbound tool requests
(such as network egress, API requests, emails, messages, or external writes)
for personal identifiers (PII), payment card information, and sensitive data.

Design constraints
------------------
* Deterministic: same payload and config always produce the exact same findings.
* Safe reporting: findings carry a SHA-256 value signature and redacted snippet.
  The detected raw sensitive values are never logged or exposed.
* In-process inspection: evaluates only content explicitly passed to the tool
  request. It does not provide network-level packet capture or packet inspection.
* Decoupled: operates independently of monitoring and general authorization.

LIMITATIONS / known boundary classes
------------------------------------
1. In-process scope: this detector only inspects payload content explicitly
   passed to tool requests. It cannot inspect raw OS socket traffic, encrypted
   TLS streams below the application layer, or side-channel data.
2. Encoded data: base64, compressed, or custom-obfuscated data will not match
   plaintext patterns unless decoded prior to inspection.
3. Natural false positives: numeric sequences or identifiers resembling credit
   card or SSN patterns may trigger warnings. High-confidence rules (like credit
   cards) apply checksum validation (Luhn algorithm) to minimize noise.
"""

from __future__ import annotations

import codecs
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from snagline._authorization import RuleRequest, RuleVerdict, _is_truncated
from snagline.events import make_signature

DlpSeverity = Literal["info", "warning", "critical"]

_SEVERITY_RANK: dict[DlpSeverity, int] = {
    "info": 0,
    "warning": 1,
    "critical": 2,
}


@dataclass(frozen=True, slots=True)
class DlpMatch:
    """Internal representation of a matched DLP span."""

    rule_id: str
    severity: DlpSeverity
    start: int
    end: int
    raw_value: str
    redacted_value: str
    match_type: str
    value_signature: str = ""


DlpRuleFn = Callable[[str], list[DlpMatch]]


@dataclass(frozen=True, slots=True)
class DlpFinding:
    """One structured hit from data loss prevention inspection.

    ``value_signature`` is a SHA-256 digest suitable for audit trails.
    The raw sensitive value is never retained on findings to preserve
    the privacy invariant.
    """

    rule_id: str
    severity: DlpSeverity
    reason: str
    value_signature: str
    redacted_value: str
    path: str = ""


@dataclass(frozen=True, slots=True)
class DlpSecurityConfig:
    """Configuration for Data Loss Prevention inspection.

    ``enabled_rules``:
        None selects all available rules. A frozenset restricts to those rule
        IDs, including ``secret:<id>`` identifiers when ``include_secrets`` is
        enabled.
    ``disabled_rules``:
        Always subtracted after enabled_rules.
    ``severity_overrides``:
        Optional per-rule severity replacement.
    ``min_severity``:
        Findings below this level are ignored by :func:`as_authorize_rule`.
    ``decision``:
        Verdict an authorize rule emits when at least one finding survives
        the severity filter (deny or ask).
    ``include_secrets``:
        Whether to run credential detection patterns alongside PII patterns.
    """

    enabled_rules: frozenset[str] | None = None
    disabled_rules: frozenset[str] = frozenset()
    severity_overrides: Mapping[str, DlpSeverity] = field(default_factory=dict)
    min_severity: DlpSeverity = "warning"
    decision: Literal["ask", "deny"] = "deny"
    include_secrets: bool = True

    def __post_init__(self) -> None:
        if self.min_severity not in _SEVERITY_RANK:
            raise ValueError(
                f"invalid min_severity {self.min_severity!r}; "
                f"must be one of {sorted(_SEVERITY_RANK)}"
            )
        if self.decision not in ("ask", "deny"):
            raise ValueError(
                f"invalid decision {self.decision!r}; must be 'ask' or 'deny'"
            )
        for rule_id, sev in self.severity_overrides.items():
            if sev not in _SEVERITY_RANK:
                raise ValueError(
                    f"invalid severity override {sev!r} for rule {rule_id!r}; "
                    f"must be one of {sorted(_SEVERITY_RANK)}"
                )
        # Unknown rule ids silently turn DLP into a no-op (a typo in
        # enabled_rules disables every detection; a typo in disabled_rules
        # or an override key is ignored). Reject them loudly like the
        # declarative policy path does (issue #927).
        valid_ids = _valid_dlp_rule_ids()
        for label, ids in (
            ("enabled_rules", self.enabled_rules),
            ("disabled_rules", self.disabled_rules),
            ("severity_overrides", frozenset(self.severity_overrides)),
        ):
            if ids is None:
                continue
            unknown = set(ids) - valid_ids
            if unknown:
                raise ValueError(
                    f"invalid {label} ids {sorted(unknown)}; "
                    "known ids are the built-in PII ids and "
                    "'secret:<id>' credential ids"
                )


# ---------------------------------------------------------------------------
# Checksum and Validation Helpers
# ---------------------------------------------------------------------------


def _luhn_checksum_valid(number_str: str) -> bool:
    """Validate numeric string using the Luhn mod-10 algorithm."""
    digits = [int(c) for c in number_str if c.isdigit()]
    if len(digits) < 13 or len(digits) > 19:
        return False
    checksum = 0
    reverse_digits = digits[::-1]
    for i, digit in enumerate(reverse_digits):
        if i % 2 == 1:
            doubled = digit * 2
            checksum += doubled - 9 if doubled > 9 else doubled
        else:
            checksum += digit
    return checksum % 10 == 0


def mask_ssn(ssn: str) -> str:
    """Mask SSN to ***-**-XXXX."""
    digits = re.sub(r"\D", "", ssn)
    if len(digits) == 9:
        return f"***-**-{digits[5:]}"
    return "***-**-****"


def mask_credit_card(cc: str) -> str:
    """Mask credit card to XXXX-****-****-XXXX."""
    digits = re.sub(r"\D", "", cc)
    if len(digits) >= 13:
        return f"{digits[:4]}-****-****-{digits[-4:]}"
    return "****-****-****-****"


def mask_email(email: str) -> str:
    """Mask email address to j***@example.com."""
    parts = email.split("@", 1)
    if len(parts) == 2:
        name, domain = parts
        masked_name = name[0] + "***" if name else "***"
        return f"{masked_name}@{domain}"
    return "***@***"


def mask_phone(phone: str) -> str:
    """Mask phone number to ***-***-XXXX."""
    digits = re.sub(r"\D", "", phone)
    if len(digits) >= 7:
        return f"***-***-{digits[-4:]}"
    return "***-***-****"


# ---------------------------------------------------------------------------
# Detection Rule Handlers
# ---------------------------------------------------------------------------

_SSN_PATTERN = re.compile(
    r"\b(?!000|666|9\d{2})(\d{3})[- ](?!00)(\d{2})[- ](?!0000)(\d{4})\b"
)

_EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

_PHONE_PATTERN = re.compile(
    r"(?:(?:\+?1[-. ]?)?(?:\([0-9]{3}\)|[0-9]{3})[-. ]?[0-9]{3}[-. ]?[0-9]{4})\b"
)

# Potential card patterns: 13-19 digits with optional single space or hyphen between digits
_CC_CANDIDATE_PATTERN = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")


def _detect_ssn(text: str) -> list[DlpMatch]:
    matches: list[DlpMatch] = []
    for m in _SSN_PATTERN.finditer(text):
        raw = m.group(0)
        matches.append(
            DlpMatch(
                rule_id="us_ssn",
                severity="critical",
                start=m.start(),
                end=m.end(),
                raw_value=raw,
                redacted_value=mask_ssn(raw),
                match_type="US Social Security Number",
            )
        )
    return matches


def _detect_credit_card(text: str) -> list[DlpMatch]:
    matches: list[DlpMatch] = []
    for m in _CC_CANDIDATE_PATTERN.finditer(text):
        raw = m.group(0)
        clean = re.sub(r"[ -]", "", raw)
        # Check standard card brand lengths (Visa, MC, Amex, Discover)
        if len(clean) in {13, 15, 16, 19} and _luhn_checksum_valid(clean):
            matches.append(
                DlpMatch(
                    rule_id="credit_card",
                    severity="critical",
                    start=m.start(),
                    end=m.end(),
                    raw_value=raw,
                    redacted_value=mask_credit_card(raw),
                    match_type="Payment Card Number",
                )
            )
    return matches


def _detect_email(text: str) -> list[DlpMatch]:
    matches: list[DlpMatch] = []
    for m in _EMAIL_PATTERN.finditer(text):
        raw = m.group(0)
        matches.append(
            DlpMatch(
                rule_id="email_address",
                severity="warning",
                start=m.start(),
                end=m.end(),
                raw_value=raw,
                redacted_value=mask_email(raw),
                match_type="Email Address",
            )
        )
    return matches


def _detect_phone(text: str) -> list[DlpMatch]:
    matches: list[DlpMatch] = []
    for m in _PHONE_PATTERN.finditer(text):
        raw = m.group(0)
        matches.append(
            DlpMatch(
                rule_id="phone_number",
                severity="info",
                start=m.start(),
                end=m.end(),
                raw_value=raw,
                redacted_value=mask_phone(raw),
                match_type="Phone Number",
            )
        )
    return matches


_BUILTIN_RULES: tuple[tuple[str, DlpSeverity, str, DlpRuleFn], ...] = (
    ("us_ssn", "critical", "US Social Security Number", _detect_ssn),
    ("credit_card", "critical", "Payment Card Number", _detect_credit_card),
    ("email_address", "warning", "Email Address", _detect_email),
    ("phone_number", "info", "Phone Number", _detect_phone),
)

BUILTIN_DLP_RULE_IDS: frozenset[str] = frozenset(
    rule_id for rule_id, _, _, _ in _BUILTIN_RULES
)


def _valid_dlp_rule_ids() -> frozenset[str]:
    """Ids that :func:`scan_text` can actually honour.

    The built-in PII ids plus the ``secret:<id>`` ids synthesized from
    secret_security when ``include_secrets`` is true. Matches the set the
    declarative policy path accepts (``authorize.py``).
    """
    from snagline.secret_security import BUILTIN_RULE_IDS as SECRET_BUILTIN_RULE_IDS

    return BUILTIN_DLP_RULE_IDS | frozenset(
        f"secret:{sid}" for sid in SECRET_BUILTIN_RULE_IDS
    )


# ---------------------------------------------------------------------------
# Core Scanner
# ---------------------------------------------------------------------------


def _active_rules(cfg: DlpSecurityConfig) -> list[tuple[str, DlpSeverity, DlpRuleFn]]:
    active: list[tuple[str, DlpSeverity, DlpRuleFn]] = []
    for rule_id, default_sev, _, fn in _BUILTIN_RULES:
        if cfg.enabled_rules is not None and rule_id not in cfg.enabled_rules:
            continue
        if rule_id in cfg.disabled_rules:
            continue
        sev = cfg.severity_overrides.get(rule_id, default_sev)
        active.append((rule_id, sev, fn))
    return active


def scan_text(
    text: str,
    config: DlpSecurityConfig | None = None,
    *,
    extra_rules: Sequence[tuple[str, DlpRuleFn]] = (),
) -> list[DlpMatch]:
    """Scan string for DLP pattern matches."""
    if not isinstance(text, str):
        raise ValueError(f"text must be a string; got {type(text).__name__}")
    if not text:
        return []

    cfg = config or DlpSecurityConfig()
    rules = _active_rules(cfg)
    matches: list[DlpMatch] = []

    for _rule_id, sev, fn in rules:
        for match in fn(text):
            if sev != match.severity:
                match = DlpMatch(
                    rule_id=match.rule_id,
                    severity=sev,
                    start=match.start,
                    end=match.end,
                    raw_value=match.raw_value,
                    redacted_value=match.redacted_value,
                    match_type=match.match_type,
                    value_signature=match.value_signature,
                )
            matches.append(match)

    for extra_id, extra_fn in extra_rules:
        if cfg.enabled_rules is not None and extra_id not in cfg.enabled_rules:
            continue
        if extra_id in cfg.disabled_rules:
            continue
        matches.extend(extra_fn(text))

    # Also run credentials detection if configured
    if cfg.include_secrets:
        from snagline.secret_security import SecretSecurityConfig, scan_matches

        sec_cfg = SecretSecurityConfig()
        sec_matches = scan_matches(text, sec_cfg)
        for sm in sec_matches:
            rule_id = f"secret:{sm.rule_id}"
            if cfg.enabled_rules is not None and rule_id not in cfg.enabled_rules:
                continue
            if rule_id in cfg.disabled_rules:
                continue
            sev = cfg.severity_overrides.get(rule_id, sm.severity)
            sig = make_signature("secret_credential", None, sm.raw_secret)
            matches.append(
                DlpMatch(
                    rule_id=rule_id,
                    severity=sev,
                    start=sm.start,
                    end=sm.end,
                    raw_value=sm.raw_secret,
                    redacted_value=f"[REDACTED:{rule_id}]",
                    match_type=sm.match_type,
                    value_signature=sig,
                )
            )

    return matches


def _is_numeric_leaf(value: Any) -> bool:
    """True for an ``int``/``float`` payload leaf, false for ``bool``.

    ``bool`` is an ``int`` subclass but is not numeric tool data, so it keeps
    the pass-through path it had before (#1061).
    """
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def inspect_payload(
    payload: Any,
    config: DlpSecurityConfig | None = None,
    *,
    path: str = "",
    extra_rules: Sequence[tuple[str, DlpRuleFn]] = (),
) -> tuple[DlpFinding, ...]:
    """Recursively scan an arbitrary payload (string, number, dict, list) for DLP hits."""
    cfg = config or DlpSecurityConfig()
    findings: list[DlpFinding] = []

    text: str | None
    if isinstance(payload, (str, bytes, bytearray)):
        text = (
            bytes(payload).decode("utf-8", errors="replace")
            if isinstance(payload, (bytes, bytearray))
            else payload
        )
    elif _is_numeric_leaf(payload):
        # The payload is deliberately ``Any`` and a number is a plausible
        # leaf, so the type decision reads the value instead of skipping every
        # non-container as an uninspected shape (#1061).
        text = str(payload)
    else:
        text = None

    if text is not None:
        matches = scan_text(text, cfg, extra_rules=extra_rules)
        for m in matches:
            sig = (
                m.value_signature
                if m.value_signature
                else make_signature(f"dlp:{m.rule_id}", None, m.raw_value)
            )
            findings.append(
                DlpFinding(
                    rule_id=m.rule_id,
                    severity=m.severity,
                    reason=f"outbound payload contains {m.match_type}",
                    value_signature=sig,
                    redacted_value=m.redacted_value,
                    path=path,
                )
            )
    elif isinstance(payload, Mapping):
        for k, v in list(payload.items()):
            sub_path = f"{path}.{k}" if path else str(k)
            findings.extend(
                inspect_payload(
                    v,
                    cfg,
                    path=sub_path,
                    extra_rules=extra_rules,
                )
            )
    elif isinstance(payload, (list, tuple)):
        for idx, item in enumerate(payload):
            sub_path = f"{path}[{idx}]" if path else f"[{idx}]"
            findings.extend(
                inspect_payload(
                    item,
                    cfg,
                    path=sub_path,
                    extra_rules=extra_rules,
                )
            )
    elif isinstance(payload, (set, frozenset)):
        # Sets iterate in hash-table order (PYTHONHASHSEED dependent). Sort
        # elements by stable representation to ensure deterministic path indexes (#698).
        sorted_items = sorted(payload, key=lambda x: (type(x).__name__, repr(x)))
        for idx, item in enumerate(sorted_items):
            sub_path = f"{path}[{idx}]" if path else f"[{idx}]"
            findings.extend(
                inspect_payload(
                    item,
                    cfg,
                    path=sub_path,
                    extra_rules=extra_rules,
                )
            )

    return tuple(findings)


# ---------------------------------------------------------------------------
# Redaction Utilities
# ---------------------------------------------------------------------------


def redact_text(
    text: str,
    config: DlpSecurityConfig | None = None,
    *,
    mask: str | None = None,
) -> str:
    """Replace sensitive spans in string with safe redacted markers."""
    if not isinstance(text, str):
        raise ValueError(f"text must be a string; got {type(text).__name__}")
    if mask is not None and not isinstance(mask, str):
        raise ValueError(f"mask must be a string; got {type(mask).__name__}")
    if not text:
        return ""

    cfg = config or DlpSecurityConfig()
    # For text redaction, only span-based rules apply directly
    matches = [m for m in scan_text(text, cfg) if m.start < m.end]
    if not matches:
        return text

    # Sort matches by start ascending; tie-break on wider span, stronger severity, and rule_id
    matches.sort(
        key=lambda m: (
            m.start,
            -(m.end - m.start),
            -_SEVERITY_RANK.get(m.severity, 0),
            m.rule_id,
        )
    )

    # Merge overlapping matches, keeping the stronger rule's id and severity (issue #691)
    merged: list[DlpMatch] = []
    for m in matches:
        if not merged:
            merged.append(m)
            continue
        prev = merged[-1]
        if m.start < prev.end:
            # Overlapping match: choose the stronger rule's id and severity
            stronger = (
                m
                if _SEVERITY_RANK.get(m.severity, 0)
                > _SEVERITY_RANK.get(prev.severity, 0)
                else prev
            )
            merged_start = min(prev.start, m.start)
            merged_end = max(prev.end, m.end)
            merged[-1] = DlpMatch(
                rule_id=stronger.rule_id,
                severity=stronger.severity,
                start=merged_start,
                end=merged_end,
                raw_value=text[merged_start:merged_end],
                redacted_value=f"[REDACTED:{stronger.rule_id}]",
                match_type=stronger.match_type,
            )
        else:
            merged.append(m)

    # Replace from back to front to preserve offsets
    result = text
    for m in reversed(merged):
        marker = (
            mask.replace("{rule_id}", m.rule_id) if mask else f"[REDACTED:{m.rule_id}]"
        )
        result = result[: m.start] + marker + result[m.end :]

    return result


def _decode_with_byte_offsets(raw: bytes) -> tuple[str, list[int]]:
    """Decode UTF-8 bytes with replacement and map each char index to a byte offset."""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    chars: list[str] = []
    offsets: list[int] = [0]
    for idx in range(len(raw)):
        ch = decoder.decode(raw[idx : idx + 1], final=(idx == len(raw) - 1))
        if ch:
            for c in ch:
                chars.append(c)
                offsets.append(idx + 1)
    return "".join(chars), offsets


def _redact_bytes(
    payload: bytes | bytearray,
    cfg: DlpSecurityConfig,
    mask: str | None,
) -> bytes | bytearray:
    """Decode bytes-like payload, redact matched byte spans, and preserve unrelated bytes."""
    raw = bytes(payload)
    decoded, offsets = _decode_with_byte_offsets(raw)
    matches = scan_text(decoded, cfg)
    if not matches:
        return bytearray(payload) if isinstance(payload, bytearray) else payload
    merged: list[DlpMatch] = []
    for m in matches:
        if not merged or m.start >= merged[-1].end:
            merged.append(m)
        elif m.end > merged[-1].end:
            prev = merged[-1]
            merged[-1] = DlpMatch(
                rule_id=prev.rule_id,
                severity=prev.severity,
                start=prev.start,
                end=m.end,
                raw_value=decoded[prev.start : m.end],
                match_type=prev.match_type,
                redacted_value=prev.redacted_value,
                value_signature=prev.value_signature,
            )
    out = raw
    for m in reversed(merged):
        marker = (
            mask.replace("{rule_id}", m.rule_id)
            if mask is not None
            else f"[REDACTED:{m.rule_id}]"
        )
        out = out[: offsets[m.start]] + marker.encode("utf-8") + out[offsets[m.end] :]
    return out if isinstance(payload, bytes) else bytearray(out)


def redact_payload(
    payload: Any,
    config: DlpSecurityConfig | None = None,
    *,
    mask: str | None = None,
) -> Any:
    """Recursively redact sensitive data from nested mappings and lists."""
    if mask is not None and not isinstance(mask, str):
        raise ValueError(f"mask must be a string; got {type(mask).__name__}")
    cfg = config or DlpSecurityConfig()

    if isinstance(payload, str):
        return redact_text(payload, cfg, mask=mask)
    if isinstance(payload, (bytes, bytearray)):
        return _redact_bytes(payload, cfg, mask)
    if _is_numeric_leaf(payload):
        text = str(payload)
        redacted = redact_text(text, cfg, mask=mask)
        # Nothing to redact keeps the number and its type; a hit can only be
        # expressed as the text marker, so the leaf becomes that string (#1061).
        return payload if redacted == text else redacted
    if isinstance(payload, Mapping):
        return {k: redact_payload(v, cfg, mask=mask) for k, v in payload.items()}
    if isinstance(payload, tuple):
        return tuple(redact_payload(item, cfg, mask=mask) for item in payload)
    if isinstance(payload, list):
        return [redact_payload(item, cfg, mask=mask) for item in payload]
    if isinstance(payload, frozenset):
        return frozenset(redact_payload(item, cfg, mask=mask) for item in payload)
    if isinstance(payload, set):
        return {redact_payload(item, cfg, mask=mask) for item in payload}
    return payload


# ---------------------------------------------------------------------------
# Severity Filters
# ---------------------------------------------------------------------------


def findings_at_or_above(
    findings: Sequence[DlpFinding],
    minimum: DlpSeverity,
) -> tuple[DlpFinding, ...]:
    """Filter DLP findings to those at least as severe as minimum."""
    if not isinstance(minimum, str) or minimum not in _SEVERITY_RANK:
        allowed = ", ".join(repr(k) for k in _SEVERITY_RANK)
        raise ValueError(f"minimum severity must be one of {allowed}; got {minimum!r}")
    floor = _SEVERITY_RANK[minimum]
    return tuple(f for f in findings if _SEVERITY_RANK[f.severity] >= floor)


def strongest_severity(findings: Sequence[DlpFinding]) -> DlpSeverity | None:
    """Return the highest severity among findings, or None if empty."""
    if not findings:
        return None
    return max(findings, key=lambda f: _SEVERITY_RANK[f.severity]).severity


# ---------------------------------------------------------------------------
# Authorization Engine Integration
# ---------------------------------------------------------------------------

_EGRESS_ACTIONS = frozenset({"network", "egress", "post", "send", "write", "unknown"})


def as_authorize_rule(
    config: DlpSecurityConfig | None = None,
    *,
    actions: frozenset[str] = _EGRESS_ACTIONS,
):
    """Build a ``snagline.authorize.Rule`` from data loss prevention findings."""
    cfg = config or DlpSecurityConfig()

    def _rule(request: RuleRequest) -> RuleVerdict | None:
        if request.action not in actions:
            return None

        if _is_truncated(request.resource) or _is_truncated(request.tool_input):
            return RuleVerdict(
                rule_id="dlp",
                decision=cfg.decision,
                reason="resource or payload exceeds maximum length or is truncated",
            )

        # Inspect tool_input as payload; also inspect resource if present
        findings: list[DlpFinding] = []
        if request.tool_input:
            findings.extend(inspect_payload(request.tool_input, cfg, path="input"))
        if request.resource:
            findings.extend(inspect_payload(request.resource, cfg, path="resource"))

        hits = findings_at_or_above(findings, cfg.min_severity)
        if not hits:
            return None

        top = max(hits, key=lambda f: _SEVERITY_RANK[f.severity])
        rule_ids = ",".join(sorted({h.rule_id for h in hits}))
        paths = ",".join(sorted({h.path for h in hits if h.path}))
        return RuleVerdict(
            rule_id="dlp",
            decision=cfg.decision,
            reason=(
                f"outbound data loss prevention violation ({rule_ids}) "
                f"severity={top.severity} at [{paths}]"
            ),
        )

    return _rule
