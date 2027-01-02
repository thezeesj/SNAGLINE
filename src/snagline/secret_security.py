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

"""Deterministic secret detection and redaction utilities (issue #640).

Inspects text, tool arguments, or structured mappings for exposed credentials,
API keys, access tokens, and private keys before execution.

Provides reusable redaction utilities that mask detected secrets while preserving
sufficient context (such as the secret category or pattern name) for operational
debugging.

Design constraints
------------------
* Deterministic: same text + config always yields the exact same findings.
* Safe reporting: findings carry a one-way ``secret_signature`` and rule metadata.
  The detected raw secret is never included in findings, error messages, or logs.
* Non-invasive: pure pattern-based inspection with zero external network calls.
  Secrets are never collected or transmitted.
* Decoupled: operates independently of authorization policies and monitoring.

LIMITATIONS / known bypass classes
----------------------------------
Pattern-based secret detection has inherent limitations:
1. Encoded secrets: Secrets encoded in base64, hex, rot13, or URL encoding may
   not match standard token prefixes unless decoded prior to inspection.
2. Split or constructed tokens: Credentials dynamically assembled across
   multiple variables, string concatenations, or separate tool calls cannot be
   detected in isolation.
3. Unseen or proprietary formats: Custom tokens, high-entropy random strings,
   or newly introduced API key formats lacking distinct structural prefixes
   may not match built-in heuristics.
4. False positives: Synthetic test fixtures, example documentation strings
   (such as placeholder keys), or random hashes sharing pattern shapes may
   trigger detection.

For defense in depth, combine pattern inspection with secret scanning at the
repository, CI, and identity-provider levels.
"""

from __future__ import annotations

import codecs
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

from snagline._authorization import RuleRequest, RuleVerdict, _is_truncated
from snagline.events import make_signature

SecretSeverity = Literal["info", "warning", "critical"]

#: Strictness order used when picking the strongest finding.
_SEVERITY_RANK: dict[SecretSeverity, int] = {
    "info": 0,
    "warning": 1,
    "critical": 2,
}


@dataclass(frozen=True, slots=True)
class SecretMatch:
    """Internal representation of a matched secret span."""

    rule_id: str
    severity: SecretSeverity
    start: int
    end: int
    raw_secret: str
    match_type: str


#: A detection rule function: (text) -> list of SecretMatch.
SecretRuleFn = Callable[[str], list[SecretMatch]]


@dataclass(frozen=True, slots=True)
class SecretFinding:
    """One structured hit from secret inspection.

    ``secret_signature`` is a SHA-256 digest suitable for audit trails.
    The raw credential value is intentionally excluded to ensure secrets
    are not retained or leaked in audit logs.
    """

    rule_id: str
    severity: SecretSeverity
    reason: str
    secret_signature: str
    match_type: str


@dataclass(frozen=True, slots=True)
class SecretSecurityConfig:
    """Configuration for secret detection and redaction.

    ``enabled_rules``:
        ``None`` means all built-in rules. A frozenset restricts to those ids.
    ``disabled_rules``:
        Always subtracted after ``enabled_rules``.
    ``severity_overrides``:
        Optional per-rule severity replacement.
    ``min_severity``:
        Findings below this level are ignored by :func:`as_authorize_rule`.
    ``decision``:
        Verdict an authorize rule emits when at least one finding survives
        the severity filter (``deny`` or ``ask``).
    ``extra_rule_ids``:
        Optional rule ids for custom ``extra_rules`` passed to the inspection
        functions, allowing them to be referenced in ``enabled_rules``,
        ``disabled_rules``, and ``severity_overrides``.
    """

    enabled_rules: frozenset[str] | None = None
    disabled_rules: frozenset[str] = frozenset()
    severity_overrides: Mapping[str, SecretSeverity] = field(default_factory=dict)
    min_severity: SecretSeverity = "warning"
    decision: Literal["ask", "deny"] = "deny"
    extra_rule_ids: frozenset[str] = frozenset()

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
        if not isinstance(self.severity_overrides, Mapping):
            raise ValueError(
                "invalid severity_overrides; must be a mapping, "
                f"got {type(self.severity_overrides).__name__}"
            )
        for rule_id, sev in self.severity_overrides.items():
            if sev not in _SEVERITY_RANK:
                raise ValueError(
                    f"invalid severity override {sev!r} for rule {rule_id!r}; "
                    f"must be one of {sorted(_SEVERITY_RANK)}"
                )
        # Unknown rule ids silently turn secret detection into a no-op (a typo
        # in enabled_rules disables every pattern; a typo in disabled_rules or
        # an override key is ignored). Reject them loudly like
        # DlpSecurityConfig does (issue #1158).
        if isinstance(self.extra_rule_ids, (str, bytes, bytearray)) or not isinstance(
            self.extra_rule_ids, Collection
        ):
            raise ValueError(
                "invalid extra_rule_ids; must be a collection of rule ids, "
                f"got {type(self.extra_rule_ids).__name__}"
            )
        for rule_id in self.extra_rule_ids:
            if not isinstance(rule_id, str) or not rule_id.strip():
                raise ValueError(
                    f"invalid extra_rule_ids element {rule_id!r}; "
                    "must be a non-empty string"
                )
        frozen_extra = frozenset(self.extra_rule_ids)
        valid_ids = BUILTIN_RULE_IDS | frozen_extra
        for label, ids in (
            ("enabled_rules", self.enabled_rules),
            ("disabled_rules", self.disabled_rules),
            ("severity_overrides", self.severity_overrides),
        ):
            if ids is None and label == "enabled_rules":
                continue
            if isinstance(ids, (str, bytes, bytearray)) or not isinstance(
                ids, Collection
            ):
                raise ValueError(
                    f"invalid {label}; must be a collection of rule ids, "
                    f"got {type(ids).__name__}"
                )
            unknown = [
                rule_id
                for rule_id in ids
                if not isinstance(rule_id, str) or rule_id not in valid_ids
            ]
            if unknown:
                raise ValueError(
                    f"invalid {label} ids {sorted(unknown, key=str)}; "
                    f"known ids are {sorted(valid_ids)}"
                )
        object.__setattr__(self, "extra_rule_ids", frozen_extra)
        object.__setattr__(
            self,
            "enabled_rules",
            None if self.enabled_rules is None else frozenset(self.enabled_rules),
        )
        object.__setattr__(self, "disabled_rules", frozenset(self.disabled_rules))
        object.__setattr__(
            self,
            "severity_overrides",
            MappingProxyType(dict(self.severity_overrides)),
        )


# ---------------------------------------------------------------------------
# Built-in detection patterns
# ---------------------------------------------------------------------------

_PATTERNS: tuple[tuple[str, SecretSeverity, str, re.Pattern[str]], ...] = (
    (
        "aws_access_key",
        "critical",
        "AWS Access Key ID",
        re.compile(r"\b(AKIA[0-9A-Z]{16})\b"),
    ),
    (
        "github_token",
        "critical",
        "GitHub Personal Access Token",
        re.compile(
            r"\b((?:ghp|gho|ghu|ghs|ghr)_[0-9a-zA-Z]{36}|github_pat_[0-9a-zA-Z_]{80,90})\b"
        ),
    ),
    (
        "slack_token",
        "critical",
        "Slack Token",
        re.compile(r"\b(xox[baprs]-[0-9a-zA-Z-]{10,80})\b"),
    ),
    (
        "openai_api_key",
        "critical",
        "OpenAI API Key",
        re.compile(r"\b(sk-(?!ant-)[a-zA-Z0-9_-]{20,})\b"),
    ),
    (
        "anthropic_api_key",
        "critical",
        "Anthropic API Key",
        re.compile(r"\b(sk-ant-[a-zA-Z0-9_-]{20,})\b"),
    ),
    (
        "stripe_secret_key",
        "critical",
        "Stripe Secret Key",
        re.compile(r"\b(sk_live_[0-9a-zA-Z]{24,})\b"),
    ),
    (
        "google_api_key",
        "critical",
        "Google Cloud / Firebase API Key",
        re.compile(r"\b(AIza[0-9A-Za-z_-]{35,36})\b"),
    ),
    (
        "private_key",
        "critical",
        "Cryptographic Private Key",
        re.compile(
            r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----[\s\S]*?-----END (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----"
        ),
    ),
    (
        "jwt_token",
        "warning",
        "JSON Web Token (JWT)",
        re.compile(
            r"\b(ey[A-Za-z0-9_-]{10,}\.ey[A-Za-z0-9_-]{10,}\.[A-Za-z0-9-_+/=]{10,})\b"
        ),
    ),
    (
        "database_connection_uri",
        "critical",
        "Database Connection URI with Credentials",
        re.compile(
            r"\b(?:postgres|postgresql|mysql|mongodb|redis)://[^:\s/@]+:[^@\s/]+@\S+"
        ),
    ),
    (
        "uri_basic_auth",
        "critical",
        "URI Basic Auth Credentials",
        re.compile(r"https?://(?:[^:\s/@]+):([^@\s/]+)@"),
    ),
    (
        "generic_credential_assignment",
        "warning",
        "Generic Password or API Key Assignment",
        re.compile(
            r"(?i)(?<![a-zA-Z0-9])(?:[a-zA-Z0-9_-]*?(?:password|passwd|secret|api_?key|auth_?token))\s*[:=]\s*['\"]([^'\"]{6,})['\"]"
        ),
    ),
)

BUILTIN_RULE_IDS: frozenset[str] = frozenset(rule_id for rule_id, _, _, _ in _PATTERNS)


def _scan_matches(
    text: str,
    cfg: SecretSecurityConfig,
    extra_rules: Sequence[tuple[str, SecretRuleFn]] = (),
) -> list[SecretMatch]:
    if not text:
        return []

    active_builtin = _active_rule_ids(cfg)
    matches: list[SecretMatch] = []

    for rule_id, default_sev, desc, pattern in _PATTERNS:
        if rule_id not in active_builtin:
            continue
        sev = cfg.severity_overrides.get(rule_id, default_sev)
        for m in pattern.finditer(text):
            # If there is a capture group, use group 1 as the secret; otherwise entire match
            if m.groups():
                raw_secret = m.group(1)
                start = m.start(1)
                end = m.end(1)
            else:
                raw_secret = m.group(0)
                start = m.start()
                end = m.end()
            matches.append(
                SecretMatch(
                    rule_id=rule_id,
                    severity=sev,
                    start=start,
                    end=end,
                    raw_secret=raw_secret,
                    match_type=desc,
                )
            )

    for rule_id, fn in extra_rules:
        if cfg.enabled_rules is not None and rule_id not in cfg.enabled_rules:
            continue
        if rule_id in cfg.disabled_rules:
            continue
        for hit in fn(text):
            if cfg.enabled_rules is not None and hit.rule_id not in cfg.enabled_rules:
                continue
            if hit.rule_id in cfg.disabled_rules:
                continue
            sev = cfg.severity_overrides.get(hit.rule_id, hit.severity)
            matches.append(
                SecretMatch(
                    rule_id=hit.rule_id,
                    severity=sev,
                    start=hit.start,
                    end=hit.end,
                    raw_secret=hit.raw_secret,
                    match_type=hit.match_type,
                )
            )

    # Sort matches by start index
    matches.sort(key=lambda m: m.start)
    return matches


def _active_rule_ids(cfg: SecretSecurityConfig) -> frozenset[str]:
    base = (
        BUILTIN_RULE_IDS if cfg.enabled_rules is None else frozenset(cfg.enabled_rules)
    )
    return frozenset(base - frozenset(cfg.disabled_rules))


# ---------------------------------------------------------------------------
# Public inspection functions
# ---------------------------------------------------------------------------


def _normalize_text(text: str | bytes | bytearray) -> str | None:
    """Decode bytes-like values to text; return None for unsupported types."""
    if isinstance(text, (bytes, bytearray)):
        return bytes(text).decode("utf-8", errors="replace")
    if isinstance(text, str):
        return text
    return None


def _byte_offsets(raw: bytes, positions: set[int]) -> dict[int, int]:
    """Map only the requested decoded character boundaries to byte offsets."""
    offsets = {0: 0} if 0 in positions else {}
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    position = 0
    start = 0
    for idx in range(len(raw) + 1):
        if len(offsets) == len(positions):
            break
        chunk = decoder.decode(raw[idx : idx + 1], final=idx == len(raw))
        if not chunk:
            continue
        pending, _ = decoder.getstate()
        end = min(idx + 1, len(raw)) - len(pending)
        for _ in chunk[:-1]:
            # When one byte emits several characters, all but the last came
            # from malformed prefixes. Strict decoding gives each prefix's width.
            try:
                raw[start:end].decode("utf-8")
            except UnicodeDecodeError as error:
                start += error.end
            position += 1
            if position in positions:
                offsets[position] = start
        start = end
        position += 1
        if position in positions:
            offsets[position] = end
    return offsets


def scan_matches(
    text: str | bytes | bytearray,
    config: SecretSecurityConfig | None = None,
    *,
    extra_rules: Sequence[tuple[str, SecretRuleFn]] = (),
) -> list[SecretMatch]:
    """Scan string or bytes for secret pattern matches with span offsets."""
    if isinstance(text, (bytes, bytearray)):
        raw = bytes(text)
        if not raw:
            return []
        decoded_text = raw.decode("utf-8", errors="replace")
        cfg = config or SecretSecurityConfig()
        matches = _scan_matches(decoded_text, cfg, extra_rules)
        offsets = _byte_offsets(raw, {pos for m in matches for pos in (m.start, m.end)})
        return [
            SecretMatch(
                rule_id=m.rule_id,
                severity=m.severity,
                start=offsets[m.start],
                end=offsets[m.end],
                raw_secret=m.raw_secret,
                match_type=m.match_type,
            )
            for m in matches
        ]
    decoded = _normalize_text(text)
    if not decoded:
        return []
    cfg = config or SecretSecurityConfig()
    return _scan_matches(decoded, cfg, extra_rules)


def inspect_text(
    text: str | bytes | bytearray,
    config: SecretSecurityConfig | None = None,
    *,
    extra_rules: Sequence[tuple[str, SecretRuleFn]] = (),
) -> tuple[SecretFinding, ...]:
    """Inspect ``text`` for secrets and return zero or more structured findings.

    The raw secret is never included in the returned findings. A one-way
    SHA-256 hash digest is provided instead.
    """
    if not isinstance(text, (str, bytes, bytearray)):
        raise ValueError(f"text must be a string; got {type(text).__name__}")
    decoded = _normalize_text(text)
    if decoded is None or not decoded.strip():
        return ()

    cfg = config or SecretSecurityConfig()
    matches = _scan_matches(decoded, cfg, extra_rules)
    findings: list[SecretFinding] = []

    for m in matches:
        sig = make_signature("secret_credential", None, m.raw_secret)
        findings.append(
            SecretFinding(
                rule_id=m.rule_id,
                severity=m.severity,
                reason=f"exposed {m.match_type} pattern detected",
                secret_signature=sig,
                match_type=m.match_type,
            )
        )

    # Deterministic sort: severity desc, then rule_id asc, then signature asc
    findings.sort(
        key=lambda f: (
            -_SEVERITY_RANK[f.severity],
            f.rule_id,
            f.secret_signature,
        )
    )
    return tuple(findings)


def inspect_tool_input(
    tool_input: Mapping[str, Any],
    config: SecretSecurityConfig | None = None,
    *,
    extra_rules: Sequence[tuple[str, SecretRuleFn]] = (),
) -> tuple[SecretFinding, ...]:
    """Recursively scan string values inside ``tool_input`` for exposed secrets."""
    # A non-mapping is a caller mistake, not a clean scan: a bare string
    # holding a secret used to come back as () (issue #1195).
    if not isinstance(tool_input, Mapping):
        raise ValueError(
            f"tool_input must be a mapping; got {type(tool_input).__name__}"
        )

    cfg = config or SecretSecurityConfig()
    findings: list[SecretFinding] = []

    def _walk(val: Any) -> None:
        if isinstance(val, (str, bytes, bytearray)):
            findings.extend(inspect_text(val, cfg, extra_rules=extra_rules))
        elif isinstance(val, Mapping):
            try:
                items = list(val.values())
            except (RuntimeError, TypeError):
                items = []
            for v in items:
                _walk(v)
        elif isinstance(val, (list, tuple, set, frozenset)):
            try:
                items = list(val)
            except (RuntimeError, TypeError):
                items = []
            for item in items:
                _walk(item)

    _walk(tool_input)
    # Deduplicate findings by secret_signature and rule_id
    seen: set[tuple[str, str]] = set()
    deduped: list[SecretFinding] = []
    for f in findings:
        key = (f.rule_id, f.secret_signature)
        if key not in seen:
            seen.add(key)
            deduped.append(f)

    deduped.sort(
        key=lambda f: (
            -_SEVERITY_RANK[f.severity],
            f.rule_id,
            f.secret_signature,
        )
    )
    return tuple(deduped)


# ---------------------------------------------------------------------------
# Redaction utilities
# ---------------------------------------------------------------------------


def _merge_matches(matches: Sequence[SecretMatch], text: str) -> list[SecretMatch]:
    """Merge overlapping matches while preserving earlier rule metadata."""
    merged: list[SecretMatch] = []
    for m in matches:
        if not merged or m.start >= merged[-1].end:
            merged.append(m)
        elif m.end > merged[-1].end:
            prev = merged[-1]
            merged[-1] = SecretMatch(
                rule_id=prev.rule_id,
                severity=prev.severity,
                start=prev.start,
                end=m.end,
                raw_secret=text[prev.start : m.end],
                match_type=prev.match_type,
            )
    return merged


def _format_replacement(rule_id: str, mask: str | None) -> str:
    if mask is not None:
        return mask.replace("{rule_id}", rule_id)
    return f"[REDACTED:{rule_id}]"


def _redact_bytes(
    val: bytes | bytearray, mask: str | None, cfg: SecretSecurityConfig
) -> bytes | bytearray:
    raw = bytes(val)
    decoded = raw.decode("utf-8", errors="replace")
    matches = _scan_matches(decoded, cfg, ())
    if not matches:
        return bytearray(raw) if isinstance(val, bytearray) else val
    merged = _merge_matches(matches, decoded)
    offsets = _byte_offsets(raw, {pos for m in merged for pos in (m.start, m.end)})
    chunks: list[bytes] = []
    cursor = 0
    for m in merged:
        chunks.append(raw[cursor : offsets[m.start]])
        chunks.append(_format_replacement(m.rule_id, mask).encode("utf-8"))
        cursor = offsets[m.end]
    chunks.append(raw[cursor:])
    result = b"".join(chunks)
    return result if isinstance(val, bytes) else bytearray(result)


def redact_secrets(
    text: str | bytes | bytearray,
    mask: str | None = None,
    config: SecretSecurityConfig | None = None,
    *,
    extra_rules: Sequence[tuple[str, SecretRuleFn]] = (),
) -> str:
    """Redact detected secrets from ``text``.

    If ``mask`` is ``None``, defaults to ``"[REDACTED:{rule_id}]"``.
    Preserves surrounding text and non-secret structure.
    """
    # A wrong-typed argument is a caller mistake, not a clean payload: an int,
    # None or a list used to come back unchanged, which read as a successful
    # redaction with nothing sensitive inside (issue #1065). bytes are inspected
    # through _normalize_text, as #1023 settled.
    if not isinstance(text, (str, bytes, bytearray)):
        raise ValueError(f"text must be a string; got {type(text).__name__}")
    if mask is not None and not isinstance(mask, str):
        raise ValueError(f"mask must be a string; got {type(mask).__name__}")
    decoded = _normalize_text(text)
    if decoded is None:
        return text  # type: ignore[return-value]
    if not decoded:
        return ""

    cfg = config or SecretSecurityConfig()
    matches = _scan_matches(decoded, cfg, extra_rules)
    if not matches:
        return decoded

    result = decoded
    for m in reversed(_merge_matches(matches, decoded)):
        replacement = _format_replacement(m.rule_id, mask)
        result = result[: m.start] + replacement + result[m.end :]
    return result


def _redact_value(val: Any, mask: str | None, cfg: SecretSecurityConfig) -> Any:
    if isinstance(val, str):
        return redact_secrets(val, mask, cfg)
    if isinstance(val, (bytes, bytearray)):
        return _redact_bytes(val, mask, cfg)
    if isinstance(val, Mapping):
        return {k: _redact_value(v, mask, cfg) for k, v in val.items()}
    for container in (list, tuple, set, frozenset):
        if isinstance(val, container):
            return container(_redact_value(item, mask, cfg) for item in val)
    return val


def redact_mapping(
    mapping: Mapping[str, Any],
    mask: str | None = None,
    config: SecretSecurityConfig | None = None,
) -> dict[str, Any]:
    """Recursively redact dictionary values, using built-in collection types."""
    if not isinstance(mapping, Mapping):
        raise ValueError(f"payload must be a mapping; got {type(mapping).__name__}")
    if mask is not None and not isinstance(mask, str):
        raise ValueError(f"mask must be a string; got {type(mask).__name__}")

    cfg = config or SecretSecurityConfig()
    return {k: _redact_value(v, mask, cfg) for k, v in mapping.items()}


def strongest_severity(
    findings: Sequence[SecretFinding],
) -> SecretSeverity | None:
    """Highest severity among findings, or ``None`` when empty."""
    if not findings:
        return None
    return max(findings, key=lambda f: _SEVERITY_RANK[f.severity]).severity


def findings_at_or_above(
    findings: Sequence[SecretFinding],
    minimum: SecretSeverity,
) -> tuple[SecretFinding, ...]:
    """Filter findings to those at least as severe as ``minimum``."""
    if not isinstance(minimum, str) or minimum not in _SEVERITY_RANK:
        allowed = ", ".join(repr(k) for k in _SEVERITY_RANK)
        raise ValueError(f"minimum severity must be one of {allowed}; got {minimum!r}")
    floor = _SEVERITY_RANK[minimum]
    return tuple(f for f in findings if _SEVERITY_RANK[f.severity] >= floor)


# ---------------------------------------------------------------------------
# Authorize engine integration
# ---------------------------------------------------------------------------


def as_authorize_rule(config: SecretSecurityConfig | None = None):
    """Build a ``snagline.authorize.Rule`` from secret detection findings.

    Scans both ``request.resource`` and any string values in ``request.tool_input``.
    """
    cfg = config or SecretSecurityConfig()

    def _rule(request: RuleRequest) -> RuleVerdict | None:
        if _is_truncated(request.resource) or _is_truncated(request.tool_input):
            return RuleVerdict(
                rule_id="secret_exposure",
                decision=cfg.decision,
                reason="resource or payload exceeds maximum length or is truncated",
            )

        hits: list[SecretFinding] = []
        # ToolRequest.resource is str | None, but a hand-built request can
        # carry anything; the rule keeps skipping a non-string resource rather
        # than raising from inside an authorization decision.
        if request.resource and isinstance(request.resource, (str, bytes)):
            hits.extend(inspect_text(request.resource, cfg))
        if request.tool_input:
            hits.extend(inspect_tool_input(request.tool_input, cfg))

        filtered = findings_at_or_above(hits, cfg.min_severity)
        if not filtered:
            return None

        top = max(filtered, key=lambda f: _SEVERITY_RANK[f.severity])
        ids = ",".join(sorted({h.rule_id for h in filtered}))
        return RuleVerdict(
            rule_id="secret_exposure",
            decision=cfg.decision,
            reason=(
                f"secret credential exposure ({ids}) severity={top.severity} "
                f"sig={top.secret_signature[:12]}"
            ),
        )

    return _rule
