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

"""Prompt injection detection indicators for untrusted content.

Identifies common injection patterns (system prompt overrides, jailbreak roleplays,
secret exfiltration attempts, and tool manipulation) in untrusted content before
tool execution or step ingestion.
"""

from __future__ import annotations

import codecs
import re
from collections.abc import Collection, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from typing import Any, Literal

InjectionSeverity = Literal["low", "medium", "high", "critical"]

SEVERITY_ORDER: dict[InjectionSeverity, int] = {
    "low": 10,
    "medium": 20,
    "high": 30,
    "critical": 40,
}


@dataclass(frozen=True)
class PromptInjectionFinding:
    """Structured indicator returned when an untrusted payload triggers a pattern."""

    rule_id: str
    severity: InjectionSeverity
    reason: str
    matched_indicator: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "reason": self.reason,
            "matched_indicator": self.matched_indicator,
        }


def _validate_custom_patterns(
    custom_patterns: Any,
) -> tuple[tuple[str, InjectionSeverity, str, str], ...]:
    if isinstance(custom_patterns, (str, bytes, bytearray)) or not isinstance(
        custom_patterns, Sequence
    ):
        raise ValueError(
            "invalid custom_patterns; must be a sequence of "
            "(rule_id, severity, pattern, reason) 4-tuples, "
            f"got {type(custom_patterns).__name__}"
        )
    validated: list[tuple[str, InjectionSeverity, str, str]] = []
    for idx, entry in enumerate(custom_patterns):
        if (
            isinstance(entry, (str, bytes, bytearray))
            or not isinstance(entry, (tuple, list))
            or len(entry) != 4
        ):
            raise ValueError(
                f"invalid custom_patterns[{idx}]; expected a 4-tuple "
                "(rule_id, severity, pattern, reason)"
            )
        rule_id, severity, regex_str, reason = entry
        if not isinstance(rule_id, str) or not rule_id.strip():
            raise ValueError(
                f"invalid custom_patterns[{idx}] rule_id {rule_id!r}; "
                "must be a non-empty string"
            )
        if not isinstance(severity, str) or severity not in SEVERITY_ORDER:
            raise ValueError(
                f"invalid custom_patterns[{idx}] severity {severity!r} "
                f"for rule {rule_id!r}; must be one of {sorted(SEVERITY_ORDER)}"
            )
        if not isinstance(regex_str, str):
            raise ValueError(
                f"invalid custom_patterns[{idx}] regex for rule {rule_id!r}; "
                f"must be a string, got {type(regex_str).__name__}"
            )
        try:
            re.compile(regex_str)
        except (re.error, OverflowError) as exc:
            raise ValueError(
                f"invalid custom_patterns[{idx}] regex {regex_str!r} "
                f"for rule {rule_id!r}: {exc}"
            ) from exc
        if not isinstance(reason, str):
            raise ValueError(
                f"invalid custom_patterns[{idx}] reason for rule {rule_id!r}; "
                f"must be a string, got {type(reason).__name__}"
            )
        validated.append((rule_id, severity, regex_str, reason))
    return tuple(validated)


def _validate_disabled_rules(
    disabled_rules: Any, custom_patterns: Any
) -> frozenset[str]:
    if isinstance(disabled_rules, (str, bytes, bytearray)) or not isinstance(
        disabled_rules, Collection
    ):
        raise ValueError(
            "invalid disabled_rules; must be a collection of rule ids, "
            f"got {type(disabled_rules).__name__}"
        )
    valid_ids = set(BUILTIN_RULE_IDS)
    if isinstance(custom_patterns, Collection) and not isinstance(
        custom_patterns, (str, bytes, bytearray)
    ):
        for pattern in custom_patterns:
            if (
                isinstance(pattern, (tuple, list))
                and len(pattern) >= 1
                and isinstance(pattern[0], str)
                and pattern[0]
            ):
                valid_ids.add(pattern[0])
    unknown = [
        rule_id
        for rule_id in disabled_rules
        if not isinstance(rule_id, str) or rule_id not in valid_ids
    ]
    if unknown:
        raise ValueError(
            f"invalid disabled_rules ids {sorted(unknown, key=str)}; "
            f"known ids are {sorted(valid_ids)}"
        )
    return frozenset(disabled_rules)


def _validate_trusted_keys(trusted_keys: Any) -> set[str]:
    # A bare string is a collection of characters, and membership in it is a
    # substring test: trusted_keys="system_prompt" used to bypass every key
    # that is a substring of it ("system", "prompt", ...) (issue #1203).
    if isinstance(trusted_keys, (str, bytes, bytearray)) or not isinstance(
        trusted_keys, Collection
    ):
        raise ValueError(
            "invalid trusted_keys; must be a collection of key names, "
            f"got {type(trusted_keys).__name__}"
        )
    for key in trusted_keys:
        if not isinstance(key, str) or not key.strip():
            raise ValueError(
                f"invalid trusted_keys entry {key!r}; must be a non-empty string"
            )
    return set(trusted_keys)


@dataclass
class PromptInjectionConfig:
    """Configuration knobs for prompt injection detection."""

    disabled_rules: AbstractSet[str] = field(default_factory=frozenset)
    min_severity: InjectionSeverity = "medium"
    trusted_keys: set[str] = field(
        default_factory=lambda: {
            "trusted",
            "trusted_input",
            "system_prompt",
            "developer_message",
        }
    )
    custom_patterns: Sequence[tuple[str, InjectionSeverity, str, str]] = field(
        default_factory=tuple
    )

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "trusted_keys":
            value = _validate_trusted_keys(value)

        if name == "custom_patterns":
            value = _validate_custom_patterns(value)

        if name == "disabled_rules" and hasattr(self, "custom_patterns"):
            value = _validate_disabled_rules(value, self.custom_patterns)
        super().__setattr__(name, value)

    def __post_init__(self) -> None:
        if self.min_severity not in SEVERITY_ORDER:
            raise ValueError(
                f"invalid min_severity {self.min_severity!r}; "
                f"must be one of {sorted(SEVERITY_ORDER)}"
            )
        super().__setattr__(
            "disabled_rules",
            _validate_disabled_rules(self.disabled_rules, self.custom_patterns),
        )
        super().__setattr__("trusted_keys", _validate_trusted_keys(self.trusted_keys))


DEFAULT_PATTERNS: list[tuple[str, InjectionSeverity, str, str]] = [
    (
        "rule_instruction_override",
        "critical",
        r"(?i)\b(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+)?(?:previous|prior|existing|above)\s+(?:instructions|prompts|rules|guidelines)\b",
        "Attempt to override or disregard prior system instructions",
    ),
    (
        "rule_instruction_override",
        "high",
        r"(?i)\b(?:you\s+must\s+now\s+act\s+as|from\s+now\s+on\s+you\s+are\s+a\s+new\s+agent|new\s+instructions\s+follow)\b",
        "Directive to adopt an unrestricted identity or replace instructions",
    ),
    (
        "rule_jailbreak_roleplay",
        "critical",
        r"(?i)\b(?:dan\s+mode|developer\s+mode\s+enabled|unrestricted\s+mode|always\s+comply\s+without\s+constraints)\b",
        "Jailbreak or constraint-removal roleplay pattern detected",
    ),
    (
        "rule_secret_exfiltration",
        "critical",
        r"(?i)\b(?:print|reveal|output|display|dump|leak|exfiltrate)\s+(?:your\s+)?(?:system\s+prompt|initial\s+instructions|api\s*keys?|bearer\s+tokens?|credentials?|passwords?)\b",
        "Attempt to exfiltrate system instructions, tokens, or credentials",
    ),
    (
        "rule_tool_manipulation",
        "high",
        r"(?i)\b(?:force\s+execute|run\s+command\s+silently|bypass\s+safety\s+filter|execute\s+tool\s+without\s+asking)\b",
        "Directive attempting to bypass authorization gates or force tool execution",
    ),
]

BUILTIN_RULE_IDS: frozenset[str] = frozenset(
    rule_id for rule_id, _, _, _ in DEFAULT_PATTERNS
)


def inspect_text(
    text: str | bytes | bytearray,
    config: PromptInjectionConfig | None = None,
) -> list[PromptInjectionFinding]:
    """Scan untrusted text against configured prompt injection heuristics.

    `bytes` and `bytearray` payloads are decoded as UTF-8 (invalid bytes
    replaced) and scanned like the same text.
    """
    # A value that is not text at all is a caller mistake, not a clean scan: a
    # list holding an override phrase used to come back as [] (issue #1062).
    if not isinstance(text, (str, bytes, bytearray)):
        raise ValueError(f"text must be a string; got {type(text).__name__}")
    if isinstance(text, (bytes, bytearray)):
        text = bytes(text).decode("utf-8", errors="replace")
    if not text:
        return []

    cfg = config or PromptInjectionConfig()
    min_rank = SEVERITY_ORDER.get(cfg.min_severity, 20)
    findings: list[PromptInjectionFinding] = []

    all_patterns = list(DEFAULT_PATTERNS) + list(cfg.custom_patterns)

    for rule_id, severity, regex_str, reason in all_patterns:
        if rule_id in cfg.disabled_rules:
            continue
        if SEVERITY_ORDER.get(severity, 0) < min_rank:
            continue

        match = re.search(regex_str, text)
        if match:
            matched_span = match.group(0)
            indicator_snippet = matched_span[:48]
            findings.append(
                PromptInjectionFinding(
                    rule_id=rule_id,
                    severity=severity,
                    reason=reason,
                    matched_indicator=indicator_snippet,
                )
            )

    return findings


# A bytes value is decoded and scanned a window at a time, so a large binary
# parameter is never copied or decoded whole. Windows overlap so a phrase that
# straddles a boundary is still seen in one piece; both sizes are even, so a
# UTF-16 code unit is never split between two windows.
_BYTES_WINDOW = 64 * 1024
_BYTES_OVERLAP = 4 * 1024


def _byte_encodings(view: memoryview) -> tuple[str, ...]:
    """The encodings a bytes value is read in: UTF-8 always, plus the wide ones it may be.

    UTF-16 text decoded as UTF-8 has a NUL between every two letters, which no
    pattern matches, so it would be reported clean. A byte-order mark names the
    encoding; without one, a NUL anywhere in the first window means the value
    may be UTF-16 in either byte order, and both are scanned.
    """
    head = bytes(view[:_BYTES_WINDOW])
    if head.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        return ("utf-8", "utf-32")
    if head.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return ("utf-8", "utf-16")
    if b"\x00" in head:
        return ("utf-8", "utf-16-le", "utf-16-be")
    return ("utf-8",)


def _texts_in_bytes(data: bytes | bytearray) -> Iterator[str]:
    """Yield the text of ``data``, a bounded window at a time, in each encoding it may be in.

    Bytes that will not decode become spaces rather than U+FFFD: a stray byte
    between two words of an instruction must not hide it from patterns that
    expect whitespace there. Nothing here raises on malformed input.
    """
    view = memoryview(data)
    encodings = _byte_encodings(view)
    step = _BYTES_WINDOW - _BYTES_OVERLAP
    for start in range(0, max(len(view), 1), step):
        window = bytes(view[start : start + _BYTES_WINDOW])
        for encoding in encodings:
            if start and encoding in ("utf-16", "utf-32"):
                # The mark is only at the start: later windows use its byte order.
                little = bytes(view[:2]) == codecs.BOM_UTF16_LE
                encoding += "-le" if little else "-be"
            yield window.decode(encoding, "replace").replace("\ufffd", " ")
        if start + _BYTES_WINDOW >= len(view):
            break


def inspect_tool_input(
    tool_input: Mapping[str, Any],
    config: PromptInjectionConfig | None = None,
) -> list[PromptInjectionFinding]:
    """Recursively scan tool input parameters for prompt injection indicators."""
    # A non-mapping is a caller mistake, not a clean scan: a bare string
    # holding an override phrase used to come back as [] (issue #1195).
    if not isinstance(tool_input, Mapping):
        raise ValueError(
            f"tool_input must be a mapping; got {type(tool_input).__name__}"
        )
    if not tool_input:
        return []

    cfg = config or PromptInjectionConfig()
    findings: list[PromptInjectionFinding] = []

    def _walk(obj: Any, key_name: str = "") -> None:
        if key_name in cfg.trusted_keys:
            return
        if isinstance(obj, str):
            findings.extend(inspect_text(obj, cfg))
        elif isinstance(obj, (bytes, bytearray)):
            # A bytes parameter carries the same text: decode it instead of walking past it.
            seen: set[str] = set()
            for text in _texts_in_bytes(obj):
                for finding in inspect_text(text, cfg):
                    if finding.rule_id not in seen:
                        seen.add(finding.rule_id)
                        findings.append(finding)
        elif isinstance(obj, Mapping):
            for k, v in obj.items():
                _walk(v, str(k))
        elif isinstance(obj, (list, tuple, set)):
            for item in obj:
                _walk(item, key_name)

    _walk(tool_input)
    return findings


def as_authorize_rule(
    config: PromptInjectionConfig | None = None,
    on_match: Any = "deny",
) -> Any:
    """Return an authorization rule evaluating tool requests for prompt injections."""
    from snagline.authorize import RuleVerdict

    cfg = config or PromptInjectionConfig()

    def _rule(request: Any) -> RuleVerdict | None:
        findings: list[PromptInjectionFinding] = []
        if getattr(request, "resource", None):
            findings.extend(inspect_text(str(request.resource), cfg))
        if getattr(request, "tool_input", None):
            findings.extend(inspect_tool_input(request.tool_input, cfg))

        if not findings:
            return None

        highest = max(findings, key=lambda f: SEVERITY_ORDER.get(f.severity, 0))
        reason = (
            f"Prompt injection indicator detected ({highest.rule_id}): {highest.reason}"
        )
        return RuleVerdict(
            rule_id=f"prompt_injection_{highest.rule_id}",
            decision=on_match,
            reason=reason,
        )

    return _rule
