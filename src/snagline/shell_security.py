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

"""Deterministic shell command threat detection (issue #638).

Inspects a command *string* before execution and returns structured findings.
It never runs the command, never shells out, and never changes Monitor
runtime behaviour. Findings are meant to feed ``snagline.authorize.Policy``
so an operator can map them to allow / ask / deny.

Design constraints
------------------
* Deterministic: same command + config always yields the same findings.
* Modular: each rule is an independently testable callable.
* Privacy: findings carry a one-way ``command_signature``, not the raw
  command text. Reasons name the rule and a short pattern class only.
* Not a shell parser: see ``LIMITATIONS`` below and docs/SHELL_SECURITY.md.

LIMITATIONS / known bypass classes
----------------------------------
False negatives (commands that may slip through):
* Nested / mismatched quotes that hide a token from simple regex.
* Multi-stage indirection (``x=rm; $x -rf /``) after assignment.
* Encoding layers beyond the common ``base64 -d | sh`` shape
  (xxd, od, printf octal chains, custom decoders).
* Unicode lookalikes / homoglyphs in command names.
* Non-POSIX shells (cmd.exe, PowerShell) -- patterns target sh/bash.
* Commands split across several tool calls (state is not tracked).

False positives (benign commands that may still match):
* Documentation strings that literally contain ``rm -rf`` in an echo/heredoc
  without quotes the heuristic trusts.
* Legitimate ``curl ... | jq`` pipelines that share the pipe shape with
  ``curl | sh`` (the pipe-to-interpreter rule is deliberately narrow).
* Test fixtures and dry-run scripts that mention destructive tokens.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

from snagline.events import make_signature

ShellSeverity = Literal["info", "warning", "critical"]

#: Strictness order used when picking the strongest finding.
_SEVERITY_RANK: dict[ShellSeverity, int] = {
    "info": 0,
    "warning": 1,
    "critical": 2,
}

#: A detection rule: (command_text) -> finding or None.
ShellRuleFn = Callable[[str], "ShellFinding | None"]


@dataclass(frozen=True, slots=True)
class ShellFinding:
    """One structured hit from :func:`inspect_command`.

    ``command_signature`` is a SHA-256 digest suitable for logs. The raw
    command is intentionally absent so sinks and audit trails do not retain
    shell contents by default.
    """

    rule_id: str
    severity: ShellSeverity
    reason: str
    command_signature: str


@dataclass(frozen=True, slots=True)
class ShellThreatConfig:
    """Which rules run and how findings map to an authorize decision.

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
        Optional rule ids for custom ``extra_rules`` passed to
        :func:`inspect_command`, allowing them to be referenced in
        ``enabled_rules``, ``disabled_rules``, and ``severity_overrides``.
    """

    enabled_rules: frozenset[str] | None = None
    disabled_rules: frozenset[str] = frozenset()
    severity_overrides: Mapping[str, ShellSeverity] = field(default_factory=dict)
    min_severity: ShellSeverity = "warning"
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
# Built-in rules (each independently testable)
# ---------------------------------------------------------------------------

# Word-ish token: command name at start or after a shell separator (issue #650).
# Allows optional sudo and path-qualified executables (e.g. /bin/rm, /usr/bin/rm).
_SEP = r"(?:^|[;|&`\n]|\$\(|\(\s*)\s*(?:sudo\s+)?(?:(?:/[a-zA-Z0-9_.-]+)+/)?\s*"

_RM_FLAGS = (
    r"rm\s+(?:-[a-zA-Z0-9_-]+\s+)*"
    r"(?:"
    r"-[a-zA-Z]*[rf][a-zA-Z]*[rf][a-zA-Z]*"
    r"|-[a-zA-Z]*r[a-zA-Z]*(?:\s+-[a-zA-Z0-9_-]+)*\s+-[a-zA-Z]*f[a-zA-Z]*"
    r"|-[a-zA-Z]*f[a-zA-Z]*(?:\s+-[a-zA-Z0-9_-]+)*\s+-[a-zA-Z]*r[a-zA-Z]*"
    r"|--(?:recursive\s+(?:-[a-zA-Z0-9_-]+\s+)*--force|force\s+(?:-[a-zA-Z0-9_-]+\s+)*--recursive)"
    r")\b"
)

_DESTRUCTIVE = re.compile(
    _SEP + r"(?:"
    rf"{_RM_FLAGS}"
    r"|mkfs(?:\.\w+)?\b"
    r"|dd\s+.*\bof\s*=\s*/dev/"
    r"|shred\b"
    r"|wipefs\b"
    r"|:\(\)\s*\{\s*:\|:&\s*\}\s*;:"  # classic fork bomb
    r")",
    re.IGNORECASE | re.DOTALL,
)

_SHELL_INTERP = r"(?:sudo\s+)?(?:(?:/[a-zA-Z0-9_.-]+)+/)?(?:ba|z|da)?sh\b"

_PIPE_TO_SHELL = re.compile(
    rf"(?:curl|wget|fetch)\b[^|;]*\|\s*{_SHELL_INTERP}"
    rf"|(?:curl|wget|fetch)\b[^|;]*\|\s*{_SHELL_INTERP}\s+-s\b"
    rf"|\b{_SHELL_INTERP}\s+-c\s+.*(?:curl|wget)\b",
    re.IGNORECASE,
)

_CHAINING = re.compile(
    rf"(?:;|\n|&&|\|\||`|\$\([^)]+\)|\|\s*{_SHELL_INTERP})",
)

_UNSAFE_DEST = r"/(?:dev/(?:sd|nvme|vd)|etc/|boot/)"

_UNSAFE_REDIRECT = re.compile(
    rf"(?:>>?|[0-9]+>>?|Tee-Object)\s*{_UNSAFE_DEST}"
    rf"|\|\s*(?:sudo\s+)?(?:(?:/[a-zA-Z0-9_.-]+)+/)?tee(?:\s+-[a-zA-Z]+)*\s+{_UNSAFE_DEST}",
    re.IGNORECASE,
)

_OBFUSCATION = re.compile(
    r"(?:"
    r"base64\s+-d\b[^|;]*\|\s*(?:ba)?sh\b"
    r"|base64\s+--decode\b[^|;]*\|\s*(?:ba)?sh\b"
    r"|\beval\b"
    r"|\$\{IFS\}"
    r"|\\x[0-9a-fA-F]{2}"
    r"|\$\(\s*(?:printf|echo)\b"
    r")",
    re.IGNORECASE,
)


def _normalize_command(command: str | bytes | bytearray) -> str | None:
    """Decode bytes-like commands to text; return None for unsupported types."""
    if isinstance(command, (bytes, bytearray)):
        return bytes(command).decode("utf-8", errors="replace")
    if isinstance(command, str):
        return command
    return None


def rule_destructive(command: str | bytes | bytearray) -> ShellFinding | None:
    """Flag classic destructive / disk-wiping command shapes."""
    text = _normalize_command(command)
    if text is None or not _DESTRUCTIVE.search(text):
        return None
    return _finding(
        "destructive_command",
        "critical",
        "destructive or disk-wiping command pattern",
        text,
    )


def rule_pipe_to_shell(command: str | bytes | bytearray) -> ShellFinding | None:
    """Flag download-and-execute via curl/wget piped to a shell."""
    text = _normalize_command(command)
    if text is None or not _PIPE_TO_SHELL.search(text):
        return None
    return _finding(
        "pipe_to_shell",
        "critical",
        "remote content piped to a shell interpreter",
        text,
    )


def rule_chaining(command: str | bytes | bytearray) -> ShellFinding | None:
    """Flag multi-command chaining and command substitution.

    Benign one-liners with ``&&`` are common; severity stays at warning so
    operators can ask rather than hard-deny. Combine with other rules for
    critical paths.
    """
    text = _normalize_command(command)
    if text is None or not _CHAINING.search(text):
        return None
    return _finding(
        "command_chaining",
        "warning",
        "command chaining or substitution construct",
        text,
    )


def rule_unsafe_redirect(command: str | bytes | bytearray) -> ShellFinding | None:
    """Flag redirection toward device nodes or system paths."""
    text = _normalize_command(command)
    if text is None or not _UNSAFE_REDIRECT.search(text):
        return None
    return _finding(
        "unsafe_redirect",
        "critical",
        "redirection toward a device or system path",
        text,
    )


def rule_obfuscation(command: str | bytes | bytearray) -> ShellFinding | None:
    """Flag common obfuscation / dynamic-eval shapes."""
    text = _normalize_command(command)
    if text is None or not _OBFUSCATION.search(text):
        return None
    return _finding(
        "obfuscation",
        "critical",
        "obfuscation or dynamic-eval construct",
        text,
    )


def _finding(
    rule_id: str,
    severity: ShellSeverity,
    reason: str,
    command: str,
) -> ShellFinding:
    return ShellFinding(
        rule_id=rule_id,
        severity=severity,
        reason=reason,
        command_signature=make_signature("shell_command", None, command),
    )


#: Default rule table. Order is stable for deterministic output ordering.
BUILTIN_RULES: tuple[tuple[str, ShellRuleFn], ...] = (
    ("destructive_command", rule_destructive),
    ("pipe_to_shell", rule_pipe_to_shell),
    ("command_chaining", rule_chaining),
    ("unsafe_redirect", rule_unsafe_redirect),
    ("obfuscation", rule_obfuscation),
)

BUILTIN_RULE_IDS: frozenset[str] = frozenset(rule_id for rule_id, _ in BUILTIN_RULES)


def inspect_command(
    command: str | bytes | bytearray,
    config: ShellThreatConfig | None = None,
    *,
    extra_rules: Sequence[tuple[str, ShellRuleFn]] = (),
) -> tuple[ShellFinding, ...]:
    """Inspect ``command`` and return zero or more findings.

    Pure function: no subprocess, no ``os.system``, no file writes. Empty or
    whitespace-only input yields no findings.
    """
    text = _normalize_command(command)
    if text is None or not text.strip():
        return ()
    cfg = config or ShellThreatConfig()
    active_builtin = _active_rule_ids(cfg)
    findings: list[ShellFinding] = []
    for rule_id, fn in (*BUILTIN_RULES, *extra_rules):
        if rule_id in BUILTIN_RULE_IDS:
            if rule_id not in active_builtin:
                continue
        else:
            if cfg.enabled_rules is not None and rule_id not in cfg.enabled_rules:
                continue
            if rule_id in cfg.disabled_rules:
                continue
        hit = fn(text)
        if hit is None:
            continue
        override = cfg.severity_overrides.get(hit.rule_id)
        if override is not None:
            hit = ShellFinding(
                rule_id=hit.rule_id,
                severity=override,
                reason=hit.reason,
                command_signature=hit.command_signature,
            )
        findings.append(hit)
    # Stable order: severity desc, then rule_id asc (deterministic).
    findings.sort(key=lambda f: (-_SEVERITY_RANK[f.severity], f.rule_id))
    return tuple(findings)


def _active_rule_ids(cfg: ShellThreatConfig) -> frozenset[str]:
    base = (
        BUILTIN_RULE_IDS if cfg.enabled_rules is None else frozenset(cfg.enabled_rules)
    )
    return frozenset(base - frozenset(cfg.disabled_rules))


def strongest_severity(
    findings: Sequence[ShellFinding],
) -> ShellSeverity | None:
    """Highest severity among findings, or ``None`` when empty."""
    if not findings:
        return None
    return max(findings, key=lambda f: _SEVERITY_RANK[f.severity]).severity


def findings_at_or_above(
    findings: Sequence[ShellFinding],
    minimum: ShellSeverity,
) -> tuple[ShellFinding, ...]:
    """Filter findings to those at least as severe as ``minimum``."""
    if not isinstance(minimum, str) or minimum not in _SEVERITY_RANK:
        allowed = ", ".join(repr(k) for k in _SEVERITY_RANK)
        raise ValueError(f"minimum severity must be one of {allowed}; got {minimum!r}")
    floor = _SEVERITY_RANK[minimum]
    return tuple(f for f in findings if _SEVERITY_RANK[f.severity] >= floor)


#: Tool names commonly backed by a shell. Used to keep shell inspection running
#: when the caller-supplied action label carries no information (issues #684,
#: #734): a harness that cannot tell which action a tool performs must not be
#: able to silently opt its commands out of shell inspection.
_SHELL_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "bash",
        "sh",
        "terminal",
        "exec",
        "cmd",
        "shell",
        "execute_code",
    }
)


def is_shell_request(
    tool_name: str,
    action: str,
    tool_input: Mapping[str, Any] | None = None,
) -> bool:
    """Decide whether a request should be inspected for shell threats.

    ``execute`` always qualifies. An ``unknown`` action still qualifies when the
    tool name denotes a shell or the payload carries a ``command`` key, so
    hosts such as the CLI's ``eval`` subcommand -- which defaults to an
    uninformative action label -- cannot make a destructive command pass as
    ``ALLOW`` (issue #734). Any other action label is taken at face value,
    matching what :func:`as_authorize_rule` enforces.
    """
    if action == "execute":
        return True
    if action != "unknown":
        return False
    if tool_input is not None and "command" in tool_input:
        return True
    return tool_name.lower() in _SHELL_TOOL_NAMES


def as_authorize_rule(config: ShellThreatConfig | None = None):
    """Build a ``snagline.authorize.Rule`` from shell threat findings.

    Lazy-imports authorize so this module stays usable without pulling the
    whole policy engine. Non-execute ``ToolRequest`` values are ignored.
    """
    from snagline.authorize import RuleVerdict, ToolRequest

    cfg = config or ShellThreatConfig()

    def _rule(request: ToolRequest) -> RuleVerdict | None:
        if not is_shell_request(request.tool_name, request.action, request.tool_input):
            return None
            return None
        if request.resource and (
            request.resource.endswith("...<truncated>") or len(request.resource) > 4096
        ):
            return RuleVerdict(
                rule_id="shell_threats",
                decision=cfg.decision,
                reason="command exceeds maximum length or is truncated",
            )
        # Prefer full command from tool_input if available to avoid truncation
        # bypasses when request.resource was bounded (issue #650).
        cmd = request.resource or ""
        if isinstance(request.tool_input, dict):
            raw = request.tool_input.get("command")
            if isinstance(raw, str) and len(raw) > len(cmd):
                cmd = raw
        if not cmd:
            return None
        hits = findings_at_or_above(
            inspect_command(cmd, cfg),
            cfg.min_severity,
        )
        if not hits:
            return None
        top = hits[0]
        # Reason names rule ids and signature only -- never the raw command.
        ids = ",".join(h.rule_id for h in hits)
        return RuleVerdict(
            rule_id="shell_threats",
            decision=cfg.decision,
            reason=(
                f"shell threat ({ids}) severity={top.severity} "
                f"sig={top.command_signature[:12]}"
            ),
        )

    return _rule
