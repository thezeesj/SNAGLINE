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

"""Dedicated security risk scoring engine.

Evaluates pre-execution tool requests independently of runtime failure risk,
producing a deterministic composite security score (0-100 scale) with explainable
contributing factors and policy threshold integration.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from snagline.authorize import Decision

logger = logging.getLogger("snagline")


@dataclass(frozen=True)
class SecurityFactor:
    """Individual component contributing to the composite security risk score."""

    name: str
    impact: float
    reason: str
    rule_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "impact": round(self.impact, 2),
            "reason": self.reason,
            "rule_id": self.rule_id,
        }


@dataclass(frozen=True)
class SecurityScoreResult:
    """Composite security evaluation outcome."""

    score: float
    decision: Decision
    factors: list[SecurityFactor] = field(default_factory=list)
    rule_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": round(self.score, 2),
            "decision": self.decision,
            "factors": [f.to_dict() for f in self.factors],
            "rule_ids": self.rule_ids,
        }


DEFAULT_TOOL_SENSITIVITIES: dict[str, float] = {
    "bash": 35.0,
    "terminal": 35.0,
    "sh": 35.0,
    "zsh": 35.0,
    "write": 20.0,
    "edit": 20.0,
    "patch": 20.0,
    "delete": 30.0,
    "rm": 30.0,
    "read": 5.0,
    "read_file": 5.0,
    "write_file": 20.0,
    "execute_command": 35.0,
    "run_command": 35.0,
    "grep": 5.0,
    "find": 5.0,
    "ls": 5.0,
}

FINDING_SEVERITY_IMPACTS: dict[str, float] = {
    "info": 10.0,
    "low": 10.0,
    "medium": 25.0,
    "warning": 35.0,
    "high": 50.0,
    "critical": 80.0,
}


def _validate_sensitivity(value: float, label: str) -> float:
    """Validate that a baseline sensitivity is finite and within [0.0, 100.0].

    Text, bytes and ``None`` are turned away before ``float()`` runs, because
    ``float("50")`` and ``float(b"50")`` would accept them silently (#1014).
    Other types still go through ``float()``, so ``Decimal`` and numpy scalars
    keep working.
    """
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a number, not bool (got {value!r})")
    if value is None or isinstance(value, (str, bytes, bytearray)):
        raise ValueError(f"{label} must be a number; got {value!r}")
    try:
        parsed = float(value)
    except OverflowError:
        # an int too large for a float: a number, but far outside [0, 100]
        raise ValueError(
            f"{label} must be within [0.0, 100.0], got {value!r}"
        ) from None
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a number; got {value!r}") from None
    if not math.isfinite(parsed):
        raise ValueError(f"{label} must be finite, got {value!r}")
    if not (0.0 <= parsed <= 100.0):
        raise ValueError(f"{label} must be within [0.0, 100.0], got {value!r}")
    return parsed


def _validate_threshold(value: object, label: str) -> float:
    """Return a threshold as a float, or raise ``ValueError`` naming it.

    A str, bytes, ``None`` or other non-number used to reach the chained
    range comparison below as-is and raise ``TypeError``, which a caller's
    ``except ValueError`` guard did not see (issue #1008).

    ``float()`` decides what a number is, so ``Decimal`` and ``Fraction``
    thresholds keep working as they did before the guard. The text types are
    turned away first because ``float("40")`` would accept them.
    """
    if value is None or isinstance(value, (bool, str, bytes, bytearray)):
        raise ValueError(f"{label} must be a number; got {value!r}")
    try:
        return float(value)  # type: ignore[arg-type]
    except OverflowError:
        # an int too large for a float: a number, but far outside [0, 100]
        raise ValueError(f"{label} must be within [0, 100]; got {value!r}") from None
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a number; got {value!r}") from None


class SecurityScoringEngine:
    """Calculates deterministic composite security risk score on a 0-100 scale."""

    def __init__(
        self,
        ask_threshold: float = 40.0,
        deny_threshold: float = 75.0,
        tool_sensitivities: Mapping[str, float] | None = None,
        unknown_tool_sensitivity: float = 25.0,
        fail_closed: bool = False,
    ) -> None:
        if not isinstance(fail_closed, bool):
            raise ValueError(
                f"fail_closed must be a boolean; got {type(fail_closed).__name__}"
            )
        if isinstance(ask_threshold, bool) or isinstance(deny_threshold, bool):
            raise ValueError(
                f"Thresholds must be numbers, not bool (got ask={ask_threshold!r}, deny={deny_threshold!r})"
            )
        ask = _validate_threshold(ask_threshold, "ask_threshold")
        deny = _validate_threshold(deny_threshold, "deny_threshold")
        try:
            # Compare the values as given, as before #1008: a Fraction a hair
            # above 100 must not round onto the boundary and pass.
            in_range = bool(0.0 <= ask_threshold <= deny_threshold <= 100.0)
        except (TypeError, ArithmeticError):
            # two exact types that do not compare (Decimal with Fraction), or Decimal("NaN")
            in_range = 0.0 <= ask <= deny <= 100.0
        if not in_range:
            raise ValueError(
                f"Invalid thresholds: expected 0 <= ask ({ask_threshold}) <= deny ({deny_threshold}) <= 100"
            )
        self.ask_threshold = ask
        self.deny_threshold = deny
        # Reject non-finite or out-of-range sensitivities at construction rather
        # than at evaluate(): NaN collapses threshold checks to False, and
        # negative values cancel critical findings into a 0.0 "allow" score (issue #802).
        self.unknown_tool_sensitivity = _validate_sensitivity(
            unknown_tool_sensitivity, "unknown_tool_sensitivity"
        )
        self.fail_closed = fail_closed

        self.tool_sensitivities: dict[str, float] = dict(DEFAULT_TOOL_SENSITIVITIES)
        if tool_sensitivities is not None and not isinstance(
            tool_sensitivities, Mapping
        ):
            raise ValueError(
                "tool_sensitivities must be a mapping of tool name to sensitivity; "
                f"got {type(tool_sensitivities).__name__}"
            )
        if tool_sensitivities:
            seen: set[str] = set()
            for k, v in tool_sensitivities.items():
                if not isinstance(k, str):
                    raise ValueError(
                        f"tool_sensitivities keys must be strings; got {k!r}"
                    )
                # evaluate() looks up tool_name.strip().lower(), so store the
                # same form. A blank key could never match and would silently
                # leave the tool on the unknown-tool penalty (#1199).
                normalized = k.strip().lower()
                if not normalized:
                    raise ValueError(
                        "tool_sensitivities keys must be non-empty, "
                        f"non-whitespace strings; got {k!r}"
                    )
                # Two supplied keys that normalize to the same name would
                # silently overwrite each other, so the lower value could
                # win by iteration order. Overriding a built-in default is
                # still fine, that is not a duplicate in the supplied map.
                if normalized in seen:
                    raise ValueError(
                        "tool_sensitivities keys must be unique after "
                        f"stripping and lowercasing; got duplicate {k!r}"
                    )
                seen.add(normalized)
                self.tool_sensitivities[normalized] = _validate_sensitivity(
                    v, f"tool_sensitivities[{k!r}]"
                )

    def evaluate(
        self,
        tool_name: str,
        action: str = "unknown",
        resource: str | None = None,
        findings: list[dict[str, Any]] | None = None,
    ) -> SecurityScoreResult:
        """Evaluate a tool invocation and calculate its composite security risk score."""
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise ValueError("tool_name must be a non-empty, non-whitespace string")
        if not isinstance(action, str):
            raise ValueError("action must be a string")
        if findings is not None:
            if not isinstance(findings, (list, tuple)):
                raise ValueError(
                    "findings must be a list or tuple of mappings, or None; "
                    f"got {type(findings).__name__}"
                )
            for index, item in enumerate(findings):
                if not isinstance(item, Mapping):
                    raise ValueError(
                        f"findings[{index}] must be a mapping; "
                        f"got {type(item).__name__}"
                    )
        factors: list[SecurityFactor] = []
        rule_ids: list[str] = []

        # 1. Base Tool Sensitivity Factor
        t_key = tool_name.strip().lower()
        a_key = action.strip().lower() if action else ""
        if t_key in self.tool_sensitivities:
            t_impact = self.tool_sensitivities[t_key]
            factors.append(
                SecurityFactor(
                    name="tool_sensitivity",
                    impact=t_impact,
                    reason=f"Base sensitivity for tool {tool_name!r} is {t_impact:.1f}",
                )
            )
        elif a_key and a_key in self.tool_sensitivities:
            # Unrecognized tool name, but the caller told us what the tool does:
            # fall back to the action-word sensitivity (e.g. action="delete").
            t_impact = self.tool_sensitivities[a_key]
            factors.append(
                SecurityFactor(
                    name="tool_sensitivity",
                    impact=t_impact,
                    reason=(
                        f"Base sensitivity for tool {tool_name!r} "
                        f"(action {action!r}) is {t_impact:.1f}"
                    ),
                )
            )
        else:
            factors.append(
                SecurityFactor(
                    name="unknown_tool_penalty",
                    impact=self.unknown_tool_sensitivity,
                    reason=f"Unrecognized tool {tool_name!r} assigned baseline sensitivity {self.unknown_tool_sensitivity:.1f}",
                )
            )

        # 2. Findings Impact
        if findings:
            for index, item in enumerate(findings):
                if "rule_id" in item:
                    r_id = item["rule_id"]
                    if not isinstance(r_id, str) or not r_id.strip():
                        raise ValueError(
                            f"findings[{index}].rule_id must be a non-empty string; "
                            f"got {type(r_id).__name__}"
                        )
                else:
                    r_id = "unspecified_rule"
                if "reason" in item:
                    reason = item["reason"]
                    if not isinstance(reason, str):
                        raise ValueError(
                            f"findings[{index}].reason must be a string; "
                            f"got {type(reason).__name__}"
                        )
                else:
                    reason = f"Security finding from {r_id}"
                sev = str(item.get("severity", "medium")).lower()
                impact = FINDING_SEVERITY_IMPACTS.get(sev)
                if impact is None:
                    # Keep the medium-equivalent default so scoring never crashes,
                    # but surface the unrecognized severity instead of hiding it (#781).
                    logger.warning(
                        "snagline: unknown finding severity %r for rule %r; "
                        "scoring it as 25.0",
                        item.get("severity"),
                        r_id,
                    )
                    impact = 25.0
                factors.append(
                    SecurityFactor(
                        name=f"finding_{r_id}",
                        impact=impact,
                        reason=reason,
                        rule_id=r_id,
                    )
                )
                if r_id not in rule_ids:
                    rule_ids.append(r_id)

        # Compute aggregate raw score with diminishing returns above 50
        raw_sum = sum(f.impact for f in factors)
        if raw_sum > 50.0:
            excess = raw_sum - 50.0
            composite_score = 50.0 + (excess * 0.75)
        else:
            composite_score = raw_sum

        composite_score = min(max(composite_score, 0.0), 100.0)

        # Determine threshold decision
        if composite_score >= self.deny_threshold:
            decision: Decision = "deny"
        elif composite_score >= self.ask_threshold:
            decision = "ask"
        else:
            decision = "allow"

        return SecurityScoreResult(
            score=composite_score,
            decision=decision,
            factors=factors,
            rule_ids=rule_ids,
        )

    def as_authorize_rule(self) -> Any:
        """Create a pre-execution authorization rule driven by security risk score."""
        from snagline.authorize import RuleVerdict

        def _rule(request: Any) -> RuleVerdict | None:
            result = self.evaluate(
                tool_name=request.tool_name,
                action=request.action,
                resource=str(request.resource) if request.resource else None,
            )
            if result.decision == "allow":
                return None

            reason = f"Security risk score {result.score:.1f}/100 exceeds threshold: {result.decision}"
            return RuleVerdict(
                rule_id="security_scoring",
                decision=result.decision,
                reason=reason,
            )

        return _rule
