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

"""Failure risk payload emitted by detectors and consumed by sinks.

A ``FailureRisk`` deliberately carries NO raw content (no prompt, no response,
no ``StepEvent.metadata``). This is what keeps alerting channels (webhook,
Slack) from becoming accidental data-exfiltration paths (project.md §11).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Literal, get_args

TriggerType = Literal[
    "loop",
    "error_cascade",
    "latency_anomaly",
    "goal_drift",
    "ml_ensemble",
    "stagnation",
    # Horizon detectors (issues #84/#85/#86). Trigger names are API: the
    # CONTINUUM risk-policy proposal maps them to recovery modes by string.
    "token_runaway",
    "budget_breach",
    "meltdown",
    "silent_abort",
    # Governance decay across context compactions (issue #90). Driven by the
    # adapter-defined action types "compaction" / "constraint_present"; see
    # detectors/compaction_tripwire.py for the contract.
    "governance_decay",
    # Horizon-scale time axis (issue #92). Derived by the Monitor from
    # StepEvent timestamps at the top of ingest() -- never from the wall
    # clock, so replay stays deterministic. "idle_gap" marks a silence
    # between consecutive ingests; "wall_clock_budget" covers both the
    # single pre-breach warning (score 0.7, kept inside the "warning" band so
    # it is not paged like the breach) and the breach itself (1.0).
    "idle_gap",
    "wall_clock_budget",
    # Loop hardening modes (issue #89) and the side-effect guard. These are
    # emitted alongside the plain "loop" trigger by detectors/loop.py and
    # detectors/side_effect_guard.py; like every other entry above, the
    # trigger names are API -- CONTINUUM's risk-policy table maps
    # "side_effect_duplicate" to ABORT + immediate reconcile by name.
    "near_duplicate_loop",
    "cycle",
    "stall",
    "side_effect_duplicate",
]

# Runtime mirror of the TriggerType literal, derived from it so the built-in
# set is defined exactly once (issue #908). Custom detectors may also emit
# their own trigger names, provided they use the same lowercase snake_case
# shape as the built-ins.
_TRIGGER_VALUES = frozenset(get_args(TriggerType))
_TRIGGER_NAME_RE = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*")

# Severity ordering is informational only; sinks decide what to do with it.
SEVERITY_CRITICAL = "critical"
SEVERITY_WARNING = "warning"
SEVERITY_INFO = "info"


def _is_valid_trigger_name(value: object) -> bool:
    """Return True for a built-in or well-formed custom trigger name."""
    return isinstance(value, str) and (
        value in _TRIGGER_VALUES or _TRIGGER_NAME_RE.fullmatch(value) is not None
    )


def _is_finite_number(value: object) -> bool:
    """Return True if value is a finite int/float (excluding bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    # Integers are always finite. Passing a huge int to math.isfinite first
    # converts it to float and raises OverflowError, so only floats need the
    # finite check (the follow-up noted on PR #839 for score).
    return math.isfinite(value) if isinstance(value, float) else True


def severity_from_score(score: float) -> str:
    """Map a 0..1 risk score to a coarse severity for routing/display."""
    if score >= 0.8:
        return SEVERITY_CRITICAL
    if score >= 0.5:
        return SEVERITY_WARNING
    return SEVERITY_INFO


@dataclass(frozen=True, slots=True)
class FailureRisk:
    """A detected failure signal, dispatched to every registered sink."""

    episode_id: str
    step_id: str
    score: float  # 0.0 - 1.0
    trigger: TriggerType
    detail: str  # short human-readable explanation, no raw content
    timestamp: float
    # "" means "unset": derived from score in __post_init__. A literal
    # severity, including "warning", survives construction exactly as the
    # caller requested (issue #246). The default cannot use the string
    # "warning" itself -- it would be indistinguishable from an explicit
    # "warning" and silently re-derived, re-routing alerts in
    # min_severity-filtered sinks. "" is not a legal severity value, so it
    # can only mean "unset".
    severity: str = ""
    # Triggers whose earlier, coarser finding this risk replaces for the
    # episode. Empty (the default) means "standalone finding".
    supersedes: tuple[TriggerType, ...] = ()
    # Specific step_ids this risk retires (e.g. earlier coarse loop firings
    # that described the same repeated action).
    superseded_step_ids: tuple[str, ...] = ()
    # Specific triggers that supersede this risk (if emitted after a more
    # specific trigger already fired on the same repeated actions).
    superseded_by: tuple[TriggerType, ...] = ()

    def __post_init__(self) -> None:
        # Identity fields: sinks, monitors and snapshots group on these
        # (issue #922). A non-string or empty ID must not pass silently.
        if not isinstance(self.episode_id, str) or not self.episode_id.strip():
            raise ValueError("episode_id must be a non-empty string")
        if not isinstance(self.step_id, str) or not self.step_id.strip():
            raise ValueError("step_id must be a non-empty string")
        if not _is_finite_number(self.score) or not (0.0 <= self.score <= 1.0):
            raise ValueError("score must be a finite number in [0.0, 1.0]")
        if not _is_finite_number(self.timestamp):
            raise ValueError("timestamp must be a finite number")
        if not isinstance(self.detail, str):
            raise ValueError("detail must be a string")
        # Trigger names are public API mapped by string downstream, so a
        # malformed value would silently misroute the alert in sink payloads
        # (issue #908). Built-in names and well-formed custom detector names
        # are accepted; non-string, empty, miscased, padded, or punctuated
        # values are rejected for the trigger itself and for
        # supersedes / superseded_by elements.
        if not _is_valid_trigger_name(self.trigger):
            raise ValueError(
                f"invalid trigger {self.trigger!r}; must be a built-in "
                "trigger or a lowercase snake_case custom trigger name"
            )
        for field_name, values in (
            ("supersedes", self.supersedes),
            ("superseded_by", self.superseded_by),
        ):
            # A bare string is a caller bug: ``tuple("loop")`` would explode
            # it into one-character trigger names that each pass the name
            # check below but match nothing downstream (issue #947). Reject
            # it before normalization so the failure is loud and names the
            # parameter.
            if isinstance(values, (str, bytes)):
                raise ValueError(
                    f"{field_name} must be a list or tuple of trigger names, "
                    f"not a single {type(values).__name__}"
                )
            # Store an immutable copy so mutating a caller-owned list after
            # construction cannot bypass validation.
            normalized = tuple(values)
            object.__setattr__(self, field_name, normalized)
            for value in normalized:
                if not _is_valid_trigger_name(value):
                    raise ValueError(
                        f"invalid {field_name} trigger {value!r}; must be a "
                        "built-in trigger or a lowercase snake_case custom "
                        "trigger name"
                    )
        # superseded_step_ids keys step identity downstream (retiring
        # superseded steps in monitors and sinks); a bare string stored
        # as-is would iterate character-by-character wherever consumers
        # treat it as a sequence of ids, and a non-string element would
        # silently key nothing (issue #946). Normalize to an immutable
        # tuple like the trigger fields and require string elements.
        if isinstance(self.superseded_step_ids, (str, bytes)) or not isinstance(
            self.superseded_step_ids, (list, tuple)
        ):
            raise ValueError(
                "superseded_step_ids must be a tuple or list of step id strings; "
                f"got {type(self.superseded_step_ids).__name__}"
            )
        normalized_ids = tuple(self.superseded_step_ids)
        object.__setattr__(self, "superseded_step_ids", normalized_ids)
        for step_id in normalized_ids:
            if not isinstance(step_id, str) or not step_id.strip():
                raise ValueError(
                    f"invalid superseded_step_ids element {step_id!r}; "
                    "step ids must be non-empty strings"
                )
        # Derive a routing hint from the score only when the caller left
        # severity unset. A caller that passes `severity=` explicitly keeps
        # that value -- all three legal values, warning included.
        if self.severity == "":
            object.__setattr__(self, "severity", severity_from_score(self.score))
        # Anything else is stored verbatim today and flows into sink payloads
        # and min_severity routing as if it were meaningful (issue #901). The
        # field's contract is "unset, or one of the three legal values", so
        # reject the rest at construction like score and timestamp are.
        if self.severity not in (SEVERITY_INFO, SEVERITY_WARNING, SEVERITY_CRITICAL):
            raise ValueError(
                f"invalid severity {self.severity!r}; must be one of "
                f"{sorted((SEVERITY_INFO, SEVERITY_WARNING, SEVERITY_CRITICAL))}"
            )
