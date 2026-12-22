"""Tests for the token-runaway detector (issue #84)."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import pytest

from snagline.detectors.token_runaway import TokenRunawayDetector
from snagline.events import StepEvent


def _event(
    step_id: int,
    tokens: Any,
    episode: str = "ep",
    **kwargs: Any,
) -> StepEvent:
    tokens_out = kwargs.pop("tokens_out", None)
    event = StepEvent(
        step_id=str(step_id),
        episode_id=episode,
        timestamp=float(step_id),
        action_type="tool_call",
        action_signature=f"s{step_id}",
        tokens_in=None,
        tokens_out=None,
        error=False,
        **kwargs,
    )
    # Issue #1063 rejects wrong-typed token counts at construction; these tests
    # pin the detector's own fail-open guard, so the raw values go in after.
    object.__setattr__(event, "tokens_in", tokens)
    object.__setattr__(event, "tokens_out", tokens_out)
    return event


def _run(d: TokenRunawayDetector, events: list[StepEvent]) -> list:
    return [r for e in events if (r := d.observe(e)) is not None]


def test_sustained_burn_fires_after_warmup():
    d = TokenRunawayDetector(min_samples=10)
    warm = [_event(i, 100) for i in range(10)]
    assert _run(d, warm) == [], "warm-up must stay silent"
    hot = [_event(i, 400) for i in range(10, 15)]
    risks = _run(d, hot)
    assert risks, "sustained 4x burn must fire"
    assert risks[0].trigger == "token_runaway"


def test_stable_high_volume_no_false_positive():
    d = TokenRunawayDetector(min_samples=5)
    risks = _run(d, [_event(i, 5000) for i in range(40)])
    assert risks == [], f"stable volume false-positive: {risks}"


def test_envelope_warns_once_then_breaches_once():
    d = TokenRunawayDetector(budget_total_tokens=1000, warn_fraction=0.8)
    risks = []
    step = 0
    for expected_total in (300, 600, 900, 1200, 1500):
        risks.extend(_run(d, [_event(step, 300)]))
        step += 1
    triggers = [(r.trigger, r.score) for r in risks]
    # Step 3 (total 900 >= 80% of 1000): one warning. Step 4 (total 1200):
    # one breach. Step 5: silence -- envelope emits at most once per threshold.
    assert ("token_runaway", 0.7) in triggers
    assert ("budget_breach", 1.0) in triggers
    assert triggers.count(("budget_breach", 1.0)) == 1
    assert triggers.index(("budget_breach", 1.0)) > triggers.index(
        ("token_runaway", 0.7)
    )


def test_pre_breach_warning_stays_in_warning_severity_band():
    """Issue #537: the pre-breach warning must derive ``warning`` severity, not
    ``critical`` -- a 0.8 score reached the >= 0.8 critical band, so merely
    hitting 80% of the budget paged critical (and, under policy=halt_webhook,
    performed a halt consult reserved for the breach). The breach that follows
    stays critical. Mirrors the wall_clock_budget twin."""
    from snagline.risk import SEVERITY_CRITICAL, SEVERITY_WARNING

    d = TokenRunawayDetector(budget_total_tokens=1000, warn_fraction=0.8)
    risks = []
    for step in range(4):  # 300, 600, 900 (warn), 1200 (breach)
        risks.extend(_run(d, [_event(step, 300)]))
    by_trigger = {r.trigger: r for r in risks}
    assert by_trigger["token_runaway"].severity == SEVERITY_WARNING
    assert by_trigger["budget_breach"].severity == SEVERITY_CRITICAL


def test_events_without_tokens_are_ignored():
    d = TokenRunawayDetector(budget_total_tokens=100)
    assert d.observe(_event(0, None)) is None
    assert d._totals == {}, "no-token events must not accumulate"


@pytest.mark.parametrize(
    ("tokens_in", "tokens_out"),
    [(True, None), (None, True), (True, False), (False, True)],
)
def test_boolean_token_counts_are_ignored(
    tokens_in: bool | None, tokens_out: bool | None
):
    d = TokenRunawayDetector(budget_total_tokens=1)

    assert d.observe(_event(0, tokens_in, tokens_out=tokens_out)) is None
    assert d._totals == {}, "boolean counts must not consume the token budget"
    assert d._states == {}, "boolean counts must not satisfy CUSUM warm-up"


def test_valid_token_count_is_preserved_alongside_boolean_count():
    d = TokenRunawayDetector(budget_total_tokens=10)

    assert d.observe(_event(0, True, tokens_out=5)) is None
    assert d._totals["ep"] == 5
    assert d._states["ep"].n == 1


@pytest.mark.parametrize(
    ("tokens_in", "tokens_out"),
    [("100", None), (None, "50"), (Decimal("100"), None)],
)
def test_non_numeric_token_counts_are_ignored(tokens_in: Any, tokens_out: Any):
    d = TokenRunawayDetector(budget_total_tokens=1)

    assert d.observe(_event(0, tokens_in, tokens_out=tokens_out)) is None
    assert d._totals == {}, "non-numeric counts must not consume the token budget"
    assert d._states == {}, "non-numeric counts must not satisfy CUSUM warm-up"


def test_valid_token_count_is_preserved_alongside_non_numeric_count():
    d = TokenRunawayDetector(budget_total_tokens=10)

    assert d.observe(_event(0, "bad", tokens_out=5)) is None
    assert d._totals["ep"] == 5
    assert d._states["ep"].n == 1


def test_reset_clears_envelope_and_cusum():
    d = TokenRunawayDetector(min_samples=2, budget_total_tokens=400)
    _run(d, [_event(0, 150), _event(1, 150), _event(2, 150)])  # crosses 80% (360)
    d.reset("ep")
    assert d._totals == {}
    risks = _run(d, [_event(3, 350)])
    assert [r.trigger for r in risks] == ["token_runaway"], (
        "after reset the warning must be able to fire again"
    )


def test_state_round_trip_preserves_behavior():
    d1 = TokenRunawayDetector(min_samples=3, budget_total_tokens=2000)
    _run(d1, [_event(i, 500) for i in range(4)])  # partial progress, warned at 2000*0.8
    d2 = TokenRunawayDetector(min_samples=3, budget_total_tokens=2000)
    d2.load_state(d1.dump_state())
    rest = [_event(i, 500) for i in range(4, 6)]  # 2000 -> 2500: breach
    assert [(r.trigger, r.step_id) for r in _run(d1, rest)] == [
        (r.trigger, r.step_id) for r in _run(d2, rest)
    ], "restored detector must behave identically"


def test_zero_budget_does_not_page_at_critical_on_the_first_step():
    """Issue #317 end-to-end: ``SNAGLINE_EPISODE_TOKEN_BUDGET=0`` used to reach
    the detector and emit a score-1.0 budget_breach on the *first* token-bearing
    step (``total >= budget`` was ``10 >= 0``). The bad value is now refused at
    configuration time, so a monitor built from it never exists and no critical
    risk can be dispatched."""
    from snagline import Monitor
    from snagline.config import Config
    from snagline.sinks.base import AlertSink

    class Collect(AlertSink):
        def __init__(self) -> None:
            self.risks: list = []

        def emit(self, risk) -> None:
            self.risks.append(risk)

    sink = Collect()
    with pytest.raises(ValueError, match="episode_token_budget"):
        Monitor.default(
            config=Config(token_runaway_enabled=True, episode_token_budget=0),
            sinks=[sink],
        )
    assert sink.risks == [], "no risk may be dispatched from a rejected config"


def test_nonpositive_budget_is_rejected():
    """Issue #317: direct construction with a non-positive budget is a
    configuration error, mirroring the StagnationDetector precedent
    (issue #132): direct kwargs skip the Config check, so the detector guards
    itself."""
    for budget in (0, -1, -1000):
        with pytest.raises(ValueError, match="budget_total_tokens"):
            TokenRunawayDetector(budget_total_tokens=budget)


def test_bool_fractional_and_string_knobs_are_rejected():
    """Issue #928: explicit bool/fractional/string knob values are a
    configuration error at construction, not a silent stored value."""
    for value in (True, 100.5, "100"):
        with pytest.raises(ValueError, match="budget_total_tokens"):
            TokenRunawayDetector(budget_total_tokens=value)  # type: ignore[arg-type]
    for value in (True, 2.5, "5"):
        with pytest.raises(ValueError, match="min_samples"):
            TokenRunawayDetector(min_samples=value)  # type: ignore[arg-type]
    for value in (True, "0.5"):
        with pytest.raises(ValueError, match="warn_fraction"):
            TokenRunawayDetector(warn_fraction=value)  # type: ignore[arg-type]


def test_valid_knob_types_keep_working():
    """Issue #928 regression guard: genuine int/float values and the
    unbudgeted None path behave exactly as before."""
    d = TokenRunawayDetector(budget_total_tokens=1000, min_samples=5, warn_fraction=0.5)
    assert d.budget == 1000
    assert d.min_samples == 5
    assert d.warn_fraction == 0.5
    # A float warn_fraction stays a legal real number.
    d2 = TokenRunawayDetector(budget_total_tokens=1000, warn_fraction=0.25)
    assert d2.warn_fraction == 0.25
    # None budget still disables the envelope.
    d3 = TokenRunawayDetector(budget_total_tokens=None, min_samples=5)
    assert d3.budget is None


def test_warn_fraction_out_of_range_is_rejected():
    """Issue #317: ``warn_fraction <= 0`` put the warning threshold at or below
    zero, so it fired on the first step; ``> 1.0`` put it above the budget, so
    the breach silenced it and the warning could never fire. Both are
    configuration errors."""
    for fraction in (0.0, -0.5, 1.5):
        with pytest.raises(ValueError, match="warn_fraction"):
            TokenRunawayDetector(budget_total_tokens=1000, warn_fraction=fraction)


def test_none_budget_still_disables_the_envelope():
    """Issue #317 regression guard: the new range check must not tighten the
    documented ``None disables envelope`` contract. The CUSUM path keeps its
    own state either way; only the envelope bookkeeping is budget-gated."""
    d = TokenRunawayDetector(budget_total_tokens=None, min_samples=5)
    _run(d, [_event(i, 100) for i in range(10)])
    assert d._totals == {}, "no budget means the envelope tracks nothing"


# --- load_state is atomic: a rejected snapshot leaves the detector untouched --
# restore_dict catches the exception and moves on (issue #384), so a snapshot
# applied attribute-by-attribute would silently pair restored episodes with the
# live totals/warned/breached that none of them describe, after the live state
# was already discarded (issue #417).


def test_load_state_is_atomic_when_an_entry_is_malformed():
    d = TokenRunawayDetector(min_samples=3, budget_total_tokens=2000)
    _run(d, [_event(i, 500) for i in range(4)])  # live "ep": 4*500 == budget
    assert "ep" in d._states and d._breached.get("ep"), "there must be state to lose"
    live_totals = dict(d._totals)
    live_breached = dict(d._breached)

    # A snapshot that mentions a *different*, malformed episode. Pre-fix
    # load_state cleared _states before repopulating, so the live episode is
    # discarded before the bad entry ever raises -- and _warned/_breached are
    # left describing episodes that no longer exist.
    bad = {
        "format_version": 2,
        "states": {"ep-bad": {"n": "not-an-int"}},
        "totals": {},
        "warned": {},
        "breached": {},
    }
    with pytest.raises(Exception):
        d.load_state(bad)

    assert "ep" in d._states, "a rejected snapshot must not discard live episodes"
    assert d._totals == live_totals, "totals must not be replaced by the snapshot"
    assert d._breached == live_breached


def test_load_state_is_atomic_when_an_earlier_entry_is_valid():
    # The atomicity guard above only exercises a snapshot whose *sole* entry is
    # the malformed one. A torn write or a hand edit more often carries one
    # good episode and one bad one, and the good one parses first: load_state
    # published it straight into ``_states`` before the later entry raised, so
    # the detector ended up with a snapshot CUSUM state paired with the live
    # envelope counters -- an already-breached episode could then re-warn and
    # re-breach on its next step, while restore_dict logged that the detector
    # "keeps its live state".
    d = TokenRunawayDetector(min_samples=3, budget_total_tokens=2000)
    _run(d, [_event(i, 500) for i in range(4)])  # live "ep": 4*500 == budget
    assert d._states["ep"].frozen and d._breached.get("ep"), "need state to lose"
    live = d.dump_state()

    # "ep-good" parses cleanly and lands first; "ep-bad" raises after it.
    payload = {
        "format_version": 2,
        "states": {
            "ep-good": live["states"]["ep"],
            "ep-bad": {"n": "not-an-int"},
        },
        "totals": {"ep-good": 100},
        "warned": {"ep-good": True},
        "breached": {"ep-good": True},
    }
    with pytest.raises(Exception):
        d.load_state(payload)

    assert "ep-good" not in d._states, "a rejected snapshot must apply nothing"
    assert "ep-bad" not in d._states
    assert d._states["ep"].cusum == live["states"]["ep"]["cusum"]
    assert d._totals == live["totals"], "envelope counters must stay live"
    assert d._warned == live["warned"]
    assert d._breached == live["breached"]


def test_load_state_is_atomic_when_an_envelope_counter_is_malformed():
    # The envelope counters parse after the CUSUM states, so a bad total must
    # not leave the states already replaced when it raises -- including for the
    # episode whose own state parsed cleanly.
    d = TokenRunawayDetector(min_samples=3, budget_total_tokens=2000)
    _run(d, [_event(i, 500) for i in range(4)])
    live = d.dump_state()

    payload = {
        "format_version": 2,
        "states": {"ep-good": live["states"]["ep"]},
        "totals": {"ep-good": "not-an-int"},
        "warned": {},
        "breached": {},
    }
    with pytest.raises(Exception):
        d.load_state(payload)

    assert "ep-good" not in d._states, "a rejected snapshot must apply nothing"
    assert d._states["ep"].cusum == live["states"]["ep"]["cusum"]
    assert d._totals == live["totals"]


def test_load_state_applies_when_the_snapshot_is_good():
    d1 = TokenRunawayDetector(min_samples=3, budget_total_tokens=2000)
    _run(d1, [_event(i, 500) for i in range(4)])
    d2 = TokenRunawayDetector(min_samples=3, budget_total_tokens=2000)
    d2.load_state(d1.dump_state())
    assert set(d2._states) == set(d1._states)
    assert d2._warned == d1._warned


def test_load_state_rejects_legacy_unversioned_snapshot_atomically():
    detector = TokenRunawayDetector(min_samples=3, budget_total_tokens=2000)
    _run(detector, [_event(i, 100) for i in range(2)])
    live = detector.dump_state()
    legacy = {key: value for key, value in live.items() if key != "format_version"}

    with pytest.raises(ValueError, match="incompatible token_runaway state format"):
        detector.load_state(legacy)

    assert detector.dump_state() == live


def test_load_state_rejects_a_non_numeric_counter():
    # ``dump_state`` copies the seven Welford/CUSUM counters out as-is, and a
    # snapshot is only JSON: a hand edit, a torn write, or a version skew can
    # hand back an entry where every key is present but a value is not a
    # number. That entry is structurally complete, so it cleared the guards
    # above and was published -- and the failure then moved out of restore and
    # into the next event, where ``learn_only``'s ``self.n += 1`` is
    # ``'not-a-number' + 1`` (issue #424).
    d = TokenRunawayDetector(min_samples=3, budget_total_tokens=2000)
    _run(d, [_event(i, 500) for i in range(4)])
    live = d.dump_state()

    bad = {
        "format_version": 2,
        "states": {
            "ep": {
                "n": "not-a-number",
                "mean": 5.0,
                "m2": 4.0,
                "cusum": 0.0,
                "mu0": 5.0,
                "sigma0": 2.0,
                "frozen": False,
            }
        },
        "totals": {},
        "warned": {},
        "breached": {},
    }
    with pytest.raises(Exception):
        d.load_state(bad)

    # Rejected at restore, so the live state survives (issue #417) rather than
    # being replaced by the poisoned one.
    assert d.dump_state() == live

    # ...and the episode is still scorable, not wedged. This is the observable
    # difference between "snapshot rejected" and "snapshot accepted and
    # broken": the old behaviour raised a TypeError here and on every event
    # after it, with the count left as a string.
    d.observe(_event(4, 500))
    assert isinstance(d._states["ep"].n, int)


def test_load_state_accepts_a_mid_warmup_snapshot():
    # ``mu0`` is the one field that may legitimately be absent: a state
    # captured before ``freeze`` has no baseline yet. Validating it with a bare
    # ``float()`` would reject exactly the snapshots ``dump_state`` writes, so
    # ``None`` has to round-trip (issue #424).
    d1 = TokenRunawayDetector(min_samples=5, budget_total_tokens=2_000_000)
    _run(d1, [_event(i, 500) for i in range(2)])  # under min_samples: unfrozen
    assert not d1._states["ep"].frozen, "this test needs a warm-up state"
    assert d1._states["ep"].mu0 is None

    d2 = TokenRunawayDetector(min_samples=5, budget_total_tokens=2_000_000)
    d2.load_state(d1.dump_state())
    assert d2._states["ep"].mu0 is None
    # The detector still warms up from the restored position rather than
    # starting over.
    _run(d2, [_event(i, 500) for i in range(2, 5)])
    assert d2._states["ep"].frozen


@pytest.mark.parametrize("value", [0, -1, True, False, 2.5, "5"])
def test_direct_min_samples_must_be_a_positive_integer(value: object) -> None:
    """A floor below 1 freezes the baseline on the first sample, or with none."""
    with pytest.raises(ValueError, match="min_samples"):
        TokenRunawayDetector(min_samples=value)  # type: ignore[arg-type]


def test_direct_min_samples_positive_is_kept() -> None:
    assert TokenRunawayDetector(min_samples=5).min_samples == 5


def test_min_samples_from_config_is_untouched() -> None:
    """The guard covers the explicit kwarg only; Config validates its own field."""
    from snagline.config import Config

    cfg = Config()
    assert TokenRunawayDetector(config=cfg).min_samples == cfg.token_min_samples
