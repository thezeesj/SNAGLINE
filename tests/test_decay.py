import math

import pytest

from snagline.decay import ScoreDecay


def test_score_decay_half_life() -> None:
    decay = ScoreDecay(half_life_seconds=100.0)
    score = decay.decay_score(1.0, 100.0)
    assert abs(score - 0.5) < 1e-4


def test_score_decay_zero_elapsed() -> None:
    decay = ScoreDecay(half_life_seconds=100.0)
    assert decay.decay_score(0.8, 0.0) == 0.8


def test_decay_batch_mapping() -> None:
    decay = ScoreDecay(half_life_seconds=200.0)
    batch = {"loop": 0.8, "cascade": 0.4}
    decayed = decay.decay_batch(batch, 200.0)
    assert abs(decayed["loop"] - 0.4) < 1e-4
    assert abs(decayed["cascade"] - 0.2) < 1e-4


# --- Non-finite and non-positive half_life_seconds (issue #834) --------------
# NaN and Inf compare False in every ordering check, so both passed the old
# ``<= 0.0`` guard: a nan half-life made decay_score return nan and an inf
# half-life silently froze every score. Bool subclasses int, so True became a
# 1-second half-life. All three are caller bugs and are rejected at
# construction like the other numeric knobs in the codebase.


@pytest.mark.parametrize(
    "bad",
    [0.0, -1.0, -0.5, float("nan"), float("inf"), float("-inf"), True, False],
)
def test_non_positive_or_non_finite_half_life_is_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match="half_life_seconds must be a finite"):
        ScoreDecay(half_life_seconds=bad)


# --- Non-finite and negative elapsed_seconds (issue #834) ---------------------
# NaN skipped the ``< 0.0`` check for the same reason and propagated into the
# returned score, poisoning downstream scoring; Inf collapsed the score to 0
# (or to nan through a nan half-life). Reject both, and bool for the same
# int-subclass reason as above.


@pytest.mark.parametrize(
    "bad",
    [-1.0, -0.5, float("nan"), float("inf"), float("-inf"), True, False],
)
def test_non_finite_or_negative_elapsed_seconds_is_rejected(bad: float) -> None:
    decay = ScoreDecay(half_life_seconds=100.0)
    with pytest.raises(ValueError, match="elapsed_seconds must be a finite"):
        decay.decay_score(1.0, bad)


def test_valid_boundary_values_still_work() -> None:
    tiny = ScoreDecay(half_life_seconds=1e-9)
    assert tiny.half_life == 1e-9
    assert tiny.decay_score(1.0, 0.0) == 1.0
    assert tiny.decay_score(1.0, 1e-9) == 0.5
    # A large but finite elapsed collapses toward zero without error.
    result = tiny.decay_score(1.0, 1000.0)
    assert math.isfinite(result)
    assert 0.0 <= result < 1e-100


def test_huge_integer_values_rejected() -> None:
    # A finite int too large for any float (issue #900) can never be decayed,
    # so it is rejected with ValueError rather than leaking OverflowError.
    with pytest.raises(
        ValueError, match="half_life_seconds must be a finite positive number"
    ):
        ScoreDecay(half_life_seconds=10**400)
    decay = ScoreDecay()
    with pytest.raises(ValueError, match="score must be a finite number"):
        decay.decay_score(10**400, 1)
    with pytest.raises(
        ValueError, match="elapsed_seconds must be a finite non-negative number"
    ):
        decay.decay_score(1, 10**400)


@pytest.mark.parametrize(
    "bad",
    [-1.0, -0.5, float("nan"), float("inf"), float("-inf"), True, False],
)
def test_decay_batch_rejects_bad_elapsed_even_when_empty(bad: float) -> None:
    decay = ScoreDecay(half_life_seconds=100.0)
    with pytest.raises(ValueError, match="elapsed_seconds must be a finite"):
        decay.decay_batch({}, bad)


@pytest.mark.parametrize(
    "bad_score",
    [float("nan"), float("inf"), float("-inf"), True, False],
)
def test_decay_score_rejects_non_finite_or_bool_score(bad_score: float) -> None:
    decay = ScoreDecay(half_life_seconds=100.0)
    with pytest.raises(ValueError, match="score must be a finite number"):
        decay.decay_score(bad_score, 10.0)
    with pytest.raises(ValueError, match="score must be a finite number"):
        decay.decay_score(bad_score, 0.0)


def test_decay_score_rejects_reassigned_invalid_half_life() -> None:
    decay = ScoreDecay(half_life_seconds=100.0)
    decay.half_life = float("nan")
    with pytest.raises(
        ValueError, match="half_life_seconds must be a finite positive number"
    ):
        decay.decay_score(1.0, 10.0)


@pytest.mark.parametrize("bad_scores", [["a"], ("a",), "abc", None, 123])
def test_decay_batch_rejects_non_mapping_scores(bad_scores: object) -> None:
    decay = ScoreDecay(half_life_seconds=100.0)
    with pytest.raises(ValueError, match="scores"):
        decay.decay_batch(bad_scores, 1.0)  # type: ignore[arg-type]


def test_decay_batch_valid_and_empty_mappings() -> None:
    from types import MappingProxyType

    decay = ScoreDecay(half_life_seconds=100.0)
    assert decay.decay_batch({}, 10.0) == {}
    assert decay.decay_batch(MappingProxyType({"a": 1.0}), 100.0) == {"a": 0.5}
    with pytest.raises(ValueError, match="elapsed_seconds"):
        decay.decay_batch({}, -1.0)
