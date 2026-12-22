import pytest

from snagline.sampling import AdaptiveSampler


def test_sampler_boundary_always_never():
    always = AdaptiveSampler(1.0)
    never = AdaptiveSampler(0.0)
    assert all(always.should_sample() for _ in range(10))
    assert not any(never.should_sample() for _ in range(10))


@pytest.mark.parametrize("rate", [0.0, 0.5, 1.0])
def test_sampler_preserves_valid_rate(rate: float) -> None:
    assert AdaptiveSampler(rate).sample_rate == rate


@pytest.mark.parametrize(
    "rate", [float("nan"), float("inf"), -float("inf"), -0.1, 1.1, 10**400]
)
def test_sampler_rejects_invalid_rate(rate: float) -> None:
    with pytest.raises(
        ValueError, match="sample_rate must be a number between 0 and 1"
    ):
        AdaptiveSampler(rate)


@pytest.mark.parametrize("rate", [True, False])
def test_sampler_rejects_bool_rate(rate: bool) -> None:
    with pytest.raises(
        ValueError, match="sample_rate must be a number between 0 and 1"
    ):
        AdaptiveSampler(rate)


@pytest.mark.parametrize("rate", ["0.5", "1", "0"])
def test_sampler_rejects_string_rate(rate: str) -> None:
    with pytest.raises(
        ValueError, match="sample_rate must be a number between 0 and 1"
    ):
        AdaptiveSampler(rate)  # type: ignore[arg-type]
