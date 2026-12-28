import pytest

from snagline.monitor import Monitor


@pytest.mark.parametrize("episode_id", [[], 123, "", "  "])
def test_end_episode_ignores_invalid_ids_once(
    episode_id: object, caplog: pytest.LogCaptureFixture
) -> None:
    monitor = Monitor([], [])
    monitor.end_episode(episode_id)  # type: ignore[arg-type]
    monitor.end_episode(episode_id)  # type: ignore[arg-type]
    assert sum("episode_id" in record.message for record in caplog.records) == 1


@pytest.mark.parametrize("episode_id", [[], 123, "", "  "])
def test_end_episode_rejects_invalid_ids_in_strict_mode(episode_id: object) -> None:
    monitor = Monitor([], [], fail_open=False)
    with pytest.raises(ValueError, match="episode_id"):
        monitor.end_episode(episode_id)  # type: ignore[arg-type]
