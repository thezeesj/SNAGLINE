"""Regression tests for explicit SDK wrappers (issue #1201)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from snagline.adapters import anthropic, openai


@pytest.fixture(params=[openai, anthropic])
def adapter(request: pytest.FixtureRequest) -> ModuleType:
    return request.param


def _client(
    adapter: ModuleType, create: Callable[..., Any]
) -> tuple[SimpleNamespace, SimpleNamespace]:
    resource = SimpleNamespace(create=create)
    if adapter is openai:
        return SimpleNamespace(chat=SimpleNamespace(completions=resource)), resource
    return SimpleNamespace(messages=resource), resource


def _wrapper(adapter: ModuleType) -> Callable[..., Any]:
    return getattr(adapter, f"wrap_{adapter.__name__.rsplit('.', 1)[1]}_client")


@pytest.mark.parametrize("episode_id", ["", "  ", "\t\n", None, 123, True])
def test_invalid_episode_id_rejected_before_client_mutation(
    adapter: ModuleType, episode_id: Any
) -> None:
    def create(**kwargs: Any) -> Any:
        pytest.fail("host SDK must not be called during setup")

    client, resource = _client(adapter, create)
    monitor = SimpleNamespace(ingest=lambda event: None)
    with pytest.raises(ValueError, match="episode_id"):
        _wrapper(adapter)(monitor, client, episode_id=episode_id)
    assert resource.create is create


def test_valid_episode_id_preserved(
    adapter: ModuleType, caplog: pytest.LogCaptureFixture
) -> None:
    response = object()
    client, resource = _client(adapter, lambda **kwargs: response)
    events: list[Any] = []
    monitor = SimpleNamespace(ingest=events.append)
    assert _wrapper(adapter)(monitor, client, episode_id=" ep-1 ") is client
    assert resource.create(model="test-model") is response
    assert len(events) == 1
    assert events[0].episode_id == " ep-1 "
    assert not caplog.records


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("host_error", [False, True])
@pytest.mark.parametrize("failure_stage", ["construction", "ingestion"])
@pytest.mark.parametrize("broken_logger", [False, True])
def test_observation_failure_does_not_escape_host_call(
    adapter: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    asynchronous: bool,
    streaming: bool,
    host_error: bool,
    failure_stage: str,
    broken_logger: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    response = object()
    failure = RuntimeError("original SDK error")
    attempts: list[Any] = []
    ingest_attempts: list[Any] = []
    log_attempts: list[str] = []

    def broken_event(**kwargs: Any) -> Any:
        attempts.append(kwargs)
        raise ValueError("private observation payload")

    def ingest(event: Any) -> None:
        ingest_attempts.append(event)
        raise ValueError("private observation payload")

    if failure_stage == "construction":
        monkeypatch.setattr(adapter, "StepEvent", broken_event)

    if broken_logger:

        def broken_warning(message: str, *args: Any, **kwargs: Any) -> None:
            log_attempts.append(message)
            raise RuntimeError("host logging handler failed")

        monkeypatch.setattr(logging.getLogger("snagline"), "warning", broken_warning)

    def sync_stream() -> Any:
        yield response
        if host_error:
            raise failure

    async def async_stream() -> Any:
        yield response
        if host_error:
            raise failure

    def sync_create(**kwargs: Any) -> Any:
        if streaming:
            return sync_stream()
        if host_error:
            raise failure
        return response

    async def async_create(**kwargs: Any) -> Any:
        if streaming:
            return async_stream()
        if host_error:
            raise failure
        return response

    client, resource = _client(adapter, async_create if asynchronous else sync_create)
    _wrapper(adapter)(SimpleNamespace(ingest=ingest), client, episode_id="ep")

    async def run_async() -> None:
        result = await resource.create(model="model", stream=streaming)
        if streaming:
            assert await anext(result) is response
            if host_error:
                await anext(result)
            else:
                with pytest.raises(StopAsyncIteration):
                    await anext(result)
                await result.aclose()
        else:
            assert result is response

    def run_sync() -> None:
        result = resource.create(model="model", stream=streaming)
        if streaming:
            assert next(result) is response
            if host_error:
                next(result)
            else:
                with pytest.raises(StopIteration):
                    next(result)
                result.close()
        else:
            assert result is response

    def run() -> None:
        if asynchronous:
            asyncio.run(run_async())
        else:
            run_sync()

    if host_error:
        with pytest.raises(RuntimeError) as exc:
            run()
        assert exc.value is failure
    else:
        run()

    if failure_stage == "construction":
        assert len(attempts) == 1
        assert attempts[0]["error"] is host_error
        assert ingest_attempts == []
    else:
        assert attempts == []
        assert len(ingest_attempts) == 1
        assert ingest_attempts[0].error is host_error

    if broken_logger:
        assert len(log_attempts) == 1
    else:
        records = [record for record in caplog.records if record.name == "snagline"]
        assert len(records) == 1
        assert records[0].levelno == logging.WARNING
        assert adapter.__name__.rsplit(".", 1)[1] in records[0].getMessage().lower()
        assert "observation" in records[0].getMessage().lower()
        assert "private observation payload" not in caplog.text
        assert records[0].exc_info is None
