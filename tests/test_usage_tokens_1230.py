"""Malformed usage counts never raise out of a provider call (issue #1230).

``StepEvent`` rejects non-integer token counts, so an adapter that forwarded
the raw provider value turned a successful model call into a ``ValueError``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from snagline.adapters import anthropic as anthropic_adapter
from snagline.adapters import openai as openai_adapter
from snagline.auto import anthropic as anthropic_auto
from snagline.auto import openai as openai_auto
from snagline.events import StepEvent, sanitize_optional_int

BAD_COUNTS = ["12", True, 1.5, object()]


class _SpyMonitor:
    def __init__(self) -> None:
        self.events: list[StepEvent] = []

    def ingest(self, event: StepEvent) -> None:
        self.events.append(event)


def _usage(provider: str, tokens_in: Any, tokens_out: Any, as_dict: bool) -> Any:
    names = {
        "openai": ("prompt_tokens", "completion_tokens"),
        "anthropic": ("input_tokens", "output_tokens"),
    }[provider]
    usage = dict(zip(names, (tokens_in, tokens_out), strict=True))
    return usage if as_dict else SimpleNamespace(**usage)


@pytest.mark.parametrize("bad", BAD_COUNTS)
def test_sanitize_optional_int_drops_non_integers(bad: Any) -> None:
    assert sanitize_optional_int(bad) is None


@pytest.mark.parametrize("value", [None, 0, 12])
def test_sanitize_optional_int_keeps_valid_values(value: int | None) -> None:
    assert sanitize_optional_int(value) == value


@pytest.mark.parametrize("as_dict", [False, True])
@pytest.mark.parametrize("bad", BAD_COUNTS)
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_observe_call_drops_only_the_bad_count(
    provider: str, bad: Any, as_dict: bool
) -> None:
    observe: Any = {
        "openai": openai_adapter.observe_openai_call,
        "anthropic": anthropic_adapter.observe_anthropic_call,
    }[provider]
    mon = _SpyMonitor()
    result = SimpleNamespace(usage=_usage(provider, bad, 7, as_dict))

    observe(mon, episode_id="ep", model="m", result=result)

    assert [(e.tokens_in, e.tokens_out) for e in mon.events] == [(None, 7)]


@pytest.mark.parametrize("as_dict", [False, True])
@pytest.mark.parametrize("bad", BAD_COUNTS)
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_auto_wrapped_call_still_returns_the_response(
    provider: str, bad: Any, as_dict: bool
) -> None:
    response = SimpleNamespace(usage=_usage(provider, bad, 7, as_dict))
    resource = SimpleNamespace(create=lambda **kwargs: response)
    mon = _SpyMonitor()
    create: Any
    if provider == "openai":
        client = SimpleNamespace(chat=SimpleNamespace(completions=resource))
        create = openai_auto.wrap_client(mon, client).chat.completions.create
    else:
        client = SimpleNamespace(messages=resource)
        create = anthropic_auto.wrap_client(mon, client).messages.create

    assert create(model="m", messages=[]) is response

    assert [(e.tokens_in, e.tokens_out) for e in mon.events] == [(None, 7)]


@pytest.mark.parametrize("module", [anthropic_adapter, anthropic_auto])
@pytest.mark.parametrize("as_dict", [False, True])
@pytest.mark.parametrize("bad", BAD_COUNTS)
def test_anthropic_stream_usage_drops_only_the_bad_count(
    module: Any, bad: Any, as_dict: bool
) -> None:
    chunk = SimpleNamespace(usage=_usage("anthropic", bad, 7, as_dict))

    assert module._stream_usage(chunk) == (None, 7)
