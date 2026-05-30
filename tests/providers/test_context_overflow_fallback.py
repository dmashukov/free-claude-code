"""End-to-end tests for the streaming context-overflow fallback retry.

Covers the on-error model swap implemented in
``OpenAIChatTransport._get_retry_request_body`` together with the deferred
``message_start`` SSE event in ``_stream_response_impl``. The NIM provider is
used as the test vehicle because it already constructs through
``OpenAIChatTransport`` and the existing fixtures cover client mocking;
GitHub Copilot would require OAuth bootstrap to instantiate.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import openai
import pytest
from httpx import Request, Response

from config.nim import NimSettings
from providers.base import ProviderConfig
from providers.nvidia_nim import NvidiaNimProvider


class _MockMessage:
    def __init__(self, role: str, content: str) -> None:
        self.role = role
        self.content = content


class _MockRequest:
    """Minimal Anthropic-shaped request the OpenAI-compat layer accepts."""

    def __init__(self, model: str = "claude-opus-4.7-xhigh") -> None:
        self.model = model
        self.messages = [_MockMessage("user", "hello")]
        self.max_tokens = 100
        self.temperature = 0.5
        self.top_p = 0.9
        self.system = "system"
        self.stop_sequences = []
        self.tools = []
        self.extra_body = {}
        self.thinking = MagicMock()
        self.thinking.enabled = False


@pytest.fixture(autouse=True)
def mock_rate_limiter():
    """Bypass the global rate limiter so retries fire immediately."""
    with patch("providers.openai_compat.GlobalRateLimiter") as mock:
        instance = mock.get_scoped_instance.return_value
        instance.wait_if_blocked = AsyncMock(return_value=False)

        async def _passthrough(fn, *args, **kwargs):
            return await fn(*args, **kwargs)

        instance.execute_with_retry = AsyncMock(side_effect=_passthrough)
        # Required by OpenAIChatTransport._stream_response_impl
        instance.concurrency_slot = MagicMock()
        instance.concurrency_slot.return_value.__aenter__ = AsyncMock(return_value=None)
        instance.concurrency_slot.return_value.__aexit__ = AsyncMock(return_value=None)
        yield instance


def _provider_with_fallback(fallback_map: dict[str, str]) -> NvidiaNimProvider:
    config = ProviderConfig(
        api_key="test_key",
        base_url="https://upstream.example/v1",
        rate_limit=10,
        rate_window=60,
        context_overflow_fallback_models=fallback_map,
    )
    return NvidiaNimProvider(config, nim_settings=NimSettings())


def _overflow_error() -> openai.BadRequestError:
    body = {
        "error": {
            "message": "prompt token count of 168250 exceeds the limit of 168000",
            "code": "model_max_prompt_tokens_exceeded",
        }
    }
    response = Response(
        status_code=400, request=Request("POST", "https://upstream.example/v1/chat")
    )
    return openai.BadRequestError("ctx overflow", response=response, body=body)


def _ok_chunk(text: str) -> MagicMock:
    chunk = MagicMock()
    chunk.choices = [
        MagicMock(
            delta=MagicMock(content=text, reasoning_content="", tool_calls=None),
            finish_reason="stop",
        )
    ]
    chunk.usage = MagicMock(completion_tokens=2, prompt_tokens=10)
    return chunk


def _ok_stream(text: str = "OK"):
    async def _gen():
        yield _ok_chunk(text)

    return _gen()


def _parse_message_start_models(events: list[str]) -> list[str]:
    """Return the ``message.model`` field from every ``message_start`` SSE event."""
    models: list[str] = []
    for raw_event in events:
        if "event: message_start" not in raw_event:
            continue
        for line in raw_event.splitlines():
            if not line.startswith("data: "):
                continue
            payload = json.loads(line[6:])
            message = payload.get("message")
            if isinstance(message, dict) and "model" in message:
                models.append(message["model"])
    return models


@pytest.mark.asyncio
async def test_stream_response_swaps_model_on_context_overflow():
    """Upstream 400 with overflow code triggers a single retry with the fallback model."""
    provider = _provider_with_fallback({"claude-opus-4.7-xhigh": "claude-opus-4.7-max"})
    req = _MockRequest(model="claude-opus-4.7-xhigh")

    with patch.object(
        provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.side_effect = [_overflow_error(), _ok_stream("answer")]
        events = [e async for e in provider.stream_response(req)]

    # Exactly one retry, with the fallback model on the second call.
    assert mock_create.await_count == 2
    assert mock_create.call_args_list[0].kwargs["model"] == "claude-opus-4.7-xhigh"
    assert mock_create.call_args_list[1].kwargs["model"] == "claude-opus-4.7-max"

    # Stream completes successfully with no error event surfaced to the client.
    text = "".join(events)
    assert "event: error" not in text
    assert "answer" in text
    assert "event: message_stop" in text


@pytest.mark.asyncio
async def test_message_start_emitted_with_fallback_model_after_swap():
    """The deferred ``message_start`` carries the new model id, not the original.

    Clients that parse ``message_start.message.model`` (the Anthropic SDK does)
    must see the model that actually answered the request, not the doomed
    original; otherwise model-attribution / billing in the client side is wrong.
    """
    provider = _provider_with_fallback({"claude-opus-4.7-xhigh": "claude-opus-4.7-max"})
    req = _MockRequest(model="claude-opus-4.7-xhigh")

    with patch.object(
        provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.side_effect = [_overflow_error(), _ok_stream()]
        events = [e async for e in provider.stream_response(req)]

    models = _parse_message_start_models(events)
    assert models == ["claude-opus-4.7-max"], (
        f"Expected exactly one message_start naming the fallback model; got {models!r}"
    )


@pytest.mark.asyncio
async def test_no_retry_when_overflow_but_no_fallback_configured():
    """Without a configured fallback, the overflow error surfaces verbatim."""
    provider = _provider_with_fallback({})  # empty fallback map
    req = _MockRequest(model="claude-opus-4.7-xhigh")

    with patch.object(
        provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.side_effect = _overflow_error()
        events = [e async for e in provider.stream_response(req)]

    assert mock_create.await_count == 1
    text = "".join(events)
    # The enriched user-facing message we built in the previous task surfaces here.
    assert "Invalid request sent to provider" in text
    assert "168250" in text  # the upstream detail leaks through (intentional)
    assert "event: message_stop" in text


@pytest.mark.asyncio
async def test_no_retry_when_fallback_equals_origin():
    """A degenerate ``X=X`` fallback must not loop forever; first 400 wins."""
    provider = _provider_with_fallback(
        {"claude-opus-4.7-xhigh": "claude-opus-4.7-xhigh"}
    )
    req = _MockRequest(model="claude-opus-4.7-xhigh")

    with patch.object(
        provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.side_effect = _overflow_error()
        events = [e async for e in provider.stream_response(req)]

    assert mock_create.await_count == 1
    text = "".join(events)
    assert "Invalid request sent to provider" in text
    assert "event: message_stop" in text


@pytest.mark.asyncio
async def test_unrelated_400_does_not_trigger_overflow_swap():
    """Tool-schema or chat-template 400s must not consume the retry budget here.

    NIM-style retries (``chat_template`` / ``reasoning_budget``) live in
    ``NvidiaNimProvider._get_retry_request_body``; our overflow swap should
    not interfere with them.
    """
    provider = _provider_with_fallback({"claude-opus-4.7-xhigh": "claude-opus-4.7-max"})
    req = _MockRequest(model="claude-opus-4.7-xhigh")

    response = Response(status_code=400, request=Request("POST", "http://test"))
    unrelated_400 = openai.BadRequestError(
        "tool input_schema invalid",
        response=response,
        body={"error": {"message": "Invalid tool input_schema for `bash`"}},
    )

    with patch.object(
        provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.side_effect = unrelated_400
        events = [e async for e in provider.stream_response(req)]

    # Single attempt: no overflow swap, no NIM-specific retry hint either.
    assert mock_create.await_count == 1
    text = "".join(events)
    assert "Invalid request sent to provider" in text
    assert "Invalid tool input_schema" in text
    # The fallback model name must not leak into the error stream because no
    # swap was performed.
    assert "claude-opus-4.7-max" not in text
    # message_start carries the original model since no swap happened.
    assert _parse_message_start_models(events) == ["claude-opus-4.7-xhigh"]


@pytest.mark.asyncio
async def test_overflow_retry_failure_surfaces_user_facing_error():
    """If the fallback model also rejects the request, surface a clean error."""
    provider = _provider_with_fallback({"claude-opus-4.7-xhigh": "claude-opus-4.7-max"})
    req = _MockRequest(model="claude-opus-4.7-xhigh")

    with patch.object(
        provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        # Both attempts fail with the same overflow error.
        mock_create.side_effect = [_overflow_error(), _overflow_error()]
        events = [e async for e in provider.stream_response(req)]

    assert mock_create.await_count == 2
    text = "".join(events)
    # The second failure produces ONE message_start (deferred) and an error tail.
    assert _parse_message_start_models(events) == ["claude-opus-4.7-max"]
    assert "Invalid request sent to provider" in text
    assert "event: message_stop" in text


def _reasoning_effort_error() -> openai.BadRequestError:
    body = {
        "error": {
            "message": "invalid reasoning_effort: 'xhigh' is not supported",
            "code": "invalid_reasoning_effort",
        }
    }
    response = Response(
        status_code=400, request=Request("POST", "https://upstream.example/v1/chat")
    )
    return openai.BadRequestError("bad effort", response=response, body=body)


@pytest.mark.asyncio
async def test_stream_retries_without_reasoning_effort_on_rejection():
    """A 400 rejecting ``reasoning_effort`` retries once with the field dropped.

    Claude Code forwards ``output_config.effort`` to every OpenAI-chat upstream;
    models that do not support the field/value (kimi, NIM, Copilot) must not hard
    fail — the base transport drops the field and retries.
    """
    provider = _provider_with_fallback({})  # no overflow fallback needed
    req = _MockRequest(model="z-ai/glm4.7")

    sent_efforts: list[object] = []

    async def _capture(*args, **kwargs):
        sent_efforts.append(kwargs.get("reasoning_effort", "<<absent>>"))
        if len(sent_efforts) == 1:
            raise _reasoning_effort_error()
        return _ok_stream("answer")

    with (
        patch.object(
            provider._client.chat.completions, "create", new_callable=AsyncMock
        ) as mock_create,
        patch.object(
            provider,
            "_build_request_body",
            return_value={
                "model": "z-ai/glm4.7",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "xhigh",
            },
        ),
    ):
        mock_create.side_effect = _capture
        events = [e async for e in provider.stream_response(req)]

    assert mock_create.await_count == 2
    # First attempt carried the effort; retry dropped it entirely.
    assert sent_efforts[0] == "xhigh"
    assert sent_efforts[1] == "<<absent>>"

    text = "".join(events)
    assert "event: error" not in text
    assert "answer" in text
    assert "event: message_stop" in text
