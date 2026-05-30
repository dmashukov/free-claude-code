"""Tests for ``core.anthropic.context_overflow.is_context_overflow_error``.

Covers the actual upstream error shapes the streaming retry path needs to
classify — the GitHub Copilot ``model_max_prompt_tokens_exceeded`` payload,
OpenRouter ``context_length_exceeded``, NIM-style message-only 400s, and
non-overflow 400s that must NOT be mistaken for context overflow (the retry
loop would otherwise swap models on every tool-schema validation failure).
"""

from __future__ import annotations

import openai
import pytest
from httpx import Request, Response

from core.anthropic.context_overflow import is_context_overflow_error


def _bad_request(
    message: str = "ignored", *, body: object | None
) -> openai.BadRequestError:
    response = Response(
        status_code=400, request=Request("POST", "https://upstream.example/v1/chat")
    )
    return openai.BadRequestError(message, response=response, body=body)


def test_github_copilot_model_max_prompt_tokens_exceeded_detected():
    """The exact payload from server.log must classify as context overflow."""
    body = {
        "error": {
            "message": "prompt token count of 168250 exceeds the limit of 168000",
            "code": "model_max_prompt_tokens_exceeded",
        }
    }
    assert is_context_overflow_error(_bad_request(body=body)) is True


def test_openrouter_context_length_exceeded_code_detected():
    body = {
        "error": {
            "message": "Input is too long for this model.",
            "code": "context_length_exceeded",
        }
    }
    assert is_context_overflow_error(_bad_request(body=body)) is True


def test_message_only_overflow_phrase_detected_when_code_missing():
    """Some providers omit ``error.code``; phrase fallback covers them."""
    body = {"error": {"message": "Request exceeds maximum context length of 32000"}}
    assert is_context_overflow_error(_bad_request(body=body)) is True


def test_overflow_phrase_in_str_repr_detected_with_empty_body():
    """``openai`` SDK's ``str(exc)`` carries the message even when body is ``None``."""
    err = _bad_request(
        "Error code: 400 - {'error': {'message': 'prompt token count exceeds the limit'}}",
        body=None,
    )
    assert is_context_overflow_error(err) is True


def test_unrelated_bad_request_not_misclassified():
    """A tool-schema rejection must NOT trigger the model-swap retry loop."""
    body = {
        "error": {
            "message": "Invalid tool input_schema for `bash`",
            "code": "invalid_request",
        }
    }
    assert is_context_overflow_error(_bad_request("invalid tool", body=body)) is False


def test_chat_template_400_not_misclassified():
    """NIM's chat-template rejection (handled by NIM-specific retry) must not match."""
    body = {
        "error": {"message": "chat_template is not supported for Mistral tokenizers."}
    }
    assert is_context_overflow_error(_bad_request("chat template", body=body)) is False


def test_non_400_errors_rejected():
    """Auth / rate-limit / 500 errors must never enter the overflow retry path."""
    auth = openai.AuthenticationError(
        "bad key",
        response=Response(401, request=Request("POST", "https://x")),
        body={"error": {"message": "unauthorized"}},
    )
    assert is_context_overflow_error(auth) is False

    rate = openai.RateLimitError(
        "slow down",
        response=Response(429, request=Request("POST", "https://x")),
        body={"error": {"message": "rate limited"}},
    )
    assert is_context_overflow_error(rate) is False

    runtime = RuntimeError("network blip")
    assert is_context_overflow_error(runtime) is False


@pytest.mark.parametrize(
    "code",
    [
        "MODEL_MAX_PROMPT_TOKENS_EXCEEDED",
        "Context_Length_Exceeded",
        "  context_length_exceeded  ",
    ],
)
def test_codes_compared_case_insensitively(code: str):
    body = {"error": {"message": "irrelevant", "code": code}}
    assert is_context_overflow_error(_bad_request(body=body)) is True


def test_dict_body_with_no_error_field_falls_back_to_phrase_search():
    """Some providers wrap details in ``detail`` / ``message`` instead of ``error``."""
    body = {"detail": "input is too long, please truncate and retry"}
    assert is_context_overflow_error(_bad_request("oversize", body=body)) is True
