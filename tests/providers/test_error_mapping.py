"""Tests for provider error mapping and core error formatting."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import openai
import pytest
from httpx import ReadTimeout, Request, Response

from core.anthropic import (
    append_request_id,
    format_user_error_preview,
    get_user_facing_error_message,
)
from providers.error_mapping import (
    map_error,
    user_visible_message_for_mapped_provider_error,
)
from providers.exceptions import (
    APIError,
    AuthenticationError,
    InvalidRequestError,
    OverloadedError,
    RateLimitError,
)


def _make_openai_error(cls, message="test error", status_code=None):
    """Helper to create openai exceptions with required httpx objects."""
    response = Response(
        status_code=status_code or 500, request=Request("POST", "http://test")
    )
    body = {"error": {"message": message}}
    # openai.APIError base class has a different constructor signature
    if cls is openai.APIError:
        return cls(message, request=Request("POST", "http://test"), body=body)
    return cls(message, response=response, body=body)


class TestMapError:
    """Tests for map_error function."""

    def test_authentication_error(self):
        """openai.AuthenticationError -> AuthenticationError."""
        exc = _make_openai_error(openai.AuthenticationError, status_code=401)
        result = map_error(exc)
        assert isinstance(result, AuthenticationError)
        assert result.status_code == 401

    def test_rate_limit_error(self):
        """openai.RateLimitError -> RateLimitError and triggers global block."""
        exc = _make_openai_error(openai.RateLimitError, status_code=429)
        with patch("providers.error_mapping.GlobalRateLimiter") as mock_rl:
            mock_instance = MagicMock()
            mock_rl.get_instance.return_value = mock_instance
            result = map_error(exc)
            assert isinstance(result, RateLimitError)
            assert result.status_code == 429
            mock_instance.set_blocked.assert_called_once_with(60)

    def test_bad_request_error(self):
        """openai.BadRequestError -> InvalidRequestError."""
        exc = _make_openai_error(openai.BadRequestError, status_code=400)
        result = map_error(exc)
        assert isinstance(result, InvalidRequestError)
        assert result.status_code == 400

    @pytest.mark.parametrize(
        "message",
        ["Server overloaded", "No capacity available"],
        ids=["overloaded", "capacity"],
    )
    def test_internal_server_error_overloaded(self, message):
        """InternalServerError with overloaded/capacity keywords -> OverloadedError."""
        exc = _make_openai_error(
            openai.InternalServerError, message=message, status_code=500
        )
        result = map_error(exc)
        assert isinstance(result, OverloadedError)
        assert result.status_code == 529

    def test_internal_server_error_generic(self):
        """InternalServerError without keywords -> APIError(500)."""
        exc = _make_openai_error(
            openai.InternalServerError, message="Unknown error", status_code=500
        )
        result = map_error(exc)
        assert isinstance(result, APIError)
        assert result.status_code == 500

    def test_generic_api_error(self):
        """openai.APIError -> APIError with original status_code."""
        exc = _make_openai_error(
            openai.APIError, message="Bad gateway", status_code=502
        )
        result = map_error(exc)
        assert isinstance(result, APIError)

    def test_unmapped_exception_passthrough(self):
        """Non-openai exceptions are returned as-is."""
        exc = RuntimeError("unexpected")
        result = map_error(exc)
        assert result is exc
        assert isinstance(result, RuntimeError)

    def test_value_error_passthrough(self):
        """ValueError passes through unchanged."""
        exc = ValueError("bad value")
        result = map_error(exc)
        assert result is exc


def test_user_facing_message_read_timeout_empty_string():
    """ReadTimeout wrapping TimeoutError should still produce readable text."""
    timeout_exc = ReadTimeout("")
    message = get_user_facing_error_message(timeout_exc, read_timeout_s=60)
    assert message == "Provider request timed out after 60s."


def test_append_request_id_suffix():
    """Request id suffix should be appended deterministically."""
    message = append_request_id("Provider request failed.", "req_abc123")
    assert message == "Provider request failed. (request_id=req_abc123)"


def test_user_facing_message_bad_request_includes_upstream_detail():
    """BadRequestError surfaces the upstream ``error.message`` (and ``code``) so
    actionable failures (context-window overflow, etc.) reach the user instead
    of being collapsed to a generic string. The detail comes from the parsed
    error body, not from the noisy ``str(exc)`` ``"Error code: 400 - {...}"``.
    """
    exc = _make_openai_error(
        openai.BadRequestError,
        message="prompt token count of 168250 exceeds the limit of 168000",
        status_code=400,
    )
    # ``_make_openai_error`` builds the body without an explicit ``code``.
    assert get_user_facing_error_message(exc) == (
        "Invalid request sent to provider: "
        "prompt token count of 168250 exceeds the limit of 168000"
    )


def test_user_facing_message_bad_request_includes_code_when_present():
    """When the upstream body carries an ``error.code`` field, append it as a hint."""
    response = Response(status_code=400, request=Request("POST", "http://test"))
    body = {
        "error": {
            "message": "prompt token count of 168250 exceeds the limit of 168000",
            "code": "model_max_prompt_tokens_exceeded",
        }
    }
    exc = openai.BadRequestError("ignored", response=response, body=body)
    assert get_user_facing_error_message(exc) == (
        "Invalid request sent to provider: "
        "prompt token count of 168250 exceeds the limit of 168000 "
        "(code=model_max_prompt_tokens_exceeded)"
    )


def test_user_facing_message_bad_request_falls_back_when_body_missing():
    """If the SDK exception has no parseable body, keep the stable canned wording."""
    response = Response(status_code=400, request=Request("POST", "http://test"))
    exc = openai.BadRequestError("ignored", response=response, body=None)
    assert get_user_facing_error_message(exc) == "Invalid request sent to provider."


def test_invalid_request_error_passthrough_preserves_enriched_detail():
    """Re-formatting an already-enriched ``InvalidRequestError`` is idempotent.

    ``map_error`` wraps the upstream message into ``InvalidRequestError(message=...)``;
    ``user_visible_message_for_mapped_provider_error`` then re-runs
    ``get_user_facing_error_message`` on the wrapped error and must not strip the
    detail back down to the canned string.
    """
    enriched = (
        "Invalid request sent to provider: "
        "prompt token count of 168250 exceeds the limit of 168000 "
        "(code=model_max_prompt_tokens_exceeded)"
    )
    wrapped = InvalidRequestError(enriched, raw_error="upstream-blob")
    assert get_user_facing_error_message(wrapped) == enriched


def test_format_user_error_preview_truncates():
    exc = ValueError("x" * 500)
    preview = format_user_error_preview(exc, max_len=20)
    assert len(preview) == 20
    assert preview == "x" * 20


def test_user_visible_message_for_mapped_provider_error_405():
    mapped = APIError("ignored", status_code=405, raw_error="")
    msg = user_visible_message_for_mapped_provider_error(
        mapped, provider_name="ACME", read_timeout_s=30.0
    )
    assert "ACME" in msg and "405" in msg


def test_streaming_transports_pass_scoped_rate_limiter_to_map_error():
    """Guardrail: streaming adapters must scope reactive 429 handling per provider."""
    root = Path(__file__).resolve().parents[2]
    for name in ("anthropic_messages.py", "openai_compat.py"):
        text = (root / "providers" / name).read_text(encoding="utf-8")
        assert "map_error(" in text, name
        assert "rate_limiter=self._global_rate_limiter" in text, name
