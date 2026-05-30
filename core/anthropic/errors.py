"""User-facing error formatting shared by API, providers, and integrations."""

from typing import Any

import httpx
import openai

_INVALID_REQUEST_PREFIX = "Invalid request sent to provider"


def _extract_openai_error_detail(body: Any) -> str | None:
    """Pull a ``"<message> (code=<code>)"`` summary from an OpenAI-style error body.

    OpenAI-compatible upstreams (Anthropic, GitHub Copilot, NIM, OpenRouter, etc.)
    encode ``HTTP 400`` payloads as ``{"error": {"message": ..., "code": ...}}``.
    The SDK ``BadRequestError`` keeps the parsed dict on ``error.body`` but its
    ``str()`` collapses to ``"Error code: 400 - {...}"``, which is what users
    used to see only as the canned ``"Invalid request sent to provider."``
    string. Surfacing the upstream message turns context-window overflows and
    similar actionable failures into self-explanatory errors.
    """
    if not isinstance(body, dict):
        return None
    error = body.get("error")
    if not isinstance(error, dict):
        return None
    raw_message = error.get("message")
    if not isinstance(raw_message, str):
        return None
    message = raw_message.strip()
    if not message:
        return None
    code = error.get("code")
    if isinstance(code, str):
        code_text = code.strip()
    elif isinstance(code, int):
        code_text = str(code)
    else:
        code_text = ""
    if code_text:
        return f"{message} (code={code_text})"
    return message


def _format_invalid_request(detail: str | None) -> str:
    if detail:
        return f"{_INVALID_REQUEST_PREFIX}: {detail}"
    return f"{_INVALID_REQUEST_PREFIX}."


def get_user_facing_error_message(
    e: Exception,
    *,
    read_timeout_s: float | None = None,
) -> str:
    """Return a readable, non-empty error message for users.

    Known transport and OpenAI SDK exception types are mapped to stable wording
    before falling back to ``str(e)``, so empty or noisy SDK messages do not skip
    the mapped path. ``BadRequestError`` is enriched with the upstream
    ``error.message`` (and ``error.code`` when present) so actionable failures
    such as context-window overflows reach the user instead of a generic string.
    """
    if isinstance(e, httpx.ReadTimeout):
        if read_timeout_s is not None:
            return f"Provider request timed out after {read_timeout_s:g}s."
        return "Provider request timed out."
    if isinstance(e, httpx.ConnectTimeout):
        return "Could not connect to provider."
    if isinstance(e, TimeoutError):
        if read_timeout_s is not None:
            return f"Provider request timed out after {read_timeout_s:g}s."
        return "Request timed out."

    if isinstance(e, openai.RateLimitError):
        return "Provider rate limit reached. Please retry shortly."
    if isinstance(e, openai.AuthenticationError):
        return "Provider authentication failed. Check API key."
    if isinstance(e, openai.BadRequestError):
        return _format_invalid_request(_extract_openai_error_detail(e.body))

    name = type(e).__name__
    status_code = getattr(e, "status_code", None)
    if name == "RateLimitError":
        return "Provider rate limit reached. Please retry shortly."
    if name == "AuthenticationError":
        return "Provider authentication failed. Check API key."
    if name == "InvalidRequestError":
        # Preserve a previously-enriched detail when the mapped provider
        # exception is re-formatted (e.g. via ``map_error`` then
        # ``user_visible_message_for_mapped_provider_error``).
        existing = str(e).strip()
        if existing.startswith(f"{_INVALID_REQUEST_PREFIX}:") or existing.startswith(
            f"{_INVALID_REQUEST_PREFIX}."
        ):
            return existing
        return _format_invalid_request(existing or None)
    if name == "OverloadedError":
        return "Provider is currently overloaded. Please retry."
    if name == "APIError":
        if status_code in (502, 503, 504):
            return "Provider is temporarily unavailable. Please retry."
        return "Provider API request failed."
    if name.endswith("ProviderError") or name == "ProviderError":
        return "Provider request failed."

    message = str(e).strip()
    if message:
        return message

    return "Provider request failed unexpectedly."


def format_user_error_preview(exc: Exception, *, max_len: int = 200) -> str:
    """Truncate a user-facing error string for short chat replies."""
    return get_user_facing_error_message(exc)[:max_len]


def append_request_id(message: str, request_id: str | None) -> str:
    """Append request_id suffix when available."""
    base = message.strip() or "Provider request failed unexpectedly."
    if request_id:
        return f"{base} (request_id={request_id})"
    return base
