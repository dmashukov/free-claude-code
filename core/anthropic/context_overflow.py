"""Detect upstream context-window overflow signals across OpenAI-compatible providers.

The 400 we want to catch typically looks like::

    BadRequestError: Error code: 400 - {'error': {
        'message': 'prompt token count of 168250 exceeds the limit of 168000',
        'code': 'model_max_prompt_tokens_exceeded',
    }}

Different providers spell the same condition differently — GitHub Copilot uses
``model_max_prompt_tokens_exceeded``; OpenRouter raises ``context_length_exceeded``;
NIM and others embed phrases like ``"exceeds maximum context"`` in the message.
We classify defensively (``code`` first, then a small set of message substrings)
so the streaming retry path can short-circuit on a single boolean check.
"""

from __future__ import annotations

import json
from typing import Any

import openai

# Stable error codes published by upstream providers. Lower-cased before lookup.
_CONTEXT_OVERFLOW_CODES: frozenset[str] = frozenset(
    {
        "model_max_prompt_tokens_exceeded",  # GitHub Copilot
        "context_length_exceeded",  # OpenRouter / OpenAI
        "string_above_max_length",
        "max_tokens_exceeded",
    }
)

# Substrings (lower-cased) that indicate a context-window overflow when the
# upstream did not include a recognised ``code``. Kept short and specific to
# avoid false positives on unrelated 400s (e.g. tool-schema rejections).
_CONTEXT_OVERFLOW_PHRASES: tuple[str, ...] = (
    "prompt token count",  # Copilot wording, even without the code
    "exceeds the limit",
    "exceeds maximum context",
    "context length exceeded",
    "context_length_exceeded",
    "context window",
    "maximum context length",
    "input is too long",
)


def _stringify_error_body(body: Any) -> str:
    """Best-effort serialise the upstream body to lowercase text for matching."""
    if body is None:
        return ""
    if isinstance(body, str):
        return body.lower()
    try:
        return json.dumps(body, default=str).lower()
    except TypeError, ValueError:
        return str(body).lower()


def _extract_error_code(body: Any) -> str | None:
    """Return ``error.code`` from an OpenAI-style body, lower-cased."""
    if not isinstance(body, dict):
        return None
    err = body.get("error")
    if not isinstance(err, dict):
        return None
    code = err.get("code")
    if isinstance(code, str):
        return code.strip().lower() or None
    return None


def is_context_overflow_error(error: Exception) -> bool:
    """Return whether ``error`` represents an upstream context-window overflow.

    Only ``BadRequestError`` (or anything carrying ``status_code == 400``) is
    inspected so we do not retry unrelated failures (rate limits, auth, server
    errors). Recognises the upstream ``error.code`` when present, falling back
    to a small substring allow-list to handle providers that omit the code.
    """
    status_code = getattr(error, "status_code", None)
    if not isinstance(error, openai.BadRequestError) and status_code != 400:
        return False

    body = getattr(error, "body", None)
    code = _extract_error_code(body)
    if code is not None and code in _CONTEXT_OVERFLOW_CODES:
        return True

    haystack = " ".join(filter(None, [str(error).lower(), _stringify_error_body(body)]))
    return any(phrase in haystack for phrase in _CONTEXT_OVERFLOW_PHRASES)
