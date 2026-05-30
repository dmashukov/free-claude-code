"""Unit tests for the GitHub Copilot OAuth helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from api.models.anthropic import MessagesRequest
from providers.exceptions import AuthenticationError
from providers.github_copilot.auth import (
    CopilotTokens,
    CopilotTokenStore,
    load_tokens,
    save_tokens,
)
from providers.github_copilot.device_flow import _coerce_positive_int, _open_browser
from providers.github_copilot.request import build_request_body


def test_copilot_tokens_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "copilot.json"
    tokens = CopilotTokens(
        github_oauth_token="gho_abc",
        copilot_token="ghu_def",
        copilot_expires_at=1_700_000_000,
    )
    save_tokens(tokens, path)

    loaded = load_tokens(path)
    assert loaded.github_oauth_token == "gho_abc"
    assert loaded.copilot_token == "ghu_def"
    assert loaded.copilot_expires_at == 1_700_000_000


def test_load_tokens_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(AuthenticationError, match="not logged in"):
        load_tokens(tmp_path / "missing.json")


def test_load_tokens_malformed_json_raises(tmp_path: Path) -> None:
    path = tmp_path / "copilot.json"
    path.write_text("not json", encoding="utf-8")
    with pytest.raises(AuthenticationError, match="Could not read"):
        load_tokens(path)


def test_load_tokens_non_object_payload_raises(tmp_path: Path) -> None:
    path = tmp_path / "copilot.json"
    path.write_text(json.dumps(["a", "b"]), encoding="utf-8")
    with pytest.raises(AuthenticationError, match="malformed"):
        load_tokens(path)


def test_load_tokens_missing_oauth_token_raises(tmp_path: Path) -> None:
    path = tmp_path / "copilot.json"
    path.write_text(json.dumps({"copilot_token": "x"}), encoding="utf-8")
    with pytest.raises(AuthenticationError, match="github_oauth_token"):
        load_tokens(path)


def test_copilot_tokens_from_dict_handles_garbage_expires_at() -> None:
    """Bad ``copilot_expires_at`` values must coerce to 0 instead of crashing."""
    tokens = CopilotTokens.from_dict(
        {"github_oauth_token": "gho", "copilot_expires_at": "not a number"}
    )
    assert tokens.copilot_expires_at == 0


def test_token_store_returns_cached_when_fresh(tmp_path: Path) -> None:
    """If the cached Copilot bearer is still valid, no mint should happen."""
    import time

    path = tmp_path / "copilot.json"
    tokens = CopilotTokens(
        github_oauth_token="gho",
        copilot_token="cached-bearer",
        copilot_expires_at=int(time.time()) + 600,
    )
    save_tokens(tokens, path)

    store = CopilotTokenStore(path=path)

    import asyncio

    bearer = asyncio.run(store.get_copilot_bearer())
    assert bearer == "cached-bearer"


def test_coerce_positive_int_handles_garbage() -> None:
    assert _coerce_positive_int(None, default=5) == 5
    assert _coerce_positive_int("not int", default=5) == 5
    assert _coerce_positive_int(-1, default=5) == 5
    assert _coerce_positive_int(0, default=5) == 5
    assert _coerce_positive_int(7, default=5) == 7
    assert _coerce_positive_int("7", default=5) == 7


def test_open_browser_returns_false_on_empty_url() -> None:
    assert _open_browser(None) is False
    assert _open_browser("") is False


def test_open_browser_swallows_exceptions(monkeypatch: pytest.MonkeyPatch) -> None:
    import webbrowser

    def boom(_url: str, new: int = 0) -> bool:
        raise RuntimeError("no browser available")

    monkeypatch.setattr(webbrowser, "open", boom)
    assert _open_browser("https://example.com") is False


def test_login_status_when_not_logged_in(tmp_path: Path) -> None:
    store = CopilotTokenStore(path=tmp_path / "missing.json")
    status = store.login_status()
    assert status["connected"] is False
    assert "reason" in status


def test_login_status_when_logged_in(tmp_path: Path) -> None:
    path = tmp_path / "copilot.json"
    save_tokens(CopilotTokens(github_oauth_token="gho"), path)
    store = CopilotTokenStore(path=path)
    status = store.login_status()
    assert status["connected"] is True
    assert status["copilot_expires_at"] == 0
    assert status["has_short_lived_token"] is False


def test_build_request_body_translates_user_image_to_image_url() -> None:
    """User-message images survive Anthropic→OpenAI conversion as ``image_url`` parts."""
    request = MessagesRequest.model_validate(
        {
            "model": "claude-sonnet-4",
            "max_tokens": 16,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is in this image?"},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": "AAAAB3NzaC1y",
                            },
                        },
                    ],
                }
            ],
        }
    )

    body = build_request_body(request, thinking_enabled=False)

    user_msg = body["messages"][-1]
    assert user_msg["role"] == "user"
    assert isinstance(user_msg["content"], list)
    assert user_msg["content"] == [
        {"type": "text", "text": "What is in this image?"},
        {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,AAAAB3NzaC1y"},
        },
    ]


def test_build_request_body_forwards_effort_as_reasoning_effort() -> None:
    """Anthropic ``output_config.effort`` is forwarded as OpenAI ``reasoning_effort``."""
    request = MessagesRequest.model_validate(
        {
            "model": "gpt-5.4",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
            "output_config": {"effort": "xhigh"},
        }
    )

    body = build_request_body(request, thinking_enabled=False)

    assert body["reasoning_effort"] == "xhigh"


def test_build_request_body_omits_reasoning_effort_when_unset() -> None:
    """Requests without ``output_config.effort`` must not include ``reasoning_effort``."""
    request = MessagesRequest.model_validate(
        {
            "model": "gpt-5.4",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
        }
    )

    body = build_request_body(request, thinking_enabled=False)

    assert "reasoning_effort" not in body


def test_build_request_body_clamps_unsupported_effort_for_opus_4_8() -> None:
    """claude-opus-4.8 only accepts ``medium``; ``low`` must be clamped, not 400."""
    request = MessagesRequest.model_validate(
        {
            "model": "claude-opus-4.8",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
            "output_config": {"effort": "low"},
        }
    )

    body = build_request_body(request, thinking_enabled=False)

    assert body["reasoning_effort"] == "medium"


def test_build_request_body_clamps_high_effort_for_opus_4_8() -> None:
    """A higher unsupported effort is also clamped to the only allowed value."""
    request = MessagesRequest.model_validate(
        {
            "model": "claude-opus-4.8",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
            "output_config": {"effort": "xhigh"},
        }
    )

    body = build_request_body(request, thinking_enabled=False)

    assert body["reasoning_effort"] == "medium"


def test_build_request_body_preserves_supported_effort_for_opus_4_8() -> None:
    """A supported effort passes through unchanged."""
    request = MessagesRequest.model_validate(
        {
            "model": "claude-opus-4.8",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
            "output_config": {"effort": "medium"},
        }
    )

    body = build_request_body(request, thinking_enabled=False)

    assert body["reasoning_effort"] == "medium"


def test_build_request_body_clamps_effort_for_opus_4_7() -> None:
    """claude-opus-4.7 only accepts ``medium``; ``low``/``high`` must be clamped."""
    for sent in ("low", "high", "xhigh"):
        request = MessagesRequest.model_validate(
            {
                "model": "claude-opus-4.7",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}],
                "output_config": {"effort": sent},
            }
        )

        body = build_request_body(request, thinking_enabled=False)

        assert body["reasoning_effort"] == "medium", sent


def test_build_request_body_clamps_effort_for_opus_4_7_high_variant() -> None:
    """claude-opus-4.7-high only accepts ``high``."""
    request = MessagesRequest.model_validate(
        {
            "model": "claude-opus-4.7-high",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
            "output_config": {"effort": "low"},
        }
    )

    body = build_request_body(request, thinking_enabled=False)

    assert body["reasoning_effort"] == "high"


def test_build_request_body_clamps_unknown_effort_toward_strongest() -> None:
    """An unknown effort (e.g. ``max``) clamps to the strongest allowed tier.

    A model allowing {low, xhigh} and a ``max`` request must pick ``xhigh``
    (rank-nearest), not ``low`` (which the old alphabetical fallback returned).
    """
    from providers.github_copilot import request as copilot_request

    body = {"model": "fake-model", "reasoning_effort": "max"}
    original = copilot_request._MODEL_ALLOWED_EFFORTS
    copilot_request._MODEL_ALLOWED_EFFORTS = {
        "fake-model": frozenset({"low", "xhigh"})
    }
    try:
        copilot_request.clamp_reasoning_effort_for_body(body)
    finally:
        copilot_request._MODEL_ALLOWED_EFFORTS = original

    assert body["reasoning_effort"] == "xhigh"


def test_unsupported_efforts_are_clamped_not_dropped_for_listed_models() -> None:
    """Every effort Claude Code may send is clamped to an allowed value."""
    for sent in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
        request = MessagesRequest.model_validate(
            {
                "model": "claude-opus-4.8",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}],
                "output_config": {"effort": sent},
            }
        )

        body = build_request_body(request, thinking_enabled=False)

        assert body["reasoning_effort"] == "medium", sent
