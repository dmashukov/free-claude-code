"""Preflight context-overflow escalation in ``ClaudeProxyService.create_message``.

Asserts the service swaps to the configured fallback model BEFORE issuing the
upstream request when our token estimate already exceeds the configured
limit. This is the cheap branch that avoids the doomed upstream call entirely;
the streaming layer's on-error retry (covered in
``tests/providers/test_context_overflow_fallback.py``) is the safety net for
cases where our estimate underreports.
"""

from __future__ import annotations

from unittest.mock import MagicMock

from api.models.anthropic import Message, MessagesRequest
from api.services import ClaudeProxyService
from config.settings import Settings


def _settings_with_fallback(monkeypatch, *, limit: int) -> Settings:
    """Build a Settings instance that routes opus -> github_copilot/xhigh and configures a fallback."""
    monkeypatch.delenv("MODEL", raising=False)
    monkeypatch.setenv("MODEL_OPUS", "github_copilot/claude-opus-4.7-xhigh")
    monkeypatch.setenv(
        "MODEL_CONTEXT_OVERFLOW_FALLBACKS",
        "github_copilot/claude-opus-4.7-xhigh=github_copilot/claude-opus-4.7-max",
    )
    monkeypatch.setenv(
        "MODEL_CONTEXT_WINDOW_LIMITS",
        f"github_copilot/claude-opus-4.7-xhigh={limit}",
    )
    monkeypatch.setitem(Settings.model_config, "env_file", ())
    return Settings()


def _make_service(
    settings: Settings, mock_provider, token_estimate: int
) -> ClaudeProxyService:
    """Service wired with a fixed token-counter and a captured provider."""
    return ClaudeProxyService(
        settings,
        provider_getter=lambda _: mock_provider,
        token_counter=lambda *_a, **_kw: token_estimate,
    )


def _capture_provider(captured: dict[str, object]) -> MagicMock:
    """Provider whose ``stream_response`` records the request model on call.

    ``ClaudeProxyService.create_message`` returns a ``StreamingResponse`` and
    hands ``provider.stream_response(...)`` straight to it without iterating;
    so we cannot rely on the generator body running. Instead, we capture the
    inputs at the *call* site via a sync function that yields an async
    generator; the args are recorded the moment the service invokes us.
    """
    provider = MagicMock()

    def _stream(request, **kwargs):
        captured["model"] = request.model
        captured["kwargs"] = kwargs

        async def _agen():
            yield "event: ping\ndata: {}\n\n"

        return _agen()

    provider.stream_response = _stream
    return provider


def test_preflight_swaps_model_when_estimate_exceeds_limit(monkeypatch):
    """When token estimate > limit, the upstream call uses the fallback model."""
    settings = _settings_with_fallback(monkeypatch, limit=168000)
    captured: dict[str, object] = {}
    provider = _capture_provider(captured)
    service = _make_service(settings, provider, token_estimate=168_500)

    service.create_message(
        MessagesRequest(
            model="claude-opus-4-7",
            max_tokens=10,
            messages=[Message(role="user", content="big input")],
        )
    )

    assert captured["model"] == "claude-opus-4.7-max", (
        "Preflight escalation should have swapped to the configured fallback "
        f"before calling the provider; saw {captured['model']!r}"
    )


def test_preflight_does_not_swap_when_estimate_under_limit(monkeypatch):
    """Estimate at or below the limit must use the original model."""
    settings = _settings_with_fallback(monkeypatch, limit=168000)
    captured: dict[str, object] = {}
    provider = _capture_provider(captured)
    service = _make_service(settings, provider, token_estimate=160_000)

    service.create_message(
        MessagesRequest(
            model="claude-opus-4-7",
            max_tokens=10,
            messages=[Message(role="user", content="modest input")],
        )
    )

    assert captured["model"] == "claude-opus-4.7-xhigh", (
        f"Estimate under the limit must NOT escalate; saw {captured['model']!r}"
    )


def test_preflight_no_swap_when_no_limit_configured(monkeypatch):
    """Without a context-window limit, preflight is inert (no estimation cost beyond token_counter)."""
    monkeypatch.delenv("MODEL", raising=False)
    monkeypatch.setenv("MODEL_OPUS", "github_copilot/claude-opus-4.7-xhigh")
    monkeypatch.setenv(
        "MODEL_CONTEXT_OVERFLOW_FALLBACKS",
        "github_copilot/claude-opus-4.7-xhigh=github_copilot/claude-opus-4.7-max",
    )
    monkeypatch.delenv("MODEL_CONTEXT_WINDOW_LIMITS", raising=False)
    monkeypatch.setitem(Settings.model_config, "env_file", ())
    settings = Settings()

    captured: dict[str, object] = {}
    provider = _capture_provider(captured)
    service = _make_service(settings, provider, token_estimate=10_000_000)

    service.create_message(
        MessagesRequest(
            model="claude-opus-4-7",
            max_tokens=10,
            messages=[Message(role="user", content="x")],
        )
    )

    assert captured["model"] == "claude-opus-4.7-xhigh"


def test_preflight_no_swap_when_no_fallback_configured(monkeypatch):
    """A configured limit alone (no fallback) should not change routing."""
    monkeypatch.delenv("MODEL", raising=False)
    monkeypatch.setenv("MODEL_OPUS", "github_copilot/claude-opus-4.7-xhigh")
    monkeypatch.delenv("MODEL_CONTEXT_OVERFLOW_FALLBACKS", raising=False)
    monkeypatch.setenv(
        "MODEL_CONTEXT_WINDOW_LIMITS", "github_copilot/claude-opus-4.7-xhigh=100"
    )
    monkeypatch.setitem(Settings.model_config, "env_file", ())
    settings = Settings()

    captured: dict[str, object] = {}
    provider = _capture_provider(captured)
    service = _make_service(settings, provider, token_estimate=999_999)

    service.create_message(
        MessagesRequest(
            model="claude-opus-4-7",
            max_tokens=10,
            messages=[Message(role="user", content="x")],
        )
    )

    assert captured["model"] == "claude-opus-4.7-xhigh"
