"""Tests for ``MODEL_CONTEXT_OVERFLOW_FALLBACKS`` / ``MODEL_CONTEXT_WINDOW_LIMITS``.

The validators do enough work — provider-prefix enforcement, integer parsing,
``a=b,c=d`` syntax — that a misconfigured ``.env`` should fail at startup
rather than first-overflow. These tests pin those guarantees.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from config.settings import Settings


def _isolated_settings(monkeypatch, **env: str) -> Settings:
    """Build a Settings instance with a clean env, overriding only the passed vars."""
    for key in (
        "MODEL",
        "MODEL_CONTEXT_OVERFLOW_FALLBACKS",
        "MODEL_CONTEXT_WINDOW_LIMITS",
    ):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setitem(Settings.model_config, "env_file", ())
    return Settings()


class TestContextOverflowFallbacksParsing:
    def test_default_is_empty_mapping(self, monkeypatch):
        settings = _isolated_settings(monkeypatch)
        assert settings.model_context_overflow_fallbacks == {}

    def test_blank_env_var_is_empty_mapping(self, monkeypatch):
        settings = _isolated_settings(monkeypatch, MODEL_CONTEXT_OVERFLOW_FALLBACKS="")
        assert settings.model_context_overflow_fallbacks == {}

    def test_single_pair_parsed(self, monkeypatch):
        settings = _isolated_settings(
            monkeypatch,
            MODEL_CONTEXT_OVERFLOW_FALLBACKS=(
                "github_copilot/claude-opus-4.7-xhigh="
                "github_copilot/claude-opus-4.7-max"
            ),
        )
        assert settings.model_context_overflow_fallbacks == {
            "github_copilot/claude-opus-4.7-xhigh": "github_copilot/claude-opus-4.7-max"
        }

    def test_multiple_pairs_parsed_with_whitespace_tolerance(self, monkeypatch):
        settings = _isolated_settings(
            monkeypatch,
            MODEL_CONTEXT_OVERFLOW_FALLBACKS=(
                " github_copilot/a = github_copilot/b , open_router/c=open_router/d"
            ),
        )
        assert settings.model_context_overflow_fallbacks == {
            "github_copilot/a": "github_copilot/b",
            "open_router/c": "open_router/d",
        }

    def test_helper_returns_fallback_or_none(self, monkeypatch):
        settings = _isolated_settings(
            monkeypatch,
            MODEL_CONTEXT_OVERFLOW_FALLBACKS=(
                "github_copilot/claude-opus-4.7-xhigh="
                "github_copilot/claude-opus-4.7-max"
            ),
        )
        assert (
            settings.context_overflow_fallback_for(
                "github_copilot/claude-opus-4.7-xhigh"
            )
            == "github_copilot/claude-opus-4.7-max"
        )
        assert settings.context_overflow_fallback_for("github_copilot/other") is None

    def test_missing_equals_rejected_at_startup(self, monkeypatch):
        with pytest.raises(ValidationError) as exc:
            _isolated_settings(
                monkeypatch,
                MODEL_CONTEXT_OVERFLOW_FALLBACKS="github_copilot/a github_copilot/b",
            )
        assert "must use 'origin=fallback' syntax" in str(exc.value)

    def test_missing_provider_prefix_rejected(self, monkeypatch):
        with pytest.raises(ValidationError) as exc:
            _isolated_settings(
                monkeypatch,
                MODEL_CONTEXT_OVERFLOW_FALLBACKS="claude-opus-4.7-xhigh=github_copilot/claude-opus-4.7-max",
            )
        assert "must use 'provider/model' format" in str(exc.value)

    def test_unknown_provider_rejected(self, monkeypatch):
        with pytest.raises(ValidationError) as exc:
            _isolated_settings(
                monkeypatch,
                MODEL_CONTEXT_OVERFLOW_FALLBACKS="not_a_provider/x=github_copilot/y",
            )
        assert "unknown provider 'not_a_provider'" in str(exc.value)


class TestContextWindowLimitsParsing:
    def test_default_is_empty_mapping(self, monkeypatch):
        settings = _isolated_settings(monkeypatch)
        assert settings.model_context_window_limits == {}

    def test_blank_env_var_is_empty_mapping(self, monkeypatch):
        settings = _isolated_settings(monkeypatch, MODEL_CONTEXT_WINDOW_LIMITS="")
        assert settings.model_context_window_limits == {}

    def test_pairs_parsed_to_int(self, monkeypatch):
        settings = _isolated_settings(
            monkeypatch,
            MODEL_CONTEXT_WINDOW_LIMITS=(
                "github_copilot/claude-opus-4.7-xhigh=168000,"
                "github_copilot/claude-opus-4.7-max=200000"
            ),
        )
        assert settings.model_context_window_limits == {
            "github_copilot/claude-opus-4.7-xhigh": 168000,
            "github_copilot/claude-opus-4.7-max": 200000,
        }
        assert (
            settings.context_window_limit_for("github_copilot/claude-opus-4.7-xhigh")
            == 168000
        )
        assert settings.context_window_limit_for("missing/model") is None

    def test_non_integer_value_rejected(self, monkeypatch):
        with pytest.raises(ValidationError) as exc:
            _isolated_settings(
                monkeypatch,
                MODEL_CONTEXT_WINDOW_LIMITS="github_copilot/x=not-a-number",
            )
        assert "must be an integer" in str(exc.value)

    def test_zero_or_negative_value_rejected(self, monkeypatch):
        with pytest.raises(ValidationError) as exc:
            _isolated_settings(
                monkeypatch,
                MODEL_CONTEXT_WINDOW_LIMITS="github_copilot/x=0",
            )
        assert "must be > 0" in str(exc.value)

    def test_missing_provider_prefix_rejected(self, monkeypatch):
        with pytest.raises(ValidationError) as exc:
            _isolated_settings(
                monkeypatch,
                MODEL_CONTEXT_WINDOW_LIMITS="claude-opus-4.7-xhigh=168000",
            )
        assert "must use 'provider/model' format" in str(exc.value)
