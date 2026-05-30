"""GitHub Copilot provider — OpenAI Chat Completions backed by device-flow OAuth."""

from __future__ import annotations

from typing import Any

from providers.base import ProviderConfig
from providers.openai_compat import OpenAIChatTransport

from .auth import CopilotTokenStore
from .request import build_request_body, clamp_reasoning_effort_for_body

GITHUB_COPILOT_DEFAULT_BASE = "https://api.githubcopilot.com"

# Editor identification headers Copilot requires on every request. Bumped to a
# recent VS Code / Copilot Chat version pair widely used by community Copilot
# proxies (older values get silently rejected as stale-client). Shared by both
# the per-request chat call (this module) and the token-mint call in
# :mod:`providers.github_copilot.auth` so they stay in sync.
COPILOT_EDITOR_HEADERS: dict[str, str] = {
    "Editor-Version": "vscode/1.99.0",
    "Editor-Plugin-Version": "copilot-chat/0.26.0",
    "Copilot-Integration-Id": "vscode-chat",
    "Openai-Intent": "conversation-panel",
    "User-Agent": "GitHubCopilotChat/0.26.0",
}


class GitHubCopilotProvider(OpenAIChatTransport):
    """Copilot provider — auth headers are minted per request via OAuth.

    The base ``api_key`` baked into AsyncOpenAI is a placeholder; the real
    ``Authorization: Bearer`` header is injected per request through
    :meth:`OpenAIChatTransport._resolve_request_headers`.
    """

    def __init__(self, config: ProviderConfig):
        super().__init__(
            config,
            provider_name="github_copilot",
            base_url=config.base_url or GITHUB_COPILOT_DEFAULT_BASE,
            api_key="copilot-bootstrap",
        )
        self._token_store = CopilotTokenStore(proxy=config.proxy)

    def _build_request_body(
        self, request: Any, thinking_enabled: bool | None = None
    ) -> dict:
        return build_request_body(
            request,
            thinking_enabled=self._is_thinking_enabled(request, thinking_enabled),
        )

    def _get_retry_request_body(self, error: Exception, body: dict) -> dict | None:
        """Re-clamp ``reasoning_effort`` after a context-overflow model swap.

        The base implementation swaps ``body["model"]`` to the configured
        fallback. The fallback model may accept a different set of reasoning
        efforts (e.g. ``claude-opus-4.7-xhigh`` -> ``claude-opus-4.8``, which
        only accepts ``medium``), so the swapped body must be re-clamped or the
        retry fails with a fresh 400 invalid_reasoning_effort.
        """
        retry_body = super()._get_retry_request_body(error, body)
        if retry_body is None:
            return None
        clamp_reasoning_effort_for_body(retry_body)
        return retry_body

    async def _resolve_request_headers(self) -> dict[str, str] | None:
        bearer = await self._token_store.get_copilot_bearer()
        return {**COPILOT_EDITOR_HEADERS, "Authorization": f"Bearer {bearer}"}
