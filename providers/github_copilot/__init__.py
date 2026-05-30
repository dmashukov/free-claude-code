"""GitHub Copilot provider — OpenAI Chat Completions over device-flow OAuth."""

from .client import (
    COPILOT_EDITOR_HEADERS,
    GITHUB_COPILOT_DEFAULT_BASE,
    GitHubCopilotProvider,
)

__all__ = [
    "COPILOT_EDITOR_HEADERS",
    "GITHUB_COPILOT_DEFAULT_BASE",
    "GitHubCopilotProvider",
]
