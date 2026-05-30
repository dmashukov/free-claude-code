"""Copilot token storage and short-lived token mint.

The long-lived GitHub OAuth ``access_token`` is obtained once via
:mod:`providers.github_copilot.device_flow` and persisted on disk. From it, a
short-lived (~25 min) Copilot API token is minted on demand and cached.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from providers.exceptions import AuthenticationError

COPILOT_INTERNAL_TOKEN_URL = "https://api.github.com/copilot_internal/v2/token"
DEFAULT_TOKEN_FILE = Path.home() / ".config" / "free-claude-code" / "copilot.json"
TOKEN_REFRESH_LEEWAY_SECONDS = 60


@dataclass(slots=True)
class CopilotTokens:
    github_oauth_token: str
    copilot_token: str = ""
    copilot_expires_at: int = 0

    def to_dict(self) -> dict[str, str | int]:
        return {
            "github_oauth_token": self.github_oauth_token,
            "copilot_token": self.copilot_token,
            "copilot_expires_at": self.copilot_expires_at,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> CopilotTokens:
        gh = payload.get("github_oauth_token")
        if not isinstance(gh, str) or not gh:
            raise AuthenticationError(
                "copilot.json is missing 'github_oauth_token'. Run fcc-copilot-login."
            )
        copilot_token_raw = payload.get("copilot_token")
        copilot_token = copilot_token_raw if isinstance(copilot_token_raw, str) else ""
        expires_at_raw = payload.get("copilot_expires_at")
        if isinstance(expires_at_raw, int):
            expires_at = expires_at_raw
        elif isinstance(expires_at_raw, str) and expires_at_raw.isdigit():
            expires_at = int(expires_at_raw)
        else:
            expires_at = 0
        return cls(
            github_oauth_token=gh,
            copilot_token=copilot_token,
            copilot_expires_at=expires_at,
        )


def _write_secure(path: Path, data: str) -> None:
    """Write *data* to *path* with 0600 permissions on POSIX (best-effort on Windows).

    Uses a temp file + ``Path.replace`` for atomicity. On Windows ``replace``
    is atomic via ``MoveFileExW`` but can occasionally fail with
    ``PermissionError`` if AV scanners or another process holds the file open;
    callers are expected to surface such errors to the user.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(data, encoding="utf-8")
    if hasattr(os, "chmod") and os.name == "posix":
        os.chmod(tmp, 0o600)
    tmp.replace(path)


def save_tokens(tokens: CopilotTokens, path: Path = DEFAULT_TOKEN_FILE) -> None:
    """Persist *tokens* to *path* atomically with restrictive permissions."""
    _write_secure(path, json.dumps(tokens.to_dict(), indent=2))


def load_tokens(path: Path = DEFAULT_TOKEN_FILE) -> CopilotTokens:
    """Load tokens from *path* or raise :class:`AuthenticationError`."""
    if not path.is_file():
        raise AuthenticationError(
            f"GitHub Copilot is not logged in: {path} not found. "
            "Run `fcc-copilot-login` first."
        )
    try:
        payload: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AuthenticationError(
            f"Could not read Copilot token file at {path}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise AuthenticationError(
            f"Copilot token file at {path} is malformed (expected object)."
        )
    # Narrow keys to ``str`` for ``from_dict``; non-str keys would mean the file
    # was not produced by this code.
    if not all(isinstance(k, str) for k in payload):
        raise AuthenticationError(f"Copilot token file at {path} has non-string keys.")
    typed_payload: dict[str, object] = {str(k): v for k, v in payload.items()}
    return CopilotTokens.from_dict(typed_payload)


class CopilotTokenStore:
    """Cache + refresh the short-lived Copilot API token from a GitHub OAuth token."""

    def __init__(self, path: Path = DEFAULT_TOKEN_FILE, *, proxy: str = ""):
        self._path = path
        self._proxy = proxy or None
        self._tokens: CopilotTokens | None = None
        self._lock = asyncio.Lock()

    def _load_if_needed(self) -> CopilotTokens:
        if self._tokens is None:
            self._tokens = load_tokens(self._path)
        return self._tokens

    def _is_fresh(self, tokens: CopilotTokens) -> bool:
        if not tokens.copilot_token:
            return False
        return time.time() < tokens.copilot_expires_at - TOKEN_REFRESH_LEEWAY_SECONDS

    async def _mint(self, tokens: CopilotTokens) -> CopilotTokens:
        # Imported lazily to avoid a circular import (client -> auth -> client).
        from providers.github_copilot.client import COPILOT_EDITOR_HEADERS

        async with httpx.AsyncClient(timeout=30.0, proxy=self._proxy) as client:
            response = await client.get(
                COPILOT_INTERNAL_TOKEN_URL,
                headers={
                    **COPILOT_EDITOR_HEADERS,
                    "Authorization": f"token {tokens.github_oauth_token}",
                    "Accept": "application/json",
                },
            )
        if response.status_code in (401, 403):
            raise AuthenticationError(
                "GitHub OAuth token rejected by Copilot. "
                "Re-run `fcc-copilot-login` (the token may have been revoked or "
                "the account lacks an active Copilot subscription)."
            )
        response.raise_for_status()
        payload = response.json()
        copilot_token = payload.get("token")
        expires_at = payload.get("expires_at")
        if not isinstance(copilot_token, str) or not isinstance(expires_at, int):
            raise AuthenticationError(f"Unexpected Copilot token payload: {payload!r}")
        return CopilotTokens(
            github_oauth_token=tokens.github_oauth_token,
            copilot_token=copilot_token,
            copilot_expires_at=expires_at,
        )

    async def get_copilot_bearer(self) -> str:
        """Return a fresh short-lived Copilot API token, minting if needed."""
        async with self._lock:
            tokens = self._load_if_needed()
            if self._is_fresh(tokens):
                return tokens.copilot_token
            tokens = await self._mint(tokens)
            self._tokens = tokens
            save_tokens(tokens, self._path)
            return tokens.copilot_token

    def login_status(self) -> dict[str, object]:
        """Return a small status dict for admin UI / CLI display (no secrets)."""
        try:
            tokens = self._load_if_needed()
        except AuthenticationError as exc:
            return {"connected": False, "reason": str(exc)}
        return {
            "connected": True,
            "copilot_expires_at": tokens.copilot_expires_at,
            "has_short_lived_token": bool(tokens.copilot_token),
        }
