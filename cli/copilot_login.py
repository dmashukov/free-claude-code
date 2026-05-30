"""``fcc-copilot-login`` — interactive GitHub OAuth device-flow login for Copilot."""

from __future__ import annotations

import asyncio
import sys

from providers.github_copilot.auth import (
    DEFAULT_TOKEN_FILE,
    CopilotTokens,
    save_tokens,
)
from providers.github_copilot.device_flow import DeviceFlowError, run_device_flow


def _get_client_id() -> str:
    from config.settings import get_settings

    return get_settings().github_copilot_client_id.strip()


async def _async_main() -> int:
    client_id = _get_client_id()
    if not client_id:
        print(
            "FCC_COPILOT_CLIENT_ID is not set.\n"
            "Bring your own GitHub OAuth client_id with the device-flow grant\n"
            "enabled, then export it before running:\n"
            "    export FCC_COPILOT_CLIENT_ID=<your-client-id>\n"
            "    fcc-copilot-login\n"
            "See README.md for details.",
            file=sys.stderr,
        )
        return 2

    try:
        github_oauth_token = await run_device_flow(client_id)
    except DeviceFlowError as exc:
        print(f"Login failed: {exc}", file=sys.stderr)
        return 1

    try:
        save_tokens(CopilotTokens(github_oauth_token=github_oauth_token))
    except OSError as exc:
        print(
            f"Login succeeded but writing {DEFAULT_TOKEN_FILE} failed: {exc}\n"
            "Check directory permissions and re-run `fcc-copilot-login`.",
            file=sys.stderr,
        )
        return 1
    print(f"\nLogin succeeded. Tokens saved to {DEFAULT_TOKEN_FILE}.")
    print("Now start the proxy:  free-claude-code")
    return 0


def main() -> None:
    """Entrypoint registered as ``fcc-copilot-login``."""
    raise SystemExit(asyncio.run(_async_main()))
