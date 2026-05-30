"""GitHub OAuth device flow for the Copilot provider.

Implements the user-interactive part of authentication: the long-lived GitHub
OAuth access token. The short-lived Copilot API token is minted from this in
:mod:`providers.github_copilot.auth`.
"""

from __future__ import annotations

import asyncio
import contextlib
import webbrowser
from dataclasses import dataclass

import httpx

GITHUB_DEVICE_CODE_URL = "https://github.com/login/device/code"
GITHUB_ACCESS_TOKEN_URL = "https://github.com/login/oauth/access_token"
DEVICE_FLOW_SCOPE = "read:user"


class DeviceFlowError(Exception):
    """Raised when the device flow fails (denied, expired, network)."""


@dataclass(frozen=True, slots=True)
class DeviceCode:
    device_code: str
    user_code: str
    verification_uri: str
    verification_uri_complete: str | None
    interval: int
    expires_in: int


def _coerce_positive_int(value: object, default: int) -> int:
    """Best-effort positive int coercion (returns ``default`` for None/garbage)."""
    if value is None:
        return default
    if isinstance(value, bool):
        # bool is a subclass of int — refuse it explicitly so True doesn't
        # silently get treated as the value 1.
        return default
    if isinstance(value, int):
        return value if value > 0 else default
    if isinstance(value, str):
        try:
            result = int(value)
        except ValueError:
            return default
        return result if result > 0 else default
    return default


async def _request_device_code(client: httpx.AsyncClient, client_id: str) -> DeviceCode:
    response = await client.post(
        GITHUB_DEVICE_CODE_URL,
        data={"client_id": client_id, "scope": DEVICE_FLOW_SCOPE},
        headers={"Accept": "application/json"},
    )
    response.raise_for_status()
    payload = response.json()
    try:
        return DeviceCode(
            device_code=payload["device_code"],
            user_code=payload["user_code"],
            verification_uri=payload["verification_uri"],
            verification_uri_complete=payload.get("verification_uri_complete"),
            interval=_coerce_positive_int(payload.get("interval"), default=5),
            expires_in=_coerce_positive_int(payload.get("expires_in"), default=900),
        )
    except KeyError as exc:
        raise DeviceFlowError(
            f"Malformed device-code response from GitHub (missing {exc.args[0]!r})."
        ) from exc


async def _poll_for_token(
    client: httpx.AsyncClient,
    *,
    client_id: str,
    device_code: str,
    interval: int,
    expires_in: int,
) -> str:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + expires_in
    while loop.time() < deadline:
        await asyncio.sleep(interval)
        try:
            response = await client.post(
                GITHUB_ACCESS_TOKEN_URL,
                data={
                    "client_id": client_id,
                    "device_code": device_code,
                    "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                },
                headers={"Accept": "application/json"},
            )
        except httpx.RequestError as exc:
            # Transient network error — keep polling until deadline.
            print(f"  (Transient network error while polling: {exc!r}; retrying.)")
            continue

        # 5xx responses can happen during deploys; keep polling rather than aborting.
        if response.status_code >= 500:
            print(
                f"  (GitHub returned HTTP {response.status_code} while polling; retrying.)"
            )
            continue
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise DeviceFlowError(
                f"GitHub OAuth device-flow rejected the request: HTTP "
                f"{exc.response.status_code} {exc.response.text!r}"
            ) from exc

        payload = response.json()
        if "access_token" in payload:
            return payload["access_token"]
        error = payload.get("error")
        if error == "authorization_pending":
            continue
        if error == "slow_down":
            interval += 5
            continue
        if error == "expired_token":
            raise DeviceFlowError("Device code expired before authorization.")
        if error == "access_denied":
            raise DeviceFlowError("Authorization was denied by the user.")
        raise DeviceFlowError(f"Unexpected device-flow response: {payload!r}")
    raise DeviceFlowError("Device-flow polling timed out.")


def _open_browser(url: str | None) -> bool:
    if not url:
        return False
    # ``webbrowser.open`` can raise a variety of exceptions on locked-down
    # terminals (no DISPLAY, missing executable, permission denied). Treat any
    # failure as "we couldn't open the browser" and let the user click manually.
    with contextlib.suppress(Exception):
        return webbrowser.open(url, new=2)
    return False


async def run_device_flow(client_id: str) -> str:
    """Run the GitHub OAuth device flow and return a long-lived access token.

    Prints the user code and verification URL to the terminal, attempts to open
    the user's default browser to the pre-filled authorization page, and polls
    until GitHub returns an access token (or the request times out).
    """
    if not client_id.strip():
        raise DeviceFlowError(
            "client_id is empty. Set FCC_COPILOT_CLIENT_ID before logging in."
        )

    async with httpx.AsyncClient(timeout=30.0) as client:
        device = await _request_device_code(client, client_id)

        print("\n=== GitHub Copilot login ===")
        print(f"  user code:     {device.user_code}")
        print(f"  open in browser: {device.verification_uri}")
        if device.verification_uri_complete:
            print(f"  one-click URL:   {device.verification_uri_complete}")
        opened = _open_browser(
            device.verification_uri_complete or device.verification_uri
        )
        if opened:
            print("  (Browser opened — confirm the code and click Authorize.)")
        else:
            print("  (Could not open browser automatically — visit the URL above.)")
        print("  Waiting for authorization …\n")

        return await _poll_for_token(
            client,
            client_id=client_id,
            device_code=device.device_code,
            interval=device.interval,
            expires_in=device.expires_in,
        )
