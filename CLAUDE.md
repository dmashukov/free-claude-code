IMPORTANT: Ensure you've thoroughly reviewed the [AGENTS.md](AGENTS.md) file before beginning any work.

## GITHUB COPILOT MODEL LISTING

To check available models for your GitHub Copilot account, run this PowerShell command:

```powershell
$token = (Get-Content "$HOME\.config\free-claude-code\copilot.json" | ConvertFrom-Json).copilot_token
(Invoke-RestMethod -Uri "https://api.githubcopilot.com/models" -Headers @{
    "Authorization"="Bearer $token"
    "Editor-Version"="vscode/1.99.0"
    "Editor-Plugin-Version"="copilot-chat/0.26.0"
    "Copilot-Integration-Id"="vscode-chat"
}).data | Select-Object -ExpandProperty id | Sort-Object
```

Or using curl (bash/zsh):

```bash
TOKEN=$(jq -r '.copilot_token' ~/.config/free-claude-code/copilot.json)
curl -s "https://api.githubcopilot.com/models" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Editor-Version: vscode/1.99.0" \
  -H "Editor-Plugin-Version: copilot-chat/0.26.0" \
  -H "Copilot-Integration-Id: vscode-chat" | jq '.data[].id' | sort
```

**Note**: The copilot_token is short-lived (~25 min). If expired, start the proxy once to refresh it, then re-run the command.

## REASONING EFFORT SUPPORT (PER MODEL)

The `/models` endpoint exposes per-model reasoning-effort support at
`capabilities.supports.reasoning_effort`. GitHub Copilot returns
`400 invalid_reasoning_effort` if a request sends an unsupported value
(e.g. Claude Code sends `output_config.effort=low` to a model that only
allows `medium`). Inspect supported values with:

```powershell
$token = (Get-Content "$HOME\.config\free-claude-code\copilot.json" | ConvertFrom-Json).copilot_token
$resp = Invoke-RestMethod -Uri "https://api.githubcopilot.com/models" -Headers @{
    "Authorization"="Bearer $token"; "Editor-Version"="vscode/1.99.0"
    "Editor-Plugin-Version"="copilot-chat/0.26.0"; "Copilot-Integration-Id"="vscode-chat" }
$resp.data | Sort-Object id -Unique | ForEach-Object {
    $eff = $_.capabilities.supports.reasoning_effort
    if ($eff) { [pscustomobject]@{ id=$_.id; reasoning_effort=($eff -join ", ") } }
} | Format-Table -AutoSize
```

Observed support (2026-05-29 snapshot — re-run the command to refresh):

| Model | reasoning_effort values |
| --- | --- |
| claude-opus-4.6 | low, medium, high |
| claude-opus-4.6-1m | low, medium, high |
| claude-opus-4.7 | medium |
| claude-opus-4.7-1m-internal | low, medium, high, xhigh |
| claude-opus-4.7-high | high |
| claude-opus-4.7-xhigh | xhigh |
| claude-opus-4.8 | medium |
| claude-sonnet-4.6 | low, medium, high |
| gemini-3-flash-preview | low, medium, high |
| gemini-3.1-pro-preview | low, medium, high |
| gemini-3.5-flash | low, medium, high |
| gpt-5-mini | low, medium, high |
| gpt-5.2 | low, medium, high, xhigh |
| gpt-5.2-codex | low, medium, high, xhigh |
| gpt-5.3-codex | low, medium, high, xhigh |
| gpt-5.4 | low, medium, high, xhigh |
| gpt-5.4-mini | none, low, medium, high, xhigh |
| gpt-5.5 | none, low, medium, high, xhigh |
| lark-picker-secondary | low, medium, high |

Key insights:

- **`xhigh` is only supported by** `claude-opus-4.7-1m-internal`,
  `claude-opus-4.7-xhigh`, `gpt-5.2`, `gpt-5.2-codex`, `gpt-5.3-codex`,
  `gpt-5.4`, `gpt-5.4-mini`, and `gpt-5.5`. No plain Claude Opus model
  supports it.
- **`claude-opus-4.7` and `claude-opus-4.8` only accept `medium`.** Sending
  `low`/`high`/`xhigh` to them returns `400 invalid_reasoning_effort`.
- The proxy clamps unsupported efforts to the nearest allowed value in
  `providers/github_copilot/request.py` (`_MODEL_ALLOWED_EFFORTS` +
  `_clamp_reasoning_effort`) to avoid these 400s. When Copilot adds/changes
  models, update that map (or make it data-driven from the `/models` payload).

## OUTPUT_CONFIG.EFFORT FORWARDING (CLAUDE CODE -> PROVIDER)

Claude Code sends reasoning effort as `output_config: {"effort": "..."}` on the
Anthropic request body (values: `low`/`medium`/`high`/`xhigh`/`max`). The proxy
forwards it to OpenAI-compatible providers as the top-level `reasoning_effort`
field in `build_base_request_body` (`core/anthropic/conversion.py`). Native
Anthropic providers pass `output_config` through unchanged (it is in the
`_REQUEST_FIELDS` allowlist in `core/anthropic/native_messages_request.py`).

## MID-CONVERSATION SYSTEM MESSAGES (OPUS 4.8+)

Claude Opus 4.8 introduced mid-conversation system messages: Claude Code may
insert a `{"role": "system", ...}` entry *inside* the `messages` array (not just
the top-level `system` field) after a user turn.

Symptom if unsupported: `422 literal_error` at
`loc=["body","messages",N,"role"]` with `input="system"`, rejected during
Pydantic validation before any provider call.

Handling in this codebase:

- `api/models/anthropic.py` — `Message.role` is
  `Literal["user", "assistant", "system"]`. Removing `system` reintroduces the
  422.
- `core/anthropic/conversion.py` — `convert_messages` has an explicit
  `role == "system"` branch that emits `{"role": "system", content}` for
  OpenAI-compatible providers, flattening list content to text. Without it, a
  system message with *list* content is silently dropped.
- Native Anthropic providers forward `messages` verbatim, so they need no
  special handling once validation accepts the role.
- This affects all routed models, including pre-4.8 ones (sonnet-4.5,
  haiku-4.5). Both Copilot's OpenAI surface and native Anthropic accept
  `role:system` mid-array, so forwarding it is safe.


