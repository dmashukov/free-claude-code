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