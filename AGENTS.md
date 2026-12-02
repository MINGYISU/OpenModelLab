# Commit attribution

Whenever an AI agent creates a commit in this repository, keep the user's Git
author identity and add a `Co-authored-by:` trailer identifying that agent.
This applies to all agents, including Claude, Codex, Antigravity, and Copilot.

Use your own agent name and official attribution email when available. Do not
invent an email address or use another agent's identity. If your attribution
email is unknown, ask the user which address to use before committing.

For example, Codex uses:

```text
Co-authored-by: Codex <noreply@openai.com>
```

Apply this to new commits; do not rewrite existing commits just to add attribution.
