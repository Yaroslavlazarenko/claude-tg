# claude-tg

<p align="center">
  <img src="docs/screenshots/hero-banner.png" alt="claude-tg — Full Claude Code CLI in Telegram" width="100%">
</p>

<p align="center">
  <a href="https://github.com/Yaroslavlazarenko/claude-tg/actions/workflows/tests.yml"><img src="https://github.com/Yaroslavlazarenko/claude-tg/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="https://github.com/Yaroslavlazarenko/claude-tg/tags"><img src="https://img.shields.io/badge/version-0.10.8-0ea5e9" alt="Version 0.10.8"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-22c55e" alt="MIT License"></a>
  <a href="https://core.telegram.org/bots/api"><img src="https://img.shields.io/badge/Telegram%20Bot%20API-21.0%2B%20%7C%2010.3--10.4-26A5E4?logo=telegram&logoColor=white" alt="Telegram Bot API"></a>
</p>

**Full Claude Code CLI in Telegram.** Not a stateless chatbot wrapper — `claude-tg` runs persistent [Claude Agent SDK](https://github.com/anthropics/claude-agent-sdk-python) sessions with real tools, MCP servers, file I/O, live streaming, parallel Forum Topic tasks, voice transcription, and interactive inline buttons.

---

## Why `claude-tg`?

Most Telegram bridges spawn a **fresh CLI process per message** and scrape stdout. That causes cold starts, lost context between turns, and zero mid-turn control.

`claude-tg` keeps **one persistent Claude Code process per chat or Forum Topic**:

- **Zero cold-start delay** — the Agent SDK session is warm and ready when your message arrives.
- **Mid-turn stdin injection** — send follow-ups while Claude is working; they arrive in-context (debounced at `0.5s`) instead of waiting in a separate queue.
- **Edit-aware messages** — edit any of your last 50 Telegram messages and Claude receives the updated text.
- **Full agentic capabilities** — Bash, file read/write/edit, web tools, subagents, skills, and custom MCP servers work just like in a terminal.
- **Pure Python, self-hosted** — no database, no Docker required; runs cleanly under `systemd` or directly from the CLI.

---

## Key Features

### Live Streaming & Rich Formatting
- **Native Bot API 10.4 drafts & Bot API 10.3 rich messages** — streams via `sendRichMessageDraft` in private chats (`CLAUDE_TG_DRAFT=1`) and persists GFM tables, headings, LaTeX, task lists, `<details>`, and `<tg-button>` natively (`CLAUDE_TG_RICH=1`), falling back automatically to rate-limited message edits and HTML formatting when needed.
- **Live tool & model telemetry** — displays the active tool call while running and summarizes duration, turns, tool count, context percentage, and actual routed model(s) (captured by `header_proxy.py` via `x-routed-model` when using gateways).
- **Configurable tool verbosity** — `/tools` switches between `compact` (live status line), `full` (every tool call), and `off`.
- **Live subagent cards** — `SubagentStreamer` tracks spawned `Agent`/`Task` subagents in separate, live-updated Telegram messages.
- **Smart message splitting** — splits long outputs across messages without breaking fenced code blocks, and honors the `===MSG===` delimiter for intentional multi-message replies.

### Forum Topics & Parallel Tasks (Duet Mode)
- **Isolated topic sessions** — add the bot to a supergroup with Topics enabled (`can_manage_topics` admin permission) or use Telegram DM topics; each topic gets its own Claude Code session (`data/sessions/<chat_id>_<thread_id>.json`) while **General** stays free for quick questions and orchestration.
- **Status-synced topic titles** — topic names automatically update with status prefixes (`🔄` working, `⏳` needs input, `✅` done). Closing or reopening a topic in Telegram syncs with `data/tasks.json`, and replying in a closed topic reopens it.
- **Auto-task demotion** — turns running longer than `CLAUDE_TG_AUTO_TASK_SECONDS` (default `90s`) in General trigger a "move to the background?" prompt with inline buttons: the turn keeps running in the chat unless you say yes, then it moves into a Task/Topic while a fresh General session stays responsive (`CLAUDE_TG_AUTO_TASK_CONFIRM=0` demotes without asking, `CLAUDE_TG_AUTO_TASK_SECONDS=0` disables).
- **Context forking** — `create_task(..., fork_from_main=True)` can fork the warm General session so a spun-off topic inherits recent conversation context.
- **Headless fallback** — when Topics are disabled, tasks still run in the background with a pinned live status card (`bg_status.py`) and stop buttons.

### Interactive Questions (`ask_user_with_buttons`) & Hook
- **Readable inline keyboards** — the built-in MCP tool `ask_user_with_buttons` puts full option descriptions in the message body and compact numbered buttons below (single-select, multi-select with toggle + Done, and an automatic `Other` free-text prompt).
- **Automatic `PreToolUse` redirect** — register `scripts/hooks/redirect_ask_to_tg_buttons.py` in `~/.claude/settings.json` to intercept terminal-only `AskUserQuestion` calls inside `claude-tg.service` while leaving normal terminal sessions untouched:

```json
{
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "AskUserQuestion",
        "hooks": [
          {
            "type": "command",
            "command": "/path/to/claude-tg/scripts/hooks/redirect_ask_to_tg_buttons.py"
          }
        ]
      }
    ]
  }
}
```

### Media, Voice & Interactive Review
- **Voice transcription** — incoming voice notes are transcribed via Groq Whisper (`GROQ_API_KEY`) and forwarded as text.
- **Photos, documents & context** — uploads are stored in `claude-tg-uploads/` (up to Telegram's 20 MB `getFile` limit) and passed by path alongside reply/quote excerpts and forward attribution; `list_recent_uploads` + `redownload_telegram_file` can recover cleaned-up files by `file_id`.
- **Smart file delivery** — `send_telegram_file` routes `.ogg`/`.oga`/`.opus` as voice messages, `.mp3`/`.m4a`/`.aac`/`.flac`/`.wav` as audio, and everything else as documents.
- **Tinder-style `/review`** — interactive inline review workflow configured via `{work_dir}/review_sources.json` (`/review_<slug>` jumps to a single item).

### Durable Delivery, Restart Resume & Self-Update
- **Persistent outbox** — finished responses are written to `data/outbox.json` first and retried in order across rate limits and network outages for up to 48 hours; deleted-topic messages fall back to the main chat with a note.
- **Restart resume** — `/restart` and `/update` gracefully stop active turns, save `restart_resume.json`, `execv` cleanly, and resume interrupted turns on startup.
- **Self-update (`/update`)** — checks or fast-forward pulls your git checkout (`CLAUDE_TG_REPO_DIR`), reinstalls the package, and restarts cleanly.
- **Guarded SDK auto-updater** — hourly checks for `claude-agent-sdk` test the candidate version in an isolated environment (`sdk_smoke.py`) before installing, and `UpdateGuard` rolls back automatically if the bot fails to stay healthy for 2 minutes.

### Conversation History & Local Trigger API
- **Persistent chat archive** — saves turns, triggers, and direct alerts to `data/conversation_log.jsonl` and `data/chat_history.md`, and installs the `chat-history` skill into `~/.claude/skills/chat-history/SKILL.md` on startup.
- **Localhost HTTP server (`127.0.0.1:9357`)** — accepts external prompts and `DIRECT:` notifications from cron/CI scripts plus `/tasks` endpoints for `claude-tg-mcp`, authenticated via `{CLAUDE_WORK_DIR}/data/api_token`.

---

## Architecture

```mermaid
flowchart LR
    TG["Telegram<br/>(DM / Forum Topics / Buttons)"] <--> BOT["bot.py + Mixins<br/>(messages, commands, callbacks, tasks)"]
    BOT <--> OUTBOX["outbox.py + conversation_log.py<br/>(48h retry queue & transcript)"]
    BOT <--> RUNNER["runner.py<br/>(persistent Agent SDK session per chat/topic)"]
    RUNNER <--> CLI["Claude Code CLI<br/>(tools, subagents, skills)"]
    CLI <--> MCP["mcp_server.py (claude-tg-mcp)<br/>(13 MCP tools)"]
    MCP <--> API["bot_api.py<br/>(127.0.0.1:9357 Task & Trigger API)"]
    CLI <--> PROXY["header_proxy.py<br/>(loopback x-routed-model tracker)"]
    PROXY <--> LLM["Anthropic API / Custom Gateway<br/>(ANTHROPIC_BASE_URL)"]
```

<details>
<summary><strong>Module Reference</strong></summary>

| Module | Responsibility |
|--------|----------------|
| `__main__.py`, `config.py` | CLI entrypoint (`--work-dir`, `--verbose`), env config, `.mcp.json` & skill auto-registration |
| `bot.py`, `bot_messages.py`, `bot_commands.py`, `bot_callbacks.py` | Telegram app lifecycle, debounced message handling, slash commands, inline button callbacks |
| `bot_turns.py`, `turn_streams.py`, `subagent_stream.py` | Streaming turns to Telegram, turn footers, headless streams, live subagent cards |
| `bot_tasks.py`, `bg_status.py`, `session.py` | Forum Topic parallel tasks, auto-task demotion, background task status card, session store |
| `bot_restart.py`, `bot_state.py`, `outbox.py`, `tg_send.py` | Restart resume, persisted UI prefs, durable 48h outbox, Bot API 10.3/10.4 delivery |
| `bot_api.py`, `api_token.py` | Localhost HTTP API for external triggers (`DIRECT:` / prompts) and `/tasks` |
| `runner.py`, `header_proxy.py` | Persistent Claude Agent SDK client per chat/topic, event queue, routed-model header proxy |
| `stream.py`, `message_chain.py`, `formatter.py` | Rate-limited draft/edit streamer, code-block-safe splitting, Markdown-to-Telegram formatting |
| `mcp_server.py`, `askq_ui.py` | `claude-tg-mcp` stdio server exposing 13 Telegram & Task MCP tools |
| `media.py`, `review.py`, `conversation_log.py` | Upload storage, Groq Whisper transcription, `/review` artifact workflow, JSONL/MD history |
| `bot_maintenance.py`, `updater.py`, `update_guard.py`, `sdk_smoke.py`, `self_update.py` | Isolated SDK trial & rollback guard, idle session reaping, git-backed `/update` |

</details>

---

## Quick Start

### Requirements
- **Python 3.11+**
- **[Claude Code CLI](https://docs.anthropic.com/en/docs/claude-code)** installed and authenticated (`ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, or `CLAUDE_CODE_OAUTH_TOKEN`)
- **Telegram Bot Token** from [@BotFather](https://t.me/BotFather)
- Optional: [`uv`](https://docs.astral.sh/uv/) (recommended for tool install & guarded SDK auto-updates) and `GROQ_API_KEY` (for voice transcription)

### Install & Run

Install the latest release from GitHub (recommended) or PyPI:

```bash
# Latest from GitHub main
uv tool install git+https://github.com/Yaroslavlazarenko/claude-tg

# Or from PyPI
uv tool install claude-tg
```

Configure environment variables (see [`.env.example`](.env.example)):

```bash
export TELEGRAM_BOT_TOKEN="123456789:your-bot-token-here"
export TELEGRAM_CHAT_ID="your-telegram-user-id"
claude-tg --work-dir /path/to/your/workspace
```

On first startup, `claude-tg` automatically registers `claude-tg-mcp` in `{CLAUDE_WORK_DIR}/.mcp.json` and installs the `chat-history` skill into `~/.claude/skills/chat-history/SKILL.md`.

### CLI Options

```text
claude-tg [--work-dir DIR] [-v | --verbose]
```

| Flag | Description |
|------|-------------|
| `--work-dir DIR` | Working directory for Claude Code (overrides `CLAUDE_WORK_DIR`, defaults to cwd) |
| `-v`, `--verbose` | Show tool results in expandable blockquotes (`CLAUDE_TG_VERBOSE=1`) |

### Running as a `systemd` Service

```ini
# /etc/systemd/system/claude-tg.service
[Unit]
Description=Claude TG
After=network-online.target

[Service]
Type=simple
EnvironmentFile=/path/to/.env
Environment=PATH=/home/ubuntu/.local/bin:/usr/local/bin:/usr/bin
ExecStart=/home/ubuntu/.local/bin/claude-tg --work-dir /path/to/workspace
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable --now claude-tg
```

> **Running as `root`?** Claude Code refuses `bypassPermissions` as root unless sandboxed; `claude-tg` sets `IS_SANDBOX=1` for its Claude subprocess automatically.

---

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `TELEGRAM_BOT_TOKEN` | *required* | Bot token from `@BotFather` |
| `TELEGRAM_CHAT_ID` | *required* | Primary allowed Telegram user ID or supergroup ID |
| `TELEGRAM_ALLOWED_CHAT_IDS` | — | Comma/space-separated extra allowed chat IDs (e.g. Topics supergroup) |
| `CLAUDE_WORK_DIR` | `cwd` | Working directory for Claude Code and `data/` state |
| `CLAUDE_TG_REPO_DIR` | auto | Local git checkout path used by `/update` |
| `CLAUDE_TG_MODEL` | — | Default model override (e.g. `claude-sonnet-5-6`) |
| `CLAUDE_TG_MAX_BUDGET` | — | Max budget per session in USD |
| `CLAUDE_TG_TRIGGER_PORT` | `9357` | Localhost port for triggers & Task API (`0` disables both) |
| `CLAUDE_TG_API_TOKEN` | auto | Bearer token for localhost HTTP API (auto-generated in `{CLAUDE_WORK_DIR}/data/api_token`) |
| `CLAUDE_TG_TURN_STATE_PATH` | auto | Live `turn.json` path (`/run/claude-tg/turn.json` if writable, else `{CLAUDE_WORK_DIR}/data/turn.json`) |
| `CLAUDE_TG_TOOL_MODE` | `compact` | Default `/tools` mode: `compact`, `full`, or `off` |
| `CLAUDE_TG_VERBOSE` | `0` | Show tool results in chat (`1`/`0`) |
| `CLAUDE_TG_RICH` | `1` | Enable Bot API 10.3 `sendRichMessage` GFM rendering (`1`/`0`) |
| `CLAUDE_TG_DRAFT` | `1` | Stream into native Bot API 10.4 drafts in private chats, requires `CLAUDE_TG_RICH=1` (`1`/`0`) |
| `CLAUDE_TG_UPDATE_INTERVAL` | `2.0` | Minimum interval between Telegram message edits while streaming (seconds) |
| `CLAUDE_TG_SESSION_TIMEOUT` | `86400` | Start a new Claude session after this much inactivity (seconds) |
| `CLAUDE_TG_IDLE_REAP_SECONDS` | `1800` | Stop an idle Claude subprocess after N seconds; next message resumes the session |
| `CLAUDE_TG_AUTO_TASK_SECONDS` | `90` | Offer to move long General turns to a background Task/Topic (`0` disables) |
| `CLAUDE_TG_AUTO_TASK_CONFIRM` | `1` | Ask with buttons before demoting; `0` demotes automatically |
| `CLAUDE_TG_TASK_EVENT_MAX_CHARS` | `24000` | Max task report characters sent to main chat; full reports saved in `data/task_reports/` |
| `CLAUDE_TG_CLAUDE_UPDATE_INTERVAL` | `3600` | Hourly check interval for `claude-agent-sdk` updates (`0` disables) |
| `CLAUDE_TG_CLAUDE_UPDATE_NOTIFY` | `1` | Notify chat on SDK updates, skipped versions, and rollbacks (`1`/`0`) |
| `GROQ_API_KEY` | — | Groq API key for Whisper voice message transcription |
| `LOG_LEVEL` | `INFO` | Python logging level (`DEBUG`, `INFO`, `WARNING`, etc.) |

---

## Commands & MCP Tools

### Telegram Bot Commands

| Command | Description |
|---------|-------------|
| `/clear` | Stop current session and start fresh |
| `/compact` | Compact conversation context |
| `/cancel` | Cancel the active turn |
| `/cost` | Show accumulated session cost |
| `/model [name]` | Show or switch the active model |
| `/effort [level]` | Set reasoning effort (`low`, `medium`, `high`, `xhigh`, `max`, `ultracode`) |
| `/tasks` | List active Forum Topic / background tasks and their status |
| `/tools [mode]` | Set tool output visibility (`compact`, `full`, `off`) or open inline selector |
| `/sa <question>` | Launch a parallel subagent without interrupting the active turn |
| `/review` | Start interactive artifact review (`/review_<slug>` for a single item) |
| `/restart` | Restart the bot gracefully and resume interrupted turns |
| `/update [check\|force]` | Check for updates or `git pull --ff-only`, reinstall, and restart |

Executable scripts placed in `{CLAUDE_WORK_DIR}/commands/` are also auto-registered as `/<name>` slash commands (supporting `PHOTO:<path>` stdout lines for image replies).

### Built-in MCP Tools (`claude-tg-mcp`)

| Tool | Purpose |
|------|---------|
| `send_telegram_message` | Proactive rich-Markdown push to Telegram (auto-chunks at 4000 chars) |
| `send_telegram_file` | Send voice notes, audio, or documents routed by file extension |
| `send_telegram_widget` | Send sandboxed Bot API 10.4 interactive HTML widgets (`sendWidget`) |
| `ask_user_with_buttons` | Ask single/multi-select inline keyboard questions with `Other` text fallback |
| `get_conversation_context` | Read recent chat history across user, assistant, trigger, and direct logs |
| `list_recent_uploads` | List recent Telegram uploads with timestamps and `file_id`s |
| `redownload_telegram_file` | Re-download an earlier Telegram upload by `file_id` |
| `create_task` | Create a parallel Forum Topic Task and start it immediately (`fork_from_main` supported) |
| `list_tasks` | List active Tasks with status, background items, and `thread_id` |
| `get_task_status` | Inspect live progress and recent events for a Task |
| `message_task` | Send follow-up instructions into a running or idle Task |
| `set_task_status` | Set `working`, `needs_input`, or `done` and wake the main chat |
| `close_task` | Stop a Task session and close or delete its Telegram topic |

---

## Local Trigger API

When `CLAUDE_TG_TRIGGER_PORT` is non-zero (default `9357`), cron jobs, monitoring scripts, and webhooks on localhost can inject prompts or send direct notifications:

```bash
cd /path/to/your/workspace
auth() { printf 'Authorization: Bearer %s' "$(cat data/api_token)"; }

# Send a prompt through Claude
auth | curl -H @- -d "Summarize today's git log" http://127.0.0.1:9357

# Send directly to Telegram (bypasses Claude; supports ===MSG=== splits)
auth | curl -H @- -d "DIRECT:Deploy complete" http://127.0.0.1:9357
```

---

## Security & Privacy

- **Full host permissions** — Claude runs with `bypassPermissions` as the OS user running `claude-tg`. Anyone in `TELEGRAM_CHAT_ID` or `TELEGRAM_ALLOWED_CHAT_IDS` can execute commands as that user; in groups, **every member** can trigger the bot.
- **Localhost-only API** — `bot_api.py` binds exclusively to `127.0.0.1` and requires the bearer token (`0600` file in `data/api_token`, or `CLAUDE_TG_API_TOKEN`); proxy env vars are ignored by `claude-tg-mcp` so tokens never leave localhost.
- **Unencrypted local state** — transcripts (`data/chat_history.md`, `data/conversation_log.jsonl`), outbox messages (`data/outbox.json`), and uploads (`claude-tg-uploads/`) live unencrypted in `CLAUDE_WORK_DIR`. Keep `CLAUDE_WORK_DIR` permissions private.

---

## Development

```bash
git clone https://github.com/Yaroslavlazarenko/claude-tg.git
cd claude-tg
uv sync
uv run pytest -q
```

[`tests/fake_anthropic.py`](tests/fake_anthropic.py) provides a scripted local Anthropic server so the full test suite exercises the real Claude Code CLI without an API key.

---

## License

[MIT](LICENSE) © 2026 Yaroslavlazarenko
