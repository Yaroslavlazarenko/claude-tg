# claude-tg

**Full Claude Code — in Telegram.** Not a chatbot wrapper. The real agentic CLI with tools, MCP servers, and file access, streamed to your phone with live token updates.

```
pip install claude-tg
```

## Why this exists

Every Telegram bridge for Claude spawns a **new process per message** and scrapes stdout. That means cold starts, no context between turns, and no way to interact while Claude is thinking.

claude-tg keeps a **single persistent Claude Code process** alive using the official `--input-format stream-json` protocol. The same streaming interface the terminal uses internally.

**What this gives you:**
- **Zero startup delay** — process is already running, first token appears instantly
- **Mid-turn messages** — send something while Claude is working, it arrives in-context (not queued)
- **Every tool works** — Bash, file I/O, MCP servers, web search — exactly like terminal
- **Real streaming** — token-by-token updates to Telegram, not periodic polling

~1,500 lines of Python. No framework, no database, no Docker.

## Quick start

```bash
export TELEGRAM_BOT_TOKEN="..."    # from @BotFather
export TELEGRAM_CHAT_ID="..."      # your Telegram user ID
claude-tg
```

On first run, the built-in MCP server for file sending is auto-registered.

## How it works

```
Telegram ←→ bot.py (python-telegram-bot)
                ↕
            runner.py (persistent subprocess)
                ↕ stdin/stdout (NDJSON stream-json)
            Claude Code CLI
                ↕
            MCP servers, tools, files
```

`runner.py` manages a single long-lived Claude process. Messages go to stdin as NDJSON. Events stream from stdout line by line. When a turn completes, the process stays alive for the next one.

A background reader continuously drains stdout into an asyncio queue, preventing pipe buffer deadlocks during mid-turn injection.

`stream.py` handles the Telegram side — buffering tokens, splitting long outputs into message chains at ~3800 chars, rate-limiting edits to stay within API limits.

`bot.py` ties it together: debouncing rapid messages, injecting mid-turn, handling media and voice.

## Features

### Streaming & persistence
- Token-level streaming with automatic message chaining (long responses split across messages)
- Persistent process across all conversation turns
- Session resume on reconnect
- Auto-reset after configurable inactivity timeout

### Mid-turn interaction
- Send messages while Claude is working — they're injected via stdin into the running conversation
- Messages are debounced (0.5s) so rapid typing merges into one
- Cancel button on every response

### Media
- **Photos & documents** → saved locally, passed to Claude as file references
- **Voice messages** → transcribed via Groq Whisper (free), then sent as text
- **Files from Claude** → sent back to Telegram via built-in MCP server. Routed by extension: `.ogg/.opus` → voice message; `.mp3/.m4a/.aac/.flac/.wav` → audio; anything else → document.

### Tappable buttons (`ask_user_with_buttons`)
The built-in MCP server exposes `ask_user_with_buttons(question, options, multi_select=False, timeout=120)` which renders an `InlineKeyboardMarkup` in Telegram. The standard `AskUserQuestion` tool from the Claude Code SDK uses a terminal-only UI and shows no buttons in Telegram — use `ask_user_with_buttons` instead.

To make this routing automatic, register the bundled `PreToolUse` hook in your `~/.claude/settings.json`:

```json
{
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "AskUserQuestion",
        "hooks": [
          {"type": "command", "command": "/path/to/claude-tg/scripts/hooks/redirect_ask_to_tg_buttons.py"}
        ]
      }
    ]
  }
}
```

The hook detects whether Claude is running inside the `claude-tg.service` cgroup. In Telegram sessions it blocks `AskUserQuestion` and tells the model to call `ask_user_with_buttons` instead; in plain terminal sessions it does nothing.

### External automation (triggers)
Enabled by default on port `9357` (set `CLAUDE_TG_TRIGGER_PORT=0` to disable):
```bash
export CLAUDE_TG_TRIGGER_PORT=9357
```

```bash
# Prompt goes through Claude
curl -d "Summarize today's git log" localhost:9357

# Bypass Claude, send directly to Telegram
curl -d "DIRECT:Deploy complete ✅" localhost:9357
```

Prompts queue if Claude is busy. Localhost only — no auth needed, no exposure.

Use this for cron jobs, monitoring scripts, heartbeats, CI/CD notifications.

### Forum Topics / Parallel Tasks (Claude Duet-style)
Add the bot to a Telegram **supergroup with Topics enabled** and grant it the **`can_manage_topics`** admin permission (so it can create, rename, and close topics).

Configure your IDs in `.env`:
```bash
TELEGRAM_CHAT_ID=<your-user-id-or-supergroup-id>
TELEGRAM_ALLOWED_CHAT_IDS=-1001234567890
CLAUDE_TG_TRIGGER_PORT=9357
```

Each Forum Topic gets its own isolated Claude Code session (`data/sessions/<chat_id>_<thread_id>.json`), while the General topic stays responsive for quick questions and orchestration. The built-in MCP server exposes:
- `create_task(title, prompt, work_dir="")` — create a topic and immediately start a parallel session
- `list_tasks()` — list active tasks with status and activity
- `get_task_status(thread_id)` — inspect recent events and progress
- `message_task(thread_id, message)` — send a follow-up instruction to a running or idle task
- `set_task_status(status, summary="", thread_id=0)` — update status (`working`, `needs_input`, `done`) and wake the main chat
- `close_task(thread_id)` — stop the session and archive the topic

Topic titles automatically reflect status prefixes (`🔄` working, `⏳` needs input, `✅` done). Manually closing or reopening a topic in Telegram syncs back to `data/tasks.json`; replying inside a closed topic automatically reopens it to `working`.

> **Tip:** `CLAUDE_TG_TRIGGER_PORT` powers the localhost Task API used by the MCP tools. It defaults to `9357`; set it to `0` to disable both triggers and the Task API.

### Conversation log & skill
All messages (user, assistant, triggers, direct, review) are persisted to `data/conversation_log.jsonl` and mirrored to a human-readable transcript `data/chat_history.md`. On startup, `claude-tg` installs the `chat-history` skill into `~/.claude/skills/chat-history/SKILL.md` so Claude knows to search `data/chat_history.md` with `Grep`/`Read` whenever you ask to recall earlier conversations. The built-in MCP tool `get_conversation_context` also exposes the latest turns.

### Commands
| Command | Description |
|---------|-------------|
| `/clear` | Reset session |
| `/compact` | Compact conversation context |
| `/cancel` | Stop current task |
| `/cost` | Show session spend |
| `/model <name>` | Switch model on the fly |
| `/effort <level>` | Set reasoning effort (`low`/`medium`/`high`/`xhigh`/`max`/`ultracode`) |
| `/tasks` | List active Forum Topic tasks |
| `/sa <question>` | Launch a parallel subagent without interrupting the current turn |
| `/review` | Interactive Tinder-style artifact review (`/review_<slug>` for a single item) |
| `/restart` | In-place process restart (stops all active chat & topic sessions) |

## Running as a service (VPS)

```bash
uv tool install claude-tg
```

```ini
# /etc/systemd/system/claude-tg.service
[Unit]
Description=Claude TG
After=network-online.target

[Service]
Type=simple
EnvironmentFile=/path/to/.env
Environment=PATH=%h/.local/bin:/usr/local/bin:/usr/bin
ExecStart=%h/.local/bin/claude-tg --work-dir /path/to/workspace
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

(In a system unit rather than a user unit, replace `%h` with your home directory, e.g. `/home/ubuntu`.)

```bash
systemctl enable --now claude-tg
```

> **Running as root?** Claude Code blocks `--dangerously-skip-permissions` for root. claude-tg detects this and switches to `--allowedTools` with auto-discovered MCP servers from `~/.claude.json` and `.mcp.json`.

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `TELEGRAM_BOT_TOKEN` | *required* | Bot token from @BotFather |
| `TELEGRAM_CHAT_ID` | *required* | Your Telegram user ID or supergroup ID |
| `TELEGRAM_ALLOWED_CHAT_IDS` | — | Comma-separated additional allowed chat IDs (e.g. supergroup with Topics) |
| `CLAUDE_WORK_DIR` | cwd | Working directory for Claude |
| `CLAUDE_TG_MODEL` | — | Override Claude model |
| `CLAUDE_TG_MAX_BUDGET` | — | Max budget in USD |
| `CLAUDE_TG_TRIGGER_PORT` | `9357` | Localhost port for triggers & Task API (`0` disables) |
| `CLAUDE_TG_TURN_STATE_PATH` | auto | Path to live `turn.json` (uses `/run/claude-tg/turn.json` if writable, else `{CLAUDE_WORK_DIR}/data/turn.json`) |
| `CLAUDE_TG_VERBOSE` | `0` | Show tool results in chat |
| `CLAUDE_TG_SESSION_TIMEOUT` | `3600` | Auto-reset after inactivity (sec) |
| `CLAUDE_TG_UPDATE_INTERVAL` | `2.0` | Telegram edit interval (sec) |
| `CLAUDE_TG_CLAUDE_UPDATE_INTERVAL` | `3600` | Auto-update check interval for `claude-agent-sdk` (sec, `0` disables) |
| `CLAUDE_TG_CLAUDE_UPDATE_NOTIFY` | `1` | Send Telegram notice when `claude-agent-sdk` updates (`1`/`0`) |
| `CLAUDE_TG_RICH` | `1` | Native Bot API 10.3 rich message rendering (`1`/`0`) |
| `GROQ_API_KEY` | — | Groq key for voice transcription |

## Requirements

- Python 3.11+
- [Claude Code CLI](https://docs.anthropic.com/en/docs/claude-code) installed and authenticated
- Telegram bot from [@BotFather](https://t.me/BotFather)

## License

MIT
