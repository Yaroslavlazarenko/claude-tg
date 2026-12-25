# claude-tg

**Full Claude Code — in Telegram.** Not a chatbot wrapper. The real agentic CLI with tools, MCP servers, and file access, streamed to your phone with live token updates.

```
pip install claude-tg
```

## Why this exists

Every Telegram bridge for Claude spawns a **new process per message** and scrapes stdout. That means cold starts, no context between turns, and no way to interact while Claude is thinking.

claude-tg keeps **one persistent Claude Code process per chat or task**, driven by the official [Claude Agent SDK](https://github.com/anthropics/claude-agent-sdk-python).

**What this gives you:**
- **No startup delay** — the process is already running when your message arrives
- **Mid-turn messages** — send something while Claude is working, it arrives in-context (not queued)
- **Every tool works** — Bash, file I/O, MCP servers, web search — exactly like terminal
- **Real streaming** — the answer grows in the chat, with the running command and the model that is working right now

Plain Python. No framework, no database, no Docker.

## Quick start

```bash
export TELEGRAM_BOT_TOKEN="..."    # from @BotFather
export TELEGRAM_CHAT_ID="..."      # your Telegram user ID
claude-tg
```

On first run, the built-in MCP server for file sending is auto-registered.

## How it works

```
Telegram ←→ bot.py + bot_*.py   handlers, turns, tasks, local API
                ↕
            runner.py            one Claude Agent SDK client per chat or task
                ↕
            Claude Code CLI  ←→  MCP servers, tools, files
                ↕
            header_proxy.py      loopback proxy, sees which model really answered
                ↕
            Anthropic API or your own gateway (ANTHROPIC_BASE_URL)
```

| Module | Job |
|--------|-----|
| `bot.py` | App setup, session lookup, startup and shutdown |
| `bot_messages.py`, `bot_commands.py`, `bot_callbacks.py` | Incoming messages, slash commands, buttons |
| `bot_turns.py` | Runs a turn and feeds its events to Telegram, including turns Claude starts itself |
| `bot_tasks.py`, `bg_status.py` | Parallel tasks and their status message |
| `bot_restart.py`, `bot_state.py` | Continue interrupted turns, saved preferences |
| `bot_api.py`, `api_token.py` | Local HTTP API for triggers and tasks |
| `bot_maintenance.py`, `updater.py`, `update_guard.py`, `sdk_smoke.py` | SDK updates with a test run and rollback, idle session cleanup |
| `runner.py`, `header_proxy.py` | Claude session, event parsing, model tracking |
| `stream.py`, `message_chain.py`, `formatter.py` | Live message, its layout, Markdown to Telegram |
| `tg_send.py`, `outbox.py` | Delivery with retries, answers waiting for Telegram |
| `mcp_server.py` | MCP tools for Claude: files, messages, buttons, tasks |

A background reader puts every SDK event into a queue, so output is never lost between turns, and messages sent while Claude is working go into the running turn.

## Features

### Streaming & persistence
- The answer grows in place. The last line shows who is working and on what: `gemini-pro · ▶️ Bash: pytest -q · 45s · 12 tools`
- The footer sums up the turn. If a gateway switched models on the way, it lists all of them: `⏱ 2m 10s · 4 turns · 20 tools · ctx 12% · gemini-pro ×9 → gemini-flash ×3`
- `/tools` chooses how much you see of tool calls: `compact` (status line only), `full` (a list of every call), `off`
- Long answers are split into several messages, without breaking code blocks
- One session across all turns, resumed after a restart; an interrupted turn continues by itself
- A new session starts after 24 hours without messages (`CLAUDE_TG_SESSION_TIMEOUT`), and the bot says so

### Delivery
Telegram limits and network failures do not lose answers. A finished answer is saved in `data/outbox.json` first and removed once Telegram has it. The bot waits out rate limits and keeps trying for up to 48 hours, also after a restart and in the right order. In rare cases a message can arrive twice. Answers for a deleted topic go to the main chat with a note. A turn never stops because Telegram is down.

### Mid-turn interaction
- Send messages while Claude is working — they're injected via stdin into the running conversation
- Messages are debounced (0.5s) so rapid typing merges into one
- Edit a message you already sent (one of the last 50), and Claude gets the corrected text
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
A local HTTP server on `127.0.0.1:9357` accepts prompts from cron jobs, monitoring scripts and CI (`CLAUDE_TG_TRIGGER_PORT=0` turns it off). Every request needs the token that the bot creates on first start in `<work dir>/data/api_token`:

```bash
cd ~   # the bot's work dir
auth() { printf 'Authorization: Bearer %s' "$(cat data/api_token)"; }

# Prompt goes through Claude
auth | curl -H @- -d "Summarize today's git log" localhost:9357

# Bypass Claude, send directly to Telegram
auth | curl -H @- -d "DIRECT:Deploy complete ✅" localhost:9357
```

`-H @-` keeps the token out of the process list, where other users could read it. The header `X-Claude-TG-Token: <token>` works too.

Prompts queue if Claude is busy. Requests without the token get a 401. The token file is readable only by the bot's user: a prompt sent here runs with all of Claude's permissions, so treat the token like a password. To change it, delete the file and restart the bot, or set your own in `CLAUDE_TG_API_TOKEN`.

### Forum Topics / Parallel Tasks (Claude Duet-style)
Add the bot to a Telegram **supergroup with Topics enabled** and grant it the **`can_manage_topics`** admin permission (so it can create, rename, and close topics).

Configure your IDs in `.env`:
```bash
TELEGRAM_CHAT_ID=<your-user-id-or-supergroup-id>
TELEGRAM_ALLOWED_CHAT_IDS=-1001234567890
CLAUDE_TG_TRIGGER_PORT=9357
```

Without topics, tasks run in the background: one pinned status message shows what each of them is doing (`running: npm test`, `waiting for 2 subagents`) with a stop button, and the main chat gets the result.

Each Forum Topic gets its own isolated Claude Code session (`data/sessions/<chat_id>_<thread_id>.json`), while the General topic stays responsive for quick questions and orchestration. The built-in MCP server exposes:
- `create_task(title, prompt, work_dir="")` — create a topic and immediately start a parallel session
- `list_tasks()` — list active tasks with status and activity
- `get_task_status(thread_id)` — inspect recent events and progress
- `message_task(thread_id, message)` — send a follow-up instruction to a running or idle task
- `set_task_status(status, summary="", thread_id=0)` — update status (`working`, `needs_input`, `done`) and wake the main chat
- `close_task(thread_id)` — stop the session and close or delete the topic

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
| `/tasks` | List active tasks and what they are doing |
| `/tools <mode>` | Show tool calls as `compact`, `full` or `off` |
| `/sa <question>` | Launch a parallel subagent without interrupting the current turn |
| `/review` | Interactive Tinder-style artifact review (`/review_<slug>` for a single item) |
| `/restart` | Restart the bot; running turns continue afterwards |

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

> **Running as root?** Claude Code refuses to skip permission checks for root unless it runs in a sandbox. claude-tg sets `IS_SANDBOX=1` for its Claude process.

### Security
Claude runs without permission prompts (`bypassPermissions`) as the user that runs the bot. Whoever can write to the bot can do everything that user can.
- Only the chats in `TELEGRAM_CHAT_ID` and `TELEGRAM_ALLOWED_CHAT_IDS` are served. In a group, that means **every member**: allow only groups where you trust everyone.
- The local API needs its token (see above).
- Chat logs, uploads and answers waiting for delivery are stored unencrypted in the work dir. Uploads are deleted with their session (`/clear` or the inactivity limit).

### SDK updates
Every hour the bot looks for a new `claude-agent-sdk`, which includes the Claude Code CLI.

1. The new version is tried in a separate environment: imports, the CLI, and one short turn with your model. If the turn fails with the current version too, the check is repeated later. If only the new version fails, it is skipped.
2. Exactly the tested packages are installed, once the bot is idle.
3. After two minutes of normal running the update is confirmed. If the bot cannot start before that, the previous packages are restored automatically.

The bot tells you about updates, skipped versions and rollbacks. The state is in `data/sdk_update.json`. This needs `uv` and an API key or token in the environment (`ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN` or `CLAUDE_CODE_OAUTH_TOKEN`).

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
| `CLAUDE_TG_API_TOKEN` | auto | Token for that port; by default created in `{CLAUDE_WORK_DIR}/data/api_token` |
| `CLAUDE_TG_TURN_STATE_PATH` | auto | Path to live `turn.json` (uses `/run/claude-tg/turn.json` if writable, else `{CLAUDE_WORK_DIR}/data/turn.json`) |
| `CLAUDE_TG_TOOL_MODE` | `compact` | Default for `/tools`: `compact`, `full` or `off` |
| `CLAUDE_TG_VERBOSE` | `0` | Show tool results in chat |
| `CLAUDE_TG_SESSION_TIMEOUT` | `86400` | Start a new session after this much inactivity (sec) |
| `CLAUDE_TG_IDLE_REAP_SECONDS` | `1800` | Stop an idle Claude process after this time; the session resumes with the next message (sec) |
| `CLAUDE_TG_UPDATE_INTERVAL` | `2.0` | Telegram edit interval (sec) |
| `CLAUDE_TG_CLAUDE_UPDATE_INTERVAL` | `3600` | Auto-update check interval for `claude-agent-sdk` (sec, `0` disables) |
| `CLAUDE_TG_CLAUDE_UPDATE_NOTIFY` | `1` | Tell the chat about SDK updates, skipped versions and rollbacks (`1`/`0`) |
| `CLAUDE_TG_TASK_EVENT_MAX_CHARS` | `24000` | Longest task report passed to the main chat; the full text is saved in `data/task_reports/` |
| `CLAUDE_TG_AUTO_TASK_SECONDS` | `90` | Move a long-running General turn to a background Task and spawn a fresh General copy (`0` disables) |
| `CLAUDE_TG_RICH` | `1` | Native Bot API 10.3 rich message rendering (`1`/`0`) |
| `CLAUDE_TG_DRAFT` | `1` | Stream into a native draft in private chats, needs `CLAUDE_TG_RICH` (`1`/`0`) |
| `GROQ_API_KEY` | — | Groq key for voice transcription |

## Requirements

- Python 3.11+
- [Claude Code CLI](https://docs.anthropic.com/en/docs/claude-code) installed and authenticated
- Telegram bot from [@BotFather](https://t.me/BotFather)

## Development

```bash
uv sync
uv run pytest -q
```

`tests/fake_anthropic.py` is a small scripted model server. It lets tests run the real Claude Code CLI without an API key.

## License

MIT
