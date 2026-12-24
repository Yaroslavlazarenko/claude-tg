---
name: chat-history
description: Search or recall past Telegram chat messages, earlier decisions, file uploads, or old topics when the user asks what was discussed before ("remember", "what did we talk about", "we discussed this earlier", "we already did this", "search chat history"), in any language.
---

# Telegram Chat History Search

Every Telegram message (user, assistant, triggers, direct alerts, uploaded file names) is saved persistently on disk:

- **Readable Markdown transcript (best for `Grep` / `Read`):** `__WORK_DIR__/data/chat_history.md`
  Each message starts with a heading:
  `### [YYYY-MM-DD HH:MM:SS UTC] 👤 user` (or `🤖 assistant`, `📥 trigger`, `📢 direct`, `📋 review`)
- **Structured JSONL log (full machine-readable archive):** `__WORK_DIR__/data/conversation_log.jsonl`
  Each line is a JSON object with `ts`, `role`, `text`, optional `files` (`filename`, `kind`, `file_id`), and `source`.

## How to search past conversations

1. **Keyword / topic search (preferred):**
   Use **`Grep`** on `__WORK_DIR__/data/chat_history.md` with case-insensitive matching (`-i: true`) and context lines (`-C: 8` or `-A: 12` / `-B: 4`) to get the surrounding question and answer.
   - Example regexes: `boiler|Airfel`, `G5|diploma`, `\.docx|invoice`.

2. **Read a section or the end of the chat:**
   Use **`Read`** with `offset` and `limit` on `__WORK_DIR__/data/chat_history.md` around the line number returned by `Grep`.
   *(For only the very last ~30 turns, `mcp__claude-tg__get_conversation_context` is also available.)*

3. **Filter by date range, role, or file attachments:**
   Use **`Bash`** with `python3` over `__WORK_DIR__/data/conversation_log.jsonl` when you need exact filtering by `ts` (e.g. `2026-12-04`), `role`, or `files`.

4. **Do not claim you forgot without checking first:**
   Before saying you don't remember an earlier conversation, run `Grep` on `__WORK_DIR__/data/chat_history.md` first.
