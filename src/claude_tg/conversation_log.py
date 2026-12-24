"""Persistent conversation log — unified history of all messages in the TG chat.

Captures everything the user sees in Telegram: their messages, trigger prompts,
DIRECT alerts, and assistant responses. Persists structured JSONL to
`data/conversation_log.jsonl` and a readable Markdown transcript to
`data/chat_history.md` so Claude can search or grep full chat history anytime.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

_VISIBLE_ROLES = frozenset({"user", "assistant", "trigger", "direct", "review"})
_ROLE_PREFIX = {
    "user": "👤",
    "assistant": "🤖",
    "trigger": "📥",
    "direct": "📢",
    "review": "📋",
}


class ConversationLog:
    """Append-only JSONL + Markdown conversation log with reading & search support."""

    def __init__(self, work_dir: str, filename: str = "data/conversation_log.jsonl"):
        self.path = Path(work_dir) / filename
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.markdown_path = self.path.with_name("chat_history.md")

    def _format_markdown_entry(self, entry: dict) -> str:
        role = entry.get("role", "?")
        if role not in _VISIBLE_ROLES:
            return ""
        ts = entry.get("ts", "")
        ts_short = ts[:19].replace("T", " ") + " UTC" if len(ts) >= 19 else ts
        prefix = _ROLE_PREFIX.get(role, "•")
        source = entry.get("source", "")
        source_tag = f" [{source}]" if source else ""
        text = entry.get("text", "")
        files = entry.get("files") or []
        files_note = ""
        if files:
            names = ", ".join(f.get("filename") or f.get("kind") or "file" for f in files)
            files_note = f"\n[files: {names}]"
        return f"### [{ts_short}] {prefix} {role}{source_tag}\n{text}{files_note}\n\n"

    def _ensure_markdown_backfilled(self):
        if not self.markdown_path.exists() and self.path.exists():
            try:
                chunks = []
                with open(self.path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            entry = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        block = self._format_markdown_entry(entry)
                        if block:
                            chunks.append(block)
                if chunks:
                    with open(self.markdown_path, "w", encoding="utf-8") as mf:
                        mf.write("".join(chunks))
            except OSError:
                pass

    def _write(self, entry: dict):
        self._ensure_markdown_backfilled()
        entry["ts"] = datetime.now(timezone.utc).isoformat()
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        block = self._format_markdown_entry(entry)
        if block:
            try:
                with open(self.markdown_path, "a", encoding="utf-8") as mf:
                    mf.write(block)
            except OSError:
                pass

    def log_user(self, text: str, files: list[dict] | None = None, chat_id: int | None = None):
        """User message from Telegram. `files` is a list of {file_id, filename, kind, path}.

        File metadata is logged so that uploads can be re-downloaded via the
        Telegram bot API later (file paths are local and may be wiped).
        """
        entry: dict = {"role": "user", "text": text}
        if files:
            entry["files"] = files
        if chat_id is not None:
            entry["chat_id"] = chat_id
        self._write(entry)

    def log_upload(self, meta: dict, chat_id: int | None = None):
        """Persist a received file's metadata IMMEDIATELY on arrival, so its file_id is
        recoverable via list_recent_uploads even if the message is never flushed
        (e.g. download or processing failed). Deduped by file_id at read time."""
        if meta:
            entry: dict = {"role": "upload", "files": [meta]}
            if chat_id is not None:
                entry["chat_id"] = chat_id
            self._write(entry)

    def log_assistant(self, text: str, chat_id: int | None = None):
        """Feanor's response (final text shown in TG)."""
        if text.strip():
            entry: dict = {"role": "assistant", "text": text}
            if chat_id is not None:
                entry["chat_id"] = chat_id
            self._write(entry)

    def log_trigger(self, text: str, source: str = "", trigger_id: str = "", chat_id: int | None = None):
        """Trigger prompt (heartbeat, worker, morning, evening, etc)."""
        entry: dict = {"role": "trigger", "text": text}
        if source:
            entry["source"] = source
        if trigger_id:
            entry["trigger_id"] = trigger_id
        if chat_id is not None:
            entry["chat_id"] = chat_id
        self._write(entry)

    def log_receipt(self, trigger_ids: list[str], ok: bool, reply: str, chat_id: int | None = None):
        """Processing that consumed these triggers has ended (not shown in TG)."""
        entry: dict = {"role": "receipt", "triggers": trigger_ids, "ok": ok, "reply": reply}
        if chat_id is not None:
            entry["chat_id"] = chat_id
        self._write(entry)

    def log_direct(self, text: str, source: str = "", chat_id: int | None = None):
        """DIRECT message (sent to TG without Claude processing)."""
        entry: dict = {"role": "direct", "text": text}
        if source:
            entry["source"] = source
        if chat_id is not None:
            entry["chat_id"] = chat_id
        self._write(entry)

    def log_review(self, text: str, chat_id: int | None = None):
        """Review system message (sent to TG bypassing Claude)."""
        if text.strip():
            entry: dict = {"role": "review", "text": text}
            if chat_id is not None:
                entry["chat_id"] = chat_id
            self._write(entry)

    def get_recent(self, limit: int = 50, max_chars: int = 30000) -> list[dict]:
        """Read recent entries, respecting both count and size limits."""
        if not self.path.exists():
            return []

        # Read from the end efficiently
        lines = []
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                lines = f.readlines()
        except OSError:
            return []

        # Take last `limit` lines
        recent_lines = lines[-limit:]

        entries = []
        total_chars = 0
        for line in reversed(recent_lines):
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            text_len = len(entry.get("text", ""))
            if total_chars + text_len > max_chars and entries:
                break
            entries.append(entry)
            total_chars += text_len

        entries.reverse()
        return entries

    def format_context(self, limit: int = 30, max_chars: int = 100000) -> str:
        """Format recent messages as readable context for injection into prompts."""
        entries = self.get_recent(limit=limit, max_chars=max_chars)
        if not entries:
            return ""

        lines = []
        for e in entries:
            role = e.get("role", "?")
            if role in ("upload", "receipt"):
                continue  # service records (file_id, turn outcome), not for the context
            text = e.get("text", "")
            ts = e.get("ts", "")
            time_str = ""
            if ts:
                try:
                    dt = datetime.fromisoformat(ts)
                    time_str = dt.strftime("%H:%M")
                except ValueError:
                    pass

            prefix = _ROLE_PREFIX.get(role, "?")
            source = e.get("source", "")
            source_tag = f" [{source}]" if source else ""
            lines.append(f"[{time_str}] {prefix}{source_tag} {text}")

        return "\n".join(lines)
