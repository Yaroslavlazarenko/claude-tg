"""Persistent conversation log — unified history of all messages in the TG chat.

Captures everything the user sees in Telegram: their messages, trigger prompts,
DIRECT alerts, and assistant responses. Persists structured JSONL to
`data/conversation_log.jsonl` and a readable Markdown transcript to
`data/chat_history.md` so Claude can search or grep full chat history anytime.
"""
import json
import re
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

    def log_user(self, text: str, files: list[dict] | None = None):
        """User message from Telegram. `files` is a list of {file_id, filename, kind, path}.

        File metadata is logged so that uploads can be re-downloaded via the
        Telegram bot API later (file paths are local and may be wiped).
        """
        entry: dict = {"role": "user", "text": text}
        if files:
            entry["files"] = files
        self._write(entry)

    def log_upload(self, meta: dict):
        """Persist a received file's metadata IMMEDIATELY on arrival, so its file_id is
        recoverable via list_recent_uploads even if the message is never flushed
        (e.g. download or processing failed). Deduped by file_id at read time."""
        if meta:
            self._write({"role": "upload", "files": [meta]})

    def log_assistant(self, text: str):
        """Feanor's response (final text shown in TG)."""
        if text.strip():
            self._write({"role": "assistant", "text": text})

    def log_trigger(self, text: str, source: str = "", trigger_id: str = ""):
        """Trigger prompt (heartbeat, worker, morning, evening, etc)."""
        entry = {"role": "trigger", "text": text}
        if source:
            entry["source"] = source
        if trigger_id:
            entry["trigger_id"] = trigger_id
        self._write(entry)

    def log_receipt(self, trigger_ids: list[str], ok: bool, reply: str):
        """Processing that consumed these triggers has ended (not shown in TG)."""
        self._write({"role": "receipt", "triggers": trigger_ids, "ok": ok, "reply": reply})

    def log_direct(self, text: str, source: str = ""):
        """DIRECT message (sent to TG without Claude processing)."""
        entry = {"role": "direct", "text": text}
        if source:
            entry["source"] = source
        self._write(entry)

    def log_review(self, text: str):
        """Review system message (sent to TG bypassing Claude)."""
        if text.strip():
            self._write({"role": "review", "text": text})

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
                continue  # служебные записи (file_id, итог хода), не для контекста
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

    def search(
        self,
        query: str,
        role: str | None = None,
        since: str | None = None,
        until: str | None = None,
        limit: int = 20,
        max_chars: int = 30000,
        use_regex: bool = False,
        context_turns: int = 0,
    ) -> str:
        """Search all logged visible messages by substring or regex."""
        if not self.path.exists():
            return "(no conversation history yet)"

        query_clean = (query or "").strip()
        if not query_clean:
            return "Error: query must not be empty"

        pattern: re.Pattern[str] | None = None
        if use_regex:
            try:
                pattern = re.compile(query_clean, re.IGNORECASE)
            except re.error as e:
                return f"Error: invalid regex '{query_clean}': {e}"

        visible: list[dict] = []
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if entry.get("role") in _VISIBLE_ROLES:
                        visible.append(entry)
        except OSError as e:
            return f"Error reading conversation log: {e}"

        if not visible:
            return "(no conversation history yet)"

        role_filter = role.strip().lower() if role else None
        q_lower = query_clean.lower()
        match_indices: list[int] = []

        for idx, entry in enumerate(visible):
            if role_filter and entry.get("role", "").lower() != role_filter:
                continue
            ts = entry.get("ts", "")
            date_part = ts[:10]
            if since and date_part and date_part < since[:10]:
                continue
            if until and date_part and date_part > until[:10]:
                continue

            haystack = entry.get("text", "")
            files = entry.get("files") or []
            if files:
                haystack += "\n" + " ".join(
                    f.get("filename", "") for f in files if f.get("filename")
                )

            matched = bool(pattern.search(haystack)) if pattern else (q_lower in haystack.lower())
            if matched:
                match_indices.append(idx)

        if not match_indices:
            return f"No matches found for '{query_clean}'."

        limit = max(1, limit)
        selected_matches = match_indices[-limit:]
        ctx = max(0, context_turns)

        include_indices: set[int] = set()
        for idx in selected_matches:
            start = max(0, idx - ctx)
            end = min(len(visible) - 1, idx + ctx)
            for j in range(start, end + 1):
                include_indices.add(j)

        sorted_indices = sorted(include_indices)
        match_set = set(selected_matches)
        formatted_blocks: list[str] = []
        prev_idx: int | None = None

        for idx in sorted_indices:
            if prev_idx is not None and idx > prev_idx + 1:
                formatted_blocks.append("---")
            prev_idx = idx
            e = visible[idx]
            ts = e.get("ts", "")
            dt_str = ts[:16].replace("T", " ") if len(ts) >= 16 else ts
            r = e.get("role", "?")
            prefix = _ROLE_PREFIX.get(r, "?")
            source = e.get("source", "")
            source_tag = f" [{source}]" if source else ""
            marker = " ★" if (ctx > 0 and idx in match_set) else ""
            files = e.get("files") or []
            files_tag = ""
            if files:
                names = ", ".join(f.get("filename") or f.get("kind") or "file" for f in files)
                files_tag = f" [files: {names}]"
            formatted_blocks.append(
                f"[{dt_str}] {prefix}{source_tag}{marker} {e.get('text', '')}{files_tag}"
            )

        # Keep most recent blocks within max_chars
        kept: list[str] = []
        total = 0
        for block in reversed(formatted_blocks):
            if block == "---":
                kept.append(block)
                continue
            if total + len(block) > max_chars and kept:
                break
            kept.append(block)
            total += len(block)

        kept.reverse()
        while kept and kept[0] == "---":
            kept.pop(0)

        header = (
            f"Found {len(match_indices)} match(es) for '{query_clean}' "
            f"(showing {len(selected_matches)}):"
        )
        return header + "\n\n" + "\n".join(kept)
