"""Continue interrupted turns after a bot restart."""
import asyncio
import json
import logging
import time
import uuid

from telegram.ext import Application

from .message_context import normalize_thread_id
from .session import (
    _RESTART_RESUME_DELAY_SECONDS,
    _RESTART_RESUME_MAX_AGE_SECONDS,
    _RESTART_RESUME_MAX_ATTEMPTS,
    _ChatSession,
)

logger = logging.getLogger(__name__)


class RestartResumeMixin:
    """Continue interrupted turns after a bot restart."""

    @staticmethod
    def _extract_stream_message_info(stream) -> tuple[int | None, str]:
        """Return (message_id, rendered_text_preview) from a stream or _LazyStream."""
        if stream is None:
            return None, ""
        real = getattr(stream, "_real", stream)
        if real is None:
            return None, ""
        msg = getattr(real, "_current_msg", None) or getattr(real, "_first_msg", None)
        msg_id = getattr(msg, "message_id", None) if msg is not None else None
        if not isinstance(msg_id, int) or isinstance(msg_id, bool):
            msg_id = None
        preview = ""
        chain = getattr(real, "chain", None)
        if chain is not None and hasattr(chain, "render"):
            try:
                preview = str(chain.render() or "").strip()
            except Exception:
                preview = ""
        if not preview and msg is not None:
            preview = str(getattr(msg, "text", None) or "").strip()
        if len(preview) > 3500:
            preview = preview[-3500:]
        return msg_id, preview

    def _read_restart_resume_entries(self) -> list[dict]:
        if not self._restart_resume_path.is_file():
            return []
        try:
            data = json.loads(self._restart_resume_path.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning("Failed to read restart_resume state: %s", e)
            return []
        return data if isinstance(data, list) else []

    def _write_restart_resume_entries(self, entries: list[dict]) -> None:
        try:
            if not entries:
                self._restart_resume_path.unlink(missing_ok=True)
                return
            self._restart_resume_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._restart_resume_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self._restart_resume_path)
        except Exception as e:
            logger.warning("Failed to write restart_resume state: %s", e)

    def _build_restart_resume_entry(
        self,
        chat: _ChatSession,
        *,
        last_tool_summary: str = "",
        msg_cleaned: bool = False,
        existing: dict | None = None,
    ) -> dict:
        msg_id, msg_text = self._extract_stream_message_info(chat.stream)
        if msg_id is None and existing:
            msg_id = existing.get("stream_message_id")
        if not msg_text and existing:
            msg_text = str(existing.get("msg_text") or "")
        activity = (last_tool_summary or chat.current_activity or "").strip()
        if not activity and existing:
            activity = str(existing.get("last_tool_summary") or existing.get("current_activity") or "")
        return {
            "chat_id": chat.chat_id,
            "thread_id": chat.thread_id,
            "stream_message_id": msg_id,
            "msg_text": msg_text[:3500],
            "last_tool_summary": activity[:200],
            "current_activity": (chat.current_activity or activity)[:200],
            "last_prompt": (chat.last_prompt or "")[:500],
            "ts": time.time(),
            "resume_attempts": int(chat.resume_attempts or 0),
            "msg_cleaned": bool(msg_cleaned),
        }

    def _upsert_restart_resume_entry(
        self,
        chat: _ChatSession,
        *,
        last_tool_summary: str = "",
        msg_cleaned: bool | None = None,
    ) -> dict:
        entries = self._read_restart_resume_entries()
        key = (int(chat.chat_id), normalize_thread_id(chat.thread_id))
        existing = None
        remaining: list[dict] = []
        for item in entries:
            try:
                item_key = (int(item["chat_id"]), normalize_thread_id(item.get("thread_id")))
            except Exception:
                continue
            if item_key == key:
                existing = item
            else:
                remaining.append(item)
        cleaned = bool(existing.get("msg_cleaned", False)) if (msg_cleaned is None and existing) else bool(msg_cleaned)
        entry = self._build_restart_resume_entry(
            chat,
            last_tool_summary=last_tool_summary,
            msg_cleaned=cleaned,
            existing=existing,
        )
        remaining.append(entry)
        self._write_restart_resume_entries(remaining)
        return entry

    def _remove_restart_resume_entry(self, chat: _ChatSession) -> None:
        if not self._restart_resume_path.is_file():
            return
        entries = self._read_restart_resume_entries()
        key = (int(chat.chat_id), normalize_thread_id(chat.thread_id))
        remaining: list[dict] = []
        changed = False
        for item in entries:
            try:
                item_key = (int(item["chat_id"]), normalize_thread_id(item.get("thread_id")))
            except Exception:
                changed = True
                continue
            if item_key == key:
                changed = True
            else:
                remaining.append(item)
        if changed:
            self._write_restart_resume_entries(remaining)

    async def _clear_cancel_and_mark_message(
        self,
        bot,
        chat_id: int,
        message_id: int,
        note: str,
        *,
        base_text: str = "",
        timeout: float = 3.0,
    ) -> bool:
        """Remove Cancel inline keyboard and append a short restart note."""
        if not bot or not message_id:
            return False
        text_body = (base_text or "").strip()
        if text_body:
            if note in text_body:
                composed = text_body[:4000]
            else:
                composed = f"{text_body[:3800].rstrip()}\n\n{note}"
        else:
            composed = note
        if hasattr(bot, "edit_message_text"):
            try:
                await asyncio.wait_for(
                    bot.edit_message_text(
                        chat_id=chat_id,
                        message_id=message_id,
                        text=composed,
                        reply_markup=None,
                    ),
                    timeout=timeout,
                )
                return True
            except Exception as e:
                logger.debug("edit_message_text failed for restart cleanup (%s/%s): %s", chat_id, message_id, e)
        if hasattr(bot, "edit_message_reply_markup"):
            try:
                await asyncio.wait_for(
                    bot.edit_message_reply_markup(
                        chat_id=chat_id,
                        message_id=message_id,
                        reply_markup=None,
                    ),
                    timeout=timeout,
                )
                return True
            except Exception as e:
                logger.debug("edit_message_reply_markup failed for restart cleanup (%s/%s): %s", chat_id, message_id, e)
        return False

    async def _save_and_mark_restarting_sessions(self, *, bot=None, edit_messages: bool = True) -> list[dict]:
        """Persist all active processing sessions and strip their Cancel buttons."""
        self._shutting_down = True
        active = [c for c in self._all_sessions() if c.runner.is_processing]
        if not active:
            return []
        tg_bot = bot or (self._app.bot if self._app else None)
        note = "♻️ Bot is restarting, I will continue after startup..."
        saved: list[dict] = []
        for chat in active:
            entry = self._upsert_restart_resume_entry(chat)
            if edit_messages and tg_bot and entry.get("stream_message_id") and not entry.get("msg_cleaned"):
                cleaned = await self._clear_cancel_and_mark_message(
                    tg_bot,
                    chat.chat_id,
                    int(entry["stream_message_id"]),
                    note,
                    base_text=str(entry.get("msg_text") or ""),
                    timeout=3.0,
                )
                if cleaned:
                    entry = self._upsert_restart_resume_entry(chat, msg_cleaned=True)
            saved.append(entry)
        return saved

    def _format_restart_resume_trigger(self, entry: dict) -> str:
        activity = str(entry.get("last_tool_summary") or entry.get("current_activity") or "").strip()
        last_prompt = str(entry.get("last_prompt") or "").strip()
        parts = [
            "[RESTART RESUME] The bot was restarted while your previous turn was running."
        ]
        if activity:
            parts.append(f"Last action before the restart: {activity}")
        if last_prompt:
            parts.append(f"Previous request (beginning): {last_prompt[:300]}")
        parts.append(
            "Instructions: check the result of the last action (for example, that the service came up or that "
            "commands/tests finished), then briefly report to the user or continue the interrupted task. "
            "Reply in the language of the conversation. Do NOT run `systemctl restart` or restart the bot again!"
        )
        return "\n\n".join(parts)

    async def _handle_restart_resume_on_init(self, app: Application) -> set[tuple[int, int | None]]:
        """Read and immediately clear restart_resume.json, clean UI, and schedule resumes."""
        raw_entries = self._read_restart_resume_entries()
        # Immediately remove the state file so a crash during startup cannot loop.
        self._restart_resume_path.unlink(missing_ok=True)
        if not raw_entries:
            return set()

        now = time.time()
        to_resume: list[tuple[_ChatSession, dict]] = []
        seen: set[tuple[int, int | None]] = set()
        for entry in raw_entries:
            if not isinstance(entry, dict):
                continue
            try:
                cid = int(entry["chat_id"])
                tid = normalize_thread_id(entry.get("thread_id"))
                ts = float(entry.get("ts") or 0.0)
                attempts = int(entry.get("resume_attempts") or 0)
            except Exception:
                logger.warning("Skipping invalid restart_resume entry: %r", entry)
                continue
            if (cid, tid) in seen:
                continue
            seen.add((cid, tid))
            if ts <= 0 or (now - ts) > _RESTART_RESUME_MAX_AGE_SECONDS:
                logger.info(
                    "Ignoring stale restart_resume entry for chat=%s thread=%s (age=%.0fs)",
                    cid, tid, max(0.0, now - ts),
                )
                continue
            if attempts >= _RESTART_RESUME_MAX_ATTEMPTS:
                logger.warning(
                    "Ignoring restart_resume entry for chat=%s thread=%s (resume_attempts=%d >= %d)",
                    cid, tid, attempts, _RESTART_RESUME_MAX_ATTEMPTS,
                )
                continue

            chat = self._get_chat(cid, thread_id=tid)
            msg_id = entry.get("stream_message_id")
            if isinstance(msg_id, int) and not isinstance(msg_id, bool) and not entry.get("msg_cleaned"):
                activity = str(entry.get("last_tool_summary") or entry.get("current_activity") or "").strip()
                base_text = str(entry.get("msg_text") or "").strip() or (f"🔧 {activity}" if activity else "")
                await self._clear_cancel_and_mark_message(
                    app.bot,
                    cid,
                    msg_id,
                    "♻️ Interrupted by a restart",
                    base_text=base_text,
                    timeout=3.0,
                )

            if chat.runner.session_id:
                chat.resume_attempts = attempts + 1
                to_resume.append((chat, entry))
            else:
                logger.info(
                    "Skipping auto-resume for chat=%s thread=%s (no saved session_id)",
                    cid, tid,
                )

        if not to_resume:
            return set()

        async def _wake_all():
            if _RESTART_RESUME_DELAY_SECONDS > 0:
                await asyncio.sleep(_RESTART_RESUME_DELAY_SECONDS)
            ctx = type("_Ctx", (), {"bot": app.bot})()
            for chat, entry in to_resume:
                trigger_text = self._format_restart_resume_trigger(entry)
                trigger_id = uuid.uuid4().hex[:12]
                self.conversation_log.log_trigger(
                    trigger_text,
                    source="restart_resume",
                    trigger_id=trigger_id,
                    chat_id=chat.chat_id,
                )
                chat.buffer.append(trigger_text)
                chat.buffer_triggers.append(trigger_id)
                await self._schedule_debounce(ctx, chat)

        self._restart_resume_task = asyncio.create_task(_wake_all())
        return {(c.chat_id, c.thread_id) for c, _ in to_resume}
