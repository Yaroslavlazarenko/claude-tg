"""Stop the bot in good order and continue interrupted turns after the restart."""
import asyncio
import json
import logging
import time
import uuid
from collections.abc import Iterable

from telegram.ext import Application

from .formatter import strip_markup
from .message_context import normalize_thread_id
from .session import (
    _RESTART_RESUME_DELAY_SECONDS,
    _RESTART_RESUME_MAX_AGE_SECONDS,
    _RESTART_RESUME_MAX_ATTEMPTS,
    _ChatSession,
)

logger = logging.getLogger(__name__)

_RESTART_NOTE = "♻️ Bot is restarting, I will continue after startup..."
_STOP_SECONDS = 5.0  # for all sessions together; systemd kills the service after 30
_CANCEL_SECONDS = 1.0


async def _end_tasks(tasks: Iterable[asyncio.Task], grace: float = 0.0) -> None:
    """Give tasks `grace` seconds to end by themselves, then cancel them. Never waits much longer."""
    pending = {t for t in tasks if t is not asyncio.current_task()}
    for seconds in (grace, _CANCEL_SECONDS, _CANCEL_SECONDS):
        if not pending:
            return
        done, pending = await asyncio.wait(pending, timeout=seconds)
        for task in done:
            if not task.cancelled() and task.exception():
                logger.debug("Task %s failed: %r", task.get_name(), task.exception())
        # Again in the next round: after the first cancel the SDK still lets Claude exit by itself
        for task in pending:
            task.cancel()
    if pending:
        logger.warning("Tasks still running: %s", ", ".join(t.get_name() for t in pending))


class RestartResumeMixin:
    """Stop the bot in good order and continue interrupted turns after the restart."""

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
                # The restart note is sent as plain text, where markup would be shown as it is
                preview = strip_markup(str(chain.render() or "")).strip()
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
        if msg_id is None and existing and chat.stream is None:
            # Not while there is a stream: between two parts of an answer it has no live message,
            # and the known one is a finished part, which the restart note must not replace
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
        saved = [self._upsert_restart_resume_entry(c) for c in active]
        if edit_messages:
            saved = await asyncio.gather(*(self._mark_restarting(c, e, bot) for c, e in zip(active, saved)))
        return list(saved)

    async def _mark_restarting(self, chat: _ChatSession, entry: dict, bot=None) -> dict:
        """Put the restart note into the message of a running turn, in place of its Cancel button."""
        tg_bot = bot or (self._app.bot if self._app else None)
        if tg_bot and entry.get("stream_message_id") and not entry.get("msg_cleaned"):
            cleaned = await self._clear_cancel_and_mark_message(
                tg_bot,
                chat.chat_id,
                int(entry["stream_message_id"]),
                _RESTART_NOTE,
                base_text=str(entry.get("msg_text") or ""),
                timeout=3.0,
            )
            if cleaned:
                entry = self._upsert_restart_resume_entry(chat, msg_cleaned=True)
        return entry

    async def _end_sessions(self, *, bot=None) -> None:
        """Save the running turns for the next start and stop Claude everywhere, in bounded time.

        A Claude process that still runs would keep the bot process from exiting.
        """
        self._stop_trigger_server()  # it would accept prompts that nobody runs any more
        sessions = self._all_sessions()
        active = [c for c in sessions if c.runner.is_processing]
        alive = [c for c in sessions if c.runner.process_alive]
        streaming = [c for c in active if c in alive and c.stream is not None]
        entries = await self._save_and_mark_restarting_sessions(edit_messages=False)
        await self._stop_claude(sessions)
        unmarked = []
        for chat, entry in zip(active, entries):
            if chat in streaming and (chat.stream is None or getattr(chat.stream, "_closed", False)):
                # The turn itself has sent the note, or left it to the outbox if Telegram is down
                self._upsert_restart_resume_entry(chat, msg_cleaned=True)
            else:
                unmarked.append(self._mark_restarting(chat, entry, bot))
        await asyncio.gather(*unmarked)
        # What is left are turns that wait for something else, e.g. for Claude to start
        await _end_tasks([t for c in sessions for t in (c.debounce_task, c.inject_task) if t], grace=_CANCEL_SECONDS)
        await self._stop_claude([c for c in sessions if c.runner.process_alive and c not in alive])

    async def _stop_claude(self, chats: list[_ChatSession]) -> None:
        """Stop the Claude processes of these sessions, all at once."""
        await _end_tasks([asyncio.create_task(self._stop_one_claude(c)) for c in chats], grace=_STOP_SECONDS)

    @staticmethod
    async def _stop_one_claude(chat: _ChatSession) -> None:
        runner, stream = chat.runner, chat.stream
        alive = runner.process_alive
        note = None
        if alive and stream is not None:
            # A turn whose Claude is gone sends the text it has: let the note be the end of it
            note = asyncio.create_task(stream.push_notice(_RESTART_NOTE))
        if runner.is_processing or runner.has_active_background_tasks():
            await runner.cancel()  # stop() would give the unfinished work another 5 seconds
        elif alive:
            await runner.stop()
        if note is not None:
            await asyncio.gather(note, return_exceptions=True)
            while chat.stream is not None:
                await asyncio.sleep(0.05)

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

    def _resolve_resume_thread_id(
        self,
        cid: int,
        tid: int | None,
        cleared_main_tids: dict[int, int] | None = None,
    ) -> int | None:
        if cid > 0 and tid is not None and cleared_main_tids and cleared_main_tids.get(cid) == tid:
            return None
        return tid

    def _filter_restart_resume_entries(
        self,
        raw_entries: list[dict],
        *,
        cleared_main_tids: dict[int, int] | None = None,
        log: bool = True,
    ) -> list[tuple[int, int | None, int, dict]]:
        now = time.time()
        valid: list[tuple[int, int | None, int, dict]] = []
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
                if log:
                    logger.warning("Skipping invalid restart_resume entry: %r", entry)
                continue
            tid = self._resolve_resume_thread_id(cid, tid, cleared_main_tids)
            if (cid, tid) in seen:
                continue
            seen.add((cid, tid))
            if ts <= 0 or (now - ts) > _RESTART_RESUME_MAX_AGE_SECONDS:
                if log:
                    logger.info(
                        "Ignoring stale restart_resume entry for chat=%s thread=%s (age=%.0fs)",
                        cid, tid, max(0.0, now - ts),
                    )
                continue
            if attempts >= _RESTART_RESUME_MAX_ATTEMPTS:
                if log:
                    logger.warning(
                        "Ignoring restart_resume entry for chat=%s thread=%s (resume_attempts=%d >= %d)",
                        cid, tid, attempts, _RESTART_RESUME_MAX_ATTEMPTS,
                    )
                continue
            valid.append((cid, tid, attempts, entry))
        return valid

    def _planned_restart_resume_keys(self) -> set[tuple[int, int | None]]:
        """Peek which (chat_id, thread_id) sessions will be resumed, without deleting state."""
        raw_entries = self._read_restart_resume_entries()
        if not raw_entries:
            return set()
        cleared_main_tids = getattr(self, "_cleared_main_tids", None)
        planned: set[tuple[int, int | None]] = set()
        for cid, tid, _attempts, _entry in self._filter_restart_resume_entries(
            raw_entries, cleared_main_tids=cleared_main_tids, log=False
        ):
            main_tid = self.get_main_topic_id(cid)
            if tid is None or (main_tid is not None and tid == main_tid):
                chat = self._chats.get(cid)
            else:
                chat = self._tasks.get((cid, tid))
            if chat is not None and chat.runner.session_id:
                planned.add((chat.chat_id, chat.thread_id))
        return planned

    async def _handle_restart_resume_on_init(self, app: Application) -> set[tuple[int, int | None]]:
        """Read and clear restart_resume.json, clean UI, and schedule resumes."""
        raw_entries = self._read_restart_resume_entries()
        cleared_main_tids = getattr(self, "_cleared_main_tids", None)
        to_resume: list[tuple[_ChatSession, dict]] = []
        try:
            if not raw_entries:
                return set()

            for cid, tid, attempts, entry in self._filter_restart_resume_entries(
                raw_entries, cleared_main_tids=cleared_main_tids, log=True
            ):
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

            self._restart_resume_task = self._start_background(_wake_all(), "restart-resume")
            return {(c.chat_id, c.thread_id) for c, _ in to_resume}
        finally:
            # Clear state once startup reaches resume scheduling so a resumed turn cannot loop.
            self._restart_resume_path.unlink(missing_ok=True)
