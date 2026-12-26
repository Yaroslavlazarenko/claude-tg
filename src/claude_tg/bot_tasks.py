"""Forum topic and headless background tasks (Claude Duet-style)."""
import asyncio
import logging
import os
import time
import uuid
from pathlib import Path

from telegram import Update
from telegram.error import BadRequest, Forbidden, TelegramError
from telegram.ext import ContextTypes

from .bg_status import _task_activity_text, fit_message, format_elapsed
from .message_context import _extract_thread_id
from .session import (
    MAIN_TOPIC_NAME,
    _MAX_TASK_REPORTS,
    _TASK_EVENT_MAX_CHARS,
    _TASK_STATUS_ICONS,
    _VALID_TASK_STATUSES,
    _ChatSession,
    _format_topic_title,
    _topic_link,
)
from .subagent_stream import SubagentStreamer
from .tg_send import not_a_forum, topic_gone, with_retry
from .turn_streams import _HeadlessStream

logger = logging.getLogger(__name__)


class _AutoTaskHandoff(str):
    """Buffered handoff trigger sent to a fresh General copy after auto-demotion."""

    is_auto_task_handoff = True

# claude-tg-mcp, which calls create_task and message_task, gives up after 20 s and reports a failure
# (Claude may then create the task again). One stuck request alone can take that long.
_TOPIC_MESSAGE_TIMEOUT = 10.0


def _derive_auto_task_title(prompt: str, max_len: int = 56) -> str:
    """Derive a concise, readable Forum Topic title from a user prompt."""
    text = (prompt or "").strip()
    if not text:
        return "Background task"

    bus_header = "[Messages sent to TG since your last response]"
    if text.startswith(bus_header) and "\n\n" in text:
        _, after_bus = text.split("\n\n", 1)
        if after_bus.strip():
            text = after_bus.strip()

    saw_media = False
    in_bracket_block = False
    meaningful = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if in_bracket_block:
            if line.endswith("]"):
                in_bracket_block = False
            continue
        if line.startswith("[User sent a photo:") or line.startswith("[User sent a file:"):
            saw_media = True
            continue
        if line.startswith("[Replying to ") or line.startswith("[Quoted excerpt:"):
            if not line.endswith("]"):
                in_bracket_block = True
            continue
        if line.startswith("[AUTO-TASK HANDOFF]"):
            continue
        if line.startswith("[TASK EVENT]"):
            return "Task event follow-up"
        if line.startswith("📨 Forwarded from ") and line.endswith(":"):
            continue
        meaningful = line
        break

    if not meaningful:
        return "Process uploaded file" if saw_media else "Background task"

    clean = " ".join(meaningful.split())
    if len(clean) <= max_len:
        return clean
    cut = clean[: max_len - 1].rstrip()
    if " " in cut and cut.rfind(" ") >= max_len // 2:
        cut = cut[: cut.rfind(" ")].rstrip()
    return cut + "…"


class TasksMixin:
    """Forum topic and headless background tasks (Claude Duet-style)."""

    # Groups that answered Forbidden to a new topic (say, the bot was kicked): not asked again until restart
    _topics_forbidden: frozenset[int] = frozenset()

    async def _refresh_bot_topic_info(self, bot=None, *, force: bool = False) -> None:
        """Cache bot username and private-chat topic capability flags from get_me()."""
        tg_bot = bot or (self._app.bot if self._app else None)
        if not tg_bot or not hasattr(tg_bot, "get_me"):
            return
        if not force and self._has_topics_enabled is not None and self._bot_username:
            return
        try:
            me = await tg_bot.get_me()
        except Exception as e:
            logger.debug("get_me failed while checking topic capabilities: %s", e)
            return
        if not me:
            return
        bot_id = getattr(me, "id", None)
        if isinstance(bot_id, int) and not isinstance(bot_id, bool):
            self._bot_id = bot_id
        username = getattr(me, "username", None)
        if isinstance(username, str):
            self._bot_username = username.lstrip("@").strip()
        has_topics = getattr(me, "has_topics_enabled", None)
        if isinstance(has_topics, bool):
            self._has_topics_enabled = has_topics
        allows_create = getattr(me, "allows_users_to_create_topics", None)
        if isinstance(allows_create, bool):
            self._allows_users_to_create_topics = allows_create

    def _main_topic_lock(self, chat_id: int) -> asyncio.Lock:
        lock = self._main_topic_locks.get(chat_id)
        if lock is None:
            lock = asyncio.Lock()
            self._main_topic_locks[chat_id] = lock
        return lock

    async def _ensure_main_topic(
        self,
        chat_id: int | None = None,
        *,
        bot=None,
        force_recreate: bool = False,
        failed_thread_id: int | None = None,
    ) -> int | None:
        """Ensure a dedicated main forum topic exists for a private chat with topics enabled."""
        cid = int(chat_id) if chat_id else self.config.chat_id
        if cid <= 0:
            return None
        tg_bot = bot or (self._app.bot if self._app else None)
        if self._has_topics_enabled is False:
            if self.get_main_topic_id(cid) is not None:
                self.set_main_topic_id(cid, None)
            return None
        if self._has_topics_enabled is not True:
            return self.get_main_topic_id(cid)
        if not tg_bot or not hasattr(tg_bot, "create_forum_topic"):
            return self.get_main_topic_id(cid)

        async with self._main_topic_lock(cid):
            current = self.get_main_topic_id(cid)
            if not force_recreate and current is not None:
                return current
            if (
                force_recreate
                and failed_thread_id is not None
                and current is not None
                and current != failed_thread_id
            ):
                return current
            try:
                topic = await tg_bot.create_forum_topic(chat_id=cid, name=MAIN_TOPIC_NAME)
                new_tid = int(topic.message_thread_id)
            except Exception as e:
                if not_a_forum(e):
                    self._has_topics_enabled = False
                    if current is not None:
                        self.set_main_topic_id(cid, None)
                    logger.info(
                        "Topics disabled for chat_id=%s (%s); cleared main_topic_id=%s",
                        cid,
                        e,
                        current,
                    )
                    return None
                logger.warning("Failed to create main forum topic for chat_id=%s: %s", cid, e)
                return current
            saved_tid = self.set_main_topic_id(cid, new_tid)
            logger.info("Created main forum topic for chat_id=%s: thread_id=%s", cid, saved_tid)
            return saved_tid

    async def _send_main_message(
        self,
        bot,
        chat_id: int,
        text: str,
        *,
        thread_id: int | None = None,
        what: str = "message",
        max_wait: float = 60.0,
        use_kwargs: bool = False,
        **kwargs,
    ):
        """Send a message to chat_id (defaulting to its main topic), recreating the main topic if deleted."""
        main_tid = self.get_main_topic_id(chat_id)
        tid = thread_id if thread_id is not None else main_tid
        send_kwargs = dict(kwargs)
        if tid:
            send_kwargs["message_thread_id"] = tid

        def _call():
            if use_kwargs:
                return bot.send_message(chat_id=chat_id, text=text, **send_kwargs)
            return bot.send_message(chat_id, text, **send_kwargs)

        try:
            return await with_retry(_call, what=what, max_wait=max_wait)
        except Exception as e:
            if not (chat_id > 0 and tid and topic_gone(e)):
                raise
            if self._has_topics_enabled is False:
                if main_tid == tid:
                    self.set_main_topic_id(chat_id, None)
                send_kwargs.pop("message_thread_id", None)
                return await with_retry(
                    _call,
                    what=f"{what} (topics disabled)",
                    max_wait=max_wait,
                )
            if tid != main_tid:
                raise
            new_tid = await self._ensure_main_topic(
                chat_id,
                bot=bot,
                force_recreate=True,
                failed_thread_id=tid,
            )
            if self._has_topics_enabled is False and new_tid is None:
                send_kwargs.pop("message_thread_id", None)
                return await with_retry(
                    _call,
                    what=f"{what} (topics disabled)",
                    max_wait=max_wait,
                )
            if not new_tid or new_tid == tid:
                raise
            send_kwargs["message_thread_id"] = new_tid
            return await with_retry(
                _call,
                what=f"{what} (recreated main topic)",
                max_wait=max_wait,
            )

    def _fallback_supergroup_chat_id(self) -> int | None:
        """Return a configured supergroup chat (< 0) if available."""
        if self.config.chat_id < 0:
            return self.config.chat_id
        for cid in sorted(self.config.allowed_chat_ids):
            if cid < 0:
                return cid
        return None

    def _default_tasks_chat_id(self) -> int:
        """Prefer primary private chat when topics are enabled, else a configured supergroup."""
        if self.config.chat_id > 0 and self._has_topics_enabled is True:
            return self.config.chat_id
        sg = self._fallback_supergroup_chat_id()
        if sg is not None:
            return sg
        return self.config.chat_id

    async def _sync_topic_title(self, task: _ChatSession, bot=None) -> None:
        if not task.is_task or not task.has_topic or not task.thread_id or task.status == "closed":
            return
        tg_bot = bot or (self._app.bot if self._app else None)
        if not tg_bot or not hasattr(tg_bot, "edit_forum_topic"):
            return
        desired = _format_topic_title(task.status, task.title)
        if desired == task.last_topic_title:
            return
        try:
            await tg_bot.edit_forum_topic(
                chat_id=task.chat_id,
                message_thread_id=task.thread_id,
                name=desired,
            )
            task.last_topic_title = desired
        except Exception as e:
            logger.debug("edit_forum_topic skipped for %s: %s", task.thread_id, e)

    async def _notify_main_chat_task_status(
        self,
        task: _ChatSession,
        status: str,
        summary: str = "",
        *,
        bot=None,
        silent: bool = False,
    ) -> None:
        tg_bot = bot or (self._app.bot if self._app else None)
        if not tg_bot:
            return
        snippet = (summary or "").strip().replace("\n", " ")
        if len(snippet) > 260:
            snippet = snippet[:257] + "…"
        label = task.title or f"Task {task.thread_id}"
        link = _topic_link(task.chat_id, task.thread_id, bot_username=self._bot_username) if task.has_topic else ""
        tail = f"\n{link}" if link else ""
        if status == "needs_input":
            msg = f"⏳ [{label}] Waiting for your answer: {snippet}{tail}" if snippet else f"⏳ [{label}] Waiting for your answer{tail}"
        else:
            msg = f"✅ [{label}] {snippet}{tail}" if snippet else f"✅ [{label}] done{tail}"
        target_cid = task.main_chat_id if getattr(task, "main_chat_id", None) is not None else task.chat_id
        try:
            await self._send_main_message(
                tg_bot,
                target_cid,
                msg,
                what=f"{status} notification of task {task.thread_id}",
                use_kwargs=True,
                disable_web_page_preview=True,
                disable_notification=silent,
            )
            self.conversation_log.log_direct(msg, chat_id=target_cid)
        except Exception as e:
            logger.warning("Failed to notify main chat about task %s: %s", task.thread_id, e)

    def _save_task_report(self, thread_id: int | None, text: str) -> Path | None:
        """Persist an untruncated task report to {work_dir}/data/task_reports/ and prune old files."""
        reports_dir = Path(self.config.work_dir) / "data" / "task_reports"
        try:
            reports_dir.mkdir(parents=True, exist_ok=True)
            ts = f"{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}_{time.time_ns() % 1_000_000_000:09d}"
            tid = thread_id if thread_id is not None else "unknown"
            path = reports_dir / f"task_{tid}_{ts}.md"
            if path.exists():
                path = reports_dir / f"task_{tid}_{ts}_{uuid.uuid4().hex[:6]}.md"
            path.write_text(text, encoding="utf-8")
        except OSError as e:
            logger.warning("Failed to save full task report for task %s: %s", thread_id, e)
            return None

        try:
            existing = sorted(
                (p for p in reports_dir.glob("task_*.md") if p.is_file()),
                key=lambda p: (p.stat().st_mtime_ns, p.name),
            )
            excess = len(existing) - _MAX_TASK_REPORTS
            if excess > 0:
                for old in existing[:excess]:
                    try:
                        old.unlink()
                    except OSError:
                        pass
        except OSError as e:
            logger.warning("Failed to prune old task reports: %s", e)

        return path

    def _truncate_task_event_text(
        self, thread_id: int | None, text: str, limit: int
    ) -> str:
        """Truncate text exceeding limit, saving the full report to disk when possible."""
        if len(text) <= limit:
            return text
        total = len(text)
        saved_path = self._save_task_report(thread_id, text)
        if saved_path is not None:
            marker = f"\n… [truncated, total {total} chars; full report: {saved_path}]"
        else:
            marker = f"\n… [truncated, total {total} chars]"
        return text[:limit].rstrip() + marker

    def _format_task_event_trigger(
        self,
        task: _ChatSession,
        status: str,
        summary: str = "",
    ) -> str:
        label = task.title or f"Task {task.thread_id}"
        if task.has_topic:
            link = _topic_link(task.chat_id, task.thread_id, bot_username=self._bot_username)
            tag_part = f" ({link})" if link else ""
        else:
            tag_part = " (background)"
        header = f'[TASK EVENT] Task #{task.thread_id} "{label}"{tag_part} status={status}'

        parts = [header]
        note = (task.status_note or "").strip()
        raw_summary = (summary or "").strip()
        full_reply = (task.last_reply or "").strip()
        max_chars = self.config.task_event_max_chars or _TASK_EVENT_MAX_CHARS

        if note and note != raw_summary and note != full_reply:
            parts.append(f"Status note: {note}")

        body = raw_summary or full_reply
        has_separate_reply = bool(full_reply and full_reply != raw_summary and raw_summary)
        if has_separate_reply:
            min_reply = min(max_chars // 2, max(500, max_chars // 4))
            body_limit = max(min_reply, max_chars - min(len(full_reply), min_reply))
        else:
            min_reply = 0
            body_limit = max_chars

        if body:
            body_shown_len = min(len(body), body_limit)
            body_text = self._truncate_task_event_text(task.thread_id, body, body_limit)
            label_body = "Question/note" if status == "needs_input" else "Result"
            parts.append(f"{label_body}:\n{body_text}")
        else:
            body_shown_len = 0

        if has_separate_reply:
            remaining = max(min_reply, max_chars - body_shown_len)
            reply_body = self._truncate_task_event_text(task.thread_id, full_reply, remaining)
            parts.append(f"Last reply:\n{reply_body}")

        if status == "needs_input":
            if task.has_topic:
                parts.append(
                    "Instruction: This background task is waiting for the user's decision or input. "
                    "Briefly summarize the context and clearly ask the user in this chat (include the topic link). "
                    "Once they respond, forward their answer with `message_task`."
                )
            else:
                parts.append(
                    "Instruction: This headless background task (no separate topic) is waiting for the user's decision or input. "
                    "Briefly summarize the context and clearly ask the user in this chat. "
                    "Once they respond, forward their answer with `message_task`."
                )
        else:
            if task.has_topic:
                parts.append(
                    "Instruction: Read the task result above and send the user a concise summary "
                    "with the topic link. If the task is completely finished, optionally close it with "
                    "`close_task` or ask the user if anything else is needed."
                )
            else:
                parts.append(
                    "Instruction: Read the background task result above (no separate topic) and send the user "
                    "a concise summary here. If the task is completely finished, optionally close it with "
                    "`close_task` or ask the user if anything else is needed."
                )
        return "\n\n".join(parts)

    async def _wake_main_chat_for_task(
        self,
        task: _ChatSession,
        status: str,
        summary: str = "",
        *,
        bot=None,
        silent: bool = False,
    ) -> bool:
        """Wake the main General session with full task context instead of sending raw text directly."""
        if not task.is_task:
            return False

        target_main_cid = task.main_chat_id if getattr(task, "main_chat_id", None) is not None else task.chat_id
        main_chat = self._chats.get(target_main_cid)
        tg_bot = bot or (self._app.bot if self._app else None)
        if main_chat is None or main_chat is task:
            await self._notify_main_chat_task_status(
                task, status, summary, bot=tg_bot, silent=silent
            )
            return False

        if tg_bot is None:
            logger.warning("Cannot wake main chat for task %s: no Telegram bot instance", task.thread_id)
            return False

        trigger_text = self._format_task_event_trigger(task, status, summary)
        trigger_id = uuid.uuid4().hex[:12]
        ctx = type("_Ctx", (), {"bot": tg_bot})()

        try:
            self.conversation_log.log_trigger(
                trigger_text,
                source="task_event",
                trigger_id=trigger_id,
                chat_id=target_main_cid,
            )
            main_chat.buffer.append(trigger_text)
            main_chat.buffer_triggers.append(trigger_id)
            await self._schedule_debounce(ctx, main_chat)
            return True
        except Exception as e:
            logger.warning(
                "Failed to wake main chat for task %s (%s); falling back to direct notification",
                task.thread_id,
                e,
            )
            await self._notify_main_chat_task_status(
                task, status, summary, bot=tg_bot, silent=silent
            )
            return False

    async def _notify_main_chat_task_done(self, context, task: _ChatSession) -> None:
        bot = getattr(context, "bot", None) or (self._app.bot if self._app else None)
        await self._wake_main_chat_for_task(
            task,
            "done",
            task.status_note or task.last_reply,
            bot=bot,
            silent=True,
        )

    async def _set_task_status_internal(
        self,
        task: _ChatSession,
        status: str,
        summary: str = "",
        *,
        bot=None,
        notify_main: bool = True,
    ) -> dict:
        norm = (status or "").strip().lower()
        if norm not in _VALID_TASK_STATUSES:
            raise ValueError(f"Invalid status {status!r}; expected one of {sorted(_VALID_TASK_STATUSES)}")
        prev = task.status
        task.status = norm
        task.status_note = (summary or "").strip()[:300]
        if norm in ("needs_input", "closed", "done"):
            task.reset_deferred_done()
        task.record_event("STATUS", f"{norm}: {task.status_note[:160]}" if task.status_note else norm)
        self._save_tasks_state()
        self._notify_bg_status(task)
        await self._sync_topic_title(task, bot=bot)
        if notify_main and norm in ("needs_input", "done") and (norm != prev or (summary or "").strip()):
            payload = (summary or "").strip() or task.status_note or (task.last_reply if norm == "done" else "")
            await self._wake_main_chat_for_task(
                task,
                norm,
                payload,
                bot=bot,
                silent=(norm == "done"),
            )
        return task.to_status_dict(include_events=True, bot_username=self._bot_username)

    async def update_task_status(
        self,
        thread_id: int,
        status: str,
        summary: str = "",
        *,
        chat_id: int | None = None,
        notify_main: bool = True,
    ) -> dict:
        task = self._find_task(thread_id, chat_id=chat_id)
        if task is None:
            raise KeyError(f"Task {thread_id} not found")
        if task.status == "closed":
            raise RuntimeError(f"Task {thread_id} is closed")
        return await self._set_task_status_internal(task, status, summary, notify_main=notify_main)

    async def _create_task_destination(
        self,
        clean_title: str,
        *,
        requested_cid: int = 0,
        bot=None,
    ) -> tuple[int, int, bool, str]:
        """Resolve chat_id, create a Telegram forum topic when possible, or allocate a headless id.

        Returns (target_cid, thread_id, has_topic, fallback_reason).
        """
        tg_bot = bot or (self._app.bot if self._app else None)
        if requested_cid > 0 or (not requested_cid and self.config.chat_id > 0):
            await self._refresh_bot_topic_info(tg_bot, force=(self._has_topics_enabled is not True))

        fallback_reason = ""  # set: no topic, the task runs in the background
        target_cid = requested_cid if requested_cid else self._default_tasks_chat_id()

        if requested_cid < 0:
            target_cid = requested_cid
        elif target_cid > 0 and self._has_topics_enabled is not True:
            sg = self._fallback_supergroup_chat_id()
            if sg is not None:
                target_cid = sg
            else:
                fallback_reason = "topics_unavailable"

        if target_cid in self._topics_forbidden:
            fallback_reason = "topics_forbidden: the group refused the bot before"
        if not fallback_reason:
            if not tg_bot or not hasattr(tg_bot, "create_forum_topic"):
                fallback_reason = "topics_unavailable"
            else:
                try:
                    topic = await tg_bot.create_forum_topic(chat_id=target_cid, name=clean_title)
                    tid = int(topic.message_thread_id)
                except (Forbidden, BadRequest) as e:
                    fallback_reason = f"topic_create_failed: {str(e)[:180]}"
                    logger.warning(
                        "create_forum_topic failed for chat_id=%s (%s); falling back to headless background task",
                        target_cid,
                        e,
                    )
                    if isinstance(e, Forbidden):
                        self._topics_forbidden |= {target_cid}
                    elif target_cid > 0 and not_a_forum(e):
                        self._has_topics_enabled = False
                        if self.get_main_topic_id(target_cid) is not None:
                            self.set_main_topic_id(target_cid, None)
                except (TelegramError, TimeoutError, OSError) as e:
                    fallback_reason = f"topic_create_failed: {str(e)[:180]}"
                    logger.warning(
                        "create_forum_topic failed for chat_id=%s (%s); falling back to headless background task",
                        target_cid,
                        e,
                    )
        if fallback_reason:
            target_cid = requested_cid or self.config.chat_id
            tid = self._allocate_headless_task_id()

        return target_cid, tid, not fallback_reason, fallback_reason

    async def create_task(
        self,
        title: str,
        prompt: str = "",
        *,
        chat_id: int | None = None,
        work_dir: str | None = None,
        fork_from_main: bool = False,
    ) -> dict:
        if not self._app:
            raise RuntimeError("Bot application not initialized")
        requested_cid = int(chat_id) if chat_id else 0
        clean_title = (title or "Task").strip()[:120]
        target_cid, tid, has_topic, fallback_reason = await self._create_task_destination(
            clean_title, requested_cid=requested_cid
        )

        resolved_dir = work_dir or self.config.work_dir
        if not os.path.isdir(resolved_dir):
            resolved_dir = self.config.work_dir

        task = _ChatSession(
            target_cid,
            self.config,
            thread_id=tid,
            title=clean_title,
            work_dir=resolved_dir,
            has_topic=has_topic,
        )
        if fallback_reason:
            task.fallback_reason = fallback_reason
            task.record_event("FALLBACK", f"background mode ({fallback_reason})")
        if fork_from_main:
            main_chat = self._chats.get(target_cid)
            if main_chat and main_chat.runner.session_id:
                task.runner.session_id = main_chat.runner.session_id
                task.runner.fork_session = True
                task.record_event("FORK", f"from main session {main_chat.runner.session_id}")
        self._tasks[(target_cid, tid)] = task
        self._save_tasks_state()

        if prompt and prompt.strip():
            ctx = type("_Ctx", (), {"bot": self._app.bot})()
            if task.has_topic:
                await self._show_in_topic(task, f"📌 Task: {prompt.strip()[:3500]}")
            task.buffer.append(prompt.strip())
            await self._schedule_debounce(ctx, task)

        return task.to_status_dict(include_events=True, bot_username=self._bot_username)

    async def _show_in_topic(self, task: _ChatSession, text: str) -> None:
        """Post the prompt a task is about to get into its topic.

        If Telegram is only slow or busy, the task gets its prompt without the post.
        A refusal (topic deleted, no access) is raised: the task could not answer either.
        """
        try:
            async with asyncio.timeout(_TOPIC_MESSAGE_TIMEOUT):
                await with_retry(
                    lambda: self._app.bot.send_message(
                        chat_id=task.chat_id,
                        message_thread_id=task.thread_id,
                        text=text,
                        disable_web_page_preview=True,
                    ),
                    what=f"prompt for the topic of task {task.thread_id}",
                )
        except (BadRequest, Forbidden):
            raise
        except (TelegramError, TimeoutError) as e:
            logger.warning("Prompt of task %s not shown in its topic: %r", task.thread_id, e)

    async def send_to_task(
        self,
        thread_id: int,
        message: str,
        *,
        chat_id: int | None = None,
    ) -> dict:
        if not self._app:
            raise RuntimeError("Bot application not initialized")
        task = self._find_task(thread_id, chat_id=chat_id)
        if task is None:
            raise KeyError(f"Task {thread_id} not found")
        if task.status == "closed":
            raise RuntimeError(f"Task {thread_id} is closed")
        text = (message or "").strip()
        if not text:
            raise ValueError("message is empty")
        ctx = type("_Ctx", (), {"bot": self._app.bot})()
        task.record_event("MAIN→TASK", text[:160])
        if task.has_topic:
            await self._show_in_topic(task, f"📨 From the main chat: {text[:3500]}")
        task.buffer.append(text)
        await self._schedule_debounce(ctx, task)
        return task.to_status_dict(include_events=True, bot_username=self._bot_username)

    async def _finalize_closed_task(
        self,
        task: _ChatSession,
        *,
        event_detail: str = "",
        always_stop: bool = False,
        save: bool = True,
    ) -> None:
        """Cancel pending timers/buffers, finalize stream, stop runner, and reset task state."""
        current = asyncio.current_task()
        for attr in ("debounce_task", "inject_task"):
            pending = getattr(task, attr, None)
            if pending is not None:
                setattr(task, attr, None)
                if pending is not current and not pending.done():
                    pending.cancel()
                    try:
                        await pending
                    except asyncio.CancelledError:
                        pass
                    except Exception as e:
                        logger.debug("Error awaiting cancelled %s for task %s: %s", attr, task.thread_id, e)

        task.buffer.clear()
        task.buffer_photos.clear()
        task.buffer_docs.clear()
        task.buffer_triggers.clear()
        task.pending_injections = 0
        task.pending_context = None

        if task.stream is not None:
            stream = task.stream
            task.stream = None
            try:
                await stream.finalize(cancelled=True)
            except Exception as e:
                logger.debug("Failed to finalize stream on close for task %s: %s", task.thread_id, e)

        if task.runner.is_processing:
            await task.runner.cancel()
        elif always_stop or task.runner.process_alive:
            await task.runner.stop()

        task.status = "closed"
        task.reset_deferred_done()
        task.current_activity = ""
        task.resume_attempts = 0
        task.turn_started = 0.0
        task.turn_last_event = 0.0
        self._remove_restart_resume_entry(task)
        self._write_turn_state(force=True, chat=task)
        if event_detail:
            task.record_event("CLOSED", event_detail)
        if save:
            self._save_tasks_state()
        self._notify_bg_status(task)

    def _build_closed_task_response(
        self,
        task: _ChatSession,
        *,
        topic_deleted: bool,
        already_closed: bool = False,
        include_events: bool = False,
    ) -> dict:
        if include_events:
            result = task.to_status_dict(include_events=True, bot_username=self._bot_username)
            if topic_deleted or not task.has_topic:
                result.pop("topic_link", None)
            result["topic_deleted"] = topic_deleted
            if already_closed:
                result["already_closed"] = True
            return result

        result = {
            "chat_id": task.chat_id,
            "thread_id": task.thread_id,
            "has_topic": task.has_topic,
            "title": task.title or (f"Task {task.thread_id}" if task.thread_id else "Main"),
            "status": task.status,
            "topic_deleted": topic_deleted,
            "session_id": task.runner.session_id,
            "session_cost_usd": round(task.session_cost, 4),
        }
        if already_closed:
            result["already_closed"] = True
        if task.has_topic and not topic_deleted:
            link = _topic_link(task.chat_id, task.thread_id, bot_username=self._bot_username)
            if link:
                result["topic_link"] = link
        return result

    async def close_task(
        self,
        thread_id: int,
        *,
        chat_id: int | None = None,
        delete: bool | None = None,
        include_events: bool = False,
    ) -> dict:
        task = self._find_task(thread_id, chat_id=chat_id)
        if task is None:
            raise KeyError(f"Task {thread_id} not found")
        if task.status == "closed":
            deleted = bool(task.topic_deleted)
            if (
                delete is True
                and not deleted
                and task.has_topic
                and self._app
                and task.thread_id
                and hasattr(self._app.bot, "delete_forum_topic")
            ):
                try:
                    await self._app.bot.delete_forum_topic(
                        chat_id=task.chat_id,
                        message_thread_id=task.thread_id,
                    )
                    deleted = True
                    task.topic_deleted = True
                    task.record_event("CLOSED", "by main chat (deleted)")
                    self._save_tasks_state()
                except Exception as e:
                    logger.warning("delete_forum_topic failed for %s: %s", task.thread_id, e)
            return self._build_closed_task_response(
                task,
                topic_deleted=deleted,
                already_closed=True,
                include_events=include_events,
            )

        await self._finalize_closed_task(task, always_stop=True, save=False)

        should_delete = (task.chat_id > 0) if delete is None else bool(delete)
        deleted = False
        if task.has_topic and self._app and task.thread_id:
            if should_delete and hasattr(self._app.bot, "delete_forum_topic"):
                try:
                    await self._app.bot.delete_forum_topic(
                        chat_id=task.chat_id,
                        message_thread_id=task.thread_id,
                    )
                    deleted = True
                except Exception as e:
                    logger.warning("delete_forum_topic failed for %s: %s", task.thread_id, e)
            if not deleted:
                if task.chat_id < 0:
                    try:
                        await self._app.bot.close_forum_topic(
                            chat_id=task.chat_id,
                            message_thread_id=task.thread_id,
                        )
                    except Exception as e:
                        logger.warning("close_forum_topic failed for %s: %s", task.thread_id, e)
                elif hasattr(self._app.bot, "edit_forum_topic"):
                    # Bot API closeForumTopic is supergroup-only; mark closed in topic title as fallback.
                    desired = _format_topic_title("closed", task.title)
                    try:
                        await self._app.bot.edit_forum_topic(
                            chat_id=task.chat_id,
                            message_thread_id=task.thread_id,
                            name=desired,
                        )
                        task.last_topic_title = desired
                    except Exception as e:
                        logger.debug("edit_forum_topic (closed) failed for %s: %s", task.thread_id, e)
        task.topic_deleted = deleted
        task.record_event("CLOSED", "by main chat (deleted)" if deleted else "by main chat")
        self._save_tasks_state()
        return self._build_closed_task_response(
            task,
            topic_deleted=deleted,
            already_closed=False,
            include_events=include_events,
        )

    def list_tasks_data(self, include_closed: bool = False) -> list[dict]:
        tasks = sorted(
            self._tasks.values(),
            key=lambda t: t.last_activity,
            reverse=True,
        )
        return [
            t.to_status_dict(include_events=False, bot_username=self._bot_username)
            for t in tasks
            if include_closed or t.status != "closed"
        ]

    async def handle_forum_topic_closed(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Sync tasks.json when a user manually closes a forum topic."""
        if not self._is_authorized(update):
            return
        msg = getattr(update, "effective_message", None) or getattr(update, "message", None)
        tid = _extract_thread_id(msg, update.effective_chat.id)
        if not tid:
            return
        task = self._find_task(tid, chat_id=update.effective_chat.id)
        if task is None or task.status == "closed":
            return
        task.topic_deleted = False
        await self._finalize_closed_task(
            task,
            event_detail="manually in Telegram",
            always_stop=False,
            save=True,
        )

    async def handle_forum_topic_reopened(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Sync tasks.json when a user manually reopens a forum topic."""
        if not self._is_authorized(update):
            return
        msg = getattr(update, "effective_message", None) or getattr(update, "message", None)
        tid = _extract_thread_id(msg, update.effective_chat.id)
        if not tid:
            return
        task = self._find_task(tid, chat_id=update.effective_chat.id)
        if task is None:
            return
        if task.status == "closed":
            task.status = "idle"
            task.topic_deleted = False
            task.record_event("REOPENED", "manually in Telegram")
            self._save_tasks_state()

    def _format_demote_handoff(
        self,
        task: _ChatSession,
        *,
        orig_prompt: str,
        partial_reply: str,
        elapsed_seconds: float,
    ) -> str:
        label = task.title or f"Task {task.thread_id}"
        if task.has_topic:
            link = _topic_link(task.chat_id, task.thread_id, bot_username=self._bot_username)
            where = f"Telegram topic ({link})" if link else f"Telegram topic #{task.thread_id}"
        else:
            where = "headless background mode (no separate topic)"

        elapsed_label = format_elapsed(elapsed_seconds) if elapsed_seconds >= 1 else f"{elapsed_seconds:g}s"
        lines = [
            f'[AUTO-TASK HANDOFF] The previous General turn ran longer than {elapsed_label} '
            f'and was automatically moved to the background as Task #{task.thread_id} "{label}" ({where}).',
            "You are a fresh General session taking over the main chat immediately in real time.",
        ]
        clean_prompt = (orig_prompt or "").strip()
        if clean_prompt:
            if len(clean_prompt) > 1200:
                clean_prompt = clean_prompt[:1200].rstrip() + "…"
            lines.append(f"Original request moved to Task #{task.thread_id}:\n{clean_prompt}")
        clean_partial = (partial_reply or "").strip()
        if clean_partial:
            if len(clean_partial) > 1200:
                clean_partial = clean_partial[:1200].rstrip() + "…"
            lines.append(f"Partial output already sent to General before demotion:\n{clean_partial}")

        recent_ctx = self.conversation_log.format_context(limit=10, max_chars=3000)
        if recent_ctx:
            lines.append(f"Recent conversation context:\n{recent_ctx}")

        lines.append(
            f"Instructions: If the user sent a message, answer it directly in real time. "
            f"If there is no new user message yet, briefly confirm in 1 short sentence (in the conversation's language) "
            f"that the task moved to the background and you are active here for anything else. "
            f"Task #{task.thread_id} continues running autonomously in the background — do NOT redo its work here. "
            f"You can inspect it with `get_task_status({task.thread_id})`, send follow-ups with "
            f"`message_task({task.thread_id}, ...)`, or stop/close it with `close_task({task.thread_id})`. "
            f"You will automatically receive a `[TASK EVENT]` when it finishes or needs user input."
        )
        return "\n\n".join(lines)

    async def _cleanup_unused_demote_topic(self, bot, chat_id: int, thread_id: int) -> None:
        if not bot or not thread_id:
            return
        if hasattr(bot, "delete_forum_topic"):
            try:
                await bot.delete_forum_topic(chat_id=chat_id, message_thread_id=thread_id)
                return
            except Exception as e:
                logger.debug("delete_forum_topic failed for unused demote topic %s: %s", thread_id, e)
        if chat_id < 0 and hasattr(bot, "close_forum_topic"):
            try:
                await bot.close_forum_topic(chat_id=chat_id, message_thread_id=thread_id)
            except Exception as e:
                logger.debug("close_forum_topic failed for unused demote topic %s: %s", thread_id, e)

    async def _demote_turn_to_task(self, turn, *, elapsed_seconds: float) -> bool:
        """Move an active long-running General turn into a background Task and spin up a fresh General copy."""
        chat = turn.chat
        if (
            turn.finished
            or chat.demoted
            or chat.is_task
            or self._shutting_down
            or not chat.runner.is_processing
            or getattr(chat, "waiting_text_for_askq", None)
            or any("ask_user_with_buttons" in name for name in turn.open_tools.values())
        ):
            return False

        orig_cid = chat.chat_id
        if self._chats.get(orig_cid) is not chat:
            return False

        tg_bot = getattr(turn.stream, "bot", None) or (self._app.bot if self._app else None)
        title = _derive_auto_task_title(chat.last_prompt)

        target_cid, tid, has_topic, fallback_reason = await self._create_task_destination(
            title, requested_cid=orig_cid, bot=tg_bot
        )
        try:
            # Cancel any pending inject_task before the final pre-commit check so buffered
            # messages are neither mid-flight nor stranded on the demoted session.
            pending_inject = chat.inject_task
            if pending_inject is not None and not pending_inject.done():
                pending_inject.cancel()
                try:
                    await pending_inject
                except asyncio.CancelledError:
                    pass
                except Exception as e:
                    logger.debug("Error awaiting cancelled inject_task on demotion: %s", e)
                chat.inject_task = None

            waiting_for_buttons = bool(getattr(chat, "waiting_text_for_askq", None)) or any(
                "ask_user_with_buttons" in name for name in turn.open_tools.values()
            )
            if (
                turn.finished
                or chat.demoted
                or chat.is_task
                or self._shutting_down
                or not chat.runner.is_processing
                or waiting_for_buttons
                or self._chats.get(orig_cid) is not chat
            ):
                if has_topic and tg_bot is not None:
                    await self._cleanup_unused_demote_topic(tg_bot, target_cid, tid)
                return False
        except BaseException:
            if has_topic and tg_bot is not None and not chat.demoted:
                await asyncio.shield(self._cleanup_unused_demote_topic(tg_bot, target_cid, tid))
            raise

        # --- Atomic commit (no awaits!) ---
        chat.demoted = True
        old_stream = turn.stream
        old_subagents = turn.subagents

        # Remove old (orig_cid, old_tid) restart-resume entry before mutating chat identity.
        self._remove_restart_resume_entry(chat)
        old_tid = chat.thread_id

        # Fresh General session with cleared session_id so it does not collide with the live process.
        new_general = _ChatSession(
            orig_cid,
            self.config,
            thread_id=old_tid,
            has_topic=bool(old_tid),
            is_main=True,
        )
        new_general.runner.clear_session()
        new_general.runner.model = chat.runner.model
        new_general.runner.effort = chat.runner.effort
        new_general.runner.ultracode = chat.runner.ultracode
        new_general.debounce_timeout = chat.debounce_timeout

        old_inbox = self._inbox(chat)
        new_inbox = self._inbox(new_general)
        new_inbox.recent.update(old_inbox.recent)
        old_inbox.due = None

        if chat.buffer:
            new_general.buffer.extend(chat.buffer)
            chat.buffer.clear()
        if chat.buffer_photos:
            new_general.buffer_photos.extend(chat.buffer_photos)
            chat.buffer_photos.clear()
        if chat.buffer_docs:
            new_general.buffer_docs.extend(chat.buffer_docs)
            chat.buffer_docs.clear()
        if chat.buffer_triggers:
            new_general.buffer_triggers.extend(chat.buffer_triggers)
            chat.buffer_triggers.clear()
        saved_pending_ctx = chat.pending_context
        chat.pending_context = None

        # Mutate the live General session into a Task session.
        chat.is_main = False
        chat.chat_id = target_cid
        chat.thread_id = tid
        chat.has_topic = has_topic
        chat.main_chat_id = orig_cid
        chat.title = title
        chat.fallback_reason = fallback_reason
        chat.status = "working"
        chat.status_note = ""
        chat.last_topic_title = ""

        chat.runner.session_state_path = (
            Path(self.config.work_dir) / "data" / "sessions" / f"{target_cid}_{tid}.json"
        )
        if chat.runner.session_id:
            chat.runner._save_persisted_session(chat.runner.session_id)
        chat.runner.env_overrides["TELEGRAM_CHAT_ID"] = str(target_cid)
        chat.runner.env_overrides["CLAUDE_TG_IS_TASK"] = "1"
        chat.runner.env_overrides["CLAUDE_TG_TASK_ID"] = str(tid)
        if has_topic:
            chat.runner.env_overrides["TELEGRAM_THREAD_ID"] = str(tid)
        else:
            chat.runner.env_overrides.pop("TELEGRAM_THREAD_ID", None)

        self.media.reassign_owner(
            (orig_cid, old_tid),
            (target_cid, tid),
            keep=new_general.buffer_photos + new_general.buffer_docs,
        )

        chat.record_event("DEMOTED", f"from main chat {orig_cid} after {int(elapsed_seconds)}s")
        if fallback_reason:
            chat.record_event("FALLBACK", f"background mode ({fallback_reason})")

        self._tasks[(target_cid, tid)] = chat
        self._chats[orig_cid] = new_general

        new_general.pending_handoff = self._format_demote_handoff(
            chat,
            orig_prompt=chat.last_prompt,
            partial_reply=turn.reply,
            elapsed_seconds=elapsed_seconds,
        )

        ctx = saved_pending_ctx or (type("_Ctx", (), {"bot": tg_bot})() if tg_bot is not None else None)
        if has_topic and ctx is not None:
            new_task_stream = self._new_stream(
                ctx,
                chat_id=target_cid,
                thread_id=tid,
                headless=False,
            )
        else:
            new_task_stream = _HeadlessStream(bot=tg_bot, chat_id=target_cid)

        old_chain = getattr(old_stream, "chain", None)
        new_chain = getattr(new_task_stream, "chain", None)
        if old_chain is not None and new_chain is not None:
            new_chain.model = old_chain.model
            new_chain.tool_count = old_chain.tool_count
            new_chain.activity = old_chain.activity
            new_chain.activity_since = old_chain.activity_since

        turn.stream = new_task_stream
        chat.stream = new_task_stream
        if has_topic and old_subagents is not None and tg_bot is not None:
            turn.subagents = SubagentStreamer(
                tg_bot,
                target_cid,
                message_thread_id=tid,
                work_dir=chat.work_dir,
                in_background=lambda tool_id: any(
                    t.tool_use_id == tool_id for t in chat.runner.background_tasks()
                ),
            )
        else:
            turn.subagents = None

        self._save_tasks_state()
        self._upsert_restart_resume_entry(chat)
        self._notify_bg_status(chat)

        # --- Post-commit Telegram UI & handoff ---
        if old_subagents is not None:
            try:
                await old_subagents.stop_all()
            except Exception as e:
                logger.debug("Failed stopping old subagents on demotion: %s", e)

        elapsed_label = format_elapsed(elapsed_seconds) if elapsed_seconds >= 1 else f"{elapsed_seconds:g}s"
        if has_topic:
            link = _topic_link(target_cid, tid, bot_username=self._bot_username)
            where = f"«{title}» ({link})" if link else f"«{title}» (topic #{tid})"
            notice = f"⏳ Taking longer than {elapsed_label} — moved to background task {where}."
        else:
            notice = (
                f"⏳ Taking longer than {elapsed_label} — moved to background task "
                f"«{title}» (#{tid}). I'll stay here and keep you updated."
            )

        if old_stream is not None:
            try:
                await old_stream.push_notice(notice)
                await old_stream.finalize()
            except Exception as e:
                logger.warning("Failed to finalize demoted General stream: %s", e)

        if has_topic:
            prompt_preview = (chat.last_prompt or "").strip()
            if prompt_preview and self._app is not None:
                try:
                    await self._show_in_topic(
                        chat,
                        f"📌 Task (moved from General): {prompt_preview[:3500]}",
                    )
                except (BadRequest, Forbidden) as e:
                    logger.warning("Could not post prompt to demoted topic %s: %s", tid, e)
            await self._sync_topic_title(chat, bot=tg_bot)
            if not turn.finished:
                try:
                    await new_task_stream.start()
                    if turn.reply.strip():
                        await new_task_stream.push_notice("↪️ Continued from General")
                    if chat.runner.routed_model:
                        await new_task_stream.set_model(chat.runner.routed_model)
                except Exception as e:
                    logger.warning("Could not start demoted topic stream %s: %s", tid, e)

        if ctx is not None:
            if new_general.buffer or new_general.buffer_photos or new_general.buffer_docs:
                await self._schedule_debounce(ctx, new_general)
            else:
                handoff_text = new_general.pending_handoff
                new_general.pending_handoff = ""
                trigger_id = uuid.uuid4().hex[:12]
                self.conversation_log.log_trigger(
                    handoff_text,
                    source="auto_task_handoff",
                    trigger_id=trigger_id,
                    chat_id=orig_cid,
                )
                new_general.buffer.append(_AutoTaskHandoff(handoff_text))
                new_general.buffer_triggers.append(trigger_id)
                await self._schedule_debounce(ctx, new_general)

        logger.info(
            "Auto-taskified General turn (orig_chat=%s -> task_chat=%s, thread=%s, has_topic=%s, title=%r)",
            orig_cid,
            target_cid,
            tid,
            has_topic,
            title,
        )
        return True

    async def cmd_tasks(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat = self._chat_for_update(update)
        if not chat:
            return
        tasks = self.list_tasks_data(include_closed=False)
        if not tasks:
            await self._reply_to_chat(update, context, chat, "No active tasks.")
            return
        lines = ["📋 Active tasks:"]
        for t in tasks:
            st = t.get("status") or "idle"
            icon = _TASK_STATUS_ICONS.get(st, "⚪")
            if st == "needs_input":
                detail = t["status_note"][:60]  # the icon already says that the task waits
            else:
                detail = _task_activity_text(self._tasks[(t["chat_id"], t["thread_id"])])
            act = f" — {detail}" if detail else ""
            label_id = str(t["thread_id"]) if t.get("has_topic", True) else f"bg #{t['thread_id']}"
            lines.append(f"{icon} [{label_id}] {t['title']}{act}")
        await self._reply_to_chat(update, context, chat, fit_message(lines))
