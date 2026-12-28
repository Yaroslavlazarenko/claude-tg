"""Telegram bot setup and session lookup; behaviour lives in the bot_* mixins."""
import asyncio
import contextlib
import json
import logging
import os
import signal
import time
import traceback
from pathlib import Path
from urllib.parse import quote

from telegram import Update
from telegram.error import BadRequest, NetworkError
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    TypeHandler,
    filters,
)

from .bg_status import BgStatusIndicator
from .bot_api import LocalApiMixin
from .bot_callbacks import CallbacksMixin
from .bot_commands import CommandsMixin
from .bot_maintenance import MaintenanceMixin
from .bot_messages import MessagesMixin
from .bot_restart import RestartResumeMixin, _end_tasks
from .bot_state import StateMixin
from .bot_tasks import TasksMixin
from .bot_turns import TurnsMixin
from .config import Config
from .conversation_log import ConversationLog
from .media import MediaHandler
from .message_context import _extract_thread_id, _RichMessageFilter, normalize_thread_id
from .outbox import Outbox
from .review import ReviewHandler
from .runner import ClaudeRunner
from .session import _HEADLESS_TASK_ID_BASE, _ChatSession
from .stream import TelegramStream
from .tg_send import with_retry

def _resolve_turn_state_path(work_dir: str) -> Path:
    """Resolve turn-state JSON path: env override, writable /run/claude-tg, else {work_dir}/data/turn.json."""
    override = os.environ.get("CLAUDE_TG_TURN_STATE_PATH", "").strip()
    if override:
        return Path(override)
    run_dir = Path("/run/claude-tg")
    if run_dir.is_dir() and os.access(run_dir, os.W_OK):
        return run_dir / "turn.json"
    return Path(work_dir) / "data" / "turn.json"


# Live state of the current turn, read by external watchdogs (feanor_alert.sh).
TURN_STATE_PATH = _resolve_turn_state_path(os.environ.get("CLAUDE_WORK_DIR", os.getcwd()))

logger = logging.getLogger(__name__)

_NOTICE_WAIT = 5.0  # seconds a turn waits for the notice about a new session
_ERROR_REPLY_INTERVAL = 60.0


def _format_seconds(seconds: float) -> str:
    """86400 → "24 h", 5400 → "90 min", 90 → "90 s"."""
    for size, unit in ((3600, "h"), (60, "min")):
        if seconds >= size and seconds % size == 0:
            return f"{seconds / size:.0f} {unit}"
    return f"{seconds:g} s"


class ClaudeTelegramBot(
    StateMixin,
    RestartResumeMixin,
    CommandsMixin,
    CallbacksMixin,
    MessagesMixin,
    TurnsMixin,
    MaintenanceMixin,
    TasksMixin,
    LocalApiMixin,
):
    """Main bot class — ties all components together."""

    def __init__(self, config: Config):
        self.config = config
        self.media = MediaHandler(
            upload_dir=os.path.join(config.work_dir, "claude-tg-uploads")
        )
        self.conversation_log = ConversationLog(config.work_dir)
        self.outbox = Outbox(Path(config.work_dir) / "data" / "outbox.json")
        self._app: Application | None = None
        self._background: set[asyncio.Task] = set()
        self._orphan_watcher: asyncio.Task | None = None
        self._claude_updater_task: asyncio.Task | None = None
        self._stale_session_watcher: asyncio.Task | None = None
        self._bg_status_watcher: asyncio.Task | None = None
        self._restart_resume_task: asyncio.Task | None = None
        self._update_lock = asyncio.Lock()
        self._shutting_down: bool = False
        self._error_replies: dict[int, float] = {}  # chat_id → when it was last told about an error
        self._bot_username: str = ""
        self._bot_id: int | None = None
        self._has_topics_enabled: bool | None = None
        self._allows_users_to_create_topics: bool | None = None
        self._cleared_main_tids: dict[int, int] = {}

        self._chats: dict[int, _ChatSession] = {}
        self._tasks: dict[tuple[int, int], _ChatSession] = {}
        self._main_topic_locks: dict[int, asyncio.Lock] = {}
        self._tasks_state_path = Path(config.work_dir) / "data" / "tasks.json"
        self._restart_resume_path = Path(config.work_dir) / "data" / "restart_resume.json"
        self._ui_prefs_path = Path(config.work_dir) / "data" / "ui_prefs.json"
        self._ui_prefs: dict[str, dict] = self._load_ui_prefs()
        for cid in config.get_allowed_chat_ids():
            main_tid = self.get_main_topic_id(cid)
            self._chats[cid] = _ChatSession(
                cid,
                config,
                thread_id=main_tid,
                has_topic=bool(main_tid),
                is_main=True,
            )
        self._load_tasks_state()

        # Custom commands from commands/ directory
        self._custom_commands: dict[str, str] = self._discover_custom_commands()

        # Review system
        allowed = set(config.allowed_chat_ids)
        if config.chat_id:
            allowed.add(config.chat_id)
        self.review = ReviewHandler(
            config.work_dir,
            config.chat_id,
            self.conversation_log,
            allowed_chat_ids=allowed,
        )

        # Asking queue (for ask_user_with_buttons MCP tool)
        self._asking_queue_dir = Path(config.work_dir) / "data" / "asking_queue"
        self._asking_queue_dir.mkdir(parents=True, exist_ok=True)
        self._turn_state_path = _resolve_turn_state_path(config.work_dir)
        self._bg_status = BgStatusIndicator(
            chat_id=config.chat_id,
            get_tasks=lambda: list(self._tasks.values()),
            is_main_busy=self._main_chat_is_processing,
            state_path=Path(config.work_dir) / "data" / "bg_status.json",
        )

    def _start_background(self, coro, name: str) -> asyncio.Task:
        """Start a background loop or job that is cancelled on shutdown."""
        task = asyncio.create_task(coro, name=name)
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        return task

    async def _stop_background(self) -> None:
        await _end_tasks(self._background)

    def _main_chat_is_processing(self) -> bool:
        main = self._chats.get(self.config.chat_id)
        return bool(main and main.runner.is_processing)

    def _notify_bg_status(self, chat: _ChatSession | None = None) -> None:
        if chat is not None and (not chat.is_task or chat.has_topic):
            return
        self._bg_status.notify()

    def _all_sessions(self) -> list[_ChatSession]:
        return list(self._chats.values()) + list(self._tasks.values())

    def _get_chat(self, chat_id: int | None = None, thread_id: int | None = None) -> _ChatSession:
        cid = chat_id if chat_id else self.config.chat_id
        tid = normalize_thread_id(thread_id)
        main_tid = self.get_main_topic_id(cid)
        if tid is None or (main_tid is not None and tid == main_tid):
            if cid not in self._chats:
                self._chats[cid] = _ChatSession(
                    cid,
                    self.config,
                    thread_id=main_tid,
                    has_topic=bool(main_tid),
                    is_main=True,
                )
            return self._chats[cid]
        key = (cid, tid)
        if key not in self._tasks:
            self._tasks[key] = _ChatSession(
                cid, self.config, thread_id=tid, title=f"Task {tid}"
            )
            self._save_tasks_state()
        return self._tasks[key]

    def _allocate_headless_task_id(self) -> int:
        """Allocate a unique positive task id outside typical Telegram topic ids."""
        existing = {tid for (_, tid) in self._tasks.keys()}
        existing.update(t.thread_id for t in self._tasks.values() if t.thread_id is not None)
        next_id = _HEADLESS_TASK_ID_BASE
        for tid in existing:
            if tid >= next_id:
                next_id = tid + 1
        return next_id

    def _find_task(self, thread_id: int, chat_id: int | None = None) -> _ChatSession | None:
        tid = normalize_thread_id(thread_id)
        if tid is None:
            return None
        if chat_id is not None:
            return self._tasks.get((int(chat_id), tid))
        for (_, t_id), task in self._tasks.items():
            if t_id == tid:
                return task
        return None

    @property
    def _primary_chat(self) -> _ChatSession:
        return self._get_chat(self.config.chat_id)

    # Backwards-compatible aliases to primary chat (used by unit tests & helpers)
    @property
    def runner(self) -> ClaudeRunner:
        return self._primary_chat.runner

    @property
    def _stream(self) -> TelegramStream | None:
        return self._primary_chat.stream

    @_stream.setter
    def _stream(self, value: TelegramStream | None):
        self._primary_chat.stream = value

    @property
    def _last_activity(self) -> float:
        return self._primary_chat.last_activity

    @_last_activity.setter
    def _last_activity(self, value: float):
        self._primary_chat.last_activity = value

    @property
    def _session_cost(self) -> float:
        return self._primary_chat.session_cost

    @_session_cost.setter
    def _session_cost(self, value: float):
        self._primary_chat.session_cost = value

    @property
    def _buffer(self) -> list[str]:
        return self._primary_chat.buffer

    @property
    def _buffer_photos(self) -> list[str]:
        return self._primary_chat.buffer_photos

    @property
    def _buffer_docs(self) -> list[str]:
        return self._primary_chat.buffer_docs

    @property
    def _buffer_triggers(self) -> list[str]:
        return self._primary_chat.buffer_triggers

    @property
    def _turn_triggers(self) -> list[str]:
        return self._primary_chat.turn_triggers

    @property
    def _turn_replies(self) -> list[str]:
        return self._primary_chat.turn_replies

    @_turn_replies.setter
    def _turn_replies(self, value: list[str]):
        self._primary_chat.turn_replies = value

    @property
    def _waiting_text_for_askq(self) -> str | None:
        return self._primary_chat.waiting_text_for_askq

    @_waiting_text_for_askq.setter
    def _waiting_text_for_askq(self, value: str | None):
        self._primary_chat.waiting_text_for_askq = value

    def _is_authorized(self, update: Update) -> bool:
        return bool(
            update.effective_chat
            and self.config.is_chat_allowed(update.effective_chat.id)
        )

    def _chat_for_update(self, update: Update) -> _ChatSession | None:
        if not self._is_authorized(update):
            return None
        msg = getattr(update, "effective_message", None) or getattr(update, "message", None)
        thread_id = _extract_thread_id(msg, update.effective_chat.id)
        return self._get_chat(update.effective_chat.id, thread_id=thread_id)

    def _all_buffered_media(self, keep: list[str] | None = None) -> list[str]:
        items: list[str] = list(keep or [])
        for chat in self._all_sessions():
            items.extend(chat.buffer_photos)
            items.extend(chat.buffer_docs)
        return items

    @staticmethod
    def _media_owner(chat: _ChatSession) -> tuple[int, int | None]:
        """Key under which MediaHandler files the uploads of a session."""
        return chat.chat_id, chat.thread_id

    def _forget_session(self, chat: _ChatSession, keep: list[str] | None = None) -> None:
        """Let the next turn start a new Claude session. The old process must be stopped already."""
        chat.runner.clear_session()
        # Keep files that just arrived for the upcoming turn — wiping them
        # before the new session reads them is the file-loss bug.
        self.media.cleanup(keep=self._all_buffered_media(keep=keep), owner=self._media_owner(chat))
        chat.session_cost = 0.0
        chat.pending_injections = 0
        chat.reset_deferred_done()

    async def _announce_new_session(self, chat: _ChatSession) -> None:
        text = (
            f"🆕 No messages for more than {_format_seconds(self.config.session_timeout)}, so I started "
            "a new session. Earlier messages are still in the chat history."
        )
        kwargs = {"message_thread_id": chat.thread_id} if chat.thread_id else {}
        try:
            if chat.is_main:
                await self._send_main_message(
                    self._app.bot,
                    chat.chat_id,
                    text,
                    thread_id=chat.thread_id,
                    what="new session notice",
                    disable_notification=True,
                )
            else:
                await with_retry(
                    lambda: self._app.bot.send_message(chat.chat_id, text, disable_notification=True, **kwargs),
                    what="new session notice",
                )
            self.conversation_log.log_direct(text, chat_id=chat.chat_id)
        except Exception as e:
            logger.warning("Could not announce the new session (chat=%s): %s", chat.chat_id, e)

    async def _check_session_timeout(self, chat: _ChatSession | None = None, keep: list[str] | None = None):
        """Auto-reset session if inactive too long.

        `keep` — files of the turn being started. _process_buffer clears the
        buffer before calling this, so without `keep` the photo that triggered
        the turn was deleted right before Claude read it (15.11.2026).
        """
        chat = chat or self._primary_chat
        if (
            chat.runner.session_id
            and time.time() - chat.last_activity > self.config.session_timeout
        ):
            logger.info("Session timed out for chat %s (thread=%s), resetting", chat.chat_id, chat.thread_id)
            notice = None
            if self._app and (chat.has_topic or not chat.is_task):
                notice = self._start_background(self._announce_new_session(chat), "new-session-notice")
            await chat.runner.stop()
            self._forget_session(chat, keep)
            if notice:  # it belongs above the answer, but the answer matters more
                await asyncio.wait({notice}, timeout=_NOTICE_WAIT)

    def _touch_activity(self, chat: _ChatSession | None = None):
        chat = chat or self._primary_chat
        chat.last_activity = time.time()

    # --- Live turn state for external watchdogs ---
    def _write_turn_state(self, force: bool = False, chat: _ChatSession | None = None):
        now = time.time()
        chat = chat or self._primary_chat
        if not force and now - chat.turn_state_written < 5:
            return
        chat.turn_state_written = now
        try:
            chats = self._all_sessions() or [chat]
            processing_chats = [c for c in chats if c.runner.is_processing]
            state_path = self._turn_state_path
            state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({
                "is_processing": bool(processing_chats),
                "turn_started": max((c.turn_started for c in chats), default=0.0),
                "last_event": max((c.turn_last_event for c in chats), default=0.0),
                "written": now,
            }), encoding="utf-8")
            tmp.replace(state_path)
        except Exception as e:
            logger.debug("turn state write failed: %s", e)

    def _write_receipt(self, ok: bool, chat: _ChatSession | None = None):
        """Record which triggers this processing consumed and how it ended."""
        chat = chat or self._primary_chat
        if not chat.turn_triggers:
            return
        reply = "\n\n".join(r for r in chat.turn_replies if r.strip())
        self.conversation_log.log_receipt(
            list(chat.turn_triggers), ok=ok, reply=reply, chat_id=chat.chat_id
        )
        chat.turn_triggers.clear()

    def _mark_turn_event(self, chat: _ChatSession | None = None):
        """The turn showed a sign of life (text, tool call, tool result)."""
        chat = chat or self._primary_chat
        chat.turn_last_event = time.time()
        self._write_turn_state(chat=chat)

    def _get_unseen_bus_messages(self, chat_id: int | None = None) -> str:
        """Read the message bus for anything Claude hasn't seen."""
        target_chat_id = chat_id if chat_id is not None else self.config.chat_id
        entries = self.conversation_log.get_recent(limit=50)
        unseen = []
        for entry in reversed(entries):
            entry_cid = entry.get("chat_id")
            if entry_cid is not None and entry_cid != target_chat_id:
                continue
            role = entry.get("role", "")
            if role == "assistant":
                break  # last Claude response = sync point
            if role in ("direct", "review"):
                unseen.append(entry)
        if not unseen:
            return ""
        unseen.reverse()
        prefix_map = {"direct": "📢", "review": "📋"}
        lines = []
        for e in unseen:
            p = prefix_map.get(e["role"], "•")
            lines.append(f"{p} {e.get('text', '')}")
        return "[Messages sent to TG since your last response]\n" + "\n".join(lines)

    # --- Errors ---

    def _redact(self, text: str) -> str:
        """Hide the bot token: every Telegram URL contains it, and errors may quote the URL."""
        token = self.config.bot_token
        for secret in (token, quote(token)):
            if secret:
                text = text.replace(secret, "<token>")
        return text

    async def _on_error(self, update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Log what a handler or the polling raised, and tell the user if a message got lost by it."""
        error = context.error
        short = self._redact(f"{type(error).__name__}: {error}")
        if update is None and isinstance(error, NetworkError) and not isinstance(error, BadRequest):
            logger.warning("Telegram polling failed, will retry: %s", short)
            return
        trace = "".join(traceback.format_exception(error))
        logger.error("Unhandled error, update=%s\n%s", getattr(update, "update_id", None), self._redact(trace))

        if not isinstance(update, Update) or not self._is_authorized(update):
            return
        chat_id = update.effective_chat.id
        now = time.monotonic()
        if now - self._error_replies.get(chat_id, -_ERROR_REPLY_INTERVAL) < _ERROR_REPLY_INTERVAL:
            return
        self._error_replies[chat_id] = now
        thread_id = _extract_thread_id(update.effective_message, chat_id)
        if thread_id is None:
            thread_id = self.get_main_topic_id(chat_id)
        kwargs = {"message_thread_id": thread_id} if thread_id else {}
        # In the background: Telegram may be what failed, and the next update waits for this handler
        self._start_background(
            self._send_error_reply(
                context.bot, chat_id, f"⚠️ Something went wrong while handling that: {short[:300]}", kwargs
            ),
            "error-reply",
        )

    async def _send_error_reply(self, bot, chat_id: int, text: str, kwargs: dict) -> None:
        try:
            await bot.send_message(chat_id, text, **kwargs)
        except Exception as e:
            logger.warning("Could not report an error to chat %s: %s", chat_id, self._redact(str(e)))

    # --- Shutdown ---

    def _on_stop_signal(self, app: Application) -> None:
        """SIGTERM or Ctrl+C: end the sessions first, then let PTB stop.

        systemd sends the signal to Claude at the same moment. PTB alone would reach _post_stop
        only after a last request to Telegram, and until then the running turn would fail with
        an error and not be continued after the restart.
        """
        if self._shutting_down or not app.running:
            raise SystemExit  # what PTB does with a signal
        self._shutting_down = True
        self._start_background(self._stop_app(app), "stop")

    async def _stop_app(self, app: Application) -> None:
        # Both at once: a message fetched from now on would not be answered any more
        results = await asyncio.gather(
            self._end_sessions(bot=app.bot), app.updater.stop(), return_exceptions=True
        )
        for error in results:
            if isinstance(error, BaseException):
                logger.error("Error while stopping: %s", self._redact(repr(error)))
        app.stop_running()

    # --- App setup ---

    def build_app(self) -> Application:
        """Build and configure the Telegram Application."""
        trigger_port = self.config.trigger_port

        async def _post_init(app: Application):
            self._app = app
            await self._refresh_bot_topic_info(app.bot, force=True)
            self._cleared_main_tids = {}
            if self._has_topics_enabled is True:
                for cid in self.config.get_allowed_chat_ids():
                    if cid > 0:
                        await self._ensure_main_topic(cid, bot=app.bot)
            elif self._has_topics_enabled is False:
                for cid in self.config.get_allowed_chat_ids():
                    if cid > 0:
                        stale_tid = self.get_main_topic_id(cid)
                        if stale_tid is not None:
                            self.set_main_topic_id(cid, None)
                            self._cleared_main_tids[cid] = stale_tid
            # Register bot commands menu
            commands = [
                ("clear", "New session"),
                ("compact", "Compact the context"),
                ("cancel", "Cancel the current turn"),
                ("cost", "Session cost"),
                ("model", "Switch the model"),
                ("effort", "Switch reasoning effort"),
                ("restart", "Restart the bot"),
                ("update", "Pull updates and restart"),
                ("tasks", "Active tasks (topics)"),
                ("tools", "Tool output (compact/full/off)"),
                ("review", "Review content"),
                ("sa", "Ask a subagent in parallel"),
            ]
            # Add custom commands
            for name in self._custom_commands:
                commands.append((name, f"/{name}"))
            from telegram import (
                BotCommand,
                BotCommandScopeAllChatAdministrators,
                BotCommandScopeAllGroupChats,
                BotCommandScopeAllPrivateChats,
                BotCommandScopeDefault,
            )
            bot_commands = [BotCommand(c, d) for c, d in commands]
            # Register on every global scope so stale overrides (e.g. from a
            # previous bot on the same token) never hide the menu.
            for scope in (
                BotCommandScopeDefault(),
                BotCommandScopeAllPrivateChats(),
                BotCommandScopeAllGroupChats(),
                BotCommandScopeAllChatAdministrators(),
            ):
                await app.bot.set_my_commands(bot_commands, scope=scope)
            planned_resumes = self._planned_restart_resume_keys()
            if os.environ.pop("_CLAUDE_TG_RESTARTED", None):
                restart_cid = int(os.environ.pop("_CLAUDE_TG_RESTARTED_CHAT_ID", "0") or self.config.chat_id)
                restart_tid = normalize_thread_id(int(os.environ.pop("_CLAUDE_TG_RESTARTED_THREAD_ID", "0") or 0))
                if restart_cid > 0 and restart_tid is not None and restart_tid == self._cleared_main_tids.get(restart_cid):
                    restart_tid = None
                if restart_tid is None:
                    restart_tid = self.get_main_topic_id(restart_cid)
                if (restart_cid, restart_tid) not in planned_resumes:
                    try:
                        await self._send_main_message(
                            app.bot,
                            restart_cid,
                            "✅ Restart complete.",
                            thread_id=restart_tid,
                            what="restart complete notice",
                        )
                    except Exception as e:
                        logger.warning(
                            "Failed to send restart complete notice to chat=%s thread=%s: %s",
                            restart_cid,
                            restart_tid,
                            self._redact(str(e)),
                        )
            if trigger_port:
                await self._start_trigger_server(trigger_port)
            self._orphan_watcher = self._start_background(self._watch_orphan_turns(), "orphan-turns")
            self._stale_session_watcher = self._start_background(self._watch_stale_sessions(), "stale-sessions")
            self._start_background(self.outbox.run(lambda: self._app.bot if self._app else None), "outbox")
            self._start_background(self._confirm_update_when_healthy(), "update-check")
            await self._bg_status.cleanup_stale(app.bot)
            self._bg_status_watcher = self._start_background(
                self._bg_status.run(lambda: self._app.bot if self._app else None), "bg-status"
            )
            if self.config.claude_update_interval > 0:
                self._claude_updater_task = self._start_background(self._watch_claude_updates(), "sdk-updates")
            for sig in (signal.SIGINT, signal.SIGTERM):
                with contextlib.suppress(NotImplementedError, RuntimeError):  # Windows, or not the main thread
                    asyncio.get_running_loop().add_signal_handler(sig, self._on_stop_signal, app)
            # Consume restart_resume.json only after startup succeeds so an init failure cannot drop it.
            await self._handle_restart_resume_on_init(app)

        async def _post_stop(app: Application):
            await self._end_sessions(bot=app.bot)  # Telegram can still be reached here
            await self._stop_background()
            await self._bg_status.cleanup_message(bot=app.bot, timeout=3.0)

        async def _post_shutdown(app: Application):
            # Again, because PTB skips _post_stop if the bot fails while it starts
            await self._end_sessions()
            await self._stop_background()
            # The event loop is closed next: whatever is left would be reported as destroyed
            await _end_tasks(asyncio.all_tasks())

        app = (
            Application.builder()
            .token(self.config.bot_token)
            .connect_timeout(15.0)
            .read_timeout(20.0)
            .write_timeout(20.0)
            .pool_timeout(15.0)
            .post_init(_post_init)
            .post_stop(_post_stop)
            .post_shutdown(_post_shutdown)
            .build()
        )

        app.add_error_handler(self._on_error)

        # By default PTB passes edited messages to handlers as well, with update.message = None
        new = filters.UpdateType.MESSAGE

        def on_command(name: str, callback):
            app.add_handler(CommandHandler(name, callback, filters=new))

        def on_message(kind: filters.BaseFilter, callback):
            app.add_handler(MessageHandler(new & kind, callback))

        # Commands
        on_command("clear", self.cmd_clear)
        on_command("compact", self.cmd_compact)
        on_command("cost", self.cmd_cost)
        on_command("cancel", self.cmd_cancel)
        on_command("model", self.cmd_model)
        on_command("effort", self.cmd_effort)
        on_command("restart", self.cmd_restart)
        on_command("update", self.cmd_update)
        on_command("tasks", self.cmd_tasks)
        on_command("tools", self.cmd_tools)
        on_command("sa", self.cmd_sa)

        # Custom commands (auto-discovered from {work_dir}/commands/)
        for name in self._custom_commands:
            on_command(name, self._handle_custom_command)

        # Review
        on_command("review", self.review.cmd_review)
        on_message(filters.Regex(r"^/review_\S+"), self.review.cmd_review_item)
        app.add_handler(CallbackQueryHandler(self.review.handle_callback, pattern=r"^rv:"))

        # Callbacks
        app.add_handler(
            CallbackQueryHandler(self._handle_asking_callback, pattern=r"^askq:")
        )
        app.add_handler(
            CallbackQueryHandler(self.handle_demote_callback, pattern=r"^demote:")
        )
        app.add_handler(
            CallbackQueryHandler(self.handle_cancel_callback, pattern=r"^claude_cancel(:\d+)?$")
        )
        app.add_handler(
            CallbackQueryHandler(self.handle_stop_bg_callback, pattern=r"^stop_bg:\d+$")
        )
        app.add_handler(
            CallbackQueryHandler(self.handle_tools_callback, pattern=r"^tools:")
        )
        # Stop button on a native draft — unknown to PTB, comes in api_kwargs
        app.add_handler(TypeHandler(Update, self.handle_stop_generation), group=1)

        # Forum topic status updates (manual close/reopen in Telegram)
        on_message(filters.StatusUpdate.FORUM_TOPIC_CLOSED, self.handle_forum_topic_closed)
        on_message(filters.StatusUpdate.FORUM_TOPIC_REOPENED, self.handle_forum_topic_reopened)

        # Messages (order matters: specific types before catch-all text)
        on_message(filters.PHOTO, self.handle_photo)
        # Register ANIMATION before Document.ALL: Telegram populates message.document for animations too.
        on_message(filters.ANIMATION, self.handle_animation)
        on_message(filters.VIDEO, self.handle_video)
        on_message(filters.VIDEO_NOTE, self.handle_video_note)
        on_message(filters.Document.ALL, self.handle_document)
        on_message(filters.AUDIO, self.handle_audio)
        on_message(filters.VOICE, self.handle_voice)
        on_message(filters.TEXT & ~filters.COMMAND, self.handle_text)
        # Bot API 10.3 rich_message (PTB 22.x stores it in message.api_kwargs,
        # leaving message.text=None — e.g. when forwarding a reply from another bot)
        on_message(_RichMessageFilter(), self.handle_rich_message)
        # Unknown slash commands (not ours) are forwarded to Claude as is.
        # Registered AFTER our CommandHandlers, so they still catch /clear, /review
        # and the rest, while /goal, /code-review, /loop, /schedule and any other
        # Claude Code command reaches the session (Claude Code expands it itself).
        on_message(filters.COMMAND, self.handle_text)
        # Catch-all for sticker / poll / location / contact / etc.
        # Registered last so the specific handlers above win.
        other_types = (
            filters.Sticker.ALL | filters.POLL
            | filters.LOCATION | filters.CONTACT
        )
        on_message(other_types, self.handle_other)

        # Edits only correct what Claude reads, they never run a command
        app.add_handler(MessageHandler(filters.UpdateType.EDITED_MESSAGE, self.handle_edited_message))

        return app

    def run(self):
        """Start the bot (blocking)."""
        # Cleanup leftover uploads from previous run
        self.media.cleanup_all()

        logger.info(f"Starting claude-tg, work_dir={self.config.work_dir}")
        app = self.build_app()
        app.run_polling(allowed_updates=[*Update.ALL_TYPES, "stopped_message_generation"])
