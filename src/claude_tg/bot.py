"""Telegram bot setup and session lookup; behaviour lives in the bot_* mixins."""
import asyncio
import json
import logging
import os
import time
from pathlib import Path

from telegram import Update
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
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
from .bot_restart import RestartResumeMixin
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
        self._background: list[asyncio.Task] = []
        self._orphan_watcher: asyncio.Task | None = None
        self._claude_updater_task: asyncio.Task | None = None
        self._stale_session_watcher: asyncio.Task | None = None
        self._bg_status_watcher: asyncio.Task | None = None
        self._restart_resume_task: asyncio.Task | None = None
        self._shutting_down: bool = False
        self._bot_username: str = ""
        self._bot_id: int | None = None
        self._has_topics_enabled: bool | None = None
        self._allows_users_to_create_topics: bool | None = None

        self._chats: dict[int, _ChatSession] = {}
        self._tasks: dict[tuple[int, int], _ChatSession] = {}
        self._tasks_state_path = Path(config.work_dir) / "data" / "tasks.json"
        self._restart_resume_path = Path(config.work_dir) / "data" / "restart_resume.json"
        self._ui_prefs_path = Path(config.work_dir) / "data" / "ui_prefs.json"
        self._ui_prefs: dict[str, dict] = self._load_ui_prefs()
        for cid in config.get_allowed_chat_ids():
            self._chats[cid] = _ChatSession(cid, config)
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
        """Start a background loop that is cancelled on shutdown."""
        task = asyncio.create_task(coro, name=name)
        self._background.append(task)
        return task

    async def _stop_background(self) -> None:
        tasks = [t for t in self._background if not t.done() and t is not asyncio.current_task()]
        self._background.clear()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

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
        if tid is not None:
            key = (cid, tid)
            if key not in self._tasks:
                self._tasks[key] = _ChatSession(
                    cid, self.config, thread_id=tid, title=f"Task {tid}"
                )
                self._save_tasks_state()
            return self._tasks[key]
        if cid not in self._chats:
            self._chats[cid] = _ChatSession(cid, self.config)
        return self._chats[cid]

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
            logger.info("Session timed out for chat %s, resetting", chat.chat_id)
            await chat.runner.stop()
            chat.runner.clear_session()
            # Keep files that just arrived for the upcoming turn — wiping them
            # before the new session reads them is the file-loss bug.
            self.media.cleanup(keep=self._all_buffered_media(keep=keep))
            chat.session_cost = 0.0
            chat.pending_injections = 0
            chat.reset_deferred_done()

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

    # --- App setup ---

    def build_app(self) -> Application:
        """Build and configure the Telegram Application."""
        trigger_port = self.config.trigger_port

        async def _post_init(app: Application):
            self._app = app
            await self._refresh_bot_topic_info(app.bot, force=True)
            # Register bot commands menu
            commands = [
                ("clear", "New session"),
                ("compact", "Compact the context"),
                ("cancel", "Cancel the current turn"),
                ("cost", "Session cost"),
                ("model", "Switch the model"),
                ("restart", "Restart the bot"),
                ("tasks", "Active tasks (topics)"),
                ("tools", "Tool output (compact/full/off)"),
                ("review", "Review content"),
                ("sa", "Ask a subagent in parallel"),
            ]
            # Add custom commands
            for name in self._custom_commands:
                commands.append((name, f"/{name}"))
            from telegram import BotCommand
            await app.bot.set_my_commands([BotCommand(c, d) for c, d in commands])
            resumed_keys = await self._handle_restart_resume_on_init(app)
            if os.environ.pop("_CLAUDE_TG_RESTARTED", None):
                restart_cid = int(os.environ.pop("_CLAUDE_TG_RESTARTED_CHAT_ID", "0") or self.config.chat_id)
                restart_tid = normalize_thread_id(int(os.environ.pop("_CLAUDE_TG_RESTARTED_THREAD_ID", "0") or 0))
                if (restart_cid, restart_tid) not in resumed_keys:
                    kwargs = {"message_thread_id": restart_tid} if restart_tid else {}
                    await app.bot.send_message(restart_cid, "✅ Restart complete.", **kwargs)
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

        async def _cancel_bg_status_watcher():
            if self._bg_status_watcher and not self._bg_status_watcher.done():
                self._bg_status_watcher.cancel()
                try:
                    await self._bg_status_watcher
                except asyncio.CancelledError:
                    pass

        async def _post_stop(app: Application):
            await self._save_and_mark_restarting_sessions(bot=app.bot, edit_messages=True)
            await _cancel_bg_status_watcher()
            await self._bg_status.cleanup_message(bot=app.bot, timeout=3.0)

        async def _post_shutdown(app: Application):
            await self._save_and_mark_restarting_sessions(bot=app.bot, edit_messages=False)
            await self._stop_background()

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

        # Commands
        app.add_handler(CommandHandler("clear", self.cmd_clear))
        app.add_handler(CommandHandler("compact", self.cmd_compact))
        app.add_handler(CommandHandler("cost", self.cmd_cost))
        app.add_handler(CommandHandler("cancel", self.cmd_cancel))
        app.add_handler(CommandHandler("model", self.cmd_model))
        app.add_handler(CommandHandler("effort", self.cmd_effort))
        app.add_handler(CommandHandler("restart", self.cmd_restart))
        app.add_handler(CommandHandler("tasks", self.cmd_tasks))
        app.add_handler(CommandHandler("tools", self.cmd_tools))
        app.add_handler(CommandHandler("sa", self.cmd_sa))

        # Custom commands (auto-discovered from {work_dir}/commands/)
        for name in self._custom_commands:
            app.add_handler(CommandHandler(name, self._handle_custom_command))

        # Review
        app.add_handler(CommandHandler("review", self.review.cmd_review))
        app.add_handler(MessageHandler(
            filters.Regex(r"^/review_\S+"),
            self.review.cmd_review_item,
        ))
        app.add_handler(CallbackQueryHandler(self.review.handle_callback, pattern=r"^rv:"))

        # Callbacks
        app.add_handler(
            CallbackQueryHandler(self._handle_asking_callback, pattern=r"^askq:")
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
        app.add_handler(
            MessageHandler(filters.StatusUpdate.FORUM_TOPIC_CLOSED, self.handle_forum_topic_closed)
        )
        app.add_handler(
            MessageHandler(filters.StatusUpdate.FORUM_TOPIC_REOPENED, self.handle_forum_topic_reopened)
        )

        # Messages (order matters: specific types before catch-all text)
        app.add_handler(MessageHandler(filters.PHOTO, self.handle_photo))
        app.add_handler(MessageHandler(filters.Document.ALL, self.handle_document))
        app.add_handler(MessageHandler(filters.AUDIO, self.handle_audio))
        app.add_handler(MessageHandler(filters.VOICE, self.handle_voice))
        app.add_handler(
            MessageHandler(filters.TEXT & ~filters.COMMAND, self.handle_text)
        )
        # Bot API 10.3 rich_message (PTB 22.x stores it in message.api_kwargs,
        # leaving message.text=None — e.g. when forwarding a reply from another bot)
        app.add_handler(
            MessageHandler(_RichMessageFilter(), self.handle_rich_message)
        )
        # Unknown slash commands (not ours) are forwarded to Claude as is.
        # Registered AFTER our CommandHandlers, so they still catch /clear, /review
        # and the rest, while /goal, /code-review, /loop, /schedule and any other
        # Claude Code command reaches the session (Claude Code expands it itself).
        app.add_handler(
            MessageHandler(filters.COMMAND, self.handle_text)
        )
        # Catch-all for video / animation / sticker / poll / etc.
        # Registered last so the specific handlers above win.
        other_types = (
            filters.VIDEO | filters.ANIMATION | filters.Sticker.ALL
            | filters.POLL | filters.VIDEO_NOTE
            | filters.LOCATION | filters.CONTACT
        )
        app.add_handler(MessageHandler(other_types, self.handle_other))

        return app

    def run(self):
        """Start the bot (blocking)."""
        # Cleanup leftover uploads from previous run
        self.media.cleanup_all()

        logger.info(f"Starting claude-tg, work_dir={self.config.work_dir}")
        app = self.build_app()
        app.run_polling(allowed_updates=[*Update.ALL_TYPES, "stopped_message_generation"])
