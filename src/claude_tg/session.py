"""Per-chat / per-topic session state and task constants."""
import asyncio
import time
from collections import deque
from pathlib import Path

from telegram.ext import ContextTypes

from .config import Config, DEFAULT_TASK_EVENT_MAX_CHARS
from .message_context import normalize_thread_id
from .runner import ClaudeRunner
from .stream import TelegramStream
from .turn_streams import _HeadlessStream, _LazyStream


_TASK_STATUS_ICONS = {
    "working": "🔄",
    "running": "🔄",
    "needs_input": "⏳",
    "done": "✅",
    "idle": "⚪",
    "closed": "🗄",
}
_VALID_TASK_STATUSES = {"working", "needs_input", "done", "idle", "closed"}
_TASK_EVENT_MAX_CHARS = DEFAULT_TASK_EVENT_MAX_CHARS
_MAX_TASK_REPORTS = 50
_MAX_CLOSED_TASKS = 50
_HEADLESS_TASK_ID_BASE = 900_000_001
_RESTART_RESUME_MAX_AGE_SECONDS = 15 * 60
_RESTART_RESUME_MAX_ATTEMPTS = 2
_DEFERRED_DONE_GRACE_SECONDS = 15.0
_RESTART_RESUME_DELAY_SECONDS = 1.5
MAIN_TOPIC_NAME = "💬 General"


def _topic_link(chat_id: int, thread_id: int | None, bot_username: str = "") -> str:
    """Return a clickable topic link for a supergroup or private chat topic, or empty string."""
    if not thread_id:
        return ""
    if str(chat_id).startswith("-100"):
        internal_id = str(chat_id)[4:]
        return f"https://t.me/c/{internal_id}/{thread_id}"
    if chat_id > 0 and bot_username:
        uname = bot_username.lstrip("@").strip()
        if uname:
            return f"https://t.me/{uname}/{thread_id}"
    return ""


def _format_topic_title(status: str, title: str) -> str:
    clean = (title or "Task").strip()
    icon = _TASK_STATUS_ICONS.get(status, "")
    prefix = f"{icon} " if icon and status in ("working", "running", "needs_input", "done", "closed") else ""
    max_body = 128 - len(prefix)
    return (prefix + clean[:max_body]).strip()


class _ChatSession:
    """Per-chat or per-forum-topic Claude Code session, stream, and state."""

    def __init__(
        self,
        chat_id: int,
        config: Config,
        *,
        thread_id: int | None = None,
        title: str = "",
        work_dir: str | None = None,
        has_topic: bool = True,
        main_chat_id: int | None = None,
        is_main: bool = False,
    ):
        self.chat_id = chat_id
        self.is_main: bool = bool(is_main)
        self.thread_id: int | None = normalize_thread_id(thread_id)
        self.has_topic: bool = bool(has_topic) if self.thread_id is not None else False
        self.main_chat_id: int | None = int(main_chat_id) if main_chat_id else None
        self.title: str = title
        self.work_dir: str = work_dir or config.work_dir
        self.status: str = "idle"  # idle | working | needs_input | done | closed
        self.status_note: str = ""
        self.fallback_reason: str = ""
        self.topic_deleted: bool = False
        self.last_topic_title: str = ""
        self.current_activity: str = ""
        self.activity_over: bool = False  # the tool named in current_activity has returned
        self.activity_since: float = 0.0  # monotonic start of the current step of the turn
        self.last_prompt: str = ""
        self.last_reply: str = ""
        self.recent_events: deque[str] = deque(maxlen=40)

        env_overrides: dict[str, str] = {}
        if chat_id:
            env_overrides["TELEGRAM_CHAT_ID"] = str(chat_id)
        if config.api_token:  # without it the local API is off
            env_overrides["CLAUDE_TG_TRIGGER_PORT"] = str(config.trigger_port)
            env_overrides["CLAUDE_TG_API_TOKEN"] = config.api_token

        if self.thread_id is not None and not self.is_main:
            session_state_path = Path(config.work_dir) / "data" / "sessions" / f"{chat_id}_{self.thread_id}.json"
            env_overrides["CLAUDE_TG_IS_TASK"] = "1"
            env_overrides["CLAUDE_TG_TASK_ID"] = str(self.thread_id)
            if self.has_topic:
                env_overrides["TELEGRAM_THREAD_ID"] = str(self.thread_id)
        else:
            session_state_path = Path(config.work_dir) / "data" / "sessions" / f"{chat_id}.json"
            if self.thread_id is not None and self.has_topic:
                env_overrides["TELEGRAM_THREAD_ID"] = str(self.thread_id)

        self.runner = ClaudeRunner(
            work_dir=self.work_dir,
            model=config.model,
            max_budget=config.max_budget,
            env_overrides=env_overrides or None,
            session_state_path=session_state_path,
        )
        self.stream: TelegramStream | _LazyStream | _HeadlessStream | None = None
        self.last_activity: float = time.time()
        self.session_cost: float = 0.0

        # Debounce state
        self.buffer: list[str] = []
        self.buffer_photos: list[str] = []
        self.buffer_docs: list[str] = []
        self.buffer_triggers: list[str] = []
        self.turn_triggers: list[str] = []
        self.turn_replies: list[str] = []
        self.debounce_task: asyncio.Task | None = None
        self.debounce_timeout: float = 0.5
        self.pending_context: ContextTypes.DEFAULT_TYPE | None = None

        # Mid-turn injection state
        self.inject_task: asyncio.Task | None = None
        self.pending_injections: int = 0

        # Turn state for external watchdogs (see _write_turn_state)
        self.turn_started: float = 0.0
        self.turn_last_event: float = 0.0
        self.turn_state_written: float = 0.0

        # Restart resume loop-protection counter
        self.resume_attempts: int = 0

        # Deferred task completion (waiting for background subagents / follow-up turns)
        self.deferred_task_done: bool = False
        self.deferred_done_since: float = 0.0
        self.last_result_bg_tasks: int = 0

        # Asking queue (for ask_user_with_buttons "Other" text input)
        self.waiting_text_for_askq: str | None = None

        # Auto-taskify (demotion of long-running General turns into background Tasks)
        self.demoted: bool = False
        self.pending_handoff: str = ""
        # Open "move to the background?" prompt: {"token", "turn", "message_id"}
        self.demote_prompt: dict | None = None

    def reset_deferred_done(self) -> None:
        self.deferred_task_done = False
        self.deferred_done_since = 0.0
        self.last_result_bg_tasks = 0

    @property
    def is_task(self) -> bool:
        return self.thread_id is not None and not self.is_main

    def record_event(self, kind: str, detail: str) -> None:
        if kind in ("USER", "TOOL", "SUBAGENT", "RESULT"):  # a step of the turn starts or ends
            self.activity_over = kind == "RESULT"
            self.activity_since = time.monotonic()
        ts = time.strftime("%H:%M:%S", time.gmtime())
        clean = (detail or "").replace("\n", " ").strip()[:240]
        self.recent_events.append(f"[{ts}] {kind}: {clean}" if clean else f"[{ts}] {kind}")

    def to_status_dict(self, include_events: bool = False, bot_username: str = "") -> dict:
        if self.status == "needs_input":
            effective_status = "needs_input"
        elif self.runner.is_processing or self.runner.has_active_background_tasks():
            effective_status = "working"
        else:
            effective_status = self.status
        data = {
            "chat_id": self.chat_id,
            "thread_id": self.thread_id,
            "has_topic": self.has_topic,
            "title": self.title or (f"Task {self.thread_id}" if self.is_task else "Main"),
            "work_dir": self.work_dir,
            "status": effective_status,
            "status_note": self.status_note[:300],
            "is_processing": self.runner.is_processing,
            "session_id": self.runner.session_id,
            "last_activity": self.last_activity,
            "current_activity": self.current_activity,
            "last_prompt": self.last_prompt[:500],
            "last_reply": self.last_reply[:1000],
            "session_cost_usd": round(self.session_cost, 4),
        }
        background = [
            {
                "kind": t.kind,
                "description": t.description[:200],
                "elapsed_seconds": int(time.monotonic() - t.started_at),
            }
            for t in self.runner.background_tasks()
            if t.kind == "agent" or not t.foreground  # a foreground command is the current activity
        ]
        if background:
            data["background"] = background
        if self.fallback_reason:
            data["fallback_reason"] = self.fallback_reason
        if self.has_topic:
            link = _topic_link(self.chat_id, self.thread_id, bot_username=bot_username)
            if link:
                data["topic_link"] = link
        if include_events:
            data["recent_events"] = list(self.recent_events)
        return data
