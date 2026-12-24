"""Telegram bot setup, handlers, and session management."""
import json
import uuid
import os
import signal
import sys
import time
import asyncio
import logging
from collections import deque
from pathlib import Path

from urllib.parse import parse_qs

from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.constants import MessageOriginType
from telegram.error import BadRequest, Forbidden
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    CallbackQueryHandler,
    TypeHandler,
    ContextTypes,
    filters,
)

from .config import Config, DEFAULT_TASK_EVENT_MAX_CHARS
from .runner import ClaudeRunner, EventType
from .stream import (
    TelegramStream,
    TOOL_MODES,
    TOOL_MODE_DESCRIPTIONS,
    normalize_tool_mode,
    next_tool_mode,
    tool_mode_button_label,
)
from .media import MediaHandler
from .formatter import format_tool_call, format_tool_result
from .subagent_stream import SubagentStreamer
from .conversation_log import ConversationLog
from .review import ReviewHandler
from .updater import apply_update, check_for_update
from .mcp_sync import reap_stale_or_idle_sessions
from .bg_status import BgStatusIndicator, is_active_headless_task

def _resolve_turn_state_path(work_dir: str) -> Path:
    """Resolve turn-state JSON path: env override, writable /run/claude-tg, else {work_dir}/data/turn.json."""
    override = os.environ.get("CLAUDE_TG_TURN_STATE_PATH", "").strip()
    if override:
        return Path(override)
    run_dir = Path("/run/claude-tg")
    if run_dir.is_dir() and os.access(run_dir, os.W_OK):
        return run_dir / "turn.json"
    return Path(work_dir) / "data" / "turn.json"


# Живое состояние текущего хода — читают внешние вотчдоги (feanor_alert.sh).
TURN_STATE_PATH = _resolve_turn_state_path(os.environ.get("CLAUDE_WORK_DIR", os.getcwd()))

logger = logging.getLogger(__name__)


class _LazyStream:
    """Ленивый прокси TelegramStream для «сиротских» ходов (см. _watch_orphan_turns).

    Реальное TG-сообщение создаётся только когда в ходе появился текст ответа:
    тихий ход из одних tool-call'ов (pulse/wakeup по правилам молчания) не
    оставляет в чате ничего. Tool-call'ы до первого текста буферизуются и
    доигрываются в созданное сообщение, чтобы контекст выглядел как обычно.
    """

    _TOOL_REPLAY_LIMIT = 15

    def __init__(self, factory, bot, chat_id: int, message_thread_id: int | None = None):
        self._factory = factory
        self._real: TelegramStream | None = None
        self._tool_lines: list[str] = []
        self._tool_mode_override: tuple[str, object] | None = None
        # SubagentStreamer и silence-watchdog в _stream_turn ходят в stream.bot
        # / stream.chat_id напрямую — им сообщение-плейсхолдер не нужно.
        self.bot = bot
        self.chat_id = chat_id
        self.message_thread_id = normalize_thread_id(message_thread_id)

    async def start(self):
        return None  # создание отложено до первого текста

    async def _materialize(self):
        if self._real is None:
            self._real = self._factory()
            if self._tool_mode_override is not None:
                mode, markup = self._tool_mode_override
                self._real.tool_mode = normalize_tool_mode(mode)
                self._real.chain.tool_mode = self._real.tool_mode
                if markup is not None:
                    self._real.reply_markup = markup
            await self._real.start()
            for line in self._tool_lines[-self._TOOL_REPLAY_LIMIT:]:
                await self._real.push_tool_call(line)
            self._tool_lines.clear()

    async def set_tool_mode(self, mode: str, reply_markup=None):
        if self._real is not None:
            await self._real.set_tool_mode(mode, reply_markup=reply_markup)
        else:
            self._tool_mode_override = (mode, reply_markup)

    async def push_text(self, text: str):
        if self._real is None and not text.strip():
            return
        await self._materialize()
        await self._real.push_text(text)

    async def push_tool_call(self, line: str):
        if self._real is not None:
            await self._real.push_tool_call(line)
        else:
            self._tool_lines.append(line)

    async def push_tool_result(self, html: str):
        if self._real is not None:
            await self._real.push_tool_result(html)

    async def start_new_message(self):
        if self._real is not None:
            await self._real.start_new_message()

    async def finalize(self, footer: str = "", cancelled: bool = False):
        if self._real is not None:
            await self._real.finalize(footer=footer, cancelled=cancelled)

    def owns_draft(self, draft_id) -> bool:
        return self._real is not None and self._real.owns_draft(draft_id)


class _HeadlessStream:
    """No-op stream for background tasks without a Telegram Forum Topic.

    Implements the same async interface as TelegramStream/_LazyStream so
    _process_buffer and _stream_turn still collect replies, activity, cost,
    logs, and wake the main chat — without emitting messages, drafts,
    subagent progress messages, or silence pulses into the main chat.
    """

    def __init__(self, bot=None, chat_id: int = 0, message_thread_id: int | None = None):
        self.bot = bot
        self.chat_id = chat_id
        self.message_thread_id = None
        self.current_message_id: int | None = None
        self._current_msg = None
        self._first_msg = None
        self.chain = None
        self.is_headless = True

    async def start(self):
        return None

    async def set_tool_mode(self, mode: str, reply_markup=None):
        return None

    async def push_text(self, text: str):
        return None

    async def push_tool_call(self, line: str):
        return None

    async def push_tool_result(self, html: str):
        return None

    async def start_new_message(self):
        return None

    async def finalize(self, footer: str = "", cancelled: bool = False):
        return None

    def owns_draft(self, draft_id) -> bool:
        return False


def _format_forward_origin(message) -> str | None:
    """Describe where a forwarded message came from, or None if not forwarded.

    Telegram strips the original `text`/`caption` of a forwarded post and
    delivers it on the user's incoming message — but without provenance
    Feanor can't tell the post apart from the user's own words. This adds
    an explicit prefix so Claude sees: "📨 Переслано из «X»: …".
    """
    origin = getattr(message, "forward_origin", None)
    if origin is not None:
        t = origin.type
        if t == MessageOriginType.USER:
            u = origin.sender_user
            who = u.full_name or u.username or "user"
            return f"📨 Переслано от {who}"
        if t == MessageOriginType.HIDDEN_USER:
            return f"📨 Переслано от {origin.sender_user_name}"
        if t == MessageOriginType.CHAT:
            c = origin.sender_chat
            return f"📨 Переслано из «{c.title or c.username or 'chat'}»"
        if t == MessageOriginType.CHANNEL:
            c = origin.chat
            title = c.title or c.username or "channel"
            mid = origin.message_id
            if c.username and mid:
                return f"📨 Переслано из канала «{title}» (https://t.me/{c.username}/{mid})"
            return f"📨 Переслано из канала «{title}»"
        return "📨 Переслано"
    # Legacy fallback (pre-PTB-22 wire format, defensive)
    if getattr(message, "forward_from", None):
        u = message.forward_from
        return f"📨 Переслано от {u.full_name or u.username or 'user'}"
    if getattr(message, "forward_from_chat", None):
        c = message.forward_from_chat
        return f"📨 Переслано из «{c.title or c.username or 'chat'}»"
    if getattr(message, "forward_sender_name", None):
        return f"📨 Переслано от {message.forward_sender_name}"
    return None


_REPLY_TEXT_MAX_CHARS = 1500
_REPLY_PARENT_WITH_QUOTE_MAX_CHARS = 400
_QUOTE_TEXT_MAX_CHARS = 1500


def _truncate_reply_text(text: str, limit: int) -> str:
    clean = (text or "").strip()
    if len(clean) <= limit:
        return clean
    return clean[:limit].rstrip() + "…"


def _format_user_label(user) -> str:
    name = getattr(user, "full_name", None) or getattr(user, "first_name", None) or ""
    username = getattr(user, "username", None)
    if name and username:
        return f"{name} (@{username})"
    if name:
        return name
    if username:
        return f"@{username}"
    return "user"


def _format_origin_label(origin) -> str:
    if origin is None:
        return "external chat"
    t = getattr(origin, "type", None)
    if t == MessageOriginType.USER:
        u = getattr(origin, "sender_user", None)
        return _format_user_label(u) if u is not None else "user"
    if t == MessageOriginType.HIDDEN_USER:
        return getattr(origin, "sender_user_name", None) or "hidden user"
    if t == MessageOriginType.CHAT:
        c = getattr(origin, "sender_chat", None)
        if c is None:
            return "chat"
        title = getattr(c, "title", None)
        username = getattr(c, "username", None)
        if title:
            return f"chat «{title}»"
        if username:
            return f"@{username}"
        return "chat"
    if t == MessageOriginType.CHANNEL:
        c = getattr(origin, "chat", None)
        if c is None:
            return "channel"
        title = getattr(c, "title", None) or getattr(c, "username", None) or "channel"
        username = getattr(c, "username", None)
        mid = getattr(origin, "message_id", None)
        if username and mid:
            return f"channel «{title}» (https://t.me/{username}/{mid})"
        return f"channel «{title}»"
    return "external chat"


def _format_reply_sender(reply_msg, *, bot_id: int | None = None) -> str:
    from_user = getattr(reply_msg, "from_user", None)
    if from_user is not None:
        uid = getattr(from_user, "id", None)
        is_bot = bool(getattr(from_user, "is_bot", False))
        if isinstance(bot_id, int) and not isinstance(bot_id, bool):
            if uid == bot_id:
                return "your previous message"
        elif is_bot:
            return "your previous message"
        label = _format_user_label(from_user)
        if label == "user" and is_bot:
            return "bot"
        return label
    sender_chat = getattr(reply_msg, "sender_chat", None)
    if sender_chat is not None:
        title = getattr(sender_chat, "title", None)
        username = getattr(sender_chat, "username", None)
        if title and username:
            return f"{title} (@{username})"
        if title:
            return title
        if username:
            return f"@{username}"
        return "chat"
    return "message"


def _describe_message_media(obj) -> list[str]:
    if obj is None:
        return []
    items: list[str] = []
    if getattr(obj, "photo", None):
        items.append("photo")
    animation = getattr(obj, "animation", None)
    if animation is not None:
        fname = getattr(animation, "file_name", None)
        items.append(f"animation/GIF: {fname}" if fname else "animation/GIF")
    doc = getattr(obj, "document", None)
    if doc is not None and animation is None:
        fname = getattr(doc, "file_name", None)
        items.append(f"document: {fname}" if fname else "document")
    voice = getattr(obj, "voice", None)
    if voice is not None:
        dur = getattr(voice, "duration", None)
        items.append(f"voice, {dur}s" if isinstance(dur, int) and dur > 0 else "voice")
    audio = getattr(obj, "audio", None)
    if audio is not None:
        hint_parts = [p for p in (getattr(audio, "performer", None), getattr(audio, "title", None)) if p]
        hint = " — ".join(hint_parts) or getattr(audio, "file_name", None)
        items.append(f"audio: {hint}" if hint else "audio")
    video = getattr(obj, "video", None)
    if video is not None:
        fname = getattr(video, "file_name", None)
        items.append(f"video: {fname}" if fname else "video")
    if getattr(obj, "video_note", None) is not None:
        items.append("video note")
    sticker = getattr(obj, "sticker", None)
    if sticker is not None:
        emoji = getattr(sticker, "emoji", None)
        items.append(f"sticker {emoji}" if emoji else "sticker")
    poll = getattr(obj, "poll", None)
    if poll is not None:
        q = getattr(poll, "question", None)
        items.append(f"poll: {q}" if q else "poll")
    venue = getattr(obj, "venue", None)
    if venue is not None:
        vt = " · ".join(x for x in (getattr(venue, "title", None), getattr(venue, "address", None)) if x)
        items.append(f"venue: {vt}" if vt else "venue")
    elif getattr(obj, "location", None) is not None:
        loc = obj.location
        lat = getattr(loc, "latitude", None)
        lon = getattr(loc, "longitude", None)
        if isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
            items.append(f"location {lat:.5f},{lon:.5f}")
        else:
            items.append("location")
    contact = getattr(obj, "contact", None)
    if contact is not None:
        cname = " ".join(p for p in (getattr(contact, "first_name", None), getattr(contact, "last_name", None)) if p)
        items.append(f"contact: {cname}" if cname else "contact")
    if getattr(obj, "story", None) is not None:
        items.append("story")
    if getattr(obj, "paid_media", None) is not None:
        items.append("paid media")
    checklist = getattr(obj, "checklist", None)
    if checklist is not None:
        title = getattr(checklist, "title", None)
        items.append(f"checklist: {title}" if title else "checklist")
    lpo = getattr(obj, "link_preview_options", None)
    if lpo is not None:
        url = getattr(lpo, "url", None)
        if isinstance(url, str) and url.strip():
            items.append(f"link: {url.strip()}")
    return items


def _is_implicit_topic_parent(message, reply_msg, *, has_quote: bool, has_external: bool) -> bool:
    """Return True if reply_to_message is Telegram's implicit forum-topic root service message."""
    if reply_msg is None:
        return False
    is_topic_service = any(
        getattr(reply_msg, attr, None) is not None
        for attr in (
            "forum_topic_created",
            "general_forum_topic_hidden",
            "general_forum_topic_unhidden",
            "forum_topic_closed",
            "forum_topic_reopened",
        )
    )
    thread_id = getattr(message, "message_thread_id", None)
    reply_id = getattr(reply_msg, "message_id", None)
    is_thread_root = (
        isinstance(thread_id, int)
        and not isinstance(thread_id, bool)
        and isinstance(reply_id, int)
        and not isinstance(reply_id, bool)
        and reply_id == thread_id
    )
    if not (is_topic_service or is_thread_root):
        return False
    # If this message is an external_reply, Telegram's topic parent is still implicit.
    if has_external:
        return True
    # Otherwise, skip the implicit topic root unless the user explicitly quoted it.
    return not has_quote


def _format_reply_context(message, *, bot_id: int | None = None) -> str | None:
    """Extract reply_to_message, quote (TextQuote), and external_reply context.

    Returns a bracketed prefix string for Claude, or None if the message is not
    a reply/quote (ignoring Telegram's implicit forum-topic parent pseudo-reply).
    """
    if message is None:
        return None

    quote_obj = getattr(message, "quote", None)
    raw_quote = getattr(quote_obj, "text", None) if quote_obj is not None else None
    quote_clean = raw_quote.strip() if isinstance(raw_quote, str) and raw_quote.strip() else ""
    quote_text = _truncate_reply_text(quote_clean, _QUOTE_TEXT_MAX_CHARS) if quote_clean else ""

    ext_reply = getattr(message, "external_reply", None)
    reply_msg = getattr(message, "reply_to_message", None)
    if _is_implicit_topic_parent(
        message,
        reply_msg,
        has_quote=bool(quote_text),
        has_external=ext_reply is not None,
    ):
        reply_msg = None

    if reply_msg is None and ext_reply is None and not quote_text:
        return None

    sections: list[str] = []
    if ext_reply is not None:
        origin_label = _format_origin_label(getattr(ext_reply, "origin", None))
        media_items = _describe_message_media(ext_reply)
        media_suffix = f" ({', '.join(media_items)})" if media_items else ""
        sections.append(f"[Replying to external message from {origin_label}{media_suffix}]")
    elif reply_msg is not None:
        sender = _format_reply_sender(reply_msg, bot_id=bot_id)
        media_items = _describe_message_media(reply_msg)
        media_suffix = f" ({', '.join(media_items)})" if media_items else ""
        raw_parent = (
            getattr(reply_msg, "text", None)
            or getattr(reply_msg, "caption", None)
            or _extract_rich_text(reply_msg)
            or ""
        )
        parent_clean = raw_parent.strip() if isinstance(raw_parent, str) else ""
        if quote_text:
            if not parent_clean or parent_clean == quote_clean:
                sections.append(f"[Replying to {sender}{media_suffix}]")
            else:
                parent_brief = _truncate_reply_text(parent_clean, _REPLY_PARENT_WITH_QUOTE_MAX_CHARS)
                sections.append(f"[Replying to {sender}{media_suffix}: {parent_brief}]")
        elif parent_clean:
            parent_text = _truncate_reply_text(parent_clean, _REPLY_TEXT_MAX_CHARS)
            sections.append(f"[Replying to {sender}{media_suffix}:\n{parent_text}]")
        else:
            sections.append(f"[Replying to {sender}{media_suffix}]")

    if quote_text:
        sections.append(f'[Quoted excerpt: "{quote_text}"]')

    return "\n".join(sections)


def _extract_rich_blocks(node) -> list[str]:
    """Recursively collect plain text from structured rich_message payloads."""
    out: list[str] = []
    if isinstance(node, str):
        if node.strip():
            out.append(node)
    elif isinstance(node, list):
        for item in node:
            out.extend(_extract_rich_blocks(item))
    elif isinstance(node, dict):
        for key in ("markdown", "text", "plain_text", "html", "code", "caption", "title"):
            val = node.get(key)
            if isinstance(val, str) and val.strip():
                out.append(val)
                return out
        for key in ("blocks", "content", "items", "rows", "cells", "children", "header", "body", "elements"):
            if key in node:
                out.extend(_extract_rich_blocks(node[key]))
    return out


def _extract_rich_text(message) -> str | None:
    """Extract text/markdown from a Bot API 10.3 incoming `rich_message`.

    PTB 22.x does not know `rich_message`, so it lands in `message.api_kwargs`.
    Returns extracted text, or None if the message has no `rich_message` payload.
    """
    rich = (getattr(message, "api_kwargs", None) or {}).get("rich_message")
    if rich is None:
        return None
    if isinstance(rich, str):
        return rich.strip() or "[rich_message]"
    if isinstance(rich, dict):
        for key in ("markdown", "text", "plain_text", "html"):
            val = rich.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        parts = _extract_rich_blocks(rich)
        if parts:
            return "\n".join(parts).strip()
        return f"[rich_message: {json.dumps(rich, ensure_ascii=False)[:1000]}]"
    return str(rich).strip() or "[rich_message]"


class _RichMessageFilter(filters.MessageFilter):
    """Matches incoming Bot API 10.3 `rich_message` updates missing `message.text`."""

    name = "filters.RICH_MESSAGE"

    def filter(self, message) -> bool:
        if message is None or getattr(message, "text", None):
            return False
        api_kwargs = getattr(message, "api_kwargs", None) or {}
        return api_kwargs.get("rich_message") is not None


def normalize_thread_id(thread_id: int | None) -> int | None:
    """Normalize Telegram forum thread_id (General topic 1/0/None -> None)."""
    if not thread_id:
        return None
    tid = int(thread_id)
    return None if tid <= 1 else tid


def _extract_thread_id(message, chat_id: int | None = None) -> int | None:
    """Extract normalized forum topic thread_id from a Telegram message."""
    if message is None:
        return None
    raw_tid = getattr(message, "message_thread_id", None)
    cid = chat_id if chat_id is not None else getattr(message, "chat_id", None)
    if raw_tid and (getattr(message, "is_topic_message", False) or (cid is not None and cid < 0)):
        return normalize_thread_id(raw_tid)
    return None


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
    ):
        self.chat_id = chat_id
        self.thread_id: int | None = normalize_thread_id(thread_id)
        self.has_topic: bool = bool(has_topic) if self.thread_id is not None else False
        self.title: str = title
        self.work_dir: str = work_dir or config.work_dir
        self.status: str = "idle"  # idle | working | needs_input | done | closed
        self.status_note: str = ""
        self.fallback_reason: str = ""
        self.topic_deleted: bool = False
        self.last_topic_title: str = ""
        self.current_activity: str = ""
        self.last_prompt: str = ""
        self.last_reply: str = ""
        self.recent_events: deque[str] = deque(maxlen=40)

        env_overrides: dict[str, str] = {}
        if chat_id:
            env_overrides["TELEGRAM_CHAT_ID"] = str(chat_id)
        if config.trigger_port:
            env_overrides["CLAUDE_TG_TRIGGER_PORT"] = str(config.trigger_port)

        if self.thread_id is not None:
            session_state_path = Path(config.work_dir) / "data" / "sessions" / f"{chat_id}_{self.thread_id}.json"
            env_overrides["CLAUDE_TG_IS_TASK"] = "1"
            env_overrides["CLAUDE_TG_TASK_ID"] = str(self.thread_id)
            if self.has_topic:
                env_overrides["TELEGRAM_THREAD_ID"] = str(self.thread_id)
        else:
            session_state_path = Path(config.work_dir) / "data" / "sessions" / f"{chat_id}.json"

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

        # Состояние хода для внешних вотчдогов (см. _write_turn_state)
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

    def reset_deferred_done(self) -> None:
        self.deferred_task_done = False
        self.deferred_done_since = 0.0
        self.last_result_bg_tasks = 0

    @property
    def is_task(self) -> bool:
        return self.thread_id is not None

    def record_event(self, kind: str, detail: str) -> None:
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
            "title": self.title or (f"Task {self.thread_id}" if self.thread_id else "Main"),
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
        if self.fallback_reason:
            data["fallback_reason"] = self.fallback_reason
        if self.has_topic:
            link = _topic_link(self.chat_id, self.thread_id, bot_username=bot_username)
            if link:
                data["topic_link"] = link
        if include_events:
            data["recent_events"] = list(self.recent_events)
        return data


class ClaudeTelegramBot:
    """Main bot class — ties all components together."""

    def __init__(self, config: Config):
        self.config = config
        self.media = MediaHandler(
            upload_dir=os.path.join(config.work_dir, "claude-tg-uploads")
        )
        self.conversation_log = ConversationLog(config.work_dir)
        self._app: Application | None = None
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

    def _main_chat_is_processing(self) -> bool:
        main = self._chats.get(self.config.chat_id)
        return bool(main and main.runner.is_processing)

    def _notify_bg_status(self, chat: _ChatSession | None = None) -> None:
        if chat is not None and (not chat.is_task or chat.has_topic):
            return
        self._bg_status.notify()

    def _load_ui_prefs(self) -> dict[str, dict]:
        if not self._ui_prefs_path.is_file():
            return {}
        try:
            data = json.loads(self._ui_prefs_path.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning("Failed to load UI prefs from %s: %s", self._ui_prefs_path, e)
            return {}
        return data if isinstance(data, dict) else {}

    def _save_ui_prefs(self) -> None:
        try:
            self._ui_prefs_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._ui_prefs_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self._ui_prefs, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self._ui_prefs_path)
        except Exception as e:
            logger.warning("Failed to save UI prefs to %s: %s", self._ui_prefs_path, e)

    def get_tool_mode(self, chat_id: int) -> str:
        """Return effective tool display mode for chat_id ('compact', 'full', or 'off')."""
        entry = self._ui_prefs.get(str(chat_id))
        if isinstance(entry, dict):
            raw = (entry.get("tool_mode") or "").strip().lower()
            if raw in TOOL_MODES:
                return raw
        return normalize_tool_mode(getattr(self.config, "tool_mode", "compact"))

    def set_tool_mode(self, chat_id: int, mode: str) -> str:
        """Persist tool display mode for chat_id and return the normalized mode."""
        normalized = normalize_tool_mode(mode)
        key = str(chat_id)
        entry = self._ui_prefs.get(key)
        if not isinstance(entry, dict):
            entry = {}
        entry["tool_mode"] = normalized
        self._ui_prefs[key] = entry
        self._save_ui_prefs()
        return normalized

    def _stream_keyboard(self, chat_id: int) -> InlineKeyboardMarkup:
        mode = self.get_tool_mode(chat_id)
        return InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("🛑 Cancel", callback_data="claude_cancel"),
                    InlineKeyboardButton(
                        tool_mode_button_label(mode),
                        callback_data=f"tools:toggle:{chat_id}",
                    ),
                ]
            ]
        )

    @staticmethod
    def _tools_selector_text(mode: str) -> str:
        norm = normalize_tool_mode(mode)
        desc = TOOL_MODE_DESCRIPTIONS[norm]
        return f"🛠 Режим вывода тулов: {norm} — {desc}\n\nВыбери режим или используй /tools [compact|full|off]"

    @staticmethod
    def _tools_selector_keyboard(current_mode: str) -> InlineKeyboardMarkup:
        cur = normalize_tool_mode(current_mode)
        buttons = []
        for mode in TOOL_MODES:
            label = tool_mode_button_label(mode)
            if mode == cur:
                label = f"✓ {label}"
            buttons.append(InlineKeyboardButton(label, callback_data=f"tools:set:{mode}"))
        return InlineKeyboardMarkup([buttons])

    def _load_tasks_state(self) -> None:
        if not self._tasks_state_path.is_file():
            return
        try:
            items = json.loads(self._tasks_state_path.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning("Failed to load tasks state: %s", e)
            return
        if not isinstance(items, list):
            return
        for item in items:
            try:
                cid = int(item["chat_id"])
                tid = normalize_thread_id(item.get("thread_id"))
                if not tid:
                    continue
                session = _ChatSession(
                    cid,
                    self.config,
                    thread_id=tid,
                    title=str(item.get("title") or ""),
                    work_dir=item.get("work_dir") or self.config.work_dir,
                    has_topic=bool(item.get("has_topic", True)),
                )
                saved_status = str(item.get("status") or "idle")
                if saved_status in ("running", "working"):
                    saved_status = "idle"
                session.status = saved_status
                session.status_note = str(item.get("status_note") or "")
                session.fallback_reason = str(item.get("fallback_reason") or "")
                session.topic_deleted = bool(item.get("topic_deleted", False))
                session.last_prompt = str(item.get("last_prompt") or "")
                session.last_reply = str(item.get("last_reply") or "")
                session.last_activity = float(item.get("last_activity") or time.time())
                self._tasks[(cid, tid)] = session
            except Exception as e:
                logger.warning("Skipping invalid task state entry %r: %s", item, e)
        self._prune_closed_tasks()

    def _prune_closed_tasks(self, max_closed: int = _MAX_CLOSED_TASKS) -> int:
        """Keep at most max_closed most recent closed tasks in memory."""
        if max_closed < 0:
            return 0
        closed_items = [
            (idx, key, task)
            for idx, (key, task) in enumerate(self._tasks.items())
            if task.status == "closed"
            and not task.runner.is_processing
            and task.debounce_task is None
            and task.inject_task is None
        ]
        if len(closed_items) <= max_closed:
            return 0
        closed_items.sort(key=lambda item: (item[2].last_activity, item[0]), reverse=True)
        to_remove = closed_items[max_closed:]
        for _, key, _ in to_remove:
            self._tasks.pop(key, None)
        return len(to_remove)

    def _save_tasks_state(self) -> None:
        try:
            self._prune_closed_tasks()
            self._tasks_state_path.parent.mkdir(parents=True, exist_ok=True)
            data = []
            for t in self._tasks.values():
                entry = {
                    "chat_id": t.chat_id,
                    "thread_id": t.thread_id,
                    "has_topic": t.has_topic,
                    "title": t.title,
                    "work_dir": t.work_dir,
                    "status": "idle" if t.status in ("running", "working") else t.status,
                    "status_note": t.status_note[:300],
                    "last_prompt": t.last_prompt[:500],
                    "last_reply": t.last_reply[:1000],
                    "last_activity": t.last_activity,
                }
                if t.fallback_reason:
                    entry["fallback_reason"] = t.fallback_reason
                if t.topic_deleted:
                    entry["topic_deleted"] = True
                data.append(entry)
            tmp = self._tasks_state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self._tasks_state_path)
        except Exception as e:
            logger.warning("Failed to save tasks state: %s", e)

    # --- Restart resume state (auto-continue & Cancel button cleanup) ---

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
        note = "♻️ Бот перезапускается — продолжу после старта..."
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
            "[RESTART RESUME] Бот был перезапущен во время выполнения твоего предыдущего хода."
        ]
        if activity:
            parts.append(f"Последнее действие до рестарта: {activity}")
        if last_prompt:
            parts.append(f"Предыдущий запрос (начало): {last_prompt[:300]}")
        parts.append(
            "Инструкция: Проверь результат последнего действия (например, что сервис поднялся, "
            "команды/тесты завершились) и коротко отчитайся пользователю или продолжи прерванную задачу. "
            "НЕ вызывай `systemctl restart` / перезапуск бота повторно!"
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
                    "♻️ Прервано перезапуском",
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

    # --- Живое состояние хода для внешних вотчдогов ---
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
        """Ход подал признак жизни (текст, вызов инструмента, результат)."""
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

    # --- Commands ---

    async def cmd_clear(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat = self._chat_for_update(update)
        if not chat:
            return
        await chat.runner.stop()
        chat.runner.clear_session()
        self.media.cleanup(keep=self._all_buffered_media())
        chat.session_cost = 0.0
        chat.pending_injections = 0
        chat.reset_deferred_done()
        await update.message.reply_text("🆕 Session cleared.")

    async def cmd_compact(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat = self._chat_for_update(update)
        if not chat:
            return
        if chat.runner.is_processing:
            await update.message.reply_text("⚠️ Claude is busy. Use /cancel first.")
            return
        chat.buffer.append("/compact")
        await self._process_buffer(context, chat)

    async def cmd_cost(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat = self._chat_for_update(update)
        if not chat:
            return
        await update.message.reply_text(
            f"💰 Session cost: ${chat.session_cost:.4f}"
        )

    async def cmd_cancel(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat = self._chat_for_update(update)
        if not chat:
            return
        if not chat.runner.is_processing:
            await update.message.reply_text("Nothing running.")
            return
        await chat.runner.cancel()
        chat.reset_deferred_done()
        if chat.stream:
            await chat.stream.finalize(cancelled=True)
            chat.stream = None
        await update.message.reply_text("🛑 Cancelled.")

    async def cmd_sa(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat = self._chat_for_update(update)
        if not chat:
            return
        question = " ".join(context.args).strip()
        if not question:
            await update.message.reply_text("Usage: /sa <вопрос> — субагент параллельно текущей работе")
            return
        prompt = (
            "⚡ Параллельная задача через субагента. Запусти ОТДЕЛЬНОГО субагента "
            "(Task, subagent_type general-purpose) на вопрос ниже — НЕ прерывая и не "
            "дожидаясь текущей работы, пусть работает параллельно. Когда субагент вернёт — "
            "пришли результат отдельным сообщением.\n\nВопрос: " + question
        )
        chat.buffer.append(prompt)
        await self._schedule_debounce(context, chat)
        await update.message.reply_text(f"🤖 Субагент запущен параллельно: {question[:60]}")

    async def cmd_model(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat = self._chat_for_update(update)
        if not chat:
            return
        if not context.args:
            current = chat.runner.model or "default"
            await update.message.reply_text(f"Current model: {current}\nUsage: /model <name>")
            return
        chat.runner.model = context.args[0]
        # Stop process so next run() starts with the new model
        if chat.runner.is_processing:
            await chat.runner.cancel()
            chat.reset_deferred_done()
            if chat.stream:
                await chat.stream.finalize(cancelled=True)
                chat.stream = None
        elif chat.runner.process_alive:
            await chat.runner.stop()
            chat.reset_deferred_done()
        await update.message.reply_text(f"Model set to: {chat.runner.model}")

    async def cmd_tools(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Show or set tool call output mode (compact / full / off)."""
        chat = self._chat_for_update(update)
        if not chat:
            return
        chat_id = chat.chat_id
        if not context.args:
            mode = self.get_tool_mode(chat_id)
            await update.message.reply_text(
                self._tools_selector_text(mode),
                reply_markup=self._tools_selector_keyboard(mode),
            )
            return
        arg = context.args[0].strip().lower()
        if arg not in TOOL_MODES:
            await update.message.reply_text(
                f"Неизвестный режим '{arg}'. Доступно: /tools [compact|full|off]"
            )
            return
        mode = self.set_tool_mode(chat_id, arg)
        if chat.stream is not None and hasattr(chat.stream, "set_tool_mode"):
            await chat.stream.set_tool_mode(mode, reply_markup=self._stream_keyboard(chat_id))
        await update.message.reply_text(
            self._tools_selector_text(mode),
            reply_markup=self._tools_selector_keyboard(mode),
        )

    async def cmd_effort(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Set reasoning effort for the headless claude session."""
        chat = self._chat_for_update(update)
        if not chat:
            return
        levels = {"low", "medium", "high", "xhigh", "max"}
        if not context.args:
            current = "ultracode" if chat.runner.ultracode else (
                chat.runner.effort or "default (settings.json)")
            await update.message.reply_text(
                f"Current effort: {current}\n"
                f"Usage: /effort <low|medium|high|xhigh|max|ultracode>"
            )
            return
        level = context.args[0].lower()
        if level == "ultracode":
            chat.runner.ultracode = True
            chat.runner.effort = None
            reply = "Effort set to: ultracode (xhigh + dynamic workflows; applies on next message)"
        elif level in levels:
            chat.runner.ultracode = False
            chat.runner.effort = level
            reply = f"Effort set to: {level} (applies on next message)"
        else:
            await update.message.reply_text(
                f"Unknown effort '{level}'. Choose: "
                + ", ".join(sorted(levels)) + ", ultracode"
            )
            return
        # Stop process so next run() starts with the new effort
        if chat.runner.is_processing:
            await chat.runner.cancel()
            chat.reset_deferred_done()
            if chat.stream:
                await chat.stream.finalize(cancelled=True)
                chat.stream = None
        elif chat.runner.process_alive:
            await chat.runner.stop()
            chat.reset_deferred_done()
        await update.message.reply_text(reply)

    async def cmd_restart(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat = self._chat_for_update(update)
        if not chat:
            return
        await self._save_and_mark_restarting_sessions(
            bot=getattr(context, "bot", None), edit_messages=True
        )
        await self._bg_status.cleanup_message(bot=getattr(context, "bot", None), timeout=2.0)
        for c in list(self._all_sessions()):
            c.reset_deferred_done()
            if c.runner.is_processing:
                await c.runner.cancel()
                c.stream = None
            elif c.runner.process_alive:
                await c.runner.stop()
        await update.message.reply_text("🔄 Restarting bot...")
        os.environ["_CLAUDE_TG_RESTARTED"] = "1"
        os.environ["_CLAUDE_TG_RESTARTED_CHAT_ID"] = str(chat.chat_id)
        if chat.thread_id:
            os.environ["_CLAUDE_TG_RESTARTED_THREAD_ID"] = str(chat.thread_id)
        else:
            os.environ.pop("_CLAUDE_TG_RESTARTED_THREAD_ID", None)
        os.execv(sys.executable, [sys.executable] + sys.argv)

    # --- Custom commands (from {work_dir}/commands/ directory) ---

    async def _handle_custom_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Run a script from commands/ directory and send output to Telegram."""
        if not self._is_authorized(update):
            return

        cmd = update.message.text.split()[0].lstrip("/")
        args = update.message.text.split()[1:]
        script = self._custom_commands.get(cmd)
        logger.info("Custom command /%s -> %s", cmd, script)
        if not script:
            return

        try:
            proc = await asyncio.create_subprocess_exec(
                script, *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=self.config.work_dir,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=30)
        except asyncio.TimeoutError:
            await update.message.reply_text(f"⏱ /{cmd} timed out (30s)")
            return
        except Exception as e:
            await update.message.reply_text(f"❌ /{cmd} error: {str(e)[:200]}")
            return

        output = stdout.decode(errors="replace")
        lines = output.split("\n")
        text_lines = []
        photos = []

        for line in lines:
            if line.startswith("PHOTO:"):
                photos.append(line[6:].strip())
            else:
                text_lines.append(line)

        text = "\n".join(text_lines).strip()
        logger.info("Custom command /%s rc=%s out=%d err=%d", cmd, proc.returncode, len(text), len(stderr))
        if not text and not photos:
            # Пустой вывод раньше уходил в тишину: Даня видел «ничего не пришло».
            err = stderr.decode(errors="replace").strip()[-800:]
            text = f"⚠️ /{cmd}: пустой вывод (rc={proc.returncode})" + (f"\n{err}" if err else "")
        if text:
            # Split into 4096-char chunks for Telegram limit
            for i in range(0, len(text), 4096):
                await update.message.reply_text(text[i : i + 4096])

        for photo_path in photos:
            if os.path.isfile(photo_path):
                with open(photo_path, "rb") as f:
                    await update.message.reply_photo(photo=f)

    def _discover_custom_commands(self) -> dict[str, str]:
        """Scan {work_dir}/commands/ for executable scripts."""
        cmd_dir = os.path.join(self.config.work_dir, "commands")
        commands = {}
        if not os.path.isdir(cmd_dir):
            return commands
        for entry in sorted(os.listdir(cmd_dir)):
            path = os.path.join(cmd_dir, entry)
            if not os.path.isfile(path) or not os.access(path, os.X_OK):
                continue
            name = entry.split(".")[0]
            if name and name not in commands:
                commands[name] = path
        if commands:
            logger.info("Custom commands: %s", ", ".join(f"/{k}" for k in commands))
        return commands

    # --- Cancel callback ---

    async def handle_cancel_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        query = update.callback_query
        await query.answer()
        chat_id = query.message.chat_id if query.message else query.from_user.id
        if not self.config.is_chat_allowed(query.from_user.id) and not self.config.is_chat_allowed(chat_id):
            return
        thread_id = _extract_thread_id(query.message, chat_id)
        chat = self._get_chat(chat_id, thread_id=thread_id)
        if query.data == "claude_cancel":
            if not chat.runner.is_processing:
                await query.edit_message_text("Nothing running.")
                return
            await chat.runner.cancel()
            chat.reset_deferred_done()
            if chat.stream:
                await chat.stream.finalize(cancelled=True)
                chat.stream = None

    async def handle_stop_bg_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle inline stop buttons on the headless background-task status message."""
        query = update.callback_query
        if query is None:
            return
        chat_id = query.message.chat_id if query.message else query.from_user.id
        if not self.config.is_chat_allowed(query.from_user.id) and not self.config.is_chat_allowed(chat_id):
            await query.answer()
            return
        data = query.data or ""
        parts = data.split(":", 1)
        if len(parts) != 2 or parts[0] != "stop_bg":
            await query.answer()
            return
        try:
            tid = int(parts[1])
        except ValueError:
            await query.answer("Некорректный ID задачи")
            return
        task = self._find_task(tid)
        if task is None or not task.is_task or task.has_topic or not is_active_headless_task(task):
            await query.answer("Задача уже остановлена")
            self._notify_bg_status()
            return
        label = (task.title or f"Task {tid}").strip()[:30]
        await query.answer(f"⏹ Останавливаю: {label}")
        try:
            await self.close_task(tid, chat_id=task.chat_id)
        except KeyError:
            pass
        except Exception as e:
            logger.warning("Failed to stop background task %s from button: %s", tid, e)
        self._notify_bg_status()
        tg_bot = getattr(context, "bot", None) or (self._app.bot if self._app else None)
        if tg_bot is not None:
            await self._bg_status.tick(tg_bot)

    async def handle_tools_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle inline buttons for toggling or choosing tool output mode."""
        query = update.callback_query
        chat_id = query.message.chat_id if query.message else query.from_user.id
        if not self.config.is_chat_allowed(query.from_user.id) and not self.config.is_chat_allowed(chat_id):
            await query.answer()
            return
        thread_id = _extract_thread_id(query.message, chat_id)
        data = query.data or ""
        parts = data.split(":")
        action = parts[1] if len(parts) > 1 else ""

        if action == "toggle":
            if len(parts) > 2:
                try:
                    chat_id = int(parts[2])
                except ValueError:
                    pass
            chat = self._get_chat(chat_id, thread_id=thread_id)
            new_mode = next_tool_mode(self.get_tool_mode(chat_id))
            self.set_tool_mode(chat_id, new_mode)
            if chat.stream is not None and hasattr(chat.stream, "set_tool_mode"):
                await chat.stream.set_tool_mode(new_mode, reply_markup=self._stream_keyboard(chat_id))
            await query.answer(f"Тулы: {TOOL_MODE_DESCRIPTIONS[new_mode]}")
            return

        if action == "set" and len(parts) > 2:
            target = parts[2].strip().lower()
            if target not in TOOL_MODES:
                await query.answer("Неизвестный режим")
                return
            chat = self._get_chat(chat_id, thread_id=thread_id)
            mode = self.set_tool_mode(chat_id, target)
            if chat.stream is not None and hasattr(chat.stream, "set_tool_mode"):
                await chat.stream.set_tool_mode(mode, reply_markup=self._stream_keyboard(chat_id))
            try:
                await query.edit_message_text(
                    self._tools_selector_text(mode),
                    reply_markup=self._tools_selector_keyboard(mode),
                )
            except Exception:
                pass
            await query.answer(f"Тулы: {TOOL_MODE_DESCRIPTIONS[mode]}")
            return

        await query.answer()

    async def handle_stop_generation(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Native stop button on a streamed draft (Bot API 10.4).

        PTB 22.x doesn't know `stopped_message_generation`, so it arrives in
        update.api_kwargs. Only the drafts of the running turn can cancel it —
        a stale draft from a finished turn must not kill the next one.
        """
        data = (update.api_kwargs or {}).get("stopped_message_generation")
        if not data:
            return
        chat_id = (data.get("chat") or {}).get("id")
        if not self.config.is_chat_allowed(chat_id):
            return
        chat = self._get_chat(chat_id)
        stream = chat.stream
        if not chat.runner.is_processing or stream is None:
            return
        if not getattr(stream, "owns_draft", lambda _d: False)(data.get("draft_id")):
            logger.info("Stop for a stale draft %s — ignored", data.get("draft_id"))
            return
        logger.info("Stop pressed on draft %s — cancelling turn", data.get("draft_id"))
        await chat.runner.cancel()
        if chat.stream:
            await chat.stream.finalize(cancelled=True)
            chat.stream = None

    # --- Ask with buttons callback ---

    async def _handle_asking_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle inline button clicks from ask_user_with_buttons."""
        query = update.callback_query
        chat_id = query.message.chat_id if query.message else query.from_user.id
        if not self.config.is_chat_allowed(query.from_user.id) and not self.config.is_chat_allowed(chat_id):
            await query.answer()
            return
        thread_id = _extract_thread_id(query.message, chat_id)
        chat = self._get_chat(chat_id, thread_id=thread_id)

        # Parse: askq:{qid}:{action}
        parts = query.data.split(":", 2)
        if len(parts) < 3:
            await query.answer("❌")
            return

        _, qid, action = parts
        queue_file = self._asking_queue_dir / f"{qid}.json"

        if not queue_file.exists():
            await query.answer("⏰ Expired")
            try:
                await query.edit_message_reply_markup(reply_markup=None)
            except Exception:
                pass
            return

        try:
            data = json.loads(queue_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            await query.answer("❌ Error")
            return

        options = data.get("options", [])
        multi_select = data.get("multi_select", False)

        # "Other" — wait for text input
        if action == "other":
            chat.waiting_text_for_askq = qid
            await query.answer()
            try:
                await query.edit_message_reply_markup(reply_markup=None)
            except Exception:
                pass
            send_kwargs = {"message_thread_id": chat.thread_id} if chat.thread_id else {}
            await context.bot.send_message(
                chat_id=chat.chat_id,
                text="✏️ Напиши свой вариант:",
                **send_kwargs,
            )
            return

        # "Done" for multi-select
        if action == "done" and multi_select:
            selected = data.get("selected", [])
            if not selected:
                await query.answer("Выбери хотя бы один вариант")
                return
            data["status"] = "answered"
            data["answer"] = selected
            queue_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            await query.answer("✅")
            try:
                await query.edit_message_text(
                    f"{data['question']}\n\n✅ Выбрано: {', '.join(selected)}"
                )
            except Exception:
                pass
            return

        # Regular option click
        try:
            idx = int(action)
        except ValueError:
            await query.answer("❌")
            return

        if idx >= len(options):
            await query.answer("❌")
            return

        selected_text = options[idx]

        if multi_select:
            # Toggle selection
            selected = data.get("selected", [])
            if selected_text in selected:
                selected.remove(selected_text)
            else:
                selected.append(selected_text)
            data["selected"] = selected

            # Re-render body (✅/⬜ marks live in the message text — full, untruncated)
            # and number-keyboard via the shared helper.
            from .askq_ui import build_ask_text, build_ask_keyboard
            queue_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            await query.answer(f"{'✅' if selected_text in selected else '⬜'} {selected_text}")
            try:
                await query.edit_message_text(
                    build_ask_text(data["question"], options, selected, True),
                    reply_markup=build_ask_keyboard(qid, options, selected, True),
                )
            except Exception:
                pass
            return

        # Single select — answer immediately
        data["status"] = "answered"
        data["answer"] = selected_text
        queue_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        await query.answer(f"✅ {selected_text}")
        try:
            await query.edit_message_text(
                f"{data['question']}\n\n✅ {selected_text}"
            )
        except Exception:
            pass

    # --- Message handling ---

    def _reply_context(self, message, context: ContextTypes.DEFAULT_TYPE | None = None) -> str | None:
        bot_obj = getattr(context, "bot", None) if context is not None else None
        bot_id = getattr(bot_obj, "id", None)
        if not isinstance(bot_id, int) or isinstance(bot_id, bool):
            bot_id = getattr(self, "_bot_id", None)
        return _format_reply_context(message, bot_id=bot_id)

    async def _ingest_text(self, update: Update, context: ContextTypes.DEFAULT_TYPE, chat: _ChatSession, text: str, *, is_rich: bool = False):
        # Check if we're waiting for text input for ask_user_with_buttons "Other"
        if chat.waiting_text_for_askq:
            qid = chat.waiting_text_for_askq
            chat.waiting_text_for_askq = None
            queue_file = self._asking_queue_dir / f"{qid}.json"
            if queue_file.exists():
                try:
                    data = json.loads(queue_file.read_text(encoding="utf-8"))
                    data["status"] = "answered"
                    data["answer"] = text
                    queue_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                    await update.message.reply_text(f"✅ {text}")
                    return
                except (json.JSONDecodeError, OSError):
                    pass

        fwd = _format_forward_origin(update.message)
        reply_ctx = self._reply_context(update.message, context)
        if is_rich:
            rich = (getattr(update.message, "api_kwargs", None) or {}).get("rich_message")
            keys = sorted(rich.keys()) if isinstance(rich, dict) else type(rich).__name__
            logger.info(f"rich msg (chat={chat.chat_id}): len={len(text)}, fwd={bool(fwd)}, reply={bool(reply_ctx)}, keys={keys}")
        else:
            logger.info(f"text msg (chat={chat.chat_id}): len={len(text)}, fwd={bool(fwd)}, reply={bool(reply_ctx)}")
        if fwd:
            text = f"{fwd}:\n{text}"
        if reply_ctx:
            text = f"{reply_ctx}\n\n{text}"
        if chat.is_task and chat.status == "closed":
            chat.status = "working"
            chat.status_note = ""
            chat.topic_deleted = False
            chat.record_event("REOPENED", "user posted in closed topic")
            self._save_tasks_state()
        chat.buffer.append(text)
        await self._schedule_debounce(context, chat)

    async def handle_text(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat = self._chat_for_update(update)
        if not chat:
            return
        await self._ingest_text(update, context, chat, update.message.text)

    async def handle_rich_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle forwarded/incoming Bot API 10.3 `rich_message` updates."""
        chat = self._chat_for_update(update)
        if not chat or update.message is None:
            return
        text = _extract_rich_text(update.message)
        if text is None:
            return
        await self._ingest_text(update, context, chat, text, is_rich=True)

    async def handle_photo(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat = self._chat_for_update(update)
        if not chat:
            return
        photo = update.message.photo[-1]  # highest resolution
        try:
            path = await self.media.save_photo(photo, context.bot)
        except Exception:
            logger.exception("save_photo failed")
            await update.message.reply_text("⚠️ Не смог принять фото, пришли ещё раз.")
            return
        if (meta := self.media.get_meta(path)):
            self.conversation_log.log_upload(meta, chat_id=chat.chat_id)
        chat.buffer_photos.append(path)
        caption = update.message.caption
        fwd = _format_forward_origin(update.message)
        reply_ctx = self._reply_context(update.message, context)
        logger.info(f"photo msg (chat={chat.chat_id}): caption_len={len(caption or '')}, fwd={bool(fwd)}, reply={bool(reply_ctx)}")
        if fwd and caption:
            body = f"{fwd}:\n{caption}"
        elif fwd:
            body = f"{fwd} (фото без подписи)"
        elif caption:
            body = caption
        else:
            body = ""
        if reply_ctx and body:
            chat.buffer.append(f"{reply_ctx}\n\n{body}")
        elif reply_ctx:
            chat.buffer.append(reply_ctx)
        elif body:
            chat.buffer.append(body)
        await self._schedule_debounce(context, chat)

    async def handle_document(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat = self._chat_for_update(update)
        if not chat:
            return
        try:
            path = await self.media.save_document(update.message.document, context.bot)
        except Exception:
            logger.exception("save_document failed")
            name = (update.message.document.file_name if update.message.document else None) or "файл"
            await update.message.reply_text(f"⚠️ Не смог принять «{name}», пришли ещё раз.")
            return
        if (meta := self.media.get_meta(path)):
            self.conversation_log.log_upload(meta, chat_id=chat.chat_id)
        chat.buffer_docs.append(path)
        caption = update.message.caption
        fwd = _format_forward_origin(update.message)
        reply_ctx = self._reply_context(update.message, context)
        logger.info(f"doc msg (chat={chat.chat_id}): caption_len={len(caption or '')}, fwd={bool(fwd)}, reply={bool(reply_ctx)}")
        if fwd and caption:
            body = f"{fwd}:\n{caption}"
        elif fwd:
            body = f"{fwd} (файл без подписи)"
        elif caption:
            body = caption
        else:
            body = ""
        if reply_ctx and body:
            chat.buffer.append(f"{reply_ctx}\n\n{body}")
        elif reply_ctx:
            chat.buffer.append(reply_ctx)
        elif body:
            chat.buffer.append(body)
        await self._schedule_debounce(context, chat)

    async def handle_audio(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Audio files (music tracks) — download to disk and treat as a file
        attachment so the path reaches Claude (e.g. music-library skill)."""
        chat = self._chat_for_update(update)
        if not chat:
            return
        audio = update.message.audio
        try:
            path = await self.media.save_audio(audio, context.bot)
        except Exception:
            logger.exception("save_audio failed")
            await update.message.reply_text("⚠️ Не смог принять аудио, пришли ещё раз.")
            return
        if (meta := self.media.get_meta(path)):
            self.conversation_log.log_upload(meta, chat_id=chat.chat_id)
        chat.buffer_docs.append(path)
        caption = update.message.caption
        fwd = _format_forward_origin(update.message)
        reply_ctx = self._reply_context(update.message, context)
        hint_parts = [p for p in (getattr(audio, "performer", None), getattr(audio, "title", None)) if p]
        hint = " — ".join(hint_parts)
        logger.info(f"audio msg (chat={chat.chat_id}): hint='{hint}', caption_len={len(caption or '')}, fwd={bool(fwd)}, reply={bool(reply_ctx)}")
        note = "[аудиотрек]" + (f" {hint}" if hint else "")
        if fwd:
            note = f"{fwd} {note}"
        body = f"{note}:\n{caption}" if caption else note
        if reply_ctx:
            body = f"{reply_ctx}\n\n{body}"
        chat.buffer.append(body)
        await self._schedule_debounce(context, chat)

    async def handle_voice(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat = self._chat_for_update(update)
        if not chat:
            return
        if not self.config.groq_api_key:
            await update.message.reply_text("🎤 Voice requires GROQ_API_KEY env var.")
            return
        try:
            ogg_path = await self.media.save_voice(update.message.voice, context.bot)
            text = await self.media.transcribe_voice(ogg_path, self.config.groq_api_key)
            fwd = _format_forward_origin(update.message)
            reply_ctx = self._reply_context(update.message, context)
            logger.info(f"voice msg (chat={chat.chat_id}): text_len={len(text or '')}, fwd={bool(fwd)}, reply={bool(reply_ctx)}")
            if text:
                if fwd:
                    text = f"{fwd}:\n{text}"
                if reply_ctx:
                    text = f"{reply_ctx}\n\n{text}"
                chat.buffer.append(text)
                await self._schedule_debounce(context, chat)
        except Exception as e:
            logger.exception("Voice transcription failed")
            await update.message.reply_text(f"🎤 Transcription error: {str(e)[:200]}")

    async def handle_other(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Catch-all for message types no specific handler covers (video, animation,
        sticker, poll, etc.)."""
        chat = self._chat_for_update(update)
        if not chat:
            return
        msg = update.message
        if msg is None:
            return
        fwd = _format_forward_origin(msg)
        reply_ctx = self._reply_context(msg, context)
        kind = "unknown"
        if msg.video:
            kind = "video"
        elif msg.animation:
            kind = "animation/gif"
        elif msg.sticker:
            kind = "sticker"
        elif msg.poll:
            kind = "poll"
        elif msg.audio:
            kind = "audio"
        elif msg.video_note:
            kind = "video_note"
        elif msg.location:
            loc = msg.location
            kind = f"location {loc.latitude:.6f},{loc.longitude:.6f}"
            if getattr(loc, "live_period", None):
                kind += " (live)"
            venue = getattr(msg, "venue", None)
            if venue is not None:
                vt = " · ".join(x for x in (venue.title, venue.address) if x)
                if vt:
                    kind += f" — {vt}"
        elif msg.contact:
            kind = "contact"
        elif msg.story:
            kind = "story"
        caption = msg.caption
        logger.info(f"other msg (chat={chat.chat_id}): kind={kind}, caption_len={len(caption or '')}, fwd={bool(fwd)}, reply={bool(reply_ctx)}")
        parts = []
        if fwd:
            parts.append(fwd)
        parts.append(f"[{kind}]")
        if caption:
            parts.append(caption)
        body = " ".join(parts) if not caption else f"{' '.join(parts[:-1])}:\n{caption}"
        if reply_ctx:
            body = f"{reply_ctx}\n\n{body}"
        chat.buffer.append(body)
        await self._schedule_debounce(context, chat)

    async def _schedule_debounce(self, context: ContextTypes.DEFAULT_TYPE, chat: _ChatSession | None = None):
        chat = chat or self._primary_chat
        if chat.runner.is_processing:
            chat.pending_context = context

            # If process alive, inject mid-turn via stdin instead of just buffering
            if chat.runner.process_alive:
                if chat.inject_task:
                    chat.inject_task.cancel()
                    try:
                        await chat.inject_task
                    except asyncio.CancelledError:
                        pass

                async def _fire_inject():
                    await asyncio.sleep(chat.debounce_timeout)
                    await self._inject_mid_turn(chat)

                chat.inject_task = asyncio.create_task(_fire_inject())
            return

        if chat.debounce_task:
            chat.debounce_task.cancel()
            try:
                await chat.debounce_task
            except asyncio.CancelledError:
                pass

        async def _fire():
            await asyncio.sleep(chat.debounce_timeout)
            await self._process_buffer(context, chat)

        chat.debounce_task = asyncio.create_task(_fire())

    async def _inject_mid_turn(self, chat: _ChatSession | None = None):
        """Send buffered messages to running process via stdin."""
        chat = chat or self._primary_chat
        text = "\n".join(chat.buffer)
        photos = list(chat.buffer_photos)
        docs = list(chat.buffer_docs)
        chat.buffer.clear()
        chat.buffer_photos.clear()
        chat.buffer_docs.clear()
        triggers = list(chat.buffer_triggers)
        chat.buffer_triggers.clear()

        if not text and not photos and not docs:
            return

        prompt = self.media.build_prompt(text, photos, docs)
        files_meta = [m for p in photos + docs if (m := self.media.get_meta(p))]
        if not (triggers and not photos and not docs and text.lstrip().startswith("[TASK EVENT]")):
            self.conversation_log.log_user(text, files=files_meta or None, chat_id=chat.chat_id)

        try:
            await chat.runner.inject(prompt)
            chat.pending_injections += 1
            chat.turn_triggers.extend(triggers)
        except RuntimeError:
            # Process died — re-buffer for normal flow
            chat.buffer_triggers.extend(triggers)
            if text:
                chat.buffer.append(text)
            chat.buffer_photos.extend(photos)
            chat.buffer_docs.extend(docs)
            logger.warning("Mid-turn inject failed (chat=%s), re-buffered", chat.chat_id)

    async def _stream_turn(self, events, stream, chat: _ChatSession | None = None) -> bool:
        """Stream events from a single turn to Telegram. Returns True if RESULT received."""
        chat = chat or self._get_chat(getattr(stream, "chat_id", None) or self.config.chat_id)
        response_text = []
        last_tool_name = ""
        last_text_time = time.monotonic()
        tool_count = 0
        recent_sigs: list[str] = []
        last_tool_summary = ""
        pulse_count = 0
        is_headless = bool(getattr(stream, "is_headless", False)) or (chat.is_task and not chat.has_topic)
        subagents = None
        if not is_headless:
            subagents = SubagentStreamer(
                stream.bot,
                stream.chat_id,
                message_thread_id=getattr(stream, "message_thread_id", None),
                work_dir=chat.work_dir,
            )

        async def _silence_watchdog():
            nonlocal pulse_count
            FIRST_DELAY = 75   # first pulse after 75s of silence
            REPEAT_DELAY = 90  # then every 90s
            while True:
                await asyncio.sleep(10)
                idle = time.monotonic() - last_text_time
                threshold = FIRST_DELAY + pulse_count * REPEAT_DELAY
                if idle < threshold:
                    continue
                sig = recent_sigs[-1] if recent_sigs else ""
                same = sum(1 for s in recent_sigs[-15:] if s == sig)
                status = f"⏳ {int(idle)}s silent · {tool_count} tools · last: {last_tool_summary or '—'}"
                if same >= 4:
                    status += f" · {same}× repeat"
                try:
                    kwargs = {"message_thread_id": stream.message_thread_id} if getattr(stream, "message_thread_id", None) else {}
                    await stream.bot.send_message(stream.chat_id, status[:300], **kwargs)
                    logger.warning("Silence pulse #%d sent (%ds idle)", pulse_count + 1, int(idle))
                except Exception as e:
                    logger.warning("Silence pulse send failed: %s", e)
                pulse_count += 1

        watchdog = None if is_headless else asyncio.create_task(_silence_watchdog())
        try:
            async for event in events:
                self._mark_turn_event(chat=chat)
                if event.type == EventType.TEXT_DELTA:
                    await stream.push_text(event.text)
                    response_text.append(event.text)
                    last_text_time = time.monotonic()
                elif event.type == EventType.TOOL_USE:
                    if event.tool_name in ("Agent", "Task"):
                        _inp = event.tool_input or {}
                        desc = _inp.get("description", "")
                        if subagents is not None:
                            await subagents.start(event.tool_id, desc, _inp.get("subagent_type", ""))
                        last_tool_name = event.tool_name
                        tool_count += 1
                        chat.current_activity = f"subagent: {desc[:80]}"
                        chat.record_event("SUBAGENT", desc)
                        continue
                    last_tool_name = event.tool_name
                    tool_count += 1
                    try:
                        inp_short = json.dumps(event.tool_input, ensure_ascii=False)[:120] if event.tool_input else ""
                    except Exception:
                        inp_short = ""
                    last_tool_summary = f"{event.tool_name}({inp_short[:60]})"
                    chat.current_activity = f"{event.tool_name}({inp_short[:80]})"
                    chat.record_event("TOOL", f"{event.tool_name}({inp_short})")
                    self._upsert_restart_resume_entry(chat, last_tool_summary=last_tool_summary)
                    recent_sigs.append(last_tool_summary)
                    if len(recent_sigs) > 30:
                        recent_sigs.pop(0)
                    line = format_tool_call(event.tool_name, event.tool_input)
                    await stream.push_tool_call(line)
                    if chat.is_task and "ask_user_with_buttons" in event.tool_name:
                        q_text = ""
                        if isinstance(event.tool_input, dict):
                            q_text = str(event.tool_input.get("question") or "").strip()
                        await self._set_task_status_internal(
                            chat,
                            "needs_input",
                            q_text[:220] or "Нужен выбор/ответ",
                            bot=stream.bot,
                            notify_main=True,
                        )
                elif event.type == EventType.TOOL_RESULT:
                    status_tag = "err" if event.is_error else "ok"
                    chat.record_event("RESULT", f"{status_tag} ({len(event.text)} chars): {event.text[:100]}")
                    if subagents is not None and event.tool_id and subagents.tracks(event.tool_id):
                        await subagents.finish(event.tool_id)
                        last_tool_name = ""
                        continue
                    if "ask_user_with_buttons" in last_tool_name:
                        if chat.is_task and chat.status == "needs_input":
                            await self._set_task_status_internal(
                                chat, "working", "", bot=stream.bot, notify_main=False
                            )
                        # User answered via inline button — start fresh message
                        await stream.start_new_message()
                    elif last_tool_name in ("Agent", "Task"):
                        await stream.push_tool_call("✅ Субагент готов")
                    elif self.config.verbose:
                        html = format_tool_result(event.text)
                        await stream.push_tool_result(html)
                    last_tool_name = ""
                elif event.type == EventType.RESULT:
                    full_reply = "".join(response_text)
                    if not full_reply.strip() and event.text and event.text.strip():
                        await stream.push_text(event.text)
                        response_text.append(event.text)
                        full_reply = event.text
                    chat.session_cost += event.cost_usd
                    chat.last_reply = full_reply
                    chat.last_result_bg_tasks = int(getattr(event, "active_bg_tasks", 0) or 0)
                    chat.current_activity = ""
                    chat.record_event("DONE", f"{event.duration_ms // 1000}s, {event.num_turns} turns: {full_reply[:120]}")
                    duration = event.duration_ms // 1000
                    ctx_str = f" · ctx {event.context_pct:.0f}%" if event.context_pct is not None else ""
                    model_str = f" · {event.model}" if event.model else ""
                    footer = f"⏱ {duration}s · {event.num_turns} turns{ctx_str}{model_str}"
                    await stream.finalize(footer=footer)
                    self.conversation_log.log_assistant(full_reply, chat_id=chat.chat_id)
                    chat.turn_replies.append(full_reply)
                    return True
            # EOF without RESULT — process died
            partial = "".join(response_text)
            chat.last_reply = partial
            chat.current_activity = ""
            chat.record_event("EOF", partial[:120])
            self.conversation_log.log_assistant(partial, chat_id=chat.chat_id)
            chat.turn_replies.append(partial)
            return False
        finally:
            if subagents is not None:
                await subagents.finish_all()
            if watchdog is not None:
                watchdog.cancel()
                try:
                    await watchdog
                except (asyncio.CancelledError, Exception):
                    pass

    def _new_stream(
        self,
        context,
        chat_id: int | None = None,
        thread_id: int | None = None,
        *,
        headless: bool = False,
    ) -> TelegramStream | _HeadlessStream:
        cid = chat_id if chat_id is not None else self.config.chat_id
        tid = normalize_thread_id(thread_id)
        if not headless and tid is not None:
            task = self._tasks.get((cid, tid))
            if task is not None and not task.has_topic:
                headless = True
        if headless:
            return _HeadlessStream(bot=getattr(context, "bot", None), chat_id=cid)
        mode = self.get_tool_mode(cid)
        return TelegramStream(
            bot=context.bot,
            chat_id=cid,
            update_interval=self.config.update_interval,
            reply_markup=self._stream_keyboard(cid),
            message_thread_id=tid,
            tool_mode=mode,
        )

    async def _process_buffer(self, context: ContextTypes.DEFAULT_TYPE, chat: _ChatSession | None = None):
        """Process accumulated buffer."""
        chat = chat or self._primary_chat
        text = "\n".join(chat.buffer)
        photos = list(chat.buffer_photos)
        docs = list(chat.buffer_docs)
        chat.buffer.clear()
        chat.buffer_photos.clear()
        chat.buffer_docs.clear()
        triggers = list(chat.buffer_triggers)
        chat.turn_triggers.extend(triggers)
        chat.buffer_triggers.clear()

        if not text and not photos and not docs:
            return

        # Mark processing IMMEDIATELY — before any await — so triggers/messages
        # arriving during _check_session_timeout() or stream.start() are injected
        # instead of spawning a concurrent _process_buffer()
        chat.runner.is_processing = True
        stream = None
        stream_started = False
        got_result = False

        try:
            await self._check_session_timeout(chat=chat, keep=photos + docs)
            # Re-assert: _check_session_timeout may call stop() which clears the flag
            chat.runner.is_processing = True
            self._touch_activity(chat=chat)
            chat.turn_started = time.time()
            chat.turn_last_event = chat.turn_started
            self._write_turn_state(force=True, chat=chat)

            # Sync from message bus: inject messages Claude hasn't seen (main chats only)
            if not chat.is_task:
                bus_context = self._get_unseen_bus_messages(chat_id=chat.chat_id)
                if bus_context:
                    text = bus_context + "\n\n" + text

            chat.last_prompt = text
            chat.status = "working"
            chat.status_note = ""
            chat.current_activity = "thinking…"
            chat.record_event("USER", text[:160])
            self._notify_bg_status(chat)
            if chat.is_task:
                await self._sync_topic_title(chat, bot=getattr(context, "bot", None))

            prompt = self.media.build_prompt(text, photos, docs)
            files_meta = [m for p in photos + docs if (m := self.media.get_meta(p))]
            if not (triggers and not photos and not docs and text.lstrip().startswith("[TASK EVENT]")):
                self.conversation_log.log_user(text, files=files_meta or None, chat_id=chat.chat_id)

            stream = self._new_stream(
                context,
                chat_id=chat.chat_id,
                thread_id=chat.thread_id,
                headless=(chat.is_task and not chat.has_topic),
            )
            chat.stream = stream
            self._upsert_restart_resume_entry(chat)
            await stream.start()
            stream_started = True
            self._upsert_restart_resume_entry(chat)
            chat.turn_replies = []

            got_result = await self._stream_turn(chat.runner.run(prompt), stream, chat=chat)
            if not got_result:
                await stream.finalize()

            # Stream any additional turns from mid-turn injections
            got_result = await self._drain_injected_turns(context, chat, got_result)

        except Exception as e:
            logger.exception("Error running Claude (chat=%s, thread=%s)", chat.chat_id, chat.thread_id)
            chat.record_event("ERROR", str(e)[:200])
            finalized = False
            if stream is not None and stream_started:
                try:
                    await stream.finalize(footer=f"❌ Error: {str(e)[:200]}")
                    finalized = True
                except Exception:
                    pass
            if not finalized and not (chat.is_task and not chat.has_topic):
                kwargs = {"message_thread_id": chat.thread_id} if chat.thread_id else {}
                try:
                    await context.bot.send_message(
                        chat.chat_id, f"❌ Error: {str(e)[:4000]}", **kwargs
                    )
                except Exception as send_err:
                    logger.warning("Failed to send error message to Telegram (chat=%s): %s", chat.chat_id, send_err)
        finally:
            self._write_receipt(ok=got_result, chat=chat)
            chat.runner.is_processing = False
            chat.stream = None
            if not self._shutting_down:
                chat.resume_attempts = 0
                self._remove_restart_resume_entry(chat)
            await self._finalize_task_status_after_turn(
                context, chat, got_result=got_result, from_orphan=False
            )
            # Process messages that arrived but weren't injected
            if not self._shutting_down and (chat.buffer or chat.buffer_photos or chat.buffer_docs):
                ctx = chat.pending_context or context
                chat.pending_context = None
                await self._schedule_debounce(ctx, chat)

    def _task_done_defer_reason(
        self, chat: _ChatSession, *, ignore_result_snapshot: bool = False
    ) -> str | None:
        """Return why a task should not transition to done yet, or None if ready."""
        if (not ignore_result_snapshot and chat.last_result_bg_tasks > 0) or chat.runner.has_active_background_tasks():
            return "active_background_tasks"
        if chat.pending_injections > 0:
            return "pending_injections"
        if chat.runner.has_pending_events():
            return "pending_events"
        if chat.buffer or chat.buffer_photos or chat.buffer_docs:
            return "buffered_messages"
        return None

    async def _finalize_task_status_after_turn(
        self,
        context,
        chat: _ChatSession,
        *,
        got_result: bool,
        from_orphan: bool,
    ) -> None:
        prev_status = chat.status
        bot = getattr(context, "bot", None) or (self._app.bot if self._app else None)
        if not chat.is_task:
            if chat.status not in ("closed", "needs_input"):
                chat.status = "idle"
            chat.reset_deferred_done()
            chat.current_activity = ""
            self._write_turn_state(force=True, chat=chat)
            return

        defer_reason = self._task_done_defer_reason(chat) if got_result else None
        should_notify_done = False

        if chat.status in ("closed", "needs_input"):
            chat.reset_deferred_done()
        elif got_result and defer_reason is not None:
            chat.status = "working"
            chat.deferred_task_done = True
            chat.deferred_done_since = time.monotonic()
            logger.info(
                "Deferring task done (chat=%s, thread=%s, reason=%s, bg_tasks=%d, result_bg=%d)",
                chat.chat_id,
                chat.thread_id,
                defer_reason,
                len(chat.runner.active_background_task_ids()),
                chat.last_result_bg_tasks,
            )
            chat.record_event("DEFER_DONE", defer_reason)
        elif got_result:
            if from_orphan and not chat.deferred_task_done and prev_status != "working":
                chat.reset_deferred_done()
            else:
                chat.status = "done"
                chat.reset_deferred_done()
                should_notify_done = bool(
                    chat.last_reply.strip()
                    and (not from_orphan or prev_status != "done")
                )
        else:
            if not self._shutting_down:
                chat.reset_deferred_done()
                chat.status = "idle"

        chat.current_activity = ""
        self._write_turn_state(force=True, chat=chat)
        await self._sync_topic_title(chat, bot=bot)
        self._save_tasks_state()
        self._notify_bg_status(chat)
        if should_notify_done:
            await self._notify_main_chat_task_done(context, chat)

    async def _maybe_finalize_deferred_task_done(self, chat: _ChatSession) -> None:
        """Complete a deferred task if all background work settled with no orphan turn."""
        if not chat.is_task or not chat.deferred_task_done:
            return
        if chat.status in ("closed", "needs_input", "done"):
            chat.reset_deferred_done()
            return
        if self._task_done_defer_reason(chat, ignore_result_snapshot=True) is not None:
            return
        ref_time = max(
            float(getattr(chat.runner, "bg_tasks_last_cleared_at", 0.0) or 0.0),
            chat.deferred_done_since,
        )
        if ref_time > 0.0 and (time.monotonic() - ref_time) < _DEFERRED_DONE_GRACE_SECONDS:
            return
        bot = self._app.bot if self._app else None
        ctx = type("_Ctx", (), {"bot": bot})()
        chat.reset_deferred_done()
        chat.status = "done"
        chat.current_activity = ""
        self._write_turn_state(force=True, chat=chat)
        await self._sync_topic_title(chat, bot=bot)
        self._save_tasks_state()
        self._notify_bg_status(chat)
        if chat.last_reply.strip():
            await self._notify_main_chat_task_done(ctx, chat)

    async def _maybe_clear_dead_deferred_task(self, chat: _ChatSession) -> None:
        """Clear stale deferred/background state if a task process died before completing."""
        if not chat.is_task:
            return
        has_bg = chat.runner.has_active_background_tasks()
        if not chat.deferred_task_done and not has_bg and not chat.last_result_bg_tasks:
            return
        chat.runner.clear_background_tasks()
        chat.reset_deferred_done()
        if chat.status not in ("closed", "needs_input", "done"):
            chat.status = "idle"
            chat.current_activity = ""
            chat.record_event("BG_CLEARED", "process exited")
            bot = self._app.bot if self._app else None
            self._write_turn_state(force=True, chat=chat)
            await self._sync_topic_title(chat, bot=bot)
            self._save_tasks_state()
            self._notify_bg_status(chat)

    async def _drain_injected_turns(
        self, context, chat: _ChatSession, got_result: bool
    ) -> bool:
        """Stream any follow-up turns queued via mid-turn stdin injection."""
        while got_result and (chat.pending_injections > 0 or chat.runner.has_pending_events()):
            if not chat.runner.has_pending_events():
                logger.info("Waiting for injected turn events (chat=%s)...", chat.chat_id)
                for _ in range(100):  # up to 10 seconds
                    await asyncio.sleep(0.1)
                    if chat.runner.has_pending_events():
                        break
                else:
                    logger.warning("Timeout waiting for injected turn events (chat=%s)", chat.chat_id)
                    chat.pending_injections = 0
                    break
            logger.info("Streaming pending turn from mid-turn injection (chat=%s, thread=%s)", chat.chat_id, chat.thread_id)
            chat.pending_injections = max(0, chat.pending_injections - 1)
            stream = self._new_stream(
                context,
                chat_id=chat.chat_id,
                thread_id=chat.thread_id,
                headless=(chat.is_task and not chat.has_topic),
            )
            chat.stream = stream
            await stream.start()
            got_result = await self._stream_turn(
                chat.runner.read_pending_turn(), stream, chat=chat
            )
            if not got_result:
                await stream.finalize()
        return got_result

    # --- Orphan turns (ходы, начатые самим Claude) ---

    async def _watch_orphan_turns(self):
        """Доставляет в TG ходы, которые Claude начал сам, без сообщения юзера."""
        while True:
            try:
                await asyncio.sleep(2)
                for chat in self._all_sessions():
                    if chat.runner.is_processing:
                        continue
                    if not chat.runner.process_alive:
                        if chat.is_task:
                            await self._maybe_clear_dead_deferred_task(chat)
                        continue
                    if not chat.runner.has_pending_events():
                        if chat.is_task:
                            await self._maybe_finalize_deferred_task_done(chat)
                        continue
                    chat.runner.is_processing = True
                    chat.turn_started = time.time()
                    chat.turn_last_event = chat.turn_started
                    self._write_turn_state(force=True, chat=chat)
                    self._notify_bg_status(chat)
                    logger.info("Orphan turn (chat=%s, thread=%s): streaming pending events to Telegram", chat.chat_id, chat.thread_id)
                    ctx = type("_Ctx", (), {"bot": self._app.bot})()
                    if chat.is_task and not chat.has_topic:
                        stream = _HeadlessStream(bot=self._app.bot, chat_id=chat.chat_id)
                    else:
                        stream = _LazyStream(
                            lambda c=chat, ctx=ctx: self._new_stream(ctx, chat_id=c.chat_id, thread_id=c.thread_id),
                            bot=self._app.bot,
                            chat_id=chat.chat_id,
                            message_thread_id=chat.thread_id,
                        )
                    chat.stream = stream
                    got_result = False
                    try:
                        got_result = await self._stream_turn(
                            chat.runner.read_pending_turn(), stream, chat=chat
                        )
                        if not got_result:
                            await stream.finalize()
                        # Drain any user messages injected while the orphan turn ran
                        got_result = await self._drain_injected_turns(ctx, chat, got_result)
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.exception("Orphan turn watcher error (chat=%s)", chat.chat_id)
                    finally:
                        chat.runner.is_processing = False
                        chat.stream = None
                        await self._finalize_task_status_after_turn(
                            ctx, chat, got_result=got_result, from_orphan=True
                        )
                        if not self._shutting_down and (chat.buffer or chat.buffer_photos or chat.buffer_docs):
                            next_ctx = chat.pending_context or ctx
                            chat.pending_context = None
                            await self._schedule_debounce(next_ctx, chat)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Orphan turn watcher loop error")

    # --- Claude Code auto-updater ---

    def _can_update_claude_now(self, idle_grace: float = 300.0) -> bool:
        now = time.time()
        for chat in self._all_sessions():
            if (
                chat.runner.is_processing
                or chat.runner.has_active_background_tasks()
                or chat.buffer
                or chat.buffer_photos
                or chat.buffer_docs
                or chat.buffer_triggers
                or chat.runner.has_pending_events()
            ):
                return False
            if chat.runner.process_alive and (now - chat.last_activity) < idle_grace:
                return False
        return True

    async def _run_claude_update_cycle(self, idle_grace: float = 300.0) -> str:
        """Check for a newer Claude Code CLI and install it when idle."""
        from contextlib import AsyncExitStack

        check = await check_for_update()
        if check is None:
            return "up_to_date"

        if not self._can_update_claude_now(idle_grace=idle_grace):
            logger.info(
                "Claude Code update available (%s -> %s), waiting for idle",
                check.current_version or "?",
                check.latest_version or "latest",
            )
            return "retry"

        chats = sorted(self._all_sessions(), key=lambda c: (c.chat_id, c.thread_id or 0))
        async with AsyncExitStack() as stack:
            for c in chats:
                await stack.enter_async_context(c.runner.start_lock)
            if not self._can_update_claude_now(idle_grace=idle_grace):
                return "retry"
            for c in chats:
                if c.runner.process_alive:
                    logger.info(
                        "Stopping idle Claude process before CLI update (chat=%s, session_id=%s)",
                        c.chat_id,
                        c.runner.session_id,
                    )
                    await c.runner.stop()
            result = await apply_update(check)

        if result.error:
            logger.warning("Claude Code auto-update failed: %s", result.error)
            return "error"

        if result.updated:
            logger.info("claude-agent-sdk auto-updated: %s -> %s", result.old_version, result.new_version)
            if self.config.claude_update_notify and self._app:
                msg = f"⬆️ claude-agent-sdk обновился: {result.old_version} → {result.new_version} (перезапуск…)"
                try:
                    await self._app.bot.send_message(
                        chat_id=self.config.chat_id,
                        text=msg,
                        disable_notification=True,
                    )
                    self.conversation_log.log_direct(msg, chat_id=self.config.chat_id)
                except Exception as e:
                    logger.warning("Failed to send update notification: %s", e)
            return "updated"

        return "up_to_date"

    async def _watch_claude_updates(self):
        """Периодически проверяет и подтягивает обновления claude-agent-sdk."""
        interval = self.config.claude_update_interval
        if interval <= 0:
            return
        await asyncio.sleep(min(30, interval))
        while True:
            next_sleep = interval
            try:
                status = await self._run_claude_update_cycle()
                if status == "retry":
                    next_sleep = min(60, interval)
                elif status == "updated":
                    logger.info("Restarting claude-tg to load updated claude-agent-sdk")
                    await asyncio.sleep(1.0)
                    os.kill(os.getpid(), signal.SIGTERM)
                    return
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("claude-agent-sdk auto-updater error")
            await asyncio.sleep(next_sleep)

    async def _watch_stale_sessions(self, interval: float = 60.0):
        """Периодически останавливает idle-сессии со stale MCP или истёкшим idle TTL."""
        while not self._shutting_down:
            try:
                await asyncio.sleep(interval)
                if self._shutting_down:
                    break
                await reap_stale_or_idle_sessions(
                    self._all_sessions(),
                    idle_ttl=self.config.idle_reap_seconds,
                    stale_grace=30.0,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Stale/idle session reaper error")

    # --- Forum Topic Tasks (Claude Duet-style) ---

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
            msg = f"⏳ [{label}] Ждёт ответа: {snippet}{tail}" if snippet else f"⏳ [{label}] Ждёт ответа{tail}"
        else:
            msg = f"✅ [{label}] {snippet}{tail}" if snippet else f"✅ [{label}] готово{tail}"
        try:
            await tg_bot.send_message(
                chat_id=task.chat_id,
                text=msg,
                disable_web_page_preview=True,
                disable_notification=silent,
            )
            self.conversation_log.log_direct(msg, chat_id=task.chat_id)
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

        main_chat = self._chats.get(task.chat_id)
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
                chat_id=task.chat_id,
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
        if requested_cid > 0 or (not requested_cid and self.config.chat_id > 0):
            await self._refresh_bot_topic_info(force=(self._has_topics_enabled is not True))

        clean_title = (title or "Task").strip()[:120]
        use_topic = True
        fallback_reason = ""
        target_cid = requested_cid if requested_cid else self._default_tasks_chat_id()

        if requested_cid < 0:
            target_cid = requested_cid
        elif target_cid > 0 and self._has_topics_enabled is not True:
            sg = self._fallback_supergroup_chat_id()
            if sg is not None:
                target_cid = sg
            else:
                use_topic = False
                target_cid = requested_cid or self.config.chat_id
                fallback_reason = "topics_unavailable"

        tid: int
        if use_topic:
            try:
                topic = await self._app.bot.create_forum_topic(chat_id=target_cid, name=clean_title)
                tid = int(topic.message_thread_id)
            except (Forbidden, BadRequest) as e:
                msg = str(e)
                use_topic = False
                fallback_reason = f"topic_create_failed: {msg[:180]}"
                logger.warning(
                    "create_forum_topic failed for chat_id=%s (%s); falling back to headless background task",
                    target_cid,
                    msg,
                )
                target_cid = requested_cid or self.config.chat_id
                tid = self._allocate_headless_task_id()
        else:
            tid = self._allocate_headless_task_id()

        resolved_dir = work_dir or self.config.work_dir
        if not os.path.isdir(resolved_dir):
            resolved_dir = self.config.work_dir

        task = _ChatSession(
            target_cid,
            self.config,
            thread_id=tid,
            title=clean_title,
            work_dir=resolved_dir,
            has_topic=use_topic,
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
                await self._app.bot.send_message(
                    chat_id=target_cid,
                    message_thread_id=tid,
                    text=f"📌 Задача: {prompt.strip()[:3500]}",
                    disable_web_page_preview=True,
                )
            task.buffer.append(prompt.strip())
            await self._schedule_debounce(ctx, task)

        return task.to_status_dict(include_events=True, bot_username=self._bot_username)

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
            await self._app.bot.send_message(
                chat_id=task.chat_id,
                message_thread_id=task.thread_id,
                text=f"📨 От главного чата: {text[:3500]}",
                disable_web_page_preview=True,
            )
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

    async def cmd_tasks(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat = self._chat_for_update(update)
        if not chat:
            return
        tasks = self.list_tasks_data(include_closed=False)
        if not tasks:
            await update.message.reply_text("Нет активных задач.")
            return
        lines = ["📋 Активные задачи:"]
        for t in tasks:
            st = t.get("status") or "idle"
            icon = _TASK_STATUS_ICONS.get(st, "⚪")
            detail = t.get("status_note") if st == "needs_input" and t.get("status_note") else t.get("current_activity")
            act = f" — {detail[:60]}" if detail else ""
            label_id = str(t["thread_id"]) if t.get("has_topic", True) else f"bg #{t['thread_id']}"
            lines.append(f"{icon} [{label_id}] {t['title']}{act}")
        await update.message.reply_text("\n".join(lines))

    # --- Trigger server ---

    async def _send_http_json(self, writer: asyncio.StreamWriter, status: str, payload: dict | list) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        writer.write(
            f"HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {len(raw)}\r\n\r\n".encode("ascii")
            + raw
        )
        await writer.drain()
        writer.close()

    async def _start_trigger_server(self, port: int):
        """Start localhost HTTP server for external triggers and Task management API."""

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
            data = await reader.read(65536)
            method = "POST"
            path = "/"
            query_params: dict[str, list[str]] = {}
            # Support both raw body and HTTP POST/GET
            if b"\r\n\r\n" in data:
                head, body = data.split(b"\r\n\r\n", 1)
                head_lines = head.split(b"\r\n")
                if head_lines:
                    parts = head_lines[0].decode(errors="replace").split()
                    if len(parts) >= 2:
                        method = parts[0].upper()
                        raw_target = parts[1]
                        if "?" in raw_target:
                            path, raw_qs = raw_target.split("?", 1)
                            query_params = parse_qs(raw_qs)
                        else:
                            path = raw_target
                length = 0
                for line in head_lines[1:]:
                    name, _, value = line.partition(b":")
                    if name.strip().lower() == b"content-length":
                        length = int(value.strip() or 0)
                if len(body) < length:
                    try:
                        body += await asyncio.wait_for(
                            reader.readexactly(length - len(body)), timeout=10
                        )
                    except (asyncio.IncompleteReadError, asyncio.TimeoutError) as e:
                        body += getattr(e, "partial", b"")
            else:
                body = data

            # Task API endpoints (used by claude-tg-mcp)
            if path == "/tasks" or path.startswith("/tasks/"):
                try:
                    raw_body = body.decode(errors="replace").strip()
                    payload = json.loads(raw_body) if raw_body else {}
                    if method == "GET" and path == "/tasks":
                        await self._send_http_json(writer, "200 OK", {"tasks": self.list_tasks_data(include_closed=False)})
                        return
                    if method == "POST" and path == "/tasks":
                        task = await self.create_task(
                            title=str(payload.get("title") or "Task"),
                            prompt=str(payload.get("prompt") or ""),
                            chat_id=payload.get("chat_id"),
                            work_dir=payload.get("work_dir"),
                            fork_from_main=bool(payload.get("fork_from_main", False)),
                        )
                        await self._send_http_json(writer, "200 OK", task)
                        return
                    segs = [s for s in path.strip("/").split("/") if s]
                    if len(segs) >= 2 and segs[0] == "tasks" and segs[1].isdigit():
                        tid = int(segs[1])
                        if method == "GET" and len(segs) == 2:
                            qs_chat_id = query_params.get("chat_id", [None])[0]
                            req_chat_id = int(qs_chat_id) if qs_chat_id and qs_chat_id.lstrip("-").isdigit() else None
                            task = self._find_task(tid, chat_id=req_chat_id)
                            if task is None:
                                await self._send_http_json(writer, "404 Not Found", {"error": f"Task {tid} not found"})
                                return
                            await self._send_http_json(
                                writer,
                                "200 OK",
                                task.to_status_dict(include_events=True, bot_username=self._bot_username),
                            )
                            return
                        if method == "POST" and len(segs) == 3 and segs[2] == "message":
                            task = await self.send_to_task(
                                tid,
                                str(payload.get("message") or ""),
                                chat_id=payload.get("chat_id"),
                            )
                            await self._send_http_json(writer, "200 OK", task)
                            return
                        if method == "POST" and len(segs) == 3 and segs[2] == "status":
                            task = await self.update_task_status(
                                tid,
                                str(payload.get("status") or ""),
                                str(payload.get("summary") or ""),
                                chat_id=payload.get("chat_id"),
                                notify_main=bool(payload.get("notify_main", True)),
                            )
                            await self._send_http_json(writer, "200 OK", task)
                            return
                        if method == "POST" and len(segs) == 3 and segs[2] == "close":
                            raw_del = payload.get("delete")
                            delete_opt = None if raw_del is None else bool(raw_del)
                            task = await self.close_task(
                                tid,
                                chat_id=payload.get("chat_id"),
                                delete=delete_opt,
                                include_events=bool(payload.get("include_events", False)),
                            )
                            await self._send_http_json(writer, "200 OK", task)
                            return
                    await self._send_http_json(writer, "404 Not Found", {"error": f"Unknown endpoint {method} {path}"})
                    return
                except KeyError as e:
                    await self._send_http_json(writer, "404 Not Found", {"error": str(e)})
                    return
                except PermissionError as e:
                    await self._send_http_json(writer, "403 Forbidden", {"error": str(e)})
                    return
                except ValueError as e:
                    await self._send_http_json(writer, "400 Bad Request", {"error": str(e)})
                    return
                except Exception as e:
                    logger.exception("Task API error (%s %s)", method, path)
                    await self._send_http_json(writer, "500 Internal Server Error", {"error": str(e)})
                    return

            prompt = body.decode(errors="replace").strip()

            if prompt:
                logger.info("Trigger: %d chars", len(prompt))
                trigger_id = uuid.uuid4().hex[:12]
                writer.write(
                    b"HTTP/1.1 200 OK\r\nX-Trigger-Id: " + trigger_id.encode()
                    + b"\r\nContent-Length: 2\r\n\r\nok"
                )
                await writer.drain()
                writer.close()

                if prompt.startswith("DIRECT:"):
                    # Send directly to Telegram without running Claude.
                    # Useful for cron jobs, monitoring scripts, heartbeats.
                    # Honor the ===MSG=== separator here too (the sink), so a
                    # caller that passes a whole multi-part blob in one DIRECT
                    # call (e.g. Pulse sending its own voice via curl) gets each
                    # part as its own message instead of leaking the raw marker.
                    text = prompt[7:].strip()
                    parts = [p.strip() for p in text.split("===MSG===") if p.strip()]
                    for part in parts:
                        try:
                            await self._app.bot.send_message(
                                chat_id=self.config.chat_id,
                                text=part,
                                disable_web_page_preview=True,
                            )
                            self.conversation_log.log_direct(part)
                            logger.info("Direct message sent: %d chars", len(part))
                        except Exception as e:
                            logger.error("Direct send failed: %s", e)
                else:
                    # Log trigger prompt
                    self.conversation_log.log_trigger(prompt, trigger_id=trigger_id)

                    # Inject into the normal message pipeline
                    ctx = type("_Ctx", (), {"bot": self._app.bot})()
                    self._buffer.append(prompt)
                    self._buffer_triggers.append(trigger_id)
                    await self._schedule_debounce(ctx)
            else:
                writer.write(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 5\r\n\r\nempty")
                await writer.drain()
                writer.close()

        await asyncio.start_server(handle, "127.0.0.1", port)
        logger.info("Trigger server on 127.0.0.1:%d", port)

    # --- App setup ---

    def build_app(self) -> Application:
        """Build and configure the Telegram Application."""
        trigger_port = self.config.trigger_port

        async def _post_init(app: Application):
            self._app = app
            await self._refresh_bot_topic_info(app.bot, force=True)
            # Register bot commands menu
            commands = [
                ("clear", "Новая сессия"),
                ("compact", "Сжать контекст"),
                ("cancel", "Отменить текущую задачу"),
                ("cost", "Стоимость сессии"),
                ("model", "Сменить модель"),
                ("restart", "Перезапуск"),
                ("tasks", "Активные задачи (топики)"),
                ("tools", "Вывод тулов (compact/full/off)"),
                ("review", "Ревью контента"),
                ("sa", "Субагент по вопросу (параллельно)"),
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
            self._orphan_watcher = asyncio.create_task(self._watch_orphan_turns())
            self._stale_session_watcher = asyncio.create_task(self._watch_stale_sessions())
            await self._bg_status.cleanup_stale(app.bot)
            self._bg_status_watcher = asyncio.create_task(
                self._bg_status.run(lambda: self._app.bot if self._app else None)
            )
            if self.config.claude_update_interval > 0:
                self._claude_updater_task = asyncio.create_task(self._watch_claude_updates())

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
            await _cancel_bg_status_watcher()
            if self._stale_session_watcher and not self._stale_session_watcher.done():
                self._stale_session_watcher.cancel()
                try:
                    await self._stale_session_watcher
                except asyncio.CancelledError:
                    pass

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
        # Неизвестные слэш-команды (не наши) → форвард в Claude как есть.
        # Регистрируется ПОСЛЕ наших CommandHandler'ов, поэтому /clear, /review и
        # т.п. перехватывают они, а /goal, /code-review, /loop, /schedule и любые
        # команды Claude Code уходят в сессию (Claude Code их разворачивает сам).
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
