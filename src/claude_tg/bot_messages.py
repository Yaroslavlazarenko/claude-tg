"""Incoming messages: buffering, debouncing and mid-turn injection."""
import asyncio
import functools
import json
import logging
import time
import weakref
from collections import OrderedDict

from telegram import Update
from telegram.ext import ContextTypes

from .message_context import _extract_rich_text, _format_forward_origin, _format_reply_context
from .session import _ChatSession

logger = logging.getLogger(__name__)

_RECENT_MESSAGES = 50  # per session: edits of older messages go unnoticed
_EDIT_NOTE = "[The user edited an earlier message. New text:]"
_ATTACHMENT_KINDS = {
    "video": "video", "animation": "animation/gif", "sticker": "sticker", "poll": "poll",
    "video_note": "video_note", "contact": "contact", "story": "story",
}


class _Entry(str):
    """A buffered text that knows which Telegram message it is, so that an edit can find it."""

    def __new__(cls, text: str, message_id: int | None = None):
        entry = super().__new__(cls, text)
        entry.message_id = message_id
        return entry


class _Inbox:
    """What a session remembers about its incoming messages, besides the buffer."""

    def __init__(self):
        # message_id → (text or caption, path of the uploaded file)
        self.recent: OrderedDict[int | None, tuple[str, str | None]] = OrderedDict()
        # Loop time at which the buffer goes to Claude; None if nobody waits for that
        self.due: float | None = None


def _message_text(message) -> str:
    """Text or caption, as the user wrote it."""
    return (
        getattr(message, "text", None) or getattr(message, "caption", None) or _extract_rich_text(message) or ""
    )


def _attachment_label(message) -> str:
    """Name an attachment that Claude does not get as a file, or whose file name says too little."""
    def get(name: str):
        return getattr(message, name, None)

    if any(get(kind) for kind in ("text", "photo", "document", "voice", "video", "video_note", "animation")) or _extract_rich_text(message) is not None:
        return ""
    if audio := get("audio"):
        hint = " — ".join(p for p in (getattr(audio, "performer", None), getattr(audio, "title", None)) if p)
        return "[audio track]" + (f" {hint}" if hint else "")
    if loc := get("location"):
        kind = f"location {loc.latitude:.6f},{loc.longitude:.6f}"
        if getattr(loc, "live_period", None):
            kind += " (live)"
        venue = get("venue")
        if place := " · ".join(x for x in (getattr(venue, "title", None), getattr(venue, "address", None)) if x):
            kind += f" — {place}"
    else:
        kind = next((label for name, label in _ATTACHMENT_KINDS.items() if get(name)), "unknown")
    return f"[{kind}]"


def _format_media_failure(kind: str, attachment, error: Exception) -> str:
    """Build a descriptive fallback note when a video/video_note/animation cannot be downloaded."""
    details: list[str] = []
    if file_name := getattr(attachment, "file_name", None):
        details.append(file_name)
    file_size = getattr(attachment, "file_size", None)
    if isinstance(file_size, int) and file_size > 0:
        if file_size >= 1024 * 1024:
            details.append(f"{file_size / (1024 * 1024):.1f} MB")
        else:
            details.append(f"{file_size / 1024:.0f} KB")
    duration = getattr(attachment, "duration", None)
    if isinstance(duration, int) and duration > 0:
        details.append(f"{duration}s")
    width = getattr(attachment, "width", None)
    height = getattr(attachment, "height", None)
    length = getattr(attachment, "length", None)
    if isinstance(width, int) and isinstance(height, int) and width > 0 and height > 0:
        details.append(f"{width}x{height}")
    elif isinstance(length, int) and length > 0:
        details.append(f"{length}x{length}")
    meta = ", ".join(details)
    reason = str(error).strip() or type(error).__name__
    label = f"{kind} could not be downloaded"
    if meta:
        return f"[{label}: {meta} — {reason}]"
    return f"[{label} — {reason}]"


def _has_waiting(chat: _ChatSession) -> bool:
    return bool(chat.buffer or chat.buffer_photos or chat.buffer_docs)


def _is_over(task: asyncio.Task | None) -> bool:
    return task is None or task.done()


class MessagesMixin:
    """Incoming messages: buffering, debouncing and mid-turn injection."""

    @functools.cached_property
    def _inboxes(self) -> "weakref.WeakKeyDictionary[_ChatSession, _Inbox]":
        return weakref.WeakKeyDictionary()

    def _inbox(self, chat: _ChatSession) -> _Inbox:
        return self._inboxes.setdefault(chat, _Inbox())

    # --- What Claude gets to read ---

    def _reply_context(self, message, context: ContextTypes.DEFAULT_TYPE | None = None) -> str | None:
        bot_obj = getattr(context, "bot", None) if context is not None else None
        bot_id = getattr(bot_obj, "id", None)
        if not isinstance(bot_id, int) or isinstance(bot_id, bool):
            bot_id = getattr(self, "_bot_id", None)
        return _format_reply_context(message, bot_id=bot_id)

    def _compose(self, message, context: ContextTypes.DEFAULT_TYPE, text: str) -> str:
        """The message with what it replies to, where it was forwarded from and what is attached."""
        fwd = _format_forward_origin(message)
        label = _attachment_label(message)
        if fwd and not text and message.photo:
            label = "(photo without caption)"
        elif fwd and not text and message.document:
            label = "(file without caption)"
        elif fwd and not text and message.video:
            label = "(video without caption)"
        elif fwd and not text and message.video_note:
            label = "(video note without caption)"
        elif fwd and not text and message.animation:
            label = "(animation without caption)"
        head = " ".join(part for part in (fwd, label) if part)
        body = f"{head}:\n{text}" if head and text else head or text
        reply_ctx = self._reply_context(message, context)
        return "\n\n".join(part for part in (reply_ctx, body) if part)

    def _remember(self, chat: _ChatSession, message, path: str | None = None) -> None:
        """Keep the text of a message, to tell later what an edit has changed."""
        recent = self._inbox(chat).recent
        recent[getattr(message, "message_id", None)] = (_message_text(message), path)
        while len(recent) > _RECENT_MESSAGES:
            recent.popitem(last=False)

    def _reopen_closed_task(self, chat: _ChatSession) -> None:
        if chat.is_task and chat.status == "closed":
            chat.status = "working"
            chat.status_note = ""
            chat.topic_deleted = False
            chat.record_event("REOPENED", "user posted in closed topic")
            self._save_tasks_state()

    async def _accept(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE, chat: _ChatSession,
        *, path: str | None = None, transcript: str | None = None, note: str | None = None,
    ):
        """Buffer a new message for Claude: its own text, or the transcript of a voice message."""
        message = update.message
        text = _message_text(message) if transcript is None else transcript
        entry = self._compose(message, context, text)
        if note:
            entry = f"{note}\n{entry}" if entry else note
        logger.info(
            "message (chat=%s): text_len=%d, entry_len=%d, file=%s", chat.chat_id, len(text), len(entry), bool(path)
        )
        self._remember(chat, message, path)
        self._reopen_closed_task(chat)
        if entry:
            # An edit changes the caption of a voice message, so it must not find the transcript.
            message_id = getattr(message, "message_id", None) if transcript is None else None
            chat.buffer.append(_Entry(entry, message_id))
        await self._schedule_debounce(context, chat)

    # --- Handlers ---

    async def _answer_question(self, update: Update, chat: _ChatSession) -> bool:
        """Use the text as the answer to ask_user_with_buttons if "Other" was chosen there."""
        if not chat.waiting_text_for_askq:
            return False
        qid = chat.waiting_text_for_askq
        chat.waiting_text_for_askq = None
        queue_file = self._asking_queue_dir / f"{qid}.json"
        if not queue_file.exists():
            return False
        text = _message_text(update.message)
        try:
            data = json.loads(queue_file.read_text(encoding="utf-8"))
            data["status"] = "answered"
            data["answer"] = text
            queue_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        except (json.JSONDecodeError, OSError):
            return False
        self._remember(chat, update.message)
        await update.message.reply_text(f"✅ {text}")
        return True

    async def handle_text(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Text, and slash commands that are not ours: those are for Claude Code."""
        chat = self._chat_for_update(update)
        if not chat:
            return
        if not await self._answer_question(update, chat):
            await self._accept(update, context, chat)

    async def handle_rich_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle forwarded/incoming Bot API 10.3 `rich_message` updates."""
        rich = (getattr(update.message, "api_kwargs", None) or {}).get("rich_message")
        if rich is None:
            return
        logger.info("rich message: keys=%s", sorted(rich) if isinstance(rich, dict) else type(rich).__name__)
        await self.handle_text(update, context)

    async def _receive_file(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE, save, attachment, into: str, name: str
    ):
        """Download an attachment and buffer it together with its caption."""
        chat = self._chat_for_update(update)
        if not chat:
            return
        try:
            path = await save(attachment, context.bot, owner=self._media_owner(chat))
        except Exception:
            logger.exception("Could not save %s", name)
            await update.message.reply_text(f"⚠️ Could not receive {name}, please send it again.")
            return
        if (meta := self.media.get_meta(path)):
            self.conversation_log.log_upload(meta, chat_id=chat.chat_id)
        getattr(chat, into).append(path)
        await self._accept(update, context, chat, path=path)

    async def handle_photo(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        photo = update.message.photo[-1]  # highest resolution
        await self._receive_file(update, context, self.media.save_photo, photo, "buffer_photos", "the photo")

    async def handle_document(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        doc = update.message.document
        name = f"«{getattr(doc, 'file_name', None) or 'file'}»"
        await self._receive_file(update, context, self.media.save_document, doc, "buffer_docs", name)

    async def handle_audio(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Audio files (music tracks) — download to disk and treat as a file
        attachment so the path reaches Claude (e.g. music-library skill)."""
        audio = update.message.audio
        await self._receive_file(update, context, self.media.save_audio, audio, "buffer_docs", "the audio")

    async def handle_voice(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat = self._chat_for_update(update)
        if not chat:
            return
        if not self.config.groq_api_key:
            await update.message.reply_text("🎤 Voice requires GROQ_API_KEY env var.")
            return
        try:
            ogg_path = await self.media.save_voice(update.message.voice, context.bot, owner=self._media_owner(chat))
            text = await self.media.transcribe_voice(ogg_path, self.config.groq_api_key)
        except Exception as e:
            logger.exception("Voice transcription failed")
            await update.message.reply_text(f"🎤 Transcription error: {str(e)[:200] or type(e).__name__}")
            return
        if text:
            await self._accept(update, context, chat, transcript=text)

    async def _receive_video_media(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE, save, attachment, kind: str
    ):
        """Download a video, video_note, or animation; on failure/oversize, still pass metadata to Claude."""
        chat = self._chat_for_update(update)
        if not chat:
            return
        try:
            path = await save(attachment, context.bot, owner=self._media_owner(chat))
        except Exception as e:
            logger.warning("Could not download %s: %s", kind, e)
            note = _format_media_failure(kind, attachment, e)
            await self._accept(update, context, chat, note=note)
            return
        if (meta := self.media.get_meta(path)):
            self.conversation_log.log_upload(meta, chat_id=chat.chat_id)
        chat.buffer_docs.append(path)
        await self._accept(update, context, chat, path=path)

    async def handle_video(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        video = update.message.video
        await self._receive_video_media(update, context, self.media.save_video, video, "video")

    async def handle_video_note(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        video_note = update.message.video_note
        await self._receive_video_media(update, context, self.media.save_video_note, video_note, "video_note")

    async def handle_animation(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        animation = update.message.animation
        await self._receive_video_media(update, context, self.media.save_animation, animation, "animation")

    async def handle_other(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Catch-all for message types no specific handler covers (sticker, poll,
        location, contact, story, etc.)."""
        chat = self._chat_for_update(update)
        if not chat or update.message is None:
            return
        await self._accept(update, context, chat)

    async def handle_edited_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Correct a message that still waits, or tell Claude the new text of one it already has.

        Telegram also reports edits that change nothing visible and every move of a live
        location, so only a new text counts.
        """
        message = update.edited_message
        chat = self._chat_for_update(update)
        if not chat or message is None:
            return
        recent = self._inbox(chat).recent
        old_text, path = recent.get(message.message_id, (None, None))
        text = _message_text(message)
        if old_text is None or text == old_text:
            return
        recent[message.message_id] = (text, path)
        self._reopen_closed_task(chat)

        buffer = chat.buffer
        index = next(
            (i for i, e in enumerate(buffer) if getattr(e, "message_id", None) == message.message_id), len(buffer)
        )
        waiting = path in chat.buffer_photos + chat.buffer_docs or any(
            not e.startswith(_EDIT_NOTE) for e in buffer[index:index + 1]
        )
        entry = self._compose(message, context, text)
        if not waiting or entry.lstrip().startswith("/"):  # an edit must not run a command
            entry = f"{_EDIT_NOTE}\n{entry or '(empty)'}"
        logger.info("edited message (chat=%s): text_len=%d, still waiting=%s", chat.chat_id, len(text), waiting)
        buffer[index:index + 1] = [_Entry(entry, message.message_id)] if entry else []
        await self._schedule_debounce(context, chat)

    # --- Handing the buffer over ---

    async def _schedule_debounce(self, context: ContextTypes.DEFAULT_TYPE, chat: _ChatSession | None = None):
        """Hand the buffer to Claude once no message has come for `debounce_timeout` seconds.

        Called for every message, and at the end of a turn for what is still waiting. A session
        has one task that waits and then starts a turn, and one that waits and then injects into
        the running turn. A new message only moves the deadline: a task that has begun to send
        is never cancelled, it looks at the deadline again afterwards.
        """
        chat = chat or self._primary_chat
        self._inbox(chat).due = asyncio.get_running_loop().time() + chat.debounce_timeout
        if chat.runner.is_processing:
            chat.pending_context = context
            if _is_over(chat.inject_task):
                chat.inject_task = asyncio.create_task(self._inject_when_quiet(context, chat))
        elif _is_over(chat.debounce_task) or chat.debounce_task is asyncio.current_task():
            # The latter: _process_buffer calls this as its last step, from inside the debounce
            # task that runs it. That task is about to end, so the rest needs a new one.
            chat.debounce_task = asyncio.create_task(self._process_when_quiet(context, chat))

    async def _process_now(self, context: ContextTypes.DEFAULT_TYPE, chat: _ChatSession):
        """Start a turn with the buffer at once, and return without waiting for its end."""
        self._inbox(chat).due = asyncio.get_running_loop().time()
        chat.debounce_task = asyncio.create_task(self._process_when_quiet(context, chat))
        await asyncio.sleep(0)  # the task takes the buffer here, before another message can join it

    async def _process_when_quiet(self, context: ContextTypes.DEFAULT_TYPE, chat: _ChatSession):
        """`debounce_task`: wait for the deadline, then run a turn."""
        inbox = self._inbox(chat)
        while inbox.due is not None and not self._shutting_down:
            wait = inbox.due - asyncio.get_running_loop().time()
            if wait > 0:
                await asyncio.sleep(wait)
                continue
            if chat.runner.is_processing:  # Claude began a turn of its own meanwhile
                await self._schedule_debounce(context, chat)
                return
            inbox.due = None
            chat.turn_started = chat.turn_last_event = time.time()  # see _takes_injections
            try:
                await self._process_buffer(context, chat)
            except Exception:
                logger.exception("Turn failed (chat=%s, thread=%s)", chat.chat_id, chat.thread_id)
                if _has_waiting(chat):  # it did not get as far as looking for new messages
                    await self._schedule_debounce(context, chat)
            if chat.debounce_task is not asyncio.current_task():
                return

    @staticmethod
    def _takes_injections(chat: _ChatSession) -> bool:
        """True once Claude has reacted to the prompt of this turn.

        Before that it may still be starting, or the prompt was not sent yet: a message
        injected now would overtake it, or go to a process that is about to be replaced.
        """
        reacted = chat.turn_last_event > chat.turn_started or not chat.turn_started
        return chat.runner.process_alive and reacted

    async def _inject_when_quiet(self, context: ContextTypes.DEFAULT_TYPE, chat: _ChatSession):
        """`inject_task`: wait for the deadline, then inject into the running turn."""
        inbox = self._inbox(chat)
        while inbox.due is not None and chat.runner.is_processing and not self._shutting_down:
            wait = inbox.due - asyncio.get_running_loop().time()
            if wait <= 0 and not self._takes_injections(chat):
                wait = 0.2
            if wait > 0:
                await asyncio.sleep(wait)
                continue
            inbox.due = None
            if not await self._inject_mid_turn(chat):
                break  # the next message tries again, or the end of the turn
        # The turn may have ended meanwhile, too early to see what is waiting now
        if _has_waiting(chat) and not chat.runner.is_processing and _is_over(chat.debounce_task):
            await self._schedule_debounce(context, chat)

    async def _inject_mid_turn(self, chat: _ChatSession | None = None) -> bool:
        """Send buffered messages to running process via stdin. False if they had to go back."""
        chat = chat or self._primary_chat
        queues = (chat.buffer, chat.buffer_photos, chat.buffer_docs, chat.buffer_triggers)
        taken = texts, photos, docs, triggers = [list(queue) for queue in queues]
        for queue in queues:
            queue.clear()
        text = "\n".join(texts)
        if not text and not photos and not docs:
            return True

        try:
            await chat.runner.inject(self.media.build_prompt(text, photos, docs))
        except BaseException as e:
            # Whatever the reason, Claude does not have them: back in front of newer messages
            for queue, items in zip(queues, taken):
                queue[:0] = items
            if not isinstance(e, Exception):
                raise
            logger.warning("Mid-turn inject failed (chat=%s), re-buffered: %r", chat.chat_id, e)
            return False

        chat.pending_injections += 1
        chat.turn_triggers.extend(triggers)
        files_meta = [m for p in photos + docs if (m := self.media.get_meta(p))]
        if not (triggers and not photos and not docs and text.lstrip().startswith("[TASK EVENT]")):
            self.conversation_log.log_user(text, files=files_meta or None, chat_id=chat.chat_id)
        return True
