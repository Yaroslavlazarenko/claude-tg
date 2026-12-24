"""Incoming messages: buffering, debouncing and mid-turn injection."""
import asyncio
import json
import logging

from telegram import Update
from telegram.ext import ContextTypes

from .message_context import _extract_rich_text, _format_forward_origin, _format_reply_context
from .session import _ChatSession

logger = logging.getLogger(__name__)


class MessagesMixin:
    """Incoming messages: buffering, debouncing and mid-turn injection."""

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
            await update.message.reply_text("⚠️ Could not receive the photo, please send it again.")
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
            body = f"{fwd} (photo without caption)"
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
            name = (update.message.document.file_name if update.message.document else None) or "file"
            await update.message.reply_text(f"⚠️ Could not receive «{name}», please send it again.")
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
            body = f"{fwd} (file without caption)"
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
            await update.message.reply_text("⚠️ Could not receive the audio, please send it again.")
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
        note = "[audio track]" + (f" {hint}" if hint else "")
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
