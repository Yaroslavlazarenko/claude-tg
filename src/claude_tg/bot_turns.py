"""Run Claude turns and stream them to Telegram."""
import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field

from telegram import InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import ContextTypes

from .bg_status import format_elapsed
from .formatter import format_tool_call, format_tool_result
from .message_context import normalize_thread_id
from .runner import EventType, RunnerEvent
from .session import _DEFERRED_DONE_GRACE_SECONDS, _ChatSession
from .stream import TelegramStream
from .subagent_stream import SubagentStreamer
from .tg_send import with_retry
from .turn_streams import _HeadlessStream, _LazyStream

logger = logging.getLogger(__name__)


_HANG_ALERT_SECONDS = 600.0
_TURN_CHECK_INTERVAL = 10.0


@dataclass
class _Turn:
    """A turn that is being streamed."""

    chat: _ChatSession
    stream: object
    subagents: SubagentStreamer | None  # None: headless, nothing goes to Telegram
    blocks: list[str] = field(default_factory=lambda: [""])  # the reply, one item per text block
    open_tools: dict[str, str] = field(default_factory=dict)  # calls without a result yet: id -> name
    tool_count: int = 0
    last_event: float = field(default_factory=time.monotonic)
    finished: bool = False
    skip_auto_task: bool = False
    demote_prompted: bool = False  # the user has been asked about moving to the background
    demote_choice: str | None = None  # "background" | "stay", set by the buttons

    @property
    def reply(self) -> str:
        blocks = [b for b in self.blocks if b.strip()]
        if len(blocks) == 1:
            return blocks[0]
        return "\n\n".join(b.strip("\n") for b in blocks)


def _footer(result: RunnerEvent, tool_count: int) -> str:
    parts = [f"⏱ {format_elapsed(result.duration_ms / 1000)}"]
    if result.num_turns > 1:
        parts.append(f"{result.num_turns} turns")
    if tool_count:
        parts.append("1 tool" if tool_count == 1 else f"{tool_count} tools")
    if result.context_pct is not None:
        parts.append(f"ctx {result.context_pct:.0f}%")
    if result.model:
        parts.append(result.model)
    return " · ".join(parts)


class TurnsMixin:
    """Run Claude turns and stream them to Telegram."""

    async def _stream_turn(
        self,
        events,
        stream,
        chat: _ChatSession | None = None,
        *,
        skip_auto_task: bool = False,
    ) -> bool:
        """Stream events from a single turn to Telegram. Returns True if RESULT received."""
        chat = chat or self._get_chat(getattr(stream, "chat_id", None) or self.config.chat_id)
        is_headless = bool(getattr(stream, "is_headless", False)) or (chat.is_task and not chat.has_topic)
        subagents = None
        if not is_headless:
            subagents = SubagentStreamer(
                stream.bot,
                stream.chat_id,
                message_thread_id=getattr(stream, "message_thread_id", None),
                work_dir=chat.work_dir,
                in_background=lambda tool_id: any(t.tool_use_id == tool_id for t in chat.runner.background_tasks()),
            )
        turn = _Turn(chat, stream, subagents, skip_auto_task=skip_auto_task)
        helpers = [
            asyncio.create_task(self._watch_for_hang(turn)),
            asyncio.create_task(self._show_models(turn)),
        ]
        auto_task_seconds = float(getattr(getattr(self, "config", None), "auto_task_seconds", 0.0) or 0.0)
        auto_task_helper = None
        if not chat.is_task and not skip_auto_task and auto_task_seconds > 0:
            auto_task_helper = asyncio.create_task(self._watch_for_auto_task(turn))
            helpers.append(auto_task_helper)
        result = None
        try:
            async for event in events:
                turn.last_event = time.monotonic()
                self._mark_turn_event(chat=turn.chat)
                if event.type == EventType.RESULT:
                    result = event
                    break
                try:
                    await self._handle_event(turn, event)
                except Exception:
                    # Trouble with the display must not end the turn
                    logger.exception("Failed to show %s (chat=%s)", event.type.name, turn.chat.chat_id)
        finally:
            turn.finished = True
            wait_demote = auto_task_helper is not None and turn.chat.demoted and not self._shutting_down
            for helper in helpers:
                if helper is auto_task_helper and wait_demote:
                    continue
                helper.cancel()
            await asyncio.gather(
                *(h for h in helpers if not (h is auto_task_helper and wait_demote)),
                return_exceptions=True,
            )
            if wait_demote and not auto_task_helper.done():
                try:
                    await asyncio.wait_for(auto_task_helper, timeout=5.0)
                except Exception:
                    auto_task_helper.cancel()
                    await asyncio.gather(auto_task_helper, return_exceptions=True)
            if turn.subagents is not None:
                await turn.subagents.finish_all()
            await self._clear_demote_prompt(turn)

        active_chat = turn.chat
        active_stream = turn.stream
        late_text = ""
        if result is not None and not turn.reply.strip() and result.text and result.text.strip():
            late_text = result.text  # e.g. /cost: the answer is only in the result
            turn.blocks.append(late_text)
        # Before the last calls to Telegram, which can take long: a restart meanwhile must not lose the reply
        reply = active_chat.last_reply = turn.reply
        active_chat.current_activity = ""
        active_chat.turn_replies.append(reply)
        self.conversation_log.log_assistant(reply, chat_id=active_chat.chat_id)
        if result is None:  # EOF without RESULT — process died
            active_chat.record_event("EOF", reply[:120])
            return False
        active_chat.session_cost += result.cost_usd
        active_chat.last_result_bg_tasks = result.active_bg_tasks
        active_chat.record_event("DONE", f"{result.duration_ms // 1000}s, {result.num_turns} turns: {reply[:120]}")
        try:
            if late_text:
                await active_stream.push_text(late_text)
            show_tools = self.get_tool_mode(active_chat.chat_id) != "off"
            await active_stream.finalize(footer=_footer(result, turn.tool_count if show_tools else 0))
        except Exception:
            logger.exception("Failed to finish the message (chat=%s)", active_chat.chat_id)
        return True

    async def _handle_event(self, turn: _Turn, event: RunnerEvent) -> None:
        """Show one event of a running turn, except RESULT."""
        # The reply and the counters come first: they must be right even if the display fails
        stream = turn.stream
        if event.type == EventType.TEXT_BLOCK:
            turn.blocks.append("")
            await stream.new_text_block()
        elif event.type == EventType.TEXT_DELTA:
            turn.blocks[-1] += event.text
            await stream.push_text(event.text)
        elif event.type == EventType.NOTICE:
            await stream.push_notice(event.text)
        elif event.type == EventType.TOOL_USE:
            turn.tool_count += 1
            turn.open_tools[event.tool_id] = event.tool_name
            await self._handle_tool_use(turn, event)
        elif event.type == EventType.TOOL_RESULT:
            tool_name = turn.open_tools.pop(event.tool_id, "")
            await self._handle_tool_result(turn, event, tool_name)

    async def _handle_tool_use(self, turn: _Turn, event: RunnerEvent) -> None:
        chat, stream = turn.chat, turn.stream
        if event.tool_name in ("Agent", "Task"):
            inp = event.tool_input or {}
            desc = inp.get("description", "")
            chat.current_activity = f"subagent: {desc[:80]}"
            chat.record_event("SUBAGENT", desc)
            if turn.subagents is not None:
                await turn.subagents.start(event.tool_id, desc, inp.get("subagent_type", ""))
            await stream.push_tool_call(format_tool_call(event.tool_name, inp))
            return
        try:
            inp_short = json.dumps(event.tool_input, ensure_ascii=False)[:120] if event.tool_input else ""
        except Exception:
            inp_short = ""
        chat.current_activity = f"{event.tool_name}({inp_short[:80]})"
        chat.record_event("TOOL", f"{event.tool_name}({inp_short})")
        self._upsert_restart_resume_entry(chat, last_tool_summary=f"{event.tool_name}({inp_short[:60]})")
        await stream.push_tool_call(format_tool_call(event.tool_name, event.tool_input))
        if chat.is_task and "ask_user_with_buttons" in event.tool_name:
            q_text = ""
            if isinstance(event.tool_input, dict):
                q_text = str(event.tool_input.get("question") or "").strip()
            await self._set_task_status_internal(
                chat,
                "needs_input",
                q_text[:220] or "Needs a choice or an answer",
                bot=stream.bot,
                notify_main=True,
            )

    async def _handle_tool_result(self, turn: _Turn, event: RunnerEvent, tool_name: str) -> None:
        chat, stream = turn.chat, turn.stream
        status_tag = "err" if event.is_error else "ok"
        chat.record_event("RESULT", f"{status_tag} ({len(event.text)} chars): {event.text[:100]}")
        if not turn.open_tools:  # else a parallel call is still running
            await stream.tool_done()
        if turn.subagents is not None and event.tool_id and turn.subagents.tracks(event.tool_id):
            await turn.subagents.finish(event.tool_id)
        elif "ask_user_with_buttons" in tool_name:
            if chat.is_task and chat.status == "needs_input":
                await self._set_task_status_internal(
                    chat, "working", "", bot=stream.bot, notify_main=False
                )
            # User answered via inline button — start fresh message
            await stream.start_new_message()
        elif self.config.verbose:
            await stream.push_tool_result(format_tool_result(event.text))

    async def _show_models(self, turn: _Turn) -> None:
        """Keep the live message up to date about which model answers."""
        async for model in turn.chat.runner.routed_models():
            try:
                await turn.stream.set_model(model)
            except Exception:
                logger.exception("Failed to show the model (chat=%s)", turn.chat.chat_id)

    @staticmethod
    def _is_waiting_for_user_input(turn: _Turn) -> bool:
        """True while the turn is blocked on ask_user_with_buttons button or 'Other' text input."""
        if getattr(turn.chat, "waiting_text_for_askq", None):
            return True
        return any("ask_user_with_buttons" in name for name in turn.open_tools.values())

    async def _watch_for_auto_task(self, turn: _Turn) -> None:
        """Offer to move a long-running General turn into a background Task.

        With `auto_task_confirm` (the default) the user decides with inline buttons:
        the turn keeps running in the chat unless "to background" is pressed. Without
        it the turn is demoted on its own, as before.
        """
        threshold = float(getattr(getattr(self, "config", None), "auto_task_seconds", 0.0) or 0.0)
        if threshold <= 0 or turn.chat.is_task or turn.skip_auto_task:
            return
        confirm = bool(getattr(getattr(self, "config", None), "auto_task_confirm", True))
        check_interval = min(1.0, max(0.02, threshold / 4.0))
        active_elapsed = 0.0
        last_tick = time.monotonic()
        while not turn.finished and not turn.chat.is_task and not self._shutting_down:
            await asyncio.sleep(check_interval)
            now = time.monotonic()
            dt = max(0.0, now - last_tick)
            last_tick = now
            if turn.finished or turn.chat.is_task or self._shutting_down:
                return
            if self._is_waiting_for_user_input(turn):
                continue
            active_elapsed += dt
            if active_elapsed < threshold:
                continue
            if confirm:
                if turn.demote_choice == "stay":
                    return  # the user wants this turn to stay in the chat
                if turn.demote_choice is None:
                    if not turn.demote_prompted:
                        turn.demote_prompted = True
                        await self._prompt_auto_task(turn, elapsed_seconds=active_elapsed)
                    continue  # wait for the button press; the turn keeps running
            try:
                demoted = await self._demote_turn_to_task(turn, elapsed_seconds=active_elapsed)
            except Exception:
                logger.exception("Auto-taskify failed (chat=%s)", turn.chat.chat_id)
                return
            if demoted or turn.finished or turn.chat.is_task:
                return
            await asyncio.sleep(min(5.0, check_interval * 5))

    async def _prompt_auto_task(self, turn: _Turn, *, elapsed_seconds: float) -> None:
        """Ask the user whether to move the running turn into the background."""
        chat = turn.chat
        token = uuid.uuid4().hex[:8]
        chat.demote_prompt = {
            "token": token,
            "turn": turn,
            "chat_id": chat.chat_id,
            "message_id": None,
        }
        text = (
            f"⏳ This is taking {format_elapsed(elapsed_seconds)}. "
            "Move it to a background Task and keep the chat free?"
        )
        keyboard = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("Yes, to background", callback_data=f"demote:{token}:yes"),
                    InlineKeyboardButton("No, keep here", callback_data=f"demote:{token}:no"),
                ]
            ]
        )
        chat.record_event("ASK", "move to the background?")
        try:
            bot = turn.stream.bot
            if chat.is_main:
                message = await self._send_main_message(
                    bot,
                    chat.chat_id,
                    text,
                    thread_id=chat.thread_id,
                    what="auto-task prompt",
                    reply_markup=keyboard,
                )
            else:
                kwargs = {"message_thread_id": chat.thread_id} if chat.thread_id else {}
                message = await with_retry(
                    lambda: bot.send_message(chat.chat_id, text, reply_markup=keyboard, **kwargs),
                    what="auto-task prompt",
                )
            chat.demote_prompt["message_id"] = getattr(message, "message_id", None)
        except Exception as e:
            # No prompt: the turn simply stays in the chat, as if the user said no
            logger.warning(
                "Could not ask about moving the turn to the background (chat=%s): %s",
                chat.chat_id,
                e,
            )

    async def _clear_demote_prompt(self, turn: _Turn) -> None:
        """Drop the open background prompt: the turn ended before or right after the answer."""
        chat = turn.chat
        prompt = getattr(chat, "demote_prompt", None)
        if not prompt:
            return
        chat.demote_prompt = None
        message_id = prompt.get("message_id")
        prompt_chat_id = prompt.get("chat_id") or chat.chat_id
        bot = getattr(turn.stream, "bot", None)
        if bot is None or not message_id:
            return
        if turn.demote_choice == "background" and not chat.demoted:
            try:  # pressed just as the turn ended: it stays in the chat
                await bot.edit_message_text(
                    chat_id=prompt_chat_id,
                    message_id=message_id,
                    text="✅ The turn finished in the chat — nothing left to move.",
                )
            except Exception as e:
                logger.debug("Could not update the background prompt: %s", e)
            return
        if turn.demote_choice is not None:
            return  # the button handler already tidied the message
        try:
            await bot.edit_message_reply_markup(
                chat_id=prompt_chat_id, message_id=message_id, reply_markup=None
            )
        except Exception as e:
            logger.debug("Could not clear the background prompt buttons: %s", e)

    async def _watch_for_hang(self, turn: _Turn) -> None:
        """Tell the user, once per hang, that the model does not answer."""
        alerted_at = 0.0  # last sign of life at the time of the last alert
        while True:
            await asyncio.sleep(_TURN_CHECK_INTERVAL)
            chat = turn.chat
            runner = chat.runner
            # Some of what Claude sends (its thinking, the work of subagents) is not in the events
            if runner.last_message_at > turn.last_event:
                turn.last_event = runner.last_message_at
                self._mark_turn_event(chat=chat)
            silence = time.monotonic() - turn.last_event
            if (
                turn.subagents is None
                or silence < _HANG_ALERT_SECONDS
                or alerted_at == turn.last_event
                or turn.open_tools
                or runner.has_active_background_tasks()
            ):
                continue
            alerted_at = turn.last_event
            model = runner.routed_model or runner.main_model or "the model"
            text = f"⚠️ No response from {model} for {int(silence // 60)} min. Send /cancel to stop this turn."
            logger.warning("%s (chat=%s, thread=%s)", text, chat.chat_id, chat.thread_id)
            try:
                await self._send_to_chat(turn.stream.bot, chat, text)
            except Exception as e:
                logger.warning("Failed to send the hang alert: %s", e)

    async def _send_to_chat(self, bot, chat: _ChatSession, text: str) -> None:
        if chat.is_main:
            await self._send_main_message(
                bot,
                chat.chat_id,
                text,
                thread_id=chat.thread_id,
                what="message about a turn",
            )
            return
        kwargs = {"message_thread_id": chat.thread_id} if chat.thread_id else {}
        await with_retry(lambda: bot.send_message(chat.chat_id, text, **kwargs), what="message about a turn")

    async def _show_error(self, bot, chat: _ChatSession, stream, error: Exception) -> None:
        """Tell the user that a turn failed: in its message, or else in a new one."""
        chat.record_event("ERROR", str(error)[:200])
        if chat.is_task and not chat.has_topic:
            return
        text = f"❌ Error: {str(error)[:3000]}"
        if stream is not None:
            try:
                await stream.push_notice(text)  # plain text, unlike the answer
                await stream.finalize()
                return
            except Exception as e:
                logger.warning("Failed to show an error in the message of the turn: %s", e)
        try:
            await self._send_to_chat(bot, chat, text)
        except Exception as e:
            logger.warning("Failed to send error message to Telegram (chat=%s): %s", chat.chat_id, e)

    async def _deliver_turn(
        self,
        events,
        stream,
        chat: _ChatSession,
        *,
        skip_auto_task: bool = False,
    ) -> bool:
        """Open the message of a turn and stream the turn into it."""
        chat.stream = stream
        self._upsert_restart_resume_entry(chat)
        try:
            await stream.start()
        except Exception as e:  # Telegram is down: Claude can work all the same
            logger.warning("Could not open a message (chat=%s): %s", chat.chat_id, e)
        self._upsert_restart_resume_entry(chat)
        got_result = await self._stream_turn(events, stream, chat=chat, skip_auto_task=skip_auto_task)
        active_stream = chat.stream or stream
        if not got_result:
            await active_stream.finalize()
        if chat.stream is active_stream:
            chat.stream = None
        return got_result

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
        main_tid = self.get_main_topic_id(cid)
        on_topic_gone = None
        if cid > 0 and main_tid is not None and tid == main_tid:
            async def _recreate_main(failed_tid: int | None) -> int | None:
                new_tid = await self._ensure_main_topic(
                    cid,
                    bot=getattr(context, "bot", None),
                    force_recreate=True,
                    failed_thread_id=failed_tid,
                )
                if new_tid is None and self._has_topics_enabled is False:
                    return 0  # topics were turned off: switch stream to root DM without deleted-topic warning
                return new_tid
            on_topic_gone = _recreate_main
        return TelegramStream(
            bot=context.bot,
            chat_id=cid,
            update_interval=self.config.update_interval,
            reply_markup=self._stream_keyboard(cid),
            message_thread_id=tid,
            tool_mode=mode,
            outbox=self.outbox,
            on_topic_gone=on_topic_gone,
        )

    async def _process_buffer(self, context: ContextTypes.DEFAULT_TYPE, chat: _ChatSession | None = None):
        """Process accumulated buffer."""
        chat = chat or self._primary_chat
        if chat.runner.is_processing:
            # Claude started a turn itself in the meantime: send the messages into that one
            await self._schedule_debounce(context, chat)
            return
        raw_texts = list(chat.buffer)
        photos = list(chat.buffer_photos)
        docs = list(chat.buffer_docs)
        chat.buffer.clear()
        chat.buffer_photos.clear()
        chat.buffer_docs.clear()
        triggers = list(chat.buffer_triggers)
        chat.turn_triggers.extend(triggers)
        chat.buffer_triggers.clear()

        user_texts = [t for t in raw_texts if not getattr(t, "is_auto_task_handoff", False)]
        has_handoff_trigger = len(user_texts) < len(raw_texts)
        text = "\n".join(raw_texts)
        if not text and not photos and not docs:
            return

        # Mark processing IMMEDIATELY — before any await — so triggers/messages
        # arriving during _check_session_timeout() or stream.start() are injected
        # instead of spawning a concurrent _process_buffer()
        started = self._begin_turn(chat)
        got_result = False

        try:
            await self._check_session_timeout(chat=chat, keep=photos + docs)
            # Re-assert: _check_session_timeout may call stop() which clears the flag
            chat.runner.is_processing = True
            self._touch_activity(chat=chat)
            self._write_turn_state(force=True, chat=chat)

            # Sync from message bus: inject messages Claude hasn't seen (main chats only)
            if not chat.is_task:
                bus_context = self._get_unseen_bus_messages(chat_id=chat.chat_id)
                if bus_context:
                    text = bus_context + "\n\n" + text

            is_pure_handoff = has_handoff_trigger and not user_texts and not photos and not docs
            user_visible_text = "\n".join(user_texts)
            chat.last_prompt = user_visible_text if has_handoff_trigger else text
            chat.status = "working"
            chat.status_note = ""
            chat.current_activity = "thinking…"
            chat.record_event("USER", (chat.last_prompt or text)[:160])
            self._notify_bg_status(chat)
            if chat.is_task:
                await self._sync_topic_title(chat, bot=getattr(context, "bot", None))

            prompt_text = text
            pending_handoff = getattr(chat, "pending_handoff", "")
            if pending_handoff:
                chat.pending_handoff = ""
                if not has_handoff_trigger:
                    prompt_text = f"{pending_handoff}\n\n{prompt_text}"

            prompt = self.media.build_prompt(prompt_text, photos, docs)
            files_meta = [m for p in photos + docs if (m := self.media.get_meta(p))]
            is_task_event_only = bool(
                triggers and not photos and not docs and text.lstrip().startswith("[TASK EVENT]")
            )
            if not is_pure_handoff and not is_task_event_only:
                self.conversation_log.log_user(chat.last_prompt, files=files_meta or None, chat_id=chat.chat_id)

            if is_pure_handoff:
                chat.stream = _LazyStream(
                    lambda: self._new_stream(
                        context,
                        chat_id=chat.chat_id,
                        thread_id=chat.thread_id,
                    ),
                    bot=getattr(context, "bot", None),
                    chat_id=chat.chat_id,
                    message_thread_id=chat.thread_id,
                )
            else:
                chat.stream = self._new_stream(
                    context,
                    chat_id=chat.chat_id,
                    thread_id=chat.thread_id,
                    headless=(chat.is_task and not chat.has_topic),
                )
            got_result = await self._deliver_turn(
                chat.runner.run(prompt),
                chat.stream,
                chat,
                skip_auto_task=is_pure_handoff,
            )
            # Stream any additional turns from mid-turn injections
            got_result = await self._drain_injected_turns(context, chat, started, got_result)

        except Exception as e:
            logger.exception("Error running Claude (chat=%s, thread=%s)", chat.chat_id, chat.thread_id)
            await self._show_error(context.bot, chat, chat.stream, e)
        finally:
            await self._end_turn(context, chat, started, got_result=got_result, from_orphan=False)

    def _begin_turn(self, chat: _ChatSession) -> float:
        """Mark the session busy. Without an await, so that no second turn can start meanwhile."""
        chat.runner.is_processing = True
        chat.stream = None
        chat.turn_replies = []
        chat.turn_started = chat.turn_last_event = time.time()
        return chat.turn_started

    async def _end_turn(
        self, context, chat: _ChatSession, started: float, *, got_result: bool, from_orphan: bool
    ) -> None:
        """Release the session after _begin_turn, which returned `started`."""
        if chat.turn_started > started:
            return  # this turn was cancelled, and the session already runs another one
        self._write_receipt(ok=got_result, chat=chat)
        chat.runner.is_processing = False
        chat.stream = None
        chat.pending_injections = chat.runner.unanswered_prompts
        if not self._shutting_down:
            chat.resume_attempts = 0
            self._remove_restart_resume_entry(chat)
        await self._finalize_task_status_after_turn(
            context, chat, got_result=got_result, from_orphan=from_orphan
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
        self, context, chat: _ChatSession, started: float, got_result: bool
    ) -> bool:
        """Stream the follow-up turns for injected messages that the turn did not take in."""
        # Another start time: cancelled after its result, the session already runs a newer turn
        while got_result and chat.turn_started == started and await chat.runner.wait_for_follow_up():
            chat.pending_injections = chat.runner.unanswered_prompts
            logger.info("Streaming pending turn from mid-turn injection (chat=%s, thread=%s)", chat.chat_id, chat.thread_id)
            stream = self._new_stream(
                context,
                chat_id=chat.chat_id,
                thread_id=chat.thread_id,
                headless=(chat.is_task and not chat.has_topic),
            )
            got_result = await self._deliver_turn(chat.runner.read_pending_turn(), stream, chat)
        return got_result

    # --- Orphan turns (started by Claude itself) ---

    async def _watch_orphan_turns(self):
        """Deliver turns that Claude started itself, without a user message."""
        while True:
            await asyncio.sleep(2)
            for chat in self._all_sessions():
                try:
                    self._check_idle_session(chat)
                except Exception:
                    logger.exception("Orphan turn watcher error (chat=%s)", chat.chat_id)

    def _check_idle_session(self, chat: _ChatSession) -> None:
        """Start what an idle session needs. Each job is a task of its own, so sessions never wait for each other."""
        runner = chat.runner
        if runner.is_processing or self._shutting_down:
            return
        chat.pending_injections = runner.unanswered_prompts
        if runner.process_alive and runner.has_pending_events():
            started = self._begin_turn(chat)
            self._start_job(self._deliver_orphan_turn(chat, started), "orphan-turn")
        elif chat.is_task and (
            chat.deferred_task_done or chat.last_result_bg_tasks or runner.has_active_background_tasks()
        ):
            if runner.process_alive:
                self._start_job(self._maybe_finalize_deferred_task_done(chat), "deferred-task")
            else:
                self._start_job(self._maybe_clear_dead_deferred_task(chat), "dead-task")

    def _start_job(self, coro, name: str) -> None:
        """Like _start_background, for something that ends by itself."""
        def _done(task: asyncio.Task) -> None:
            if task in self._background:
                self._background.remove(task)
            if not task.cancelled() and task.exception():
                logger.error("Background job %s failed", name, exc_info=task.exception())

        self._start_background(coro, name).add_done_callback(_done)

    async def _deliver_orphan_turn(self, chat: _ChatSession, started: float) -> None:
        """Stream a turn that Claude started itself. The session is already marked busy."""
        logger.info("Orphan turn (chat=%s, thread=%s): streaming pending events to Telegram", chat.chat_id, chat.thread_id)
        ctx = type("_Ctx", (), {"bot": self._app.bot})()
        got_result = False
        try:
            self._write_turn_state(force=True, chat=chat)
            self._notify_bg_status(chat)
            if chat.is_task and not chat.has_topic:
                stream = _HeadlessStream(bot=self._app.bot, chat_id=chat.chat_id)
            else:
                stream = _LazyStream(
                    lambda: self._new_stream(ctx, chat_id=chat.chat_id, thread_id=chat.thread_id),
                    bot=self._app.bot,
                    chat_id=chat.chat_id,
                    message_thread_id=chat.thread_id,
                )
            got_result = await self._deliver_turn(chat.runner.read_pending_turn(), stream, chat)
            # Drain any user messages injected while the orphan turn ran
            got_result = await self._drain_injected_turns(ctx, chat, started, got_result)
        except Exception as e:
            logger.exception("Error in an orphan turn (chat=%s, thread=%s)", chat.chat_id, chat.thread_id)
            await self._show_error(ctx.bot, chat, chat.stream, e)
        finally:
            await self._end_turn(ctx, chat, started, got_result=got_result, from_orphan=True)
