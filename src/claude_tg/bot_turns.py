"""Run Claude turns and stream them to Telegram."""
import asyncio
import json
import logging
import time

from telegram.ext import ContextTypes

from .formatter import format_tool_call, format_tool_result
from .message_context import normalize_thread_id
from .runner import EventType
from .session import _DEFERRED_DONE_GRACE_SECONDS, _ChatSession
from .stream import TelegramStream
from .subagent_stream import SubagentStreamer
from .turn_streams import _HeadlessStream, _LazyStream

logger = logging.getLogger(__name__)


class TurnsMixin:
    """Run Claude turns and stream them to Telegram."""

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
                            q_text[:220] or "Needs a choice or an answer",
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
                        await stream.push_tool_call("✅ Subagent finished")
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
            outbox=self.outbox,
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

    # --- Orphan turns (started by Claude itself) ---

    async def _watch_orphan_turns(self):
        """Deliver turns that Claude started itself, without a user message."""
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
