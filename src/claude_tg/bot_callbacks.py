"""Inline button and native stop button handlers."""
import json
import logging

from telegram import Update
from telegram.constants import CallbackQueryLimit
from telegram.error import BadRequest, TelegramError
from telegram.ext import ContextTypes

from .bg_status import is_active_headless_task
from .message_context import _extract_thread_id
from .message_chain import TOOL_MODE_DESCRIPTIONS, TOOL_MODES, next_tool_mode
from .session import _ChatSession
from .tg_send import with_retry

logger = logging.getLogger(__name__)


def _query_chat_id(query) -> int:
    """Chat of the pressed button. An inaccessible message may have `chat` but no `chat_id`."""
    message = query.message
    if message is None:
        return query.from_user.id
    return message.chat_id if hasattr(message, "chat_id") else message.chat.id


async def _answer(query, text: str = "") -> None:
    """Tell Telegram that a button press is handled, with an optional toast.

    Telegram refuses this for an old press, made while the bot was restarting, say.
    The button must do its work all the same.
    """
    try:
        await query.answer(text[: CallbackQueryLimit.ANSWER_CALLBACK_QUERY_TEXT_LENGTH] or None)
    except TelegramError as e:
        logger.info("Button press %s not answered: %s", query.data, e)


class CallbacksMixin:
    """Inline button and native stop button handlers."""

    def _chat_for_query(self, query, chat_id: int) -> _ChatSession:
        """Session of the pressed button."""
        message = query.message
        if message is not None and not getattr(message, "is_accessible", True):
            # It does not tell its topic any more: find the turn that writes to this message
            for task in self._tasks.values():
                message_id, _ = self._extract_stream_message_info(task.stream)
                if task.chat_id == chat_id and message_id == message.message_id:
                    return task
        return self._get_chat(chat_id, thread_id=_extract_thread_id(message, chat_id))

    async def handle_demote_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle the yes/no buttons of the "move this turn to the background?" prompt."""
        query = update.callback_query
        chat_id = _query_chat_id(query)
        if not self.config.is_chat_allowed(query.from_user.id) and not self.config.is_chat_allowed(chat_id):
            await _answer(query)
            return
        parts = (query.data or "").split(":")
        if len(parts) != 3:
            await _answer(query, "❌")
            return
        _, token, action = parts
        chat = self._chat_for_query(query, chat_id)
        prompt = getattr(chat, "demote_prompt", None) or {}
        turn = prompt.get("turn")
        if turn is None or prompt.get("token") != token:
            await _answer(query, "⏰ Expired")
            try:
                await query.edit_message_reply_markup(reply_markup=None)
            except Exception:
                pass
            return
        chat.demote_prompt = None
        if turn.finished or not chat.runner.is_processing:
            await _answer(query, "✅ Already done")
            try:
                await query.edit_message_text("✅ The turn finished in the chat.")
            except Exception:
                pass
            return
        if action == "yes":
            turn.demote_choice = "background"
            await _answer(query, "➡️ Moving to the background")
            text = "➡️ Moving this to a background task…"
        else:
            turn.demote_choice = "stay"
            await _answer(query, "👍 Staying here")
            text = "👍 Continuing in this chat."
        try:
            await query.edit_message_text(text)
        except Exception:
            pass

    async def handle_cancel_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        query = update.callback_query
        await _answer(query)
        chat_id = _query_chat_id(query)
        if not self.config.is_chat_allowed(query.from_user.id) and not self.config.is_chat_allowed(chat_id):
            return
        chat = self._chat_for_query(query, chat_id)
        if query.data == "claude_cancel":
            if not chat.runner.is_processing:
                try:
                    await query.edit_message_text("Nothing running.")
                except (BadRequest, TypeError) as e:
                    # Pressed twice, deleted or too old; PTB raises TypeError without a message to edit
                    logger.debug("Pressed message not updated: %s", e)
                return
            if stream := await self._interrupt_turn(chat):
                await stream.finalize(cancelled=True)

    async def handle_stop_bg_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle inline stop buttons on the headless background-task status message."""
        query = update.callback_query
        if query is None:
            return
        chat_id = _query_chat_id(query)
        if not self.config.is_chat_allowed(query.from_user.id) and not self.config.is_chat_allowed(chat_id):
            await _answer(query)
            return
        data = query.data or ""
        parts = data.split(":", 1)
        if len(parts) != 2 or parts[0] != "stop_bg":
            await _answer(query)
            return
        try:
            tid = int(parts[1])
        except ValueError:
            await _answer(query, "Invalid task ID")
            return
        task = self._find_task(tid)
        if task is None or not task.is_task or task.has_topic or not is_active_headless_task(task):
            await _answer(query, "Task already stopped")
            self._notify_bg_status()
            return
        label = (task.title or f"Task {tid}").strip()[:30]
        await _answer(query, f"⏹ Stopping: {label}")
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
        chat_id = _query_chat_id(query)
        if not self.config.is_chat_allowed(query.from_user.id) and not self.config.is_chat_allowed(chat_id):
            await _answer(query)
            return
        data = query.data or ""
        parts = data.split(":")
        action = parts[1] if len(parts) > 1 else ""

        if action == "toggle":
            if len(parts) > 2:
                try:
                    chat_id = int(parts[2])
                except ValueError:
                    pass
            chat = self._chat_for_query(query, chat_id)
            new_mode = next_tool_mode(self.get_tool_mode(chat_id))
            self.set_tool_mode(chat_id, new_mode)
            if chat.stream is not None and hasattr(chat.stream, "set_tool_mode"):
                await chat.stream.set_tool_mode(new_mode, reply_markup=self._stream_keyboard(chat_id))
            await _answer(query, f"Tools: {new_mode} — {TOOL_MODE_DESCRIPTIONS[new_mode]}")
            return

        if action == "set" and len(parts) > 2:
            target = parts[2].strip().lower()
            if target not in TOOL_MODES:
                await _answer(query, "Unknown mode")
                return
            chat = self._chat_for_query(query, chat_id)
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
            await _answer(query, f"Tools: {mode} — {TOOL_MODE_DESCRIPTIONS[mode]}")
            return

        await _answer(query)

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
        if stream := await self._interrupt_turn(chat):
            await stream.finalize(cancelled=True)

    # --- Ask with buttons callback ---

    async def _handle_asking_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle inline button clicks from ask_user_with_buttons."""
        query = update.callback_query
        chat_id = _query_chat_id(query)
        if not self.config.is_chat_allowed(query.from_user.id) and not self.config.is_chat_allowed(chat_id):
            await _answer(query)
            return
        chat = self._chat_for_query(query, chat_id)

        # Parse: askq:{qid}:{action}
        parts = query.data.split(":", 2)
        if len(parts) < 3:
            await _answer(query, "❌")
            return

        _, qid, action = parts
        queue_file = self._asking_queue_dir / f"{qid}.json"

        if not queue_file.exists():
            await _answer(query, "⏰ Expired")
            try:
                await query.edit_message_reply_markup(reply_markup=None)
            except Exception:
                pass
            return

        try:
            data = json.loads(queue_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            await _answer(query, "❌ Error")
            return

        options = data.get("options", [])
        multi_select = data.get("multi_select", False)

        # "Other" — wait for text input
        if action == "other":
            chat.waiting_text_for_askq = qid
            await _answer(query)
            try:
                await query.edit_message_reply_markup(reply_markup=None)
            except Exception:
                pass
            if chat.is_main:
                await self._send_main_message(
                    context.bot,
                    chat.chat_id,
                    "✏️ Type your own answer:",
                    thread_id=chat.thread_id,
                    what="request for a typed answer",
                    max_wait=10.0,  # other updates wait meanwhile
                    use_kwargs=True,
                )
            else:
                send_kwargs = {"message_thread_id": chat.thread_id} if chat.thread_id else {}
                await with_retry(
                    lambda: context.bot.send_message(
                        chat_id=chat.chat_id,
                        text="✏️ Type your own answer:",
                        **send_kwargs,
                    ),
                    what="request for a typed answer",
                    max_wait=10.0,  # other updates wait meanwhile
                )
            return

        # "Done" for multi-select
        if action == "done" and multi_select:
            selected = data.get("selected", [])
            if not selected:
                await _answer(query, "Pick at least one option")
                return
            data["status"] = "answered"
            data["answer"] = selected
            queue_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            await _answer(query, "✅")
            try:
                await query.edit_message_text(
                    f"{data['question']}\n\n✅ Selected: {', '.join(selected)}"
                )
            except Exception:
                pass
            return

        # Regular option click
        try:
            idx = int(action)
        except ValueError:
            await _answer(query, "❌")
            return

        if idx >= len(options):
            await _answer(query, "❌")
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
            await _answer(query, f"{'✅' if selected_text in selected else '⬜'} {selected_text}")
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
        await _answer(query, f"✅ {selected_text}")
        try:
            await query.edit_message_text(
                f"{data['question']}\n\n✅ {selected_text}"
            )
        except Exception:
            pass
