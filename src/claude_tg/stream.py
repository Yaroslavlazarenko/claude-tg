"""Telegram message streaming with rate limiting and message chaining."""
import asyncio
import contextlib
import logging
import os
import random
from collections import deque

from telegram import InlineKeyboardMarkup, Message
from telegram.error import BadRequest, RetryAfter

from .message_chain import THINKING, THINKING_TAG, MessageChain, normalize_tool_mode
from .outbox import Outbox, QueuedMessage
from .tg_send import (
    RICH_ENABLED,
    edit_markdown,
    flood_wait,
    is_temporary,
    message_gone,
    send_markdown,
    topic_gone,
    with_retry,
)

logger = logging.getLogger(__name__)

# Native streaming (Bot API 10.4): the reply grows in an ephemeral draft
# (sendRichMessageDraft) with Telegram's own stop button instead of a
# "⏳ Thinking..." message that we keep editing. The finished text is persisted
# with sendRichMessage. If Telegram rejects drafts, the stream falls back to the
# edit path. CLAUDE_TG_DRAFT=0 turns it off.
DRAFT_ENABLED = RICH_ENABLED and os.environ.get("CLAUDE_TG_DRAFT", "1") != "0"

# Without events the live view is still renewed: it shows how long the current
# tool has been running, and a draft disappears after 30 s.
DRAFT_REFRESH = 10.0
EDIT_REFRESH = 20.0  # groups allow about 20 messages a minute

PLACEHOLDER = f"⏳ {THINKING}"
_PUSH_WAIT = 0.5  # how long an event of the turn may wait for the live view
_CANCEL_WAIT = 5.0  # how long a cancel button may wait for the last message
_MAX_PAUSE = 30.0  # between live updates while they keep failing


class TelegramStream:
    """Stream Claude output to Telegram with adaptive rate limiting and automatic message chaining.

    push_* only change the buffer. One background task (_run) makes all Telegram calls, so they
    never overlap, finished messages keep their order, and trouble with Telegram neither breaks
    nor holds up the turn.
    """

    # Atomic-message delimiter — same marker pulse.sh splits on. When it appears
    # in the streamed text, the buffer before it is finalized as its own Telegram
    # message and a fresh one starts. Keeps the convention uniform: ===MSG=== in
    # the model output → separate messages everywhere, not literal text in chat.
    SPLIT_MARKER = "===MSG==="

    def __init__(
        self,
        bot,
        chat_id: int,
        update_interval: float = 2.0,
        reply_markup: InlineKeyboardMarkup | None = None,
        message_thread_id: int | None = None,
        tool_mode: str = "compact",
        outbox: Outbox | None = None,
        on_topic_gone=None,
    ):
        self.bot = bot
        self.outbox = outbox or Outbox(None)
        self._on_topic_gone = on_topic_gone
        self.chat_id = chat_id
        self.message_thread_id = (
            int(message_thread_id)
            if message_thread_id and int(message_thread_id) != 1
            else None
        )
        self.update_interval = update_interval
        self.reply_markup = reply_markup
        self.tool_mode = normalize_tool_mode(tool_mode)
        self.chain = MessageChain(tool_mode=self.tool_mode)
        # Finished messages for _run: (entry in the outbox or None if empty, the next one continues it)
        self._finished: deque[tuple[QueuedMessage | None, bool]] = deque()
        self._closed = False
        self._task: asyncio.Task | None = None  # _run
        self._feeder: asyncio.Task | None = None  # the turn that this stream belongs to
        self._wake = asyncio.Event()
        self._idle = asyncio.Event()  # _run has nothing to do right now
        # Live view
        self._dirty = False
        self._last_update = float("-inf")
        self._not_before = 0.0  # Telegram asked us to wait, or the last update failed
        self._failures = 0
        # Draft mode state (disabled in groups/supergroups where drafts may not be supported)
        self.draft_mode = DRAFT_ENABLED and (chat_id >= 0)
        self.draft_id: int | None = None
        self._draft_ids: set[int] = set()
        # Edit mode state
        self._current_msg: Message | None = None
        self._shown: tuple[str, InlineKeyboardMarkup | None] | None = None
        self._reply_to: int | None = None

    def _thread_kwargs(self) -> dict:
        if self.message_thread_id:
            return {"message_thread_id": self.message_thread_id}
        return {}

    def owns_draft(self, draft_id) -> bool:
        return draft_id in self._draft_ids

    # --- Events of the turn -----------------------------------------------

    async def start(self) -> Message | None:
        """Show that the turn has begun. Returns the live message, if there is one already."""
        await self._changed()
        return self._current_msg

    async def push_text(self, text: str):
        if self._closed:
            return
        self.chain.append_text(text)
        # Split the stream into separate messages on ===MSG===. A delimiter that
        # straddles two deltas (e.g. "===MS" then "G===") just matches once the
        # remainder arrives — `in` is False until then, so nothing leaks.
        while (split := self.chain.split_on_marker(self.SPLIT_MARKER)) is not None:
            has_before, after = split
            if has_before:
                self._finish_message()
            else:
                self.chain = self.chain.successor()
            if after:
                self.chain.append_text(after)
        await self._changed()

    async def push_tool_call(self, line: str):
        self.chain.append_tool_call(line)
        await self._changed()

    async def push_tool_result(self, html: str):
        self.chain.append_text(html)
        await self._changed()

    async def push_notice(self, text: str):
        """Show a service line (e.g. context compaction) that is not part of the answer."""
        self.chain.append_notice(text)
        await self._changed()

    async def new_text_block(self):
        """The model starts a separate text block: keep it apart from the previous one."""
        self.chain.begin_text_block()

    async def tool_done(self):
        """The running tool returned; the model is working again."""
        self.chain.tool_done()
        await self._changed()

    async def set_model(self, model: str):
        """Show which model is answering right now."""
        if model == self.chain.model:
            return
        self.chain.model = model
        await self._changed()

    async def set_tool_mode(self, mode: str, reply_markup: InlineKeyboardMarkup | None = None):
        """Switch tool display mode live and immediately re-render the active message."""
        self.tool_mode = normalize_tool_mode(mode)
        self.chain.tool_mode = self.tool_mode
        if reply_markup is not None:
            self.reply_markup = reply_markup
        await self._changed(at_once=True)

    async def start_new_message(self):
        """Finalize current message and start a fresh one for continued output."""
        if self._closed:
            return
        self._finish_message()
        await self._changed(at_once=True)

    async def finalize(self, footer: str = "", cancelled: bool = False):
        """Put the rest of the answer into the chat. Only the first call counts, others wait for it."""
        if not self._closed:
            self._closed = True
            self._wake_worker()  # it runs as soon as we wait for it below
            if cancelled:
                self.chain.prepend_text("🛑 Cancelled\n\n")
            if footer:
                self.chain.set_footer(footer)
            self._split_long()
            # Silent pulse: a bare "---" means there is nothing to say
            raw = self.chain.current_text.strip()
            silent = len(raw) <= 5 and not raw.strip("-")
            self._hand_over("" if silent else self.chain.render())
        if self._task is not None:
            await asyncio.wait({self._task}, timeout=_CANCEL_WAIT if cancelled else None)

    # --- Buffer -----------------------------------------------------------

    def _split_long(self):
        """Hand over what no longer fits into one message."""
        while self.chain.needs_new_message:
            part = self.chain.complete_current()
            if not part:
                return
            self._hand_over(part, continued=True)

    def _finish_message(self):
        """Hand over the current message and continue in a new one. An empty one only disappears."""
        self._split_long()
        self._hand_over(self.chain.render())
        self.chain = self.chain.successor()

    def _hand_over(self, text: str, *, continued: bool = False):
        """Leave a finished message to _run. The outbox has it from now on, so a restart cannot lose it."""
        message = None
        if text.strip():
            message = self.outbox.put(
                chat_id=self.chat_id, text=text, thread_id=self.message_thread_id, sending=True
            )
        self._finished.append((message, continued))

    async def _changed(self, *, at_once: bool = False):
        """The view has changed: let _run show it, and wait for that only as long as Telegram is quick."""
        if self._closed:
            return
        if self._feeder is None or self._feeder.done():
            self._feeder = asyncio.current_task()
        self._dirty = True
        if at_once:
            self._last_update = float("-inf")
        if self._wake_worker():
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(_PUSH_WAIT):
                    await self._idle.wait()

    # --- Telegram ---------------------------------------------------------

    def _wake_worker(self) -> bool:
        """Have _run look at the buffer. False if it is busy; then it will look again by itself."""
        self._wake.set()
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run())
        elif not self._idle.is_set():
            return False
        self._idle.clear()
        return True

    async def _run(self):
        """Make all Telegram calls of this stream, until it is finalized."""
        now = asyncio.get_running_loop().time
        try:
            while True:
                self._wake.clear()
                while self._finished:
                    await self._persist(*self._finished.popleft())
                    self._dirty = True
                    self._last_update = float("-inf")
                if self._closed:
                    return
                if now() >= self._next_update():
                    if self._feeder.done():
                        return  # the turn was cancelled without finalize()
                    self._split_long()
                    if self._finished:
                        continue
                    await self._show()
                pause = self._next_update() - now()
                if pause <= 0:
                    pause = 1.0  # it did not work, and update_interval is 0
                self._idle.set()
                with contextlib.suppress(TimeoutError):
                    async with asyncio.timeout(pause):
                        await self._wake.wait()
                self._idle.clear()
        finally:
            self._idle.set()

    def _next_update(self) -> float:
        """When the live view may be shown (it has changed) or must be renewed (it has not)."""
        if self._dirty:
            interval = self.update_interval
        else:
            interval = DRAFT_REFRESH if self.draft_mode else EDIT_REFRESH
        return max(self._last_update + interval, self._not_before)

    async def _show(self):
        """Bring the live view up to date. Trouble is not waited out: the next update shows the current state."""
        now = asyncio.get_running_loop().time
        self._dirty = False
        try:
            if self.draft_mode:
                await self._show_draft()
            if not self.draft_mode:
                await self._show_message()
            self._failures = 0
        except Exception as e:
            if topic_gone(e) and self._on_topic_gone is not None:
                try:
                    new_tid = await self._on_topic_gone(self.message_thread_id)
                except Exception as rec_err:
                    logger.warning("Failed to recreate deleted topic %s: %s", self.message_thread_id, rec_err)
                    new_tid = None
                if new_tid is not None and new_tid != self.message_thread_id:
                    self.message_thread_id = new_tid or None
                    self._current_msg = None
                    self._dirty = True
                    self._failures = 0
                    self._not_before = 0.0
                    self._last_update = 0.0
                    return
            self._dirty = True
            if isinstance(e, RetryAfter):
                pause = flood_wait(e)
            else:
                pause = min(self.update_interval * 2 ** min(self._failures, 10), _MAX_PAUSE)
            self._failures += 1
            self._not_before = now() + pause
            logger.warning("Live update skipped, next one in %.0fs at the earliest: %s", pause, e)
        self._last_update = now()

    async def _show_draft(self):
        if self.draft_id is None:
            self.draft_id = random.randint(1, 2**31 - 1)
            self._draft_ids.add(self.draft_id)
        markdown = self.chain.render_live(draft=True) or THINKING_TAG
        try:
            await self.bot.do_api_request("sendRichMessageDraft", api_kwargs={
                "chat_id": self.chat_id, "draft_id": self.draft_id,
                "rich_message": {"markdown": markdown}, "can_stop": True,
                **self._thread_kwargs(),
            })
        except Exception as e:
            if is_temporary(e) or (topic_gone(e) and self._on_topic_gone is not None):
                raise
            logger.warning("Drafts rejected, falling back to message edits: %s (text length: %d)", e, len(markdown))
            self.draft_mode = False

    async def _show_message(self):
        if self._current_msg is None:
            if self.outbox.pending(self.chat_id):
                self._dirty = True  # later: opened now, it would end up above what is still to come
                return
            reply = {}
            if self._reply_to:
                reply = {"reply_to_message_id": self._reply_to, "allow_sending_without_reply": True}
            self._current_msg = await self.bot.send_message(
                chat_id=self.chat_id, text=PLACEHOLDER, reply_markup=self.reply_markup,
                **reply, **self._thread_kwargs(),
            )
            self._shown = (PLACEHOLDER, self.reply_markup)
            if not self.chain.current_text.strip():
                return
        text = self.chain.render_live(draft=False)
        view = (text if text.strip() else PLACEHOLDER, self.reply_markup)
        if view == self._shown:
            return
        try:
            await edit_markdown(
                self.bot, self.chat_id, self._current_msg, view[0],
                reply_markup=view[1], rich=RICH_ENABLED, max_wait=0,
            )
        except Exception as e:
            if message_gone(e):
                self._current_msg = None  # deleted by the user; the next update opens a new one
            raise
        self._shown = view

    async def _persist(self, message: QueuedMessage | None, continued: bool):
        """Put a finished message into the chat. With nothing to say, the live message only disappears."""
        live, self._current_msg = self._current_msg, None
        live_id = live.message_id if live else None
        self.draft_id = None  # the draft disappears once the message is sent, the next text gets its own
        self._reply_to = (self._reply_to or live_id) if continued else None
        if message is not None:
            await self.outbox.deliver(message, lambda: self._send_final(message.text, live), replaces=live_id)
        elif live is not None:
            await self._delete(live)

    async def _send_final(self, text: str, live: Message | None = None):
        """Turn the live message into the finished one or, if that does not work, send a new message."""
        max_wait = 60.0
        if live is not None:
            try:
                await edit_markdown(self.bot, self.chat_id, live, text, rich=RICH_ENABLED, max_wait=max_wait)
                return
            except Exception as e:
                logger.warning("Final edit failed in chat %s, sending a new message: %s", self.chat_id, e)
                if is_temporary(e):
                    max_wait = 0.0  # it has been waited out already
        if self._on_topic_gone is not None and self.message_thread_id is not None:
            try:
                await send_markdown(
                    self.bot,
                    self.chat_id,
                    text,
                    thread_id=self.message_thread_id,
                    rich=RICH_ENABLED,
                    max_wait=max_wait,
                    raise_on_topic_gone=True,
                )
            except BadRequest as e:
                if not topic_gone(e):
                    raise
                try:
                    new_tid = await self._on_topic_gone(self.message_thread_id)
                except Exception as rec_err:
                    logger.warning("Failed to resolve gone main topic %s: %s", self.message_thread_id, rec_err)
                    new_tid = None
                if new_tid is not None and new_tid != self.message_thread_id:
                    self.message_thread_id = new_tid or None
                await send_markdown(
                    self.bot,
                    self.chat_id,
                    text,
                    thread_id=self.message_thread_id,
                    rich=RICH_ENABLED,
                    max_wait=max_wait,
                )
        else:
            await send_markdown(
                self.bot, self.chat_id, text, thread_id=self.message_thread_id, rich=RICH_ENABLED, max_wait=max_wait
            )
        if live is not None:
            await self._delete(live)

    async def _delete(self, msg: Message):
        try:
            await with_retry(msg.delete, what="Deleting a live message", max_wait=15)
        except Exception as e:
            logger.warning("Live message in chat %s not deleted: %s", self.chat_id, e)
            if is_temporary(e):
                self.outbox.put(chat_id=self.chat_id, text="", replaces=msg.message_id)
