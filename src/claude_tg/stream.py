"""Telegram message streaming with rate limiting and message chaining."""
import os
import time
import random
import asyncio
import logging
from telegram import Message, InlineKeyboardMarkup
from telegram.constants import ParseMode
from telegram.error import BadRequest

from .formatter import md_to_html

logger = logging.getLogger(__name__)

# Rich Messages (Bot API 10.3): Telegram renders GFM markdown natively — tables,
# headings, LaTeX, task lists, <details>. Claude already writes GFM, so we hand it
# over as is instead of squeezing it into the old HTML subset. PTB 22.x doesn't
# know rich_message, hence the raw request. CLAUDE_TG_RICH=0 turns it off.
RICH_ENABLED = os.environ.get("CLAUDE_TG_RICH", "1") != "0"

# Native streaming (Bot API 10.4): the reply grows in an ephemeral draft
# (sendRichMessageDraft) with Telegram's own stop button instead of a
# "⏳ Thinking..." message that we keep editing. A draft lives ~30 s, so it is
# re-sent while tools run; the finished text is persisted with sendRichMessage.
# If Telegram rejects drafts, the stream falls back to the edit path.
# CLAUDE_TG_DRAFT=0 turns it off.
DRAFT_ENABLED = RICH_ENABLED and os.environ.get("CLAUDE_TG_DRAFT", "1") != "0"
DRAFT_KEEPALIVE = 20.0
THINKING_TAG = "<tg-thinking>Thinking...</tg-thinking>"

TOOL_MODES = ("compact", "full", "off")
_TOOL_MODE_LABELS = {
    "compact": "🔽 Тулы: компакт",
    "full": "🔼 Тулы: все",
    "off": "🙈 Тулы: скрыть",
}
TOOL_MODE_DESCRIPTIONS = {
    "compact": "компакт (счётчик + последний тул)",
    "full": "все (полный список тулов)",
    "off": "скрыть (без строк тулов)",
}


def normalize_tool_mode(value: str | None) -> str:
    """Return a valid tool display mode ('compact', 'full', or 'off')."""
    v = (value or "").strip().lower()
    return v if v in TOOL_MODES else "compact"


def next_tool_mode(current: str) -> str:
    """Cycle compact -> full -> off -> compact."""
    cur = normalize_tool_mode(current)
    return TOOL_MODES[(TOOL_MODES.index(cur) + 1) % len(TOOL_MODES)]


def tool_mode_button_label(mode: str) -> str:
    """Return inline button label for the given tool mode."""
    return _TOOL_MODE_LABELS[normalize_tool_mode(mode)]


def format_compact_tools(tools: list[str]) -> str:
    """Format a run of tool calls into a single compact progress line."""
    count = len(tools)
    noun = "tool" if count == 1 else "tools"
    last = tools[-1].strip()
    return f"🛠 {count} {noun} · last: {last}"


class MessageChain:
    """Buffer text and tool calls, rendering according to tool_mode."""

    def __init__(self, max_length: int = 3800, tool_mode: str = "compact"):
        self.max_length = max_length
        self.tool_mode = normalize_tool_mode(tool_mode)
        self._chunks: list[str] = []
        self._segments: list[tuple[str, str]] = []
        self._footer: str = ""

    def _render_segments(self, tool_mode: str | None = None) -> str:
        mode = normalize_tool_mode(tool_mode if tool_mode is not None else self.tool_mode)
        out = ""
        tool_run: list[str] = []

        def _flush_tools():
            nonlocal out
            if not tool_run:
                return
            if mode == "full":
                if out and not out.endswith("\n"):
                    out += "\n"
                for line in tool_run:
                    out += line + "\n"
            elif mode == "compact":
                if out and not out.endswith("\n"):
                    out += "\n"
                out += format_compact_tools(tool_run) + "\n"
            # mode == "off": omit tool lines completely
            tool_run.clear()

        for kind, value in self._segments:
            if kind == "tool":
                tool_run.append(value)
            else:
                _flush_tools()
                out += value
        _flush_tools()
        return out

    @property
    def current_text(self) -> str:
        return self._render_segments()

    @property
    def needs_new_message(self) -> bool:
        return len(self.current_text) > self.max_length

    def append_text(self, text: str):
        if not text:
            return
        if self._segments and self._segments[-1][0] == "text":
            self._segments[-1] = ("text", self._segments[-1][1] + text)
        else:
            self._segments.append(("text", text))

    def append_tool_call(self, line: str):
        self._segments.append(("tool", line))

    def prepend_text(self, prefix: str):
        if not prefix:
            return
        if self._segments and self._segments[0][0] == "text":
            self._segments[0] = ("text", prefix + self._segments[0][1])
        else:
            self._segments.insert(0, ("text", prefix))

    def split_on_marker(self, marker: str) -> tuple[bool, str] | None:
        """If the trailing text segment contains marker, split it out.

        Returns (has_content_before, after_text), or None if marker is absent.
        """
        if not self._segments or self._segments[-1][0] != "text":
            return None
        tail = self._segments[-1][1]
        if marker not in tail:
            return None
        before, after = tail.split(marker, 1)
        if before:
            self._segments[-1] = ("text", before)
        else:
            self._segments.pop()
        return bool(self.current_text.strip()), after

    def complete_current(self) -> str:
        """Finalize current buffer and start new one. Returns completed text."""
        text = self._render_segments()
        if len(text) <= self.max_length:
            completed = text
            self._segments = []
        else:
            split_at = text.rfind("\n", 0, self.max_length)
            if split_at < self.max_length // 2:
                split_at = self.max_length
            completed = text[:split_at]
            remainder = text[split_at:].lstrip("\n")
            self._segments = [("text", remainder)] if remainder else []
        self._chunks.append(completed)
        return completed

    def set_footer(self, footer: str):
        self._footer = footer

    def render(self) -> str:
        """Render current buffer with footer for display."""
        text = self._render_segments()
        if self._footer:
            text = text.rstrip() + "\n\n" + self._footer
        return text


class TelegramStream:
    """Stream Claude output to Telegram with adaptive rate limiting and automatic message chaining."""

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
    ):
        self.bot = bot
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
        self._current_msg: Message | None = None
        self._first_msg: Message | None = None
        self._last_update: float = 0.0
        self._lock = asyncio.Lock()
        self._dirty = False
        # Draft mode state (disabled in groups/supergroups where drafts may not be supported)
        self.draft_mode = DRAFT_ENABLED and (chat_id >= 0)
        self.draft_id: int | None = None
        self._draft_ids: set[int] = set()
        self._draft_text = ""
        self._draft_sent_at = 0.0
        self._keepalive_task: asyncio.Task | None = None
        self._closed = False

    def _thread_kwargs(self) -> dict:
        if self.message_thread_id:
            return {"message_thread_id": self.message_thread_id}
        return {}

    async def start(self) -> Message | None:
        if self.draft_mode:
            self._new_draft()
            if await self._send_draft(self._draft_view()):
                self._keepalive_task = asyncio.create_task(self._keepalive())
                return None
            self.draft_mode = False
        self._current_msg = await self.bot.send_message(
            chat_id=self.chat_id,
            text="⏳ Thinking...",
            reply_markup=self.reply_markup,
            **self._thread_kwargs(),
        )
        self._first_msg = self._current_msg
        return self._current_msg

    # --- Draft mode -------------------------------------------------------

    def owns_draft(self, draft_id) -> bool:
        return draft_id in self._draft_ids

    def _new_draft(self):
        self.draft_id = random.randint(1, 2**31 - 1)
        self._draft_ids.add(self.draft_id)

    async def _send_draft(self, markdown: str) -> bool:
        try:
            await self.bot.do_api_request("sendRichMessageDraft", api_kwargs={
                "chat_id": self.chat_id, "draft_id": self.draft_id,
                "rich_message": {"markdown": markdown}, "can_stop": True,
                **self._thread_kwargs(),
            })
        except Exception as e:
            logger.warning(f"Draft send failed: {e} (text length: {len(markdown)})")
            return False
        self._draft_text = markdown
        self._draft_sent_at = time.time()
        return True

    def _draft_view(self) -> str:
        display = self.chain.render().rstrip()
        return f"{display}\n\n{THINKING_TAG}" if display else THINKING_TAG

    async def _push_draft(self):
        """Show the current buffer as a draft; on failure switch to the edit path."""
        if await self._send_draft(self._draft_view()):
            return
        logger.warning("Drafts rejected — falling back to message edits")
        self.draft_mode = False
        self._stop_keepalive()
        self._current_msg = await self.bot.send_message(
            chat_id=self.chat_id,
            text="⏳ ...",
            reply_markup=self.reply_markup,
            **self._thread_kwargs(),
        )
        self._first_msg = self._current_msg
        display = self.chain.render()
        if display.strip():
            await self._edit_message(self._current_msg, display, reply_markup=self.reply_markup)

    async def _keepalive(self):
        """Re-send the draft before Telegram drops it (long tool calls, no text)."""
        try:
            while True:
                await asyncio.sleep(5)
                if self._closed or not self.draft_mode:
                    return
                if time.time() - self._draft_sent_at < DRAFT_KEEPALIVE:
                    continue
                async with self._lock:
                    if self._closed or not self.draft_mode:
                        return
                    await self._send_draft(self._draft_text or THINKING_TAG)
        except asyncio.CancelledError:
            pass

    def _stop_keepalive(self):
        if self._keepalive_task and self._keepalive_task is not asyncio.current_task():
            self._keepalive_task.cancel()
        self._keepalive_task = None

    async def _send_final(self, text: str):
        """Persist a finished chunk: rich → HTML → plain text."""
        if RICH_ENABLED:
            try:
                api_kwargs = {
                    "chat_id": self.chat_id,
                    "rich_message": {"markdown": text},
                    **self._thread_kwargs(),
                }
                await self.bot.do_api_request("sendRichMessage", api_kwargs=api_kwargs)
                return
            except Exception as e:
                logger.warning(f"Rich send failed, falling back to HTML: {e} (text length: {len(text)})")
        try:
            await self.bot.send_message(
                chat_id=self.chat_id,
                text=md_to_html(text),
                parse_mode=ParseMode.HTML,
                disable_web_page_preview=True,
                **self._thread_kwargs(),
            )
            return
        except Exception as e:
            logger.warning(f"HTML send failed: {e}")
        try:
            await self.bot.send_message(
                chat_id=self.chat_id,
                text=text[:4096],
                disable_web_page_preview=True,
                **self._thread_kwargs(),
            )
        except Exception as e:
            logger.error(f"All send methods failed: {e}")

    async def push_text(self, text: str):
        self.chain.append_text(text)
        self._dirty = True
        # Split the stream into separate messages on ===MSG===. A delimiter that
        # straddles two deltas (e.g. "===MS" then "G===") just matches once the
        # remainder arrives — `in` is False until then, so nothing leaks.
        while (split := self.chain.split_on_marker(self.SPLIT_MARKER)) is not None:
            has_before, after = split
            if has_before:
                await self.start_new_message()  # finalize `before`, open fresh placeholder
            else:
                self.chain = MessageChain(tool_mode=self.tool_mode)
            if after:
                self.chain.append_text(after)
            self._dirty = True
        await self._maybe_update()

    async def set_tool_mode(self, mode: str, reply_markup: InlineKeyboardMarkup | None = None):
        """Switch tool display mode live and immediately re-render the active message."""
        async with self._lock:
            self.tool_mode = normalize_tool_mode(mode)
            self.chain.tool_mode = self.tool_mode
            if reply_markup is not None:
                self.reply_markup = reply_markup
            if self.draft_mode:
                if self._closed:
                    return
                await self._push_draft()
                self._last_update = time.time()
                self._dirty = False
                return
            if not self._current_msg:
                return
            display = self.chain.render()
            target_text = display if display.strip() else "⏳ Thinking..."
            await self._edit_message(self._current_msg, target_text, reply_markup=self.reply_markup)
            self._last_update = time.time()
            self._dirty = False

    async def push_tool_call(self, line: str):
        self.chain.append_tool_call(line)
        self._dirty = True
        await self._maybe_update()

    async def push_tool_result(self, html: str):
        self.chain.append_text(html)
        self._dirty = True
        await self._maybe_update()

    async def _maybe_update(self):
        now = time.time()
        if now - self._last_update < self.update_interval:
            return
        await self._flush()

    async def _flush(self):
        async with self._lock:
            if self.draft_mode:
                if not self._dirty or self._closed:
                    return
                if self.chain.needs_new_message:
                    await self._send_final(self.chain.complete_current())
                    self._new_draft()
                await self._push_draft()
                self._last_update = time.time()
                self._dirty = False
                return
            if not self._dirty or not self._current_msg:
                return
            if self.chain.needs_new_message:
                completed = self.chain.complete_current()
                await self._edit_message(self._current_msg, completed, reply_markup=None)
                self._current_msg = await self.bot.send_message(
                    chat_id=self.chat_id, text="⏳ ...", reply_markup=self.reply_markup,
                    reply_to_message_id=self._first_msg.message_id,
                    **self._thread_kwargs(),
                )
            display = self.chain.render()
            if display.strip():
                await self._edit_message(self._current_msg, display, reply_markup=self.reply_markup)
            self._last_update = time.time()
            self._dirty = False

    async def start_new_message(self):
        """Finalize current message and start a fresh one for continued output."""
        async with self._lock:
            if self.draft_mode:
                if self._closed:
                    return
                display = self.chain.render()
                if display.strip():
                    await self._send_final(display)
                self.chain = MessageChain(tool_mode=self.tool_mode)
                self._dirty = False
                self._last_update = 0.0
                self._new_draft()
                await self._push_draft()
                return
            display = self.chain.render()
            if display.strip() and self._current_msg:
                await self._edit_message(self._current_msg, display, reply_markup=None)
            elif self._current_msg:
                try:
                    await self._current_msg.delete()
                except Exception:
                    pass

            # Reset for new content
            self.chain = MessageChain(tool_mode=self.tool_mode)
            self._dirty = False
            self._last_update = 0.0

            self._current_msg = await self.bot.send_message(
                chat_id=self.chat_id,
                text="⏳ ...",
                reply_markup=self.reply_markup,
                **self._thread_kwargs(),
            )
            self._first_msg = self._current_msg

    async def finalize(self, footer: str = "", cancelled: bool = False):
        async with self._lock:
            if self.draft_mode:
                if self._closed:
                    return  # cancel already finalized this turn
                self._closed = True
                self._stop_keepalive()
            if cancelled:
                self.chain.prepend_text("🛑 Cancelled\n\n")
            if footer:
                self.chain.set_footer(footer)

            # Silent pulse: treat bare "---" as no content
            raw = self.chain.current_text.strip()
            if raw.strip("-") == "" and len(raw) <= 5 and raw:
                if self._current_msg:
                    try:
                        await self._current_msg.delete()
                    except Exception:
                        pass
                return

            has_content = bool(self.chain.current_text.strip() or self.chain._chunks)
            display = self.chain.render()

            if self.draft_mode:
                # Draft vanishes by itself once a message is sent (or in ~30 s).
                if self.chain.current_text.strip() and display.strip():
                    await self._send_final(display)
                return

            if has_content and display.strip() and self._current_msg:
                await self._edit_message(self._current_msg, display, reply_markup=None)
            elif self._current_msg:
                # No real content (footer-only or empty) — delete placeholder
                try:
                    await self._current_msg.delete()
                except Exception:
                    pass

    async def _edit_rich(self, msg: Message, text: str, reply_markup: InlineKeyboardMarkup | None) -> bool:
        """Edit as a rich message. True = done (or nothing changed), False = use the HTML path."""
        kwargs = {"chat_id": self.chat_id, "message_id": msg.message_id,
                  "rich_message": {"markdown": text}}
        if reply_markup is not None:
            kwargs["reply_markup"] = reply_markup.to_dict()
        try:
            await self.bot.do_api_request("editMessageText", api_kwargs=kwargs)
            return True
        except BadRequest as e:
            if "message is not modified" in str(e).lower():
                return True
            logger.warning(f"Rich edit failed, falling back to HTML: {e} (text length: {len(text)})")
        except Exception as e:
            logger.warning(f"Rich edit error, falling back to HTML: {e}")
        return False

    async def _edit_message(self, msg: Message, text: str, reply_markup: InlineKeyboardMarkup | None):
        if RICH_ENABLED and await self._edit_rich(msg, text, reply_markup):
            return
        try:
            html_text = md_to_html(text)
            await msg.edit_text(html_text, parse_mode=ParseMode.HTML, reply_markup=reply_markup, disable_web_page_preview=True)
            return
        except BadRequest as e:
            if "message is not modified" in str(e).lower():
                return
            logger.warning(f"HTML edit failed: {e} (text length: {len(text)})")
        except Exception as e:
            logger.warning(f"HTML edit error: {e}")

        # Fallback: plain text (no parse_mode)
        try:
            await msg.edit_text(text, reply_markup=reply_markup, disable_web_page_preview=True)
            return
        except BadRequest as e:
            if "message is not modified" in str(e).lower():
                return
            logger.warning(f"Plain text edit failed: {e}")
        except Exception as e:
            logger.warning(f"Plain text edit error: {e}")

        # Last resort: send new message
        try:
            self._current_msg = await self.bot.send_message(
                chat_id=self.chat_id, text=text[:4096], reply_markup=reply_markup,
                **self._thread_kwargs(),
            )
            logger.info("Fell back to sending new message")
        except Exception as e:
            logger.error(f"All message methods failed: {e}")
