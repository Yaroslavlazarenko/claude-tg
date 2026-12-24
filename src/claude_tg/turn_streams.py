"""Stream stand-ins for turns that should not open a Telegram message right away (or at all)."""
from .message_context import normalize_thread_id
from .message_chain import normalize_tool_mode
from .stream import TelegramStream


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
