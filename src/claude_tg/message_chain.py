"""Lay out streamed text and tool calls as one Telegram message."""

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
