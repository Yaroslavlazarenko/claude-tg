"""Lay out streamed text and tool calls as one Telegram message."""
import time

THINKING_TAG = "<tg-thinking>Thinking...</tg-thinking>"

TOOL_MODES = ("compact", "full", "off")
_TOOL_MODE_LABELS = {
    "compact": "🔽 Tools: compact",
    "full": "🔼 Tools: full",
    "off": "🙈 Tools: off",
}
TOOL_MODE_DESCRIPTIONS = {
    "compact": "counter + latest tool",
    "full": "every tool call",
    "off": "no tool lines",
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
        # Live state of the turn, shown while it runs and carried over by successor()
        self.model: str = ""  # model answering right now
        self.tool_count: int = 0
        self.activity: str = ""  # tool running right now, "" while the model thinks
        self.activity_since: float = time.monotonic()

    def successor(self) -> "MessageChain":
        """Return an empty chain for the next message of the same turn."""
        nxt = MessageChain(self.max_length, self.tool_mode)
        nxt.model = self.model
        nxt.tool_count = self.tool_count
        nxt.activity = self.activity
        nxt.activity_since = self.activity_since
        return nxt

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
        self.tool_count += 1
        self.activity = line
        self.activity_since = time.monotonic()

    def tool_done(self):
        """The running tool returned; the model is thinking again."""
        self.activity = ""
        self.activity_since = time.monotonic()

    def begin_text_block(self):
        """The next text is a separate thought: start it as a new paragraph."""

    def append_notice(self, text: str):
        """Add a service line (e.g. context compaction) that is not part of the answer."""
        self.append_text(text)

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

    def render_live(self, *, draft: bool) -> str:
        """Render the message while the turn is still running.

        draft=True is a native Telegram draft, where <tg-thinking> is allowed.
        """
        if not draft:
            return self.render()
        display = self.render().rstrip()
        return f"{display}\n\n{THINKING_TAG}" if display else THINKING_TAG
