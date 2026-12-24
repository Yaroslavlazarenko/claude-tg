"""Lay out streamed text, notices and tool calls as one Telegram message."""
import re
import time

from .bg_status import format_elapsed
from .formatter import CODE_BLOCK, dedent, escape_markup

THINKING = "Thinking…"
THINKING_TAG = f"<tg-thinking>{THINKING}</tg-thinking>"

TOOL_MODES = ("compact", "full", "off")
_TOOL_MODE_LABELS = {
    "compact": "🔽 Tools: compact",
    "full": "🔼 Tools: full",
    "off": "🙈 Tools: off",
}
TOOL_MODE_DESCRIPTIONS = {
    "compact": "current tool and counter while running",
    "full": "list of every tool call",
    "off": "no tool information",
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


def _count_tools(count: int) -> str:
    return f"{count} tool" if count == 1 else f"{count} tools"


_BLANK_LINES = re.compile(r"\n(?:[ \t]*\n)+")
_LEADING_BLANK_LINES = re.compile(r"\A(?:[ \t]*\n)+")
# Places to cut a long text. What follows must not be indented: without the list item it
# belongs to, it would turn into a code block.
_PARAGRAPH_END = re.compile(r"\n(?:[ \t]*\n)+(?= {0,3}\S)")
_LINE_END = re.compile(r"\n(?= {0,3}\S)")


def _fence(block: re.Match) -> str:
    """Return the closing fence; it only counts with the indentation of the opening one."""
    return block["indent"] + " " * len(block["marker"] or "") + block["fence"]


def _tidy(text: str) -> str:
    """Clean up a text block: single blank lines, and no open code block to swallow what follows."""
    text = _LEADING_BLANK_LINES.sub("", text)
    out, pos = "", 0
    for block in CODE_BLOCK.finditer(text):
        out += _BLANK_LINES.sub("\n\n", text[pos:block.start()])
        pos = block.end()
        code = block["code"].removesuffix("\n")
        if code.strip() or (out and block["close"]):  # else no code yet, or none left after a cut
            piece = f"{text[block.start():block.start('code')]}{code}\n{_fence(block)}"
            # An indented fence belongs to a list; at the start of a message there is none
            out += piece if out else dedent(piece, len(block["indent"]))
    return (out + _BLANK_LINES.sub("\n\n", text[pos:])).strip("\n").rstrip()


def _split_text(text: str, room: int, low: int) -> tuple[str, str]:
    """Cut text to at most room characters: at the last paragraph border after low, else at a line.

    When the cut is inside a code block, the second part opens the block again.
    """
    text = _LEADING_BLANK_LINES.sub("", text)
    blocks = list(CODE_BLOCK.finditer(text))

    def block_at(pos: int) -> re.Match | None:
        return next((b for b in blocks if b.start() < pos < b.end()), None)

    def places(pattern: re.Pattern | str, in_code: bool) -> list[int]:
        found = (m.start() for m in re.finditer(pattern, text))
        return [pos for pos in found if in_code or not block_at(pos)]

    # A code block that is cut needs room for its closing fence
    short = room - max((len(_fence(b)) + 1 for b in blocks), default=0)
    for candidates, limit in (
        ([0, *places(_PARAGRAPH_END, in_code=False)], max(room, 0)),
        (places(_LINE_END, in_code=True), short),
        (places("\n", in_code=True), short),
        (places(" ", in_code=False), short),
    ):
        fitting = [pos for pos in candidates if low <= pos <= limit]
        if fitting:
            cut = fitting[-1]
            break
    else:
        cut = max(short, 1)

    block = block_at(cut)
    if block and block.start() and cut < block.start("code"):
        cut, block = block.start(), None  # not one line of the code fits: move the whole block
    if block:
        cut = max(cut, block.start("code") + 1)
        return text[:cut], f"{_fence(block)}{block['info']}\n" + text[cut:].removeprefix("\n")
    tail = _LEADING_BLANK_LINES.sub("", text[cut:])
    # The indentation of a fence has to match its closing fence, which may not be here yet
    return text[:cut], tail if tail.lstrip()[:1] in ("", "`", "~") else tail.lstrip()


class MessageChain:
    """Buffer text, notices and tool calls, rendering according to tool_mode.

    Rich markdown shows a single newline as a space, so everything that must not run
    together is a block of its own with a blank line around it.
    """

    def __init__(self, max_length: int = 3800, tool_mode: str = "compact"):
        self.max_length = max_length
        self.tool_mode = normalize_tool_mode(tool_mode)
        self._chunks: list[str] = []
        self._segments: list[tuple[str, str]] = []  # (kind, value); kind: text, notice, tool, mark
        self._new_block = False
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

    def _pieces(self) -> list[str]:
        """Render each segment together with its distance to the one above ("" if not shown)."""
        # The model's own list would swallow the tool calls next to it; another bullet starts a new list
        text = "\n".join(["", *(value for kind, value in self._segments if kind == "text")])
        bullet = next((b for b in "-*+" if f"\n{b} " not in text), "-")
        pieces: list[str] = []
        above = ""
        for kind, value in self._segments:
            if kind == "tool":
                block = f"{bullet} {escape_markup(value)}" if self.tool_mode == "full" else ""
            elif kind == "notice":
                block = "\n>\n".join(f"> {escape_markup(line)}" for line in value.splitlines() if line.strip())
            else:
                block = _tidy(value)
            if block:
                if above:
                    block = ("\n" if kind == above == "tool" else "\n\n") + block
                above = kind
            pieces.append(block)
        return pieces

    @property
    def current_text(self) -> str:
        """The message without status line and footer."""
        blocks = ["".join(self._pieces())]
        tools = [value for kind, value in self._segments if kind == "tool"]
        answered = any(kind == "text" and value.strip() for kind, value in self._segments)
        if self.tool_mode == "compact" and tools and not answered:
            # Nothing else would show that the turn did something
            blocks.append(f"🛠 {_count_tools(self.tool_count)} · last: {escape_markup(tools[-1])}")
        return "\n\n".join(filter(None, blocks))

    @property
    def needs_new_message(self) -> bool:
        return len(self.current_text) > self.max_length

    def append_text(self, text: str):
        if not text:
            return
        self.tool_done()  # a model that writes is not waiting for a tool
        if self._segments and self._segments[-1][0] == "text" and not self._new_block:
            self._segments[-1] = ("text", self._segments[-1][1] + text)
        else:
            self._segments.append(("text", text))
        self._new_block = False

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
        self._new_block = True

    def append_notice(self, text: str):
        """Add a service line (plain text, e.g. context compaction) that is not part of the answer."""
        self._segments.append(("notice", text))

    def prepend_text(self, prefix: str):
        """Put our own line (e.g. "Cancelled") above everything else."""
        if prefix:
            self._segments.insert(0, ("mark", prefix))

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
        return any(self._pieces()), after

    def complete_current(self) -> str:
        """Take a finished message out of the buffer; what does not fit stays for the next one."""
        used = fitting = 0
        for piece in self._pieces():
            if used + len(piece) > self.max_length:
                break
            used += len(piece)
            fitting += 1
        done, rest = self._segments[:fitting], self._segments[fitting:]
        if rest:
            kind, value = rest.pop(0)
            start = used + 2 if used else 0
            if kind == "text":
                head, tail = _split_text(value, self.max_length - start, self.max_length // 2 - start)
            else:  # a single line, moved as a whole
                head, tail = ("", value) if used else (value, "")
            if head:
                done.append((kind, head))
            if tail:
                rest.insert(0, (kind, tail))
        self._segments = done
        completed = self.current_text
        self._segments = rest
        self._chunks.append(completed)
        return completed

    def set_footer(self, footer: str):
        self._footer = footer

    def render(self) -> str:
        """Render the finished message: body and footer."""
        footer = escape_markup(self._footer)
        return "\n\n".join(filter(None, [self.current_text, footer and f"<footer>{footer}</footer>"]))

    def render_live(self, *, draft: bool) -> str:
        """Render the message while the turn is still running: body and status line.

        draft=True is a native Telegram draft, where <tg-thinking> is allowed.
        """
        show_tools = self.tool_mode != "off"
        elapsed = time.monotonic() - self.activity_since
        status = escape_markup(" · ".join(filter(None, (
            self.model,  # first, because the gateway may switch to a weaker one at any time
            self.activity if self.activity and show_tools else THINKING,
            format_elapsed(elapsed) if elapsed >= 10 else "",
            _count_tools(self.tool_count) if self.tool_count and show_tools else "",
        ))))
        status = f"<tg-thinking>{status}</tg-thinking>" if draft else f"<footer>⏳ {status}</footer>"
        return "\n\n".join(filter(None, ["".join(self._pieces()), status]))
