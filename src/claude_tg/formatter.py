"""Convert Claude's Markdown output to Telegram HTML or plain text."""
import html
import re
from html.entities import html5

# Characters that can start markdown or HTML, at the start of a line also "- ", "1. " or "---".
# "://" and "www." are here because GFM makes links of them, and inside a link the character
# references would show up as they are.
_SPECIAL = re.compile(r"\A[-+\d]|[\\`*_~|=$<>&#\[\]]|:(?=//)|(?<=www)\.")
_REFERENCE = re.compile(r"&(#\d{1,7}|#[xX][0-9a-fA-F]{1,6}|[a-zA-Z][a-zA-Z0-9]*);")

# A fenced code block, also one that is still open at the end of the text. It may start a
# list item. An indented fence inside a longer example does not close it.
CODE_BLOCK = re.compile(r"""
    ^(?P<indent>[ \t]*)(?P<marker>(?:[-*+]|\d{1,9}[.)])[ \t]+)?
    (?P<fence>`{3,}(?!.*`)|~{3,})(?P<info>.*)(?:\n|\Z)
    (?P<code>[\s\S]*?)
    (?:^(?P<close>(?(marker)[ \t]*|(?P=indent)?[ ]{0,3})(?P=fence)[`~]*)[ \t]*$|\Z)
""", re.MULTILINE | re.VERBOSE)
_INLINE_CODE = re.compile(r"`([^`\n]+)`")

# Blocks that message_chain and format_tool_result write, each on a line of its own
_STATUS = re.compile(r"^<(footer|tg-thinking)>(.*)</\1>$", re.MULTILINE)
_TOOL_RESULT = re.compile(r"^<blockquote expandable>(.*)</blockquote>$", re.MULTILINE)

_QUOTE = re.compile(r"(?:^ {0,3}>.*\n?)+", re.MULTILINE)
_QUOTE_MARK = re.compile(r"^ {0,3}(?:> ?)+", re.MULTILINE)


def escape_html(text: str) -> str:
    """Escape HTML special characters."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("'", "&#x27;").replace('"', "&quot;")


def escape_markup(text: str) -> str:
    """Make plain text show literally, on one line, anywhere in rich markdown.

    Uses character references because Telegram does not parse markdown inside block tags
    such as <footer>: a backslash would show up there.
    """
    return _SPECIAL.sub(lambda m: f"&#{ord(m[0])};", " ".join(text.split()))


def _decode(ref: re.Match) -> str:
    """Return the character a reference stands for; unknown names stay as they are."""
    return html.unescape(ref[0]) if ref[1][0] == "#" else html5.get(f"{ref[1]};", ref[0])


def dedent(text: str, width: int) -> str:
    """Remove up to width characters of indentation from every line."""
    return re.sub(rf"^[ \t]{{1,{width}}}", "", text, flags=re.MULTILINE) if width else text


class _Saved(list):
    """Finished pieces of a text, replaced by placeholders so that later rules skip them."""

    def add(self, piece: str) -> str:
        self.append(piece)
        return f"\x00{len(self) - 1}\x01"

    def restore(self, text: str) -> str:
        for i, piece in enumerate(self):
            text = text.replace(f"\x00{i}\x01", piece)
        return text


def md_to_html(text: str) -> str:
    """
    Convert Markdown to Telegram-compatible HTML.

    Strategy: set finished pieces aside first (code, quotes, our own tags),
    convert inline formatting, then reassemble.
    """
    if not text:
        return ""
    saved = _Saved()

    def _code_block(m: re.Match) -> str:
        start = m["indent"] + (m["marker"] or "")
        lang = escape_html(m["info"].split()[0]) if m["info"].strip() else ""
        cls = f' class="language-{lang}"' if lang else ""
        return start + saved.add(f"<pre><code{cls}>{escape_html(dedent(m['code'], len(start)))}</code></pre>")

    def _quote(m: re.Match) -> str:
        quoted = md_to_html(_QUOTE_MARK.sub("", m[0]).strip())  # Telegram has no nested quotes
        return saved.add(f"<blockquote>{quoted}</blockquote>") + ("\n" if m[0].endswith("\n") else "")

    result = CODE_BLOCK.sub(_code_block, text)
    result = _QUOTE.sub(_quote, result)
    result = _STATUS.sub(lambda m: saved.add(f"<i>{escape_html(_REFERENCE.sub(_decode, m[2]))}</i>"), result)
    result = _TOOL_RESULT.sub(lambda m: saved.add(m[0].replace("<br>", "\n")), result)
    result = _INLINE_CODE.sub(lambda m: saved.add(f"<code>{escape_html(m[1])}</code>"), result)
    # An escaped character is literal: keep it away from the formatting rules below
    result = _REFERENCE.sub(lambda m: saved.add(escape_html(_decode(m))), result)

    # Escape remaining HTML
    result = escape_html(result)

    # List items, but not "* * *"
    result = re.sub(r"^([ \t]*)[-*+][ \t]+(?=.*[^-*+\s])", r"\1• ", result, flags=re.MULTILINE)

    # Bold **...**
    result = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", result)

    # Italic *...* (not "5 * 3", not **); overlapping a bold tag would make Telegram reject the message
    result = re.sub(r"(?<!\*)\*(?=\S)((?:[^*\n<]|<b>[^*\n<]*</b>)+)(?<=\S)\*(?!\*)", r"<i>\1</i>", result)

    # Links [text](url)
    result = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', result)

    return saved.restore(result)


def strip_markup(text: str) -> str:
    """Return readable plain text: without our own tags and escapes, everything else as it is."""
    saved = _Saved()
    result = CODE_BLOCK.sub(lambda m: saved.add(m[0]), text)
    result = _STATUS.sub(r"\2", result)
    result = _TOOL_RESULT.sub(lambda m: saved.add(html.unescape(m[1].replace("<br>", "\n"))), result)
    result = _INLINE_CODE.sub(lambda m: saved.add(m[0]), result)
    return saved.restore(_REFERENCE.sub(_decode, result))


# Tool call icons
_TOOL_ICONS = {
    "Read": "\U0001f4c2",
    "Edit": "\u270f\ufe0f",
    "Write": "\U0001f4dd",
    "Bash": "\u25b6\ufe0f",
    "Grep": "\U0001f50d",
    "Glob": "\U0001f50d",
    "Task": "\U0001f916",
    "WebSearch": "\U0001f310",
    "WebFetch": "\U0001f310",
}


def _shorten(value, limit: int = 60) -> str:
    """Put a value on one line and cut a long one between words."""
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    cut = text.rfind(" ", limit // 2, limit)
    return text[:cut if cut > 0 else limit - 1].rstrip(" ,;|&") + "…"


def format_tool_call(name: str, input_data: dict) -> str:
    """Format a tool call as a compact one-liner (plain text)."""
    icon = _TOOL_ICONS.get(name, "\U0001f527")
    input_data = input_data or {}

    if name in ("Read", "Edit", "Write"):
        path = str(input_data.get("file_path") or "")
        # Show just filename or last 2 path components
        short = "/".join(path.rsplit("/", 2)[-2:]) if "/" in path else path
        return f"{icon} {name}: {short}"

    if name == "Bash":
        return f"{icon} Bash: {_shorten(input_data.get('command'))}"

    if name in ("Grep", "Glob"):
        return f"{icon} {name}: {_shorten(input_data.get('pattern'))}"

    if name in ("Agent", "Task"):
        desc = _shorten(input_data.get("description") or input_data.get("prompt"))
        stype = input_data.get("subagent_type", "")
        return f"🤖 Subagent → {desc}" + (f" [{stype}]" if stype else "")

    # Fallback
    return f"{icon} {name}"


def format_tool_result(result: str, max_length: int = 1000) -> str:
    """Format a tool result as an expandable blockquote."""
    text = result[:max_length].strip("\n")
    if len(result) > max_length:
        text += f"\n... ({len(result)} chars total)"
    # One line, because an empty line would end the HTML block, and empty lines around it,
    # because the text that follows is appended directly.
    text = escape_html(text).replace("\n", "<br>")
    return f"\n\n<blockquote expandable>{text}</blockquote>\n\n"
