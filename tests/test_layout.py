"""Layout of a Telegram message: separate blocks, live status line, escaping, fallbacks, splitting."""
import html
import random
import re
from types import SimpleNamespace

import pytest

from claude_tg import formatter, message_chain
from claude_tg.bot_restart import RestartResumeMixin
from claude_tg.message_chain import THINKING_TAG, MessageChain

COMPACTED = "🗜 Context compacted: 367,577 → 11,738 tokens"
# Everything that means something in markdown or HTML, as it appears in real commands
NASTY = "▶️ Bash: cat > /tmp/a_b_c.py <<'EOF' && echo *x* **y** `z` ~~t~~ | tee $A $B # [1](2) &amp; ==m== \\n </footer>"


@pytest.fixture
def clock(monkeypatch):
    """Time as message_chain sees it; tests move it forward."""
    now = SimpleNamespace(value=1000.0)
    monkeypatch.setattr(message_chain, "time", SimpleNamespace(monotonic=lambda: now.value))
    return now


def _pasted_answer(mode: str) -> MessageChain:
    """The answer that looked like a jumble: a notice, two thoughts and 20 tool calls."""
    chain = MessageChain(tool_mode=mode)
    chain.model = "claude-opus-5-6"
    chain.append_notice(COMPACTED)
    for line in ["▶️ Bash: git status"] * 3 + ["📂 Read: services/tts_service.py"]:
        chain.append_tool_call(line)
    chain.append_text("Task #900000037 is done, closing it now ")
    chain.append_text("(the previous message got ahead of the code).")
    for _ in range(11):
        chain.append_tool_call("▶️ Bash: docker exec -w /app bot python")
    chain.append_text("Edge-TTS is sometimes blocked by IP. Adding a chain of proxy fallbacks.")
    for _ in range(5):
        chain.append_tool_call("▶️ Bash: pytest -q")
    return chain


def _blocks(markdown: str) -> list[str]:
    """Split into blocks the way GFM does (only for text without code blocks), as the reader sees them."""
    return [html.unescape(block) for block in markdown.split("\n\n")]


THOUGHTS = [
    "Task #900000037 is done, closing it now (the previous message got ahead of the code).",
    "Edge-TTS is sometimes blocked by IP. Adding a chain of proxy fallbacks.",
]


class TestBlocks:
    def test_pasted_answer_compact(self):
        chain = _pasted_answer("compact")
        body = [f"> {COMPACTED}", *THOUGHTS]
        assert _blocks(chain.render_live(draft=True)) == [
            *body, "<tg-thinking>claude-opus-5-6 · ▶️ Bash: pytest -q · 20 tools</tg-thinking>"]
        chain.set_footer("⏱ 95s · 12 turns · 20 tools · claude-opus-5-6")
        assert _blocks(chain.render()) == [
            *body, "<footer>⏱ 95s · 12 turns · 20 tools · claude-opus-5-6</footer>"]

    def test_pasted_answer_full(self):
        assert _blocks(_pasted_answer("full").render()) == [
            f"> {COMPACTED}",
            "\n".join(["- ▶️ Bash: git status"] * 3 + ["- 📂 Read: services/tts_service.py"]),
            THOUGHTS[0],
            "\n".join(["- ▶️ Bash: docker exec -w /app bot python"] * 11),
            THOUGHTS[1],
            "\n".join(["- ▶️ Bash: pytest -q"] * 5),
        ]

    def test_pasted_answer_off(self):
        chain = _pasted_answer("off")
        body = [f"> {COMPACTED}", *THOUGHTS]
        assert _blocks(chain.render()) == body
        assert _blocks(chain.render_live(draft=False)) == [
            *body, "<footer>⏳ claude-opus-5-6 · Thinking…</footer>"]

    @pytest.mark.parametrize("separator", ["tool", "block", "notice"])
    def test_one_blank_line_whatever_newlines_the_pieces_have(self, separator):
        for first in ("one", "one\n", "one\n\n\n\n", "one  \n \t\n"):
            for second in ("two", "\ntwo", "\n\n\ntwo", " \n\t\ntwo"):
                chain = MessageChain()
                chain.append_text(first)
                if separator == "tool":
                    chain.append_tool_call("📂 Read: a.py")
                elif separator == "block":
                    chain.begin_text_block()
                else:
                    chain.append_notice("note")
                chain.append_text(second)
                expected = "one\n\n> note\n\ntwo" if separator == "notice" else "one\n\ntwo"
                assert chain.render() == expected, (first, second)

    def test_deltas_of_one_block_are_joined_as_they_arrive(self):
        chain = MessageChain()
        chain.begin_text_block()
        for delta in ("Hel", "lo ", "wor", "ld:\n", "\n", "- a", "\n", "  - b", " c"):
            chain.append_text(delta)
        assert chain.current_text == "Hello world:\n\n- a\n  - b c"

    def test_blank_lines_are_collapsed_but_not_in_code(self):
        code = "```py\nx = 1\n\n\n\ny = 2\n\n\n```"
        chain = MessageChain()
        chain.append_text(f"a\n\n\n\nb\n \n\n{code}\n\n\n\nc")
        assert chain.current_text == f"a\n\nb\n\n{code}\n\nc"

    def test_notice_with_several_lines_is_one_quote(self):
        chain = MessageChain()
        chain.append_text("one")
        chain.append_notice("❌ Error: *bad*\n\n  in <main>\n")
        chain.append_text("two")
        assert _blocks(chain.render()) == ["one", "> ❌ Error: *bad*\n>\n> in <main>", "two"]

    def test_tool_calls_do_not_join_the_list_of_the_answer(self):
        chain = MessageChain(tool_mode="full")
        chain.append_text("- one\n- two")
        chain.append_tool_call("📂 Read: a.py")
        chain.append_text("- three")
        # GFM continues a list over blank lines unless the bullet changes
        assert chain.render() == "- one\n- two\n\n* 📂 Read: a.py\n\n- three"


class TestTurnWithoutText:
    def test_compact_shows_one_line(self):
        chain = MessageChain()
        for line in ["📂 Read: a.py"] * 4 + ["▶️ Bash: pytest -q"]:
            chain.append_tool_call(line)
        assert chain.render() == chain.current_text == "🛠 5 tools · last: ▶️ Bash: pytest -q"
        assert MessageChain(tool_mode="compact").render() == ""

    def test_line_disappears_with_the_first_text(self):
        chain = MessageChain()
        chain.append_tool_call("📂 Read: a.py")
        assert chain.current_text == "🛠 1 tool · last: 📂 Read: a.py"
        chain.append_text("Done")
        assert chain.current_text == "Done"

    def test_cancelled_turn_still_shows_what_ran(self):
        chain = MessageChain()
        chain.append_notice("note")
        chain.append_tool_call("▶️ Bash: sleep 99")
        chain.prepend_text("🛑 Cancelled\n\n")
        assert _blocks(chain.render()) == ["🛑 Cancelled", "> note", "🛠 1 tool · last: ▶️ Bash: sleep 99"]

    def test_off_shows_nothing(self):
        chain = MessageChain(tool_mode="off")
        chain.append_tool_call("▶️ Bash: ls")
        assert chain.current_text == chain.render() == ""


class TestStatusLine:
    def test_format(self, clock):
        chain = MessageChain()
        chain.model = "claude-opus-5-6"
        chain.append_tool_call("📂 Read: a.py")
        chain.append_tool_call("▶️ Bash: pytest -q")
        clock.value += 130
        status = "claude-opus-5-6 · ▶️ Bash: pytest -q · 2m 10s · 2 tools"
        # Without text the status line is all there is
        assert chain.render_live(draft=True) == f"<tg-thinking>{status}</tg-thinking>"
        assert chain.render_live(draft=False) == f"<footer>⏳ {status}</footer>"

    def test_leaves_out_what_is_unknown(self, clock):
        chain = MessageChain()
        assert chain.render_live(draft=True) == THINKING_TAG == "<tg-thinking>Thinking…</tg-thinking>"
        chain.append_tool_call("📂 Read: a.py")
        assert chain.render_live(draft=True) == "<tg-thinking>📂 Read: a.py · 1 tool</tg-thinking>"

    def test_elapsed_appears_after_ten_seconds(self, clock):
        chain = MessageChain()
        clock.value += 9.9
        assert chain.render_live(draft=True) == THINKING_TAG
        clock.value += 0.1
        assert chain.render_live(draft=True) == "<tg-thinking>Thinking… · 10s</tg-thinking>"

    def test_tool_ends_when_it_returns_or_when_text_arrives(self, clock):
        for end in (MessageChain.tool_done, lambda chain: chain.append_text("Found it")):
            chain = MessageChain()
            chain.append_tool_call("▶️ Bash: pytest -q")
            clock.value += 60
            end(chain)
            assert chain.render_live(draft=False).endswith("<footer>⏳ Thinking… · 1 tool</footer>")

    def test_off_mode_has_no_tool_information(self):
        chain = MessageChain(tool_mode="off")
        chain.append_tool_call("▶️ Bash: pytest -q")
        assert chain.render_live(draft=True) == THINKING_TAG

    def test_is_not_part_of_the_body(self):
        chain = MessageChain(max_length=10)
        chain.model = "claude-opus-5-6"
        chain.append_text("0123456789")
        chain.set_footer("a long footer")
        assert chain.current_text == "0123456789"
        assert chain.needs_new_message is False
        assert "footer" not in chain.render_live(draft=True)

    @pytest.mark.parametrize("text, closed", [
        ("```python\nx = 1", "```python\nx = 1\n```"),
        ("```python\nx = 1\n", "```python\nx = 1\n```"),
        ("1. Run\n   ```sh\n   ls", "1. Run\n   ```sh\n   ls\n   ```"),
        ("1. ```sh\n   ls", "1. ```sh\n   ls\n   ```"),
        ("````md\n```\nx\n```", "````md\n```\nx\n```\n````"),
        ("~~~\n```", "~~~\n```\n~~~"),
        ("Example:\n\n```py", "Example:"),
        ("```\nx\n```", "```\nx\n```"),
        ("   ```\n   x\n```\n\nText", "```\nx\n```\n\nText"),
        ("10. ```\n    x\n    ```\n\nText", "10. ```\n    x\n    ```\n\nText"),
        ("```md\n- ```\n    ```\n```", "```md\n- ```\n    ```\n```"),
        ("```x``` is inline", "```x``` is inline"),
    ])
    def test_is_not_swallowed_by_an_open_code_block(self, text, closed):
        chain = MessageChain()
        chain.append_text(text)
        assert chain.render_live(draft=True) == f"{closed}\n\n{THINKING_TAG}"


class TestEscaping:
    @pytest.mark.parametrize("text", [
        NASTY, "a\n\n  b\tc", "https://ex.com/a_b?x=1&y=2", "www.ex_a.com/_b_", "```", "[x](y) ![a](b) [^1]", "",
    ])
    def test_shows_literally(self, text):
        escaped = formatter.escape_markup(text)
        assert html.unescape(escaped) == " ".join(text.split())
        left = re.sub(r"&#\d+;", "", escaped)
        # "://" and "www." make a link, and the references inside a link are not decoded
        assert not re.search(r"[\\`*_~|=$<>&#\[\]\n]|://|www\.", left)

    @pytest.mark.parametrize("line", ["- item", "+ item", "1. item", "12) item", "---", "-"])
    def test_start_of_a_line_does_not_make_a_list_or_a_rule(self, line):
        chain = MessageChain()
        chain.append_notice(f"❌ Error:\n{line}")
        chain.append_text("Answer")
        markdown = chain.render()
        assert _blocks(markdown) == [f"> ❌ Error:\n>\n> {line}", "Answer"]
        assert re.match(r"&#\d+;", markdown.splitlines()[2].removeprefix("> "))
        assert formatter.md_to_html(markdown) == f"<blockquote>❌ Error:\n\n{line}</blockquote>\n\nAnswer"
        assert formatter.strip_markup(markdown) == f"> ❌ Error:\n>\n> {line}\n\nAnswer"

    def test_tool_line_cannot_break_the_text_around_it(self):
        one_line = " ".join(NASTY.split())
        for mode in ("compact", "full"):
            chain = MessageChain(tool_mode=mode)
            chain.model = "gemini_3*pro_x"
            chain.append_text("before")
            chain.append_tool_call(NASTY)
            chain.append_tool_call(NASTY.replace("&& ", "&&\n\n"))
            tools = [f"- {one_line}\n- {one_line}"] if mode == "full" else []
            for markdown, start, end in (
                (chain.render_live(draft=True), "<tg-thinking>", "</tg-thinking>"),
                (chain.render_live(draft=False), "<footer>⏳ ", "</footer>"),
            ):
                assert _blocks(markdown) == [
                    "before", *tools, f"{start}gemini_3*pro_x · {one_line} · 2 tools{end}"]
                assert markdown.count(end) == 1 and "*" not in markdown and "_" not in markdown

    def test_footer_summary_and_notice(self):
        chain = MessageChain()
        chain.append_notice(NASTY)
        chain.append_tool_call(NASTY)
        chain.set_footer("❌ Error: <a_b>\n\n*c*")
        markdown = chain.render()
        assert _blocks(markdown) == [
            f"> {NASTY}", f"🛠 1 tool · last: {NASTY}", "<footer>❌ Error: <a_b> *c*</footer>"]
        assert markdown.count("</footer>") == 1 and "*" not in markdown


class TestFallbacks:
    """Rich markdown is not always accepted: the same text as Telegram HTML and as plain text."""

    def test_status_line_and_footer(self):
        content = formatter.escape_markup("⏳ a_b*c* · x < y & z")
        for tag in ("footer", "tg-thinking"):
            markdown = f"Text\n\n<{tag}>{content}</{tag}>"
            assert formatter.md_to_html(markdown) == "Text\n\n<i>⏳ a_b*c* · x &lt; y &amp; z</i>"
            assert formatter.strip_markup(markdown) == "Text\n\n⏳ a_b*c* · x < y & z"

    def test_quotes_and_lists(self):
        markdown = "> a **b** < c\n>> d\n\nText > x\n- one\n  * two\n+ three\n\n- - -\n5 - 3"
        assert formatter.md_to_html(markdown) == (
            "<blockquote>a <b>b</b> &lt; c\nd</blockquote>\n\n"
            "Text &gt; x\n• one\n  • two\n• three\n\n- - -\n5 - 3")

    @pytest.mark.parametrize("mode", ["compact", "full", "off"])
    def test_whole_message(self, mode):
        chain = MessageChain(tool_mode=mode)
        chain.model = "gemini_3"
        chain.append_notice(NASTY)
        chain.append_text("**Answer**\n\n```html\n<footer>&#42; **x**</footer>\n```")
        chain.append_tool_call(NASTY)
        for markdown in (chain.render_live(draft=False), chain.render()):
            as_html = formatter.md_to_html(markdown)
            assert set(re.findall(r"</?([\w-]+)", as_html)) <= {"blockquote", "b", "pre", "code", "i"}
            assert '<pre><code class="language-html">&lt;footer&gt;&amp;#42; **x**&lt;/footer&gt;\n' in as_html
            assert f"<blockquote>{formatter.escape_html(NASTY)}</blockquote>" in as_html
            plain = formatter.strip_markup(markdown)
            assert "```html\n<footer>&#42; **x**</footer>\n```" in plain  # code stays as it is
            assert f"> {NASTY}" in plain
            assert ("• " + formatter.escape_html(NASTY) in as_html) == (f"- {NASTY}" in plain) == (mode == "full")

    def test_only_real_references_are_decoded(self):
        text = "&copy; &amp;lt; &params; a&b; `&lt;`"
        assert formatter.strip_markup(text) == "© &lt; &params; a&b; `&lt;`"
        assert formatter.md_to_html(text) == "© &amp;lt; &amp;params; a&amp;b; <code>&amp;lt;</code>"

    def test_digits_between_escaped_characters(self):
        text = "*1*0*2>&1<3>"
        assert formatter.md_to_html(formatter.escape_markup(text)) == formatter.escape_html(text)

    @pytest.mark.parametrize("markdown, code", [
        ("```c++\nint x;\n```", '<pre><code class="language-c++">int x;\n</code></pre>'),
        ("````\n```\nx\n```\n````", "<pre><code>```\nx\n```\n</code></pre>"),
        ("   ```sh\n   ls\n     -l\n   ```", '   <pre><code class="language-sh">ls\n  -l\n</code></pre>'),
        ("> ```\n> x\n> ```", "<blockquote><pre><code>x\n</code></pre></blockquote>"),
        ("```md\n1. Run\n    ```sh\n    ls\n    ```\n```",
         '<pre><code class="language-md">1. Run\n    ```sh\n    ls\n    ```\n</code></pre>'),
        ("```\nstill open", "<pre><code>still open</code></pre>"),
    ])
    def test_code_blocks(self, markdown, code):
        assert formatter.md_to_html(f"{markdown}\n\n**b**") == f"{code}\n\n<b>b</b>" or "still open" in markdown
        assert formatter.md_to_html(markdown) == code

    def test_tags_never_overlap(self):
        # Telegram rejects the whole message for one misplaced tag
        assert formatter.md_to_html("**Note: 5*3** and 4*2") == "<b>Note: 5*3</b> and 4*2"
        assert formatter.md_to_html("*a **b** c* 5 * 3 * 2") == "<i>a <b>b</b> c</i> 5 * 3 * 2"
        assert formatter.md_to_html("5 * 3*2") == "5 * 3*2"

    def test_tool_result_is_a_block_of_its_own(self):
        chain = MessageChain()
        chain.append_text(formatter.format_tool_result("a <b>\n\n`c`\n"))
        chain.append_text("Next thought")
        # An empty line or a line without a blank one after it would break the HTML block
        assert chain.render() == (
            "<blockquote expandable>a &lt;b&gt;<br><br>`c`</blockquote>\n\nNext thought")
        assert formatter.md_to_html(chain.render()) == (
            "<blockquote expandable>a &lt;b&gt;\n\n`c`</blockquote>\n\nNext thought")
        assert formatter.strip_markup(chain.render()) == "a <b>\n\n`c`\n\nNext thought"


class TestToolLine:
    def test_is_one_line_cut_between_words(self):
        command = "cat > /tmp/ab2.py <<'EOF'\nimport asyncio,\n  subprocess, sys\nprint(1)\nEOF"
        assert formatter.format_tool_call("Bash", {"command": "echo a\n\techo b"}) == "▶️ Bash: echo a echo b"
        assert formatter.format_tool_call("Bash", {"command": command}) == (
            "▶️ Bash: cat > /tmp/ab2.py <<'EOF' import asyncio, subprocess, sys…")
        assert formatter.format_tool_call("Bash", {"command": "x" * 60}) == "▶️ Bash: " + "x" * 60
        assert formatter.format_tool_call("Bash", {"command": "x" * 61}) == "▶️ Bash: " + "x" * 59 + "…"
        words = " ".join(["word"] * 12) + "…"
        assert formatter.format_tool_call("Grep", {"pattern": "word " * 30}) == f"🔍 Grep: {words}"
        assert formatter.format_tool_call("Agent", {"prompt": "word " * 30}) == f"🤖 Subagent → {words}"

    @pytest.mark.parametrize("name", ["Bash", "Read", "Grep", "Agent", "Other"])
    def test_malformed_input_does_not_stop_the_turn(self, name):
        keys = ("command", "file_path", "pattern", "description")
        for value in (None, 5, ["ls"]):
            assert name in formatter.format_tool_call(name, dict.fromkeys(keys, value)).replace("Subagent", "Agent")
        formatter.format_tool_call(name, None)


def _drain(chain: MessageChain) -> list[str]:
    parts = []
    while chain.needs_new_message:
        parts.append(chain.complete_current())
        assert parts[-1] and len(parts) < 500
    return [*parts, chain.current_text]


class TestSplit:
    def test_prefers_a_paragraph_border_in_the_second_half(self):
        chain = MessageChain(max_length=100)
        chain.append_text("a" * 30 + "\n\n" + "b" * 30 + "\n\n" + "c" * 10 + "\n" + "d" * 10 + "\n" + "e" * 30)
        assert _drain(chain) == ["a" * 30 + "\n\n" + "b" * 30, "c" * 10 + "\n" + "d" * 10 + "\n" + "e" * 30]

    def test_otherwise_cuts_at_a_line_then_at_a_word(self):
        chain = MessageChain(max_length=100)
        chain.append_text("a" * 20 + "\n\n" + "b" * 60 + "\n" + "c" * 60)
        assert _drain(chain) == ["a" * 20 + "\n\n" + "b" * 60, "c" * 60]
        chain = MessageChain(max_length=100)
        chain.append_text("word " * 30)
        assert _drain(chain) == [" ".join(["word"] * 20), " ".join(["word"] * 10)]

    def test_blocks_stay_whole(self):
        chain = MessageChain(max_length=100, tool_mode="full")
        chain.append_text("a" * 60)
        chain.append_notice("b" * 50)
        chain.append_tool_call("c" * 40)
        chain.append_tool_call("d" * 40)
        assert _drain(chain) == ["a" * 60, "> " + "b" * 50 + "\n\n- " + "c" * 40, "- " + "d" * 40]
        assert chain.tool_count == 2

    @pytest.mark.parametrize("opening", ["```python", "````c++ title=x", "~~~"])
    def test_code_continues_in_the_next_message(self, opening):
        fence = re.match(r"[`~]+", opening)[0]
        code = [f"line_{i} = {i}" if i % 7 else "" for i in range(1, 60)]
        chain = MessageChain(max_length=200)
        text = "Intro\n\n" + "\n".join([opening, *code, fence]) + "\n\nOutro"
        parts, collected = [], []
        for i in range(0, len(text), 9):  # cut while the text is still arriving
            chain.append_text(text[i:i + 9])
            while chain.needs_new_message:
                parts.append(chain.complete_current())
        parts.append(chain.current_text)
        assert len(parts) > 3 and max(map(len, parts)) <= 200
        for part in parts:
            block = re.search(rf"^{re.escape(opening)}\n(.*?)\n{fence}$", part, re.M | re.S)
            assert part.count(fence) == 2  # opened with the language, closed, nothing else
            collected += block[1].split("\n")
        assert [line for line in collected if line] == [line for line in code if line]
        assert parts[0].startswith("Intro\n\n") and parts[-1].endswith(f"{fence}\n\nOutro")

    def test_no_empty_code_block_at_the_cut(self):
        lines = ["x" * 20] * 3
        # The limit is reached right after the opening line, and right before the closing fence
        chain = MessageChain(max_length=60)
        chain.append_text("a" * 40 + "\n```python\n" + "\n".join(lines) + "\n```")
        assert _drain(chain)[:2] == ["a" * 40, "```python\n" + "x" * 20 + "\n" + "x" * 20 + "\n```"]
        chain = MessageChain(max_length=77)
        chain.append_text("```python\n" + "\n".join(lines) + "\n```\nafter")
        assert _drain(chain) == ["```python\n" + "\n".join(lines) + "\n```", "after"]

    def test_next_message_does_not_start_inside_a_nested_list(self):
        # Without the item above, four spaces would turn the first line into code
        chain = MessageChain(max_length=100)
        chain.append_text("- one\n    - " + "a" * 50 + "\n- two\n    - " + "b" * 10 + "\n    - " + "c" * 40)
        assert _drain(chain) == ["- one\n    - " + "a" * 50, "- two\n    - " + "b" * 10 + "\n    - " + "c" * 40]
        # No other place to cut: a list loses its indentation, a code block needs it to find its end
        item = "    - " + "a" * 60
        for rest, expected in (
            ("    - " + "b" * 40, "- " + "b" * 40),
            ("    ```\n    " + "b" * 40 + "\n    ```\nafter", "```\n" + "b" * 40 + "\n```\nafter"),
        ):
            chain = MessageChain(max_length=100)
            chain.append_text(f"- one\n{item}\n{rest}")
            assert _drain(chain) == [f"- one\n{item}", expected]

    def test_code_in_a_nested_list(self):
        code = "\n".join(f"    line_{i}" for i in range(20))
        chain = MessageChain(max_length=120)
        chain.append_text(f"- a\n  - b\n\n    ```sh\n{code}\n")
        first = chain.complete_current()
        assert first.startswith("- a\n  - b\n\n    ```sh\n    line_0\n") and first.endswith("\n    ```")
        chain.append_text("    ```\n\nafter")  # the closing fence arrives with its indentation
        # Outside the list four spaces would make the fence itself code
        assert re.match(r"```sh\nline_\d+\n", chain.current_text)
        assert _drain(chain)[-1].endswith("line_19\n```\n\nafter")

    def test_nothing_is_lost(self):
        rnd = random.Random(7)
        for _ in range(150):
            chain, words, in_code = MessageChain(max_length=rnd.choice([80, 150, 300])), [], False
            for i in range(rnd.randint(20, 200)):
                words.append(f"w{i}")
                if rnd.random() < 0.15:
                    end = "\n```\n" if in_code else "\n```py\n"
                    in_code = not in_code
                else:
                    end = rnd.choice(["\n", "\n\n", "\n    ", *([] if in_code else [" ", "\n- ", "\n    - ", "\n1. "])])
                chain.append_text(words[-1] + end)
            parts = _drain(chain)
            assert re.findall(r"w\d+", "\n".join(parts)) == words
            assert max(map(len, parts)) <= chain.max_length
            assert all(part.count("```") % 2 == 0 for part in parts)


class TestOtherUsers:
    def test_successor_continues_the_turn(self, clock):
        chain = MessageChain(max_length=50, tool_mode="full")
        chain.model = "claude-opus-5-6"
        chain.append_text("text")
        chain.append_tool_call("▶️ Bash: pytest -q")
        clock.value += 45
        nxt = chain.successor()
        assert (nxt.max_length, nxt.tool_mode, nxt.current_text) == (50, "full", "")
        assert nxt.render_live(draft=True) == (
            "<tg-thinking>claude-opus-5-6 · ▶️ Bash: pytest -q · 45s · 1 tool</tg-thinking>")
        nxt.append_tool_call("▶️ Bash: ls")
        assert nxt.tool_count == 2 and chain.tool_count == 1

    def test_marker_after_hidden_tool_calls_makes_no_message(self):
        chain = MessageChain()
        chain.append_tool_call("📂 Read: a.py")
        chain.append_text("===MSG===answer")
        assert chain.split_on_marker("===MSG===") == (False, "answer")

    def test_replayed_tool_lines(self):
        """_LazyStream replays the tool calls it buffered before the first text."""
        chain = MessageChain()
        for line in ("📂 Read: a.py", "▶️ Bash: ls"):
            chain.append_tool_call(line)
        chain.append_text("Answer")
        assert chain.render() == "Answer"
        assert chain.render_live(draft=True) == "Answer\n\n<tg-thinking>Thinking… · 2 tools</tg-thinking>"

    def test_restart_preview(self):
        """bot_restart shows chain.render() of the running turn."""
        for text, preview in (("Half an answ", "Half an answ"), ("", "🛠 1 tool · last: ▶️ Bash: ls")):
            chain = MessageChain()
            chain.append_tool_call("▶️ Bash: ls")
            chain.append_text(text)
            stream = SimpleNamespace(chain=chain, _current_msg=SimpleNamespace(message_id=7))
            assert RestartResumeMixin._extract_stream_message_info(stream) == (7, preview)
