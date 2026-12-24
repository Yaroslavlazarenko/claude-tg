"""Tests for Telegram streaming and message chaining."""
import pytest
from claude_tg.message_chain import MessageChain


class TestMessageChain:
    """Test the message buffer and chaining logic (no Telegram calls)."""

    def test_append_text(self):
        chain = MessageChain(max_length=100)
        chain.append_text("hello")
        assert chain.current_text == "hello"

    def test_needs_new_message_when_full(self):
        chain = MessageChain(max_length=50)
        chain.append_text("x" * 51)
        assert chain.needs_new_message is True

    def test_no_new_message_when_under_limit(self):
        chain = MessageChain(max_length=100)
        chain.append_text("short")
        assert chain.needs_new_message is False

    def test_split_preserves_text(self):
        chain = MessageChain(max_length=50)
        chain.append_text("a" * 30)
        chain.append_text("b" * 30)
        completed = chain.complete_current()
        assert len(completed) <= 60
        assert chain.current_text  # remainder in new buffer

    def test_append_tool_call(self):
        chain = MessageChain(max_length=200)
        chain.append_text("some text\n")
        chain.append_tool_call("📂 Read: main.py")
        assert "📂 Read: main.py" in chain.current_text

    def test_footer(self):
        chain = MessageChain(max_length=200)
        chain.append_text("response text")
        chain.set_footer("⏱ 5s · 2 turns")
        assert "⏱ 5s · 2 turns" in chain.render()

    def test_tool_modes_compact_full_off(self):
        chain = MessageChain(max_length=500, tool_mode="compact")
        chain.append_tool_call("📂 Read: a.py")
        chain.append_tool_call("✏️ Edit: b.py")
        chain.append_tool_call("▶️ Bash: pytest")
        chain.append_text("Done!\n")

        compact = chain.render()
        assert "🛠 3 tools · last: ▶️ Bash: pytest" in compact
        assert "Read: a.py" not in compact
        assert "Done!" in compact

        chain.tool_mode = "full"
        full = chain.render()
        assert "📂 Read: a.py" in full
        assert "✏️ Edit: b.py" in full
        assert "▶️ Bash: pytest" in full
        assert "Done!" in full

        chain.tool_mode = "off"
        off = chain.render()
        assert "Read: a.py" not in off
        assert "Bash: pytest" not in off
        assert "tools · last:" not in off
        assert off == "Done!\n"

    def test_compact_single_tool_singular(self):
        chain = MessageChain(max_length=200, tool_mode="compact")
        chain.append_tool_call("📂 Read: main.py")
        assert chain.current_text == "🛠 1 tool · last: 📂 Read: main.py\n"

    def test_compact_collapses_contiguous_runs(self):
        chain = MessageChain(max_length=500, tool_mode="compact")
        chain.append_tool_call("📂 Read: a.py")
        chain.append_tool_call("📂 Read: b.py")
        chain.append_text("Middle\n")
        chain.append_tool_call("✏️ Edit: c.py")
        chain.append_text("End")

        text = chain.current_text
        assert "🛠 2 tools · last: 📂 Read: b.py" in text
        assert "Middle\n" in text
        assert "🛠 1 tool · last: ✏️ Edit: c.py" in text
        assert text.endswith("End")

    def test_split_on_marker(self):
        chain = MessageChain(max_length=500, tool_mode="compact")
        chain.append_text("part1===MSG===part2")
        res = chain.split_on_marker("===MSG===")
        assert res == (True, "part2")
        assert chain.current_text == "part1"

