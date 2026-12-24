"""Tests for tool display mode switching (compact / full / off), persistence, button & /tools."""
import asyncio
import json
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from claude_tg import stream as stream_mod
from claude_tg.bot import ClaudeTelegramBot
from claude_tg.config import Config
from claude_tg.stream import TelegramStream


def _make_bot(tmp_path, chat_id=-100123456, env_extra=None):
    env = {
        "TELEGRAM_BOT_TOKEN": "123:abc",
        "TELEGRAM_CHAT_ID": str(chat_id),
        "CLAUDE_WORK_DIR": str(tmp_path),
    }
    if env_extra:
        env.update(env_extra)
    with patch.dict(os.environ, env, clear=False):
        cfg = Config()
    bot = ClaudeTelegramBot(cfg)
    bot._app = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock()))
    return bot


class _FakeMsg:
    def __init__(self, msg_id=10, text="⏳ Thinking..."):
        self.message_id = msg_id
        self.text = text
        self.edits = []
        self.deleted = False

    async def edit_text(self, text, reply_markup=None, **kw):
        self.text = text
        self.edits.append((text, reply_markup))

    async def delete(self):
        self.deleted = True


class _FakeTGBot:
    def __init__(self):
        self.sent = []
        self.api_calls = []

    async def send_message(self, chat_id, text, reply_markup=None, **kw):
        msg = _FakeMsg(msg_id=len(self.sent) + 1, text=text)
        self.sent.append((text, reply_markup))
        return msg

    async def do_api_request(self, method, api_kwargs=None):
        self.api_calls.append((method, api_kwargs))
        return True


def test_default_tool_mode_is_compact(tmp_path):
    bot = _make_bot(tmp_path)
    assert bot.get_tool_mode(-100123456) == "compact"


def test_env_overrides_default_tool_mode(tmp_path):
    bot = _make_bot(tmp_path, env_extra={"CLAUDE_TG_TOOL_MODE": "full"})
    assert bot.get_tool_mode(-100123456) == "full"


def test_tool_mode_persists_per_chat(tmp_path):
    bot = _make_bot(tmp_path)
    bot.set_tool_mode(-100123456, "full")
    bot.set_tool_mode(999, "off")

    prefs_path = tmp_path / "data" / "ui_prefs.json"
    assert prefs_path.is_file()
    data = json.loads(prefs_path.read_text(encoding="utf-8"))
    assert data["-100123456"]["tool_mode"] == "full"
    assert data["999"]["tool_mode"] == "off"

    # Reload in a fresh bot instance
    bot2 = _make_bot(tmp_path)
    assert bot2.get_tool_mode(-100123456) == "full"
    assert bot2.get_tool_mode(999) == "off"
    assert bot2.get_tool_mode(777) == "compact"


def test_stream_keyboard_has_cancel_and_toggle(tmp_path):
    bot = _make_bot(tmp_path)
    kb = bot._stream_keyboard(-100123456)
    row = kb.inline_keyboard[0]
    assert len(row) == 2
    assert row[0].text == "🛑 Cancel"
    assert row[0].callback_data == "claude_cancel"
    assert row[1].text == "🔽 Тулы: компакт"
    assert row[1].callback_data == "tools:toggle:-100123456"


def test_live_toggle_callback_rerenders_active_stream(tmp_path, monkeypatch):
    monkeypatch.setattr(stream_mod, "DRAFT_ENABLED", False)
    monkeypatch.setattr(stream_mod, "RICH_ENABLED", False)

    async def run():
        bot = _make_bot(tmp_path, chat_id=-100555)
        tg_bot = _FakeTGBot()
        stream = TelegramStream(
            tg_bot,
            -100555,
            update_interval=0,
            reply_markup=bot._stream_keyboard(-100555),
            tool_mode=bot.get_tool_mode(-100555),
        )
        msg = await stream.start()
        await stream.push_tool_call("📂 Read: a.py")
        await stream.push_tool_call("✏️ Edit: b.py")
        assert "🛠 2 tools · last: ✏️ Edit: b.py" in msg.text

        chat = bot._get_chat(-100555)
        chat.stream = stream

        # Toggle compact -> full
        query = SimpleNamespace(
            data="tools:toggle:-100555",
            from_user=SimpleNamespace(id=1),
            message=SimpleNamespace(chat_id=-100555, message_thread_id=None),
            answer=AsyncMock(),
            edit_message_text=AsyncMock(),
        )
        update = SimpleNamespace(callback_query=query)
        await bot.handle_tools_callback(update, SimpleNamespace())
        assert bot.get_tool_mode(-100555) == "full"
        assert "📂 Read: a.py" in msg.text
        assert "✏️ Edit: b.py" in msg.text
        assert msg.edits[-1][1].inline_keyboard[0][1].text == "🔼 Тулы: все"

        # Toggle full -> off (no text yet -> ⏳ Thinking...)
        await bot.handle_tools_callback(update, SimpleNamespace())
        assert bot.get_tool_mode(-100555) == "off"
        assert msg.text == "⏳ Thinking..."
        assert msg.edits[-1][1].inline_keyboard[0][1].text == "🙈 Тулы: скрыть"

        # Toggle off -> compact
        await bot.handle_tools_callback(update, SimpleNamespace())
        assert bot.get_tool_mode(-100555) == "compact"
        assert "🛠 2 tools · last: ✏️ Edit: b.py" in msg.text

    asyncio.run(run())


def test_finalize_respects_tool_mode(tmp_path, monkeypatch):
    monkeypatch.setattr(stream_mod, "DRAFT_ENABLED", False)
    monkeypatch.setattr(stream_mod, "RICH_ENABLED", False)

    async def run():
        tg_bot = _FakeTGBot()
        # off mode: tools omitted, only reply remains
        s = TelegramStream(tg_bot, -100555, update_interval=0, tool_mode="off")
        msg = await s.start()
        await s.push_tool_call("📂 Read: secret.py")
        await s.push_text("Answer")
        await s.finalize(footer="⏱ 2s")
        assert "secret.py" not in msg.text
        assert "Answer" in msg.text
        assert "⏱ 2s" in msg.text

        # compact mode: tools collapsed in final message too
        s2 = TelegramStream(tg_bot, -100555, update_interval=0, tool_mode="compact")
        msg2 = await s2.start()
        await s2.push_tool_call("📂 Read: a.py")
        await s2.push_tool_call("✏️ Edit: b.py")
        await s2.push_text("Answer")
        await s2.finalize(footer="⏱ 3s")
        assert "🛠 2 tools · last: ✏️ Edit: b.py" in msg2.text
        assert "Read: a.py" not in msg2.text
        assert "Answer" in msg2.text

    asyncio.run(run())


def test_cmd_tools_and_set_callback(tmp_path, monkeypatch):
    monkeypatch.setattr(stream_mod, "DRAFT_ENABLED", False)
    monkeypatch.setattr(stream_mod, "RICH_ENABLED", False)

    async def run():
        bot = _make_bot(tmp_path, chat_id=-100555)
        reply_mock = AsyncMock()
        msg = SimpleNamespace(
            chat_id=-100555,
            message_thread_id=None,
            reply_text=reply_mock,
        )
        update = SimpleNamespace(
            effective_chat=SimpleNamespace(id=-100555),
            effective_user=SimpleNamespace(id=1),
            message=msg,
        )

        # No args -> shows current + 3 buttons
        await bot.cmd_tools(update, SimpleNamespace(args=[]))
        text, markup = reply_mock.call_args.args[0], reply_mock.call_args.kwargs["reply_markup"]
        assert "compact" in text
        assert len(markup.inline_keyboard[0]) == 3

        # Valid arg -> persists and replies
        await bot.cmd_tools(update, SimpleNamespace(args=["off"]))
        assert bot.get_tool_mode(-100555) == "off"

        # Invalid arg -> warning, does not overwrite
        await bot.cmd_tools(update, SimpleNamespace(args=["bogus"]))
        assert bot.get_tool_mode(-100555) == "off"
        assert "Неизвестный режим" in reply_mock.call_args.args[0]

        # tools:set:full callback updates pref and edits selector message
        query = SimpleNamespace(
            data="tools:set:full",
            from_user=SimpleNamespace(id=1),
            message=SimpleNamespace(chat_id=-100555, message_thread_id=None),
            answer=AsyncMock(),
            edit_message_text=AsyncMock(),
        )
        await bot.handle_tools_callback(SimpleNamespace(callback_query=query), SimpleNamespace())
        assert bot.get_tool_mode(-100555) == "full"
        query.edit_message_text.assert_awaited_once()

    asyncio.run(run())


def test_mcp_tests_isolated_from_real_env():
    assert "TELEGRAM_BOT_TOKEN" not in os.environ
    assert "TELEGRAM_CHAT_ID" not in os.environ
    assert os.environ.get("CLAUDE_WORK_DIR", "") != "/home/ubuntu"
