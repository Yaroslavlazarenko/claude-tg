"""Tests for incoming Bot API 10.3 rich_message handling."""
import pytest
from telegram import Update

from claude_tg.message_context import _RichMessageFilter, _extract_rich_text


def _make_update(msg_extra: dict) -> Update:
    payload = {
        "update_id": 1,
        "message": {
            "message_id": 42,
            "date": 1766509800,
            "chat": {"id": 123, "type": "private"},
            "from": {"id": 123, "is_bot": False, "first_name": "Test"},
            **msg_extra,
        },
    }
    return Update.de_json(payload, None)


def test_filter_matches_rich_message_without_text():
    f = _RichMessageFilter()
    u = _make_update({
        "rich_message": {"markdown": "# Title\n\nHello **world**"},
        "forward_origin": {
            "type": "user",
            "date": 1766509700,
            "sender_user": {"id": 999, "is_bot": True, "first_name": "Bot"},
        },
    })
    assert u.message.text is None
    assert f.check_update(u) is True


def test_filter_skips_plain_text_and_unrelated_updates():
    f = _RichMessageFilter()
    u_text = _make_update({"text": "hello"})
    u_both = _make_update({"text": "hello", "rich_message": {"markdown": "md"}})
    u_empty = _make_update({})
    assert f.check_update(u_text) is False
    assert f.check_update(u_both) is False
    assert f.check_update(u_empty) is False


def test_extract_rich_text_markdown_preferred():
    u = _make_update({"rich_message": {"markdown": "# H\n\nbody", "html": "<h1>H</h1>"}})
    assert _extract_rich_text(u.message) == "# H\n\nbody"


def test_extract_rich_text_structured_blocks():
    u = _make_update({
        "rich_message": {
            "blocks": [
                {"type": "heading", "text": "Routing"},
                {"type": "paragraph", "content": [{"text": "Use x-routed-proxy"}]},
                {"type": "code", "code": "print('hi')"},
            ]
        }
    })
    assert _extract_rich_text(u.message) == "Routing\nUse x-routed-proxy\nprint('hi')"


def test_extract_rich_text_unknown_dict_fallback():
    u = _make_update({"rich_message": {"opaque": 123}})
    res = _extract_rich_text(u.message)
    assert res is not None and res.startswith("[rich_message:") and "opaque" in res


def test_extract_rich_text_absent():
    u = _make_update({"text": "plain"})
    assert _extract_rich_text(u.message) is None


@pytest.mark.asyncio
async def test_handle_rich_message_queues_with_forward_prefix():
    from unittest.mock import AsyncMock, MagicMock
    from claude_tg.bot import ClaudeTelegramBot

    bot = ClaudeTelegramBot.__new__(ClaudeTelegramBot)
    chat = MagicMock()
    chat.chat_id = 123
    chat.waiting_text_for_askq = None
    chat.buffer = []
    bot._chat_for_update = MagicMock(return_value=chat)
    bot._schedule_debounce = AsyncMock()

    u = _make_update({
        "rich_message": {"markdown": "### Debug\n`x-routed-proxy`"},
        "forward_origin": {
            "type": "user",
            "date": 1766509700,
            "sender_user": {"id": 999, "is_bot": True, "first_name": "Neurological"},
        },
    })
    await bot.handle_rich_message(u, MagicMock())
    assert len(chat.buffer) == 1
    assert chat.buffer[0].startswith("📨 Forwarded from Neurological:\n")
    assert "### Debug" in chat.buffer[0]
    bot._schedule_debounce.assert_awaited_once()
