"""Tests for multi-account / multi-chat support."""
import os
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from claude_tg.bot import ClaudeTelegramBot
from claude_tg.config import Config


def _make_update(chat_id: int, text: str = "hi"):
    msg = SimpleNamespace(
        text=text,
        caption=None,
        forward_origin=None,
        forward_from=None,
        forward_from_chat=None,
        forward_sender_name=None,
        reply_text=AsyncMock(),
    )
    return SimpleNamespace(
        effective_chat=SimpleNamespace(id=chat_id),
        message=msg,
    )


class TestMultiChatConfig:
    def test_parses_comma_separated_and_allowed_chat_ids(self, tmp_path):
        env = {
            "TELEGRAM_BOT_TOKEN": "tok",
            "TELEGRAM_CHAT_ID": "690671614, 7484850469",
            "TELEGRAM_ALLOWED_CHAT_IDS": "999111",
            "CLAUDE_WORK_DIR": str(tmp_path),
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = Config()

        assert cfg.chat_id == 690671614
        assert cfg.is_chat_allowed(690671614)
        assert cfg.is_chat_allowed(7484850469)
        assert cfg.is_chat_allowed(999111)
        assert not cfg.is_chat_allowed(123456)
        assert cfg.get_allowed_chat_ids()[0] == 690671614
        assert set(cfg.get_allowed_chat_ids()) == {690671614, 7484850469, 999111}
        assert cfg.validate() == []


class TestMultiChatBot:
    def _make_bot(self, tmp_path):
        env = {
            "TELEGRAM_BOT_TOKEN": "tok",
            "TELEGRAM_CHAT_ID": "690671614",
            "TELEGRAM_ALLOWED_CHAT_IDS": "7484850469",
            "CLAUDE_WORK_DIR": str(tmp_path),
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = Config()
        return ClaudeTelegramBot(cfg)

    def test_per_chat_runners_have_distinct_telegram_chat_id_env(self, tmp_path):
        bot = self._make_bot(tmp_path)
        c1 = bot._get_chat(690671614)
        c2 = bot._get_chat(7484850469)
        assert c1 is not c2
        assert c1.runner.env_overrides["TELEGRAM_CHAT_ID"] == "690671614"
        assert c2.runner.env_overrides["TELEGRAM_CHAT_ID"] == "7484850469"
        assert c1.runner.env_overrides["CLAUDE_TG_TRIGGER_PORT"] == "9357"
        assert c2.runner.env_overrides["CLAUDE_TG_TRIGGER_PORT"] == "9357"

    @pytest.mark.asyncio
    async def test_routes_messages_to_per_chat_buffers_and_blocks_strangers(self, tmp_path):
        bot = self._make_bot(tmp_path)
        ctx = SimpleNamespace(bot=SimpleNamespace())

        with patch.object(bot, "_schedule_debounce", new=AsyncMock()) as sched:
            await bot.handle_text(_make_update(690671614, "from main"), ctx)
            await bot.handle_text(_make_update(7484850469, "from heisenburger"), ctx)
            await bot.handle_text(_make_update(999999999, "from stranger"), ctx)

        assert bot._get_chat(690671614).buffer == ["from main"]
        assert bot._get_chat(7484850469).buffer == ["from heisenburger"]
        assert 999999999 not in bot._chats
        assert sched.await_count == 2

    def test_can_update_claude_checks_all_chats(self, tmp_path):
        bot = self._make_bot(tmp_path)
        c1 = bot._get_chat(690671614)
        c2 = bot._get_chat(7484850469)
        c1.last_activity = time.time() - 600
        c2.last_activity = time.time() - 600
        assert bot._can_update_claude_now(idle_grace=300) is True

        c2.runner.is_processing = True
        assert bot._can_update_claude_now(idle_grace=300) is False
