"""Tests for Claude Duet-style Forum Topic Tasks."""
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from claude_tg.bot import ClaudeTelegramBot, normalize_thread_id
from claude_tg.config import Config
from claude_tg.stream import TelegramStream


def _make_bot(tmp_path, *, chat_id: int = 964804554, allowed: str = "-1005641124418"):
    env = {
        "TELEGRAM_BOT_TOKEN": "123:abc",
        "TELEGRAM_CHAT_ID": str(chat_id),
        "TELEGRAM_ALLOWED_CHAT_IDS": allowed,
        "CLAUDE_WORK_DIR": str(tmp_path),
    }
    with patch.dict(os.environ, env, clear=False):
        cfg = Config()
    bot = ClaudeTelegramBot(cfg)
    bot._app = SimpleNamespace(
        bot=SimpleNamespace(
            create_forum_topic=AsyncMock(return_value=SimpleNamespace(message_thread_id=77)),
            edit_forum_topic=AsyncMock(),
            close_forum_topic=AsyncMock(),
            send_message=AsyncMock(),
        )
    )
    return bot


class TestNormalizeAndRouting:
    def test_normalize_thread_id(self):
        assert normalize_thread_id(None) is None
        assert normalize_thread_id(0) is None
        assert normalize_thread_id(1) is None
        assert normalize_thread_id(42) == 42

    def test_get_chat_separates_main_and_task_sessions(self, tmp_path):
        bot = _make_bot(tmp_path)
        main_sg = bot._get_chat(-1005641124418)
        gen_sg = bot._get_chat(-1005641124418, thread_id=1)
        task_77 = bot._get_chat(-1005641124418, thread_id=77)

        assert main_sg is gen_sg
        assert task_77 is not main_sg
        assert task_77.is_task is True
        assert main_sg.is_task is False
        assert str(main_sg.runner.session_state_path).endswith("-1005641124418.json")
        assert str(task_77.runner.session_state_path).endswith("-1005641124418_77.json")
        assert task_77.runner.env_overrides["TELEGRAM_THREAD_ID"] == "77"
        assert task_77.runner.env_overrides["CLAUDE_TG_IS_TASK"] == "1"

    def test_chat_for_update_routes_topic(self, tmp_path):
        bot = _make_bot(tmp_path)
        upd_general = SimpleNamespace(
            effective_chat=SimpleNamespace(id=-1005641124418),
            effective_message=SimpleNamespace(message_thread_id=1, is_topic_message=False),
        )
        upd_topic = SimpleNamespace(
            effective_chat=SimpleNamespace(id=-1005641124418),
            effective_message=SimpleNamespace(message_thread_id=88, is_topic_message=True),
        )
        assert bot._chat_for_update(upd_general).thread_id is None
        assert bot._chat_for_update(upd_topic).thread_id == 88


class TestTaskLifecycle:
    @pytest.mark.asyncio
    async def test_create_message_status_close_and_persist(self, tmp_path):
        bot = _make_bot(tmp_path)
        bot._schedule_debounce = AsyncMock()

        created = await bot.create_task("Fix bug", "Check runner.py")
        assert created["chat_id"] == -1005641124418
        assert created["thread_id"] == 77
        assert created["title"] == "Fix bug"
        bot._app.bot.create_forum_topic.assert_awaited_once_with(
            chat_id=-1005641124418, name="Fix bug"
        )
        bot._schedule_debounce.assert_awaited_once()

        task = bot._find_task(77)
        assert task is not None
        task.record_event("TOOL", "Bash(pytest)")
        task.current_activity = "Bash(pytest)"
        status = task.to_status_dict(include_events=True)
        assert status["current_activity"] == "Bash(pytest)"
        assert any("Bash(pytest)" in ev for ev in status["recent_events"])

        # Follow-up message from main chat
        await bot.send_to_task(77, "Also check tests")
        assert "Also check tests" in task.buffer

        # Persisted in tasks.json and restored on a new bot instance
        bot2 = _make_bot(tmp_path)
        restored = bot2._find_task(77)
        assert restored is not None
        assert restored.title == "Fix bug"

        # Close task stops runner and archives topic
        task.runner.stop = AsyncMock()
        closed = await bot.close_task(77)
        assert closed["status"] == "closed"
        task.runner.stop.assert_awaited_once()
        bot._app.bot.close_forum_topic.assert_awaited_once_with(
            chat_id=-1005641124418, message_thread_id=77
        )
        assert bot.list_tasks_data(include_closed=False) == []

    @pytest.mark.asyncio
    async def test_status_transitions_wake_main_and_rename_topic(self, tmp_path):
        bot = _make_bot(tmp_path)
        bot._schedule_debounce = AsyncMock()

        await bot.create_task("Deploy service", "Prepare release")
        task = bot._find_task(77)
        assert task is not None
        main_chat = bot._chats.get(-1005641124418)
        assert main_chat is not None

        # Mark needs_input → wakes General session (does NOT send raw message directly) + prefixes topic title
        res = await bot.update_task_status(77, "needs_input", "Choose staging or prod")
        assert res["status"] == "needs_input"
        assert res["status_note"] == "Choose staging or prod"
        assert res["topic_link"] == "https://t.me/c/5641124418/77"
        bot._app.bot.edit_forum_topic.assert_awaited_with(
            chat_id=-1005641124418, message_thread_id=77, name="⏳ Deploy service"
        )
        # Only the initial "📌 Задача: ..." message was sent to the topic; nothing sent directly to General
        assert bot._app.bot.send_message.await_count == 1
        assert bot._app.bot.send_message.call_args.kwargs["message_thread_id"] == 77
        # Main chat buffer received the [TASK EVENT] trigger
        assert len(main_chat.buffer) == 1
        assert len(main_chat.buffer_triggers) == 1
        trig_text = main_chat.buffer[0]
        assert '[TASK EVENT] Task #77 "Deploy service"' in trig_text
        assert "status=needs_input" in trig_text
        assert "Choose staging or prod" in trig_text
        assert "https://t.me/c/5641124418/77" in trig_text
        # Logged as role="trigger" with source="task_event"
        recent = bot.conversation_log.get_recent(limit=5)
        assert recent[-1]["role"] == "trigger"
        assert recent[-1]["source"] == "task_event"
        assert recent[-1]["chat_id"] == -1005641124418
        # Debounce scheduled for main_chat
        assert bot._schedule_debounce.call_args.args[1] is main_chat

        # Persists needs_input across restart
        bot2 = _make_bot(tmp_path)
        restored = bot2._find_task(77)
        assert restored.status == "needs_input"
        assert restored.status_note == "Choose staging or prod"

        # Mark done with a long reply (>260 chars) → wakes General with full text + ✅ topic prefix
        main_chat.buffer.clear()
        main_chat.buffer_triggers.clear()
        long_reply = "Deployed v2 successfully. " + ("details " * 50)
        task.last_reply = long_reply
        res_done = await bot.update_task_status(77, "done", "Deployed v2")
        assert res_done["status"] == "done"
        bot._app.bot.edit_forum_topic.assert_awaited_with(
            chat_id=-1005641124418, message_thread_id=77, name="✅ Deploy service"
        )
        # Still no direct send_message to General
        assert bot._app.bot.send_message.await_count == 1
        assert len(main_chat.buffer) == 1
        done_trig = main_chat.buffer[0]
        assert "status=done" in done_trig
        assert "Deployed v2" in done_trig
        assert long_reply.strip() in done_trig

    @pytest.mark.asyncio
    async def test_wake_main_chat_fallback_when_no_main_chat(self, tmp_path):
        bot = _make_bot(tmp_path)
        bot._schedule_debounce = AsyncMock()
        await bot.create_task("Orphan task", "Do work")
        task = bot._find_task(77)
        assert task is not None

        # Remove main chat from _chats to force fallback to direct send_message
        bot._chats.pop(-1005641124418, None)
        woke = await bot._wake_main_chat_for_task(task, "needs_input", "Need approval")
        assert woke is False
        main_call = bot._app.bot.send_message.call_args.kwargs
        assert main_call["chat_id"] == -1005641124418
        assert "message_thread_id" not in main_call
        assert main_call["disable_notification"] is False
        assert "⏳ [Orphan task] Ждёт ответа: Need approval" in main_call["text"]

    @pytest.mark.asyncio
    async def test_wake_main_chat_ignores_non_task_and_truncates_huge_reply(self, tmp_path):
        bot = _make_bot(tmp_path)
        bot._schedule_debounce = AsyncMock()
        main_chat = bot._chats[-1005641124418]

        # Non-task session never wakes itself
        woke = await bot._wake_main_chat_for_task(main_chat, "done", "should not loop")
        assert woke is False
        assert main_chat.buffer == []
        bot._schedule_debounce.assert_not_awaited()

        # Huge reply gets truncated cleanly at ~8000 chars
        await bot.create_task("Big report", "Analyze everything")
        task = bot._find_task(77)
        task.last_reply = "x" * 10000
        bot._schedule_debounce.reset_mock()
        await bot._notify_main_chat_task_done(SimpleNamespace(bot=bot._app.bot), task)
        assert len(main_chat.buffer) == 1
        assert "truncated, total 10000 chars" in main_chat.buffer[0]
        assert bot._schedule_debounce.call_args.args[1] is main_chat

    @pytest.mark.asyncio
    async def test_stream_sends_message_thread_id_and_disables_drafts_in_group(self):
        fake_bot = SimpleNamespace(send_message=AsyncMock(return_value=SimpleNamespace(message_id=1)))
        stream = TelegramStream(fake_bot, chat_id=-1005641124418, message_thread_id=77)
        assert stream.draft_mode is False
        await stream.start()
        fake_bot.send_message.assert_awaited_once()
        assert fake_bot.send_message.call_args.kwargs["message_thread_id"] == 77

        # General topic (1) normalizes to None and omits message_thread_id
        fake_bot2 = SimpleNamespace(send_message=AsyncMock(return_value=SimpleNamespace(message_id=2)))
        stream_gen = TelegramStream(fake_bot2, chat_id=-1005641124418, message_thread_id=1)
        await stream_gen.start()
        assert "message_thread_id" not in fake_bot2.send_message.call_args.kwargs
