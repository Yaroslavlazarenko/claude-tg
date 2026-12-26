"""Tests for restart state persistence, Cancel cleanup, and auto-resume."""
import asyncio
import json
import os
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from claude_tg.bot import ClaudeTelegramBot
from claude_tg.config import Config
from claude_tg.runner import EventType, StreamEvent
from claude_tg.session import _RESTART_RESUME_MAX_AGE_SECONDS, _RESTART_RESUME_MAX_ATTEMPTS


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
    tg_bot = SimpleNamespace(
        send_message=AsyncMock(return_value=SimpleNamespace(message_id=501, text="⏳ Thinking...")),
        edit_message_text=AsyncMock(),
        edit_message_reply_markup=AsyncMock(),
        set_my_commands=AsyncMock(),
        create_forum_topic=AsyncMock(return_value=SimpleNamespace(message_thread_id=77)),
        edit_forum_topic=AsyncMock(),
        close_forum_topic=AsyncMock(),
    )
    bot._app = SimpleNamespace(bot=tg_bot)
    return bot


class _FakeStream:
    def __init__(self, message_id: int = 501, text: str = "🔧 Bash(pytest)"):
        self._current_msg = SimpleNamespace(message_id=message_id, text=text)
        self._first_msg = self._current_msg
        self.bot = SimpleNamespace(send_message=AsyncMock())
        self.chat_id = -1005641124418
        self.message_thread_id = None
        self.chain = SimpleNamespace(render=lambda: text)

    async def start(self):
        return self._current_msg

    async def push_text(self, text: str):
        pass

    async def push_tool_call(self, line: str):
        pass

    async def push_tool_result(self, html: str):
        pass

    async def start_new_message(self):
        pass

    async def finalize(self, footer: str = "", cancelled: bool = False):
        pass


class TestRestartResumePersistence:
    @pytest.mark.asyncio
    async def test_process_buffer_writes_and_clears_only_own_entry(self, tmp_path):
        bot = _make_bot(tmp_path)
        main_chat = bot._get_chat(-1005641124418)
        other_chat = bot._get_chat(-1005641124418, thread_id=88)

        # Pre-seed another session's entry to make sure normal completion only removes its own
        bot._upsert_restart_resume_entry(other_chat, last_tool_summary="Read(foo.py)")
        assert bot._restart_resume_path.is_file()

        captured_during_turn = []

        async def fake_run(prompt):
            data = json.loads(bot._restart_resume_path.read_text(encoding="utf-8"))
            captured_during_turn.extend(data)
            yield StreamEvent(
                type=EventType.TOOL_USE,
                tool_name="Bash",
                tool_input={"command": "echo hi"},
                tool_id="t1",
            )
            yield StreamEvent(
                type=EventType.RESULT,
                text="Done!",
                cost_usd=0.01,
                duration_ms=1000,
                num_turns=1,
            )

        main_chat.runner.run = fake_run
        main_chat.runner.has_pending_events = lambda: False
        main_chat.buffer.append("hello")
        fake_stream = _FakeStream(message_id=777, text="⏳ Thinking...")
        bot._new_stream = lambda *a, **kw: fake_stream

        ctx = SimpleNamespace(bot=bot._app.bot)
        await bot._process_buffer(ctx, main_chat)

        # Entry for main_chat existed during the turn with stream_message_id=777
        main_entries = [e for e in captured_during_turn if e["thread_id"] is None]
        assert len(main_entries) == 1
        assert main_entries[0]["chat_id"] == -1005641124418
        assert main_entries[0]["stream_message_id"] == 777
        assert main_entries[0]["last_prompt"] == "hello"

        # After normal completion, main_chat entry is removed while thread_id=88 stays
        remaining = json.loads(bot._restart_resume_path.read_text(encoding="utf-8"))
        assert len(remaining) == 1
        assert remaining[0]["thread_id"] == 88

    @pytest.mark.asyncio
    async def test_process_buffer_keeps_entry_during_shutdown(self, tmp_path):
        bot = _make_bot(tmp_path)
        main_chat = bot._get_chat(-1005641124418)
        main_chat.resume_attempts = 1

        async def fake_run(prompt):
            bot._shutting_down = True
            raise asyncio.CancelledError()
            yield  # pragma: no cover

        main_chat.runner.run = fake_run
        main_chat.runner.has_pending_events = lambda: False
        main_chat.buffer.append("restart service")
        bot._new_stream = lambda *a, **kw: _FakeStream(message_id=888)

        ctx = SimpleNamespace(bot=bot._app.bot)
        with pytest.raises(asyncio.CancelledError):
            await bot._process_buffer(ctx, main_chat)

        saved = json.loads(bot._restart_resume_path.read_text(encoding="utf-8"))
        assert len(saved) == 1
        assert saved[0]["stream_message_id"] == 888
        assert saved[0]["resume_attempts"] == 1

    @pytest.mark.asyncio
    async def test_process_buffer_resets_state_when_stream_start_fails(self, tmp_path):
        from telegram.error import TimedOut

        bot = _make_bot(tmp_path)
        main_chat = bot._get_chat(-1005641124418)
        main_chat.buffer.append("what is new")

        failing_stream = _FakeStream(message_id=999)

        async def boom_start():
            raise TimedOut("Timed out")

        failing_stream.start = boom_start
        bot._new_stream = lambda *a, **kw: failing_stream
        bot._app.bot.send_message = AsyncMock(side_effect=TimedOut("Still timed out"))

        async def fake_run(prompt):
            for event in ():
                yield event

        main_chat.runner.run = fake_run

        ctx = SimpleNamespace(bot=bot._app.bot)
        await bot._process_buffer(ctx, main_chat)

        assert main_chat.runner.is_processing is False
        assert main_chat.stream is None
        assert main_chat.status == "idle"
        assert main_chat.current_activity == ""
        assert not bot._restart_resume_path.exists()
        turn_state = json.loads((tmp_path / "data" / "turn.json").read_text(encoding="utf-8"))
        assert turn_state["is_processing"] is False

    @pytest.mark.asyncio
    async def test_save_and_mark_restarting_sessions_strips_cancel_button(self, tmp_path):
        bot = _make_bot(tmp_path)
        task = bot._get_chat(-1005641124418, thread_id=77)
        task.runner.is_processing = True
        task.stream = _FakeStream(message_id=912, text="🔧 Bash(systemctl restart)")
        task.current_activity = "Bash(systemctl restart)"
        task.last_prompt = "Restart the bot"

        saved = await bot._save_and_mark_restarting_sessions(bot=bot._app.bot, edit_messages=True)
        assert len(saved) == 1
        assert saved[0]["thread_id"] == 77
        assert saved[0]["stream_message_id"] == 912
        assert saved[0]["msg_cleaned"] is True
        bot._app.bot.edit_message_text.assert_awaited_once()
        kwargs = bot._app.bot.edit_message_text.call_args.kwargs
        assert kwargs["chat_id"] == -1005641124418
        assert kwargs["message_id"] == 912
        assert kwargs["reply_markup"] is None
        assert "♻️ Bot is restarting" in kwargs["text"]


class TestRestartResumeOnInit:
    @pytest.mark.asyncio
    async def test_post_init_clears_file_strips_cancel_and_resumes_general_and_task(self, tmp_path):
        bot = _make_bot(tmp_path)
        bot._schedule_debounce = AsyncMock()

        main_chat = bot._get_chat(-1005641124418)
        main_chat.runner.session_id = "sess-main-123"
        task = bot._get_chat(-1005641124418, thread_id=77)
        task.runner.session_id = "sess-task-456"

        now = time.time()
        entries = [
            {
                "chat_id": -1005641124418,
                "thread_id": None,
                "stream_message_id": 1001,
                "msg_text": "🔧 Bash(systemctl restart)",
                "last_tool_summary": "Bash(systemctl restart)",
                "last_prompt": "Update and restart",
                "ts": now,
                "resume_attempts": 0,
                "msg_cleaned": False,
            },
            {
                "chat_id": -1005641124418,
                "thread_id": 77,
                "stream_message_id": 1002,
                "msg_text": "🔧 Bash(pytest)",
                "last_tool_summary": "Bash(pytest)",
                "last_prompt": "Run the tests",
                "ts": now,
                "resume_attempts": 1,
                "msg_cleaned": True,
            },
        ]
        bot._restart_resume_path.parent.mkdir(parents=True, exist_ok=True)
        bot._restart_resume_path.write_text(json.dumps(entries), encoding="utf-8")

        with patch("claude_tg.bot_restart._RESTART_RESUME_DELAY_SECONDS", 0):
            await bot._handle_restart_resume_on_init(bot._app)
            assert not bot._restart_resume_path.exists()
            assert bot._restart_resume_task is not None
            await bot._restart_resume_task

        # Only the entry with msg_cleaned=False gets edited on startup
        bot._app.bot.edit_message_text.assert_awaited_once()
        edit_kwargs = bot._app.bot.edit_message_text.call_args.kwargs
        assert edit_kwargs["message_id"] == 1001
        assert edit_kwargs["reply_markup"] is None
        assert "♻️ Interrupted by a restart" in edit_kwargs["text"]

        # Both General and Task received [RESTART RESUME] trigger via _schedule_debounce
        assert len(main_chat.buffer) == 1
        assert "[RESTART RESUME]" in main_chat.buffer[0]
        assert "systemctl restart" in main_chat.buffer[0]
        assert main_chat.resume_attempts == 1

        assert len(task.buffer) == 1
        assert "[RESTART RESUME]" in task.buffer[0]
        assert "pytest" in task.buffer[0]
        assert task.resume_attempts == 2

        assert bot._schedule_debounce.await_count == 2
        scheduled_chats = [call.args[1] for call in bot._schedule_debounce.call_args_list]
        assert main_chat in scheduled_chats
        assert task in scheduled_chats

    @pytest.mark.asyncio
    async def test_post_init_ignores_stale_and_max_attempts_entries(self, tmp_path):
        bot = _make_bot(tmp_path)
        bot._schedule_debounce = AsyncMock()
        main_chat = bot._get_chat(-1005641124418)
        main_chat.runner.session_id = "sess-main-123"
        task = bot._get_chat(-1005641124418, thread_id=77)
        task.runner.session_id = "sess-task-456"

        now = time.time()
        entries = [
            {
                "chat_id": -1005641124418,
                "thread_id": None,
                "stream_message_id": 2001,
                "ts": now - (_RESTART_RESUME_MAX_AGE_SECONDS + 60),
                "resume_attempts": 0,
                "msg_cleaned": False,
            },
            {
                "chat_id": -1005641124418,
                "thread_id": 77,
                "stream_message_id": 2002,
                "ts": now,
                "resume_attempts": _RESTART_RESUME_MAX_ATTEMPTS,
                "msg_cleaned": False,
            },
        ]
        bot._restart_resume_path.parent.mkdir(parents=True, exist_ok=True)
        bot._restart_resume_path.write_text(json.dumps(entries), encoding="utf-8")

        await bot._handle_restart_resume_on_init(bot._app)

        assert not bot._restart_resume_path.exists()
        assert bot._restart_resume_task is None
        bot._app.bot.edit_message_text.assert_not_awaited()
        bot._schedule_debounce.assert_not_awaited()
        assert main_chat.buffer == []
        assert task.buffer == []


class TestCmdRestart:
    @pytest.mark.asyncio
    async def test_cmd_restart_saves_resume_state_and_suppresses_duplicate_notice(self, tmp_path):
        bot = _make_bot(tmp_path)
        main_chat = bot._get_chat(-1005641124418)
        main_chat.runner.is_processing = True
        main_chat.runner.session_id = "sess-main-123"
        main_chat.runner.cancel = AsyncMock()
        main_chat.stream = _FakeStream(message_id=3001, text="working...")

        update = SimpleNamespace(
            effective_chat=SimpleNamespace(id=-1005641124418),
            effective_message=SimpleNamespace(message_thread_id=1, is_topic_message=False),
            message=SimpleNamespace(reply_text=AsyncMock()),
        )
        ctx = SimpleNamespace(bot=bot._app.bot)

        with patch("os.execv", MagicMock()) as mock_execv:
            await bot.cmd_restart(update, ctx)
            mock_execv.assert_called_once()

        main_chat.runner.cancel.assert_awaited_once()
        bot._app.bot.edit_message_text.assert_awaited_once()
        saved = json.loads(bot._restart_resume_path.read_text(encoding="utf-8"))
        assert len(saved) == 1
        assert saved[0]["stream_message_id"] == 3001
        assert saved[0]["msg_cleaned"] is True

        # On post_init of the restarted process, _CLAUDE_TG_RESTARTED notice is NOT duplicated
        # for the chat that is already being auto-resumed via restart_resume.json.
        bot2 = _make_bot(tmp_path)
        bot2.config.trigger_port = 0
        bot2._schedule_debounce = AsyncMock()
        bot2._get_chat(-1005641124418).runner.session_id = "sess-main-123"
        app = bot2.build_app()
        try:
            with patch("claude_tg.bot_restart._RESTART_RESUME_DELAY_SECONDS", 0):
                await app.post_init(bot2._app)
                if bot2._restart_resume_task:
                    await bot2._restart_resume_task

            bot2._app.bot.send_message.assert_not_awaited()
        finally:
            for t in (bot2._orphan_watcher, bot2._claude_updater_task):
                if t:
                    t.cancel()
            os.environ.pop("_CLAUDE_TG_RESTARTED", None)
            os.environ.pop("_CLAUDE_TG_RESTARTED_CHAT_ID", None)
            os.environ.pop("_CLAUDE_TG_RESTARTED_THREAD_ID", None)

    @pytest.mark.asyncio
    async def test_post_init_remaps_cleared_main_topic_and_keeps_resume_on_init_failure(self, tmp_path):
        from telegram.error import BadRequest

        bot = _make_bot(tmp_path, chat_id=964804554, allowed="")
        bot.config.trigger_port = 0
        bot.set_main_topic_id(964804554, 1873763)
        main_chat = bot._get_chat(964804554)
        main_chat.runner.session_id = "sess-main-dm"
        bot._schedule_debounce = AsyncMock()
        bot._app.bot.get_me = AsyncMock(
            return_value=SimpleNamespace(
                id=999,
                username="test_bot",
                has_topics_enabled=False,
                allows_users_to_create_topics=False,
            )
        )
        now = time.time()
        bot._restart_resume_path.parent.mkdir(parents=True, exist_ok=True)
        bot._restart_resume_path.write_text(
            json.dumps([
                {
                    "chat_id": 964804554,
                    "thread_id": 1873763,
                    "stream_message_id": None,
                    "msg_text": "",
                    "last_tool_summary": "Bash(ls)",
                    "last_prompt": "hello",
                    "ts": now,
                    "resume_attempts": 0,
                    "msg_cleaned": False,
                }
            ]),
            encoding="utf-8",
        )
        os.environ["_CLAUDE_TG_RESTARTED"] = "1"
        os.environ["_CLAUDE_TG_RESTARTED_CHAT_ID"] = "964804554"
        os.environ["_CLAUDE_TG_RESTARTED_THREAD_ID"] = "1873763"

        app = bot.build_app()
        try:
            with patch("claude_tg.bot_restart._RESTART_RESUME_DELAY_SECONDS", 0):
                await app.post_init(bot._app)
                if bot._restart_resume_task:
                    await bot._restart_resume_task

            # Stale main topic cleared, remapped to root DM without creating phantom task
            assert bot.get_main_topic_id(964804554) is None
            assert (964804554, 1873763) not in bot._tasks
            assert len(main_chat.buffer) == 1
            assert "[RESTART RESUME]" in main_chat.buffer[0]
            # Duplicate "Restart complete" notice suppressed because remapped key matches
            bot._app.bot.send_message.assert_not_awaited()
            assert not bot._restart_resume_path.exists()
        finally:
            await bot._stop_background()
            os.environ.pop("_CLAUDE_TG_RESTARTED", None)
            os.environ.pop("_CLAUDE_TG_RESTARTED_CHAT_ID", None)
            os.environ.pop("_CLAUDE_TG_RESTARTED_THREAD_ID", None)

        # If restart notice fails with BadRequest, _post_init must not crash
        bot2 = _make_bot(tmp_path, chat_id=964804554, allowed="")
        bot2.config.trigger_port = 0
        bot2._app.bot.get_me = AsyncMock(
            return_value=SimpleNamespace(
                id=999,
                username="test_bot",
                has_topics_enabled=True,
                allows_users_to_create_topics=True,
            )
        )
        bot2._app.bot.send_message = AsyncMock(side_effect=BadRequest("Message thread not found"))
        os.environ["_CLAUDE_TG_RESTARTED"] = "1"
        os.environ["_CLAUDE_TG_RESTARTED_CHAT_ID"] = "964804554"
        os.environ["_CLAUDE_TG_RESTARTED_THREAD_ID"] = "9999"
        app2 = bot2.build_app()
        try:
            await app2.post_init(bot2._app)
        finally:
            await bot2._stop_background()
            os.environ.pop("_CLAUDE_TG_RESTARTED", None)
            os.environ.pop("_CLAUDE_TG_RESTARTED_CHAT_ID", None)
            os.environ.pop("_CLAUDE_TG_RESTARTED_THREAD_ID", None)

        # If an earlier step in _post_init fails, restart_resume.json stays on disk
        bot3 = _make_bot(tmp_path, chat_id=964804554, allowed="")
        bot3.config.trigger_port = 0
        bot3._bg_status.cleanup_stale = AsyncMock(side_effect=RuntimeError("boom"))
        bot3._restart_resume_path.parent.mkdir(parents=True, exist_ok=True)
        bot3._restart_resume_path.write_text(
            json.dumps([
                {
                    "chat_id": 964804554,
                    "thread_id": 900000063,
                    "stream_message_id": None,
                    "ts": now,
                    "resume_attempts": 0,
                }
            ]),
            encoding="utf-8",
        )
        app3 = bot3.build_app()
        try:
            with pytest.raises(RuntimeError, match="boom"):
                await app3.post_init(bot3._app)
            assert bot3._restart_resume_path.exists()
        finally:
            await bot3._stop_background()

    @pytest.mark.asyncio
    async def test_restart_process_omits_thread_id_when_dm_topics_disabled(self, tmp_path, monkeypatch):
        bot = _make_bot(tmp_path, chat_id=964804554, allowed="")
        bot._has_topics_enabled = False
        main_chat = bot._get_chat(964804554)
        main_chat.thread_id = 1873763
        monkeypatch.setenv("_CLAUDE_TG_RESTARTED_THREAD_ID", "1873763")
        msg = SimpleNamespace(reply_text=AsyncMock())

        with patch("os.execv", MagicMock()) as mock_execv:
            await bot._restart_process(main_chat, bot._app.bot, msg)
            mock_execv.assert_called_once()

        assert "_CLAUDE_TG_RESTARTED_THREAD_ID" not in os.environ
