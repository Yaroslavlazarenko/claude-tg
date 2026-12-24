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
            delete_forum_topic=AsyncMock(return_value=True),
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


class TestConfigAndOutOfBoxFixes:
    def test_trigger_port_default_and_disable(self):
        with patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "t", "TELEGRAM_CHAT_ID": "1"}, clear=True):
            assert Config().trigger_port == 9357
        with patch.dict(
            os.environ,
            {"TELEGRAM_BOT_TOKEN": "t", "TELEGRAM_CHAT_ID": "1", "CLAUDE_TG_TRIGGER_PORT": "0"},
            clear=True,
        ):
            assert Config().trigger_port == 0
        with patch.dict(
            os.environ,
            {"TELEGRAM_BOT_TOKEN": "t", "TELEGRAM_CHAT_ID": "1", "CLAUDE_TG_TRIGGER_PORT": "9999"},
            clear=True,
        ):
            assert Config().trigger_port == 9999

    @pytest.mark.asyncio
    async def test_askq_other_callback_uses_thread_id(self, tmp_path):
        bot = _make_bot(tmp_path)
        qid = "deadbeef"
        qfile = bot._asking_queue_dir / f"{qid}.json"
        qfile.write_text('{"id":"deadbeef","question":"Choose","options":["A"],"multi_select":false,"status":"pending"}')

        query = SimpleNamespace(
            data=f"askq:{qid}:other",
            from_user=SimpleNamespace(id=964804554),
            message=SimpleNamespace(chat_id=-1005641124418, message_thread_id=77, is_topic_message=True),
            answer=AsyncMock(),
            edit_message_reply_markup=AsyncMock(),
        )
        update = SimpleNamespace(callback_query=query)
        ctx = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock()))

        await bot._handle_asking_callback(update, ctx)
        task = bot._find_task(77, chat_id=-1005641124418)
        assert task is not None
        assert task.waiting_text_for_askq == qid
        ctx.bot.send_message.assert_awaited_once_with(
            chat_id=-1005641124418,
            text="✏️ Напиши свой вариант:",
            message_thread_id=77,
        )

    @pytest.mark.asyncio
    async def test_cmd_restart_stops_all_sessions_and_saves_thread_id(self, tmp_path):
        bot = _make_bot(tmp_path)
        main = bot._get_chat(-1005641124418)
        task = bot._get_chat(-1005641124418, thread_id=77)
        main.runner.is_processing = True
        main.runner.cancel = AsyncMock()
        task.runner.is_processing = True
        task.runner.cancel = AsyncMock()

        update = SimpleNamespace(
            effective_chat=SimpleNamespace(id=-1005641124418),
            effective_message=SimpleNamespace(message_thread_id=77, is_topic_message=True),
            message=SimpleNamespace(reply_text=AsyncMock(), message_thread_id=77, is_topic_message=True),
        )
        with patch("os.execv") as mock_execv:
            await bot.cmd_restart(update, SimpleNamespace())

        main.runner.cancel.assert_awaited_once()
        task.runner.cancel.assert_awaited_once()
        assert os.environ.get("_CLAUDE_TG_RESTARTED_CHAT_ID") == "-1005641124418"
        assert os.environ.get("_CLAUDE_TG_RESTARTED_THREAD_ID") == "77"
        mock_execv.assert_called_once()
        os.environ.pop("_CLAUDE_TG_RESTARTED", None)
        os.environ.pop("_CLAUDE_TG_RESTARTED_CHAT_ID", None)
        os.environ.pop("_CLAUDE_TG_RESTARTED_THREAD_ID", None)

    @pytest.mark.asyncio
    async def test_task_build_options_includes_subagent_hint(self, tmp_path):
        bot = _make_bot(tmp_path)
        task_chat = bot._get_chat(-1005641124418, thread_id=77)
        options = await task_chat.runner._build_options()

        append = options.system_prompt["append"]
        assert "Telegram Forum Topic Task (thread_id=77)" in append
        assert "subagents" in append
        assert "`Agent`" in append
        assert "`Explore`" in append
        assert "set_task_status" in append

    def test_subagent_project_dir_is_dynamic(self):
        from pathlib import Path
        from claude_tg.subagent_stream import _project_dir

        p = _project_dir("/tmp/my-project")
        assert p == str(Path.home() / ".claude" / "projects" / "-tmp-my-project")
        assert "/root/" not in p

    @pytest.mark.asyncio
    async def test_forum_topic_closed_reopened_and_reply_reopens(self, tmp_path):
        bot = _make_bot(tmp_path)
        bot._schedule_debounce = AsyncMock()
        await bot.create_task("Topic lifecycle", "Initial prompt")
        task = bot._find_task(77, chat_id=-1005641124418)
        assert task is not None
        task.runner.stop = AsyncMock()

        upd_close = SimpleNamespace(
            effective_chat=SimpleNamespace(id=-1005641124418),
            effective_message=SimpleNamespace(message_thread_id=77, is_topic_message=True),
        )
        await bot.handle_forum_topic_closed(upd_close, SimpleNamespace())
        assert task.status == "closed"

        # User manually reopens in Telegram
        await bot.handle_forum_topic_reopened(upd_close, SimpleNamespace())
        assert task.status == "idle"

        # Close again, then user posts text in the closed topic -> reopens as working
        await bot.handle_forum_topic_closed(upd_close, SimpleNamespace())
        assert task.status == "closed"
        upd_msg = SimpleNamespace(
            effective_chat=SimpleNamespace(id=-1005641124418),
            effective_message=SimpleNamespace(message_thread_id=77, is_topic_message=True),
            message=SimpleNamespace(
                text="Continue please",
                forward_origin=None,
                forward_from=None,
                forward_from_chat=None,
                forward_sender_name=None,
                reply_text=AsyncMock(),
            ),
        )
        await bot.handle_text(upd_msg, SimpleNamespace())
        assert task.status == "working"

    @pytest.mark.asyncio
    async def test_create_task_permission_error_on_missing_rights(self, tmp_path):
        from telegram.error import BadRequest

        bot = _make_bot(tmp_path)
        bot._app.bot.create_forum_topic = AsyncMock(
            side_effect=BadRequest("Not enough rights to manage topics")
        )
        with pytest.raises(PermissionError, match="can_manage_topics"):
            await bot.create_task("No rights", "Should fail cleanly")


class TestForkFromMain:
    @pytest.mark.asyncio
    async def test_fork_from_main_sets_resume_and_fork_session(self, tmp_path):
        import json

        bot = _make_bot(tmp_path)
        bot._schedule_debounce = AsyncMock()
        main_chat = bot._get_chat(-1005641124418)
        main_chat.runner.session_id = "main-sid-123"

        await bot.create_task("Forked task", "Continue discussion", fork_from_main=True)
        task = bot._find_task(77, chat_id=-1005641124418)
        assert task is not None
        assert task.runner.session_id == "main-sid-123"
        assert task.runner.fork_session is True
        # Parent session_id must not be persisted to task's session file or tasks.json
        assert task.runner.session_state_path is not None
        assert not task.runner.session_state_path.exists()
        saved_tasks = json.loads(bot._tasks_state_path.read_text(encoding="utf-8"))
        assert "session_id" not in saved_tasks[0]

        options = await task.runner._build_options()
        assert options.resume == "main-sid-123"
        assert options.fork_session is True

    @pytest.mark.asyncio
    async def test_create_task_default_does_not_fork(self, tmp_path):
        bot = _make_bot(tmp_path)
        bot._schedule_debounce = AsyncMock()
        main_chat = bot._get_chat(-1005641124418)
        main_chat.runner.session_id = "main-sid-123"

        await bot.create_task("Independent task", "Fresh start")
        task = bot._find_task(77, chat_id=-1005641124418)
        assert task is not None
        assert task.runner.session_id is None
        assert task.runner.fork_session is False

        options = await task.runner._build_options()
        assert options.resume is None
        assert options.fork_session is False

    @pytest.mark.asyncio
    async def test_fork_resets_flag_and_persists_new_session_id(self, tmp_path):
        import json
        from claude_agent_sdk import SystemMessage

        bot = _make_bot(tmp_path)
        bot._schedule_debounce = AsyncMock()
        main_chat = bot._get_chat(-1005641124418)
        main_chat.runner.session_id = "main-sid-123"

        await bot.create_task("Forked task", "Continue discussion", fork_from_main=True)
        task = bot._find_task(77, chat_id=-1005641124418)
        assert task is not None

        async def _fake_messages():
            yield SystemMessage(subtype="init", data={"session_id": "fork-sid-456"})

        task.runner._client = SimpleNamespace(receive_messages=_fake_messages)
        task.runner._connected = True
        await task.runner._message_reader()

        assert task.runner.session_id == "fork-sid-456"
        assert task.runner.fork_session is False
        assert task.runner.session_state_path.exists()
        saved = json.loads(task.runner.session_state_path.read_text(encoding="utf-8"))
        assert saved["session_id"] == "fork-sid-456"

        options_after = await task.runner._build_options()
        assert options_after.resume == "fork-sid-456"
        assert options_after.fork_session is False

    @pytest.mark.asyncio
    async def test_fork_from_main_without_main_session_starts_clean(self, tmp_path):
        bot = _make_bot(tmp_path)
        bot._schedule_debounce = AsyncMock()
        main_chat = bot._get_chat(-1005641124418)
        assert main_chat.runner.session_id is None

        await bot.create_task("Forked empty", "Start clean", fork_from_main=True)
        task = bot._find_task(77, chat_id=-1005641124418)
        assert task is not None
        assert task.runner.session_id is None
        assert task.runner.fork_session is False

        options = await task.runner._build_options()
        assert options.resume is None
        assert options.fork_session is False


class TestPrivateChatTopics:
    @pytest.mark.asyncio
    async def test_create_and_close_task_in_private_chat_with_topics_enabled(self, tmp_path):
        bot = _make_bot(tmp_path, chat_id=964804554, allowed="")
        bot._schedule_debounce = AsyncMock()
        bot._app.bot.get_me = AsyncMock(
            return_value=SimpleNamespace(
                username="aleii_claude_tg_bot",
                has_topics_enabled=True,
                allows_users_to_create_topics=True,
            )
        )

        created = await bot.create_task("Private task", "Check logs")
        assert created["chat_id"] == 964804554
        assert created["thread_id"] == 77
        assert created["topic_link"] == "https://t.me/aleii_claude_tg_bot/77"
        bot._app.bot.create_forum_topic.assert_awaited_once_with(
            chat_id=964804554, name="Private task"
        )
        bot._app.bot.send_message.assert_awaited_once()
        assert bot._app.bot.send_message.call_args.kwargs["chat_id"] == 964804554
        assert bot._app.bot.send_message.call_args.kwargs["message_thread_id"] == 77

        closed = await bot.close_task(77, chat_id=964804554)
        assert closed["status"] == "closed"
        assert closed["topic_deleted"] is True
        bot._app.bot.delete_forum_topic.assert_awaited_once_with(
            chat_id=964804554,
            message_thread_id=77,
        )
        bot._app.bot.close_forum_topic.assert_not_awaited()
        bot._app.bot.edit_forum_topic.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_close_task_private_chat_keep_or_fallback_on_delete_error(self, tmp_path):
        bot = _make_bot(tmp_path, chat_id=964804554, allowed="")
        bot._schedule_debounce = AsyncMock()
        bot._app.bot.get_me = AsyncMock(
            return_value=SimpleNamespace(
                username="aleii_claude_tg_bot",
                has_topics_enabled=True,
                allows_users_to_create_topics=False,
            )
        )

        # delete=False keeps the topic and adds closed prefix
        await bot.create_task("Keep me")
        closed_keep = await bot.close_task(77, chat_id=964804554, delete=False)
        assert closed_keep["topic_deleted"] is False
        bot._app.bot.delete_forum_topic.assert_not_awaited()
        bot._app.bot.edit_forum_topic.assert_awaited_once_with(
            chat_id=964804554,
            message_thread_id=77,
            name="🗄 Keep me",
        )

        # Delete failure falls back to rename with 🗄
        bot._app.bot.create_forum_topic = AsyncMock(return_value=SimpleNamespace(message_thread_id=78))
        bot._app.bot.delete_forum_topic = AsyncMock(side_effect=RuntimeError("boom"))
        bot._app.bot.edit_forum_topic.reset_mock()
        await bot.create_task("Fallback close")
        closed_fb = await bot.close_task(78, chat_id=964804554)
        assert closed_fb["status"] == "closed"
        assert closed_fb["topic_deleted"] is False
        bot._app.bot.edit_forum_topic.assert_awaited_once_with(
            chat_id=964804554,
            message_thread_id=78,
            name="🗄 Fallback close",
        )

    @pytest.mark.asyncio
    async def test_close_task_supergroup_explicit_delete(self, tmp_path):
        bot = _make_bot(tmp_path, chat_id=-1005641124418, allowed="")
        bot._schedule_debounce = AsyncMock()
        await bot.create_task("Group task")
        closed = await bot.close_task(77, chat_id=-1005641124418, delete=True)
        assert closed["topic_deleted"] is True
        bot._app.bot.delete_forum_topic.assert_awaited_once_with(
            chat_id=-1005641124418,
            message_thread_id=77,
        )
        bot._app.bot.close_forum_topic.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_private_chat_topics_preferred_when_enabled_even_with_supergroup(self, tmp_path):
        bot = _make_bot(tmp_path, chat_id=964804554, allowed="-1005641124418")
        bot._schedule_debounce = AsyncMock()
        bot._app.bot.get_me = AsyncMock(
            return_value=SimpleNamespace(
                username="my_bot",
                has_topics_enabled=True,
                allows_users_to_create_topics=False,
            )
        )

        created = await bot.create_task("DM topic")
        assert created["chat_id"] == 964804554
        assert created["topic_link"] == "https://t.me/my_bot/77"

        # Explicit supergroup chat_id still targets the supergroup
        await bot.create_task("Group topic", chat_id=-1005641124418)
        assert bot._app.bot.create_forum_topic.call_args_list[-1].kwargs["chat_id"] == -1005641124418

    @pytest.mark.asyncio
    async def test_private_chat_falls_back_to_supergroup_when_topics_disabled(self, tmp_path):
        bot = _make_bot(tmp_path, chat_id=964804554, allowed="-1005641124418")
        bot._schedule_debounce = AsyncMock()
        bot._app.bot.get_me = AsyncMock(
            return_value=SimpleNamespace(
                username="my_bot",
                has_topics_enabled=False,
                allows_users_to_create_topics=False,
            )
        )

        created = await bot.create_task("Fallback task", chat_id=964804554)
        assert created["chat_id"] == -1005641124418
        assert created["topic_link"] == "https://t.me/c/5641124418/77"

    @pytest.mark.asyncio
    async def test_private_chat_without_topics_or_supergroup_raises_helpful_error(self, tmp_path):
        bot = _make_bot(tmp_path, chat_id=964804554, allowed="")
        bot._app.bot.get_me = AsyncMock(
            return_value=SimpleNamespace(
                username="my_bot",
                has_topics_enabled=False,
                allows_users_to_create_topics=False,
            )
        )

        with pytest.raises(PermissionError, match="BotFather"):
            await bot.create_task("Cannot create")

    @pytest.mark.asyncio
    async def test_private_chat_topic_message_routing_uses_is_topic_message(self, tmp_path):
        from claude_tg.bot import _extract_thread_id

        msg_topic = SimpleNamespace(chat_id=964804554, message_thread_id=42, is_topic_message=True)
        msg_reply = SimpleNamespace(chat_id=964804554, message_thread_id=10, is_topic_message=False)
        msg_general = SimpleNamespace(chat_id=964804554, message_thread_id=None, is_topic_message=False)
        assert _extract_thread_id(msg_topic, 964804554) == 42
        assert _extract_thread_id(msg_reply, 964804554) is None
        assert _extract_thread_id(msg_general, 964804554) is None


