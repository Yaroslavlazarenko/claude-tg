"""Tests for Claude Duet-style Forum Topic Tasks."""
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from claude_tg.bot import ClaudeTelegramBot
from claude_tg.message_context import normalize_thread_id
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
        assert task_77.runner.env_overrides["CLAUDE_TG_TASK_ID"] == "77"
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
        # Only the initial "📌 Task: ..." message was sent to the topic; nothing sent directly to General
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
        assert "⏳ [Orphan task] Waiting for your answer: Need approval" in main_call["text"]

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

        # Huge reply gets truncated at 24000 chars and full text is persisted
        await bot.create_task("Big report", "Analyze everything")
        task = bot._find_task(77)
        full_text = "x" * 30000
        task.last_reply = full_text
        bot._schedule_debounce.reset_mock()
        await bot._notify_main_chat_task_done(SimpleNamespace(bot=bot._app.bot), task)
        assert len(main_chat.buffer) == 1
        assert "truncated, total 30000 chars; full report: " in main_chat.buffer[0]
        assert bot._schedule_debounce.call_args.args[1] is main_chat

    @pytest.mark.asyncio
    async def test_task_event_15k_report_not_truncated_and_no_file_created(self, tmp_path):
        bot = _make_bot(tmp_path)
        bot._schedule_debounce = AsyncMock()
        main_chat = bot._chats[-1005641124418]

        await bot.create_task("Medium report", "Summarize")
        task = bot._find_task(77)
        report_15k = "A" * 15000
        task.last_reply = report_15k
        await bot._notify_main_chat_task_done(SimpleNamespace(bot=bot._app.bot), task)

        assert len(main_chat.buffer) == 1
        assert "truncated" not in main_chat.buffer[0]
        assert report_15k in main_chat.buffer[0]
        reports_dir = tmp_path / "data" / "task_reports"
        assert not reports_dir.exists()

    @pytest.mark.asyncio
    async def test_task_event_over_24k_truncates_and_saves_full_report(self, tmp_path):
        import re

        bot = _make_bot(tmp_path)
        bot._schedule_debounce = AsyncMock()
        main_chat = bot._chats[-1005641124418]

        await bot.create_task("Long report", "Deep audit")
        task = bot._find_task(77)
        full_report = ("HEAD-" + "B" * 26000) + "-TAIL_MARKER"
        task.last_reply = full_report
        await bot._notify_main_chat_task_done(SimpleNamespace(bot=bot._app.bot), task)

        assert len(main_chat.buffer) == 1
        event = main_chat.buffer[0]
        assert f"truncated, total {len(full_report)} chars; full report: " in event
        assert "-TAIL_MARKER" not in event
        m = re.search(r"full report: ([^\]]+)\]", event)
        assert m is not None
        report_path = m.group(1)
        assert report_path.startswith(str(tmp_path / "data" / "task_reports" / "task_77_"))
        assert report_path.endswith(".md")
        assert open(report_path, encoding="utf-8").read() == full_report

    @pytest.mark.asyncio
    async def test_task_event_reserves_budget_for_last_reply(self, tmp_path):
        import re

        bot = _make_bot(tmp_path)
        await bot.create_task("Split report", "Audit")
        task = bot._find_task(77)
        huge_summary = "S" * 25000 + "-END_SUMMARY"
        huge_reply = "R" * 10000 + "-END_REPLY"
        task.last_reply = huge_reply

        event = bot._format_task_event_trigger(task, "done", huge_summary)
        assert f"truncated, total {len(huge_summary)} chars; full report: " in event
        assert f"truncated, total {len(huge_reply)} chars; full report: " in event
        assert "R" * 6000 in event
        paths = re.findall(r"full report: ([^\]]+)\]", event)
        assert len(paths) == 2
        assert open(paths[0], encoding="utf-8").read() == huge_summary
        assert open(paths[1], encoding="utf-8").read() == huge_reply

    @pytest.mark.asyncio
    async def test_task_event_prunes_old_reports_to_50(self, tmp_path):
        bot = _make_bot(tmp_path)
        reports_dir = tmp_path / "data" / "task_reports"
        reports_dir.mkdir(parents=True)
        for i in range(55):
            p = reports_dir / f"task_1_20260101_0000{i:02d}_000000000.md"
            p.write_text(f"old {i}", encoding="utf-8")
            os.utime(p, (1_700_000_000 + i, 1_700_000_000 + i))

        saved = bot._save_task_report(77, "newest report")
        assert saved is not None
        assert saved.exists()
        remaining = sorted(p.name for p in reports_dir.glob("task_*.md"))
        assert len(remaining) == 50
        assert saved.name in remaining
        assert "task_1_20260101_000000_000000000.md" not in remaining
        assert "task_1_20260101_000005_000000000.md" not in remaining
        assert "task_1_20260101_000006_000000000.md" in remaining

    @pytest.mark.asyncio
    async def test_task_event_write_error_falls_back_gracefully(self, tmp_path):
        from pathlib import Path

        bot = _make_bot(tmp_path)
        await bot.create_task("Write fail", "Check fallback")
        task = bot._find_task(77)
        task.last_reply = "Z" * 25000

        with patch.object(Path, "write_text", side_effect=OSError("disk full")):
            event = bot._format_task_event_trigger(task, "done", task.last_reply)

        assert "truncated, total 25000 chars]" in event
        assert "full report:" not in event

    def test_task_event_max_chars_env_override(self, tmp_path):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CLAUDE_TG_TASK_EVENT_MAX_CHARS", None)
            assert Config().task_event_max_chars == 24000

        with patch.dict(os.environ, {"CLAUDE_TG_TASK_EVENT_MAX_CHARS": "12345"}, clear=False):
            assert Config().task_event_max_chars == 12345

        with patch.dict(os.environ, {"CLAUDE_TG_TASK_EVENT_MAX_CHARS": "0"}, clear=False):
            assert Config().task_event_max_chars == 24000

        env = {
            "TELEGRAM_BOT_TOKEN": "123:abc",
            "TELEGRAM_CHAT_ID": "964804554",
            "TELEGRAM_ALLOWED_CHAT_IDS": "-1005641124418",
            "CLAUDE_WORK_DIR": str(tmp_path),
            "CLAUDE_TG_TASK_EVENT_MAX_CHARS": "100",
        }
        with patch.dict(os.environ, env, clear=False):
            bot = ClaudeTelegramBot(Config())
        task = bot._get_chat(-1005641124418, thread_id=77)
        task.last_reply = "Q" * 150
        event = bot._format_task_event_trigger(task, "done", task.last_reply)
        assert "truncated, total 150 chars; full report: " in event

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
            text="✏️ Type your own answer:",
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
    async def test_create_task_falls_back_to_background_on_missing_rights(self, tmp_path):
        from telegram.error import BadRequest

        bot = _make_bot(tmp_path)
        bot._schedule_debounce = AsyncMock()
        bot._app.bot.create_forum_topic = AsyncMock(
            side_effect=BadRequest("Not enough rights to manage topics")
        )
        created = await bot.create_task("No rights", "Should fall back cleanly")
        assert created["has_topic"] is False
        assert created["chat_id"] == bot.config.chat_id
        assert created["thread_id"] > 1
        assert "topic_link" not in created
        assert "Not enough rights to manage topics" in created["fallback_reason"]
        assert any("FALLBACK" in ev for ev in created["recent_events"])
        bot._app.bot.send_message.assert_not_awaited()
        bot._schedule_debounce.assert_awaited_once()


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
    async def test_private_chat_without_topics_or_supergroup_creates_background_task(self, tmp_path):
        bot = _make_bot(tmp_path, chat_id=964804554, allowed="")
        bot._schedule_debounce = AsyncMock()
        bot._app.bot.get_me = AsyncMock(
            return_value=SimpleNamespace(
                username="my_bot",
                has_topics_enabled=False,
                allows_users_to_create_topics=False,
            )
        )

        created = await bot.create_task("BG task", "Analyze repo")
        assert created["chat_id"] == 964804554
        assert created["has_topic"] is False
        assert created["thread_id"] > 1
        assert str(created["thread_id"]).isdigit()
        assert "topic_link" not in created
        assert created["fallback_reason"] == "topics_unavailable"
        bot._app.bot.create_forum_topic.assert_not_awaited()
        bot._app.bot.send_message.assert_not_awaited()
        bot._schedule_debounce.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_private_chat_topic_message_routing_uses_is_topic_message(self, tmp_path):
        from claude_tg.message_context import _extract_thread_id

        msg_topic = SimpleNamespace(chat_id=964804554, message_thread_id=42, is_topic_message=True)
        msg_reply = SimpleNamespace(chat_id=964804554, message_thread_id=10, is_topic_message=False)
        msg_general = SimpleNamespace(chat_id=964804554, message_thread_id=None, is_topic_message=False)
        assert _extract_thread_id(msg_topic, 964804554) == 42
        assert _extract_thread_id(msg_reply, 964804554) is None
        assert _extract_thread_id(msg_general, 964804554) is None


class TestCloseTaskCleanupAndContracts:
    @pytest.mark.asyncio
    async def test_close_task_cleans_buffers_timers_stream_resume_and_turn_state(self, tmp_path):
        import asyncio
        import json

        bot = _make_bot(tmp_path, chat_id=-1005641124418, allowed="")
        bot._schedule_debounce = AsyncMock()
        await bot.create_task("Active task", "Work")
        task = bot._find_task(77, chat_id=-1005641124418)
        assert task is not None

        # Simulate active turn, pending timers, buffers, and restart_resume entry
        debounce = asyncio.create_task(asyncio.sleep(60))
        inject = asyncio.create_task(asyncio.sleep(60))
        task.debounce_task = debounce
        task.inject_task = inject
        task.buffer.append("stale prompt")
        task.buffer_photos.append("/tmp/p.jpg")
        task.buffer_docs.append("/tmp/d.pdf")
        task.buffer_triggers.append("trig-1")
        task.pending_injections = 2
        task.pending_context = SimpleNamespace(bot=bot._app.bot)
        task.current_activity = "Bash(pytest)"
        task.resume_attempts = 2
        task.turn_started = 100.0
        task.turn_last_event = 110.0
        task.last_prompt = "secret long prompt"
        task.last_reply = "secret long reply"
        task.session_cost = 1.23456
        task.runner.session_id = "sid-77"
        task.runner.is_processing = True
        task.record_event("TOOL", "Bash(long output)")

        bot._upsert_restart_resume_entry(task, last_tool_summary="Bash(pytest)")
        # Also keep an unrelated entry in restart_resume.json
        main_chat = bot._get_chat(-1005641124418)
        bot._upsert_restart_resume_entry(main_chat, last_tool_summary="Read(x)")

        call_order: list[str] = []

        async def _finalize(*, footer="", cancelled=False):
            call_order.append(f"finalize:{cancelled}")

        async def _cancel():
            call_order.append("cancel")
            task.runner.is_processing = False

        task.stream = SimpleNamespace(finalize=AsyncMock(side_effect=_finalize))
        task.runner.cancel = AsyncMock(side_effect=_cancel)

        closed = await bot.close_task(77, chat_id=-1005641124418)

        assert call_order == ["finalize:True", "cancel"]
        assert task.stream is None
        assert debounce.cancelled()
        assert inject.cancelled()
        assert task.debounce_task is None
        assert task.inject_task is None
        assert task.buffer == []
        assert task.buffer_photos == []
        assert task.buffer_docs == []
        assert task.buffer_triggers == []
        assert task.pending_injections == 0
        assert task.pending_context is None
        assert task.status == "closed"
        assert task.current_activity == ""
        assert task.resume_attempts == 0
        assert task.turn_started == 0.0
        assert task.turn_last_event == 0.0

        # Only the task's entry was removed from restart_resume.json
        entries = json.loads(bot._restart_resume_path.read_text(encoding="utf-8"))
        assert len(entries) == 1
        assert entries[0]["thread_id"] is None

        # Turn state file was flushed
        turn_state = json.loads(bot._turn_state_path.read_text(encoding="utf-8"))
        assert turn_state["is_processing"] is False
        assert turn_state["turn_started"] == 0.0
        assert turn_state["last_event"] == 0.0

        # Slim default response
        assert closed == {
            "chat_id": -1005641124418,
            "thread_id": 77,
            "has_topic": True,
            "title": "Active task",
            "status": "closed",
            "topic_deleted": False,
            "session_id": "sid-77",
            "session_cost_usd": 1.2346,
            "topic_link": "https://t.me/c/5641124418/77",
        }
        assert "recent_events" not in closed
        assert "last_prompt" not in closed
        assert "last_reply" not in closed
        assert "already_closed" not in closed

    @pytest.mark.asyncio
    async def test_close_task_include_events_and_omits_link_when_deleted(self, tmp_path):
        bot = _make_bot(tmp_path, chat_id=964804554, allowed="")
        bot._bot_username = "my_bot"
        bot._schedule_debounce = AsyncMock()
        bot._app.bot.get_me = AsyncMock(
            return_value=SimpleNamespace(
                username="my_bot",
                has_topics_enabled=True,
                allows_users_to_create_topics=True,
            )
        )
        await bot.create_task("DM delete", "Work")
        task = bot._find_task(77, chat_id=964804554)
        task.last_prompt = "prompt text"
        task.last_reply = "reply text"
        task.record_event("TOOL", "Read(a.py)")

        closed_slim = await bot.close_task(77, chat_id=964804554)
        assert closed_slim["topic_deleted"] is True
        assert "topic_link" not in closed_slim
        assert "recent_events" not in closed_slim
        assert "last_prompt" not in closed_slim
        assert "last_reply" not in closed_slim

        # Second call with include_events=True returns full dict without topic_link and without re-deleting
        bot._app.bot.delete_forum_topic.reset_mock()
        bot._app.bot.edit_forum_topic.reset_mock()
        closed_full = await bot.close_task(77, chat_id=964804554, include_events=True)
        assert closed_full["already_closed"] is True
        assert closed_full["topic_deleted"] is True
        assert "topic_link" not in closed_full
        assert closed_full["last_prompt"] == "prompt text"
        assert closed_full["last_reply"] == "reply text"
        assert any("Read(a.py)" in ev for ev in closed_full["recent_events"])
        bot._app.bot.delete_forum_topic.assert_not_awaited()
        bot._app.bot.edit_forum_topic.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_close_task_idempotent_and_explicit_delete_on_closed_task(self, tmp_path):
        bot = _make_bot(tmp_path, chat_id=964804554, allowed="")
        bot._bot_username = "my_bot"
        bot._schedule_debounce = AsyncMock()
        bot._app.bot.get_me = AsyncMock(
            return_value=SimpleNamespace(
                username="my_bot",
                has_topics_enabled=True,
                allows_users_to_create_topics=True,
            )
        )
        await bot.create_task("Keep then delete")
        task = bot._find_task(77, chat_id=964804554)

        first = await bot.close_task(77, chat_id=964804554, delete=False)
        assert first["topic_deleted"] is False
        assert first["topic_link"] == "https://t.me/my_bot/77"
        assert "already_closed" not in first
        closed_events_count = sum(1 for ev in task.recent_events if "CLOSED:" in ev)
        assert closed_events_count == 1

        bot._app.bot.edit_forum_topic.reset_mock()
        bot._app.bot.close_forum_topic.reset_mock()
        bot._app.bot.delete_forum_topic.reset_mock()
        task.runner.stop = AsyncMock()

        # Repeated close without explicit delete=True is a no-op on TG API and state
        second = await bot.close_task(77, chat_id=964804554)
        assert second["already_closed"] is True
        assert second["topic_deleted"] is False
        assert second["topic_link"] == "https://t.me/my_bot/77"
        bot._app.bot.edit_forum_topic.assert_not_awaited()
        bot._app.bot.close_forum_topic.assert_not_awaited()
        bot._app.bot.delete_forum_topic.assert_not_awaited()
        task.runner.stop.assert_not_awaited()
        assert sum(1 for ev in task.recent_events if "CLOSED:" in ev) == 1

        # Explicit delete=True on already-closed non-deleted task deletes the topic
        third = await bot.close_task(77, chat_id=964804554, delete=True)
        assert third["already_closed"] is True
        assert third["topic_deleted"] is True
        assert "topic_link" not in third
        bot._app.bot.delete_forum_topic.assert_awaited_once_with(
            chat_id=964804554,
            message_thread_id=77,
        )

    @pytest.mark.asyncio
    async def test_handle_forum_topic_closed_uses_same_cleanup(self, tmp_path):
        import asyncio

        bot = _make_bot(tmp_path, chat_id=-1005641124418, allowed="")
        bot._schedule_debounce = AsyncMock()
        await bot.create_task("Manual close")
        task = bot._find_task(77, chat_id=-1005641124418)
        assert task is not None

        debounce = asyncio.create_task(asyncio.sleep(60))
        task.debounce_task = debounce
        task.buffer.append("pending")
        task.buffer_triggers.append("trig-2")
        task.pending_injections = 1
        task.resume_attempts = 1
        task.turn_started = 50.0
        task.turn_last_event = 55.0
        task.runner.is_processing = True
        bot._upsert_restart_resume_entry(task, last_tool_summary="Grep(foo)")

        order: list[str] = []

        async def _finalize(*, footer="", cancelled=False):
            order.append(f"finalize:{cancelled}")

        async def _cancel():
            order.append("cancel")
            task.runner.is_processing = False

        task.stream = SimpleNamespace(finalize=AsyncMock(side_effect=_finalize))
        task.runner.cancel = AsyncMock(side_effect=_cancel)

        upd_close = SimpleNamespace(
            effective_chat=SimpleNamespace(id=-1005641124418),
            effective_message=SimpleNamespace(message_thread_id=77, is_topic_message=True),
        )
        await bot.handle_forum_topic_closed(upd_close, SimpleNamespace())

        assert order == ["finalize:True", "cancel"]
        assert debounce.cancelled()
        assert task.buffer == []
        assert task.buffer_triggers == []
        assert task.pending_injections == 0
        assert task.resume_attempts == 0
        assert task.turn_started == 0.0
        assert task.turn_last_event == 0.0
        assert task.status == "closed"
        assert not bot._restart_resume_path.exists()

    @pytest.mark.asyncio
    async def test_close_task_prunes_old_closed_tasks(self, tmp_path):
        import json
        from claude_tg.session import _MAX_CLOSED_TASKS

        bot = _make_bot(tmp_path, chat_id=-1005641124418, allowed="")
        # Add one active task and more closed tasks than _MAX_CLOSED_TASKS
        active = bot._get_chat(-1005641124418, thread_id=100)
        active.status = "idle"
        active.last_activity = 1.0

        total_closed = _MAX_CLOSED_TASKS + 10
        for i in range(total_closed):
            tid = 200 + i
            t = bot._get_chat(-1005641124418, thread_id=tid)
            t.status = "closed"
            t.last_activity = 1000.0 + i
        bot._save_tasks_state()

        # Active task is preserved; only the most recent _MAX_CLOSED_TASKS closed tasks remain
        assert ( -1005641124418, 100 ) in bot._tasks
        closed_tids = sorted(
            tid for (_, tid), t in bot._tasks.items() if t.status == "closed"
        )
        assert len(closed_tids) == _MAX_CLOSED_TASKS
        assert closed_tids[0] == 210
        assert closed_tids[-1] == 200 + total_closed - 1

        saved = json.loads(bot._tasks_state_path.read_text(encoding="utf-8"))
        assert len(saved) == 1 + _MAX_CLOSED_TASKS

    @pytest.mark.asyncio
    async def test_http_close_endpoint_supports_include_events(self, tmp_path):
        import asyncio
        import json
        import socket

        bot = _make_bot(tmp_path, chat_id=-1005641124418, allowed="")
        bot._schedule_debounce = AsyncMock()
        await bot.create_task("HTTP close", "Run")
        task = bot._find_task(77, chat_id=-1005641124418)
        task.record_event("TOOL", "Bash(ok)")

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]

        captured = []
        real_start_server = asyncio.start_server

        async def _capture_start_server(*args, **kwargs):
            srv = await real_start_server(*args, **kwargs)
            captured.append(srv)
            return srv

        with patch("claude_tg.bot_api.asyncio.start_server", side_effect=_capture_start_server):
            await bot._start_trigger_server(port)
        server = captured[0]
        try:
            async def _post_close(body_dict: dict) -> dict:
                reader, writer = await asyncio.open_connection("127.0.0.1", port)
                raw = json.dumps(body_dict).encode("utf-8")
                req = (
                    f"POST /tasks/77/close HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{port}\r\n"
                    f"Authorization: Bearer {bot.config.api_token}\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {len(raw)}\r\n\r\n"
                ).encode("ascii") + raw
                writer.write(req)
                await writer.drain()
                resp = await reader.read()
                writer.close()
                await writer.wait_closed()
                _, body = resp.split(b"\r\n\r\n", 1)
                return json.loads(body.decode("utf-8"))

            slim = await _post_close({"chat_id": -1005641124418})
            assert slim["status"] == "closed"
            assert "recent_events" not in slim

            full = await _post_close({"chat_id": -1005641124418, "include_events": True})
            assert full["already_closed"] is True
            assert any("Bash(ok)" in ev for ev in full["recent_events"])
        finally:
            server.close()
            await server.wait_closed()


class TestHeadlessBackgroundTasks:
    def _make_dm_bot(self, tmp_path, *, has_topics: bool = False):
        bot = _make_bot(tmp_path, chat_id=964804554, allowed="")
        bot._schedule_debounce = AsyncMock()
        bot._app.bot.get_me = AsyncMock(
            return_value=SimpleNamespace(
                username="bg_bot",
                has_topics_enabled=has_topics,
                allows_users_to_create_topics=has_topics,
            )
        )
        bot._app.bot.edit_message_text = AsyncMock()
        bot._app.bot.edit_message_reply_markup = AsyncMock()
        return bot

    @pytest.mark.asyncio
    async def test_headless_full_lifecycle_env_prompt_and_roundtrip(self, tmp_path):
        import json

        bot = self._make_dm_bot(tmp_path, has_topics=False)
        main_chat = bot._get_chat(964804554)
        main_chat.runner.session_id = "main-sid-dm"

        t1 = await bot.create_task("First BG", "Check A", fork_from_main=True)
        t2 = await bot.create_task("Second BG", "Check B")

        tid1, tid2 = t1["thread_id"], t2["thread_id"]
        assert tid1 != tid2
        assert tid1 > 1 and tid2 > 1
        assert t1["has_topic"] is False
        assert t2["has_topic"] is False
        assert "topic_link" not in t1
        assert "topic_link" not in t2
        bot._app.bot.create_forum_topic.assert_not_awaited()
        bot._app.bot.send_message.assert_not_awaited()

        task1 = bot._find_task(tid1, chat_id=964804554)
        assert task1 is not None
        assert task1.has_topic is False
        assert task1.is_task is True
        assert "TELEGRAM_THREAD_ID" not in task1.runner.env_overrides
        assert task1.runner.env_overrides["CLAUDE_TG_IS_TASK"] == "1"
        assert task1.runner.env_overrides["CLAUDE_TG_TASK_ID"] == str(tid1)
        assert task1.runner.session_id == "main-sid-dm"
        assert task1.runner.fork_session is True

        opts = await task1.runner._build_options()
        assert "headless background Task" in opts.system_prompt["append"]
        assert f"task_id={tid1}" in opts.system_prompt["append"]
        assert "set_task_status" in opts.system_prompt["append"]

        # Follow-up send_to_task does not emit to main chat
        await bot.send_to_task(tid1, "Also check C")
        assert "Also check C" in task1.buffer
        bot._app.bot.send_message.assert_not_awaited()

        # list_tasks_data and cmd_tasks clearly mark background tasks
        listed = bot.list_tasks_data(include_closed=False)
        assert len(listed) == 2
        assert all(item["has_topic"] is False for item in listed)
        assert all("topic_link" not in item for item in listed)

        upd = SimpleNamespace(
            effective_chat=SimpleNamespace(id=964804554),
            effective_message=SimpleNamespace(message_thread_id=None, is_topic_message=False),
            message=SimpleNamespace(reply_text=AsyncMock()),
        )
        await bot.cmd_tasks(upd, SimpleNamespace())
        rendered = upd.message.reply_text.call_args.args[0]
        assert f"[bg #{tid1}] First BG" in rendered
        assert f"[bg #{tid2}] Second BG" in rendered

        # tasks.json round-trip preserves has_topic=False and fallback_reason
        bot2 = self._make_dm_bot(tmp_path, has_topics=False)
        restored = bot2._find_task(tid1, chat_id=964804554)
        assert restored is not None
        assert restored.has_topic is False
        assert restored.fallback_reason == "topics_unavailable"
        assert "TELEGRAM_THREAD_ID" not in restored.runner.env_overrides
        assert restored.runner.env_overrides["CLAUDE_TG_TASK_ID"] == str(tid1)

        # Legacy tasks.json entry without has_topic defaults to True
        raw_tasks = json.loads(bot._tasks_state_path.read_text(encoding="utf-8"))
        raw_tasks.append(
            {
                "chat_id": 964804554,
                "thread_id": 55,
                "title": "Legacy topic",
                "status": "idle",
                "last_activity": 1.0,
            }
        )
        bot._tasks_state_path.write_text(json.dumps(raw_tasks), encoding="utf-8")
        bot3 = self._make_dm_bot(tmp_path, has_topics=True)
        legacy = bot3._find_task(55, chat_id=964804554)
        assert legacy is not None
        assert legacy.has_topic is True
        assert legacy.runner.env_overrides["TELEGRAM_THREAD_ID"] == "55"

        # Close headless task: slim, no topic_link, no TG topic API calls (even with delete=True)
        task1.runner.stop = AsyncMock()
        closed = await bot.close_task(tid1, chat_id=964804554, delete=True)
        assert closed["status"] == "closed"
        assert closed["has_topic"] is False
        assert closed["topic_deleted"] is False
        assert "topic_link" not in closed
        assert "recent_events" not in closed
        task1.runner.stop.assert_awaited_once()
        bot._app.bot.delete_forum_topic.assert_not_awaited()
        bot._app.bot.close_forum_topic.assert_not_awaited()
        bot._app.bot.edit_forum_topic.assert_not_awaited()

        closed_full = await bot.close_task(tid1, chat_id=964804554, include_events=True)
        assert closed_full["already_closed"] is True
        assert closed_full["has_topic"] is False
        assert closed_full["topic_deleted"] is False
        assert "topic_link" not in closed_full
        assert "recent_events" in closed_full

    @pytest.mark.asyncio
    async def test_headless_fallback_on_forbidden_from_supergroup_without_manage_topics(self, tmp_path):
        from telegram.error import Forbidden

        bot = _make_bot(tmp_path, chat_id=964804554, allowed="-1005641124418")
        bot._schedule_debounce = AsyncMock()
        bot._app.bot.get_me = AsyncMock(
            return_value=SimpleNamespace(username="bg_bot", has_topics_enabled=False)
        )
        bot._app.bot.create_forum_topic = AsyncMock(
            side_effect=Forbidden("Forbidden: bot lacks can_manage_topics")
        )

        created = await bot.create_task("Group fallback", "Run audit", chat_id=-1005641124418)
        assert created["has_topic"] is False
        assert created["chat_id"] == -1005641124418
        assert created["thread_id"] > 1
        assert "topic_link" not in created
        assert "can_manage_topics" in created["fallback_reason"]
        bot._app.bot.send_message.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_headless_process_buffer_is_silent_updates_state_and_wakes_main(self, tmp_path):
        from claude_tg.turn_streams import _HeadlessStream
        from claude_tg.runner import EventType, RunnerEvent

        bot = self._make_dm_bot(tmp_path, has_topics=False)
        created = await bot.create_task("Silent worker", "Inspect files")
        tid = created["thread_id"]
        task = bot._find_task(tid, chat_id=964804554)
        main_chat = bot._get_chat(964804554)
        assert task is not None

        async def _fake_run(prompt):
            yield RunnerEvent(
                type=EventType.TOOL_USE,
                tool_name="Agent",
                tool_input={"description": "scan repo", "subagent_type": "Explore"},
                tool_id="ag1",
            )
            yield RunnerEvent(
                type=EventType.TOOL_RESULT,
                tool_id="ag1",
                text="found 3 files",
            )
            yield RunnerEvent(
                type=EventType.TOOL_USE,
                tool_name="Bash",
                tool_input={"command": "pytest -q"},
                tool_id="t1",
            )
            yield RunnerEvent(
                type=EventType.TOOL_RESULT,
                tool_id="t1",
                text="10 passed",
            )
            yield RunnerEvent(type=EventType.TEXT_DELTA, text="All checks ")
            yield RunnerEvent(type=EventType.TEXT_DELTA, text="passed!")
            yield RunnerEvent(
                type=EventType.RESULT,
                text="All checks passed!",
                cost_usd=0.042,
                duration_ms=2500,
                num_turns=2,
            )

        task.runner.run = _fake_run
        task.runner.has_pending_events = lambda: False
        ctx = SimpleNamespace(bot=bot._app.bot)

        with patch("claude_tg.bot_turns.SubagentStreamer") as mock_subagent_cls, \
             patch("claude_tg.bot_turns.TelegramStream") as mock_tg_stream_cls:
            await bot._process_buffer(ctx, task)

        # No Telegram messages, no TelegramStream, no SubagentStreamer spawned
        bot._app.bot.send_message.assert_not_awaited()
        mock_tg_stream_cls.assert_not_called()
        mock_subagent_cls.assert_not_called()
        assert isinstance(bot._new_stream(ctx, chat_id=964804554, thread_id=tid), _HeadlessStream)

        # Task state updated normally
        assert task.status == "done"
        assert task.last_reply == "All checks passed!"
        assert task.session_cost == pytest.approx(0.042)
        assert task.current_activity == ""
        assert any("SUBAGENT" in ev for ev in task.recent_events)
        assert any("Bash" in ev for ev in task.recent_events)
        assert any("DONE" in ev for ev in task.recent_events)

        # Main chat awakened with background task event and no topic link
        assert len(main_chat.buffer) == 1
        trig = main_chat.buffer[0]
        assert f'[TASK EVENT] Task #{tid} "Silent worker" (background) status=done' in trig
        assert "All checks passed!" in trig
        assert "https://t.me/" not in trig
        assert bot._schedule_debounce.call_args.args[1] is main_chat

    @pytest.mark.asyncio
    async def test_headless_process_buffer_error_does_not_spam_main_chat(self, tmp_path):
        bot = self._make_dm_bot(tmp_path, has_topics=False)
        created = await bot.create_task("Crashing worker", "Boom")
        task = bot._find_task(created["thread_id"], chat_id=964804554)
        assert task is not None

        async def _boom(prompt):
            raise RuntimeError("boom failure")
            yield  # pragma: no cover

        task.runner.run = _boom
        task.runner.has_pending_events = lambda: False
        await bot._process_buffer(SimpleNamespace(bot=bot._app.bot), task)

        bot._app.bot.send_message.assert_not_awaited()
        assert any("boom failure" in ev for ev in task.recent_events)

    @pytest.mark.asyncio
    async def test_headless_restart_resume_skips_tg_edit_and_resumes(self, tmp_path):
        import json

        bot = self._make_dm_bot(tmp_path, has_topics=False)
        created = await bot.create_task("Resumable BG", "Long job")
        tid = created["thread_id"]
        task = bot._find_task(tid, chat_id=964804554)
        assert task is not None
        task.runner.session_id = "bg-sid-1"
        task.runner.is_processing = True
        task.stream = bot._new_stream(SimpleNamespace(bot=bot._app.bot), chat_id=964804554, thread_id=tid)

        saved = await bot._save_and_mark_restarting_sessions(bot=bot._app.bot, edit_messages=True)
        assert len(saved) == 1
        assert saved[0]["thread_id"] == tid
        assert saved[0]["stream_message_id"] is None
        bot._app.bot.edit_message_text.assert_not_awaited()
        bot._app.bot.edit_message_reply_markup.assert_not_awaited()

        # New bot instance restores headless task and schedules auto-resume without editing any TG message
        bot2 = self._make_dm_bot(tmp_path, has_topics=False)
        restored = bot2._find_task(tid, chat_id=964804554)
        assert restored is not None
        assert restored.has_topic is False
        restored.runner.session_id = "bg-sid-1"
        with patch("claude_tg.bot_restart._RESTART_RESUME_DELAY_SECONDS", 0):
            resumed_keys = await bot2._handle_restart_resume_on_init(SimpleNamespace(bot=bot2._app.bot))
            assert (964804554, tid) in resumed_keys
            await bot2._restart_resume_task
        assert any("[RESTART RESUME]" in msg for msg in restored.buffer)
        bot2._app.bot.edit_message_text.assert_not_awaited()
        bot2._app.bot.edit_message_reply_markup.assert_not_awaited()


class TestDeferredTaskDone:
    """Prevent premature [TASK EVENT] status=done when background agents are active."""

    @pytest.mark.asyncio
    async def test_background_subagents_defer_done_until_final_orphan_turn(self, tmp_path):
        from claude_tg.runner import EventType, RunnerEvent

        bot = _make_bot(tmp_path)
        bot._schedule_debounce = AsyncMock()
        await bot.create_task("Investigate app", "Run parallel research")
        task = bot._find_task(77)
        main_chat = bot._chats[-1005641124418]
        assert task is not None
        ctx = SimpleNamespace(bot=bot._app.bot)

        # Turn 1: launches 2 background agents and outputs interim waiting message
        task.runner._mark_bg_task_started("a1", "call_1")
        task.runner._mark_bg_task_started("a2", "call_2")

        async def _turn1(prompt):
            yield RunnerEvent(
                type=EventType.TEXT_DELTA,
                text="Started two parallel investigations. Waiting for both agents.",
            )
            yield RunnerEvent(
                type=EventType.RESULT,
                text="Started two parallel investigations. Waiting for both agents.",
                duration_ms=2000,
                num_turns=1,
                active_bg_tasks=2,
            )

        task.runner.run = _turn1
        task.runner.has_pending_events = lambda: False

        with patch("claude_tg.bot_turns.TelegramStream") as mock_stream_cls, \
             patch("claude_tg.bot_turns.SubagentStreamer") as mock_subagent_cls:
            mock_subagent_cls.return_value = SimpleNamespace(
                start=AsyncMock(),
                finish=AsyncMock(),
                finish_all=AsyncMock(),
                tracks=lambda _: False,
            )
            fake_stream = SimpleNamespace(
                bot=bot._app.bot,
                chat_id=task.chat_id,
                message_thread_id=task.thread_id,
                is_headless=False,
                start=AsyncMock(),
                push_text=AsyncMock(),
                push_tool_call=AsyncMock(),
                push_tool_result=AsyncMock(),
                start_new_message=AsyncMock(),
                finalize=AsyncMock(),
            )
            mock_stream_cls.return_value = fake_stream
            await bot._process_buffer(ctx, task)

        # Must NOT transition to done or wake main chat prematurely
        assert task.status == "working"
        assert task.deferred_task_done is True
        assert task.to_status_dict()["status"] == "working"
        assert main_chat.buffer == []
        assert task.runner.is_processing is False

        # Orphan Turn 2: a1 finished, a2 still running -> still working, no done event
        task.runner._mark_bg_task_finished("a1", "call_1", "completed")

        async def _orphan_turn2():
            yield RunnerEvent(type=EventType.TEXT_DELTA, text="First agent finished, waiting for the second.")
            yield RunnerEvent(
                type=EventType.RESULT,
                text="First agent finished, waiting for the second.",
                duration_ms=1000,
                num_turns=1,
                active_bg_tasks=1,
            )

        await bot._stream_turn(_orphan_turn2(), fake_stream, chat=task)
        await bot._finalize_task_status_after_turn(ctx, task, got_result=True, from_orphan=True)
        assert task.status == "working"
        assert task.deferred_task_done is True
        assert main_chat.buffer == []

        # Orphan Turn 3: a2 finished, final report -> transitions to done & notifies ONCE
        task.runner._mark_bg_task_finished("a2", "call_2", "completed")

        async def _orphan_turn3():
            yield RunnerEvent(type=EventType.TEXT_DELTA, text="Final report: bug found and fixed.")
            yield RunnerEvent(
                type=EventType.RESULT,
                text="Final report: bug found and fixed.",
                duration_ms=3000,
                num_turns=2,
                active_bg_tasks=0,
            )

        await bot._stream_turn(_orphan_turn3(), fake_stream, chat=task)
        await bot._finalize_task_status_after_turn(ctx, task, got_result=True, from_orphan=True)
        assert task.status == "done"
        assert task.deferred_task_done is False
        assert len(main_chat.buffer) == 1
        assert "status=done" in main_chat.buffer[0]
        assert "Final report: bug found and fixed." in main_chat.buffer[0]
        assert "Waiting for both agents" not in main_chat.buffer[0]

        # Re-running finalize on already-done orphan turn must NOT duplicate notification
        await bot._finalize_task_status_after_turn(ctx, task, got_result=True, from_orphan=True)
        assert len(main_chat.buffer) == 1

    @pytest.mark.asyncio
    async def test_race_snapshot_defers_done_even_if_bg_cleared_before_finally(self, tmp_path):
        from claude_tg.runner import EventType, RunnerEvent

        bot = _make_bot(tmp_path)
        bot._schedule_debounce = AsyncMock()
        await bot.create_task("Race test", "Check race")
        task = bot._find_task(77)
        main_chat = bot._chats[-1005641124418]
        assert task is not None
        ctx = SimpleNamespace(bot=bot._app.bot)

        async def _turn_with_snapshot(prompt):
            yield RunnerEvent(type=EventType.TEXT_DELTA, text="Waiting for agent...")
            # Simulate task_notification clearing _active_bg_tasks AFTER RESULT was snapshotted
            yield RunnerEvent(
                type=EventType.RESULT,
                text="Waiting for agent...",
                duration_ms=500,
                num_turns=1,
                active_bg_tasks=1,
            )

        task.runner.run = _turn_with_snapshot
        task.runner.has_pending_events = lambda: False

        with patch("claude_tg.bot_turns.TelegramStream") as mock_stream_cls, \
             patch("claude_tg.bot_turns.SubagentStreamer") as mock_subagent_cls:
            mock_subagent_cls.return_value = SimpleNamespace(
                start=AsyncMock(),
                finish=AsyncMock(),
                finish_all=AsyncMock(),
                tracks=lambda _: False,
            )
            mock_stream_cls.return_value = SimpleNamespace(
                bot=bot._app.bot,
                chat_id=task.chat_id,
                message_thread_id=task.thread_id,
                is_headless=False,
                start=AsyncMock(),
                push_text=AsyncMock(),
                push_tool_call=AsyncMock(),
                push_tool_result=AsyncMock(),
                start_new_message=AsyncMock(),
                finalize=AsyncMock(),
            )
            await bot._process_buffer(ctx, task)

        assert task.status == "working"
        assert task.deferred_task_done is True
        assert main_chat.buffer == []

        # If no orphan turn ever follows, grace timeout safely finalizes done
        task.deferred_done_since = 1.0
        with patch("claude_tg.bot_turns.time.monotonic", return_value=100.0):
            await bot._maybe_finalize_deferred_task_done(task)
        assert task.status == "done"
        assert task.deferred_task_done is False
        assert len(main_chat.buffer) == 1

    @pytest.mark.asyncio
    async def test_deferred_done_for_pending_events_and_buffer(self, tmp_path):
        bot = _make_bot(tmp_path)
        bot._schedule_debounce = AsyncMock()
        await bot.create_task("Pending test", "Check queue")
        task = bot._find_task(77)
        main_chat = bot._chats[-1005641124418]
        assert task is not None
        ctx = SimpleNamespace(bot=bot._app.bot)

        task.status = "working"
        task.last_reply = "Interim"
        task.runner.has_pending_events = lambda: True
        await bot._finalize_task_status_after_turn(ctx, task, got_result=True, from_orphan=False)
        assert task.status == "working"
        assert task.deferred_task_done is True
        assert main_chat.buffer == []

        task.runner.has_pending_events = lambda: False
        task.pending_injections = 1
        await bot._finalize_task_status_after_turn(ctx, task, got_result=True, from_orphan=False)
        assert task.status == "working"
        assert main_chat.buffer == []

        task.pending_injections = 0
        task.buffer.append("follow-up")
        await bot._finalize_task_status_after_turn(ctx, task, got_result=True, from_orphan=False)
        assert task.status == "working"
        assert main_chat.buffer == []

    @pytest.mark.asyncio
    async def test_deferred_done_cleanup_on_close_and_dead_process(self, tmp_path):
        bot = _make_bot(tmp_path)
        bot._schedule_debounce = AsyncMock()
        await bot.create_task("Cleanup test", "Work")
        task = bot._find_task(77)
        main_chat = bot._chats[-1005641124418]
        assert task is not None

        # Dead process cleanup
        task.status = "working"
        task.deferred_task_done = True
        task.deferred_done_since = 10.0
        task.last_result_bg_tasks = 2
        task.runner._mark_bg_task_started("a1", "call_1")
        await bot._maybe_clear_dead_deferred_task(task)
        assert task.status == "idle"
        assert task.deferred_task_done is False
        assert task.last_result_bg_tasks == 0
        assert not task.runner.has_active_background_tasks()
        assert main_chat.buffer == []

        # close_task cleanup
        task.status = "working"
        task.deferred_task_done = True
        task.last_result_bg_tasks = 1
        task.runner._mark_bg_task_started("a2", "call_2")
        await bot.close_task(77)
        assert task.status == "closed"
        assert task.deferred_task_done is False
        assert task.last_result_bg_tasks == 0
        assert not task.runner.has_active_background_tasks()
        assert main_chat.buffer == []



