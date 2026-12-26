"""Tests for dedicated main forum topic in private chats with topics enabled."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram.error import BadRequest

from claude_tg.bot import ClaudeTelegramBot
from claude_tg.config import Config
from claude_tg.session import MAIN_TOPIC_NAME
from claude_tg.stream import TelegramStream


def _make_config(tmp_path, chat_id: int = 123456, allowed: str = "") -> Config:
    cfg = Config.__new__(Config)
    cfg.bot_token = "123:test-token"
    cfg.chat_id = chat_id
    cfg.allowed_chat_ids = {chat_id} | ({int(x) for x in allowed.split(",") if x.strip()} if allowed else set())
    cfg.work_dir = str(tmp_path)
    cfg.repo_dir = None
    cfg.verbose = False
    cfg.model = None
    cfg.max_budget = None
    cfg.session_timeout = 86400
    cfg.update_interval = 0.01
    cfg.groq_api_key = None
    cfg.trigger_port = 0
    cfg.claude_update_interval = 0
    cfg.claude_update_notify = True
    cfg.idle_reap_seconds = 1800
    cfg.tool_mode = "compact"
    cfg.task_event_max_chars = 24000
    cfg.auto_task_seconds = 0.0
    return cfg


def _make_bot(tmp_path, chat_id: int = 123456, allowed: str = "") -> ClaudeTelegramBot:
    bot = ClaudeTelegramBot(_make_config(tmp_path, chat_id=chat_id, allowed=allowed))
    tg_bot = MagicMock()
    tg_bot.get_me = AsyncMock(
        return_value=SimpleNamespace(
            id=999,
            username="test_claude_bot",
            has_topics_enabled=True,
            allows_users_to_create_topics=True,
        )
    )
    tg_bot.create_forum_topic = AsyncMock(return_value=SimpleNamespace(message_thread_id=42))
    tg_bot.send_message = AsyncMock(return_value=SimpleNamespace(message_id=100))
    tg_bot.edit_forum_topic = AsyncMock(return_value=True)
    tg_bot.delete_forum_topic = AsyncMock(return_value=True)
    tg_bot.close_forum_topic = AsyncMock(return_value=True)
    tg_bot.do_api_request = AsyncMock(return_value=True)
    bot._app = SimpleNamespace(bot=tg_bot)
    bot._has_topics_enabled = True
    return bot


def _make_update(chat_id: int, text: str = "hello", thread_id: int | None = None, is_topic: bool = False):
    msg = MagicMock()
    msg.text = text
    msg.message_thread_id = thread_id
    msg.is_topic_message = is_topic
    msg.chat_id = chat_id
    msg.reply_text = AsyncMock(return_value=SimpleNamespace(message_id=200))
    return SimpleNamespace(
        effective_chat=SimpleNamespace(id=chat_id),
        effective_message=msg,
        message=msg,
    )


class TestMainTopicLifecycle:
    @pytest.mark.asyncio
    async def test_ensure_main_topic_creates_persists_and_reuses_on_restart(self, tmp_path):
        bot = _make_bot(tmp_path, chat_id=123456)
        tid = await bot._ensure_main_topic(123456, bot=bot._app.bot)
        assert tid == 42
        bot._app.bot.create_forum_topic.assert_awaited_once_with(
            chat_id=123456, name=MAIN_TOPIC_NAME
        )

        main_chat = bot._chats[123456]
        assert main_chat.is_main is True
        assert main_chat.is_task is False
        assert main_chat.thread_id == 42
        assert main_chat.has_topic is True
        assert main_chat.runner.session_state_path.name == "123456.json"
        assert "CLAUDE_TG_IS_TASK" not in main_chat.runner.env_overrides
        assert "CLAUDE_TG_TASK_ID" not in main_chat.runner.env_overrides
        assert main_chat.runner.env_overrides["TELEGRAM_THREAD_ID"] == "42"

        # Calling again reuses saved id without creating a duplicate.
        tid2 = await bot._ensure_main_topic(123456, bot=bot._app.bot)
        assert tid2 == 42
        assert bot._app.bot.create_forum_topic.await_count == 1

        # Simulate restart: new bot instance loads persisted main_topic_id from ui_prefs.json.
        bot2 = _make_bot(tmp_path, chat_id=123456)
        assert bot2.get_main_topic_id(123456) == 42
        assert bot2._chats[123456].thread_id == 42
        assert bot2._chats[123456].has_topic is True
        assert bot2._chats[123456].is_main is True
        assert bot2._chats[123456].is_task is False
        assert bot2._chats[123456].runner.session_state_path.name == "123456.json"
        assert bot2._chats[123456].runner.env_overrides["TELEGRAM_THREAD_ID"] == "42"

        tid3 = await bot2._ensure_main_topic(123456, bot=bot2._app.bot)
        assert tid3 == 42
        bot2._app.bot.create_forum_topic.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_skips_supergroup_and_disabled_topics(self, tmp_path):
        sg_bot = _make_bot(tmp_path, chat_id=-1001234567890)
        assert await sg_bot._ensure_main_topic(-1001234567890, bot=sg_bot._app.bot) is None
        sg_bot._app.bot.create_forum_topic.assert_not_awaited()

        disabled_bot = _make_bot(tmp_path, chat_id=123456)
        disabled_bot._has_topics_enabled = False
        assert await disabled_bot._ensure_main_topic(123456, bot=disabled_bot._app.bot) is None
        disabled_bot._app.bot.create_forum_topic.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_routing_all_and_main_topic_go_to_main_other_topic_is_task(self, tmp_path):
        bot = _make_bot(tmp_path, chat_id=123456)
        await bot._ensure_main_topic(123456, bot=bot._app.bot)

        main_chat = bot._chats[123456]
        assert bot._chat_for_update(_make_update(123456, thread_id=None)) is main_chat
        assert bot._chat_for_update(_make_update(123456, thread_id=0)) is main_chat
        assert bot._chat_for_update(_make_update(123456, thread_id=1)) is main_chat
        assert bot._chat_for_update(_make_update(123456, thread_id=42, is_topic=True)) is main_chat
        assert bot._tasks == {}

        task_chat = bot._chat_for_update(_make_update(123456, thread_id=77, is_topic=True))
        assert task_chat is not main_chat
        assert task_chat.is_task is True
        assert task_chat.is_main is False
        assert task_chat.thread_id == 77
        assert (123456, 77) in bot._tasks
        assert (123456, 42) not in bot._tasks

    @pytest.mark.asyncio
    async def test_main_topic_is_not_a_task(self, tmp_path):
        bot = _make_bot(tmp_path, chat_id=123456)
        await bot._ensure_main_topic(123456, bot=bot._app.bot)
        main_chat = bot._chats[123456]

        assert bot.list_tasks_data(include_closed=True) == []
        with pytest.raises(KeyError):
            await bot.close_task(42, chat_id=123456)
        await bot._sync_topic_title(main_chat, bot=bot._app.bot)
        bot._app.bot.edit_forum_topic.assert_not_awaited()

        await bot.handle_forum_topic_closed(
            _make_update(123456, thread_id=42, is_topic=True),
            SimpleNamespace(bot=bot._app.bot),
        )
        assert main_chat.status != "closed"


class TestMainTopicRecoveryAndRouting:
    @pytest.mark.asyncio
    async def test_send_main_message_recreates_deleted_topic_once_and_retries(self, tmp_path):
        bot = _make_bot(tmp_path, chat_id=123456)
        await bot._ensure_main_topic(123456, bot=bot._app.bot)

        bot._app.bot.create_forum_topic = AsyncMock(return_value=SimpleNamespace(message_thread_id=88))
        calls = []

        async def send_side_effect(chat_id, text, **kwargs):
            calls.append((chat_id, text, kwargs.get("message_thread_id")))
            if kwargs.get("message_thread_id") == 42:
                raise BadRequest("TOPIC_ID_INVALID")
            return SimpleNamespace(message_id=101)

        bot._app.bot.send_message = AsyncMock(side_effect=send_side_effect)

        await asyncio.gather(
            bot._send_main_message(bot._app.bot, 123456, "first"),
            bot._send_main_message(bot._app.bot, 123456, "second"),
        )

        # Only ONE replacement topic created despite concurrent failures.
        bot._app.bot.create_forum_topic.assert_awaited_once_with(
            chat_id=123456, name=MAIN_TOPIC_NAME
        )
        assert bot.get_main_topic_id(123456) == 88
        assert bot._chats[123456].thread_id == 88
        assert bot._chats[123456].runner.env_overrides["TELEGRAM_THREAD_ID"] == "88"
        assert (123456, "first", 88) in calls
        assert (123456, "second", 88) in calls

    @pytest.mark.asyncio
    async def test_command_from_all_replies_in_main_topic(self, tmp_path):
        bot = _make_bot(tmp_path, chat_id=123456)
        await bot._ensure_main_topic(123456, bot=bot._app.bot)

        upd_all = _make_update(123456, text="/cost", thread_id=None)
        ctx = SimpleNamespace(bot=bot._app.bot, args=[])
        await bot.cmd_cost(upd_all, ctx)
        upd_all.message.reply_text.assert_not_awaited()
        bot._app.bot.send_message.assert_awaited_once()
        assert bot._app.bot.send_message.call_args.args[:2] == (123456, "💰 Session cost: $0.0000")
        assert bot._app.bot.send_message.call_args.kwargs["message_thread_id"] == 42

        # When command is already sent inside the main topic, reply_text is used directly.
        bot._app.bot.send_message.reset_mock()
        upd_topic = _make_update(123456, text="/cost", thread_id=42, is_topic=True)
        await bot.cmd_cost(upd_topic, ctx)
        upd_topic.message.reply_text.assert_awaited_once_with("💰 Session cost: $0.0000")
        bot._app.bot.send_message.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_notify_main_chat_task_status_targets_main_topic(self, tmp_path):
        bot = _make_bot(tmp_path, chat_id=123456)
        await bot._ensure_main_topic(123456, bot=bot._app.bot)
        task = bot._get_chat(123456, thread_id=77)
        task.title = "Side task"

        await bot._notify_main_chat_task_status(task, "done", "all set", bot=bot._app.bot)
        bot._app.bot.send_message.assert_awaited_once()
        assert bot._app.bot.send_message.call_args.kwargs["chat_id"] == 123456
        assert bot._app.bot.send_message.call_args.kwargs["message_thread_id"] == 42

    @pytest.mark.asyncio
    async def test_stream_recreates_deleted_main_topic_on_draft_error(self, tmp_path):
        tg_bot = MagicMock()
        tg_bot.do_api_request = AsyncMock(side_effect=BadRequest("Message thread not found"))
        recreate = AsyncMock(return_value=99)

        stream = TelegramStream(
            bot=tg_bot,
            chat_id=123456,
            message_thread_id=42,
            on_topic_gone=recreate,
        )
        stream.draft_mode = True
        await stream._show()

        recreate.assert_awaited_once_with(42)
        assert stream.message_thread_id == 99
        assert stream.draft_mode is True
        assert stream._dirty is True

    @pytest.mark.asyncio
    async def test_demote_turn_preserves_main_topic_on_fresh_general(self, tmp_path):
        bot = _make_bot(tmp_path, chat_id=123456)
        await bot._ensure_main_topic(123456, bot=bot._app.bot)
        bot._schedule_debounce = AsyncMock()
        bot._app.bot.create_forum_topic = AsyncMock(return_value=SimpleNamespace(message_thread_id=77))

        main_chat = bot._chats[123456]
        main_chat.runner.is_processing = True
        main_chat.last_prompt = "Long job"
        main_chat.pending_context = SimpleNamespace(bot=bot._app.bot)
        old_stream = MagicMock()
        old_stream.bot = bot._app.bot
        old_stream.chain = None
        old_stream.push_notice = AsyncMock()
        old_stream.finalize = AsyncMock()
        turn = SimpleNamespace(
            chat=main_chat,
            finished=False,
            open_tools={},
            stream=old_stream,
            subagents=None,
            reply="",
        )

        demoted = await bot._demote_turn_to_task(turn, elapsed_seconds=95.0)
        assert demoted is True

        new_general = bot._chats[123456]
        assert new_general is not main_chat
        assert new_general.is_main is True
        assert new_general.is_task is False
        assert new_general.thread_id == 42
        assert new_general.has_topic is True
        assert new_general.runner.env_overrides["TELEGRAM_THREAD_ID"] == "42"

        assert main_chat.is_main is False
        assert main_chat.is_task is True
        assert main_chat.thread_id == 77
        assert (123456, 77) in bot._tasks

    @pytest.mark.asyncio
    async def test_post_init_creates_main_topic_and_sends_restart_complete_there(self, tmp_path, monkeypatch):
        bot = _make_bot(tmp_path, chat_id=123456)
        monkeypatch.setenv("_CLAUDE_TG_RESTARTED", "1")
        monkeypatch.setenv("_CLAUDE_TG_RESTARTED_CHAT_ID", "123456")
        monkeypatch.delenv("_CLAUDE_TG_RESTARTED_THREAD_ID", raising=False)

        app = bot.build_app()
        fake_bot = bot._app.bot
        fake_bot.set_my_commands = AsyncMock()
        app.bot_data.clear()
        bot._handle_restart_resume_on_init = AsyncMock(return_value=set())
        bot._bg_status.cleanup_stale = AsyncMock()
        bot._start_background = lambda coro, name: (coro.close(), MagicMock())[1]

        fake_app = SimpleNamespace(bot=fake_bot)
        await app.post_init(fake_app)

        assert bot.get_main_topic_id(123456) == 42
        fake_bot.create_forum_topic.assert_awaited_once_with(chat_id=123456, name=MAIN_TOPIC_NAME)
        fake_bot.send_message.assert_awaited_once_with(
            123456, "✅ Restart complete.", message_thread_id=42
        )

    @pytest.mark.asyncio
    async def test_ensure_main_topic_clears_stale_id_when_topics_disabled(self, tmp_path):
        bot = _make_bot(tmp_path, chat_id=123456)
        bot.set_main_topic_id(123456, 42)
        bot._has_topics_enabled = False

        tid = await bot._ensure_main_topic(123456, bot=bot._app.bot)
        assert tid is None
        assert bot.get_main_topic_id(123456) is None
        assert bot._chats[123456].thread_id is None
        assert "TELEGRAM_THREAD_ID" not in bot._chats[123456].runner.env_overrides

    @pytest.mark.asyncio
    async def test_send_main_message_clears_stale_topic_and_retries_without_thread_when_not_a_forum(self, tmp_path):
        bot = _make_bot(tmp_path, chat_id=123456)
        bot.set_main_topic_id(123456, 42)
        bot._app.bot.send_message = AsyncMock(
            side_effect=[BadRequest("Message thread not found"), SimpleNamespace(message_id=101)]
        )
        bot._app.bot.create_forum_topic = AsyncMock(side_effect=BadRequest("The chat is not a forum"))

        msg = await bot._send_main_message(bot._app.bot, 123456, "hi")
        assert msg.message_id == 101
        assert bot._has_topics_enabled is False
        assert bot.get_main_topic_id(123456) is None
        assert "message_thread_id" not in bot._app.bot.send_message.call_args_list[1].kwargs

    @pytest.mark.asyncio
    async def test_stream_clears_thread_and_skips_deleted_topic_note_when_topics_disabled(self, tmp_path):
        tg_bot = MagicMock()
        tg_bot.do_api_request = AsyncMock(side_effect=BadRequest("Message thread not found"))
        recreate = AsyncMock(return_value=0)

        stream = TelegramStream(
            bot=tg_bot,
            chat_id=123456,
            message_thread_id=42,
            on_topic_gone=recreate,
        )
        stream.draft_mode = True
        await stream._show()

        recreate.assert_awaited_once_with(42)
        assert stream.message_thread_id is None

    @pytest.mark.asyncio
    async def test_send_final_switches_to_root_dm_without_deleted_topic_note(self, tmp_path):
        sent_calls = []

        async def _fake_do_api_request(method, api_kwargs=None):
            sent_calls.append(dict(api_kwargs or {}))
            if api_kwargs and api_kwargs.get("message_thread_id") == 42:
                raise BadRequest("Message thread not found")
            return {"message_id": 55}

        tg_bot = MagicMock()
        tg_bot.do_api_request = AsyncMock(side_effect=_fake_do_api_request)
        recreate = AsyncMock(return_value=0)

        stream = TelegramStream(
            bot=tg_bot,
            chat_id=123456,
            message_thread_id=42,
            on_topic_gone=recreate,
        )
        await stream._send_final("Hello world", None)

        recreate.assert_awaited_once_with(42)
        assert stream.message_thread_id is None
        assert "message_thread_id" not in sent_calls[-1]
        assert "deleted topic" not in sent_calls[-1]["rich_message"]["markdown"].lower()

    @pytest.mark.asyncio
    async def test_post_init_clears_stale_main_topic_when_topics_disabled(self, tmp_path):
        bot = _make_bot(tmp_path, chat_id=123456)
        bot.set_main_topic_id(123456, 42)
        bot._app.bot.get_me = AsyncMock(
            return_value=SimpleNamespace(
                id=999,
                username="test_claude_bot",
                has_topics_enabled=False,
                allows_users_to_create_topics=False,
            )
        )
        app = bot.build_app()
        fake_bot = bot._app.bot
        fake_bot.set_my_commands = AsyncMock()
        app.bot_data.clear()
        bot._handle_restart_resume_on_init = AsyncMock(return_value=set())
        bot._bg_status.cleanup_stale = AsyncMock()
        bot._start_background = lambda coro, name: (coro.close(), MagicMock())[1]

        await app.post_init(SimpleNamespace(bot=fake_bot))
        assert bot._has_topics_enabled is False
        assert bot.get_main_topic_id(123456) is None

    @pytest.mark.asyncio
    async def test_send_main_message_retries_root_dm_for_explicit_stale_thread_when_topics_disabled(self, tmp_path):
        bot = _make_bot(tmp_path, chat_id=123456)
        bot._has_topics_enabled = False
        bot._app.bot.send_message = AsyncMock(
            side_effect=[BadRequest("Message thread not found"), SimpleNamespace(message_id=202)]
        )

        msg = await bot._send_main_message(
            bot._app.bot,
            123456,
            "✅ Restart complete.",
            thread_id=1873763,
        )
        assert msg.message_id == 202
        assert bot._app.bot.send_message.await_count == 2
        assert bot._app.bot.send_message.call_args_list[0].kwargs["message_thread_id"] == 1873763
        assert "message_thread_id" not in bot._app.bot.send_message.call_args_list[1].kwargs

