"""Tests for automatic background demotion ("auto-taskify") of long-running General turns."""
import asyncio
import json
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from telegram.error import BadRequest, Forbidden

from claude_tg.bot import ClaudeTelegramBot
from claude_tg.config import Config
from claude_tg.runner import ClaudeRunner, EventType, RunnerEvent


class ScriptedRunner(ClaudeRunner):
    """ClaudeRunner whose events can be fed incrementally across turns."""

    def __init__(self, work_dir, session_state_path=None):
        super().__init__(str(work_dir), session_state_path=session_state_path)
        self.alive = False
        self.prompts: list[str] = []
        self.injected: list[str] = []
        self.events: asyncio.Queue = asyncio.Queue()

    @property
    def process_alive(self):
        return self.alive

    def has_pending_events(self):
        return not self.events.empty()

    def push(self, event: RunnerEvent):
        self.events.put_nowait(event)

    async def run(self, prompt):
        self.alive = True
        self.prompts.append(prompt)
        while (ev := await self.events.get()) is not None:
            yield ev
            if ev.type == EventType.RESULT:
                return

    async def inject(self, prompt):
        self.injected.append(prompt)

    async def cancel(self):
        self.alive = self.is_processing = False
        self.events.put_nowait(None)

    async def stop(self):
        self.alive = self.is_processing = False


def _make_bot(
    tmp_path,
    *,
    chat_id: int = 964804554,
    allowed: str = "-1005641124418",
    auto_task_seconds: float = 0.08,
    has_topics: bool | None = True,
    auto_task_confirm: bool = False,
):
    env = {
        "TELEGRAM_BOT_TOKEN": "123:abc",
        "TELEGRAM_CHAT_ID": str(chat_id),
        "TELEGRAM_ALLOWED_CHAT_IDS": allowed,
        "CLAUDE_WORK_DIR": str(tmp_path),
        "CLAUDE_TG_AUTO_TASK_SECONDS": str(auto_task_seconds),
        "CLAUDE_TG_AUTO_TASK_CONFIRM": "1" if auto_task_confirm else "0",
    }
    with patch.dict(os.environ, env, clear=False):
        cfg = Config()
    bot = ClaudeTelegramBot(cfg)
    bot._has_topics_enabled = has_topics
    bot._bot_username = "test_bot"

    tg = MagicMock(id=999)
    tg.get_me = AsyncMock(
        return_value=SimpleNamespace(
            id=999,
            username="test_bot",
            has_topics_enabled=bool(has_topics),
            allows_users_to_create_topics=bool(has_topics),
        )
    )
    tg.create_forum_topic = AsyncMock(return_value=SimpleNamespace(message_thread_id=77))
    tg.edit_forum_topic = AsyncMock()
    tg.close_forum_topic = AsyncMock()
    tg.delete_forum_topic = AsyncMock(return_value=True)
    tg.send_chat_action = AsyncMock()
    tg.send_message = AsyncMock(return_value=MagicMock(message_id=5, edit_text=AsyncMock(), delete=AsyncMock()))
    tg.edit_message_text = AsyncMock()
    tg.edit_message_reply_markup = AsyncMock()
    tg.delete_message = AsyncMock()
    tg.do_api_request = AsyncMock()

    bot._app = SimpleNamespace(bot=tg)
    return bot, SimpleNamespace(bot=tg)


async def _until(cond, timeout: float = 4.0):
    async with asyncio.timeout(timeout):
        while not cond():
            await asyncio.sleep(0.01)


class TestAutoTaskConfig:
    def test_auto_task_seconds_defaults_and_overrides(self, tmp_path):
        base = {
            "TELEGRAM_BOT_TOKEN": "t",
            "TELEGRAM_CHAT_ID": "1",
            "CLAUDE_WORK_DIR": str(tmp_path),
        }
        with patch.dict(os.environ, base, clear=True):
            assert Config().auto_task_seconds == 90.0

        with patch.dict(os.environ, {**base, "CLAUDE_TG_AUTO_TASK_SECONDS": "0"}, clear=True):
            assert Config().auto_task_seconds == 0.0

        with patch.dict(os.environ, {**base, "CLAUDE_TG_AUTO_TASK_SECONDS": "45"}, clear=True):
            assert Config().auto_task_seconds == 45.0

        with patch.dict(os.environ, {**base, "CLAUDE_TG_GENERAL_TASK_TIMEOUT": "120"}, clear=True):
            assert Config().auto_task_seconds == 120.0

        with patch.dict(os.environ, {**base, "CLAUDE_TG_AUTO_TASK_SECONDS": "-5"}, clear=True):
            assert Config().auto_task_seconds == 0.0

    def test_auto_task_confirm_asks_by_default(self, tmp_path):
        base = {
            "TELEGRAM_BOT_TOKEN": "t",
            "TELEGRAM_CHAT_ID": "1",
            "CLAUDE_WORK_DIR": str(tmp_path),
        }
        with patch.dict(os.environ, base, clear=True):
            assert Config().auto_task_confirm is True

        with patch.dict(os.environ, {**base, "CLAUDE_TG_AUTO_TASK_CONFIRM": "1"}, clear=True):
            assert Config().auto_task_confirm is True

        for off in ("0", "false", "no", "off"):
            with patch.dict(os.environ, {**base, "CLAUDE_TG_AUTO_TASK_CONFIRM": off}, clear=True):
                assert Config().auto_task_confirm is False


class TestAutoTaskDemotionTopicMode:
    @pytest.mark.asyncio
    async def test_long_general_turn_demotes_to_topic_and_fresh_general_takes_over(self, tmp_path):
        bot, ctx = _make_bot(tmp_path, chat_id=-1005641124418, allowed="", auto_task_seconds=0.06)
        orig_chat = bot._get_chat(-1005641124418)
        orig_chat.debounce_timeout = 0.01
        orig_runner = ScriptedRunner(tmp_path, session_state_path=orig_chat.runner.session_state_path)
        orig_runner.session_id = "orig-sid-1"
        orig_chat.runner = orig_runner

        orig_chat.buffer.append("Analyze the entire codebase and fix all warnings")
        turn_task = asyncio.create_task(bot._process_buffer(ctx, orig_chat))

        # Wait for the original runner to start and emit partial progress
        await _until(lambda: len(orig_runner.prompts) == 1)
        orig_runner.push(RunnerEvent(type=EventType.TEXT_DELTA, text="Scanning repository files..."))

        # Wait for auto-demotion to create topic 77 and swap General
        await _until(lambda: bot._find_task(77, chat_id=-1005641124418) is not None)
        demoted_task = bot._find_task(77, chat_id=-1005641124418)
        fresh_general = bot._chats[-1005641124418]

        assert demoted_task is orig_chat
        assert fresh_general is not orig_chat
        assert demoted_task.is_task is True
        assert demoted_task.has_topic is True
        assert demoted_task.thread_id == 77
        assert demoted_task.main_chat_id == -1005641124418
        assert demoted_task.status == "working"
        assert demoted_task.runner is orig_runner
        assert demoted_task.runner.session_id == "orig-sid-1"
        assert demoted_task.runner.env_overrides["CLAUDE_TG_IS_TASK"] == "1"
        assert demoted_task.runner.env_overrides["TELEGRAM_THREAD_ID"] == "77"
        assert demoted_task.runner.env_overrides["CLAUDE_TG_TASK_ID"] == "77"
        assert str(demoted_task.runner.session_state_path).endswith("-1005641124418_77.json")

        # Fresh General has a distinct cleared session_id so it never collides with the live process
        assert fresh_general.is_task is False
        assert fresh_general.runner is not orig_runner
        assert fresh_general.runner.session_id is None
        assert "CLAUDE_TG_IS_TASK" not in fresh_general.runner.env_overrides

        # Fresh General is immediately primed with the handoff and can reply in real time
        fresh_runner = ScriptedRunner(tmp_path, session_state_path=fresh_general.runner.session_state_path)
        fresh_general.runner = fresh_runner
        fresh_general.debounce_timeout = 0.01

        # Wait for the priming handoff turn (or send a real-time user message right now)
        await _until(lambda: len(fresh_runner.prompts) == 1)
        handoff_prompt = fresh_runner.prompts[0]
        assert "[AUTO-TASK HANDOFF]" in handoff_prompt
        assert "Task #77" in handoff_prompt
        assert "Analyze the entire codebase" in handoff_prompt
        assert "Scanning repository files..." in handoff_prompt

        # Finish the fresh General priming turn
        fresh_runner.push(RunnerEvent(type=EventType.TEXT_DELTA, text="Moved to background topic; ready here."))
        fresh_runner.push(RunnerEvent(type=EventType.RESULT, text="Moved to background topic; ready here."))
        await _until(lambda: not fresh_runner.is_processing)
        assert fresh_general.last_reply == "Moved to background topic; ready here."

        # User immediately chats with fresh General while the demoted task is still running!
        fresh_general.buffer.append("What is 2+2?")
        await bot._schedule_debounce(ctx, fresh_general)
        await _until(lambda: len(fresh_runner.prompts) == 2)
        assert "What is 2+2?" in fresh_runner.prompts[1]
        fresh_runner.push(RunnerEvent(type=EventType.TEXT_DELTA, text="4"))
        fresh_runner.push(RunnerEvent(type=EventType.RESULT, text="4"))
        await _until(lambda: not fresh_runner.is_processing)
        assert fresh_general.last_reply == "4"

        # Meanwhile, the demoted task keeps running uninterrupted, streams into topic 77,
        # and wakes General when it finishes
        orig_runner.push(RunnerEvent(type=EventType.TEXT_DELTA, text=" Fixed 5 warnings."))
        orig_runner.push(RunnerEvent(type=EventType.RESULT, text="Fixed 5 warnings.", cost_usd=0.05))
        await turn_task

        assert demoted_task.status == "done"
        assert "Fixed 5 warnings." in demoted_task.last_reply
        # Main General receives the [TASK EVENT] notification for the finished demoted task
        await _until(lambda: len(fresh_runner.prompts) == 3)
        assert "[TASK EVENT] Task #77" in fresh_runner.prompts[2]
        assert "status=done" in fresh_runner.prompts[2]
        fresh_runner.push(RunnerEvent(type=EventType.TEXT_DELTA, text="Task #77 completed."))
        fresh_runner.push(RunnerEvent(type=EventType.RESULT, text="Task #77 completed."))
        await _until(lambda: not fresh_runner.is_processing)

        # Standard task APIs see the demoted task cleanly
        listed = bot.list_tasks_data(include_closed=True)
        assert any(t["thread_id"] == 77 and t["status"] == "done" for t in listed)

        # Clean up debounce task if still around
        if fresh_general.debounce_task and not fresh_general.debounce_task.done():
            fresh_general.debounce_task.cancel()
            await asyncio.gather(fresh_general.debounce_task, return_exceptions=True)

    @pytest.mark.asyncio
    async def test_user_message_arriving_right_at_demotion_is_routed_to_fresh_general(self, tmp_path):
        bot, ctx = _make_bot(tmp_path, chat_id=964804554, allowed="", auto_task_seconds=0.05, has_topics=True)
        orig_chat = bot._get_chat(964804554)
        orig_chat.debounce_timeout = 0.01
        orig_runner = ScriptedRunner(tmp_path, session_state_path=orig_chat.runner.session_state_path)
        orig_chat.runner = orig_runner

        orig_chat.buffer.append("Heavy refactor")
        turn_task = asyncio.create_task(bot._process_buffer(ctx, orig_chat))
        await _until(lambda: len(orig_runner.prompts) == 1)
        orig_runner.push(RunnerEvent(type=EventType.TEXT_DELTA, text="Working on it..."))

        # Simulate a user message buffered on orig_chat while demotion commits
        orig_chat.buffer.append("Quick question while that runs")
        orig_chat.pending_context = ctx

        await _until(lambda: bot._find_task(77, chat_id=964804554) is not None)
        fresh_general = bot._chats[964804554]

        # Buffered message moved onto fresh_general (NOT injected into orig_runner)
        assert orig_runner.injected == []
        assert orig_chat.buffer == []
        assert "Quick question while that runs" in fresh_general.buffer or fresh_general.runner.is_processing

        # Replace fresh_general.runner after ensuring its prompt receives both handoff & user message
        fresh_runner = ScriptedRunner(tmp_path, session_state_path=fresh_general.runner.session_state_path)
        fresh_general.runner = fresh_runner
        await _until(lambda: len(fresh_runner.prompts) == 1)
        assert "[AUTO-TASK HANDOFF]" in fresh_runner.prompts[0]
        assert "Quick question while that runs" in fresh_runner.prompts[0]
        assert fresh_general.last_prompt == "Quick question while that runs"

        fresh_runner.push(RunnerEvent(type=EventType.TEXT_DELTA, text="Quick answer!"))
        fresh_runner.push(RunnerEvent(type=EventType.RESULT, text="Quick answer!"))
        await _until(lambda: not fresh_runner.is_processing)
        assert fresh_general.last_reply == "Quick answer!"

        orig_runner.push(RunnerEvent(type=EventType.RESULT, text="Done refactoring"))
        await turn_task
        await _until(lambda: len(fresh_runner.prompts) == 2)
        assert "[TASK EVENT] Task #77" in fresh_runner.prompts[1]
        fresh_runner.push(RunnerEvent(type=EventType.RESULT, text="Notified"))
        await _until(lambda: not fresh_runner.is_processing)


class TestAutoTaskDemotionBackgroundFallback:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("reason", ["disabled", "forbidden"])
    async def test_long_general_turn_demotes_to_headless_background_task_when_topics_unavailable(
        self, tmp_path, reason
    ):
        has_topics = False if reason == "disabled" else True
        bot, ctx = _make_bot(
            tmp_path,
            chat_id=964804554,
            allowed="",
            auto_task_seconds=0.05,
            has_topics=has_topics,
        )
        if reason == "forbidden":
            ctx.bot.create_forum_topic = AsyncMock(
                side_effect=Forbidden("Forbidden: bot lacks can_manage_topics")
            )

        orig_chat = bot._get_chat(964804554)
        orig_chat.debounce_timeout = 0.01
        orig_runner = ScriptedRunner(tmp_path, session_state_path=orig_chat.runner.session_state_path)
        orig_runner.session_id = "dm-sid-1"
        orig_chat.runner = orig_runner

        orig_chat.buffer.append("Run full audit across all files")
        turn_task = asyncio.create_task(bot._process_buffer(ctx, orig_chat))
        await _until(lambda: len(orig_runner.prompts) == 1)
        orig_runner.push(RunnerEvent(type=EventType.TEXT_DELTA, text="Auditing..."))

        await _until(lambda: len(bot._tasks) == 1)
        demoted_task = next(iter(bot._tasks.values()))
        fresh_general = bot._chats[964804554]

        assert demoted_task is orig_chat
        assert demoted_task.has_topic is False
        assert demoted_task.is_task is True
        assert demoted_task.main_chat_id == 964804554
        assert demoted_task.thread_id >= 900_000_001
        assert "TELEGRAM_THREAD_ID" not in demoted_task.runner.env_overrides
        assert demoted_task.runner.env_overrides["CLAUDE_TG_IS_TASK"] == "1"
        assert demoted_task.runner.env_overrides["CLAUDE_TG_TASK_ID"] == str(demoted_task.thread_id)
        assert demoted_task.fallback_reason

        # BgStatusIndicator recognizes the demoted headless task and ticks cleanly
        await bot._bg_status.tick(ctx.bot)
        assert bot._bg_status.message_id is not None

        # Fresh General copy takes over in real time
        fresh_runner = ScriptedRunner(tmp_path, session_state_path=fresh_general.runner.session_state_path)
        fresh_general.runner = fresh_runner
        await _until(lambda: len(fresh_runner.prompts) == 1)
        assert "headless background mode" in fresh_runner.prompts[0]
        fresh_runner.push(RunnerEvent(type=EventType.TEXT_DELTA, text="Audit running in background."))
        fresh_runner.push(RunnerEvent(type=EventType.RESULT, text="Audit running in background."))
        await _until(lambda: not fresh_runner.is_processing)

        # Demoted headless task finishes silently in chat, marks done, and wakes General via [TASK EVENT]
        send_count_before = ctx.bot.send_message.await_count
        orig_runner.push(RunnerEvent(type=EventType.TEXT_DELTA, text="Found 0 critical issues."))
        orig_runner.push(RunnerEvent(type=EventType.RESULT, text="Found 0 critical issues."))
        await turn_task

        assert demoted_task.status == "done"
        assert ctx.bot.send_message.await_count == send_count_before
        await _until(lambda: len(fresh_runner.prompts) == 2)
        assert f"[TASK EVENT] Task #{demoted_task.thread_id}" in fresh_runner.prompts[1]
        assert "(background) status=done" in fresh_runner.prompts[1]
        assert "Found 0 critical issues." in fresh_runner.prompts[1]
        fresh_runner.push(RunnerEvent(type=EventType.RESULT, text="Summary sent"))
        await _until(lambda: not fresh_runner.is_processing)

    @pytest.mark.asyncio
    async def test_dm_chat_falls_back_to_supergroup_topic_when_configured(self, tmp_path):
        bot, ctx = _make_bot(
            tmp_path,
            chat_id=964804554,
            allowed="-1005641124418",
            auto_task_seconds=0.05,
            has_topics=False,
        )
        orig_chat = bot._get_chat(964804554)
        orig_chat.debounce_timeout = 0.01
        orig_runner = ScriptedRunner(tmp_path, session_state_path=orig_chat.runner.session_state_path)
        orig_chat.runner = orig_runner

        orig_chat.buffer.append("Long DM request")
        turn_task = asyncio.create_task(bot._process_buffer(ctx, orig_chat))
        await _until(lambda: len(orig_runner.prompts) == 1)
        orig_runner.push(RunnerEvent(type=EventType.TEXT_DELTA, text="Working..."))

        await _until(lambda: bot._find_task(77, chat_id=-1005641124418) is not None)
        demoted_task = bot._find_task(77, chat_id=-1005641124418)
        fresh_general = bot._chats[964804554]

        assert demoted_task.chat_id == -1005641124418
        assert demoted_task.main_chat_id == 964804554
        assert demoted_task.has_topic is True
        assert fresh_general.chat_id == 964804554

        # tasks.json persists main_chat_id so wake-ups target DM even after restart
        saved = json.loads(bot._tasks_state_path.read_text(encoding="utf-8"))
        assert saved[0]["chat_id"] == -1005641124418
        assert saved[0]["main_chat_id"] == 964804554

        fresh_runner = ScriptedRunner(tmp_path, session_state_path=fresh_general.runner.session_state_path)
        fresh_general.runner = fresh_runner
        await _until(lambda: len(fresh_runner.prompts) == 1)
        fresh_runner.push(RunnerEvent(type=EventType.RESULT, text="Ok"))
        await _until(lambda: not fresh_runner.is_processing)

        # When supergroup topic finishes, it wakes the DM main_chat (964804554), not the supergroup
        orig_runner.push(RunnerEvent(type=EventType.TEXT_DELTA, text="Supergroup topic finished"))
        orig_runner.push(RunnerEvent(type=EventType.RESULT, text="Supergroup topic finished"))
        await turn_task
        await _until(lambda: len(fresh_runner.prompts) == 2)
        assert "[TASK EVENT] Task #77" in fresh_runner.prompts[1]
        fresh_runner.push(RunnerEvent(type=EventType.RESULT, text="Done"))
        await _until(lambda: not fresh_runner.is_processing)


class TestAutoTaskGuardsAndRaces:
    @pytest.mark.asyncio
    async def test_does_not_demote_while_waiting_on_ask_user_with_buttons(self, tmp_path):
        bot, ctx = _make_bot(tmp_path, chat_id=964804554, allowed="", auto_task_seconds=0.15)
        chat = bot._get_chat(964804554)
        runner = ScriptedRunner(tmp_path, session_state_path=chat.runner.session_state_path)
        chat.runner = runner

        chat.buffer.append("Need your input")
        # Queue TOOL_USE before starting so the turn enters ask_user_with_buttons immediately
        # without losing active_elapsed budget to _until() polling jitter on CI.
        runner.push(
            RunnerEvent(
                type=EventType.TOOL_USE,
                tool_name="mcp__claude-tg__ask_user_with_buttons",
                tool_input={"question": "Pick one", "options": ["A", "B"]},
                tool_id="ask1",
            )
        )
        turn_task = asyncio.create_task(bot._process_buffer(ctx, chat))
        await _until(lambda: len(runner.prompts) == 1)

        # Wait well past auto_task_seconds while blocked on ask_user_with_buttons
        await asyncio.sleep(0.25)
        assert bot._tasks == {}
        assert not chat.demoted
        assert chat.is_task is False

        # User clicks option -> tool returns -> fast finish stays in General
        runner.push(RunnerEvent(type=EventType.TOOL_RESULT, tool_id="ask1", text="A"))
        runner.push(RunnerEvent(type=EventType.TEXT_DELTA, text="Got A."))
        runner.push(RunnerEvent(type=EventType.RESULT, text="Got A."))
        await turn_task
        assert bot._tasks == {}
        assert chat.last_reply == "Got A."

    @pytest.mark.asyncio
    async def test_does_not_demote_if_turn_already_finished_before_commit(self, tmp_path):
        bot, ctx = _make_bot(tmp_path, chat_id=-1005641124418, allowed="", auto_task_seconds=0.05)
        chat = bot._get_chat(-1005641124418)
        runner = ScriptedRunner(tmp_path, session_state_path=chat.runner.session_state_path)
        chat.runner = runner

        entered_create = asyncio.Event()
        release_create = asyncio.Event()

        async def slow_create_topic(*args, **kwargs):
            entered_create.set()
            await release_create.wait()
            return SimpleNamespace(message_thread_id=88)

        ctx.bot.create_forum_topic = AsyncMock(side_effect=slow_create_topic)

        chat.buffer.append("Almost done")
        turn_task = asyncio.create_task(bot._process_buffer(ctx, chat))
        await _until(lambda: len(runner.prompts) == 1)

        await entered_create.wait()
        # Inject an active inject_task so _demote_turn_to_task yields once AFTER create_forum_topic
        # returns while cancelling inject_task, letting _stream_turn read RESULT before commit.
        async def slow_inject():
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                runner.push(RunnerEvent(type=EventType.TEXT_DELTA, text="Finished just in time"))
                runner.push(RunnerEvent(type=EventType.RESULT, text="Finished just in time"))
                await asyncio.sleep(0.01)
                raise

        chat.inject_task = asyncio.create_task(slow_inject())
        await asyncio.sleep(0)
        release_create.set()
        await turn_task

        # Turn was NOT demoted, and the unused topic 88 was cleaned up
        assert bot._tasks == {}
        assert bot._chats[-1005641124418] is chat
        assert chat.is_task is False
        assert chat.last_reply == "Finished just in time"
        ctx.bot.delete_forum_topic.assert_awaited_once_with(
            chat_id=-1005641124418,
            message_thread_id=88,
        )

    @pytest.mark.asyncio
    async def test_already_a_task_never_demotes(self, tmp_path):
        bot, ctx = _make_bot(tmp_path, chat_id=-1005641124418, allowed="", auto_task_seconds=0.04)
        await bot.create_task("Existing task")
        task = bot._find_task(77, chat_id=-1005641124418)
        runner = ScriptedRunner(tmp_path, session_state_path=task.runner.session_state_path)
        task.runner = runner

        task.buffer.append("Run slow work")
        turn_task = asyncio.create_task(bot._process_buffer(ctx, task))
        await _until(lambda: len(runner.prompts) == 1)
        await asyncio.sleep(0.1)
        assert len(bot._tasks) == 1
        assert not task.demoted

        runner.push(RunnerEvent(type=EventType.RESULT, text="Task done"))
        await turn_task

    @pytest.mark.asyncio
    async def test_disabled_when_auto_task_seconds_zero(self, tmp_path):
        bot, ctx = _make_bot(tmp_path, chat_id=-1005641124418, allowed="", auto_task_seconds=0)
        chat = bot._get_chat(-1005641124418)
        runner = ScriptedRunner(tmp_path, session_state_path=chat.runner.session_state_path)
        chat.runner = runner

        chat.buffer.append("Slow turn with feature disabled")
        turn_task = asyncio.create_task(bot._process_buffer(ctx, chat))
        await _until(lambda: len(runner.prompts) == 1)
        await asyncio.sleep(0.08)
        assert bot._tasks == {}
        assert not chat.demoted

        runner.push(RunnerEvent(type=EventType.RESULT, text="Ok"))
        await turn_task


def _button_query(chat_id: int, token: str, action: str):
    """A fake inline-button press on the 'move to the background?' prompt."""
    query = SimpleNamespace(
        data=f"demote:{token}:{action}",
        message=SimpleNamespace(chat_id=chat_id, message_thread_id=None),
        from_user=SimpleNamespace(id=chat_id),
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
        edit_message_reply_markup=AsyncMock(),
    )
    return query, SimpleNamespace(callback_query=query)


class TestAutoTaskConfirm:
    @pytest.mark.asyncio
    async def test_long_turn_asks_and_stays_in_chat_when_declined(self, tmp_path):
        bot, ctx = _make_bot(
            tmp_path,
            chat_id=-1005641124418,
            allowed="",
            auto_task_seconds=0.05,
            auto_task_confirm=True,
        )
        chat = bot._get_chat(-1005641124418)
        chat.debounce_timeout = 0.01
        runner = ScriptedRunner(tmp_path, session_state_path=chat.runner.session_state_path)
        chat.runner = runner

        chat.buffer.append("Heavy refactor of the whole repository")
        turn_task = asyncio.create_task(bot._process_buffer(ctx, chat))
        await _until(lambda: len(runner.prompts) == 1)
        runner.push(RunnerEvent(type=EventType.TEXT_DELTA, text="Working on it..."))

        # The threshold is reached: the bot asks instead of demoting
        await _until(lambda: chat.demote_prompt is not None)
        prompt = chat.demote_prompt
        assert chat.demoted is False
        assert bot._tasks == {}

        markups = [call.kwargs.get("reply_markup") for call in ctx.bot.send_message.call_args_list]
        assert any(
            markup is not None
            and any(
                str(btn.callback_data).startswith("demote:")
                for row in markup.inline_keyboard
                for btn in row
            )
            for markup in markups
        ), "no inline buttons were offered"

        # Still running in the chat after several more check intervals
        await asyncio.sleep(0.2)
        assert bot._tasks == {}
        assert chat.demoted is False

        # "No, keep here" — the turn keeps running in the chat
        query, update = _button_query(-1005641124418, prompt["token"], "no")
        await bot.handle_demote_callback(update, ctx)
        await asyncio.sleep(0.2)
        assert bot._tasks == {}
        assert chat.demoted is False
        assert chat.demote_prompt is None
        query.edit_message_text.assert_awaited()

        runner.push(RunnerEvent(type=EventType.TEXT_DELTA, text=" Done."))
        runner.push(RunnerEvent(type=EventType.RESULT, text="Working on it... Done."))
        await turn_task
        assert chat.last_reply == "Working on it... Done."

    @pytest.mark.asyncio
    async def test_unanswered_prompt_loses_its_buttons_when_the_turn_ends(self, tmp_path):
        bot, ctx = _make_bot(
            tmp_path,
            chat_id=-1005641124418,
            allowed="",
            auto_task_seconds=0.05,
            auto_task_confirm=True,
        )
        chat = bot._get_chat(-1005641124418)
        chat.debounce_timeout = 0.01
        runner = ScriptedRunner(tmp_path, session_state_path=chat.runner.session_state_path)
        chat.runner = runner

        chat.buffer.append("Long question")
        turn_task = asyncio.create_task(bot._process_buffer(ctx, chat))
        await _until(lambda: len(runner.prompts) == 1)
        runner.push(RunnerEvent(type=EventType.TEXT_DELTA, text="Thinking..."))
        await _until(lambda: chat.demote_prompt is not None)

        runner.push(RunnerEvent(type=EventType.RESULT, text="Here you go."))
        await turn_task
        assert chat.demoted is False
        assert chat.demote_prompt is None
        ctx.bot.edit_message_reply_markup.assert_awaited()

    @pytest.mark.asyncio
    async def test_moving_to_background_happens_only_after_the_user_accepts(self, tmp_path):
        bot, ctx = _make_bot(
            tmp_path,
            chat_id=-1005641124418,
            allowed="",
            auto_task_seconds=0.05,
            auto_task_confirm=True,
        )
        chat = bot._get_chat(-1005641124418)
        chat.debounce_timeout = 0.3
        runner = ScriptedRunner(tmp_path, session_state_path=chat.runner.session_state_path)
        chat.runner = runner

        chat.buffer.append("Analyze the entire codebase and fix all warnings")
        turn_task = asyncio.create_task(bot._process_buffer(ctx, chat))
        await _until(lambda: len(runner.prompts) == 1)
        runner.push(RunnerEvent(type=EventType.TEXT_DELTA, text="Scanning files..."))
        await _until(lambda: chat.demote_prompt is not None)
        prompt = chat.demote_prompt
        assert bot._tasks == {}

        # "Yes, to background" — only now is the turn moved
        query, update = _button_query(-1005641124418, prompt["token"], "yes")
        await bot.handle_demote_callback(update, ctx)
        assert query.edit_message_text.await_count == 1
        await _until(lambda: bot._find_task(77, chat_id=-1005641124418) is not None)

        task = bot._find_task(77, chat_id=-1005641124418)
        fresh_general = bot._chats[-1005641124418]
        assert task is chat
        assert task.demoted is True
        assert task.is_task is True
        assert fresh_general is not chat
        assert chat.demote_prompt is None

        # The fresh General gets the handoff; let it answer without a real CLI
        fresh_runner = ScriptedRunner(
            tmp_path, session_state_path=fresh_general.runner.session_state_path
        )
        fresh_general.runner = fresh_runner
        await _until(lambda: len(fresh_runner.prompts) == 1)
        assert "[AUTO-TASK HANDOFF]" in fresh_runner.prompts[0]
        fresh_runner.push(RunnerEvent(type=EventType.TEXT_DELTA, text="Moved to the background."))
        fresh_runner.push(RunnerEvent(type=EventType.RESULT, text="Moved to the background."))
        await _until(lambda: not fresh_runner.is_processing)

        runner.push(RunnerEvent(type=EventType.TEXT_DELTA, text=" All warnings fixed."))
        runner.push(RunnerEvent(type=EventType.RESULT, text="Scanning files... All warnings fixed."))
        await turn_task
        assert "All warnings fixed." in task.last_reply

        if fresh_general.debounce_task and not fresh_general.debounce_task.done():
            fresh_general.debounce_task.cancel()
            await asyncio.gather(fresh_general.debounce_task, return_exceptions=True)
