"""Tests for live background-task status indicator and typing heartbeat."""

from __future__ import annotations

import asyncio
import datetime
import json
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from telegram.error import BadRequest, Forbidden, NetworkError, RetryAfter, TimedOut

from claude_tg.bg_status import (
    BgStatusIndicator,
    build_status_message,
    format_elapsed,
    is_active_headless_task,
)
from claude_tg.bot import ClaudeTelegramBot
from claude_tg.config import Config
from claude_tg.runner import BackgroundTask


class _Clock:
    def __init__(self, wall: float = 1_700_000_000.0, mono: float = 100.0):
        self.wall = wall
        self.mono = mono

    def time(self) -> float:
        return self.wall

    def monotonic(self) -> float:
        return self.mono

    def advance(self, seconds: float) -> None:
        self.wall += seconds
        self.mono += seconds


def _make_fake_task(
    tid: int = 900_000_001,
    *,
    chat_id: int = 12345,
    title: str = "Möva+: commit + migrations",
    has_topic: bool = False,
    is_task: bool = True,
    status: str = "working",
    status_note: str = "",
    current_activity: str = "pytest",
    is_processing: bool = True,
    deferred_task_done: bool = False,
    last_result_bg_tasks: int = 0,
    bg_task_ids: frozenset[str] = frozenset(),
    turn_started: float = 1_700_000_000.0,
    last_activity: float = 1_700_000_000.0,
):
    runner = SimpleNamespace(
        is_processing=is_processing,
        has_active_background_tasks=lambda: bool(bg_task_ids),
        active_background_task_ids=lambda: bg_task_ids,
        background_tasks=lambda: [BackgroundTask(i, kind="agent", started_at=0.0) for i in sorted(bg_task_ids)],
        bg_tasks_last_cleared_at=0.0,
    )
    return SimpleNamespace(
        chat_id=chat_id,
        thread_id=tid if is_task else None,
        is_task=is_task,
        has_topic=has_topic,
        title=title,
        status=status,
        status_note=status_note,
        current_activity=current_activity,
        activity_over=False,
        activity_since=0.0,
        deferred_task_done=deferred_task_done,
        deferred_done_since=0.0,
        last_result_bg_tasks=last_result_bg_tasks,
        turn_started=turn_started,
        last_activity=last_activity,
        runner=runner,
    )


def _make_fake_bot(next_msg_id: int = 101):
    counter = {"id": next_msg_id}

    async def _send_message(**kwargs):
        mid = counter["id"]
        counter["id"] += 1
        return SimpleNamespace(message_id=mid, **kwargs)

    return SimpleNamespace(
        send_message=AsyncMock(side_effect=_send_message),
        edit_message_text=AsyncMock(),
        delete_message=AsyncMock(),
        send_chat_action=AsyncMock(),
        pin_chat_message=AsyncMock(return_value=True),
        unpin_chat_message=AsyncMock(return_value=True),
    )


def _make_bot(tmp_path, *, chat_id: int = 964804554, allowed: str = ""):
    env = {
        "TELEGRAM_BOT_TOKEN": "123:abc",
        "TELEGRAM_CHAT_ID": str(chat_id),
        "TELEGRAM_ALLOWED_CHAT_IDS": allowed,
        "CLAUDE_WORK_DIR": str(tmp_path),
    }
    with patch.dict(os.environ, env, clear=False):
        cfg = Config()
    bot = ClaudeTelegramBot(cfg)
    bot._app = SimpleNamespace(bot=_make_fake_bot())
    return bot


class TestFormatting:
    def test_format_elapsed(self):
        assert format_elapsed(0) == "0s"
        assert format_elapsed(15.9) == "15s"
        assert format_elapsed(60) == "1m"
        assert format_elapsed(130) == "2m 10s"
        assert format_elapsed(3600) == "1h"
        assert format_elapsed(3905) == "1h 5m"

    def test_build_status_message_single_and_multiple(self):
        now = 1_700_000_130.0
        t1 = _make_fake_task(
            900_000_001,
            title="Möva+: commit + migrations",
            current_activity="pytest",
            turn_started=now - 130,
        )
        text, markup, _ = build_status_message([t1], now=now)
        assert text == "⚙️ Background: 1\n• Möva+: commit + migrations — pytest (2m 10s)"
        assert len(markup.inline_keyboard) == 1
        assert markup.inline_keyboard[0][0].text == "⏹ Stop"
        assert markup.inline_keyboard[0][0].callback_data == "stop_bg:900000001"

        t2 = _make_fake_task(
            900_000_002,
            title="claude-tg: background indicator",
            current_activity="Edit bot.py",
            turn_started=now - 15,
        )
        text2, markup2, _ = build_status_message([t1, t2], now=now)
        assert "⚙️ Background: 2" in text2
        assert "• Möva+: commit + migrations — pytest (2m 10s)" in text2
        assert "• claude-tg: background indicator — Edit bot.py (15s)" in text2
        assert len(markup2.inline_keyboard) == 1
        assert len(markup2.inline_keyboard[0]) == 2
        assert markup2.inline_keyboard[0][0].callback_data == "stop_bg:900000001"
        assert markup2.inline_keyboard[0][1].callback_data == "stop_bg:900000002"

    def test_build_status_message_deferred_subagents_and_truncation(self):
        now = 1_700_000_060.0
        t_bg = _make_fake_task(
            900_000_001,
            title="Subagent task",
            is_processing=False,
            deferred_task_done=True,
            bg_task_ids=frozenset({"bg1", "bg2"}),
            turn_started=now - 45,
        )
        text, _, _ = build_status_message([t_bg], now=now, now_mono=45.0)
        assert "waiting for 2 subagents (45s)" in text

        many = [
            _make_fake_task(
                900_000_000 + i,
                title=f"Very long task title number {i} " + "x" * 40,
                current_activity="Running step " + "y" * 60,
                turn_started=now - i,
            )
            for i in range(1, 80)
        ]
        long_text, long_markup, _ = build_status_message(many, now=now)
        assert len(long_text) <= 4000
        assert "… and " in long_text
        total_buttons = sum(len(row) for row in long_markup.inline_keyboard)
        assert total_buttons <= 6

    def test_is_active_headless_task_filters(self):
        assert is_active_headless_task(_make_fake_task(has_topic=False, is_processing=True)) is True
        assert is_active_headless_task(_make_fake_task(has_topic=False, is_processing=False, deferred_task_done=True)) is True
        assert is_active_headless_task(_make_fake_task(has_topic=False, is_processing=False, bg_task_ids=frozenset({"a"}))) is True
        assert is_active_headless_task(_make_fake_task(has_topic=True, is_processing=True)) is False
        assert is_active_headless_task(_make_fake_task(is_task=False, is_processing=True)) is False
        assert is_active_headless_task(_make_fake_task(has_topic=False, is_processing=False, status="idle")) is False
        assert is_active_headless_task(_make_fake_task(has_topic=False, is_processing=True, status="closed")) is False


    def test_time_of_a_turn_without_a_known_step_on_a_fresh_machine(self):
        """The monotonic clock starts with the computer: 40 s after that it says nothing about the task."""
        task = _make_fake_task(77, title="Task A", is_processing=True, current_activity="Read", turn_started=1000.0)
        assert not task.activity_since
        text, _, _ = build_status_message([task], now=1130.0, now_mono=40.0)
        assert text.endswith("(2m 10s)")


class TestBgStatusIndicator:
    @pytest.mark.asyncio
    async def test_create_no_duplicate_throttled_edit_and_autodelete(self, tmp_path):
        clock = _Clock()
        tasks: list = []
        state_path = tmp_path / "bg_status.json"
        indicator = BgStatusIndicator(
            chat_id=12345,
            get_tasks=lambda: tasks,
            state_path=state_path,
            edit_interval=6.0,
            typing_interval=4.5,
            time_fn=clock.time,
            monotonic_fn=clock.monotonic,
        )
        bot = _make_fake_bot(next_msg_id=501)

        # Idle: nothing sent
        await indicator.tick(bot)
        bot.send_message.assert_not_awaited()
        bot.send_chat_action.assert_not_awaited()

        # Non-headless topic task: ignored
        tasks.append(_make_fake_task(77, has_topic=True, is_processing=True, turn_started=clock.wall))
        await indicator.tick(bot)
        bot.send_message.assert_not_awaited()
        bot.send_chat_action.assert_not_awaited()

        # Add headless task -> silent status message created & persisted
        t1 = _make_fake_task(900_000_001, title="Task A", current_activity="Read", turn_started=clock.wall)
        tasks.append(t1)
        await indicator.tick(bot)
        bot.send_message.assert_awaited_once()
        kwargs = bot.send_message.await_args.kwargs
        assert kwargs["chat_id"] == 12345
        assert kwargs["disable_notification"] is True
        assert "⚙️ Background: 1" in kwargs["text"]
        assert "Task A" in kwargs["text"]
        assert kwargs["reply_markup"].inline_keyboard[0][0].callback_data == "stop_bg:900000001"
        assert indicator.message_id == 501
        assert indicator.pinned is True
        bot.pin_chat_message.assert_awaited_once_with(
            chat_id=12345,
            message_id=501,
            disable_notification=True,
        )
        assert json.loads(state_path.read_text(encoding="utf-8")) == {
            "chat_id": 12345,
            "message_id": 501,
            "pinned": True,
        }

        # Immediate repeat tick -> no duplicate send, no edit
        await indicator.tick(bot)
        bot.send_message.assert_awaited_once()
        bot.edit_message_text.assert_not_awaited()

        # Activity changes within edit_interval -> throttled (no edit yet)
        clock.advance(2.0)
        t1.current_activity = "Edit bot.py"
        await indicator.tick(bot)
        bot.edit_message_text.assert_not_awaited()

        # Past edit_interval -> single edit with updated activity & elapsed
        clock.advance(5.0)
        await indicator.tick(bot)
        bot.edit_message_text.assert_awaited_once()
        ek = bot.edit_message_text.await_args.kwargs
        assert ek["chat_id"] == 12345
        assert ek["message_id"] == 501
        assert "Edit bot.py" in ek["text"]
        assert "(7s)" in ek["text"]

        # Same content again even after edit_interval -> no edit (freeze clock wall)
        clock.mono += 10.0
        await indicator.tick(bot)
        bot.edit_message_text.assert_awaited_once()

        # Task finishes -> unpinned and auto-deleted immediately and state file removed
        t1.runner.is_processing = False
        t1.status = "done"
        await indicator.tick(bot)
        bot.unpin_chat_message.assert_awaited_once_with(chat_id=12345, message_id=501)
        bot.delete_message.assert_awaited_once_with(chat_id=12345, message_id=501)
        assert indicator.message_id is None
        assert indicator.pinned is False
        assert not state_path.exists()

    @pytest.mark.asyncio
    async def test_typing_heartbeat_respects_interval_main_busy_and_idle(self, tmp_path):
        clock = _Clock()
        main_busy = {"val": False}
        t1 = _make_fake_task(900_000_001, turn_started=clock.wall)
        tasks = [t1]
        indicator = BgStatusIndicator(
            chat_id=12345,
            get_tasks=lambda: tasks,
            is_main_busy=lambda: main_busy["val"],
            state_path=tmp_path / "bg_status.json",
            typing_interval=4.5,
            edit_interval=10.0,
            time_fn=clock.time,
            monotonic_fn=clock.monotonic,
        )
        bot = _make_fake_bot()

        await indicator.tick(bot)
        assert bot.send_chat_action.await_count == 1
        assert bot.send_chat_action.await_args.kwargs == {"chat_id": 12345, "action": "typing"}

        # Before 4.5s -> skipped
        clock.advance(2.0)
        await indicator.tick(bot)
        assert bot.send_chat_action.await_count == 1

        # Main chat busy -> skipped even past interval
        clock.advance(3.0)
        main_busy["val"] = True
        await indicator.tick(bot)
        assert bot.send_chat_action.await_count == 1

        # Main chat idle again -> fires
        main_busy["val"] = False
        await indicator.tick(bot)
        assert bot.send_chat_action.await_count == 2

        # Task stops -> typing stops immediately
        tasks.clear()
        clock.advance(10.0)
        await indicator.tick(bot)
        assert bot.send_chat_action.await_count == 2

    @pytest.mark.asyncio
    async def test_transient_errors_and_recreate_on_deleted_message(self, tmp_path):
        clock = _Clock()
        t1 = _make_fake_task(900_000_001, current_activity="step 1", turn_started=clock.wall)
        indicator = BgStatusIndicator(
            chat_id=12345,
            get_tasks=lambda: [t1],
            state_path=tmp_path / "bg_status.json",
            edit_interval=5.0,
            typing_interval=4.0,
            time_fn=clock.time,
            monotonic_fn=clock.monotonic,
        )
        bot = _make_fake_bot(next_msg_id=600)

        # Transient typing TimedOut and send TimedOut do not crash
        bot.send_chat_action.side_effect = TimedOut("typing timeout")
        bot.send_message.side_effect = TimedOut("send timeout")
        await indicator.tick(bot)
        assert indicator.message_id is None

        # Retry succeeds
        bot.send_chat_action.side_effect = None
        bot.send_message.side_effect = None
        bot.send_message.return_value = SimpleNamespace(message_id=600)
        await indicator.tick(bot)
        assert indicator.message_id == 600
        bot.pin_chat_message.assert_awaited_once_with(
            chat_id=12345, message_id=600, disable_notification=True
        )

        # Message is not modified -> treated cleanly, message_id preserved
        clock.advance(6.0)
        t1.current_activity = "step 2"
        bot.edit_message_text.side_effect = BadRequest("Message is not modified")
        await indicator.tick(bot)
        assert indicator.message_id == 600

        # RetryAfter (timedelta) backs off edits without crashing
        clock.advance(6.0)
        t1.current_activity = "step 3"
        bot.edit_message_text.side_effect = RetryAfter(datetime.timedelta(seconds=10))
        await indicator.tick(bot)
        assert indicator.message_id == 600
        calls_before_backoff = bot.edit_message_text.await_count
        clock.advance(3.0)
        t1.current_activity = "step 4"
        await indicator.tick(bot)
        assert bot.edit_message_text.await_count == calls_before_backoff

        # Message to edit not found -> clears id, next tick recreates & pins cleanly once
        clock.advance(10.0)
        bot.edit_message_text.side_effect = BadRequest("Message to edit not found")
        await indicator.tick(bot)
        assert indicator.message_id is None
        assert indicator.pinned is False

        bot.send_message.return_value = SimpleNamespace(message_id=601)
        bot.send_chat_action.side_effect = NetworkError("blip")
        await indicator.tick(bot)
        assert indicator.message_id == 601
        assert indicator.pinned is True
        bot.pin_chat_message.assert_awaited_with(
            chat_id=12345, message_id=601, disable_notification=True
        )
        assert bot.pin_chat_message.await_count == 2

    @pytest.mark.asyncio
    async def test_cleanup_stale_and_shutdown_message(self, tmp_path):
        state_path = tmp_path / "bg_status.json"
        state_path.write_text(json.dumps({"chat_id": 12345, "message_id": 777}), encoding="utf-8")
        indicator = BgStatusIndicator(
            chat_id=12345,
            get_tasks=lambda: [],
            state_path=state_path,
        )
        order: list[str] = []
        bot = _make_fake_bot()

        async def _unpin(**kwargs):
            order.append(f"unpin:{kwargs['message_id']}")
            return True

        async def _delete(**kwargs):
            order.append(f"delete:{kwargs['message_id']}")
            raise BadRequest("Message to delete not found")

        bot.unpin_chat_message.side_effect = _unpin
        bot.delete_message.side_effect = _delete

        gone = await indicator.cleanup_stale(bot)
        assert gone is True
        bot.unpin_chat_message.assert_awaited_once_with(chat_id=12345, message_id=777)
        bot.delete_message.assert_awaited_once_with(chat_id=12345, message_id=777)
        assert order == ["unpin:777", "delete:777"]
        assert not state_path.exists()

    @pytest.mark.asyncio
    async def test_unpin_before_delete_on_autodelete_and_cleanup_message(self, tmp_path):
        clock = _Clock()
        t1 = _make_fake_task(900_000_001, current_activity="step 1", turn_started=clock.wall)
        tasks = [t1]
        state_path = tmp_path / "bg_status.json"
        indicator = BgStatusIndicator(
            chat_id=12345,
            get_tasks=lambda: tasks,
            state_path=state_path,
            time_fn=clock.time,
            monotonic_fn=clock.monotonic,
        )
        events: list[str] = []
        bot = _make_fake_bot(next_msg_id=700)

        async def _unpin(**kwargs):
            events.append(f"unpin:{kwargs['message_id']}")
            return True

        async def _delete(**kwargs):
            events.append(f"delete:{kwargs['message_id']}")

        bot.unpin_chat_message.side_effect = _unpin
        bot.delete_message.side_effect = _delete

        # Create -> auto-delete when idle
        await indicator.tick(bot)
        assert indicator.message_id == 700
        tasks.clear()
        await indicator.tick(bot)
        assert events == ["unpin:700", "delete:700"]

        # Create -> cleanup_message during stop/restart
        events.clear()
        tasks.append(_make_fake_task(900_000_002, current_activity="step 2", turn_started=clock.wall))
        await indicator.tick(bot)
        assert indicator.message_id == 701
        gone = await indicator.cleanup_message(bot, timeout=2.0)
        assert gone is True
        assert events == ["unpin:701", "delete:701"]
        assert indicator.message_id is None
        assert indicator.pinned is False
        assert not state_path.exists()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "exc_factory",
        [
            lambda: Forbidden("Not enough rights to pin a message"),
            lambda: BadRequest("Chat_not_modified or cannot pin"),
            lambda: TimedOut("pin timeout"),
            lambda: RetryAfter(datetime.timedelta(seconds=12)),
        ],
    )
    async def test_pin_and_unpin_errors_are_graceful(self, tmp_path, exc_factory):
        clock = _Clock()
        t1 = _make_fake_task(900_000_001, current_activity="work", turn_started=clock.wall)
        tasks = [t1]
        state_path = tmp_path / "bg_status.json"
        indicator = BgStatusIndicator(
            chat_id=12345,
            get_tasks=lambda: tasks,
            state_path=state_path,
            edit_interval=5.0,
            time_fn=clock.time,
            monotonic_fn=clock.monotonic,
        )
        bot = _make_fake_bot(next_msg_id=800)
        bot.pin_chat_message.side_effect = exc_factory()

        # Status creation still succeeds even if pin fails
        await indicator.tick(bot)
        assert indicator.message_id == 800
        assert indicator.pinned is False
        assert json.loads(state_path.read_text(encoding="utf-8")) == {
            "chat_id": 12345,
            "message_id": 800,
            "pinned": False,
        }

        # Edits are NOT blocked even when pin raised RetryAfter
        clock.advance(6.0)
        t1.current_activity = "work 2"
        await indicator.tick(bot)
        bot.edit_message_text.assert_awaited_once()

        # Now test unpin raising the same error on idle auto-delete: delete still proceeds
        bot2 = _make_fake_bot(next_msg_id=810)
        clock.advance(20.0)
        ind2 = BgStatusIndicator(
            chat_id=12345,
            get_tasks=lambda: tasks,
            state_path=tmp_path / "bg_status_2.json",
            time_fn=clock.time,
            monotonic_fn=clock.monotonic,
        )
        await ind2.tick(bot2)
        assert ind2.pinned is True
        bot2.unpin_chat_message.side_effect = exc_factory()
        tasks.clear()
        await ind2.tick(bot2)
        bot2.unpin_chat_message.assert_awaited_once_with(chat_id=12345, message_id=810)
        bot2.delete_message.assert_awaited_once_with(chat_id=12345, message_id=810)
        assert ind2.message_id is None
        assert ind2.pinned is False

        # And cleanup_stale still deletes even when unpin raises
        stale_path = tmp_path / "stale.json"
        stale_path.write_text(
            json.dumps({"chat_id": 12345, "message_id": 820, "pinned": True}),
            encoding="utf-8",
        )
        bot3 = _make_fake_bot()
        bot3.unpin_chat_message.side_effect = exc_factory()
        ind3 = BgStatusIndicator(
            chat_id=12345,
            get_tasks=lambda: [],
            state_path=stale_path,
            time_fn=clock.time,
            monotonic_fn=clock.monotonic,
        )
        assert await ind3.cleanup_stale(bot3) is True
        bot3.unpin_chat_message.assert_awaited_once_with(chat_id=12345, message_id=820)
        bot3.delete_message.assert_awaited_once_with(chat_id=12345, message_id=820)
        assert not stale_path.exists()

    @pytest.mark.asyncio
    async def test_pin_retryafter_respects_backoff_without_blocking_updates(self, tmp_path):
        clock = _Clock()
        t1 = _make_fake_task(900_000_001, current_activity="step 1", turn_started=clock.wall)
        indicator = BgStatusIndicator(
            chat_id=12345,
            get_tasks=lambda: [t1],
            state_path=tmp_path / "bg_status.json",
            edit_interval=5.0,
            time_fn=clock.time,
            monotonic_fn=clock.monotonic,
        )
        bot = _make_fake_bot(next_msg_id=900)
        bot.pin_chat_message.side_effect = RetryAfter(datetime.timedelta(seconds=15))

        await indicator.tick(bot)
        assert indicator.message_id == 900
        assert indicator.pinned is False
        assert bot.pin_chat_message.await_count == 1

        # Simulate manual deletion + recreate within the 15s pin backoff:
        # message is recreated, pin_chat_message is NOT hammered during backoff
        clock.advance(6.0)
        t1.current_activity = "step 2"
        bot.edit_message_text.side_effect = BadRequest("Message to edit not found")
        await indicator.tick(bot)
        assert indicator.message_id is None

        bot.edit_message_text.side_effect = None
        bot.pin_chat_message.side_effect = None
        await indicator.tick(bot)
        assert indicator.message_id == 901
        assert indicator.pinned is False
        assert bot.pin_chat_message.await_count == 1

        # After backoff expires, a newly recreated message pins normally
        clock.advance(10.0)
        t1.current_activity = "step 3"
        bot.edit_message_text.side_effect = BadRequest("Message to edit not found")
        await indicator.tick(bot)
        await indicator.tick(bot)
        assert indicator.message_id == 902
        assert indicator.pinned is True
        assert bot.pin_chat_message.await_count == 2

    @pytest.mark.asyncio
    async def test_bot_without_pin_and_unpin_methods(self, tmp_path):
        clock = _Clock()
        t1 = _make_fake_task(900_000_001, current_activity="step 1", turn_started=clock.wall)
        tasks = [t1]
        state_path = tmp_path / "bg_status.json"
        indicator = BgStatusIndicator(
            chat_id=12345,
            get_tasks=lambda: tasks,
            state_path=state_path,
            time_fn=clock.time,
            monotonic_fn=clock.monotonic,
        )
        minimal_bot = SimpleNamespace(
            send_message=AsyncMock(return_value=SimpleNamespace(message_id=950)),
            edit_message_text=AsyncMock(),
            delete_message=AsyncMock(),
            send_chat_action=AsyncMock(),
        )
        await indicator.tick(minimal_bot)
        assert indicator.message_id == 950
        assert indicator.pinned is False

        tasks.clear()
        await indicator.tick(minimal_bot)
        minimal_bot.delete_message.assert_awaited_once_with(chat_id=12345, message_id=950)
        assert indicator.message_id is None

        state_path.write_text(
            json.dumps({"chat_id": 12345, "message_id": 951, "pinned": True}),
            encoding="utf-8",
        )
        assert await indicator.cleanup_stale(minimal_bot) is True
        minimal_bot.delete_message.assert_awaited_with(chat_id=12345, message_id=951)

    @pytest.mark.asyncio
    async def test_watcher_loop_runs_and_cancels_cleanly(self, tmp_path):
        t1 = _make_fake_task(900_000_001)
        indicator = BgStatusIndicator(
            chat_id=12345,
            get_tasks=lambda: [t1],
            state_path=tmp_path / "bg_status.json",
            poll_interval=10.0,
            edit_interval=10.0,
        )
        bot = _make_fake_bot(next_msg_id=888)
        watcher = asyncio.create_task(indicator.run(lambda: bot))
        await asyncio.sleep(0.05)
        assert indicator.message_id == 888
        watcher.cancel()
        with pytest.raises(asyncio.CancelledError):
            await watcher


    @pytest.mark.parametrize("edit_error", [None, BadRequest("Message can't be edited"), TimedOut()])
    async def test_message_too_old_to_delete_is_closed_instead(self, tmp_path, edit_error):
        """Bots cannot delete messages older than 48 h: the old "running: …" must not stay."""
        bot = _make_fake_bot()
        bot.delete_message = AsyncMock(side_effect=BadRequest("Message can't be deleted for everyone"))
        bot.edit_message_text = AsyncMock(side_effect=edit_error)
        indicator = BgStatusIndicator(chat_id=42, get_tasks=lambda: [], state_path=tmp_path / "s.json")

        assert await indicator._delete_message(bot, 42, 7) is True
        bot.edit_message_text.assert_awaited_once_with(
            chat_id=42, message_id=7, text="⚙️ Background: finished"
        )


class TestBotBgStatusIntegration:
    @pytest.mark.asyncio
    async def test_stop_bg_callback_cancels_headless_task_and_deletes_status(self, tmp_path):
        bot = _make_bot(tmp_path)
        bot._has_topics_enabled = False
        bot._schedule_debounce = AsyncMock()

        created = await bot.create_task("Long bg job", "Do work")
        tid = created["thread_id"]
        task = bot._find_task(tid)
        assert task is not None and not task.has_topic
        task.runner.is_processing = True
        task.runner.cancel = AsyncMock()
        task.runner.stop = AsyncMock()
        task.status = "working"
        task.turn_started = 1_700_000_000.0

        await bot._bg_status.tick(bot._app.bot)
        assert bot._bg_status.message_id is not None
        live_mid = bot._bg_status.message_id

        query = SimpleNamespace(
            data=f"stop_bg:{tid}",
            from_user=SimpleNamespace(id=964804554),
            message=SimpleNamespace(chat_id=964804554, message_id=live_mid),
            answer=AsyncMock(),
        )
        update = SimpleNamespace(callback_query=query)
        ctx = SimpleNamespace(bot=bot._app.bot)

        await bot.handle_stop_bg_callback(update, ctx)
        query.answer.assert_awaited_once()
        task.runner.cancel.assert_awaited_once()
        assert task.status == "closed"
        bot._app.bot.delete_message.assert_awaited_once_with(chat_id=964804554, message_id=live_mid)
        assert bot._bg_status.message_id is None

        # Pressing again after closed reports already stopped cleanly
        query2 = SimpleNamespace(
            data=f"stop_bg:{tid}",
            from_user=SimpleNamespace(id=964804554),
            message=SimpleNamespace(chat_id=964804554, message_id=live_mid),
            answer=AsyncMock(),
        )
        await bot.handle_stop_bg_callback(SimpleNamespace(callback_query=query2), ctx)
        query2.answer.assert_awaited_once_with("Task already stopped")

    @pytest.mark.asyncio
    async def test_stop_bg_callback_ignores_unauthorized_user(self, tmp_path):
        bot = _make_bot(tmp_path)
        bot._has_topics_enabled = False
        bot._schedule_debounce = AsyncMock()
        created = await bot.create_task("Protected", "Do work")
        tid = created["thread_id"]
        task = bot._find_task(tid)
        task.runner.is_processing = True
        task.runner.cancel = AsyncMock()

        query = SimpleNamespace(
            data=f"stop_bg:{tid}",
            from_user=SimpleNamespace(id=999999999),
            message=SimpleNamespace(chat_id=999999999, message_id=1),
            answer=AsyncMock(),
        )
        await bot.handle_stop_bg_callback(SimpleNamespace(callback_query=query), SimpleNamespace(bot=bot._app.bot))
        query.answer.assert_awaited_once()
        task.runner.cancel.assert_not_awaited()
        assert task.status != "closed"

    @pytest.mark.asyncio
    async def test_close_task_auto_deletes_status_message_when_last_headless_closes(self, tmp_path):
        bot = _make_bot(tmp_path)
        bot._has_topics_enabled = False
        bot._schedule_debounce = AsyncMock()

        created = await bot.create_task("Headless one", "Work")
        tid = created["thread_id"]
        task = bot._find_task(tid)
        task.runner.is_processing = True
        task.runner.cancel = AsyncMock()
        task.status = "working"

        await bot._bg_status.tick(bot._app.bot)
        mid = bot._bg_status.message_id
        assert mid is not None

        await bot.close_task(tid, chat_id=task.chat_id)
        await bot._bg_status.tick(bot._app.bot)
        bot._app.bot.delete_message.assert_awaited_once_with(chat_id=964804554, message_id=mid)
        assert bot._bg_status.message_id is None
