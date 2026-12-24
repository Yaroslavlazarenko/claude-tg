"""What the status message, /tasks and the task API say about a task, and that its messages and buttons work."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from claude_agent_sdk import TaskNotificationMessage, TaskStartedMessage
from telegram import Chat, InaccessibleMessage, Message
from telegram.error import BadRequest, Forbidden, RetryAfter, TimedOut

from claude_tg import bot_callbacks, bot_tasks
from claude_tg.bg_status import build_status_message
from claude_tg.bot import ClaudeTelegramBot
from claude_tg.config import Config
from claude_tg.formatter import format_tool_call
from claude_tg.runner import BackgroundTask, EventType, RunnerEvent
from claude_tg.session import _ChatSession

USER = 12345
GROUP = -1001234567890


class _Clock:
    """Stands in for the time module; stops at 1000 s."""

    def monotonic(self) -> float:
        return 1000.0

    def time(self) -> float:
        return 1_700_000_000.0

    def __getattr__(self, name):
        return getattr(time, name)


@pytest.fixture
def clock(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr("claude_tg.bg_status.time", clock)
    monkeypatch.setattr("claude_tg.session.time", clock)
    return clock


def _make_bot(tmp_path, *, allowed: str = "") -> ClaudeTelegramBot:
    env = {
        "TELEGRAM_BOT_TOKEN": "123:abc",
        "TELEGRAM_CHAT_ID": str(USER),
        "TELEGRAM_ALLOWED_CHAT_IDS": allowed,
        "CLAUDE_WORK_DIR": str(tmp_path),
    }
    with patch.dict(os.environ, env, clear=False):
        bot = ClaudeTelegramBot(Config())
    bot._app = SimpleNamespace(
        bot=SimpleNamespace(
            get_me=AsyncMock(return_value=SimpleNamespace(username="a_bot", has_topics_enabled=False)),
            create_forum_topic=AsyncMock(return_value=SimpleNamespace(message_thread_id=77)),
            edit_forum_topic=AsyncMock(),
            send_message=AsyncMock(),
        )
    )
    bot._schedule_debounce = AsyncMock()
    return bot


async def _make_task(bot, title: str = "Nightly build", **kwargs) -> _ChatSession:
    created = await bot.create_task(title, **kwargs)
    return bot._find_task(created["thread_id"], chat_id=created["chat_id"])


def _set_work(task, *work: BackgroundTask) -> None:
    task.runner.background_tasks = lambda: list(work)
    task.runner.has_active_background_tasks = lambda: bool(work)
    task.runner.active_background_task_ids = lambda: frozenset(t.task_id for t in work)


def _work(kind: str, description: str, *, age: float = 120, foreground: bool = False) -> BackgroundTask:
    return BackgroundTask(description, kind, description, foreground=foreground, started_at=1000.0 - age)


def _status_line(task) -> str:
    """What the status message says after the title."""
    text, _, _ = build_status_message([task])
    return text.partition(" — ")[2]


async def _tasks_reply(bot) -> str:
    reply = AsyncMock()
    update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=USER),
        effective_message=SimpleNamespace(message_thread_id=None, is_topic_message=False),
        message=SimpleNamespace(reply_text=reply),
    )
    await bot.cmd_tasks(update, SimpleNamespace())
    return reply.await_args.args[0]


BUILD = _work("shell", "Build the image")
SCAN = _work("agent", "Scan the repo", age=60)
LINT = 'Bash({"command": "npm run lint"})'


class TestWording:
    @pytest.mark.parametrize(
        ("work", "expected"),
        [
            ([_work("shell", "pytest -q")], "running: pytest -q (2m)"),
            (
                [_work("shell", "pytest -q"), _work("shell", "npm run dev", age=5)],
                "running 2 commands: pytest -q, npm run dev (2m)",
            ),
            ([SCAN], "waiting for subagent: Scan the repo (1m)"),
            ([_work("agent", "")], "waiting for subagent (2m)"),
            ([SCAN, _work("agent", "Read docs", age=5)], "waiting for 2 subagents: Scan the repo, Read docs (1m)"),
            ([BUILD, SCAN], "running: Build the image · waiting for 1 subagent (2m)"),
            ([_work("other", "Watch CI"), BUILD], "running 2 jobs: Watch CI, Build the image (2m)"),
            # Commands of a subagent are its own business
            ([SCAN, _work("shell", "grep TODO", foreground=True)], "waiting for subagent: Scan the repo (1m)"),
        ],
    )
    async def test_between_turns(self, tmp_path, clock, work, expected):
        task = await _make_task(_make_bot(tmp_path))
        task.status, task.deferred_task_done, task.last_result_bg_tasks = "working", True, len(work)
        _set_work(task, *work)
        assert _status_line(task) == expected

    @pytest.mark.parametrize(
        ("activity", "work", "expected"),
        [
            (LINT, [], "▶️ Bash: npm run lint (4s)"),
            # The CLI reports a foreground command too, 3 s late and with its description
            (LINT, [_work("shell", "Lint", age=1, foreground=True)], "▶️ Bash: npm run lint (4s)"),
            (LINT, [BUILD, SCAN], "▶️ Bash: npm run lint (4s; running: Build the image · waiting for 1 subagent)"),
            (
                LINT,
                [_work("shell", "Lint", age=1, foreground=True), _work("shell", "Test", age=1, foreground=True)],
                "running 2 commands: Lint, Test (1s)",
            ),
            (
                "subagent: Scan the repo",
                [_work("agent", "Scan the repo", age=4, foreground=True)],
                "waiting for subagent: Scan the repo (4s)",
            ),
            (  # a step of that subagent
                LINT,
                [_work("agent", "Fix lint", foreground=True), _work("shell", "Lint", age=1, foreground=True)],
                "▶️ Bash: npm run lint (4s; waiting for subagent: Fix lint)",
            ),
        ],
    )
    async def test_running_turn(self, tmp_path, clock, activity, work, expected):
        task = await _make_task(_make_bot(tmp_path))
        task.status, task.runner.is_processing = "working", True
        task.turn_started = clock.time() - 300
        task.current_activity = activity
        task.record_event("SUBAGENT" if activity.startswith("subagent") else "TOOL", activity)
        task.activity_since = 996.0
        _set_work(task, *work)
        assert _status_line(task) == expected

    async def test_finishing_up_when_all_work_is_over(self, tmp_path, clock):
        task = await _make_task(_make_bot(tmp_path))
        # last_result_bg_tasks counts the work at the end of the turn, two commands that are over by now
        task.status, task.deferred_task_done, task.last_result_bg_tasks = "working", True, 2
        task.deferred_done_since = 900.0
        task.runner._bg_tasks_last_cleared_at = 997.0
        _set_work(task)
        assert _status_line(task) == "finishing up (3s)"

    @pytest.mark.parametrize(
        ("steps", "work", "expected"),
        [
            # Claude reacts to the end of the background work
            ([], [], "finishing up (3s)"),
            ([], [BUILD], "running: Build the image (2m)"),
            # The task got another message and works on that
            (["USER"], [], "thinking… (0s)"),
            (["USER", "TOOL"], [], "▶️ Bash: npm run lint (0s)"),
            (["USER", "TOOL", "RESULT"], [], "thinking… (0s)"),
            (["USER", "TOOL", "RESULT"], [BUILD], "thinking… (0s; running: Build the image)"),
            # Steps of a background subagent show up as a turn as well
            (["TOOL"], [SCAN], "▶️ Bash: npm run lint (0s; waiting for subagent: Scan the repo)"),
            (["TOOL", "RESULT"], [SCAN], "waiting for subagent: Scan the repo (1m)"),
        ],
    )
    async def test_turns_after_the_main_turn(self, tmp_path, clock, steps, work, expected):
        task = await _make_task(_make_bot(tmp_path))
        task.status, task.deferred_task_done, task.runner.is_processing = "working", True, True
        task.deferred_done_since = 900.0
        task.runner._bg_tasks_last_cleared_at = 997.0
        task.turn_started = clock.time() - 2
        _set_work(task, *work)
        for kind in steps:
            task.current_activity = LINT if kind != "USER" else "thinking…"
            task.record_event(kind, "")
        assert _status_line(task) == expected

    async def test_needs_input_shows_the_question(self, tmp_path, clock):
        task = await _make_task(_make_bot(tmp_path))
        task.status, task.status_note, task.runner.is_processing = "needs_input", "Staging or prod?", True
        task.current_activity = "mcp__claude-tg__ask_user_with_buttons({})"
        _set_work(task, BUILD)
        assert _status_line(task).startswith("⏳ Staging or prod? (")

    @pytest.mark.parametrize(
        ("name", "args"),
        [
            ("Bash", {"command": "docker exec -w /app web pytest -q"}),
            ("Bash", {"description": "Say hi", "command": 'echo "hi (there)"\necho \\o/'}),
            ("Read", {"file_path": "/srv/app/services/tts_service.py"}),
            ("Grep", {"pattern": "def (get|set)_", "path": "src"}),
            ("mcp__github__list_issues", {"state": "open", "limit": 5}),
            ("ListMcpResources", {}),
        ],
    )
    async def test_tool_calls_look_as_in_the_chat(self, tmp_path, clock, name, args):
        task = await _make_task(_make_bot(tmp_path))
        task.status, task.runner.is_processing = "working", True
        shown = " ".join(format_tool_call(name, args).split())
        for activity in (f"{name}({json.dumps(args) if args else ''})", format_tool_call(name, args)):
            task.current_activity = activity
            assert _status_line(task).rpartition(" (")[0] == shown

    async def test_tool_call_that_was_cut_off(self, tmp_path, clock):
        task = await _make_task(_make_bot(tmp_path))
        task.status, task.runner.is_processing = "working", True
        command = "docker compose -f deploy/compose.yaml run --rm web pytest -q tests/unit"
        task.current_activity = f"Bash({json.dumps({'command': command})[:50]})"
        assert re.fullmatch(r"▶️ Bash: docker compose -f deploy/.*… \(\d+s\)", _status_line(task))
        # Cut right after a backslash
        task.current_activity = 'Grep({"pattern": "a\\\\\\)'
        assert "{" not in _status_line(task)

    async def test_long_descriptions_are_cut(self, tmp_path, clock):
        task = await _make_task(_make_bot(tmp_path))
        task.status, task.runner.is_processing = "working", True
        task.current_activity = f"Bash({json.dumps({'command': 'x' * 300})})"
        _set_work(task, _work("shell", "y" * 300), _work("shell", "z" * 300), SCAN)
        activity, _, beside = _status_line(task).partition(" (")
        assert len(activity) <= 60
        assert beside.startswith("0s; running 2 commands: yyy")
        assert beside.endswith("… · waiting for 1 subagent)")
        assert len(beside) <= 60 + len("0s; )")

    async def test_a_whole_turn(self, tmp_path):
        """The turn code, the runner's tracking and the status fit together."""
        bot = _make_bot(tmp_path)
        task = await _make_task(bot)
        runner = task.runner
        said = []

        async def look():
            line = _status_line(task)
            assert (await _tasks_reply(bot)).endswith(f"Nightly build — {line}")  # same wording
            said.append(re.sub(r"\d+s; | \(\d+s\)$", "", line))

        async def run(prompt):
            await look()
            command = {"command": "docker exec -w /app web pytest -q", "description": "Run the tests"}
            yield _tool_use("Bash", command, "toolu_1")
            await look()
            yield _tool_result("toolu_1", "10 passed")
            await look()
            build = {"command": "docker build .", "description": "Build the image", "run_in_background": True}
            yield _tool_use("Bash", build, "toolu_2")
            _task_started(runner, "bash_1", "toolu_2", "local_bash", "Build the image")
            yield _tool_result("toolu_2", "Command running in background with ID: bash_1")
            await look()
            yield RunnerEvent(type=EventType.RESULT, text="Building.", duration_ms=1000, num_turns=2, active_bg_tasks=1)

        runner.run = run
        task.buffer.append("Build it")
        await bot._process_buffer(SimpleNamespace(bot=bot._app.bot), task)
        await look()
        assert task.status == "working"  # not done while the build runs
        runner._track_background_task_message(
            TaskNotificationMessage(
                subtype="task_notification", data={}, task_id="bash_1", status="completed",
                output_file="", summary="", uuid="u2", session_id="s1", tool_use_id="toolu_2",
            )
        )
        await look()
        assert said == [
            "thinking…",
            "▶️ Bash: docker exec -w /app web pytest -q",
            "thinking…",
            "thinking… (running: Build the image)",
            "running: Build the image",
            "finishing up",
        ]


def _tool_use(name: str, args: dict, tool_id: str) -> RunnerEvent:
    return RunnerEvent(type=EventType.TOOL_USE, tool_name=name, tool_input=args, tool_id=tool_id)


def _tool_result(tool_id: str, text: str) -> RunnerEvent:
    return RunnerEvent(type=EventType.TOOL_RESULT, tool_id=tool_id, text=text)


def _task_started(runner, task_id: str, tool_id: str, task_type: str, description: str) -> None:
    runner._track_background_task_message(
        TaskStartedMessage(
            subtype="task_started", data={}, task_id=task_id, description=description,
            uuid="u1", session_id="s1", tool_use_id=tool_id, task_type=task_type,
        )
    )


class TestTaskLists:
    async def test_status_dict_lists_background_work(self, tmp_path, clock):
        task = await _make_task(_make_bot(tmp_path))
        assert "background" not in task.to_status_dict()
        _set_work(
            task,
            _work("shell", "npm run dev " + "x" * 300, age=75.9),
            _work("agent", "Scan the repo", age=3, foreground=True),
            _work("shell", "Lint", age=1, foreground=True),  # this one is the current activity
        )
        assert task.to_status_dict()["background"] == [
            {"kind": "shell", "description": ("npm run dev " + "x" * 300)[:200], "elapsed_seconds": 75},
            {"kind": "agent", "description": "Scan the repo", "elapsed_seconds": 3},
        ]

    async def test_tasks_command(self, tmp_path, clock):
        bot = _make_bot(tmp_path)
        waiting, asking, done = [await _make_task(bot, title) for title in ("Dev server", "Deploy", "Audit")]
        waiting.status, waiting.deferred_task_done = "working", True
        _set_work(waiting, _work("shell", "npm run dev"))
        asking.status, asking.status_note = "needs_input", "Staging or prod?"
        done.status = "done"
        assert (await _tasks_reply(bot)).splitlines()[1:] == [
            f"🔄 [bg #{waiting.thread_id}] Dev server — running: npm run dev (2m)",
            f"⏳ [bg #{asking.thread_id}] Deploy — Staging or prod?",
            f"✅ [bg #{done.thread_id}] Audit",
        ]

    async def test_tasks_command_fits_into_one_message(self, tmp_path):
        bot = _make_bot(tmp_path)
        for i in range(60):
            await _make_task(bot, f"Task {i} " + "x" * 100)
        reply = await _tasks_reply(bot)
        assert len(reply) <= 4096
        assert re.search(r"\n… and \d+ more$", reply)


@pytest.fixture
def retries(monkeypatch):
    """Let with_retry try once more, without a pause."""
    async def with_retry(call, *, what="", max_wait=60.0):
        try:
            return await call()
        except (TimedOut, RetryAfter):
            return await call()

    for module in (bot_tasks, bot_callbacks):
        monkeypatch.setattr(module, "with_retry", with_retry, raising=False)


class TestMessages:
    """Messages that must arrive are sent again after a rate limit or a network failure."""

    @pytest.mark.parametrize("status", ["needs_input", "done"])
    async def test_notifications(self, tmp_path, retries, status):
        bot = _make_bot(tmp_path)
        task = await _make_task(bot)
        bot._chats.clear()  # no main session that could pass it on
        send = bot._app.bot.send_message
        send.side_effect = [TimedOut(), None]
        await bot.update_task_status(task.thread_id, status, "All green")
        assert send.await_count == 2
        assert "All green" in send.await_args.kwargs["text"]
        assert send.await_args_list[0] == send.await_args_list[1]

    async def test_prompts_shown_in_a_topic(self, tmp_path, retries):
        bot = _make_bot(tmp_path, allowed=str(GROUP))
        send = bot._app.bot.send_message
        send.side_effect = [TimedOut(), None, RetryAfter(3), None]
        task = await _make_task(bot, prompt="Fix the bug")
        await bot.send_to_task(77, "Also check tests")
        assert [c.kwargs["text"] for c in send.await_args_list] == [
            "📌 Task: Fix the bug", "📌 Task: Fix the bug",
            "📨 From the main chat: Also check tests", "📨 From the main chat: Also check tests",
        ]
        assert task.buffer == ["Fix the bug", "Also check tests"]

    @pytest.mark.parametrize("hangs", [False, True])
    async def test_task_gets_its_prompt_when_telegram_is_down(self, tmp_path, monkeypatch, retries, hangs):
        monkeypatch.setattr(bot_tasks, "_TOPIC_MESSAGE_TIMEOUT", 0.01, raising=False)

        async def send_message(**kwargs):
            if hangs:
                await asyncio.Event().wait()
            raise TimedOut()

        bot = _make_bot(tmp_path, allowed=str(GROUP))
        bot._app.bot.send_message = send_message
        async with asyncio.timeout(2):
            task = await _make_task(bot, prompt="Fix the bug")
            await bot.send_to_task(77, "Also check tests")
        assert task.buffer == ["Fix the bug", "Also check tests"]
        assert bot._schedule_debounce.await_count == 2

    async def test_refused_message_is_still_an_error(self, tmp_path, retries):
        bot = _make_bot(tmp_path, allowed=str(GROUP))
        task = await _make_task(bot)
        bot._app.bot.send_message.side_effect = BadRequest("Message thread not found")
        with pytest.raises(BadRequest):
            await bot.send_to_task(77, "Also check tests")
        assert task.buffer == []


class TestForbiddenGroup:
    async def test_group_is_asked_once(self, tmp_path, caplog):
        bot = _make_bot(tmp_path, allowed=str(GROUP))
        create = bot._app.bot.create_forum_topic
        create.side_effect = Forbidden("Forbidden: bot was kicked from the supergroup chat")
        with caplog.at_level(logging.WARNING, logger="claude_tg.bot_tasks"):
            tasks = [await bot.create_task(f"Task {i}", "Go") for i in range(3)]
        create.assert_awaited_once_with(chat_id=GROUP, name="Task 0")
        assert len(caplog.records) == 1
        assert [(t["has_topic"], t["chat_id"]) for t in tasks] == [(False, USER)] * 3
        assert "bot was kicked" in tasks[0]["fallback_reason"]
        assert all(t["fallback_reason"] for t in tasks)
        # Only this group, and only this bot process
        create.side_effect = None
        assert (await bot.create_task("Other", chat_id=GROUP - 1))["has_topic"] is True
        assert (await _make_bot(tmp_path, allowed=str(GROUP)).create_task("Later"))["has_topic"] is True

    async def test_other_refusals_are_not_remembered(self, tmp_path):
        bot = _make_bot(tmp_path, allowed=str(GROUP))
        create = bot._app.bot.create_forum_topic
        create.side_effect = [BadRequest("Topic_title_invalid"), SimpleNamespace(message_thread_id=78)]
        assert (await bot.create_task("One"))["has_topic"] is False
        assert (await bot.create_task("Two"))["has_topic"] is True


def _press(data: str, message=None, *, answer_error: Exception | None = None, edit_error: Exception | None = None):
    """An update for a pressed inline button."""
    query = SimpleNamespace(
        data=data,
        from_user=SimpleNamespace(id=USER),
        message=message,
        answer=AsyncMock(side_effect=answer_error),
        edit_message_text=AsyncMock(side_effect=edit_error),
        edit_message_reply_markup=AsyncMock(side_effect=edit_error),
    )
    return SimpleNamespace(callback_query=query)


def _inaccessible(chat_id: int, message_id: int = 5):
    """A deleted or too old message, as python-telegram-bot reads it from the API (date 0)."""
    data = {"chat": {"id": chat_id, "type": "private" if chat_id > 0 else "supergroup"}, "message_id": message_id}
    return Message.de_json({**data, "date": 0}, None)


def _ask(bot, *options: str) -> Path:
    """A question of ask_user_with_buttons that waits for an answer."""
    path = bot._asking_queue_dir / "q1.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"question": "Where?", "options": options}), encoding="utf-8")
    return path


def _start_turn(chat, message_id: int = 0) -> AsyncMock:
    chat.runner.is_processing = True
    chat.runner.cancel = AsyncMock()
    if message_id:
        chat.stream = SimpleNamespace(_current_msg=SimpleNamespace(message_id=message_id), finalize=AsyncMock())
    return chat.runner.cancel


TOO_OLD = BadRequest("Query is too old and response timeout expired or query id is invalid")


class TestButtons:
    async def test_buttons_work_for_an_old_press(self, tmp_path):
        """Presses made while the bot was down arrive late, and Telegram refuses the answer."""
        bot = _make_bot(tmp_path)
        context = SimpleNamespace(bot=bot._app.bot)
        here = SimpleNamespace(chat_id=USER, message_id=5)

        cancel = _start_turn(bot._get_chat(USER))
        await bot.handle_cancel_callback(_press("claude_cancel", here, answer_error=TOO_OLD), context)
        cancel.assert_awaited_once()

        task = await _make_task(bot)
        _start_turn(task)
        await bot.handle_stop_bg_callback(_press(f"stop_bg:{task.thread_id}", here, answer_error=TOO_OLD), context)
        assert task.status == "closed"

        before = bot.get_tool_mode(USER)
        await bot.handle_tools_callback(_press(f"tools:toggle:{USER}", here, answer_error=TOO_OLD), context)
        assert bot.get_tool_mode(USER) != before

        question = _ask(bot, "Staging", "Prod")
        press = _press("askq:q1:1", here, answer_error=TOO_OLD)
        await bot._handle_asking_callback(press, context)
        assert json.loads(question.read_text(encoding="utf-8"))["answer"] == "Prod"
        press.callback_query.edit_message_text.assert_awaited_once()  # the buttons are gone

    async def test_long_toast_is_cut(self, tmp_path):
        """Telegram refuses more than 200 characters."""
        bot = _make_bot(tmp_path)
        _ask(bot, "x" * 300)
        press = _press("askq:q1:0", SimpleNamespace(chat_id=USER, message_id=5))
        await bot._handle_asking_callback(press, SimpleNamespace(bot=bot._app.bot))
        assert len(press.callback_query.answer.await_args.args[0]) == 200

    @pytest.mark.parametrize(
        "message", [None, InaccessibleMessage(Chat(USER, "private"), 5), _inaccessible(USER)]
    )
    async def test_stop_without_an_accessible_message(self, tmp_path, message):
        bot = _make_bot(tmp_path)
        cancel = _start_turn(bot._get_chat(USER))
        await bot.handle_cancel_callback(_press("claude_cancel", message), SimpleNamespace(bot=bot._app.bot))
        cancel.assert_awaited_once()

    async def test_stop_in_a_topic_spares_the_main_chat(self, tmp_path):
        """An inaccessible message does not say which topic it was in."""
        bot = _make_bot(tmp_path, allowed=str(GROUP))
        cancel_main = _start_turn(bot._get_chat(GROUP), message_id=4)
        cancel_task = _start_turn(await _make_task(bot), message_id=5)
        context = SimpleNamespace(bot=bot._app.bot)
        await bot.handle_cancel_callback(_press("claude_cancel", _inaccessible(GROUP, 5)), context)
        cancel_task.assert_awaited_once()
        cancel_main.assert_not_awaited()
        await bot.handle_cancel_callback(_press("claude_cancel", _inaccessible(GROUP, 4)), context)
        cancel_main.assert_awaited_once()

    @pytest.mark.parametrize(
        "error",
        [
            BadRequest("Message is not modified"),
            BadRequest("Message to edit not found"),
            TypeError("Cannot edit an inaccessible message"),
        ],
    )
    async def test_stop_when_nothing_runs(self, tmp_path, error):
        press = _press("claude_cancel", _inaccessible(USER), edit_error=error)
        await _make_bot(tmp_path).handle_cancel_callback(press, SimpleNamespace())
        press.callback_query.edit_message_text.assert_awaited_once_with("Nothing running.")

    async def test_typed_answer_is_asked_for_again(self, tmp_path, retries):
        bot = _make_bot(tmp_path)
        _ask(bot, "Staging")
        bot._app.bot.send_message.side_effect = [TimedOut(), None]
        press = _press("askq:q1:other", SimpleNamespace(chat_id=USER, message_id=5))
        await bot._handle_asking_callback(press, SimpleNamespace(bot=bot._app.bot))
        assert bot._app.bot.send_message.await_count == 2
        assert bot._get_chat(USER).waiting_text_for_askq == "q1"
