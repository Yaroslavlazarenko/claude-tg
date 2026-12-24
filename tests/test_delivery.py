"""Trouble with Telegram must neither lose an answer nor disturb the running turn.

The tests run on a clock that jumps over every pause, so they check the real timings at once.
"""
import asyncio
import itertools
import json
import logging
import os
import random
import re
import selectors
import stat
import time
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from telegram import Bot, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.error import BadRequest, Forbidden, NetworkError, RetryAfter, TimedOut

from claude_tg import stream as stream_mod
from claude_tg import subagent_stream, tg_send
from claude_tg.outbox import Outbox
from claude_tg.runner import EventType, RunnerEvent
from claude_tg.stream import TelegramStream
from claude_tg.turn_streams import _HeadlessStream, _LazyStream

pytestmark = pytest.mark.filterwarnings("ignore::telegram.warnings.PTBDeprecationWarning")

PRIVATE, GROUP = 42, -42  # drafts are used in private chats only
BUTTONS = InlineKeyboardMarkup([[InlineKeyboardButton("Cancel", callback_data="claude_cancel")]])


class Clock:
    now = 0.0

    class Selector(selectors.DefaultSelector):
        def select(self, timeout=None):
            assert timeout is not None, "deadlock: nobody will ever wake up"
            Clock.now += timeout
            return super().select(0)


@pytest.fixture
def run(monkeypatch):
    """Run a coroutine; pauses take no time, but the clock moves on."""
    Clock.now = 0.0
    monkeypatch.setattr(time, "monotonic", lambda: Clock.now)
    monkeypatch.setattr(time, "time", lambda: 1.7e9 + Clock.now)
    monkeypatch.setattr(stream_mod, "RICH_ENABLED", True)
    monkeypatch.setattr(stream_mod, "DRAFT_ENABLED", True)

    def run(coro):
        with asyncio.Runner(loop_factory=lambda: asyncio.SelectorEventLoop(Clock.Selector())) as runner:
            return runner.run(coro)

    return run


class FakeTelegram:
    """Bot that keeps the chat as the user sees it. `trouble` maps a call to the error it raises."""

    def __init__(self, trouble=lambda call: None, takes=0.0):
        self.trouble = trouble
        self.takes = takes  # seconds per call
        self.calls = []
        self.chat = {}  # message id -> text
        self.draft = ""

    async def _call(self, method, text="", message_id=None, **kwargs):
        nth = sum(c.method == method for c in self.calls) + 1
        call = SimpleNamespace(method=method, text=text, nth=nth, at=Clock.now, message_id=message_id, **kwargs)
        self.calls.append(call)
        await asyncio.sleep(self.takes)
        if (error := self.trouble(call)) is not None:
            raise error
        if message_id is not None and message_id not in self.chat:
            raise BadRequest("Message to edit not found")

    def _add(self, text):
        message = FakeMessage(self, 100 + sum(c.method.startswith("send") for c in self.calls))
        self.chat[message.message_id] = text
        return message

    async def do_api_request(self, method, api_kwargs):
        kwargs = dict(api_kwargs)
        text = kwargs.pop("rich_message")["markdown"]
        await self._call(method, text, thread=kwargs.pop("message_thread_id", None), format="rich", **kwargs)
        if method == "sendRichMessageDraft":
            self.draft = text
        elif method == "sendRichMessage":
            self.draft = ""
            self._add(text)
        else:
            self.chat[kwargs["message_id"]] = text

    async def send_message(self, chat_id, text, parse_mode=None, message_thread_id=None, **kwargs):
        await self._call("sendMessage", text, thread=message_thread_id, format=parse_mode or "plain", **kwargs)
        return self._add(text)

    async def edit_message_text(self, text, chat_id, message_id, parse_mode=None, **kwargs):
        await self._call("editMessageText", text, message_id, thread=None, format=parse_mode or "plain", **kwargs)
        self.chat[message_id] = text

    async def delete_message(self, chat_id, message_id):
        await self._call("deleteMessage", message_id=message_id, thread=None, format="plain")
        del self.chat[message_id]

    @property
    def messages(self):
        """Texts in the chat. How message_chain.py lays them out does not matter here."""
        return [re.sub(r"</?footer>", "", text).strip() for text in self.chat.values()]

    def times(self, *methods):
        return [c.at for c in self.calls if c.method in methods]


class FakeMessage:
    def __init__(self, bot, message_id):
        self.bot = bot
        self.message_id = message_id

    async def edit_text(self, text, **kwargs):
        await self.bot.edit_message_text(text, None, self.message_id, **kwargs)

    async def delete(self):
        await self.bot.delete_message(None, self.message_id)


LIVE = {PRIVATE: "sendRichMessageDraft", GROUP: "editMessageText"}  # how the running turn is shown


def down(until, error=NetworkError("no route")):
    """Telegram cannot be reached until that time."""
    return lambda call: error if call.at < until else None


def fails(method, *errors):
    """The first calls of a method fail with these errors; None lets a call pass."""
    return lambda call: errors[call.nth - 1] if call.method == method and call.nth <= len(errors) else None


def idle_tasks():
    return asyncio.all_tasks() - {asyncio.current_task()}


# --- with_retry -----------------------------------------------------------


def _failing_call(*errors):
    """Call that raises the errors one by one (the last one for good) and notes when it was made."""
    times = []

    async def call():
        times.append(Clock.now)
        error = errors[min(len(times), len(errors)) - 1]
        if error is not None:
            raise error
        return "sent"

    return call, times


@pytest.mark.parametrize("retry_after", [7, timedelta(seconds=7)])
def test_retry_waits_as_long_as_telegram_asks(run, monkeypatch, retry_after):
    if isinstance(retry_after, timedelta):
        monkeypatch.setenv("PTB_TIMEDELTA", "true")
    call, times = _failing_call(RetryAfter(retry_after), None)
    assert run(tg_send.with_retry(call)) == "sent"
    assert times[0] == 0 and 7 < times[1] <= 8


def test_retry_backs_off_and_gives_up_after_a_minute(run):
    last = TimedOut("last")
    call, times = _failing_call(*[NetworkError("x")] * 7, last)
    with pytest.raises(TimedOut) as caught:
        run(tg_send.with_retry(call))
    assert caught.value is last
    assert times == [0, 1, 3, 7, 15, 30, 45, 60]


@pytest.mark.parametrize("error", [BadRequest("Can't parse"), Forbidden("blocked"), ValueError("bug")])
def test_retry_raises_at_once_what_a_retry_cannot_fix(run, error):
    call, times = _failing_call(error, None)
    with pytest.raises(type(error)):
        run(tg_send.with_retry(call))
    assert times == [0]


def test_retry_does_not_start_a_wait_that_is_too_long(run):
    call, times = _failing_call(RetryAfter(61), None)
    with pytest.raises(RetryAfter):
        run(tg_send.with_retry(call))
    assert Clock.now == 0


def test_retry_counts_slow_calls_and_ends_with_patched_sleep(run, monkeypatch):
    async def timeout():
        await real_sleep(20)
        raise TimedOut()

    real_sleep = asyncio.sleep
    with pytest.raises(TimedOut):
        run(tg_send.with_retry(timeout))
    assert Clock.now < 80

    async def no_sleep(_):
        pass

    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    call, times = _failing_call(NetworkError("x"))
    with pytest.raises(NetworkError):
        run(tg_send.with_retry(call))
    assert len(times) == 8


# --- send_markdown --------------------------------------------------------


def _utf16_units(text):
    return len(text.encode("utf-16-le")) // 2


def _no_formatting(call):
    return BadRequest("Can't parse entities") if call.format != "plain" else None


def test_flood_control_keeps_the_format(run):
    tg = FakeTelegram(fails("sendRichMessage", RetryAfter(3), TimedOut()))
    run(tg_send.send_markdown(tg, PRIVATE, "| a | b |"))
    assert [c.method for c in tg.calls] == ["sendRichMessage"] * 3
    assert tg.messages == ["| a | b |"]


def test_rejected_format_falls_back_step_by_step(run):
    tg = FakeTelegram(_no_formatting)
    run(tg_send.send_markdown(tg, PRIVATE, "**hi**\n\n<footer>⏱ 1s</footer>"))
    assert [c.format for c in tg.calls] == ["rich", "HTML", "plain"]
    assert tg.messages == ["**hi**\n\n⏱ 1s"]


@pytest.mark.parametrize("line", ["word " * 11 + "word\n", "😀" * 60 + "\n", "x"])
def test_long_plain_text_is_split_and_complete(run, line):
    text = (line * 10_000)[:10_000].strip()
    tg = FakeTelegram(lambda call: _no_formatting(call) or (
        BadRequest("Message is too long") if _utf16_units(call.text) > 4096 else None))
    run(tg_send.send_markdown(tg, PRIVATE, text))
    assert len(tg.messages) >= 3
    joined = "".join(tg.messages)
    assert joined.replace("\n", "") == text.replace("\n", "")
    if "\n" in line:  # cut between lines, not inside
        assert all((m + "\n").endswith(line) for m in tg.messages[:-1])


def test_parts_that_arrived_are_not_sent_again(run):
    tg = FakeTelegram(lambda call: _no_formatting(call) or fails("sendMessage", *[None] * 2, RetryAfter(99))(call))
    with pytest.raises(RetryAfter) as caught:
        run(tg_send.send_markdown(tg, PRIVATE, "a" * 4096 + "b" * 100))
    assert tg.messages == ["a" * 4096]
    assert caught.value.unsent == "b" * 100


@pytest.mark.parametrize("message", ["Message thread not found", "Bad Request: TOPIC_DELETED"])
def test_deleted_topic_does_not_swallow_the_message(run, message):
    tg = FakeTelegram(lambda call: BadRequest(message) if call.thread else None)
    run(tg_send.send_markdown(tg, PRIVATE, "# Report", thread_id=77))
    assert [(c.thread, c.format) for c in tg.calls] == [(77, "rich"), (None, "rich")]
    first_line, _, rest = tg.messages[0].partition("\n\n")
    assert "deleted topic" in first_line and rest == "# Report"


def test_errors_of_the_real_library(monkeypatch):
    """The classification relies on how python-telegram-bot maps HTTP answers to exceptions."""
    pauses = []
    real_sleep = asyncio.sleep

    async def no_sleep(delay):
        pauses.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    answers = [
        ("429 Too Many Requests", {"ok": False, "description": "Too Many Requests", "parameters": {"retry_after": 5}}),
        ("502 Bad Gateway", b"<html>"),
        None,  # connection closed
        ("400 Bad Request", {"ok": False, "description": "Bad Request: message thread not found"}),
        ("404 Not Found", {"ok": False, "description": "Not Found"}),  # server without rich messages
        ("200 OK", {"ok": True, "result": {"message_id": 1, "date": 1, "chat": {"id": 42, "type": "private"}}}),
    ]
    requests = []

    async def handle(reader, writer):
        head = (await reader.readuntil(b"\r\n\r\n")).decode()
        length = next(int(h.split(":")[1]) for h in head.split("\r\n") if h.lower().startswith("content-length"))
        requests.append((head.split()[1].rsplit("/")[-1], (await reader.readexactly(length)).decode()))
        if (answer := answers[len(requests) - 1]) is not None:
            body = answer[1] if isinstance(answer[1], bytes) else json.dumps(answer[1]).encode()
            writer.write(f"HTTP/1.1 {answer[0]}\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body)
            await writer.drain()
        writer.close()

    async def body():
        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        async with server:
            port = server.sockets[0].getsockname()[1]
            bot = Bot("1:x", base_url=f"http://127.0.0.1:{port}/bot")
            bot._bot_initialized = True
            await tg_send.send_markdown(bot, PRIVATE, "hi", thread_id=77)
            await bot.shutdown()

    asyncio.run(body())
    assert [method for method, _ in requests] == ["sendRichMessage"] * 5 + ["sendMessage"]
    assert ["message_thread_id" in params for _, params in requests] == [True] * 4 + [False] * 2
    assert [p for p in pauses if p] == [5.5, 1, 2]


# --- Live view of a running turn ------------------------------------------


@pytest.mark.parametrize("chat_id", [PRIVATE, GROUP])
@pytest.mark.parametrize("error", [NetworkError("blip"), TimedOut(), RetryAfter(5)])
def test_failure_on_second_of_three_updates(run, chat_id, error):
    async def turn():
        failing = 3 if chat_id == PRIVATE else 2  # the first draft is sent by start()
        tg = FakeTelegram(lambda call: error if call.method == LIVE[chat_id] and call.nth == failing else None)
        s = TelegramStream(tg, chat_id, update_interval=0)
        await s.start()
        for part in ("one ", "two ", "three"):
            await s.push_text(part)
        await asyncio.sleep(6)
        shown = tg.draft if chat_id == PRIVATE else tg.messages[0]
        assert "one two three" in shown  # the next update shows the current state
        assert s.draft_mode is (chat_id == PRIVATE)
        await s.finalize(footer="⏱ 1s")
        assert tg.messages == ["one two three\n\n⏱ 1s"]
        assert not idle_tasks()
    run(turn())


@pytest.mark.parametrize("chat_id", [PRIVATE, GROUP])
def test_turn_starts_while_telegram_is_down(run, chat_id):
    async def turn():
        tg = FakeTelegram(down(until=20))
        s = TelegramStream(tg, chat_id)
        assert await s.start() is None
        await s.push_tool_call("▶️ Bash: make")
        await s.push_text("Built.")
        await asyncio.sleep(60)
        assert "Built." in (tg.draft if chat_id == PRIVATE else tg.messages[0])
        assert s.draft_mode is (chat_id == PRIVATE)
        await s.finalize()
        assert len(tg.messages) == 1 and "Built." in tg.messages[0]
    run(turn())


@pytest.mark.parametrize("chat_id", [PRIVATE, GROUP])
def test_live_updates_respect_retry_after(run, chat_id):
    async def turn():
        tg = FakeTelegram(fails(LIVE[chat_id], None, RetryAfter(30)))
        s = TelegramStream(tg, chat_id)
        await s.start()
        for i in range(60):
            await s.push_text(f"{i} ")
            await asyncio.sleep(1)
        times = tg.times(LIVE[chat_id])
        assert 30 <= times[2] - times[1] <= 32
        assert max(b - a for a, b in zip(times[2:], times[3:])) <= 3
        await s.finalize()
        assert tg.messages == [" ".join(map(str, range(60)))]
    run(turn())


@pytest.mark.parametrize("chat_id", [PRIVATE, GROUP])
def test_last_change_is_shown_without_further_events(run, chat_id):
    async def turn():
        tg = FakeTelegram()
        s = TelegramStream(tg, chat_id, update_interval=2)
        await s.start()
        await asyncio.sleep(3)
        await s.push_text("first ")
        await s.push_text("second ")
        await s.push_text("third")
        calls = len(tg.calls)
        assert "third" not in tg.calls[-1].text
        await asyncio.sleep(2.1)
        assert len(tg.calls) == calls + 1 and "first second third" in tg.calls[-1].text
        await s.push_text(" fourth")  # its delayed update must not come after the final message
        await s.finalize()
        assert not idle_tasks()
        assert tg.messages == ["first second third fourth"]
    run(turn())


@pytest.mark.parametrize("chat_id, period", [(PRIVATE, 10), (GROUP, 20)])
def test_running_tool_is_refreshed_without_events(run, chat_id, period):
    async def turn():
        tg = FakeTelegram()
        s = TelegramStream(tg, chat_id)
        s.chain.render_live = lambda *, draft: f"Bash {Clock.now - started:.0f}s"
        started = Clock.now
        await s.start()
        await s.push_tool_call("▶️ Bash: make")
        await asyncio.sleep(3)
        calls = len(tg.calls)
        await asyncio.sleep(120)
        times = [c.at for c in tg.calls[calls:]]
        assert abs(len(times) - 120 / period) <= 1
        assert {round(b - a) for a, b in zip(times, times[1:])} == {period}
        assert tg.calls[-1].text == f"Bash {times[-1] - started:.0f}s"
        await s.finalize()
    run(turn())


def test_unchanged_view_is_not_edited_again_but_a_draft_is_kept_alive(run):
    async def turn(chat_id):
        tg = FakeTelegram()
        s = TelegramStream(tg, chat_id, tool_mode="off")
        await s.start()
        await s.push_text("Let me look.")
        await asyncio.sleep(5)
        calls = len(tg.calls)
        await s.push_tool_result("")
        await asyncio.sleep(100)
        return len(tg.calls) - calls
    with patch("claude_tg.message_chain.MessageChain.render_live", lambda self, draft: self.render()):
        assert run(turn(GROUP)) == 0
        assert run(turn(PRIVATE)) >= 9


@pytest.mark.parametrize("chat_id", [PRIVATE, GROUP])
def test_slow_telegram_does_not_hold_up_the_turn(run, chat_id):
    async def turn():
        tg = FakeTelegram(down(until=1000, error=TimedOut()), takes=20)
        s = TelegramStream(tg, chat_id, update_interval=0)
        await s.start()
        for i in range(100):
            await s.push_text(f"{i}===MSG===")
            await s.push_tool_call("▶️ Bash: ls")
        assert Clock.now < 2
    run(turn())


@pytest.mark.parametrize("chat_id, method", [(PRIVATE, "sendRichMessage"), (GROUP, "editMessageText")])
def test_waiting_for_a_finished_message_does_not_hold_up_the_turn(run, chat_id, method):
    async def turn():
        tg = FakeTelegram(fails(method, RetryAfter(30)))
        s = TelegramStream(tg, chat_id, update_interval=0)
        await s.start()
        await s.push_text("one===MSG===two")
        for _ in range(50):
            await s.push_text(".")
        assert Clock.now < 1 and "one" not in tg.messages
        await s.push_text("===MSG===three")
        await s.finalize()  # with all three still waiting; each needs a message of its own
        assert tg.messages == ["one", "two" + "." * 50, "three"]
    run(turn())


def test_drafts_are_given_up_only_when_telegram_rejects_them(run):
    async def turn(error):
        tg = FakeTelegram(fails("sendRichMessageDraft", error))
        s = TelegramStream(tg, PRIVATE, reply_markup=BUTTONS)
        await s.start()
        await s.push_text("Text")
        await asyncio.sleep(9)
        draft_mode, live = s.draft_mode, tg.messages
        await s.finalize()
        assert tg.messages == ["Text"]
        return draft_mode, live
    assert run(turn(NetworkError("blip"))) == (True, [])
    assert run(turn(RetryAfter(4))) == (True, [])
    draft_mode, live = run(turn(BadRequest("Drafts are not available")))
    assert draft_mode is False and len(live) == 1 and "Text" in live[0]


def test_live_message_deleted_by_the_user_is_opened_again(run):
    async def turn():
        tg = FakeTelegram()
        s = TelegramStream(tg, GROUP)
        await s.start()
        tg.chat.clear()
        await s.push_text("Still here")
        await asyncio.sleep(10)
        assert len(tg.messages) == 1 and "Still here" in tg.messages[0]
        tg.chat.clear()
        await s.finalize()
        assert tg.messages == ["Still here"]
    run(turn())


def test_view_ends_with_a_turn_that_was_cancelled(run):
    async def turn():
        tg = FakeTelegram()
        s = TelegramStream(tg, PRIVATE)

        async def cancelled_turn():
            await s.start()
            await asyncio.sleep(1000)

        task = asyncio.create_task(cancelled_turn())
        await asyncio.sleep(35)
        assert tg.calls[-1].at >= 30
        task.cancel()
        await asyncio.sleep(1000)
        assert tg.calls[-1].at <= 40 and not idle_tasks()
    run(turn())


@pytest.mark.parametrize("error", [NetworkError("down"), RetryAfter(3), Forbidden("blocked"), BadRequest("no")])
def test_streams_never_raise(run, error):
    async def turn():
        tg = FakeTelegram(lambda call: error)
        for s in (
            TelegramStream(tg, PRIVATE), TelegramStream(tg, GROUP), _HeadlessStream(tg, PRIVATE),
            _LazyStream(lambda: TelegramStream(tg, GROUP), tg, GROUP),
        ):
            await s.start()
            await s.set_model("model-a")
            await s.push_tool_call("▶️ Bash: ls")
            await s.tool_done()
            await s.push_notice("Context compacted")
            await s.new_text_block()
            await s.push_text("a===MSG===b" + "c" * 5000)
            await s.push_tool_result("result")
            await s.set_tool_mode("full", reply_markup=BUTTONS)
            await s.start_new_message()
            await s.push_text("end")
            await s.finalize(footer="⏱ 1s")
            await s.finalize(cancelled=True)
        assert not idle_tasks()
    run(turn())


def test_lazy_stream_opens_with_everything_that_came_before_the_text(run):
    async def turn():
        tg = FakeTelegram()
        s = _LazyStream(lambda: TelegramStream(tg, GROUP, tool_mode="full"), tg, GROUP)
        await s.set_model("model-a")
        for i in range(20):
            await s.push_tool_call(f"▶️ Bash: step {i}")
            await s.tool_done()
        await asyncio.sleep(100)
        assert tg.calls == []
        await s.push_text("Done.")
        chain = s._real.chain
        assert (chain.model, chain.tool_count, chain.activity) == ("model-a", 20, "")
        await s.finalize()
        assert len(tg.messages) == 1
        assert "step 19" in tg.messages[0] and "Done." in tg.messages[0]
    run(turn())


@pytest.mark.parametrize("chat_id", [PRIVATE, GROUP])
@pytest.mark.parametrize("lazy", [False, True])
def test_message_that_holds_only_a_notice_is_delivered(run, chat_id, lazy):
    """The answer to /compact, or an error before any text."""
    async def turn():
        tg = FakeTelegram()
        s = TelegramStream(tg, chat_id)
        if lazy:
            s = _LazyStream(lambda: TelegramStream(tg, chat_id), tg, chat_id)
        await s.start()
        await s.push_notice("❌ Error: out of credit")
        await s.finalize(footer="⏱ 1s")
        assert len(tg.messages) == 1 and "❌ Error: out of credit" in tg.messages[0]
        await s.push_notice("too late")
        assert len(tg.messages) == 1 and not idle_tasks()
    run(turn())


def test_silent_self_started_turn_leaves_nothing(run):
    async def turn():
        tg = FakeTelegram()
        s = _LazyStream(lambda: TelegramStream(tg, GROUP), tg, GROUP)
        await s.push_tool_call("▶️ Bash: ls")
        await s.push_text("---")
        await s.finalize(footer="⏱ 1s")
        assert tg.messages == []
    run(turn())


# --- Final answer ---------------------------------------------------------


@pytest.mark.parametrize("chat_id", [PRIVATE, GROUP])
@pytest.mark.parametrize("errors", [[RetryAfter(7), RetryAfter(12)], [NetworkError("x")] * 5, [TimedOut()]])
def test_final_answer_is_retried(run, chat_id, errors):
    async def turn():
        tg = FakeTelegram()
        s = TelegramStream(tg, chat_id, reply_markup=BUTTONS)
        await s.start()
        await s.push_text("**Answer**")
        await asyncio.sleep(5)
        method = "sendRichMessage" if chat_id == PRIVATE else "editMessageText"
        before = len(tg.times(method))
        tg.trouble = fails(method, *[None] * before, *errors)
        await s.finalize(footer="⏱ 1s")
        assert tg.messages == ["**Answer**\n\n⏱ 1s"]
        final = tg.calls[-1]
        assert final.format == "rich" and not getattr(final, "reply_markup", None)
        assert len(tg.times(method)) == before + len(errors) + 1
        assert not idle_tasks()
    run(turn())


@pytest.mark.parametrize("lost", ["never opened", "deleted", "cannot be edited"])
def test_final_answer_without_a_live_message(run, lost):
    async def turn():
        tg = FakeTelegram(down(until=100) if lost == "never opened" else lambda call: None)
        s = TelegramStream(tg, GROUP)
        await s.start()
        await s.push_text("Answer")
        if lost == "never opened":
            tg.trouble = lambda call: None
        elif lost == "deleted":
            tg.chat.clear()
        else:
            tg.trouble = lambda call: BadRequest("Message can't be edited") if call.method == "editMessageText" else None
        await s.finalize()
        assert tg.messages == ["Answer"]
    run(turn())


def test_message_too_long_for_an_edit_is_replaced(run):
    async def turn():
        tg = FakeTelegram()
        s = TelegramStream(tg, GROUP)
        await s.start()
        tg.trouble = lambda call: _no_formatting(call) or (
            BadRequest("Message is too long") if _utf16_units(call.text) > 4096 else None)
        await s.push_text("😀" * 3000)
        await s.finalize()
        assert "".join(tg.messages) == "😀" * 3000
    run(turn())


@pytest.mark.parametrize("chat_id", [PRIVATE, GROUP])
def test_deleted_topic_during_the_turn(run, chat_id):
    async def turn():
        tg = FakeTelegram()
        s = TelegramStream(tg, chat_id, message_thread_id=77)
        await s.start()
        await s.push_text("Report")
        tg.chat.clear()
        tg.trouble = lambda call: BadRequest("Message thread not found") if call.thread else None
        await asyncio.sleep(120)
        assert len(tg.calls) < 20  # it does not try every two seconds
        await s.finalize()
        assert len(tg.messages) == 1
        assert "deleted topic" in tg.messages[0] and tg.messages[0].endswith("Report")
    run(turn())


@pytest.mark.parametrize("chat_id", [PRIVATE, GROUP])
def test_long_answer_arrives_completely_and_in_order(run, chat_id):
    async def turn():
        text = "".join(f"line {i:04}\n" for i in range(1500))
        tg = FakeTelegram(lambda call: RetryAfter(2) if call.nth % 3 == 0 else None)
        s = TelegramStream(tg, chat_id, update_interval=0)
        await s.start()
        for i in range(0, len(text), 700):
            await s.push_text(text[i:i + 700])
        await s.finalize(footer="⏱ 1s")
        assert len(tg.messages) == 4
        assert "\n".join(m.strip("\n") for m in tg.messages) == f"{text}\n⏱ 1s"
        assert all(len(m) <= 3900 for m in tg.messages)
    run(turn())


def test_answer_that_came_at_once_is_split_too(run):
    async def turn():
        tg = FakeTelegram()
        s = TelegramStream(tg, PRIVATE)
        await s.push_text("x" * 9000)
        await s.finalize()
        assert [len(m) for m in tg.messages] == [3800, 3800, 1400]
    run(turn())


@pytest.mark.parametrize("chat_id", [PRIVATE, GROUP])
def test_cancel_is_quick_and_final(run, chat_id):
    async def turn():
        tg = FakeTelegram(takes=0.1)
        s = TelegramStream(tg, chat_id)
        await s.start()
        await s.push_text("Half an ans")
        await asyncio.sleep(5)
        tg.trouble = down(until=Clock.now + 30)
        pressed = Clock.now
        await s.finalize(cancelled=True)
        assert Clock.now - pressed <= 6  # the update handler is not blocked for a minute
        await s.push_text("wer")
        await s.push_text("===MSG===more")
        await s.finalize(footer="⏱ 1s")  # the turn loop ends as well
        assert tg.messages == ["🛑 Cancelled\n\nHalf an ans"]
        assert not idle_tasks()
    run(turn())


@pytest.mark.parametrize("chat_id", [PRIVATE, GROUP])
@pytest.mark.parametrize("text", ["---", ""])
def test_nothing_to_say_leaves_nothing_in_the_chat(run, chat_id, text):
    async def turn():
        tg = FakeTelegram()
        s = TelegramStream(tg, chat_id)
        await s.start()
        await s.push_text(text)
        await asyncio.sleep(3)
        await s.finalize(footer="⏱ 1s")
        assert tg.messages == [] and not idle_tasks()
    run(turn())


# --- Outbox ---------------------------------------------------------------


@pytest.fixture
def box(tmp_path):
    return Outbox(tmp_path / "data" / "outbox.json")


async def _work(box, tg, seconds):
    """Let the outbox loop run for a while."""
    task = asyncio.create_task(box.run(lambda: tg))
    await asyncio.sleep(seconds)
    task.cancel()
    await asyncio.wait({task})


@pytest.mark.parametrize("chat_id", [PRIVATE, GROUP])
def test_answer_waits_in_the_outbox_until_telegram_is_back(run, box, chat_id):
    async def turn():
        tg = FakeTelegram()
        s = TelegramStream(tg, chat_id, reply_markup=BUTTONS, outbox=box)
        await s.start()
        await s.push_text("Answer")
        await asyncio.sleep(5)
        tg.trouble = down(until=Clock.now + 3600)
        started = Clock.now
        await s.finalize(footer="⏱ 1s")
        assert 30 < Clock.now - started < 70
        assert box.pending(chat_id) and not idle_tasks()
        await _work(box, tg, 4000)
        # In a group the stale live message with its buttons is gone too
        assert tg.messages == ["Answer\n\n⏱ 1s"]
        assert tg.calls[-1].at - started < 3600 + 301
        assert not box.pending(chat_id) and not box.path.exists()
    run(turn())


@pytest.mark.parametrize("chat_id", [PRIVATE, GROUP])
def test_answer_is_on_disk_while_it_is_retried(run, box, chat_id):
    """A restart in that minute must not lose it."""
    tg = FakeTelegram()

    async def turn():
        s = TelegramStream(tg, chat_id, outbox=box)
        await s.start()
        await s.push_text("Half ")
        await asyncio.sleep(5)
        tg.trouble = lambda call: RetryAfter(40)
        await s.push_text("and half")
        asyncio.create_task(s.finalize())
        await asyncio.sleep(10)
        assert "Half and half" not in tg.messages
    run(turn())  # the loop ends here, like the process
    tg.trouble = lambda call: None
    run(_work(Outbox(box.path), tg, 1))
    assert tg.messages == ["Half and half"]


@pytest.mark.parametrize("chat_id", [PRIVATE, GROUP])
def test_parts_that_still_wait_for_their_turn_survive_a_restart(run, box, chat_id):
    tg = FakeTelegram()

    async def turn():
        s = TelegramStream(tg, chat_id, outbox=box)
        await s.start()
        tg.trouble = lambda call: RetryAfter(40)
        await s.push_text("one===MSG===two===MSG===three")
        asyncio.create_task(s.finalize())
        await asyncio.sleep(10)
    run(turn())
    tg.trouble = lambda call: None
    run(_work(Outbox(box.path), tg, 1))
    assert tg.messages == ["one", "two", "three"]


def test_filled_outbox_survives_a_restart(run, box):
    box.put(chat_id=PRIVATE, text="first 😀", thread_id=77)
    box.put(chat_id=PRIVATE, text="second")
    assert stat.S_IMODE(os.stat(box.path).st_mode) == 0o600
    assert os.listdir(box.path.parent) == ["outbox.json"]

    tg = FakeTelegram()
    again = Outbox(box.path)
    run(_work(again, tg, 1))
    assert [(c.text, c.thread) for c in tg.calls] == [("first 😀", 77), ("second", None)]
    assert not box.path.exists() and not again.pending(PRIVATE)


@pytest.mark.parametrize("content", ["{broken", '[{"chat_id": 42}]', '{"a": 1}', "[1]", b"\xff\xfe\x00"])
def test_corrupt_outbox_is_set_aside(run, box, caplog, content):
    box.path.parent.mkdir()
    box.path.write_bytes(content if isinstance(content, bytes) else content.encode())
    fresh = Outbox(box.path)
    assert "corrupt" in caplog.text
    assert not box.path.exists() and len(os.listdir(box.path.parent)) == 1
    fresh.put(chat_id=PRIVATE, text="next")
    tg = FakeTelegram()
    run(_work(Outbox(box.path), tg, 1))
    assert tg.messages == ["next"]


def test_unwritable_outbox_still_delivers(run, tmp_path, caplog):
    (tmp_path / "data").write_text("a file where the directory should be")
    box = Outbox(tmp_path / "data" / "outbox.json")

    async def turn():
        tg = FakeTelegram(down(until=100))
        s = TelegramStream(tg, PRIVATE, outbox=box)
        await s.push_text("Answer")
        await s.finalize()
        assert "Cannot save the outbox" in caplog.text
        await _work(box, tg, 600)
        assert tg.messages == ["Answer"]
    run(turn())


@pytest.mark.parametrize("chat_id", [PRIVATE, GROUP])
def test_new_answer_does_not_overtake_queued_ones(run, box, chat_id):
    async def turn():
        box.put(chat_id=chat_id, text="old 1")
        box.put(chat_id=chat_id, text="old 2")
        tg = FakeTelegram()
        s = TelegramStream(tg, chat_id, outbox=box)
        await s.start()
        await s.push_text("new")
        await asyncio.sleep(5)
        await s.finalize()
        assert "old 1" not in tg.messages
        await _work(box, tg, 1)
        assert tg.messages == ["old 1", "old 2", "new"]
    run(turn())


@pytest.mark.parametrize("chat_id", [PRIVATE, GROUP])
def test_next_turn_does_not_overtake_the_rest_of_a_cancelled_one(run, box, chat_id):
    async def turns():
        tg = FakeTelegram()
        loop = asyncio.create_task(box.run(lambda: tg))
        s = TelegramStream(tg, chat_id, outbox=box)
        await s.start()
        tg.trouble = down(until=Clock.now + 20)
        await s.push_text("one===MSG===two===MSG===three")
        await s.finalize(cancelled=True)  # returns although nothing is delivered yet
        s = TelegramStream(tg, chat_id, outbox=box)
        await s.start()
        await s.push_text("next")
        await s.finalize()
        await asyncio.sleep(100)
        assert tg.messages == ["one", "two", "🛑 Cancelled\n\nthree", "next"]
        loop.cancel()
    run(turns())


def test_live_message_is_not_opened_above_an_answer_that_waits(run, box):
    async def turn():
        tg = FakeTelegram()
        loop = asyncio.create_task(box.run(lambda: tg))
        s = TelegramStream(tg, GROUP, outbox=box)
        await s.start()
        tg.trouble = lambda call: RetryAfter(200) if call.text == "one" and call.at < 200 else None
        await s.push_text("one===MSG===two")
        await asyncio.sleep(100)
        assert not any("two" in m for m in tg.messages)
        await asyncio.sleep(200)
        await s.finalize()
        assert tg.messages == ["one", "two"]
        loop.cancel()
    run(turn())


@pytest.mark.parametrize("text", ["", "Answer"])
def test_stale_live_message_is_deleted_after_an_outage(run, box, text):
    async def turn():
        tg = FakeTelegram()
        s = TelegramStream(tg, GROUP, outbox=box, reply_markup=BUTTONS)
        await s.start()
        await s.push_text(text)
        await asyncio.sleep(5)
        live, = tg.chat
        tg.trouble = lambda call: NetworkError("x")
        await s.finalize()
        box.put(chat_id=GROUP, text="next")
        tg.trouble = lambda call: NetworkError("x") if call.method == "deleteMessage" else None
        await _work(box, tg, 60)
        assert live in tg.chat and tg.messages[-1] == "next"  # which did not wait for the deletion
        tg.trouble = lambda call: None
        await _work(Outbox(box.path), tg, 1)
        assert live not in tg.chat and tg.messages == [text, "next"][not text:]
        assert not box.path.exists()
    run(turn())


@pytest.mark.parametrize("seed", range(40))
def test_random_trouble_neither_loses_nor_reorders_anything(run, box, seed):
    """Random turns, errors and outages, and a restart at the end: every word reaches the chat, in order."""
    rnd = random.Random(seed)
    chat_id = rnd.choice([PRIVATE, GROUP])
    errors = [NetworkError("x"), TimedOut(), RetryAfter(1), RetryAfter(30), RetryAfter(100)]
    rate, outage = rnd.choice([0, 0.1, 0.5]), rnd.choice([0, 30, 300])
    tg = FakeTelegram(
        lambda call: rnd.choice(errors) if rnd.random() < rate or 20 < call.at < 20 + outage else None, takes=0.1
    )
    words = itertools.count()

    async def turns():
        asyncio.create_task(box.run(lambda: tg))
        for _ in range(3):
            s = TelegramStream(tg, chat_id, update_interval=rnd.choice([0, 2]), outbox=box)
            await s.start()
            for _ in range(rnd.randint(1, 15)):
                await s.push_text("".join(f"w{next(words)} " for _ in range(rnd.choice([1, 5, 400]))))
                await s.push_text(rnd.choice(["", "===MSG==="]))
                await s.push_tool_call("▶️ Bash: ls")
                await asyncio.sleep(rnd.choice([0, 1, 30]))
            await asyncio.wait({asyncio.create_task(s.finalize())}, timeout=rnd.choice([None, 1, 10]))

    run(turns())
    tg.trouble = lambda call: None
    run(_work(Outbox(box.path), tg, 10))
    seen = list(dict.fromkeys(int(w) for m in tg.messages for w in re.findall(r"w(\d+)", m)))
    assert seen == list(range(next(words)))


def test_new_answer_makes_the_outbox_try_at_once(run, box):
    async def turn():
        tg = FakeTelegram(down(until=1000))
        loop = asyncio.create_task(box.run(lambda: tg))
        box.put(chat_id=PRIVATE, text="old")
        await asyncio.sleep(1000)
        tg.calls.clear()
        s = TelegramStream(tg, PRIVATE, outbox=box)
        await s.push_text("new")
        await s.finalize()
        await asyncio.sleep(1)
        assert tg.messages == ["old", "new"]
        loop.cancel()
    run(turn())


def test_outbox_waits_as_long_as_telegram_asks(run, box):
    async def turn():
        tg = FakeTelegram(fails("sendRichMessage", RetryAfter(400)))
        loop = asyncio.create_task(box.run(lambda: tg))
        box.put(chat_id=PRIVATE, text="one")
        await asyncio.sleep(10)
        box.put(chat_id=PRIVATE, text="two")
        await asyncio.sleep(500)
        assert tg.messages == ["one", "two"]
        assert 400 < tg.calls[1].at < 402
        loop.cancel()
    run(turn())


def test_trouble_in_one_chat_does_not_stop_another(run, box):
    async def turn():
        tg = FakeTelegram(lambda call: NetworkError("x") if call.chat_id == 1 else None)
        for chat_id, text in ((1, "a"), (1, "b"), (2, "c"), (2, "d")):
            box.put(chat_id=chat_id, text=text)
        await _work(box, tg, 60)
        assert tg.messages == ["c", "d"]
        assert {c.text for c in tg.calls if c.chat_id == 1} == {"a"}
    run(turn())


def test_rejected_answer_does_not_block_the_chat(run, box):
    """One text that Telegram does not take must not hold back every later answer for two days."""
    async def turn():
        def trouble(call):
            return BadRequest("Topic_closed") if call.thread and Clock.now < 7000 else None
        tg = FakeTelegram(trouble)
        box.put(chat_id=PRIVATE, text="to a closed topic", thread_id=77)
        await _work(box, tg, 1)
        s = TelegramStream(tg, PRIVATE, outbox=box)
        await s.push_text("next")
        await s.finalize()
        assert tg.messages == ["next"]
        await _work(box, tg, 12000)
        assert tg.messages == ["next", "to a closed topic"]
        assert len(tg.calls) < 40
    run(turn())


@pytest.mark.parametrize("error, hours", [(NetworkError("x"), 48), (Forbidden("bot was blocked by the user"), 0)])
def test_outbox_gives_up_with_an_error_in_the_log(run, box, caplog, error, hours):
    async def turn():
        tg = FakeTelegram(lambda call: error)
        box.put(chat_id=PRIVATE, text="Answer")
        await _work(box, tg, max(hours * 3600 - 10, 0) + 1)
        assert box.pending(PRIVATE) is bool(hours)
        assert not [r for r in caplog.records if r.levelno >= logging.ERROR] or not hours
        await _work(box, tg, 900)
        assert not box.pending(PRIVATE) and not box.path.exists()
        assert [r.levelname for r in caplog.records if "given up" in r.message] == ["ERROR"]
    run(turn())


def test_plain_text_is_sent_as_it_is(run, box):
    """For messages that are not from Claude, e.g. those posted to the local API."""
    text = ("a_b *c* `d` <footer>e</footer> &#42;\n" * 300).strip()

    async def turn():
        tg = FakeTelegram(down(until=100))
        box.put(chat_id=PRIVATE, text=text, plain=True)
        box.put(chat_id=PRIVATE, text="second", plain=True)
        await _work(box, tg, 10)
        await _work(Outbox(box.path), tg, 600)  # after a restart
        *parts, second = tg.chat.values()
        complete = "\n".join(parts) == text  # not in the assert: pytest takes minutes to compare such texts
        assert second == "second" and complete
        assert len(parts) == 3 and all(_utf16_units(part) <= 4096 for part in parts)
        assert {c.format for c in tg.calls} == {"plain"}
    run(turn())


def test_rest_of_a_plain_fallback_is_not_read_as_markdown_again(run, box):
    async def turn():
        tg = FakeTelegram(lambda call: _no_formatting(call) or fails("sendMessage", *[None] * 2, NetworkError("x"))(call))
        box.put(chat_id=PRIVATE, text="a" * 4096 + "**b**")
        await _work(box, tg, 1)
        tg.trouble = lambda call: None
        calls = len(tg.calls)
        await _work(Outbox(box.path), tg, 1)
        assert tg.messages == ["a" * 4096, "**b**"] and [c.format for c in tg.calls[calls:]] == ["plain"]
    run(turn())


def test_outbox_continues_a_long_plain_text_where_it_stopped(run, box):
    async def turn():
        tg = FakeTelegram(lambda call: _no_formatting(call) or (NetworkError("x") if 20 < call.at < 200 else None))
        tg.takes = 10
        box.put(chat_id=PRIVATE, text="a" * 4096 + "b" * 4096)
        await _work(box, tg, 600)
        assert tg.messages == ["a" * 4096, "b" * 4096]
    run(turn())


def test_without_an_outbox_the_loss_is_logged(run, caplog):
    async def turn():
        s = TelegramStream(FakeTelegram(down(until=1e9)), PRIVATE)
        await s.push_text("Answer")
        await s.finalize()
        assert Clock.now < 70
        assert [r.levelname for r in caplog.records if "given up" in r.message] == ["ERROR"]
    run(turn())


# --- The whole way through the bot ----------------------------------------


@pytest.mark.parametrize("chat_id", [964804554, -1005641124418])
def test_prompt_reaches_claude_and_answer_reaches_the_chat(run, tmp_path, chat_id):
    from claude_tg.bot import ClaudeTelegramBot
    from claude_tg.config import Config

    env = {"TELEGRAM_BOT_TOKEN": "1:x", "TELEGRAM_CHAT_ID": str(chat_id), "CLAUDE_WORK_DIR": str(tmp_path)}
    with patch.dict(os.environ, env):
        bot = ClaudeTelegramBot(Config())
    prompts = []

    async def claude(prompt):
        prompts.append(prompt)
        for word in ("The ", "answer ", "is 42."):
            await asyncio.sleep(3)
            yield RunnerEvent(type=EventType.TEXT_DELTA, text=word)
        yield RunnerEvent(type=EventType.RESULT, duration_ms=9000, num_turns=1)

    async def turn():
        tg = FakeTelegram(down(until=300))
        bot._app = SimpleNamespace(bot=tg)
        chat = bot._get_chat(chat_id)
        chat.runner.run = claude
        chat.runner.has_pending_events = lambda: False
        chat.buffer.append("question")
        await bot._process_buffer(SimpleNamespace(bot=tg), chat)
        assert len(prompts) == 1 and chat.last_reply == "The answer is 42."
        await _work(bot.outbox, tg, 700)
        assert len(tg.messages) == 1 and tg.messages[0].startswith("The answer is 42.")
    run(turn())


# --- Subagent messages ----------------------------------------------------


@pytest.fixture
def transcript(tmp_path):
    """Transcript of a subagent that was started with the tool call "t1"."""
    folder = tmp_path / "session" / "subagents"
    folder.mkdir(parents=True)
    (folder / "agent-a.meta.json").write_text(json.dumps({"toolUseId": "t1"}))
    path = folder / "agent-a.jsonl"
    path.touch()

    def step(command, half=False):
        block = {"type": "tool_use", "name": "Bash", "input": {"command": command}}
        line = json.dumps({"type": "assistant", "message": {"content": [block]}}) + "\n"
        with path.open("a") as f:
            f.write(line[:40] if half else line)
        return line[40:]

    step.path = path
    step.root = str(tmp_path)
    return step


def _subagents(tg, transcript):
    streamer = subagent_stream.SubagentStreamer(tg, PRIVATE)
    streamer.project_dir = transcript.root
    return streamer


@pytest.mark.parametrize("error", [NetworkError("x"), TimedOut(), RetryAfter(20)])
def test_subagent_is_tracked_although_its_first_message_failed(run, transcript, error):
    async def turn():
        tg = FakeTelegram(fails("sendMessage", error))
        subagents = _subagents(tg, transcript)
        await subagents.start("t1", "Look around", "Explore")
        transcript("ls")
        await asyncio.sleep(30)
        assert len(tg.messages) == 1 and "Bash: ls" in tg.messages[0]
        if isinstance(error, RetryAfter):
            assert tg.times("sendMessage")[1] >= 20
        transcript("pwd")
        await subagents.finish("t1")
        assert "Bash: pwd" in tg.messages[0] and "done</b> · 2 steps" in tg.messages[0]
        assert not idle_tasks()
    run(turn())


def test_background_subagent_is_shown_until_it_is_done(run, transcript, tmp_path):
    """Its Agent call returns at once; the turn ends long before it does."""
    from claude_tg.bot import ClaudeTelegramBot
    from claude_tg.config import Config

    with patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "1:x", "TELEGRAM_CHAT_ID": "42", "CLAUDE_WORK_DIR": str(tmp_path)}):
        bot = ClaudeTelegramBot(Config())
    chat = bot._get_chat(PRIVATE)

    async def events():
        yield RunnerEvent(type=EventType.TOOL_USE, tool_name="Agent", tool_id="t1", tool_input={"description": "Scan"})
        chat.runner._mark_bg_task_started("a1", "t1")
        yield RunnerEvent(type=EventType.TOOL_RESULT, tool_id="t1", text="Async agent launched successfully")
        yield RunnerEvent(type=EventType.TEXT_DELTA, text="It is running.")
        yield RunnerEvent(type=EventType.RESULT)

    async def turn():
        tg = FakeTelegram()
        with patch.object(subagent_stream, "_project_dir", lambda work_dir: transcript.root):
            await bot._stream_turn(events(), TelegramStream(tg, PRIVATE), chat=chat)
        assert Clock.now < 2  # the turn does not wait for it
        transcript("ls")
        await asyncio.sleep(60)
        progress = next(i for i, text in tg.chat.items() if "Subagent" in text)
        assert "Bash: ls" in tg.chat[progress] and "done" not in tg.chat[progress]
        transcript("pwd")
        chat.runner._mark_bg_task_finished("a1", status="completed")
        await asyncio.sleep(5)
        assert "done</b> · 2 steps" in tg.chat[progress] and not idle_tasks()
    run(turn())


def test_subagent_edits_respect_retry_after(run, transcript):
    async def turn():
        tg = FakeTelegram(fails("editMessageText", None, RetryAfter(30)))
        subagents = _subagents(tg, transcript)
        await subagents.start("t1", "Look around", "")
        for i in range(20):
            transcript(f"step {i}")
            await asyncio.sleep(1)
        finished = Clock.now
        await subagents.finish_all()
        assert Clock.now - finished <= 1  # the turn goes on, the message follows
        await asyncio.sleep(60)
        times = tg.times("editMessageText")
        assert len(times) == 3 and 30 <= times[2] - times[1] <= 32
        assert "20 steps" in tg.messages[0] and not idle_tasks()
    run(turn())


def test_subagent_message_deleted_by_the_user_stays_deleted(run, transcript):
    async def turn():
        tg = FakeTelegram()
        subagents = _subagents(tg, transcript)
        await subagents.start("t1", "Look around", "")
        await asyncio.sleep(3)
        tg.chat.clear()
        for i in range(100):
            transcript(f"step {i}")
            await asyncio.sleep(1)
        await subagents.finish("t1")
        assert tg.messages == [] and len(tg.calls) == 2
    run(turn())


def test_subagent_step_written_in_two_halves_is_not_lost(run, transcript):
    async def turn():
        tg = FakeTelegram()
        subagents = _subagents(tg, transcript)
        rest = transcript("make test", half=True)
        await subagents.start("t1", "Test", "")
        await asyncio.sleep(3)
        with transcript.path.open("a") as f:
            f.write(rest)
        await asyncio.sleep(3)
        assert "make test" in tg.messages[0]
        await subagents.finish("t1")
    run(turn())


def test_transcripts_are_found_for_any_work_dir():
    assert subagent_stream._project_dir("/srv/my_app.v2").endswith("/.claude/projects/-srv-my-app-v2")


def test_subagent_without_transcript_is_still_finished(run, tmp_path):
    async def turn():
        tg = FakeTelegram()
        subagents = subagent_stream.SubagentStreamer(tg, PRIVATE, work_dir=str(tmp_path / "nowhere"))
        await subagents.start("t1", "Look around", "")
        await asyncio.sleep(100)
        assert len(tg.calls) == 1
        await subagents.finish("t1")
        assert "done" in tg.messages[0] and "steps" not in tg.messages[0]
    run(turn())
