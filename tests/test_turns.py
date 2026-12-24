"""Turns: who runs when, what is shown, and which model answers."""
import asyncio
import os
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import claude_agent_sdk
import httpx
import pytest
from claude_agent_sdk import AssistantMessage, ResultMessage, StreamEvent, SystemMessage, TextBlock
from claude_agent_sdk import ToolResultBlock, ToolUseBlock, UserMessage
from fake_anthropic import FakeAnthropic
from telegram.error import TimedOut

from claude_tg import bot_turns
from claude_tg import runner as runner_module
from claude_tg.bot import ClaudeTelegramBot
from claude_tg.config import Config
from claude_tg.header_proxy import HeaderCaptureProxy
from claude_tg.message_chain import MessageChain
from claude_tg.runner import ClaudeRunner, EventType, RunnerEvent

CHAT = 123
BUNDLED_CLI = Path(claude_agent_sdk.__file__).parent / "_bundled" / "claude"


class RecordingStream:
    """Has the interface of TelegramStream and writes down the calls."""

    def __init__(self):
        self.bot = SimpleNamespace(send_message=AsyncMock())
        self.chat_id = CHAT
        self.message_thread_id = None
        self.calls: list[tuple] = []

    def __getattr__(self, name):
        if name.startswith("_") or name not in (
            "start", "push_text", "push_tool_call", "push_tool_result", "push_notice",
            "new_text_block", "tool_done", "set_model", "start_new_message",
        ):
            raise AttributeError(name)

        async def call(*args):
            self.calls.append((name, *args))

        return call

    async def finalize(self, footer="", cancelled=False):
        self.calls.append(("finalize", footer, cancelled))

    def args(self, name) -> list:
        return [c[1] if len(c) > 1 else None for c in self.calls if c[0] == name]


@pytest.fixture
def bot(tmp_path, monkeypatch):
    monkeypatch.delenv("TELEGRAM_ALLOWED_CHAT_IDS", raising=False)
    cfg = Config()
    cfg.bot_token, cfg.chat_id, cfg.work_dir = "t", CHAT, str(tmp_path)
    cfg.allowed_chat_ids = {CHAT, 456}
    bot = ClaudeTelegramBot(cfg)
    bot._app = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock()))
    bot.streams = []

    def new_stream(*args, **kwargs):
        bot.streams.append(RecordingStream())
        return bot.streams[-1]

    bot._new_stream = new_stream
    return bot


def event(kind, **fields):
    return RunnerEvent(type=EventType[kind], **fields)


async def play(*events):
    for e in events:
        yield e


def connect(runner, *messages):
    """Give the runner a client that delivers these messages and then stays silent."""
    client = SimpleNamespace(sent=[], disconnect=AsyncMock(), interrupt=AsyncMock())

    async def query(prompt):
        client.sent += [m async for m in prompt]

    async def receive_messages():
        for m in messages:
            yield m
        await asyncio.Event().wait()

    client.query, client.receive_messages = query, receive_messages
    runner._client, runner._connected = client, True
    return client


def result(uuids=None, **fields):
    return ResultMessage(
        subtype="success", duration_ms=1000, duration_api_ms=1, is_error=False, num_turns=1,
        session_id="s", user_message_uuids=uuids, **fields,
    )


async def until(condition, timeout=5.0):
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.01)


# --- Turns that Claude starts itself ---


def pending(runner, *events):
    runner._client, runner._connected = SimpleNamespace(disconnect=AsyncMock()), True
    for e in events:
        runner._event_queue.put_nowait(e)


@pytest.fixture
def fast_watcher(monkeypatch):
    real_sleep = asyncio.sleep
    monkeypatch.setattr(bot_turns.asyncio, "sleep", lambda s: real_sleep(min(s, 0.01)))


async def test_self_started_turns_do_not_wait_for_each_other(bot, fast_watcher):
    slow, quick = bot._get_chat(CHAT), bot._get_chat(456)
    pending(slow.runner, event("TEXT_DELTA", text="working"))  # no RESULT: this turn goes on
    pending(quick.runner, event("TEXT_DELTA", text="quick"), event("RESULT"))
    watcher = asyncio.create_task(bot._watch_orphan_turns())
    try:
        await until(lambda: quick.last_reply == "quick")
        assert slow.runner.is_processing and not quick.runner.is_processing
        slow.runner._event_queue.put_nowait(event("RESULT"))
        await until(lambda: slow.last_reply == "working")
        await until(lambda: not bot._background)  # finished jobs do not pile up
    finally:
        watcher.cancel()


async def test_self_started_turn_marks_the_session_busy_at_once(bot):
    chat = bot._get_chat(CHAT)
    pending(chat.runner, event("TEXT_DELTA", text="a"), event("RESULT"))
    bot._check_idle_session(chat)
    bot._check_idle_session(chat)
    assert chat.runner.is_processing
    assert len(bot._background) == 1
    await asyncio.gather(*bot._background)


async def test_failing_self_started_turn_leaves_the_others_alone(bot, fast_watcher):
    bad, good = bot._get_chat(CHAT), bot._get_chat(456)
    pending(bad.runner, event("RESULT"))
    pending(good.runner, event("TEXT_DELTA", text="fine"), event("RESULT"))

    async def broken():
        raise RuntimeError("boom")
        yield

    bad.runner.read_pending_turn = broken
    bad.runner.has_pending_events = lambda: not any("boom" in e for e in bad.recent_events)
    watcher = asyncio.create_task(bot._watch_orphan_turns())
    try:
        await until(lambda: good.last_reply == "fine" and any("boom" in e for e in bad.recent_events))
        await until(lambda: not bad.runner.is_processing)
        assert not watcher.done()
    finally:
        watcher.cancel()


async def test_shutdown_cancels_self_started_turns(bot):
    chat = bot._get_chat(CHAT)
    pending(chat.runner, event("TOOL_USE", tool_name="Bash", tool_id="t1"))
    bot._check_idle_session(chat)
    job = next(iter(bot._background))
    await until(bot._restart_resume_path.is_file)
    bot._shutting_down = True
    await bot._stop_background()
    assert job.cancelled()
    assert bot._read_restart_resume_entries()  # continues after the restart
    chat.runner.is_processing = False
    bot._check_idle_session(chat)
    assert not bot._background


async def test_finished_self_started_turn_leaves_no_restart_entry(bot):
    chat = bot._get_chat(CHAT)
    pending(chat.runner, event("TOOL_USE", tool_name="Bash", tool_id="t1"), event("RESULT"))
    bot._check_idle_session(chat)
    await asyncio.gather(*bot._background)
    assert not bot._restart_resume_path.is_file()


# --- Prompts and follow-up turns ---


async def test_prompt_joins_a_turn_that_has_already_begun(bot):
    chat = bot._get_chat(CHAT)
    client = connect(chat.runner)
    for e in (event("TEXT_DELTA", text="The build has finished."), event("RESULT")):
        chat.runner._event_queue.put_nowait(e)
    with patch.object(runner_module, "_FOLLOW_UP_WAIT_OLD_CLI", 0):
        chat.buffer.append("and now?")
        await bot._process_buffer(SimpleNamespace(bot=bot._app.bot), chat)
    assert chat.last_reply == "The build has finished."
    assert client.sent[0]["message"]["content"] == "and now?"


async def test_messages_are_injected_if_a_turn_began_during_the_debounce(bot):
    chat = bot._get_chat(CHAT)
    chat.debounce_timeout = 0
    client = connect(chat.runner)
    bot._begin_turn(chat)
    await asyncio.sleep(0.01)
    bot._mark_turn_event(chat=chat)
    chat.buffer.append("hello")
    await bot._process_buffer(SimpleNamespace(bot=bot._app.bot), chat)
    await until(lambda: chat.pending_injections == 1)
    assert client.sent[0]["message"]["content"] == "hello"
    assert not bot.streams


async def test_no_wait_if_the_turn_took_every_message_in():
    runner = ClaudeRunner("/tmp")
    client = connect(runner)
    await runner._send_prompt("one")
    await runner.inject("two")
    ids = [m["uuid"] for m in client.sent]
    assert len(set(ids)) == 2 and runner.unanswered_prompts == 2
    runner._settle_prompts(result(ids))
    assert runner.unanswered_prompts == 0
    with patch.object(runner_module.asyncio, "sleep", side_effect=AssertionError("waited")):
        assert await runner.wait_for_follow_up() is False


async def test_waits_for_the_follow_up_turn_of_a_missed_message(bot):
    chat = bot._get_chat(CHAT)
    runner = chat.runner
    client = connect(runner)
    await runner._send_prompt("one")
    await runner.inject("two")
    first, second = (m["uuid"] for m in client.sent)
    runner._settle_prompts(result([first]))
    drain = asyncio.create_task(bot._drain_injected_turns(SimpleNamespace(bot=None), chat, chat.turn_started, True))
    await asyncio.sleep(0.15)
    assert not drain.done()
    runner._settle_prompts(result([second]))
    runner._event_queue.put_nowait(event("TEXT_DELTA", text="answer to two"))
    runner._event_queue.put_nowait(event("RESULT"))
    assert await drain is True
    assert chat.last_reply == "answer to two"


async def test_older_cli_is_given_two_seconds():
    runner = ClaudeRunner("/tmp")
    connect(runner)
    await runner._send_prompt("one")
    await runner.inject("two")
    runner._settle_prompts(result(origin={"kind": "task-notification"}))  # Claude's own turn
    assert runner.unanswered_prompts == 2
    runner._settle_prompts(result())
    assert runner.unanswered_prompts == 1
    clock = SimpleNamespace(now=0.0)

    async def sleep(seconds):
        clock.now += seconds

    with (
        patch.object(runner_module.asyncio, "sleep", sleep),
        patch.object(runner_module.time, "monotonic", lambda: clock.now),
    ):
        assert await runner.wait_for_follow_up() is False
    assert 2.0 <= clock.now < 2.2
    assert runner.unanswered_prompts == 0


async def test_result_without_uuids_answers_nothing_once_the_cli_names_prompts():
    runner = ClaudeRunner("/tmp")
    client = connect(runner)
    await runner._send_prompt("one")
    runner._settle_prompts(result([client.sent[0]["uuid"]]))
    await runner._send_prompt("two")
    runner._settle_prompts(result())
    assert runner.unanswered_prompts == 1


async def test_failed_write_leaves_no_unanswered_prompt():
    runner = ClaudeRunner("/tmp")
    client = connect(runner)
    client.query = AsyncMock(side_effect=ConnectionResetError)
    with pytest.raises(ConnectionResetError):
        await runner.inject("lost")
    assert runner.unanswered_prompts == 0


async def test_cancelled_turn_does_not_release_the_turn_that_replaced_it(bot):
    chat = bot._get_chat(CHAT)
    ctx = SimpleNamespace(bot=bot._app.bot)
    old = bot._begin_turn(chat)
    chat.runner.is_processing = False
    chat.turn_started = 0.0
    await asyncio.sleep(0.001)
    new = bot._begin_turn(chat)
    await bot._end_turn(ctx, chat, old, got_result=False, from_orphan=False)
    assert chat.runner.is_processing
    await bot._end_turn(ctx, chat, new, got_result=True, from_orphan=False)
    assert not chat.runner.is_processing


async def test_cancel_while_claude_is_starting_is_not_lost():
    runner = ClaudeRunner("/tmp")
    client = connect(ClaudeRunner("/tmp"))
    connecting, connected = asyncio.Event(), asyncio.Event()

    async def slow_connect():
        connecting.set()
        await connected.wait()

    client.connect = slow_connect
    with patch.object(runner_module, "ClaudeSDKClient", return_value=client):
        turn = asyncio.create_task(anext(runner.run("never mind"), None))
        await connecting.wait()
        await runner.cancel()
        connected.set()
        assert await asyncio.wait_for(turn, 2) is None
    assert client.sent == []
    client.disconnect.assert_awaited()
    assert not runner.process_alive


@pytest.mark.parametrize("busy", [True, False])
async def test_stop_interrupts_a_running_turn(busy):
    """Claude leaves at once then, instead of 5 s later."""
    runner = ClaudeRunner("/tmp")
    client = connect(runner)
    runner.is_processing = busy
    await runner.stop()
    assert client.interrupt.await_count == busy


async def test_nothing_is_pending_after_stop():
    runner = ClaudeRunner("/tmp")
    connect(runner)
    runner._reader_task = asyncio.create_task(runner._message_reader())
    pending_turn = runner.read_pending_turn()
    waiting = asyncio.create_task(anext(pending_turn, None))
    await asyncio.sleep(0)
    await runner.stop()
    assert await asyncio.wait_for(waiting, 1) is None  # whoever read from it is released
    assert not runner.has_pending_events()


# --- What the user sees ---


async def test_text_blocks_are_paragraphs_of_the_reply(bot):
    chat, stream = bot._get_chat(CHAT), RecordingStream()
    assert await bot._stream_turn(play(
        event("TEXT_BLOCK"), event("TEXT_DELTA", text="I'll "), event("TEXT_DELTA", text="look."),
        event("TOOL_USE", tool_name="Read", tool_id="t1"), event("TOOL_RESULT", tool_id="t1"),
        event("NOTICE", text="Context compacted"),
        event("TEXT_BLOCK"), event("TEXT_DELTA", text="It is fine."),
        event("RESULT"),
    ), stream, chat=chat)
    assert chat.last_reply == "I'll look.\n\nIt is fine."
    assert chat.turn_replies == [chat.last_reply]
    assert [c[0] for c in stream.calls].count("new_text_block") == 2
    assert stream.args("push_notice") == ["Context compacted"]


async def test_error_is_a_paragraph_of_its_own(bot):
    chat, stream = bot._get_chat(CHAT), RecordingStream()
    chat.runner._event_queue.put_nowait(event("TEXT_DELTA", text="Partial"))
    chat.runner._event_queue.put_nowait(runner_module._EOF(stderr="killed", returncode=1))
    assert not await bot._stream_turn(chat.runner.read_pending_turn(), stream, chat=chat)
    assert chat.last_reply == "Partial\n\n❌ Error: killed"


async def test_live_message_and_footer_count_the_same_tools(bot):
    chat, stream, chain = bot._get_chat(CHAT), RecordingStream(), MessageChain()

    async def push_tool_call(line):
        chain.append_tool_call(line)

    stream.push_tool_call = push_tool_call
    turn = [
        event("TOOL_USE", tool_name="Agent", tool_id="a1", tool_input={"description": "scan"}),
        event("TOOL_USE", tool_name="Bash", tool_id="b1"),
        event("TOOL_RESULT", tool_id="a1", text="Async agent launched"), event("TOOL_RESULT", tool_id="b1"),
        event("RESULT"),
    ]
    with patch.object(bot_turns.SubagentStreamer, "start", AsyncMock()) as start:
        await bot._stream_turn(play(*turn), stream, chat=chat)
        start.assert_awaited_once()
        assert chain.tool_count == 2
        assert stream.args("finalize") == ["⏱ 0s · 2 tools"]
        bot.set_tool_mode(CHAT, "off")
        await bot._stream_turn(play(*turn), stream, chat=chat)
    assert stream.args("finalize")[1] == "⏱ 0s"


async def test_tool_done_only_when_no_parallel_call_is_open(bot):
    stream = RecordingStream()
    await bot._stream_turn(play(
        event("TOOL_USE", tool_name="Bash", tool_id="t1"), event("TOOL_USE", tool_name="Bash", tool_id="t2"),
        event("TOOL_RESULT", tool_id="t1", text="first"), event("TOOL_RESULT", tool_id="t2", text="second"),
        event("RESULT"),
    ), stream, chat=bot._get_chat(CHAT))
    names = [c[0] for c in stream.calls if c[0] in ("push_tool_call", "tool_done")]
    assert names == ["push_tool_call", "push_tool_call", "tool_done"]


@pytest.mark.parametrize("tools, fields, footer", [
    (20, {"duration_ms": 130_000, "num_turns": 4, "context_pct": 12.0, "model": "a ×9 → b ×3"},
     "⏱ 2m 10s · 4 turns · 20 tools · ctx 12% · a ×9 → b ×3"),
    (1, {"duration_ms": 5_000, "num_turns": 2}, "⏱ 5s · 2 turns · 1 tool"),
    (0, {"duration_ms": 5_900, "num_turns": 1}, "⏱ 5s"),
])
def test_footer(tools, fields, footer):
    assert bot_turns._footer(event("RESULT", **fields), tools) == footer


@pytest.mark.parametrize("silent_model, alerts", [(True, 1), (False, 0)])
async def test_one_alert_per_hang(bot, monkeypatch, silent_model, alerts):
    """`silent_model` False: a tool is running, and that may take as long as it likes."""
    monkeypatch.setattr(bot_turns, "_HANG_ALERT_SECONDS", 0.03)
    monkeypatch.setattr(bot_turns, "_TURN_CHECK_INTERVAL", 0.01)
    chat, stream = bot._get_chat(CHAT), RecordingStream()
    chat.runner.main_model = "strong"

    async def events():
        yield event("TOOL_USE", tool_name="Bash", tool_id="t1")
        if silent_model:
            yield event("TOOL_RESULT", tool_id="t1")
        await asyncio.sleep(0.15)
        yield event("RESULT")

    await bot._stream_turn(events(), stream, chat=chat)
    texts = [c.args[1] for c in stream.bot.send_message.await_args_list]
    assert texts == ["⚠️ No response from strong for 0 min. Send /cancel to stop this turn."] * alerts


async def test_no_alert_while_background_work_or_thinking_goes_on(bot, monkeypatch):
    monkeypatch.setattr(bot_turns, "_HANG_ALERT_SECONDS", 0.05)
    monkeypatch.setattr(bot_turns, "_TURN_CHECK_INTERVAL", 0.01)
    chat, stream = bot._get_chat(CHAT), RecordingStream()

    async def events():
        yield event("TEXT_DELTA", text="Starting.")
        for _ in range(12):  # thinking: the runner sees it, but it is not an event
            await asyncio.sleep(0.01)
            chat.runner.last_message_at = time.monotonic()
        chat.runner._mark_bg_task_started("b1")
        await asyncio.sleep(0.12)
        yield event("RESULT")

    await bot._stream_turn(events(), stream, chat=chat)
    stream.bot.send_message.assert_not_awaited()


async def test_prompt_reaches_claude_while_telegram_is_down(bot):
    chat = bot._get_chat(CHAT)
    prompts = []

    async def run(prompt):
        prompts.append(prompt)
        yield event("TEXT_DELTA", text="done")
        yield event("RESULT")

    chat.runner.run = run
    stream = RecordingStream()

    async def down(*args, **kwargs):
        raise TimedOut("down")

    stream.start = stream.push_text = stream.finalize = down
    bot._new_stream = lambda *a, **kw: stream
    chat.buffer.append("deploy it")
    await bot._process_buffer(SimpleNamespace(bot=bot._app.bot), chat)
    assert prompts == ["deploy it"]
    assert chat.last_reply == "done"
    assert not chat.runner.is_processing


async def test_reply_is_logged_before_the_last_calls_to_telegram(bot):
    chat, stream = bot._get_chat(CHAT), RecordingStream()
    stuck = asyncio.Event()

    async def finalize(footer=""):
        stuck.set()
        await asyncio.Event().wait()

    stream.finalize = finalize
    bot.conversation_log.log_assistant = lambda text, chat_id: logged.append(text)
    logged = []
    turn = asyncio.create_task(bot._stream_turn(play(event("RESULT", text="$0.10")), stream, chat=chat))
    await stuck.wait()
    turn.cancel()
    assert logged == ["$0.10"]
    assert stream.args("push_text") == ["$0.10"]


async def test_failed_turn_is_reported_in_its_message(bot):
    chat = bot._get_chat(CHAT)

    async def run(prompt):
        yield event("TEXT_DELTA", text="Partial")
        raise RuntimeError("Process not alive")

    chat.runner.run = run
    chat.buffer.append("hi")
    await bot._process_buffer(SimpleNamespace(bot=bot._app.bot), chat)
    assert bot.streams[0].args("push_text") == ["Partial"]
    assert bot.streams[0].args("push_notice") == ["❌ Error: Process not alive"]
    assert bot.streams[0].calls[-1][0] == "finalize"


# --- Messages of the CLI ---


async def read_all(runner, *messages):
    client = connect(runner)

    async def receive_messages():
        for m in messages:
            yield m

    client.receive_messages = receive_messages
    await runner._message_reader()
    events = []
    while runner.has_pending_events():
        events.append(runner._event_queue.get_nowait())
    return events


def stream_event(data, parent=None):
    return StreamEvent(uuid="u", session_id="s", event=data, parent_tool_use_id=parent)


async def test_text_block_events():
    delta = {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "streamed"}}
    events = await read_all(
        ClaudeRunner("/tmp"),
        stream_event({"type": "content_block_start", "content_block": {"type": "text", "text": ""}}),
        stream_event(delta),
        AssistantMessage(content=[TextBlock(text="streamed")], model="m"),
        AssistantMessage(content=[TextBlock(text="API Error: 400")], model="m"),  # never streamed
        result(),
    )
    assert [(e.type.name, e.text) for e in events] == [
        ("TEXT_BLOCK", ""), ("TEXT_DELTA", "streamed"),
        ("TEXT_BLOCK", ""), ("TEXT_DELTA", "API Error: 400"), ("RESULT", ""),
    ]


async def test_steps_of_a_subagent_are_not_steps_of_the_turn():
    runner = ClaudeRunner("/tmp")
    events = await read_all(
        runner,
        AssistantMessage(content=[ToolUseBlock(id="a1", name="Agent", input={})], model="m"),
        AssistantMessage(content=[TextBlock(text="I'll look")], model="m", parent_tool_use_id="a1"),
        AssistantMessage(content=[ToolUseBlock(id="b1", name="Bash", input={})], model="m", parent_tool_use_id="a1"),
        UserMessage(content=[ToolResultBlock(tool_use_id="b1", content="x")], parent_tool_use_id="a1"),
        UserMessage(content=[ToolResultBlock(tool_use_id="a1", content="ok")]),
        result(),
    )
    assert [(e.type.name, e.tool_id) for e in events] == [("TOOL_USE", "a1"), ("TOOL_RESULT", "a1"), ("RESULT", "")]


async def test_idle_process_that_ends_is_not_a_turn():
    runner = ClaudeRunner("/tmp")
    assert [e.type.name for e in await read_all(runner, result())] == ["RESULT"]
    events = await read_all(runner, SystemMessage(subtype="init", data={"model": "strong[1m]"}))
    assert isinstance(events[-1], runner_module._EOF)  # but a turn that breaks off is reported
    assert runner.main_model == "strong"


# --- Which model answers ---


@pytest.fixture
async def gateway():
    """A proxy in front of a server that answers with the model named in the x-want header."""
    requests = SimpleNamespace(hang=asyncio.Event(), waiting=asyncio.Event())

    async def serve(reader, writer):
        try:
            head = (await reader.readuntil(b"\r\n\r\n")).decode().lower()
            headers = dict(line.split(": ", 1) for line in head.split("\r\n")[1:] if ": " in line)
            await reader.readexactly(int(headers.get("content-length", 0)))
            if headers.get("x-want") == "hang":
                requests.waiting.set()
                await requests.hang.wait()
            writer.write(
                f"HTTP/1.1 {headers.get('x-status', '200')} OK\r\nconnection: close\r\ncontent-length: 2\r\n"
                f"x-routed-model: {headers.get('x-want')}\r\n\r\n{{}}".encode()
            )
        finally:
            writer.close()

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    seen = []
    proxy = HeaderCaptureProxy(f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}", on_model=seen.append)
    await proxy.start()
    async with httpx.AsyncClient(trust_env=False) as client:
        async def post(model, want, path="/v1/messages?beta=true", tools=True, **headers):
            body = f'{{"model":"{model}","tools":[{"{}" if tools else ""}]}}'
            return await client.post(proxy.base_url + path, content=body, headers={"x-want": want, **headers})

        yield SimpleNamespace(proxy=proxy, post=post, seen=seen, waiting=requests.waiting)
    requests.hang.set()
    await proxy.stop()
    server.close()


async def test_only_the_main_conversation_counts(gateway):
    proxy, post = gateway.proxy, gateway.post
    proxy.main_model = "main"
    await post("main", "strong")
    await post("small", "helper")  # titles, summaries
    await post("main", "sub", **{"x-claude-code-agent-id": "a1"})
    await post("main", "counter", path="/v1/messages/count_tokens")
    await post("main", "busy", **{"x-status": "529"})
    await post("main", "strong")
    await post("main", "weak")
    assert gateway.seen == ["strong", "strong", "weak"]
    assert proxy.take_models() == "strong ×2 → weak ×1"
    await post("main", "weak")
    assert proxy.take_models() == "weak"


async def test_requests_with_tools_count_while_the_main_model_is_unknown(gateway):
    await gateway.post("main", "strong")
    await gateway.post("small", "helper", tools=False)
    assert gateway.proxy.take_models() == "strong"


async def test_live_message_follows_the_model(bot):
    chat, stream = bot._get_chat(CHAT), RecordingStream()

    async def events():
        for model in ("strong", "strong", "weak"):
            chat.runner._on_routed_model(model)
            assert not chat.runner.has_pending_events()  # a model alone is not a turn
            await asyncio.sleep(0.01)
        yield event("RESULT")

    await bot._stream_turn(events(), stream, chat=chat)
    assert stream.args("set_model") == ["strong", "weak"]


# --- Proxies do not outlive their process ---


async def test_proxy_stops_at_once_with_a_request_in_flight(gateway):
    port = gateway.proxy.port
    request = asyncio.create_task(gateway.post("main", "hang"))
    await gateway.waiting.wait()
    started = time.monotonic()
    await gateway.proxy.stop()
    await gateway.proxy.stop()
    assert time.monotonic() - started < 0.5
    with pytest.raises(httpx.HTTPError):
        await request
    with pytest.raises(OSError):
        await asyncio.open_connection("127.0.0.1", port)


@pytest.mark.parametrize("end", ["stop", "cancel", "dies"])
async def test_proxy_ends_with_the_process(end):
    runner = ClaudeRunner("/tmp", env_overrides={"ANTHROPIC_BASE_URL": "http://127.0.0.1:9"})
    client = connect(ClaudeRunner("/tmp"))
    client.connect = AsyncMock()
    died = asyncio.Event()

    async def receive_messages():
        await died.wait()
        for message in ():
            yield message

    client.receive_messages = receive_messages
    with patch.object(runner_module, "ClaudeSDKClient", return_value=client):
        await runner._ensure_process()
        proxy = runner._header_proxy
        assert proxy.port
        if end == "dies":
            died.set()
            await until(lambda: runner._header_proxy is None)
            await until(runner._reader_task.done)
        else:
            await getattr(runner, end)()
        assert proxy.port is None and proxy._serve_task is None
        died.clear()
        await runner._ensure_process()  # and the next process gets a new one
        assert runner._header_proxy.port
        await runner.stop()


async def test_proxy_stops_if_claude_does_not_start():
    runner = ClaudeRunner("/tmp", env_overrides={"ANTHROPIC_BASE_URL": "http://127.0.0.1:9"})
    client = SimpleNamespace(connect=AsyncMock(side_effect=RuntimeError("no CLI")))
    with patch.object(runner_module, "ClaudeSDKClient", return_value=client), pytest.raises(RuntimeError):
        await runner._ensure_process()
    assert runner._header_proxy is None


# --- The real CLI against a scripted API ---


def listening_ports() -> set[int]:
    """Ports on which this process listens."""
    sockets = {os.readlink(fd) for fd in Path("/proc/self/fd").iterdir() if os.path.lexists(fd)}
    rows = [line.split() for line in Path("/proc/self/net/tcp").read_text().splitlines()[1:]]
    return {int(r[1].split(":")[1], 16) for r in rows if r[3] == "0A" and f"socket:[{r[9]}]" in sockets}


@pytest.fixture
def real_cli(bot, tmp_path, monkeypatch):
    """Lets the bot start the bundled CLI, without any settings or keys of the user."""
    if not BUNDLED_CLI.exists():
        pytest.skip("no bundled Claude CLI")
    if not Path("/proc/self/net/tcp").exists():
        pytest.skip("needs /proc")
    for name in list(os.environ):
        monkeypatch.delenv(name)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")

    def use(server):
        chat = bot._get_chat(CHAT)
        chat.debounce_timeout = 0
        chat.runner.model = server.main_model
        chat.runner.env_overrides.update({
            "ANTHROPIC_BASE_URL": server.url,
            "ANTHROPIC_API_KEY": "x",
            "ANTHROPIC_SMALL_FAST_MODEL": "small-alias",
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": "small-alias",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        })
        return chat

    return use


async def test_real_cli_turns(bot, real_cli):
    """An injected message, a model change, a command that wakes Claude, a restart of the process."""
    server = FakeAnthropic(
        [
            ["Looking.", ("tool", "Bash", {"command": "sleep 0.5", "description": "wait"})],
            ["Starting it.", ("tool", "Bash", {"command": "sleep 0.5", "description": "job", "run_in_background": True})],
            ["Both done."],
            ["The job has finished."],
            ["Back again."],
        ],
        models=("strong", "strong", "weak", "weak", "strong"),
    )
    ctx = SimpleNamespace(bot=bot._app.bot)
    async with server:
        before = listening_ports()
        chat = real_cli(server)
        chat.buffer.append("go")
        turn = asyncio.create_task(bot._process_buffer(ctx, chat))
        await until(lambda: bot.streams and bot.streams[0].args("push_tool_call"), 20)
        assert bot.streams[0].args("set_model") == ["strong"]  # known while the turn runs
        assert len(listening_ports() - before) == 1
        chat.buffer.append("one more thing")
        await bot._schedule_debounce(ctx, chat)
        with patch.object(runner_module, "_FOLLOW_UP_WAIT", 0):  # the turn took it in: no wait needed
            await asyncio.wait_for(turn, 20)
        assert "one more thing" in str(server.requests[-1]["body"]["messages"])
        assert chat.pending_injections == 0
        assert chat.last_reply == "Looking.\n\nStarting it.\n\nBoth done."
        assert bot.streams[0].args("set_model") == ["strong", "weak"]
        assert bot.streams[0].args("finalize")[0].endswith(" · strong ×2 → weak ×1")
        assert " · 2 tools · " in bot.streams[0].args("finalize")[0]

        await until(chat.runner.has_pending_events, 10)
        bot._check_idle_session(chat)
        await until(lambda: not chat.runner.is_processing, 10)
        assert chat.last_reply == "The job has finished."
        assert bot.streams[1].args("finalize")[0].endswith(" · weak")

        await chat.runner.stop()
        assert listening_ports() == before
        chat.buffer.append("still there?")
        await asyncio.wait_for(bot._process_buffer(ctx, chat), 20)
        assert chat.last_reply == "Back again."
        await chat.runner.cancel()
        assert listening_ports() == before


async def test_real_cli_subagent_does_not_disturb_the_turn(bot, real_cli):
    class Server(FakeAnthropic):
        """Subagents have a script of their own."""

        async def _stream(self, writer, req, blocks):
            if self.requests[-1]["headers"].get("x-claude-code-agent-id"):
                self.replies.insert(0, blocks)  # was meant for the main conversation
                blocks = self.subagent_replies.pop(0)
            await super()._stream(writer, req, blocks)

    server = Server([
        [("tool", "Agent", {"description": "scan", "prompt": "look", "subagent_type": "general-purpose"})],
        [("sleep", 1.0), "Waiting for it."],
        ["The agent is done."],
    ])
    server.subagent_replies = [
        ["Sub thinks.", ("tool", "Bash", {"command": "echo sub", "description": "sub"})], ["SUB FINAL"],
    ]
    activities = []
    bot._mark_turn_event = lambda chat=None: activities.append(chat.current_activity)
    async with server:
        chat = real_cli(server)
        chat.buffer.append("go")
        with patch.object(bot_turns, "SubagentStreamer") as streamer:
            streamer.return_value = SimpleNamespace(
                start=AsyncMock(), finish=AsyncMock(), finish_all=AsyncMock(), tracks=lambda _id: True)
            await asyncio.wait_for(bot._process_buffer(SimpleNamespace(bot=bot._app.bot), chat), 20)
        await until(chat.runner.has_pending_events, 10)
        bot._check_idle_session(chat)
        await until(lambda: not chat.runner.is_processing, 10)
        await chat.runner.stop()
    assert not server.subagent_replies  # the subagent has run its command
    assert chat.last_reply == "The agent is done."
    assert " · 1 tool · " in bot.streams[0].args("finalize")[0]
    assert not any("Bash" in a for a in activities)
    assert not any("TOOL:" in e for e in chat.recent_events)
    assert not [c for s in bot.streams for c in s.args("push_text") if "ub" in c]
