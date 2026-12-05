"""Tests for HeaderCaptureProxy and routed model footer display."""
import asyncio
import json
import socket
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
import uvicorn

from claude_tg.bot import ClaudeTelegramBot
from claude_tg.config import Config
from claude_tg.header_proxy import HeaderCaptureProxy, _NoSignalsServer
from claude_tg.runner import ClaudeRunner, EventType, RunnerEvent


class _FakeUpstream:
    """Minimal ASGI upstream server returning configurable status, headers, and body."""

    def __init__(self):
        self.requests: list[dict] = []
        self.responses: list[tuple[int, dict[str, str], list[bytes]]] = []
        self._server = None
        self._task = None
        self._sock = None
        self.url = ""

    async def start(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        sock.listen(16)
        sock.setblocking(False)
        self._sock = sock
        port = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"

        config = uvicorn.Config(
            self._app, host="127.0.0.1", port=port, interface="asgi3", log_level="warning", log_config=None, access_log=False
        )
        self._server = _NoSignalsServer(config)
        self._task = asyncio.create_task(self._server.serve(sockets=[sock]))
        for _ in range(100):
            if self._server.started:
                break
            await asyncio.sleep(0.01)

    async def stop(self):
        if self._server:
            self._server.should_exit = True
        if self._task:
            try:
                await asyncio.wait_for(self._task, timeout=2.0)
            except Exception:
                self._task.cancel()
        if self._sock:
            self._sock.close()

    async def _app(self, scope, receive, send):
        if scope["type"] != "http":
            return
        chunks = []
        while True:
            msg = await receive()
            if msg["type"] == "http.request":
                if msg.get("body"):
                    chunks.append(msg["body"])
                if not msg.get("more_body", False):
                    break
            elif msg["type"] == "http.disconnect":
                return

        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        self.requests.append({
            "method": scope["method"],
            "path": scope["path"],
            "query": scope.get("query_string", b"").decode("latin-1"),
            "headers": headers,
            "body": b"".join(chunks),
        })

        status, resp_headers, body_chunks = self.responses.pop(0)
        await send({
            "type": "http.response.start",
            "status": status,
            "headers": [(k.encode("latin-1"), v.encode("latin-1")) for k, v in resp_headers.items()],
        })
        for i, chunk in enumerate(body_chunks):
            await send({
                "type": "http.response.body",
                "body": chunk,
                "more_body": i < len(body_chunks) - 1,
            })
        if not body_chunks:
            await send({"type": "http.response.body", "body": b"", "more_body": False})


@pytest.mark.asyncio
async def test_proxy_captures_routed_model_and_streams():
    upstream = _FakeUpstream()
    await upstream.start()
    proxy = HeaderCaptureProxy(upstream.url)
    proxy_url = await proxy.start()

    try:
        upstream.responses = [
            (200, {"content-type": "text/event-stream", "x-routed-model": "gemini-4-hydrogen"}, [b"data: 1\n\n", b"data: 2\n\n"]),
            (503, {"content-type": "application/json", "x-routed-model": "should-ignore"}, [b'{"error":"busy"}']),
            (200, {"content-type": "text/event-stream", "x-routed-model": "gemini-4-hydrogen-high"}, [b"data: ok\n\n"]),
        ]

        async with httpx.AsyncClient(trust_env=False) as client:
            r1 = await client.post(
                f"{proxy_url}/v1/messages?beta=true",
                headers={"x-api-key": "sk-test"},
                content=b'{"model":"gemini-smartest"}',
            )
            assert r1.status_code == 200
            assert r1.content == b"data: 1\n\ndata: 2\n\n"
            assert r1.headers.get("x-routed-model") == "gemini-4-hydrogen"
            assert proxy.last_routed_model == "gemini-4-hydrogen"

            r2 = await client.post(f"{proxy_url}/v1/messages", content=b"{}")
            assert r2.status_code == 503
            # Failed response must not overwrite last successful model
            assert proxy.last_routed_model == "gemini-4-hydrogen"

            r3 = await client.post(f"{proxy_url}/v1/messages", content=b"{}")
            assert r3.status_code == 200
            assert proxy.last_routed_model == "gemini-4-hydrogen-high"

        assert upstream.requests[0]["path"] == "/v1/messages"
        assert upstream.requests[0]["query"] == "beta=true"
        assert upstream.requests[0]["headers"]["x-api-key"] == "sk-test"
        assert upstream.requests[0]["body"] == b'{"model":"gemini-smartest"}'

        assert proxy.consume_last_routed_model() == "gemini-4-hydrogen-high"
        assert proxy.consume_last_routed_model() is None
    finally:
        await proxy.stop()
        await upstream.stop()


@pytest.mark.asyncio
async def test_proxy_ignores_unknown_and_returns_502_on_unreachable():
    upstream = _FakeUpstream()
    await upstream.start()
    proxy = HeaderCaptureProxy(upstream.url)
    proxy_url = await proxy.start()

    try:
        upstream.responses = [
            (200, {"content-type": "application/json", "x-routed-model": "unknown"}, [b"{}"]),
        ]
        async with httpx.AsyncClient(trust_env=False) as client:
            r1 = await client.post(f"{proxy_url}/v1/messages", content=b"{}")
            assert r1.status_code == 200
            assert proxy.last_routed_model is None

        await upstream.stop()
        async with httpx.AsyncClient(trust_env=False) as client:
            r2 = await client.post(f"{proxy_url}/v1/messages", content=b"{}")
            assert r2.status_code == 502
            assert r2.json()["type"] == "error"
    finally:
        await proxy.stop()


@pytest.mark.asyncio
async def test_stdout_reader_attaches_routed_model_to_result():
    runner = ClaudeRunner("/tmp")
    proxy = HeaderCaptureProxy("http://127.0.0.1:8400")
    proxy.last_routed_model = "gemini-4-hydrogen-high"
    runner._header_proxy = proxy

    result_line = json.dumps({
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "duration_ms": 51000,
        "num_turns": 11,
        "total_cost_usd": 0.01,
        "session_id": "s1",
        "result": "ok",
    }).encode() + b"\n"

    stdout = asyncio.StreamReader()
    stdout.feed_data(result_line)
    stdout.feed_eof()

    stderr = asyncio.StreamReader()
    stderr.feed_eof()

    runner.process = SimpleNamespace(stdout=stdout, stderr=stderr, pid=1, returncode=0, wait=AsyncMock(return_value=0))
    await runner._stdout_reader()

    event = runner._event_queue.get_nowait()
    assert event.type == EventType.RESULT
    assert event.model == "gemini-4-hydrogen-high"
    assert proxy.last_routed_model is None


@pytest.mark.asyncio
async def test_bot_stream_turn_includes_model_in_footer(tmp_path):
    cfg = Config()
    cfg.bot_token = "t"
    cfg.chat_id = 123
    cfg.work_dir = str(tmp_path)
    bot = ClaudeTelegramBot(cfg)

    stream = SimpleNamespace(
        bot=SimpleNamespace(send_message=AsyncMock()),
        chat_id=123,
        push_text=AsyncMock(),
        push_tool_call=AsyncMock(),
        push_tool_result=AsyncMock(),
        start_new_message=AsyncMock(),
        finalize=AsyncMock(),
    )

    async def events_with_model():
        yield RunnerEvent(type=EventType.TEXT_DELTA, text="Done")
        yield RunnerEvent(
            type=EventType.RESULT,
            duration_ms=51000,
            num_turns=11,
            context_pct=10.0,
            model="gemini-4-hydrogen-high",
        )

    ok = await bot._stream_turn(events_with_model(), stream)
    assert ok is True
    stream.finalize.assert_awaited_once_with(footer="⏱ 51s · 11 turns · ctx 10% · gemini-4-hydrogen-high")

    stream2 = SimpleNamespace(
        bot=SimpleNamespace(send_message=AsyncMock()),
        chat_id=123,
        push_text=AsyncMock(),
        push_tool_call=AsyncMock(),
        push_tool_result=AsyncMock(),
        start_new_message=AsyncMock(),
        finalize=AsyncMock(),
    )

    async def events_without_model():
        yield RunnerEvent(type=EventType.TEXT_DELTA, text="Done")
        yield RunnerEvent(type=EventType.RESULT, duration_ms=5000, num_turns=1, context_pct=None, model="")

    ok2 = await bot._stream_turn(events_without_model(), stream2)
    assert ok2 is True
    stream2.finalize.assert_awaited_once_with(footer="⏱ 5s · 1 turns")
