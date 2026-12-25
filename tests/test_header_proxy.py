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


MAIN_REQUEST = b'{"model":"gemini-smartest","tools":[{"name":"Bash"}]}'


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
                content=MAIN_REQUEST,
            )
            assert r1.status_code == 200
            assert r1.content == b"data: 1\n\ndata: 2\n\n"
            assert r1.headers.get("x-routed-model") == "gemini-4-hydrogen"
            r2 = await client.post(f"{proxy_url}/v1/messages", content=MAIN_REQUEST)
            assert r2.status_code == 503

            r3 = await client.post(f"{proxy_url}/v1/messages", content=MAIN_REQUEST)
            assert r3.status_code == 200

        assert upstream.requests[0]["path"] == "/v1/messages"
        assert upstream.requests[0]["query"] == "beta=true"
        assert upstream.requests[0]["headers"]["x-api-key"] == "sk-test"
        assert upstream.requests[0]["body"] == MAIN_REQUEST

        # The failed response does not count
        assert proxy.take_models() == "gemini-4-hydrogen ×1 → gemini-4-hydrogen-high ×1"
        assert proxy.take_models() == ""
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
            r1 = await client.post(f"{proxy_url}/v1/messages", content=MAIN_REQUEST)
            assert r1.status_code == 200
            assert proxy.take_models() == ""

        await upstream.stop()
        async with httpx.AsyncClient(trust_env=False) as client:
            r2 = await client.post(f"{proxy_url}/v1/messages", content=b"{}")
            assert r2.status_code == 502
            assert r2.json()["type"] == "error"
    finally:
        await proxy.stop()


@pytest.mark.asyncio
async def test_message_reader_attaches_routed_model_to_result():
    from claude_agent_sdk import ResultMessage

    runner = ClaudeRunner("/tmp")
    proxy = HeaderCaptureProxy("http://127.0.0.1:8400")
    proxy._models = {"gemini-4-hydrogen-high": 11}
    runner._header_proxy = proxy

    async def fake_receive():
        yield ResultMessage(
            subtype="success",
            duration_ms=51000,
            duration_api_ms=40000,
            is_error=False,
            num_turns=11,
            session_id="s1",
            total_cost_usd=0.01,
            result="ok",
        )

    runner._client = SimpleNamespace(receive_messages=fake_receive)
    runner._connected = True
    await runner._message_reader()

    event = runner._event_queue.get_nowait()
    assert event.type == EventType.RESULT
    assert event.model == "gemini-4-hydrogen-high"
    assert proxy.take_models() == ""


@pytest.mark.asyncio
async def test_build_options_starts_proxy_from_settings_json(tmp_path, monkeypatch):
    import json

    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    work_dir = tmp_path / "work"
    claude_dir = work_dir / ".claude"
    claude_dir.mkdir(parents=True)
    (claude_dir / "settings.json").write_text(
        json.dumps({"env": {"ANTHROPIC_BASE_URL": "https://gateway.example.test"}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "empty-config"))

    runner = ClaudeRunner(str(work_dir))
    try:
        opts = await runner._build_options()
        assert runner._header_proxy is not None
        assert runner._header_proxy.upstream_url == "https://gateway.example.test"
        assert opts.env["ANTHROPIC_BASE_URL"].startswith("http://127.0.0.1:")
        assert opts.settings is not None
        assert json.loads(opts.settings)["env"]["ANTHROPIC_BASE_URL"] == opts.env["ANTHROPIC_BASE_URL"]
    finally:
        await runner._stop_proxy()


@pytest.mark.asyncio
async def test_build_options_starts_proxy_from_claude_config_dir(tmp_path, monkeypatch):
    import json

    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "settings.json").write_text(
        json.dumps({"env": {"ANTHROPIC_BASE_URL": "https://user-gateway.example.test"}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(config_dir))

    runner = ClaudeRunner(str(work_dir))
    try:
        opts = await runner._build_options()
        assert runner._header_proxy is not None
        assert runner._header_proxy.upstream_url == "https://user-gateway.example.test"
        assert opts.env["ANTHROPIC_BASE_URL"].startswith("http://127.0.0.1:")
        assert opts.settings is not None
        assert json.loads(opts.settings)["env"]["ANTHROPIC_BASE_URL"] == opts.env["ANTHROPIC_BASE_URL"]
    finally:
        await runner._stop_proxy()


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
    stream2.finalize.assert_awaited_once_with(footer="⏱ 5s")
