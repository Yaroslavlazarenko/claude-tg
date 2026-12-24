"""The local HTTP API: its token, and how it treats callers over a real socket."""
import asyncio
import contextlib
import http.client
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from telegram.error import NetworkError

from claude_tg import bot_api, mcp_server
from claude_tg.bot import ClaudeTelegramBot
from claude_tg.config import Config
from claude_tg.outbox import Outbox

CHAT_ID = 964804554


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    """A bot config, without what a live bot exports to the session these tests may run in."""
    for key in ("CLAUDE_TG_API_TOKEN", "CLAUDE_TG_TRIGGER_PORT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", str(CHAT_ID))


@pytest.fixture
def token_file(tmp_path) -> Path:
    return tmp_path / "data" / "api_token"


def _mode(path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


class TestTokenFile:
    def test_first_use_creates_a_private_file(self, tmp_path, token_file):
        from claude_tg.api_token import load_or_create_token, read_token

        assert read_token(str(tmp_path)) == ""  # a client does not create it
        assert not token_file.exists()
        token = load_or_create_token(str(tmp_path))
        assert len(token) >= 32
        assert token_file.read_text() == token  # nothing else in it, so that scripts can use it as it is
        assert _mode(token_file) == 0o600
        assert [p.name for p in token_file.parent.iterdir()] == ["api_token"]
        assert load_or_create_token(str(tmp_path)) == read_token(str(tmp_path)) == token

    def test_each_work_dir_has_its_own_token(self, tmp_path):
        from claude_tg.api_token import load_or_create_token

        dirs = [tmp_path / "a", tmp_path / "b"]
        for d in dirs:
            d.mkdir()
        assert len({load_or_create_token(str(d)) for d in dirs}) == 2

    def test_file_is_complete_and_private_from_the_moment_it_exists(self, tmp_path, token_file, monkeypatch):
        from claude_tg.api_token import load_or_create_token

        seen = []
        replace = os.replace

        def watch(src, dst):
            seen.append((_mode(src), Path(src).read_text(), Path(dst).exists()))
            replace(src, dst)

        monkeypatch.setattr(os, "replace", watch)
        umask = os.umask(0)
        try:
            token = load_or_create_token(str(tmp_path))
        finally:
            os.umask(umask)
        assert seen == [(0o600, token, False)]
        assert _mode(token_file) == 0o600

    @pytest.mark.parametrize("mode", [0o644, 0o640, 0o666, 0o604])
    def test_wider_permissions_are_tightened(self, tmp_path, token_file, caplog, mode):
        from claude_tg.api_token import load_or_create_token

        token = load_or_create_token(str(tmp_path))
        token_file.chmod(mode)
        assert load_or_create_token(str(tmp_path)) == token
        assert _mode(token_file) == 0o600
        assert str(token_file) in caplog.text and token not in caplog.text

    @pytest.mark.parametrize("content", [
        b"", b" \n", b"\0" * 43, b"cut-off", b"\xff" * 43, b"two words, but long enough", b"two\nlines-but-long-enough",
    ])
    def test_empty_or_damaged_file_is_replaced(self, tmp_path, token_file, content):
        from claude_tg.api_token import load_or_create_token, read_token

        token_file.parent.mkdir()
        token_file.write_bytes(content)
        assert read_token(str(tmp_path)) == ""
        token = load_or_create_token(str(tmp_path))
        assert len(token) >= 32 and token_file.read_text() == token
        assert _mode(token_file) == 0o600

    def test_token_written_by_hand_is_kept(self, tmp_path, token_file):
        from claude_tg.api_token import load_or_create_token

        token_file.parent.mkdir()
        token_file.write_text("0123456789abcdef0123456789abcdef\n")
        token_file.chmod(0o400)
        assert load_or_create_token(str(tmp_path)) == "0123456789abcdef0123456789abcdef"
        assert _mode(token_file) == 0o400  # stricter than ours, so left alone

    @pytest.mark.parametrize("content", [None, b"", b"cut-off"])
    def test_processes_that_start_at_once_agree(self, tmp_path, token_file, content):
        if content is not None:
            token_file.parent.mkdir()
            token_file.write_bytes(content)
        # A pause between reading and writing: without a lock every process would make a token of its own.
        code = (
            "import sys, time\n"
            "from claude_tg import api_token\n"
            "create = api_token._create_file\n"
            "api_token._create_file = lambda path: time.sleep(0.05) or create(path)\n"
            "print('ready', flush=True)\n"
            "sys.stdin.readline()\n"
            "print(api_token.load_or_create_token(sys.argv[1]))\n"
        )
        env = {**os.environ, "PYTHONPATH": str(Path(bot_api.__file__).parents[1])}
        procs = [
            subprocess.Popen([sys.executable, "-c", code, str(tmp_path)], env=env, text=True,
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            for _ in range(4)
        ]
        assert [p.stdout.readline() for p in procs] == ["ready\n"] * 4
        for p in procs:
            p.stdin.write("go\n")
            p.stdin.flush()
        tokens = {p.communicate(timeout=20)[0].strip() for p in procs}
        assert tokens == {token_file.read_text()}

    def test_environment_overrides_the_file(self, tmp_path, token_file, monkeypatch):
        from claude_tg.api_token import load_or_create_token, read_token

        monkeypatch.setenv("CLAUDE_TG_API_TOKEN", " from-env ")
        assert load_or_create_token(str(tmp_path)) == read_token(str(tmp_path)) == "from-env"
        assert not token_file.parent.exists()

    def test_missing_work_dir_is_not_created(self, tmp_path):
        from claude_tg.api_token import load_or_create_token

        with pytest.raises(OSError):
            load_or_create_token(str(tmp_path / "typo"))
        assert not (tmp_path / "typo").exists()


class TestConfig:
    def test_creating_a_config_writes_nothing(self, tmp_path, token_file):
        config = Config()
        assert list(tmp_path.iterdir()) == []
        assert config.api_token == token_file.read_text()

    def test_port_zero_disables_the_token_too(self, token_file, monkeypatch):
        monkeypatch.setenv("CLAUDE_TG_TRIGGER_PORT", "0")
        bot = ClaudeTelegramBot(Config())
        assert bot.config.api_token == ""
        assert not token_file.exists()
        assert "CLAUDE_TG_TRIGGER_PORT" not in bot.runner.env_overrides
        assert "CLAUDE_TG_API_TOKEN" not in bot.runner.env_overrides

    async def test_claude_gets_the_token(self, token_file):
        bot = ClaudeTelegramBot(Config())
        for chat in (bot._get_chat(CHAT_ID), bot._get_chat(CHAT_ID, thread_id=77)):
            env = (await chat.runner._build_options()).env
            assert env["CLAUDE_TG_API_TOKEN"] == token_file.read_text()
            assert env["CLAUDE_TG_TRIGGER_PORT"] == "9357"

    @pytest.mark.parametrize("cause", ["file", "environment"])
    async def test_without_a_token_nothing_listens(self, token_file, monkeypatch, caplog, cause):
        if cause == "file":
            token_file.mkdir(parents=True)  # a directory in its place: neither readable nor writable
        else:
            monkeypatch.setenv("CLAUDE_TG_API_TOKEN", "two words")
        bot = ClaudeTelegramBot(Config())
        with patch("claude_tg.bot_api.asyncio.start_server") as start_server:
            await bot._start_trigger_server(9357)
        start_server.assert_not_called()
        errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
        assert any("Trigger server not started" in e for e in errors)
        assert "two words" not in caplog.text
        assert "CLAUDE_TG_TRIGGER_PORT" not in bot.runner.env_overrides  # do not offer Claude an API that is off


class Api:
    """The local API of a bot on a real socket. Telegram and Claude are mocked."""

    def __init__(self, bot, port: int):
        self.bot = bot
        self.port = port
        self.token = bot.config.api_token
        self.auth = {"Authorization": f"Bearer {self.token}"}
        self.send_message = bot._app.bot.send_message

    def raw(self, method: str, path: str, body: str = "", headers: dict | None = None) -> bytes:
        """An HTTP request with the token, or with exactly the given headers."""
        raw = body.encode()
        fields = {"Host": "localhost", "Content-Length": len(raw), **(self.auth if headers is None else headers)}
        return "\r\n".join([f"{method} {path} HTTP/1.1", *(f"{k}: {v}" for k, v in fields.items()), "", ""]).encode() + raw

    async def send(self, *pieces: bytes, eof: bool = False):
        """Send the pieces as separate packets; return (status, headers, body) when the server has hung up."""
        reader, writer = await asyncio.open_connection("127.0.0.1", self.port)
        try:
            for i, piece in enumerate(pieces):
                if i:
                    await asyncio.sleep(0.005)
                writer.write(piece)
                await writer.drain()
            if eof:
                writer.write_eof()
            answer = await asyncio.wait_for(reader.read(), 5)
        finally:
            writer.close()
        head, _, body = answer.partition(b"\r\n\r\n")
        status, *lines = head.decode().split("\r\n")
        return int(status.split()[1]), dict(line.split(": ", 1) for line in lines), body.decode()

    async def call(self, method: str, path: str, body: str = "", headers: dict | None = None):
        return await self.send(self.raw(method, path, body, headers))

    async def prompts(self) -> list[str]:
        """What has reached Claude, once the bot had time to process it."""
        await asyncio.sleep(0.03)
        return list(self.bot._buffer)

    async def assert_untouched(self):
        assert await self.prompts() == []
        assert self.bot._tasks == {}
        self.send_message.assert_not_awaited()
        self.bot._app.bot.create_forum_topic.assert_not_awaited()
        assert not self.bot.conversation_log.path.exists()


@contextlib.asynccontextmanager
async def running_api():
    bot = ClaudeTelegramBot(Config())
    bot._app = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock(), create_forum_topic=AsyncMock()))
    bot._schedule_debounce = AsyncMock()
    servers = []
    start_server = asyncio.start_server

    async def capture(*args, **kwargs):
        servers.append(await start_server(*args, **kwargs))
        return servers[-1]

    with patch("claude_tg.bot_api.asyncio.start_server", capture):
        await bot._start_trigger_server(0)
    try:
        yield Api(bot, servers[0].sockets[0].getsockname()[1])
    finally:
        servers[0].close()


@pytest.fixture
async def api():
    async with running_api() as api:
        yield api


class TestAuthentication:
    @pytest.mark.parametrize("method, path, body", [
        ("POST", "/", "rm -rf /"),
        ("POST", "/", "DIRECT:spam"),
        ("GET", "/", ""),
        ("GET", "/tasks", ""),
        ("GET", "/tasks/77", ""),
        ("POST", "/tasks", '{"title": "x", "prompt": "rm -rf /"}'),
        ("POST", "/tasks/77/message", '{"message": "x"}'),
        ("POST", "/tasks/77/status", '{"status": "done"}'),
        ("POST", "/tasks/77/close", "{}"),
    ])
    async def test_no_token(self, api, token_file, method, path, body):
        status, headers, answer = await api.call(method, path, body, headers={})
        assert status == 401
        assert headers["Content-Type"] == "application/json"
        assert str(token_file) in json.loads(answer)["error"]
        assert api.token not in answer
        await api.assert_untouched()

    @pytest.mark.parametrize("header", [
        "Authorization: Bearer wrong",
        "Authorization: Bearer {}x",
        "Authorization: Bearer x{}",
        "Authorization: Bearer ",
        "Authorization: Bearer \u00e9",
        "Authorization: Basic {}",
        "Authorization: {}",
        "X-Claude-TG-Token: ",
        "X-Claude-TG-Token: Bearer {}",
        "X-Token: {}",
    ])
    async def test_wrong_token(self, api, header):
        name, value = header.format(api.token).split(": ", 1)
        for method, path, body in [("POST", "/", "hello"), ("GET", "/tasks", "")]:
            status, _, answer = await api.call(method, path, body, {name: value})
            assert status == 401
            assert api.token not in answer
        await api.assert_untouched()

    @pytest.mark.parametrize("header", [
        "Authorization: Bearer {}",
        "authorization: bearer {}",
        "X-Claude-TG-Token: {}",
        "x-claude-tg-token: {}",
    ])
    async def test_right_token(self, api, header):
        name, value = header.format(api.token).split(": ", 1)
        status, _, answer = await api.call("GET", "/tasks", headers={name: value})
        assert (status, answer) == (200, '{"tasks": []}')
        status, headers, answer = await api.call("POST", "/", "Check the logs", {name: value})
        assert (status, answer) == (200, "ok")
        assert await api.prompts() == ["Check the logs"]
        assert api.bot._buffer_triggers == [headers["X-Trigger-Id"]]

    async def test_token_from_the_environment(self, monkeypatch):
        monkeypatch.setenv("CLAUDE_TG_API_TOKEN", "from-env")
        async with running_api() as api:
            assert (await api.call("GET", "/tasks", headers={"Authorization": "Bearer from-env"}))[0] == 200
            status, _, answer = await api.call("GET", "/tasks", headers={})
            assert status == 401
            assert "CLAUDE_TG_API_TOKEN" in answer and "from-env" not in answer

    @pytest.mark.parametrize("data", [
        b"rm -rf /", b"DIRECT:spam\n", b"two paragraphs\r\n\r\nof plain text", b"\x16\x03\x01\x02\x00\x01\x00\x01\xfc\x03\x03",
    ])
    async def test_raw_data_is_rejected(self, api, token_file, data):
        status, _, answer = await api.send(data, eof=True)
        assert status == 401
        assert str(token_file) in answer
        await api.assert_untouched()

    async def test_rejections_are_logged_but_do_not_flood_the_log(self, api, caplog, monkeypatch):
        for _ in range(20):
            await api.call("POST", "/tasks\x1b[31m", headers={"Authorization": "Bearer guess"})
        lines = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        assert 1 <= len(lines) <= 5
        assert "POST /tasks" in lines[0]
        assert not any(secret in line for line in lines for secret in ("guess", api.token, "\x1b"))

        caplog.clear()
        later = time.monotonic() + 61
        monkeypatch.setattr(bot_api, "time", SimpleNamespace(monotonic=lambda: later))
        await api.call("GET", "/tasks", headers={})
        assert f"{20 - len(lines)} more" in caplog.text and "GET /tasks" in caplog.text


class TestRequestParsing:
    async def test_token_split_across_packets(self, api):
        raw = api.raw("POST", "/", "Check the logs")
        middle = raw.index(api.token.encode()) + 20
        assert (await api.send(raw[:middle], raw[middle:]))[0] == 200
        assert (await api.send(*(raw[i:i + 9] for i in range(0, len(raw), 9))))[0] == 200
        assert await api.prompts() == ["Check the logs"] * 2

    async def test_large_prompt_arrives_whole(self, api):
        prompt = "line of text\n" * 30_000 + "the end"
        raw = api.raw("POST", "/", prompt)
        assert (await api.send(*(raw[i:i + 100_000] for i in range(0, len(raw), 100_000))))[0] == 200
        assert await api.prompts() == [prompt]

    async def test_oversized_headers(self, api):
        status, _, _ = await api.call("POST", "/", "hello", {**api.auth, "X-Junk": "x" * 70_000})
        assert status == 413
        status, _, _ = await api.send(b"POST / HTTP/1.1\r\nX-Endless: " + b"x" * 200_000)
        assert status == 413
        await api.assert_untouched()

    async def test_oversized_body(self, api, monkeypatch):
        # Refused by its length, before it is sent.
        for length in (10 * 1024 * 1024 + 1, 10**30):
            status, _, _ = await api.send(api.raw("POST", "/", headers={**api.auth, "Content-Length": length}))
            assert status == 413
        await api.assert_untouched()
        monkeypatch.setattr(bot_api, "_MAX_BODY", 1000)
        assert (await api.call("POST", "/", "x" * 1001))[0] == 413
        assert (await api.call("POST", "/", "x" * 1000))[0] == 200

    async def test_token_is_checked_before_the_body_is_read(self, api):
        for length in ("5000", "10000000000", "junk"):
            status, _, _ = await api.send(api.raw("POST", "/", headers={"Content-Length": length}))
            assert status == 401

    async def test_refused_caller_gets_the_answer_even_if_it_sends_everything_first(self, api):
        def post(size: int, headers: dict) -> int:
            connection = http.client.HTTPConnection("127.0.0.1", api.port, timeout=10)
            with contextlib.closing(connection):
                connection.request("POST", "/", body=b"x" * size, headers=headers)
                return connection.getresponse().status

        assert await asyncio.to_thread(post, 9_000_000, {}) == 401
        assert await asyncio.to_thread(post, 11_000_000, api.auth) == 413

    @pytest.mark.parametrize("line", [b"POST /with spaces HTTP/1.1", b"POST /", b"hello", b""])
    async def test_bad_request_line(self, api, line):
        head = b"%s\r\nX-Claude-TG-Token: %s\r\nContent-Length: 5\r\n\r\n" % (line, api.token.encode())
        assert (await api.send(head + b"hello"))[0] == 400
        await api.assert_untouched()

    @pytest.mark.parametrize("length", ["junk", "-5", "+5", "1_0", "5, 5", "0x5", "5.0", "", "\u0665"])
    async def test_bad_content_length(self, api, length):
        status, _, _ = await api.send(api.raw("POST", "/", headers={**api.auth, "Content-Length": length}) + b"hello")
        assert status == 400
        await api.assert_untouched()

    async def test_incomplete_body_is_not_used(self, api):
        raw = api.raw("POST", "/", "Delete everything in /tmp/build")
        status, _, _ = await api.send(raw[:-6], eof=True)
        assert status == 400
        await api.assert_untouched()

    async def test_chunked_body_is_refused(self, api):
        raw = b"POST / HTTP/1.1\r\nX-Claude-TG-Token: %s\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n\r\n"
        assert (await api.send(raw % api.token.encode()))[0] == 411
        await api.assert_untouched()

    async def test_caller_that_asks_before_it_sends_the_body(self, api):
        async def ask(headers: dict):
            reader, writer = await asyncio.open_connection("127.0.0.1", api.port)
            writer.write(api.raw("POST", "/", headers={**headers, "Content-Length": 5, "Expect": "100-continue"}))
            first = await asyncio.wait_for(reader.readuntil(b"\r\n"), 5)
            if first == b"HTTP/1.1 100 Continue\r\n":
                writer.write(b"hello")
            rest = await asyncio.wait_for(reader.read(), 5)
            writer.close()
            return first, rest

        first, rest = await ask(api.auth)
        assert first == b"HTTP/1.1 100 Continue\r\n" and rest.startswith(b"\r\nHTTP/1.1 200 OK\r\n")
        assert (await ask({}))[0] == b"HTTP/1.1 401 Unauthorized\r\n"
        assert await api.prompts() == ["hello"]

    @pytest.mark.parametrize("body", ["[1, 2]", '"text"', "{broken"])
    async def test_task_api_wants_a_json_object(self, api, body):
        status, _, answer = await api.call("POST", "/tasks", body)
        assert status == 400 and "error" in json.loads(answer)


class TestBadClients:
    @pytest.mark.parametrize("sent", ["nothing", "half a head", "half a body"])
    async def test_stalled_client_is_cut_off(self, api, monkeypatch, sent):
        monkeypatch.setattr(bot_api, "_TIMEOUT", 0.1)
        raw = api.raw("POST", "/", "Delete everything in /tmp/build")
        status, _, _ = await api.send({"nothing": b"", "half a head": raw[:40], "half a body": raw[:-6]}[sent])
        assert status == 408
        await api.assert_untouched()

    async def test_stalled_clients_do_not_block_others(self, api):
        raw = api.raw("POST", "/", "hello")
        stalled = [await asyncio.open_connection("127.0.0.1", api.port) for _ in range(10)]
        for i, (_, writer) in enumerate(stalled):
            writer.write(raw[:len(raw) * i // 10])
        assert (await api.call("GET", "/tasks"))[0] == 200
        for _, writer in stalled:
            writer.close()
        await api.assert_untouched()

    async def test_connections_are_limited(self, monkeypatch, caplog):
        monkeypatch.setattr(bot_api, "_MAX_CONNECTIONS", 3)
        async with running_api() as api:
            waiting = [await asyncio.open_connection("127.0.0.1", api.port) for _ in range(3)]
            await asyncio.sleep(0.02)
            with pytest.raises((OSError, IndexError)):  # reset, or closed without an answer
                await api.call("GET", "/tasks")
            assert "Rejected a connection" in caplog.text
            for _, writer in waiting:
                writer.close()
            await asyncio.sleep(0.02)
            assert (await api.call("GET", "/tasks"))[0] == 200

    async def test_client_that_never_reads_is_cut_off(self, monkeypatch):
        monkeypatch.setattr(bot_api, "_MAX_CONNECTIONS", 1)
        monkeypatch.setattr(bot_api, "_TIMEOUT", 0.1)
        async with running_api() as api:
            api.bot.list_tasks_data = lambda include_closed: ["x" * 8_000_000]
            reader, writer = await asyncio.open_connection("127.0.0.1", api.port, limit=1024)
            writer.write(api.raw("GET", "/tasks"))
            await asyncio.sleep(0.05)
            api.bot.list_tasks_data = lambda include_closed: []
            for _ in range(100):  # until its connection no longer takes up the only slot
                await asyncio.sleep(0.05)
                with contextlib.suppress(OSError, IndexError):
                    if (await api.call("GET", "/tasks"))[0] == 200:
                        break
            else:
                pytest.fail("the bot is still waiting for the client")
            received = 0
            with contextlib.suppress(ConnectionError):
                while data := await asyncio.wait_for(reader.read(100_000), 5):
                    received += len(data)
            assert received < 8_000_000  # the connection was closed, not left to finish later
            writer.close()

    async def test_port_check_is_not_worth_a_warning(self, api, caplog):
        _, writer = await asyncio.open_connection("127.0.0.1", api.port)
        writer.close()
        await asyncio.sleep(0.02)
        assert not [r for r in caplog.records if r.levelno >= 30]

    async def test_caller_that_does_not_wait_for_the_answer(self, api):
        _, writer = await asyncio.open_connection("127.0.0.1", api.port)
        writer.write(api.raw("POST", "/", "sent and gone"))
        writer.close()
        with patch.object(bot_api, "_respond", AsyncMock(side_effect=ConnectionResetError)):
            assert await api.prompts() == ["sent and gone"]


class TestDirectMessages:
    async def test_parts_go_through_the_outbox(self, api):
        """In order, long ones split, and kept while Telegram is away."""
        api.bot.outbox = Outbox(api.bot.outbox.path)
        long = "word " * 1500
        api.send_message.side_effect = [NetworkError("down"), None, None, None, None]
        status, headers, answer = await api.call("POST", "/", f"DIRECT: one ===MSG=== {long}\n===MSG=== ===MSG===*three*")
        assert (status, answer) == (200, "ok") and headers["X-Trigger-Id"]
        assert await api.prompts() == []
        assert api.bot.outbox.pending(CHAT_ID)
        assert "word" in api.bot.outbox.path.read_text()  # a restart would not lose it

        sender = asyncio.create_task(api.bot.outbox.run(lambda: api.bot._app.bot))
        try:
            async with asyncio.timeout(5):
                while not api.send_message.await_count:
                    await asyncio.sleep(0.01)
                await asyncio.sleep(0.05)
                api.bot.outbox._messages[0].next_try = 0.0  # do not wait for the pause after a failure
                api.bot.outbox._wake.set()
                while api.bot.outbox.pending(CHAT_ID):
                    await asyncio.sleep(0.01)
        finally:
            sender.cancel()
        texts = [c.kwargs["text"] for c in api.send_message.await_args_list]
        assert texts[:2] == ["one", "one"] and texts[-1] == "*three*"  # plain text, not markdown
        assert len(texts) == 5 and all(len(text) <= 4096 for text in texts)
        assert "".join(texts[2:4]).split() == long.split()
        assert all(c.kwargs["chat_id"] == CHAT_ID for c in api.send_message.await_args_list)
        logged = [json.loads(line)["text"] for line in api.bot.conversation_log.path.read_text().splitlines()]
        assert logged == ["one", long.strip(), "*three*"]


class TestCallers:
    """The two kinds of callers there are: scripts with curl, and claude-tg-mcp."""

    @pytest.mark.skipif(not shutil.which("curl"), reason="needs curl")
    async def test_readme_example(self, api, tmp_path):
        command = (
            """printf 'Authorization: Bearer %s' "$(cat data/api_token)" """
            """| curl -s -H @- -d "Summarize today's git log" localhost:"""
        )
        env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path)}  # no proxies, no curlrc
        run = await asyncio.to_thread(
            subprocess.run, ["sh", "-c", f"{command}{api.port}"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=10,
        )
        assert (run.returncode, run.stdout, run.stderr) == (0, "ok", "")
        assert await api.prompts() == ["Summarize today's git log"]

    @pytest.mark.parametrize("source", ["environment", "work dir", "current dir"])
    async def test_mcp_client_sends_the_token(self, api, tmp_path, monkeypatch, source):
        monkeypatch.setenv("CLAUDE_TG_TRIGGER_PORT", str(api.port))
        if source == "environment":  # as in a session of the bot
            monkeypatch.setenv("CLAUDE_TG_API_TOKEN", api.token)
            monkeypatch.setenv("CLAUDE_WORK_DIR", str(tmp_path / "elsewhere"))
        elif source == "current dir":
            monkeypatch.delenv("CLAUDE_WORK_DIR")
            monkeypatch.chdir(tmp_path)
        created = json.loads(await mcp_server.create_task("Backup", "Back it up"))
        assert created["title"] == "Backup"
        assert [t["title"] for t in json.loads(await mcp_server.list_tasks())["tasks"]] == ["Backup"]
        assert json.loads(await mcp_server.get_task_status(created["thread_id"]))["title"] == "Backup"

    async def test_mcp_client_works_after_its_directory_was_deleted(self, api, tmp_path, monkeypatch):
        monkeypatch.setenv("CLAUDE_TG_TRIGGER_PORT", str(api.port))
        monkeypatch.setenv("CLAUDE_TG_API_TOKEN", api.token)
        monkeypatch.delenv("CLAUDE_WORK_DIR")
        gone = tmp_path / "worktree"
        gone.mkdir()
        monkeypatch.chdir(gone)
        gone.rmdir()
        assert json.loads(await mcp_server.list_tasks()) == {"tasks": []}

    async def test_mcp_client_says_if_the_token_is_not_readable(self, tmp_path, monkeypatch):
        (tmp_path / "data" / "api_token").mkdir(parents=True)
        error = json.loads(await mcp_server.list_tasks())["error"]
        assert "API token" in error and str(tmp_path) in error

    @pytest.mark.parametrize("source", ["environment", "work dir"])
    async def test_mcp_client_explains_a_refusal(self, api, tmp_path, token_file, monkeypatch, source):
        monkeypatch.setenv("CLAUDE_TG_TRIGGER_PORT", str(api.port))
        monkeypatch.setenv("CLAUDE_WORK_DIR", str(tmp_path / "elsewhere"))
        if source == "environment":
            monkeypatch.setenv("CLAUDE_TG_API_TOKEN", "outdated-token")
        error = json.loads(await mcp_server.list_tasks())["error"]
        looked_in = "CLAUDE_TG_API_TOKEN" if source == "environment" else str(tmp_path / "elsewhere" / "data" / "api_token")
        assert "401" in error and looked_in in error  # where the client took its token from
        assert str(token_file) in error and "CLAUDE_WORK_DIR" in error  # where the right one is, and what to do
        assert "outdated-token" not in error and api.token not in error

    async def test_mcp_client_keeps_the_token_away_from_proxies(self, api, monkeypatch):
        seen = []

        async def proxy(reader, writer):
            seen.append(await reader.read(1000))
            writer.close()

        server = await asyncio.start_server(proxy, "127.0.0.1", 0)
        monkeypatch.setenv("http_proxy", f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}")
        monkeypatch.delenv("no_proxy", raising=False)
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.setenv("CLAUDE_TG_TRIGGER_PORT", str(api.port))
        assert json.loads(await mcp_server.list_tasks()) == {"tasks": []}
        assert seen == []
        server.close()
