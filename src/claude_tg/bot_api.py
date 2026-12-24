"""Localhost HTTP server: external triggers and the task API."""
import asyncio
import contextlib
import hmac
import json
import logging
import time
import uuid
from urllib.parse import parse_qs

from .api_token import token_source
from .tg_send import with_retry

logger = logging.getLogger(__name__)

_MAX_HEAD = 64 * 1024
_MAX_BODY = 10 * 1024 * 1024
_MAX_CONNECTIONS = 64  # clients that only connect and wait must not use up the bot's file descriptors
_TIMEOUT = 10.0  # seconds for each step: reading the head, reading the body, sending the answer
_LINGER = 2.0  # seconds a refused client may go on sending
_MAX_WARNINGS = 5  # rejected requests logged per minute


class _Refused(Exception):
    """The request gets an error answer and nothing else is done with it."""

    def __init__(self, status: str, reason: str):
        super().__init__(reason)
        self.status = status


class _Request:
    """One HTTP request. The body is only read if the head carries the token."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self._reader = reader
        self._writer = writer
        self.method = ""
        self.path = ""
        self.query: dict[str, list[str]] = {}
        self.headers: dict[str, str] = {}
        self.body = b""

    def __str__(self) -> str:
        return f"{self.method} {self.path}" if self.method else "non-HTTP data"

    async def receive(self, token: str, where: str) -> None:
        """Read the request. Raises _Refused, or OSError if the client went away.

        `where` names the place of the token, for a caller that did not send it.
        """
        try:
            async with asyncio.timeout(_TIMEOUT):
                await self._read_head()
            if not self._has_token(token):
                raise _Refused(
                    "401 Unauthorized",
                    "Missing or wrong API token: send the header 'Authorization: Bearer <token>' "
                    f"with the token that the bot takes from {where}",
                )
            if not self.method:
                raise _Refused("400 Bad Request", "The first line is not an HTTP request line")
            async with asyncio.timeout(_TIMEOUT):
                await self._read_body()
        except TimeoutError:
            raise _Refused("408 Request Timeout", f"No complete HTTP request within {_TIMEOUT:g} seconds") from None

    async def _read_head(self) -> None:
        try:
            raw = await self._reader.readuntil(b"\r\n\r\n")
        except asyncio.LimitOverrunError:
            raise _Refused("413 Content Too Large", f"The headers are larger than {_MAX_HEAD} bytes") from None
        except asyncio.IncompleteReadError as e:
            if not e.partial:
                raise ConnectionResetError("closed without a request") from None  # e.g. a port check
            return  # raw text: without headers there is no token either
        request_line, *lines = raw.decode(errors="replace").split("\r\n")
        for line in lines:
            name, _, value = line.partition(":")
            self.headers[name.strip().lower()] = value.strip()
        parts = request_line.split()
        if len(parts) == 3 and parts[2].startswith("HTTP/"):
            self.method = parts[0].upper()
            self.path, _, query = parts[1].partition("?")
            self.query = parse_qs(query)

    def _has_token(self, token: str) -> bool:
        given = [self.headers.get("x-claude-tg-token", "")]
        scheme, _, credentials = self.headers.get("authorization", "").partition(" ")
        if scheme.lower() == "bearer":
            given.append(credentials.strip())
        return bool(token) and any(hmac.compare_digest(g.encode(), token.encode()) for g in given)

    async def _read_body(self) -> None:
        if "transfer-encoding" in self.headers:
            raise _Refused("411 Length Required", "Send a Content-Length: chunked bodies are not supported")
        length = self.headers.get("content-length", "0")
        if not (length.isascii() and length.isdigit()):
            raise _Refused("400 Bad Request", "The Content-Length is not a number")
        if len(length) > 18 or int(length) > _MAX_BODY:
            raise _Refused("413 Content Too Large", f"The body is larger than {_MAX_BODY} bytes")
        if self.headers.get("expect", "").lower() == "100-continue":  # curl asks before it sends a large body
            self._writer.write(b"HTTP/1.1 100 Continue\r\n\r\n")
        try:
            self.body = await self._reader.readexactly(int(length))
        except asyncio.IncompleteReadError:
            raise _Refused("400 Bad Request", "The body is shorter than its Content-Length") from None


class _RejectionLog:
    """Warnings about rejected requests, a few per minute: a script with a wrong token may retry forever."""

    def __init__(self):
        self._window_end = 0.0
        self._count = 0

    def warn(self, message: str, *args) -> None:
        now = time.monotonic()
        if now >= self._window_end:
            if self._count > _MAX_WARNINGS:
                logger.warning("%d more rejected requests were not logged", self._count - _MAX_WARNINGS)
            self._window_end = now + 60
            self._count = 0
        self._count += 1
        if self._count <= _MAX_WARNINGS:
            logger.warning(message, *args)


async def _respond(writer: asyncio.StreamWriter, status: str, body: bytes, *headers: str) -> None:
    lines = [f"HTTP/1.1 {status}", *headers, f"Content-Length: {len(body)}", "Connection: close", "", ""]
    writer.write("\r\n".join(lines).encode("ascii") + body)
    async with asyncio.timeout(_TIMEOUT):
        await writer.drain()


async def _respond_json(writer: asyncio.StreamWriter, status: str, payload: dict) -> None:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8", errors="replace")
    await _respond(writer, status, raw, "Content-Type: application/json")


async def _refuse(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, error: _Refused) -> None:
    """Send the error, then read what the client still sends: closing before that can make it lose the answer."""
    with contextlib.suppress(OSError):  # it went away, or never stops sending
        await _respond_json(writer, error.status, {"error": str(error)})
        writer.write_eof()
        async with asyncio.timeout(_LINGER):
            while await reader.read(_MAX_HEAD):
                pass


async def _close(writer: asyncio.StreamWriter) -> None:
    writer.close()
    try:
        async with asyncio.timeout(_TIMEOUT):
            await writer.wait_closed()
    except OSError:
        writer.transport.abort()  # the client does not take the rest of its answer


class LocalApiMixin:
    """Localhost HTTP server: external triggers and the task API."""

    async def _start_trigger_server(self, port: int) -> None:
        """Start localhost HTTP server for external triggers and Task management API."""
        token = self.config.api_token
        if not token:
            logger.error("Trigger server not started: without a token any local process could control Claude")
            return
        where = token_source(self.config.work_dir)
        log = _RejectionLog()
        slots = asyncio.Semaphore(_MAX_CONNECTIONS)

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            if slots.locked():
                log.warn("Rejected a connection: %d are open already", _MAX_CONNECTIONS)
                writer.transport.abort()
                return
            request = _Request(reader, writer)
            prompt = trigger_id = ""
            async with slots:
                try:
                    await request.receive(token, where)
                    if request.path == "/tasks" or request.path.startswith("/tasks/"):
                        status, payload = await self._handle_task_request(request)
                        await _respond_json(writer, status, payload)
                    elif prompt := request.body.decode(errors="replace").strip():
                        logger.info("Trigger: %d chars", len(prompt))
                        trigger_id = uuid.uuid4().hex[:12]
                        await _respond(writer, "200 OK", b"ok", f"X-Trigger-Id: {trigger_id}")
                    else:
                        await _respond(writer, "400 Bad Request", b"empty")
                except _Refused as e:
                    log.warn("Rejected %.200r: %s", str(request), e)
                    await _refuse(reader, writer, e)
                except OSError as e:
                    logger.debug("Local API client went away: %s", e)
                except Exception:
                    logger.exception("Local API error (%.200r)", str(request))
                finally:
                    await _close(writer)
            if prompt:
                await self._run_trigger(prompt, trigger_id)

        await asyncio.start_server(handle, "127.0.0.1", port, limit=_MAX_HEAD)
        logger.info("Trigger server on 127.0.0.1:%d, callers need the token from %s", port, where)

    async def _handle_task_request(self, request: _Request) -> tuple[str, dict]:
        """Run a Task API call (used by claude-tg-mcp); return the HTTP status and the JSON answer."""
        method, path = request.method, request.path
        try:
            raw_body = request.body.decode(errors="replace").strip()
            payload = json.loads(raw_body) if raw_body else {}
            if not isinstance(payload, dict):
                raise ValueError("The body has to be a JSON object")
            if method == "GET" and path == "/tasks":
                return "200 OK", {"tasks": self.list_tasks_data(include_closed=False)}
            if method == "POST" and path == "/tasks":
                return "200 OK", await self.create_task(
                    title=str(payload.get("title") or "Task"),
                    prompt=str(payload.get("prompt") or ""),
                    chat_id=payload.get("chat_id"),
                    work_dir=payload.get("work_dir"),
                    fork_from_main=bool(payload.get("fork_from_main", False)),
                )
            segs = [s for s in path.strip("/").split("/") if s]
            if len(segs) >= 2 and segs[0] == "tasks" and segs[1].isdigit():
                tid = int(segs[1])
                if method == "GET" and len(segs) == 2:
                    qs_chat_id = request.query.get("chat_id", [None])[0]
                    req_chat_id = int(qs_chat_id) if qs_chat_id and qs_chat_id.lstrip("-").isdigit() else None
                    task = self._find_task(tid, chat_id=req_chat_id)
                    if task is None:
                        return "404 Not Found", {"error": f"Task {tid} not found"}
                    return "200 OK", task.to_status_dict(include_events=True, bot_username=self._bot_username)
                if method == "POST" and len(segs) == 3 and segs[2] == "message":
                    return "200 OK", await self.send_to_task(
                        tid,
                        str(payload.get("message") or ""),
                        chat_id=payload.get("chat_id"),
                    )
                if method == "POST" and len(segs) == 3 and segs[2] == "status":
                    return "200 OK", await self.update_task_status(
                        tid,
                        str(payload.get("status") or ""),
                        str(payload.get("summary") or ""),
                        chat_id=payload.get("chat_id"),
                        notify_main=bool(payload.get("notify_main", True)),
                    )
                if method == "POST" and len(segs) == 3 and segs[2] == "close":
                    raw_del = payload.get("delete")
                    return "200 OK", await self.close_task(
                        tid,
                        chat_id=payload.get("chat_id"),
                        delete=None if raw_del is None else bool(raw_del),
                        include_events=bool(payload.get("include_events", False)),
                    )
            return "404 Not Found", {"error": f"Unknown endpoint {method} {path}"}
        except KeyError as e:
            return "404 Not Found", {"error": str(e)}
        except PermissionError as e:
            return "403 Forbidden", {"error": str(e)}
        except ValueError as e:
            return "400 Bad Request", {"error": str(e)}
        except Exception as e:
            logger.exception("Task API error (%s %s)", method, path)
            return "500 Internal Server Error", {"error": str(e)}

    async def _run_trigger(self, prompt: str, trigger_id: str) -> None:
        """Process an accepted trigger. Its caller already has the answer and is not kept waiting."""
        if prompt.startswith("DIRECT:"):
            # Send directly to Telegram without running Claude.
            # Useful for cron jobs, monitoring scripts, heartbeats.
            # Honor the ===MSG=== separator here too (the sink), so a
            # caller that passes a whole multi-part blob in one DIRECT
            # call (e.g. Pulse sending its own voice via curl) gets each
            # part as its own message instead of leaking the raw marker.
            text = prompt[7:].strip()
            parts = [p.strip() for p in text.split("===MSG===") if p.strip()]
            for part in parts:
                try:
                    await with_retry(
                        lambda: self._app.bot.send_message(
                            chat_id=self.config.chat_id,
                            text=part,
                            disable_web_page_preview=True,
                        ),
                        what="DIRECT message",
                    )
                    self.conversation_log.log_direct(part)
                    logger.info("Direct message sent: %d chars", len(part))
                except Exception as e:
                    logger.error("Direct send failed: %s", e)
        else:
            # Log trigger prompt
            self.conversation_log.log_trigger(prompt, trigger_id=trigger_id)

            # Inject into the normal message pipeline
            ctx = type("_Ctx", (), {"bot": self._app.bot})()
            self._buffer.append(prompt)
            self._buffer_triggers.append(trigger_id)
            await self._schedule_debounce(ctx)
