"""Lightweight local HTTP proxy to capture response headers (e.g. x-routed-model)."""
import asyncio
import contextlib
import json
import logging
import re
import socket
from collections.abc import Callable

import httpx
import uvicorn

logger = logging.getLogger(__name__)

_HOP_BY_HOP_REQ = frozenset({
    b"host",
    b"connection",
    b"keep-alive",
    b"proxy-authenticate",
    b"proxy-authorization",
    b"te",
    b"trailers",
    b"transfer-encoding",
    b"upgrade",
    b"content-length",
})

_HOP_BY_HOP_RESP = frozenset({
    b"connection",
    b"keep-alive",
    b"proxy-authenticate",
    b"proxy-authorization",
    b"te",
    b"trailers",
    b"transfer-encoding",
    b"upgrade",
})


# The CLI writes the model first, so a body of several MB need not be parsed
_MODEL_FIRST = re.compile(rb'\s*\{\s*"model"\s*:\s*"([^"\\]+)"')
_HAS_TOOLS = re.compile(rb'"tools"\s*:\s*\[\s*\{')


def _requested_model(body: bytes) -> str:
    match = _MODEL_FIRST.match(body)
    if match:
        return match[1].decode("utf-8", "replace")
    try:
        return str(json.loads(body).get("model") or "")
    except (ValueError, AttributeError):
        return ""


class _NoSignalsServer(uvicorn.Server):
    """Uvicorn server that does not override the host process's signal handlers."""

    @contextlib.contextmanager
    def capture_signals(self):
        yield


class HeaderCaptureProxy:
    """Loopback forwarding proxy that records which models answer (x-routed-model from upstream).

    Only requests of the main conversation count. Subagents and background helpers
    (titles, summaries) use the same address, but do not write the answer.
    """

    def __init__(
        self,
        upstream_url: str,
        header_name: str = "x-routed-model",
        on_model: Callable[[str], None] | None = None,
    ):
        self.upstream_url = upstream_url.rstrip("/")
        self.header_name = header_name.lower()
        self.main_model: str = ""  # what the main conversation asks for, "" while unknown
        self._on_model = on_model  # called with the model's name when its answer begins
        self._models: dict[str, int] = {}  # answers per model, in order of first use
        self.port: int | None = None
        self._client: httpx.AsyncClient | None = None
        self._server: _NoSignalsServer | None = None
        self._serve_task: asyncio.Task | None = None
        self._sock: socket.socket | None = None

    @property
    def base_url(self) -> str:
        if self.port is None:
            raise RuntimeError("Proxy is not started")
        return f"http://127.0.0.1:{self.port}"

    def take_models(self) -> str:
        """Models that answered since the last call, e.g. "strong ×9 → weak ×3", or just the name of one."""
        models, self._models = self._models, {}
        if len(models) == 1:
            return next(iter(models))
        return " → ".join(f"{model} ×{count}" for model, count in models.items())

    def _is_main_request(self, scope, body: bytes) -> bool:
        if not scope["path"].endswith("/messages"):  # e.g. count_tokens
            return False
        if any(name == b"x-claude-code-agent-id" for name, _ in scope["headers"]):
            return False
        if self.main_model:
            return _requested_model(body) == self.main_model
        return bool(_HAS_TOOLS.search(body))

    def _record_model(self, scope, body: bytes, resp: httpx.Response) -> None:
        model = resp.headers.get(self.header_name, "").strip()
        # An error is retried, maybe with another model
        if resp.status_code >= 400 or not model or model == "unknown" or not self._is_main_request(scope, body):
            return
        self._models[model] = self._models.get(model, 0) + 1
        if self._on_model:
            self._on_model(model)

    async def start(self) -> str:
        if self._serve_task and not self._serve_task.done():
            return self.base_url

        self._client = httpx.AsyncClient(
            limits=httpx.Limits(max_keepalive_connections=0),
            trust_env=False,
        )

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        sock.listen(128)
        sock.setblocking(False)
        self._sock = sock
        self.port = sock.getsockname()[1]

        config = uvicorn.Config(
            self._asgi_app,
            host="127.0.0.1",
            port=self.port,
            interface="asgi3",
            log_level="warning",
            log_config=None,
            access_log=False,
        )
        self._server = _NoSignalsServer(config)
        self._serve_task = asyncio.create_task(
            self._server.serve(sockets=[sock]),
            name=f"header-proxy-{self.port}",
        )

        try:
            for _ in range(200):
                if self._server.started:
                    break
                if self._serve_task.done():
                    exc = self._serve_task.exception()
                    raise RuntimeError(f"HeaderCaptureProxy failed to start: {exc}")
                await asyncio.sleep(0.01)
        except BaseException:
            await self.stop()
            raise

        logger.info("HeaderCaptureProxy listening on %s -> %s", self.base_url, self.upstream_url)
        return self.base_url

    async def stop(self) -> None:
        """Close the port and drop requests in flight. Safe to call twice."""
        server, serve_task, sock, client = self._server, self._serve_task, self._sock, self._client
        self._server = self._serve_task = self._sock = self._client = self.port = None
        # Not uvicorn's own shutdown: it waits for open requests, and a model can take minutes to answer
        tasks = [serve_task] if serve_task else []
        if server:
            tasks += server.server_state.tasks
            for listener in getattr(server, "servers", []):
                listener.close()
            for connection in list(server.server_state.connections):
                connection.transport.abort()
        if sock:
            sock.close()
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.wait(tasks, timeout=1.0)
        if client:
            await client.aclose()

    async def _asgi_app(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            return
        with contextlib.suppress(asyncio.CancelledError):  # stop(): nobody waits for the answer any more
            await self._forward(scope, receive, send)

    async def _forward(self, scope, receive, send) -> None:
        chunks: list[bytes] = []
        while True:
            message = await receive()
            mtype = message["type"]
            if mtype == "http.request":
                part = message.get("body", b"")
                if part:
                    chunks.append(part)
                if not message.get("more_body", False):
                    break
            elif mtype == "http.disconnect":
                return

        req_body = b"".join(chunks)
        path = scope.get("path", "/")
        qs = scope.get("query_string", b"")
        target_url = f"{self.upstream_url}{path}"
        if qs:
            target_url += "?" + qs.decode("latin-1")

        fwd_headers = [
            (k.decode("latin-1"), v.decode("latin-1"))
            for k, v in scope.get("headers", [])
            if k.lower() not in _HOP_BY_HOP_REQ
        ]

        timeout = httpx.Timeout(connect=20.0, read=600.0, write=180.0, pool=30.0)
        assert self._client is not None
        response_started = False
        try:
            async with self._client.stream(
                method=scope["method"],
                url=target_url,
                headers=fwd_headers,
                content=req_body,
                timeout=timeout,
            ) as resp:
                self._record_model(scope, req_body, resp)
                resp_headers = [
                    (k, v)
                    for k, v in resp.headers.raw
                    if k.lower() not in _HOP_BY_HOP_RESP
                ]
                await send({
                    "type": "http.response.start",
                    "status": resp.status_code,
                    "headers": resp_headers,
                })
                response_started = True
                async for chunk in resp.aiter_raw():
                    if chunk:
                        await send({
                            "type": "http.response.body",
                            "body": chunk,
                            "more_body": True,
                        })
                await send({
                    "type": "http.response.body",
                    "body": b"",
                    "more_body": False,
                })
        except httpx.HTTPError as exc:
            logger.warning("HeaderCaptureProxy upstream error (%s): %s", target_url, exc)
            if not response_started:
                err_payload = json.dumps({
                    "type": "error",
                    "error": {"type": "api_error", "message": f"Upstream gateway error: {exc}"},
                }).encode("utf-8")
                await send({
                    "type": "http.response.start",
                    "status": 502,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(err_payload)).encode("ascii")),
                    ],
                })
                await send({
                    "type": "http.response.body",
                    "body": err_payload,
                    "more_body": False,
                })
