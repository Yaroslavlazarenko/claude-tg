"""Lightweight local HTTP proxy to capture response headers (e.g. x-routed-model)."""
import asyncio
import contextlib
import json
import logging
import socket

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


class _NoSignalsServer(uvicorn.Server):
    """Uvicorn server that does not override the host process's signal handlers."""

    @contextlib.contextmanager
    def capture_signals(self):
        yield


class HeaderCaptureProxy:
    """Loopback forwarding proxy that records x-routed-model from upstream headers."""

    def __init__(self, upstream_url: str, header_name: str = "x-routed-model"):
        self.upstream_url = upstream_url.rstrip("/")
        self.header_name = header_name.lower()
        self.last_routed_model: str | None = None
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

    def consume_last_routed_model(self) -> str | None:
        model = self.last_routed_model
        self.last_routed_model = None
        return model

    def clear(self) -> None:
        self.last_routed_model = None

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

        for _ in range(200):
            if self._server.started:
                break
            if self._serve_task.done():
                exc = self._serve_task.exception()
                raise RuntimeError(f"HeaderCaptureProxy failed to start: {exc}")
            await asyncio.sleep(0.01)

        logger.info("HeaderCaptureProxy listening on %s -> %s", self.base_url, self.upstream_url)
        return self.base_url

    async def stop(self) -> None:
        if self._server:
            self._server.should_exit = True
        if self._serve_task:
            try:
                await asyncio.wait_for(self._serve_task, timeout=3.0)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self._serve_task.cancel()
            except Exception:
                pass
        self._serve_task = None
        self._server = None
        if self._sock:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._client:
            await self._client.aclose()
            self._client = None
        self.port = None
        self.last_routed_model = None

    async def _asgi_app(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            return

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
                if resp.status_code < 400:
                    val = resp.headers.get(self.header_name)
                    if val:
                        cleaned = val.strip()
                        if cleaned and cleaned != "unknown":
                            self.last_routed_model = cleaned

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
