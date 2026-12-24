"""Scripted Anthropic Messages API on localhost, to drive the real Claude CLI in tests."""
import asyncio
import json
import re


class FakeAnthropic:
    """Answers each main-loop request with the next scripted reply.

    A reply is a list of blocks: "text", ("tool", name, input) or ("sleep", seconds).
    `models` gives the x-routed-model header per main request (the last one repeats).
    Requests for `small_model` get a short text and are not counted.
    """

    def __init__(self, replies, models=("model-a",), main_model="main-alias"):
        self.replies = list(replies)
        self.models = list(models)
        self.main_model = main_model
        self.requests: list[dict] = []  # {"model", "headers", "body"} of every request
        self._server: asyncio.Server | None = None

    async def __aenter__(self):
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", 0, limit=2**24)
        self.url = f"http://127.0.0.1:{self._server.sockets[0].getsockname()[1]}"
        return self

    async def __aexit__(self, *exc):
        self._server.close()

    async def _serve(self, reader, writer):
        try:
            head = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1")
            headers = dict(re.findall(r"(?m)^([^:\r\n]+):\s*(.*?)\r$", head))
            low = {k.lower(): v for k, v in headers.items()}
            body = await reader.readexactly(int(low.get("content-length", 0)))
            path = head.split(" ", 2)[1]
            if "/messages" not in path or "count_tokens" in path:
                payload = b'{"input_tokens": 10}'
                writer.write(b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\nconnection: close\r\ncontent-length: %d\r\n\r\n" % len(payload) + payload)
                return
            req = json.loads(body)
            self.requests.append({"model": req.get("model"), "headers": low, "body": req})
            main = req.get("model") == self.main_model and req.get("tools")
            n = sum(1 for r in self.requests if r["model"] == self.main_model and r["body"].get("tools"))
            blocks = (self.replies.pop(0) if self.replies else ["(script ended)"]) if main else ["ok"]
            routed = self.models[min(n, len(self.models)) - 1] if main else "small-model"
            writer.write(f"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\nx-routed-model: {routed}\r\n\r\n".encode())
            await self._stream(writer, req, blocks)
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    async def _stream(self, writer, req, blocks):
        async def ev(kind, **data):
            writer.write(f"event: {kind}\ndata: {json.dumps({'type': kind, **data})}\n\n".encode())
            await writer.drain()

        usage = {"input_tokens": 100, "output_tokens": 1}
        await ev("message_start", message={"id": f"msg_{len(self.requests)}", "type": "message", "role": "assistant",
                                           "model": req["model"], "content": [], "stop_reason": None, "stop_sequence": None, "usage": usage})
        index, stop = 0, "end_turn"
        for block in blocks:
            if isinstance(block, str):
                await ev("content_block_start", index=index, content_block={"type": "text", "text": ""})
                await ev("content_block_delta", index=index, delta={"type": "text_delta", "text": block})
            elif block[0] == "sleep":
                await asyncio.sleep(block[1])
                continue
            else:
                stop = "tool_use"
                await ev("content_block_start", index=index, content_block={"type": "tool_use", "id": f"toolu_{len(self.requests)}_{index}", "name": block[1], "input": {}})
                await ev("content_block_delta", index=index, delta={"type": "input_json_delta", "partial_json": json.dumps(block[2])})
            await ev("content_block_stop", index=index)
            index += 1
        await ev("message_delta", delta={"stop_reason": stop, "stop_sequence": None}, usage={"output_tokens": 5})
        await ev("message_stop")
