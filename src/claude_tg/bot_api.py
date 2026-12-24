"""Localhost HTTP server: external triggers and the task API."""
import asyncio
import json
import logging
import uuid
from urllib.parse import parse_qs

logger = logging.getLogger(__name__)


class LocalApiMixin:
    """Localhost HTTP server: external triggers and the task API."""

    async def _send_http_json(self, writer: asyncio.StreamWriter, status: str, payload: dict | list) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        writer.write(
            f"HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {len(raw)}\r\n\r\n".encode("ascii")
            + raw
        )
        await writer.drain()
        writer.close()

    async def _start_trigger_server(self, port: int):
        """Start localhost HTTP server for external triggers and Task management API."""

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
            data = await reader.read(65536)
            method = "POST"
            path = "/"
            query_params: dict[str, list[str]] = {}
            # Support both raw body and HTTP POST/GET
            if b"\r\n\r\n" in data:
                head, body = data.split(b"\r\n\r\n", 1)
                head_lines = head.split(b"\r\n")
                if head_lines:
                    parts = head_lines[0].decode(errors="replace").split()
                    if len(parts) >= 2:
                        method = parts[0].upper()
                        raw_target = parts[1]
                        if "?" in raw_target:
                            path, raw_qs = raw_target.split("?", 1)
                            query_params = parse_qs(raw_qs)
                        else:
                            path = raw_target
                length = 0
                for line in head_lines[1:]:
                    name, _, value = line.partition(b":")
                    if name.strip().lower() == b"content-length":
                        length = int(value.strip() or 0)
                if len(body) < length:
                    try:
                        body += await asyncio.wait_for(
                            reader.readexactly(length - len(body)), timeout=10
                        )
                    except (asyncio.IncompleteReadError, asyncio.TimeoutError) as e:
                        body += getattr(e, "partial", b"")
            else:
                body = data

            # Task API endpoints (used by claude-tg-mcp)
            if path == "/tasks" or path.startswith("/tasks/"):
                try:
                    raw_body = body.decode(errors="replace").strip()
                    payload = json.loads(raw_body) if raw_body else {}
                    if method == "GET" and path == "/tasks":
                        await self._send_http_json(writer, "200 OK", {"tasks": self.list_tasks_data(include_closed=False)})
                        return
                    if method == "POST" and path == "/tasks":
                        task = await self.create_task(
                            title=str(payload.get("title") or "Task"),
                            prompt=str(payload.get("prompt") or ""),
                            chat_id=payload.get("chat_id"),
                            work_dir=payload.get("work_dir"),
                            fork_from_main=bool(payload.get("fork_from_main", False)),
                        )
                        await self._send_http_json(writer, "200 OK", task)
                        return
                    segs = [s for s in path.strip("/").split("/") if s]
                    if len(segs) >= 2 and segs[0] == "tasks" and segs[1].isdigit():
                        tid = int(segs[1])
                        if method == "GET" and len(segs) == 2:
                            qs_chat_id = query_params.get("chat_id", [None])[0]
                            req_chat_id = int(qs_chat_id) if qs_chat_id and qs_chat_id.lstrip("-").isdigit() else None
                            task = self._find_task(tid, chat_id=req_chat_id)
                            if task is None:
                                await self._send_http_json(writer, "404 Not Found", {"error": f"Task {tid} not found"})
                                return
                            await self._send_http_json(
                                writer,
                                "200 OK",
                                task.to_status_dict(include_events=True, bot_username=self._bot_username),
                            )
                            return
                        if method == "POST" and len(segs) == 3 and segs[2] == "message":
                            task = await self.send_to_task(
                                tid,
                                str(payload.get("message") or ""),
                                chat_id=payload.get("chat_id"),
                            )
                            await self._send_http_json(writer, "200 OK", task)
                            return
                        if method == "POST" and len(segs) == 3 and segs[2] == "status":
                            task = await self.update_task_status(
                                tid,
                                str(payload.get("status") or ""),
                                str(payload.get("summary") or ""),
                                chat_id=payload.get("chat_id"),
                                notify_main=bool(payload.get("notify_main", True)),
                            )
                            await self._send_http_json(writer, "200 OK", task)
                            return
                        if method == "POST" and len(segs) == 3 and segs[2] == "close":
                            raw_del = payload.get("delete")
                            delete_opt = None if raw_del is None else bool(raw_del)
                            task = await self.close_task(
                                tid,
                                chat_id=payload.get("chat_id"),
                                delete=delete_opt,
                                include_events=bool(payload.get("include_events", False)),
                            )
                            await self._send_http_json(writer, "200 OK", task)
                            return
                    await self._send_http_json(writer, "404 Not Found", {"error": f"Unknown endpoint {method} {path}"})
                    return
                except KeyError as e:
                    await self._send_http_json(writer, "404 Not Found", {"error": str(e)})
                    return
                except PermissionError as e:
                    await self._send_http_json(writer, "403 Forbidden", {"error": str(e)})
                    return
                except ValueError as e:
                    await self._send_http_json(writer, "400 Bad Request", {"error": str(e)})
                    return
                except Exception as e:
                    logger.exception("Task API error (%s %s)", method, path)
                    await self._send_http_json(writer, "500 Internal Server Error", {"error": str(e)})
                    return

            prompt = body.decode(errors="replace").strip()

            if prompt:
                logger.info("Trigger: %d chars", len(prompt))
                trigger_id = uuid.uuid4().hex[:12]
                writer.write(
                    b"HTTP/1.1 200 OK\r\nX-Trigger-Id: " + trigger_id.encode()
                    + b"\r\nContent-Length: 2\r\n\r\nok"
                )
                await writer.drain()
                writer.close()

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
                            await self._app.bot.send_message(
                                chat_id=self.config.chat_id,
                                text=part,
                                disable_web_page_preview=True,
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
            else:
                writer.write(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 5\r\n\r\nempty")
                await writer.drain()
                writer.close()

        await asyncio.start_server(handle, "127.0.0.1", port)
        logger.info("Trigger server on 127.0.0.1:%d", port)
