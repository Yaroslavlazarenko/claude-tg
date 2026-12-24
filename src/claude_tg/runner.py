"""Claude Code CLI subprocess manager with persistent streaming process."""
import asyncio
import json
import logging
import os
import signal
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import AsyncIterator

from .header_proxy import HeaderCaptureProxy

logger = logging.getLogger(__name__)


class EventType(Enum):
    INIT = auto()
    TEXT_DELTA = auto()
    TOOL_START = auto()
    TOOL_USE = auto()
    TOOL_RESULT = auto()
    RESULT = auto()


@dataclass
class RunnerEvent:
    type: EventType
    text: str = ""
    tool_name: str = ""
    tool_input: dict = field(default_factory=dict)
    tool_id: str = ""
    is_error: bool = False
    session_id: str = ""
    duration_ms: int = 0
    num_turns: int = 0
    cost_usd: float = 0.0
    context_pct: float | None = None
    model: str = ""


# Queue sentinel types — signal EOF or errors from the background reader.


@dataclass
class _EOF:
    """Process stdout closed."""
    stderr: str = ""
    returncode: int = 0


@dataclass
class _Error:
    """Background reader crashed."""
    message: str = ""


@dataclass
class _Cancelled:
    """Turn was cancelled via cancel()."""


class StreamParser:
    """Parse NDJSON stream events from Claude Code CLI."""

    def __init__(self):
        self._last_turn_input: int = 0  # Track last turn's input tokens
        self._context_window: int = 200_000  # Updated from modelUsage when available
        self._saw_text_delta: bool = False  # Guards fallback text extraction on stream=False

    def parse(self, data: dict) -> RunnerEvent | None:
        if not isinstance(data, dict):
            return None
        event_type = data.get("type")

        if event_type == "system":
            return self._parse_system(data)
        elif event_type == "stream_event":
            return self._parse_stream_event(data)
        elif event_type == "assistant":
            return self._parse_assistant(data)
        elif event_type == "user":
            return self._parse_user(data)
        elif event_type == "result":
            return self._parse_result(data)
        return None

    def _parse_system(self, data: dict) -> RunnerEvent | None:
        subtype = data.get("subtype")
        if subtype == "init":
            return RunnerEvent(
                type=EventType.INIT,
                session_id=data.get("session_id", ""),
            )
        if subtype == "compact_boundary":
            meta = data.get("compact_metadata") or {}
            pre = meta.get("pre_tokens")
            post = meta.get("post_tokens")
            if isinstance(pre, int) and isinstance(post, int):
                msg = f"🗜 Context compacted: {pre:,} → {post:,} tokens"
            else:
                msg = "🗜 Context compacted"
            return RunnerEvent(type=EventType.TEXT_DELTA, text=msg)
        return None

    def _parse_stream_event(self, data: dict) -> RunnerEvent | None:
        inner = data.get("event", {})
        inner_type = inner.get("type")

        if inner_type == "content_block_delta":
            delta = inner.get("delta", {})
            if delta.get("type") == "text_delta":
                txt = delta.get("text", "")
                if txt:
                    self._saw_text_delta = True
                return RunnerEvent(
                    type=EventType.TEXT_DELTA,
                    text=txt,
                )

        elif inner_type == "content_block_start":
            block = inner.get("content_block", {})
            if block.get("type") == "tool_use":
                return RunnerEvent(
                    type=EventType.TOOL_START,
                    tool_name=block.get("name", ""),
                )

        return None

    def _parse_assistant(self, data: dict) -> RunnerEvent | None:
        # Track per-turn input tokens from assistant message usage
        msg = data.get("message")
        if not isinstance(msg, dict):
            return None
        usage = msg.get("usage") or {}
        if isinstance(usage, dict):
            turn_input = (
                (usage.get("input_tokens") or 0)
                + (usage.get("cache_read_input_tokens") or 0)
                + (usage.get("cache_creation_input_tokens") or 0)
            )
            if turn_input > 0:
                self._last_turn_input = turn_input

        content = msg.get("content")
        if not isinstance(content, list):
            return None
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                self._saw_text_delta = False
                return RunnerEvent(
                    type=EventType.TOOL_USE,
                    tool_name=block.get("name", ""),
                    tool_input=block.get("input", {}),
                    tool_id=block.get("id", ""),
                )
        # Fallback for non-streaming responses (e.g. proxy fallback with stream=False)
        # where Claude CLI emits full text in the `assistant` event with no text_delta.
        if not self._saw_text_delta:
            texts = [
                block.get("text", "")
                for block in content
                if isinstance(block, dict) and block.get("type") == "text" and block.get("text")
            ]
            if texts:
                return RunnerEvent(type=EventType.TEXT_DELTA, text="".join(texts))
        return None

    def _parse_user(self, data: dict) -> RunnerEvent | None:
        msg = data.get("message")
        if not isinstance(msg, dict):
            return None
        content = msg.get("content")
        if not isinstance(content, list):
            return None
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                raw = block.get("content", "")
                # Multimodal results (e.g. Read on PNG) come as a list of
                # content blocks. Flatten to a string so downstream logging /
                # formatting doesn't silently report "1 chars" or crash.
                if isinstance(raw, list):
                    parts = []
                    for p in raw:
                        if not isinstance(p, dict):
                            continue
                        ptype = p.get("type")
                        if ptype == "text":
                            parts.append(p.get("text", ""))
                        elif ptype == "image":
                            src = p.get("source", {})
                            mime = src.get("media_type", "image")
                            parts.append(f"[{mime}]")
                        else:
                            parts.append(f"[{ptype}]")
                    raw = "\n".join(parts) if parts else f"[multimodal:{len(content)}]"
                elif not isinstance(raw, str):
                    raw = str(raw)
                return RunnerEvent(
                    type=EventType.TOOL_RESULT,
                    text=raw,
                    is_error=block.get("is_error", False),
                    tool_id=block.get("tool_use_id", ""),
                )
        return None

    def _parse_result(self, data: dict) -> RunnerEvent:
        # Compute context usage percentage.
        # Prefer last turn's actual input tokens (from assistant messages).
        # Fall back to averaging cumulative usage across turns.
        used_pct = None

        # Get context window from modelUsage; remember across calls
        model_usage = data.get("modelUsage") or {}
        for model_info in model_usage.values():
            if isinstance(model_info, dict) and model_info.get("contextWindow"):
                self._context_window = model_info["contextWindow"]
                break
        max_ctx = self._context_window

        # Prefer per-turn tracking (accurate), fall back to averaging (approximate)
        context_tokens = self._last_turn_input
        if not context_tokens:
            usage = data.get("usage") or {}
            num_turns = data.get("num_turns") or 1
            total_input = (
                (usage.get("input_tokens") or 0)
                + (usage.get("cache_read_input_tokens") or 0)
                + (usage.get("cache_creation_input_tokens") or 0)
            )
            if total_input > 0 and num_turns > 0:
                context_tokens = total_input // num_turns

        if context_tokens > 0:
            used_pct = min(round(context_tokens / max_ctx * 100), 100.0)

        # Reset for next execution
        self._last_turn_input = 0
        self._saw_text_delta = False

        return RunnerEvent(
            type=EventType.RESULT,
            session_id=data.get("session_id", ""),
            duration_ms=data.get("duration_ms", 0),
            num_turns=data.get("num_turns", 0),
            cost_usd=data.get("total_cost_usd", 0.0),
            text=data.get("result", ""),
            context_pct=used_pct,
        )


_BUILTIN_TOOLS = [
    "Bash()", "Edit()", "MultiEdit()", "Write()", "Read()",
    "Glob()", "Grep()", "WebFetch()", "WebSearch()",
    "Task()", "TodoWrite()", "NotebookEdit()", "NotebookRead()",
]


def _discover_mcp_servers(work_dir: str) -> list[str]:
    """Read registered MCP server names from Claude config files."""
    from pathlib import Path

    servers = set()
    for path in [
        Path.home() / ".claude.json",
        Path(work_dir) / ".mcp.json",
    ]:
        if path.is_file():
            try:
                with open(path) as f:
                    data = json.load(f)
                for name in data.get("mcpServers", {}):
                    servers.add(f"mcp__{name}")
            except (json.JSONDecodeError, OSError):
                pass
    return sorted(servers)


class ClaudeRunner:
    """Manages a persistent Claude Code CLI subprocess with streaming I/O.

    Uses --input-format stream-json to keep a single process alive across
    multiple conversation turns, eliminating per-turn startup overhead.
    New messages are written to stdin as NDJSON; events are read from stdout.

    A background task continuously reads stdout into an asyncio.Queue,
    preventing pipe buffer deadlocks when injected turns produce unread output.
    """

    def __init__(self, work_dir: str, model: str | None = None, max_budget: float | None = None,
                 effort: str | None = None, ultracode: bool = False,
                 env_overrides: dict[str, str] | None = None,
                 session_state_path: Path | None = None):
        self.work_dir = work_dir
        self.model = model
        self.max_budget = max_budget
        self.effort = effort
        # ultracode is not an --effort value (that flag rejects it); it's a
        # session settings key. Enabling it = xhigh effort + dynamic workflows.
        self.ultracode = ultracode
        self.env_overrides: dict[str, str] = dict(env_overrides or {})
        self.session_state_path: Path | None = Path(session_state_path) if session_state_path else None
        self.session_id: str | None = self._load_persisted_session()
        self.process: asyncio.subprocess.Process | None = None
        self.is_processing = False
        self._parser = StreamParser()
        self._event_queue: asyncio.Queue[RunnerEvent | _EOF | _Error | _Cancelled] = asyncio.Queue()
        self._reader_task: asyncio.Task | None = None
        self._header_proxy: HeaderCaptureProxy | None = None
        self._start_lock: asyncio.Lock = asyncio.Lock()

    @property
    def start_lock(self) -> asyncio.Lock:
        """Lock guarding Claude CLI process creation (shared with auto-updater)."""
        return self._start_lock

    @property
    def process_alive(self) -> bool:
        """True if the Claude subprocess is running."""
        return self.process is not None and self.process.returncode is None

    def _load_persisted_session(self) -> str | None:
        if not self.session_state_path or not self.session_state_path.exists():
            return None
        try:
            data = json.loads(self.session_state_path.read_text(encoding="utf-8"))
            sid = str(data.get("session_id") or "").strip()
            if sid:
                logger.info("Loaded persisted session_id=%s from %s", sid, self.session_state_path)
                return sid
        except Exception as e:
            logger.warning("Failed to load session state from %s: %s", self.session_state_path, e)
        return None

    def _save_persisted_session(self, sid: str) -> None:
        if not self.session_state_path or not sid:
            return
        try:
            self.session_state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.session_state_path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps({"session_id": sid, "updated_at": time.time()}),
                encoding="utf-8",
            )
            tmp.replace(self.session_state_path)
        except Exception as e:
            logger.warning("Failed to save session state to %s: %s", self.session_state_path, e)

    def _clear_persisted_session(self) -> None:
        if not self.session_state_path:
            return
        try:
            if self.session_state_path.exists():
                self.session_state_path.unlink()
        except Exception as e:
            logger.warning("Failed to remove session state %s: %s", self.session_state_path, e)

    def clear_session(self):
        self.session_id = None
        self._clear_persisted_session()

    async def _ensure_process(self):
        """Start Claude process if not already running."""
        if self.process_alive:
            return

        async with self._start_lock:
            if self.process_alive:
                return
            await self._spawn_process()

    async def _spawn_process(self):
        """Spawn a new Claude CLI subprocess (caller holds _start_lock)."""

        # Clean up old reader task
        if self._reader_task and not self._reader_task.done():
            self._reader_task.cancel()
            try:
                await self._reader_task
            except asyncio.CancelledError:
                pass
            self._reader_task = None

        # Clear stale queue items from previous process
        while not self._event_queue.empty():
            try:
                self._event_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

        cmd = [
            "claude",
            "-p",
            "--output-format", "stream-json",
            "--input-format", "stream-json",
            "--verbose",
            "--include-partial-messages",
        ]

        # Seamless: всегда пропускаем пермишены — интерактивные промпты в Telegram
        # некуда нажать (ловушка). Под root Claude Code блокирует
        # --dangerously-skip-permissions, но IS_SANDBOX=1 снимает блокировку
        # (env выставляется ниже при запуске процесса).
        cmd.append("--dangerously-skip-permissions")

        if self.session_id:
            cmd.extend(["--resume", self.session_id])
        if self.model:
            cmd.extend(["--model", self.model])
        if self.ultracode:
            # ultracode → xhigh + dynamic workflow orchestration, via the
            # session settings key (the headless --effort flag rejects "ultracode").
            cmd.extend(["--settings", '{"ultracode": true}'])
        elif self.effort:
            cmd.extend(["--effort", self.effort])
        if self.max_budget:
            cmd.extend(["--max-budget-usd", str(self.max_budget)])

        # IS_SANDBOX=1 разрешает --dangerously-skip-permissions под root.
        proc_env = {**os.environ, "IS_SANDBOX": "1", **self.env_overrides}
        upstream_base = proc_env.get("ANTHROPIC_BASE_URL", "").strip()
        if upstream_base.startswith(("http://", "https://")):
            if self._header_proxy is None or self._header_proxy.upstream_url != upstream_base.rstrip("/"):
                if self._header_proxy is not None:
                    await self._header_proxy.stop()
                self._header_proxy = HeaderCaptureProxy(upstream_base)
            try:
                proc_env["ANTHROPIC_BASE_URL"] = await self._header_proxy.start()
            except Exception as e:
                logger.warning("HeaderCaptureProxy failed to start, using direct URL: %s", e)

        self.process = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=self.work_dir,
            env=proc_env,
            limit=100 * 1024 * 1024,  # 100MB
        )
        logger.info("Started Claude process pid=%s", self.process.pid)

        # Start background stdout reader
        self._reader_task = asyncio.create_task(
            self._stdout_reader(), name=f"stdout-reader-{self.process.pid}"
        )

    async def _send_stdin(self, text: str):
        """Write a user message to stdin as NDJSON."""
        if not self.process_alive or not self.process.stdin:
            raise RuntimeError("Process not alive")

        msg = json.dumps({
            "type": "user",
            "message": {"role": "user", "content": text}
        }, ensure_ascii=False) + "\n"

        self.process.stdin.write(msg.encode())
        await self.process.stdin.drain()

    async def _stdout_reader(self):
        """Background task: continuously read stdout into _event_queue.

        Runs for the entire lifetime of the subprocess. Ensures the pipe
        is always being drained, preventing buffer-full deadlocks.
        """
        try:
            while True:
                line = await self.process.stdout.readline()
                if not line:  # EOF — process exited
                    await self.process.wait()
                    stderr_text = ""
                    # Always read stderr — CLI may write errors even with rc=0
                    try:
                        stderr_bytes = await self.process.stderr.read()
                        stderr_text = stderr_bytes.decode().strip()[:2000] if stderr_bytes else ""
                    except Exception:
                        pass
                    await self._event_queue.put(
                        _EOF(stderr=stderr_text, returncode=self.process.returncode or 0)
                    )
                    return

                line_str = line.decode().strip()
                if not line_str:
                    continue

                try:
                    data = json.loads(line_str)
                except json.JSONDecodeError:
                    await self._event_queue.put(
                        RunnerEvent(type=EventType.TEXT_DELTA, text=line_str)
                    )
                    continue

                try:
                    event = self._parser.parse(data)
                except Exception as e:
                    logger.warning("Failed to parse stream event (%s): %s", e, line_str[:200])
                    continue

                if event:
                    if event.type == EventType.TOOL_USE:
                        logger.info("Tool call: %s(%s)", event.tool_name, json.dumps(event.tool_input, ensure_ascii=False)[:200])
                    elif event.type == EventType.TOOL_RESULT:
                        status = "error" if event.is_error else "ok"
                        logger.info("Tool result: %s (%s, %d chars)", event.tool_name, status, len(event.text))
                    if event.session_id and event.type in (EventType.INIT, EventType.RESULT):
                        if event.session_id != self.session_id:
                            self.session_id = event.session_id
                            self._save_persisted_session(event.session_id)
                    if event.type == EventType.RESULT and not event.model and self._header_proxy:
                        event.model = self._header_proxy.consume_last_routed_model() or ""
                    await self._event_queue.put(event)
        except asyncio.CancelledError:
            return
        except Exception as e:
            logger.error("Background reader crashed: %s", e)
            await self._event_queue.put(_Error(message=str(e)))

    async def _read_until_result(self) -> AsyncIterator[RunnerEvent]:
        """Yield events from the queue until RESULT or EOF/error sentinel."""
        while True:
            try:
                item = await asyncio.wait_for(self._event_queue.get(), timeout=30)
            except asyncio.TimeoutError:
                reader_alive = self._reader_task is not None and not self._reader_task.done()
                if self.process_alive and reader_alive:
                    continue  # Process running — tool may be blocking stdout
                logger.error("Process/reader dead and queue empty — ending turn")
                yield RunnerEvent(
                    type=EventType.TEXT_DELTA,
                    text="\n❌ Process exited unexpectedly",
                )
                return

            if isinstance(item, _Cancelled):
                return

            if isinstance(item, _EOF):
                if item.stderr:
                    yield RunnerEvent(
                        type=EventType.TEXT_DELTA,
                        text=f"\n❌ Error: {item.stderr}",
                    )
                else:
                    # Process exited without output — never leave the user
                    # staring at a "Thinking..." placeholder that silently vanishes
                    rc = item.returncode
                    logger.error("Process EOF with no output (rc=%d)", rc)
                    yield RunnerEvent(
                        type=EventType.TEXT_DELTA,
                        text=f"\n❌ Process exited without response (rc={rc})",
                    )
                return

            if isinstance(item, _Error):
                yield RunnerEvent(
                    type=EventType.TEXT_DELTA,
                    text=f"\n❌ Reader error: {item.message}",
                )
                return

            yield item
            if item.type == EventType.RESULT:
                return

    async def _drain_pending(self):
        """Drain any pending events from the queue (non-blocking)."""
        drained = 0
        while not self._event_queue.empty():
            try:
                item = self._event_queue.get_nowait()
                drained += 1
                if isinstance(item, _EOF):
                    # Don't lose EOF — put it back for _read_until_result
                    await self._event_queue.put(item)
                    break
            except asyncio.QueueEmpty:
                break
        if drained:
            # Сюда попадать не должны: сиротские ходы забирает _watch_orphan_turns
            # в bot.py. Если видишь это в логе — события чьего-то хода потеряны.
            logger.warning("Drained %d pending queue items (потерянный вывод хода?)", drained)

    def has_pending_events(self) -> bool:
        """Check if there are pending events in the queue (from mid-turn injections)."""
        return not self._event_queue.empty()

    async def read_pending_turn(self) -> AsyncIterator[RunnerEvent]:
        """Yield events from a pending turn (injected mid-turn). Reads until RESULT or empty."""
        async for event in self._read_until_result():
            yield event

    async def run(self, prompt: str) -> AsyncIterator[RunnerEvent]:
        """Send prompt and yield events until turn completes (RESULT).

        The process is kept alive after RESULT for subsequent calls.
        If the process died, a new one is started automatically.
        Caller manages is_processing flag.
        """
        try:
            await self._ensure_process()
            await self._drain_pending()
            await self._send_stdin(prompt)
            async for event in self._read_until_result():
                yield event

        except (BrokenPipeError, ConnectionResetError) as e:
            logger.error("Process pipe error: %s", e)
            yield RunnerEvent(
                type=EventType.TEXT_DELTA,
                text=f"\n❌ Process error: {e}",
            )

        finally:
            if not self.process_alive:
                self.process = None

    async def inject(self, prompt: str) -> None:
        """Send a message to the running process mid-turn.

        The CLI queues it and processes after the current turn.
        Orphaned turn events are safely consumed by the background
        reader into the queue and drained on the next run() call.
        """
        if not self.process_alive:
            raise RuntimeError("Cannot inject: process not alive")
        await self._send_stdin(prompt)
        logger.info("Injected mid-turn message (%d chars)", len(prompt))

    async def _cleanup_reader(self):
        """Cancel and await the background reader task."""
        if self._reader_task and not self._reader_task.done():
            self._reader_task.cancel()
            try:
                await self._reader_task
            except asyncio.CancelledError:
                pass
        self._reader_task = None

    async def cancel(self) -> None:
        """Kill the running process (hard stop)."""
        if not self.process:
            return
        await self._cleanup_reader()
        try:
            self.process.send_signal(signal.SIGTERM)
            try:
                await asyncio.wait_for(self.process.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                self.process.kill()
                await self.process.wait()
        except ProcessLookupError:
            pass
        finally:
            if self._header_proxy:
                self._header_proxy.clear()
            while not self._event_queue.empty():
                try:
                    self._event_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
            await self._event_queue.put(_Cancelled())
            self.is_processing = False
            self.process = None

    async def stop(self) -> None:
        """Gracefully stop the process by closing stdin."""
        if not self.process_alive:
            if self._header_proxy:
                self._header_proxy.clear()
            self.process = None
            return
        try:
            self.process.stdin.close()
            try:
                await asyncio.wait_for(self.process.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                self.process.kill()
                await self.process.wait()
        except Exception:
            if self.process:
                try:
                    self.process.kill()
                except ProcessLookupError:
                    pass
        finally:
            await self._cleanup_reader()
            if self._header_proxy:
                self._header_proxy.clear()
            self.is_processing = False
            self.process = None
