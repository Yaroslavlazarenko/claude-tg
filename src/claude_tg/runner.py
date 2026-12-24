"""Claude Code runner backed by the official claude-agent-sdk."""
import asyncio
import json
import logging
import os
import re
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Any, AsyncIterator

from claude_agent_sdk import (
    TERMINAL_TASK_STATUSES,
    AssistantMessage,
    CLIConnectionError,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    ProcessError,
    ResultMessage,
    StreamEvent,
    SystemMessage,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)

from .header_proxy import HeaderCaptureProxy
from .mcp_sync import compute_mcp_fingerprint

logger = logging.getLogger(__name__)


class EventType(Enum):
    INIT = auto()
    TEXT_DELTA = auto()
    TOOL_START = auto()
    TOOL_USE = auto()
    TOOL_RESULT = auto()
    TEXT_BLOCK = auto()  # a new text block starts: separate it from earlier text
    NOTICE = auto()  # service line for the chat, not part of the answer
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
    active_bg_tasks: int = 0


@dataclass
class BackgroundTask:
    """Work the CLI runs outside the model: a shell command or a subagent."""
    task_id: str
    kind: str = "other"  # "shell" | "agent" | "other"
    description: str = ""
    tool_use_id: str = ""
    foreground: bool = False  # the tool call has not returned: it is the current activity
    started_at: float = field(default_factory=time.monotonic)


_TASK_KINDS = {"local_bash": "shell", "local_agent": "agent", "local_workflow": "agent"}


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

    def parse_sdk(self, message: Any) -> RunnerEvent | None:
        """Parse a typed message from claude-agent-sdk."""
        if isinstance(message, SystemMessage):
            return self._parse_system({"subtype": message.subtype, **(message.data or {})})
        if isinstance(message, StreamEvent):
            return self._parse_stream_event({"event": message.event or {}})
        if isinstance(message, AssistantMessage):
            return self._parse_sdk_assistant(message)
        if isinstance(message, UserMessage):
            return self._parse_sdk_user(message)
        if isinstance(message, ResultMessage):
            return self._parse_sdk_result(message)
        return None

    def _parse_sdk_assistant(self, msg: AssistantMessage) -> RunnerEvent | None:
        usage = msg.usage or {}
        if isinstance(usage, dict):
            turn_input = (
                (usage.get("input_tokens") or 0)
                + (usage.get("cache_read_input_tokens") or 0)
                + (usage.get("cache_creation_input_tokens") or 0)
            )
            if turn_input > 0:
                self._last_turn_input = turn_input

        content = msg.content or []
        for block in content:
            if isinstance(block, ToolUseBlock):
                self._saw_text_delta = False
                return RunnerEvent(
                    type=EventType.TOOL_USE,
                    tool_name=block.name,
                    tool_input=block.input or {},
                    tool_id=block.id,
                )
        # Fallback for non-streaming responses (e.g. proxy fallback with stream=False)
        # where Claude CLI emits full text in AssistantMessage with no text_delta.
        if not self._saw_text_delta:
            texts = [
                block.text
                for block in content
                if isinstance(block, TextBlock) and block.text
            ]
            if texts:
                return RunnerEvent(type=EventType.TEXT_DELTA, text="".join(texts))
        return None

    def _parse_sdk_user(self, msg: UserMessage) -> RunnerEvent | None:
        content = msg.content
        if not isinstance(content, list):
            return None
        for block in content:
            if isinstance(block, ToolResultBlock):
                raw = block.content
                if raw is None:
                    raw_str = ""
                elif isinstance(raw, list):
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
                    raw_str = "\n".join(parts) if parts else f"[multimodal:{len(content)}]"
                elif isinstance(raw, str):
                    raw_str = raw
                else:
                    raw_str = str(raw)
                return RunnerEvent(
                    type=EventType.TOOL_RESULT,
                    text=raw_str,
                    is_error=bool(block.is_error),
                    tool_id=block.tool_use_id,
                )
        return None

    def _parse_sdk_result(self, msg: ResultMessage) -> RunnerEvent:
        model_usage = msg.model_usage or {}
        for model_info in model_usage.values():
            if isinstance(model_info, dict) and model_info.get("contextWindow"):
                self._context_window = model_info["contextWindow"]
                break
        max_ctx = self._context_window

        context_tokens = self._last_turn_input
        if not context_tokens:
            usage = msg.usage or {}
            num_turns = msg.num_turns or 1
            total_input = (
                (usage.get("input_tokens") or 0)
                + (usage.get("cache_read_input_tokens") or 0)
                + (usage.get("cache_creation_input_tokens") or 0)
            )
            if total_input > 0 and num_turns > 0:
                context_tokens = total_input // num_turns

        used_pct = None
        if context_tokens > 0:
            used_pct = min(round(context_tokens / max_ctx * 100), 100.0)

        self._last_turn_input = 0
        self._saw_text_delta = False

        return RunnerEvent(
            type=EventType.RESULT,
            session_id=msg.session_id or "",
            duration_ms=msg.duration_ms or 0,
            num_turns=msg.num_turns or 0,
            cost_usd=msg.total_cost_usd or 0.0,
            text=msg.result or "",
            is_error=bool(msg.is_error),
            context_pct=used_pct,
        )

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


_ASYNC_AGENT_ID_RE = re.compile(r"\bagentId\s*:\s*([A-Za-z0-9_-]+)")
_MAX_TRACKED_TOOL_NAMES = 200
_MAX_ENDED_BG_TASKS = 200


def _parse_async_agent_launch(text: str) -> tuple[bool, str]:
    """Return (is_async_launch, agent_or_task_id) from an Agent/Task tool result."""
    if not text:
        return False, ""
    if "Async agent launched successfully" in text:
        match = _ASYNC_AGENT_ID_RE.search(text)
        return True, (match.group(1) if match else "")
    if "async_launched" in text:
        try:
            payload = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            payload = None
        if isinstance(payload, dict) and payload.get("status") == "async_launched":
            aid = str(
                payload.get("agentId")
                or payload.get("agent_id")
                or payload.get("task_id")
                or payload.get("taskId")
                or ""
            ).strip()
            return True, aid
    return False, ""


class ClaudeRunner:
    """Manages a persistent Claude Code session via the official claude-agent-sdk.

    Keeps a single ClaudeSDKClient connected across multiple conversation turns,
    eliminating per-turn startup overhead. A background task continuously reads
    messages into an asyncio.Queue so orphan turns from mid-turn injections are
    never lost or deadlocked.
    """

    def __init__(self, work_dir: str, model: str | None = None, max_budget: float | None = None,
                 effort: str | None = None, ultracode: bool = False,
                 env_overrides: dict[str, str] | None = None,
                 session_state_path: Path | None = None,
                 fork_session: bool = False):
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
        self.fork_session: bool = bool(fork_session)
        self._client: ClaudeSDKClient | None = None
        self._connected: bool = False
        self.is_processing = False
        self._parser = StreamParser()
        self._event_queue: asyncio.Queue[RunnerEvent | _EOF | _Error | _Cancelled] = asyncio.Queue()
        self._reader_task: asyncio.Task | None = None
        self._header_proxy: HeaderCaptureProxy | None = None
        self._start_lock: asyncio.Lock = asyncio.Lock()
        self._stderr_lines: deque[str] = deque(maxlen=50)
        self._mcp_fingerprint: str = ""
        # Active background tasks/subagents (task_id -> tool_use_id)
        self._active_bg_tasks: dict[str, str] = {}
        self._bg_task_info: dict[str, BackgroundTask] = {}
        self._ended_bg_tasks: deque[str] = deque(maxlen=_MAX_ENDED_BG_TASKS)
        self._recent_tool_names: dict[str, str] = {}
        self._bg_tasks_last_cleared_at: float = 0.0

    def has_active_background_tasks(self) -> bool:
        """True if one or more background Agent/Task sub-tasks have not finished yet."""
        return bool(self._active_bg_tasks)

    def active_background_task_ids(self) -> frozenset[str]:
        """Snapshot of currently active background task IDs."""
        return frozenset(self._active_bg_tasks)

    def background_tasks(self) -> list[BackgroundTask]:
        """Active commands and subagents, oldest first."""
        result = []
        for task_id, tool_use_id in self._active_bg_tasks.items():
            info = self._bg_task_info.get(task_id) or BackgroundTask(task_id, kind="agent")
            info.tool_use_id = tool_use_id or info.tool_use_id
            info.foreground = bool(info.tool_use_id) and info.tool_use_id in self._recent_tool_names
            result.append(info)
        return result

    @property
    def bg_tasks_last_cleared_at(self) -> float:
        """Monotonic timestamp when the last active background task finished."""
        return self._bg_tasks_last_cleared_at

    def clear_background_tasks(self) -> None:
        """Reset all tracked background task state (on cancel/stop/EOF/respawn)."""
        self._active_bg_tasks.clear()
        self._bg_task_info.clear()
        self._ended_bg_tasks.clear()
        self._recent_tool_names.clear()
        self._bg_tasks_last_cleared_at = 0.0

    def _remember_ended_bg_task(self, task_id: str) -> None:
        if not task_id:
            return
        if task_id in self._ended_bg_tasks:
            try:
                self._ended_bg_tasks.remove(task_id)
            except ValueError:
                pass
        self._ended_bg_tasks.append(task_id)

    def _mark_bg_task_started(
        self, task_id: str, tool_use_id: str = "", kind: str = "agent", description: str = ""
    ) -> None:
        key = (task_id or tool_use_id).strip()
        tid = (tool_use_id or "").strip()
        if not key:
            return
        if key in self._ended_bg_tasks:
            try:
                self._ended_bg_tasks.remove(key)
            except ValueError:
                pass
        # Upgrade a temporary tool_use_id entry once the canonical task_id arrives.
        if task_id and tid and tid != key and tid in self._active_bg_tasks:
            self._active_bg_tasks.pop(tid, None)
            self._bg_task_info.pop(tid, None)
        existing = self._active_bg_tasks.get(key)
        if description or key not in self._bg_task_info:
            self._bg_task_info[key] = BackgroundTask(key, kind=kind, description=description, tool_use_id=tid)
        if existing is None:
            self._active_bg_tasks[key] = tid
            logger.info(
                "Background task started: %s (kind=%s, tool_id=%s, active=%d)",
                key,
                kind,
                tid or "-",
                len(self._active_bg_tasks),
            )
        elif tid and not existing:
            self._active_bg_tasks[key] = tid

    def _mark_bg_task_finished(
        self, task_id: str = "", tool_use_id: str = "", status: str = ""
    ) -> None:
        key = (task_id or "").strip()
        tid = (tool_use_id or "").strip()
        to_remove: list[str] = []
        if key and key in self._active_bg_tasks:
            to_remove.append(key)
        if tid:
            for active_key, active_tid in list(self._active_bg_tasks.items()):
                if active_key not in to_remove and (active_key == tid or active_tid == tid):
                    to_remove.append(active_key)
        for rem in to_remove:
            self._active_bg_tasks.pop(rem, None)
            self._bg_task_info.pop(rem, None)
            self._remember_ended_bg_task(rem)
        if key and key not in to_remove:
            self._remember_ended_bg_task(key)
        if to_remove:
            if not self._active_bg_tasks:
                self._bg_tasks_last_cleared_at = time.monotonic()
            logger.info(
                "Background task finished: %s (status=%s, active=%d)",
                ",".join(to_remove),
                status or "-",
                len(self._active_bg_tasks),
            )

    def _track_background_task_message(self, msg: Any) -> None:
        """Update active background task tracking from SDK SystemMessage lifecycle events."""
        if not isinstance(msg, SystemMessage):
            return
        subtype = getattr(msg, "subtype", None)
        if subtype not in ("task_started", "task_notification", "task_updated"):
            return
        raw = getattr(msg, "data", None)
        data = raw if isinstance(raw, dict) else {}
        task_id = str(getattr(msg, "task_id", None) or data.get("task_id") or "").strip()
        tool_use_id = str(getattr(msg, "tool_use_id", None) or data.get("tool_use_id") or "").strip()

        if subtype == "task_started":
            task_type = str(getattr(msg, "task_type", None) or data.get("task_type") or "")
            description = str(getattr(msg, "description", None) or data.get("description") or "").strip()
            # Older CLIs send no task_type: those only reported subagents here
            kind = _TASK_KINDS.get(task_type, "other") if task_type else "agent"
            self._mark_bg_task_started(task_id, tool_use_id, kind, description)
        elif subtype == "task_notification":
            status = str(getattr(msg, "status", None) or data.get("status") or "").strip().lower()
            if status in TERMINAL_TASK_STATUSES:
                self._mark_bg_task_finished(task_id, tool_use_id, status)
        elif subtype == "task_updated":
            patch = getattr(msg, "patch", None)
            if not isinstance(patch, dict):
                raw_patch = data.get("patch")
                patch = raw_patch if isinstance(raw_patch, dict) else {}
            status = str(getattr(msg, "status", None) or patch.get("status") or "").strip().lower()
            if status in TERMINAL_TASK_STATUSES:
                self._mark_bg_task_finished(task_id, "", status)

    def _record_tool_event(self, event: RunnerEvent) -> None:
        """Track Agent/Task tool calls and results as a fallback for async launches."""
        if event.type == EventType.TOOL_USE:
            if event.tool_id and event.tool_name:
                self._recent_tool_names[event.tool_id] = event.tool_name
                if len(self._recent_tool_names) > _MAX_TRACKED_TOOL_NAMES:
                    oldest = next(iter(self._recent_tool_names))
                    self._recent_tool_names.pop(oldest, None)
            return
        if event.type != EventType.TOOL_RESULT:
            return
        tool_name = self._recent_tool_names.pop(event.tool_id, "") if event.tool_id else ""
        if tool_name in ("Agent", "Task"):
            if event.is_error:
                self._mark_bg_task_finished(tool_use_id=event.tool_id, status="failed")
                return
            is_async, aid = _parse_async_agent_launch(event.text)
            if is_async:
                key = aid or event.tool_id
                if key and key not in self._ended_bg_tasks:
                    self._mark_bg_task_started(key, event.tool_id)
            else:
                # Synchronous Agent/Task already finished inside this tool call.
                self._mark_bg_task_finished(tool_use_id=event.tool_id, status="completed")
        elif not event.is_error and event.text:
            is_async, aid = _parse_async_agent_launch(event.text)
            if is_async:
                key = aid or event.tool_id
                if key and key not in self._ended_bg_tasks:
                    self._mark_bg_task_started(key, event.tool_id)

    def _on_stderr_line(self, line: str) -> None:
        cleaned = (line or "").strip()
        if cleaned:
            self._stderr_lines.append(cleaned)

    def _recent_stderr(self) -> str:
        return "\n".join(self._stderr_lines)[-2000:].strip()

    @property
    def start_lock(self) -> asyncio.Lock:
        """Lock guarding Claude client creation (shared with auto-updater)."""
        return self._start_lock

    @property
    def process_alive(self) -> bool:
        """True if the SDK client is connected."""
        return self._connected and self._client is not None

    @property
    def mcp_fingerprint(self) -> str:
        """SHA-256 fingerprint of claude-tg-mcp captured when the client started."""
        return self._mcp_fingerprint

    def is_mcp_stale(self, current: str | None = None) -> bool:
        """True if the live client was spawned with an outdated claude-tg-mcp fingerprint."""
        if not self.process_alive or not self._mcp_fingerprint:
            return False
        target = current if current is not None else compute_mcp_fingerprint().digest
        return bool(target) and target != self._mcp_fingerprint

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
        self.fork_session = False
        self._clear_persisted_session()

    async def _ensure_process(self):
        """Start and connect ClaudeSDKClient if not running or MCP server code changed."""
        current_fp = ""
        if self.process_alive and self._client is not None:
            if not self._mcp_fingerprint or self.has_pending_events():
                return
            current_fp = compute_mcp_fingerprint().digest
            if not self.is_mcp_stale(current_fp):
                return

        async with self._start_lock:
            if self.process_alive and self._client is not None:
                if not self._mcp_fingerprint or self.has_pending_events():
                    return
                if not current_fp:
                    current_fp = compute_mcp_fingerprint().digest
                if not self.is_mcp_stale(current_fp):
                    return
                logger.info(
                    "claude-tg-mcp changed on disk; restarting Claude SDK client to refresh schemas (resume=%s)",
                    self.session_id or "new",
                )
            await self._spawn_process()

    async def _build_options(self) -> ClaudeAgentOptions:
        """Build ClaudeAgentOptions preserving header proxy, permissions, and settings."""
        # IS_SANDBOX=1 allows bypassPermissions when running as root.
        proc_env = {"IS_SANDBOX": "1", **self.env_overrides}
        upstream_base = (
            proc_env.get("ANTHROPIC_BASE_URL")
            or os.environ.get("ANTHROPIC_BASE_URL")
            or ""
        ).strip()
        if upstream_base.startswith(("http://", "https://")):
            if self._header_proxy is None or self._header_proxy.upstream_url != upstream_base.rstrip("/"):
                if self._header_proxy is not None:
                    await self._header_proxy.stop()
                self._header_proxy = HeaderCaptureProxy(upstream_base)
            try:
                proc_env["ANTHROPIC_BASE_URL"] = await self._header_proxy.start()
            except Exception as e:
                logger.warning("HeaderCaptureProxy failed to start, using direct URL: %s", e)

        is_task = self.env_overrides.get("CLAUDE_TG_IS_TASK") == "1"
        chat_id_str = (self.env_overrides.get("TELEGRAM_CHAT_ID") or "").strip()
        is_supergroup = chat_id_str.startswith("-")
        raw_port = (self.env_overrides.get("CLAUDE_TG_TRIGGER_PORT") or "").strip()
        has_task_api = bool(raw_port and raw_port != "0")
        duet_prompt: str | None = None
        if is_task:
            raw_thread_id = (self.env_overrides.get("TELEGRAM_THREAD_ID") or "").strip()
            task_id = raw_thread_id or (self.env_overrides.get("CLAUDE_TG_TASK_ID") or "").strip()
            if raw_thread_id:
                duet_prompt = (
                    "You are running inside a dedicated Telegram Forum Topic Task "
                    f"(thread_id={raw_thread_id}). "
                    "Work autonomously and finish as much independent work as possible before asking the user. "
                    "This task topic is a full independent session: use subagents (`Agent`, including parallel "
                    "`Explore` or worker calls) whenever it speeds up searching across multiple files/sources, "
                    "provides independent verification, or keeps your context clean. "
                    "If blocked on a decision or approval (without ask_user_with_buttons), call "
                    "`set_task_status(status='needs_input', summary='<short question>')` so the main chat is notified. "
                    "When you finish your final reply, the bot automatically marks this task `done` and notifies the main chat."
                )
            else:
                duet_prompt = (
                    "You are running as a headless background Task "
                    f"(task_id={task_id}) with no separate Telegram topic. "
                    "Work autonomously and finish as much independent work as possible before asking the user. "
                    "This background task is a full independent session: use subagents (`Agent`, including parallel "
                    "`Explore` or worker calls) whenever it speeds up searching across multiple files/sources, "
                    "provides independent verification, or keeps your context clean. "
                    "Do NOT send progress chatter directly to Telegram (avoid `send_telegram_message` / `ask_user_with_buttons`). "
                    "If blocked on a decision or approval, call "
                    "`set_task_status(status='needs_input', summary='<short question>')` so the main chat is notified. "
                    "When you finish your final reply, the bot automatically marks this task `done` and wakes the main chat with your result."
                )
        elif is_supergroup or has_task_api:
            duet_prompt = (
                "You are the main Telegram thread (Claude Duet-style). "
                "Answer quick questions, lookups, and small edits inline here. "
                "When the user sends a list of several independent items or a larger multi-step background job, "
                "answer the quick items inline and immediately start separate parallel Tasks via `create_task` "
                "for the larger independent pieces so this main chat stays responsive. "
                "Track tasks with `list_tasks` / `get_task_status`, send follow-ups with `message_task`, "
                "and close completed ones with `close_task`. "
                "You may also receive internal `[TASK EVENT]` triggers when a background task finishes (`done`) "
                "or gets blocked (`needs_input`). Read the event payload, reply to the user with a concise summary "
                "and topic link (or clearly ask for their decision on `needs_input`), and close finished tasks "
                "with `close_task` when appropriate."
            )

        system_prompt: dict[str, Any] = {"type": "preset", "preset": "claude_code"}
        if duet_prompt:
            system_prompt["append"] = duet_prompt

        return ClaudeAgentOptions(
            cwd=self.work_dir,
            # Keep the default Claude Code system prompt & user/project/local settings.
            system_prompt=system_prompt,
            setting_sources=["user", "project", "local"],
            permission_mode="bypassPermissions",
            include_partial_messages=True,
            max_buffer_size=100 * 1024 * 1024,  # 100MB for large tool outputs / images
            model=self.model or None,
            effort=None if self.ultracode else (self.effort or None),
            settings='{"ultracode": true}' if self.ultracode else None,
            max_budget_usd=self.max_budget if self.max_budget else None,
            resume=self.session_id or None,
            fork_session=bool(self.fork_session and self.session_id),
            env=proc_env,
            stderr=self._on_stderr_line,
        )

    async def _spawn_process(self):
        """Connect a new ClaudeSDKClient (caller holds _start_lock)."""
        await self._cleanup_reader()

        # Disconnect stale client if any
        if self._client is not None:
            try:
                await self._client.disconnect()
            except Exception:
                pass
            self._client = None
            self._connected = False
            self._mcp_fingerprint = ""

        # Clear stale queue items and stderr buffer from previous process
        while not self._event_queue.empty():
            try:
                self._event_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        self._stderr_lines.clear()
        self.clear_background_tasks()

        options = await self._build_options()
        # Capture fingerprint before connect() so concurrent updates during startup
        # are detected on the next turn rather than silently masked.
        spawn_fingerprint = compute_mcp_fingerprint().digest
        client = ClaudeSDKClient(options=options)
        await client.connect()
        self._client = client
        self._connected = True
        self._mcp_fingerprint = spawn_fingerprint
        logger.info(
            "Started Claude SDK client (resume=%s, fork_session=%s)",
            self.session_id or "new",
            bool(options.fork_session),
        )

        self._reader_task = asyncio.create_task(
            self._message_reader(), name="sdk-reader"
        )

    async def _send_prompt(self, text: str):
        """Send a user message through ClaudeSDKClient."""
        if not self._client or not self.process_alive:
            raise RuntimeError("Process not alive")
        await self._client.query(text)

    async def _message_reader(self):
        """Background task: continuously read SDK messages into _event_queue."""
        client = self._client
        if client is None:
            return
        try:
            async for msg in client.receive_messages():
                self._track_background_task_message(msg)
                try:
                    event = self._parser.parse_sdk(msg)
                except Exception as e:
                    logger.warning("Failed to parse SDK message (%s): %r", e, msg)
                    continue

                if event:
                    self._record_tool_event(event)
                    if event.type == EventType.TOOL_USE:
                        logger.info(
                            "Tool call: %s(%s)",
                            event.tool_name,
                            json.dumps(event.tool_input, ensure_ascii=False)[:200],
                        )
                    elif event.type == EventType.TOOL_RESULT:
                        status = "error" if event.is_error else "ok"
                        logger.info("Tool result: %s (%s, %d chars)", event.tool_name, status, len(event.text))
                    if event.session_id and event.type in (EventType.INIT, EventType.RESULT):
                        if event.session_id != self.session_id:
                            self.session_id = event.session_id
                            self.fork_session = False
                            self._save_persisted_session(event.session_id)
                    if event.type == EventType.RESULT:
                        event.active_bg_tasks = len(self._active_bg_tasks)
                        if not event.model and self._header_proxy:
                            event.model = self._header_proxy.consume_last_routed_model() or ""
                    await self._event_queue.put(event)

            # Stream ended (EOF)
            self._connected = False
            self.clear_background_tasks()
            await self._event_queue.put(_EOF(stderr=self._recent_stderr(), returncode=0))
        except asyncio.CancelledError:
            return
        except ProcessError as e:
            self._connected = False
            self.clear_background_tasks()
            logger.error("Claude SDK process error: %s", e)
            stderr_text = (getattr(e, "stderr", None) or self._recent_stderr() or str(e))[:2000]
            rc = getattr(e, "exit_code", None)
            await self._event_queue.put(_EOF(stderr=stderr_text, returncode=rc if rc is not None else 1))
        except Exception as e:
            self._connected = False
            self.clear_background_tasks()
            logger.error("Background SDK reader crashed: %s", e)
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
            # Should not happen: _watch_orphan_turns picks up orphan turns.
            # If this shows up in the log, some turn lost its events.
            logger.warning("Drained %d pending queue items (lost turn output?)", drained)

    def has_pending_events(self) -> bool:
        """Check if there are pending events in the queue (from mid-turn injections)."""
        return not self._event_queue.empty()

    async def read_pending_turn(self) -> AsyncIterator[RunnerEvent]:
        """Yield events from a pending turn (injected mid-turn). Reads until RESULT or empty."""
        async for event in self._read_until_result():
            yield event

    async def run(self, prompt: str) -> AsyncIterator[RunnerEvent]:
        """Send prompt and yield events until turn completes (RESULT).

        The SDK client is kept connected after RESULT for subsequent calls.
        If the process died, a new client is started automatically.
        Caller manages is_processing flag.
        """
        try:
            await self._ensure_process()
            await self._drain_pending()
            await self._send_prompt(prompt)
            async for event in self._read_until_result():
                yield event

        except (BrokenPipeError, ConnectionResetError, CLIConnectionError) as e:
            logger.error("Claude SDK connection error: %s", e)
            yield RunnerEvent(
                type=EventType.TEXT_DELTA,
                text=f"\n❌ Process error: {e}",
            )

        finally:
            if not self.process_alive:
                self._connected = False
                self._client = None

    async def inject(self, prompt: str) -> None:
        """Send a message to the running client mid-turn.

        The CLI queues it and processes after the current turn.
        Orphaned turn events are safely consumed by the background
        reader into the queue and drained on the next run() call.
        """
        if not self.process_alive or self._client is None:
            raise RuntimeError("Cannot inject: process not alive")
        await self._send_prompt(prompt)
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
        """Stop the running turn and disconnect using the public SDK API."""
        if self._client is None and not self._connected:
            self.clear_background_tasks()
            return
        await self._cleanup_reader()
        client = self._client
        try:
            if client is not None:
                try:
                    await asyncio.wait_for(client.interrupt(), timeout=2.0)
                except Exception as e:
                    logger.debug("Ignoring interrupt error during cancel: %s", e)
                try:
                    await client.disconnect()
                except Exception as e:
                    logger.debug("Ignoring disconnect error during cancel: %s", e)
        finally:
            if self._header_proxy:
                self._header_proxy.clear()
            while not self._event_queue.empty():
                try:
                    self._event_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
            await self._event_queue.put(_Cancelled())
            self.clear_background_tasks()
            self.is_processing = False
            self._connected = False
            self._client = None
            self._mcp_fingerprint = ""

    async def stop(self) -> None:
        """Gracefully disconnect the SDK client."""
        if self._client is None and not self._connected:
            if self._header_proxy:
                self._header_proxy.clear()
            self.clear_background_tasks()
            self._client = None
            self._mcp_fingerprint = ""
            return
        client = self._client
        try:
            if client is not None:
                await client.disconnect()
        except Exception as e:
            logger.debug("Error during stop(): %s", e)
        finally:
            await self._cleanup_reader()
            if self._header_proxy:
                self._header_proxy.clear()
            self.clear_background_tasks()
            self.is_processing = False
            self._connected = False
            self._client = None
            self._mcp_fingerprint = ""
