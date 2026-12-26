"""Claude Code runner backed by the official claude-agent-sdk."""
import asyncio
import json
import logging
import os
import re
import time
import uuid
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
    model: str = ""  # INIT: the model asked for; RESULT: those that answered
    active_bg_tasks: int = 0
    parent_tool_id: str = ""  # set: a subagent did this, started by that Agent call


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


# A message that a turn did not take in gets a turn of its own, normally at once. The limit is
# for messages that Claude drops without a word, e.g. because a hook blocks them.
_FOLLOW_UP_WAIT = 60.0
_FOLLOW_UP_WAIT_OLD_CLI = 2.0  # older CLIs do not tell what a turn took in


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


def _error_events(text: str) -> tuple[RunnerEvent, RunnerEvent]:
    """An error is a paragraph of its own, it does not continue what Claude was writing."""
    return RunnerEvent(type=EventType.TEXT_BLOCK), RunnerEvent(type=EventType.TEXT_DELTA, text=f"❌ {text}")


class StreamParser:
    """Parse NDJSON stream events from Claude Code CLI."""

    def __init__(self):
        self._last_turn_input: int = 0  # Track last turn's input tokens
        self._context_window: int = 200_000  # Updated from modelUsage when available
        self._streamed_text: str = ""  # Text since the last tool call that arrived as deltas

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

    def _text_not_streamed(self, texts: list[str]) -> RunnerEvent | None:
        """Text of a complete message, unless its deltas have arrived already.

        They have not if the request did not stream: a gateway fallback, the CLI's second try
        after a broken stream, or a message of the CLI itself such as an API error.
        """
        text = "".join(texts)
        if not text or text in self._streamed_text:
            return None
        return RunnerEvent(type=EventType.TEXT_DELTA, text=text)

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
                self._streamed_text = ""
                return RunnerEvent(
                    type=EventType.TOOL_USE,
                    tool_name=block.name,
                    tool_input=block.input or {},
                    tool_id=block.id,
                )
        return self._text_not_streamed([
            block.text
            for block in content
            if isinstance(block, TextBlock) and block.text
        ])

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
        self._streamed_text = ""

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
                model=data.get("model") or "",
            )
        if subtype == "compact_boundary":
            meta = data.get("compact_metadata") or {}
            pre = meta.get("pre_tokens")
            post = meta.get("post_tokens")
            if isinstance(pre, int) and isinstance(post, int):
                msg = f"🗜 Context compacted: {pre:,} → {post:,} tokens"
            else:
                msg = "🗜 Context compacted"
            return RunnerEvent(type=EventType.NOTICE, text=msg)
        return None

    def _parse_stream_event(self, data: dict) -> RunnerEvent | None:
        inner = data.get("event", {})
        inner_type = inner.get("type")

        if inner_type == "content_block_delta":
            delta = inner.get("delta", {})
            if delta.get("type") == "text_delta":
                txt = delta.get("text", "")
                self._streamed_text += txt
                return RunnerEvent(
                    type=EventType.TEXT_DELTA,
                    text=txt,
                )

        elif inner_type == "content_block_start":
            block = inner.get("content_block", {})
            if block.get("type") == "text":
                return RunnerEvent(type=EventType.TEXT_BLOCK)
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
                self._streamed_text = ""
                return RunnerEvent(
                    type=EventType.TOOL_USE,
                    tool_name=block.get("name", ""),
                    tool_input=block.get("input", {}),
                    tool_id=block.get("id", ""),
                )
        return self._text_not_streamed([
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text" and block.get("text")
        ])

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
        self._streamed_text = ""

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


def _read_env_from_claude_settings(name: str, work_dir: str, env: dict[str, str]) -> str:
    """Fall back to Claude settings.json `env` when a variable is not in process env.

    Checks project settings (`settings.local.json`, `settings.json`) before user settings
    (`$CLAUDE_CONFIG_DIR/settings.json` or `~/.claude/settings.json`), matching Claude Code.
    """
    candidates: list[Path] = []
    if work_dir:
        project_claude = Path(work_dir) / ".claude"
        candidates.append(project_claude / "settings.local.json")
        candidates.append(project_claude / "settings.json")
    config_dir = (env.get("CLAUDE_CONFIG_DIR") or os.environ.get("CLAUDE_CONFIG_DIR") or "").strip()
    candidates.append(
        Path(config_dir) / "settings.json" if config_dir else Path.home() / ".claude" / "settings.json"
    )
    for path in candidates:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        settings_env = data.get("env")
        if isinstance(settings_env, dict):
            value = settings_env.get(name)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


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
        self._subagent_parser = StreamParser()
        self._event_queue: asyncio.Queue[RunnerEvent | _EOF | _Error | _Cancelled] = asyncio.Queue()
        self._turn_open: bool = False  # the last event in the queue is not the end of a turn
        self._reader_task: asyncio.Task | None = None
        self._header_proxy: HeaderCaptureProxy | None = None
        self._start_lock: asyncio.Lock = asyncio.Lock()
        self._generation: int = 0  # grows with every cancel() and stop()
        self.main_model: str = ""  # the model this session asks the gateway for
        self.routed_model: str = ""  # the one that answers the running turn right now
        self._model_changed = asyncio.Event()
        self.last_message_at: float = 0.0  # monotonic time of Claude's last sign of life
        self._unanswered: list[str] = []  # uuids of prompts that no finished turn has taken in
        self._names_prompts: bool = False  # the CLI tells which prompts a turn took in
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
            or _read_env_from_claude_settings("ANTHROPIC_BASE_URL", self.work_dir, proc_env)
        ).strip()
        if upstream_base.startswith(("http://", "https://")):
            await self._stop_proxy()
            proxy = HeaderCaptureProxy(upstream_base, on_model=self._on_routed_model)
            try:
                proc_env["ANTHROPIC_BASE_URL"] = await proxy.start()
                self._header_proxy = proxy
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
                    "When asking the user to choose between concrete options (yes/no, A vs B, confirmations), "
                    "prefer `ask_user_with_buttons` over plain-text questions. "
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
                "with `close_task` when appropriate. "
                "When asking the user to choose between concrete options (yes/no, A vs B, confirmations), "
                "prefer `ask_user_with_buttons` over plain-text questions."
            )
        else:
            duet_prompt = (
                "When asking the user to choose between concrete options (yes/no, A vs B, confirmations) "
                "in Telegram, prefer `ask_user_with_buttons` over plain-text questions."
            )

        system_prompt: dict[str, Any] = {"type": "preset", "preset": "claude_code"}
        if duet_prompt:
            system_prompt["append"] = duet_prompt

        settings_dict: dict[str, Any] = {}
        if self.ultracode:
            settings_dict["ultracode"] = True
        if self._header_proxy is not None:
            # Override settings.json `env.ANTHROPIC_BASE_URL` via --settings so Claude Code
            # CLI does not clobber the loopback HeaderCaptureProxy URL on startup.
            settings_dict["env"] = {"ANTHROPIC_BASE_URL": proc_env["ANTHROPIC_BASE_URL"]}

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
            settings=json.dumps(settings_dict) if settings_dict else None,
            max_budget_usd=self.max_budget if self.max_budget else None,
            resume=self.session_id or None,
            fork_session=bool(self.fork_session and self.session_id),
            env=proc_env,
            stderr=self._on_stderr_line,
        )

    async def _stop_proxy(self) -> None:
        proxy, self._header_proxy = self._header_proxy, None
        if proxy:
            await proxy.stop()

    def _detach(self) -> tuple:
        """Take the current process off the runner, in one step without an await.

        So a turn that begins while the process goes away starts a new one, and
        a turn that still reads from the old one cannot get events of the next.
        """
        old = (self._client, self._reader_task, self._header_proxy, self._event_queue)
        while not self._event_queue.empty():
            self._event_queue.get_nowait()
        self._client = self._reader_task = self._header_proxy = None
        self._event_queue = asyncio.Queue()
        self._connected = False
        self._mcp_fingerprint = ""
        self._parser, self._subagent_parser = StreamParser(), StreamParser()
        self._turn_open = False
        self._unanswered.clear()
        self.main_model = self.routed_model = ""
        self.clear_background_tasks()
        return old

    @staticmethod
    async def _dispose(client, reader, proxy, queue, *, interrupt: bool = False) -> None:
        """Shut down a detached process and end the turn that reads from it, if any."""
        try:
            if reader and not reader.done():
                reader.cancel()
                await asyncio.wait({reader})
            if client and interrupt:
                try:
                    await asyncio.wait_for(client.interrupt(), timeout=2.0)
                except Exception as e:
                    logger.debug("Ignoring interrupt error: %s", e)
            if client:
                try:
                    await client.disconnect()
                except Exception as e:
                    logger.debug("Ignoring disconnect error: %s", e)
        finally:
            try:
                if proxy:
                    await proxy.stop()
            finally:
                # Last, with no await after it: whoever cancels a turn marks its
                # message as cancelled before the turn itself closes it
                queue.put_nowait(_Cancelled())

    async def _spawn_process(self):
        """Connect a new ClaudeSDKClient (caller holds _start_lock)."""
        generation = self._generation
        await self._dispose(*self._detach())
        self._stderr_lines.clear()

        options = await self._build_options()
        # Capture fingerprint before connect() so concurrent updates during startup
        # are detected on the next turn rather than silently masked.
        spawn_fingerprint = compute_mcp_fingerprint().digest
        client = ClaudeSDKClient(options=options)
        try:
            await client.connect()
        except BaseException:
            await self._stop_proxy()
            raise
        if generation != self._generation:
            # Cancelled meanwhile, maybe by /clear: then this client resumes the wrong session
            await self._dispose(client, None, self._header_proxy, asyncio.Queue())
            self._header_proxy = None
            return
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
        prompt_id = str(uuid.uuid4())

        async def message():
            yield {
                "type": "user",
                "uuid": prompt_id,  # results list the messages they took in by this
                "message": {"role": "user", "content": text},
                "parent_tool_use_id": None,
            }

        self._unanswered.append(prompt_id)  # first, the result must not overtake it
        try:
            await self._client.query(message())
        except BaseException:
            if prompt_id in self._unanswered:
                self._unanswered.remove(prompt_id)
            raise

    @property
    def unanswered_prompts(self) -> int:
        """Number of prompts Claude has received, but no finished turn has taken in."""
        return len(self._unanswered)

    def _settle_prompts(self, result: ResultMessage) -> None:
        """Strike off the prompts that a finished turn has taken in."""
        taken_in = getattr(result, "user_message_uuids", None)
        if taken_in is None and getattr(result, "user_message_uuid", None):
            taken_in = [result.user_message_uuid]
        if taken_in is not None:
            self._names_prompts = True
            self._unanswered = [p for p in self._unanswered if p not in taken_in]
        elif not self._names_prompts and (getattr(result, "origin", None) or {}).get("kind") in (None, "human"):
            # Older CLIs name no prompts. Claude takes them in order, so at least the
            # oldest is done, unless Claude started this turn itself (another origin)
            del self._unanswered[:1]

    async def wait_for_follow_up(self) -> bool:
        """After a turn: wait for the next one if Claude still owes it. True if it has begun."""
        limit = _FOLLOW_UP_WAIT if self._names_prompts else _FOLLOW_UP_WAIT_OLD_CLI
        deadline = time.monotonic() + limit
        generation = self._generation
        while self._unanswered and not self.has_pending_events():
            if time.monotonic() >= deadline:
                # If the turn comes after all, _watch_orphan_turns delivers it
                logger.warning("No turn for %d message(s) within %.0fs", len(self._unanswered), limit)
                self._unanswered.clear()
                break
            await asyncio.sleep(0.05)
            if generation != self._generation:
                return False  # cancelled, what comes now belongs to a newer turn
        return self.has_pending_events()

    def _on_routed_model(self, model: str) -> None:
        self.routed_model = model
        self._model_changed.set()

    async def routed_models(self) -> AsyncIterator[str]:
        """Yield the model that answers the running turn, now and whenever it changes. Endless."""
        shown = ""
        while True:
            self._model_changed.clear()
            if self.routed_model and self.routed_model != shown:
                shown = self.routed_model
                yield shown
            else:
                await self._model_changed.wait()

    async def _message_reader(self):
        """Background task: continuously read SDK messages into _event_queue."""
        client, queue = self._client, self._event_queue
        if client is None:
            return
        try:
            async for msg in client.receive_messages():
                if not (isinstance(msg, SystemMessage) and msg.subtype == "api_retry"):
                    self.last_message_at = time.monotonic()  # a retry shows that the model is silent
                self._track_background_task_message(msg)
                parent_tool_id = getattr(msg, "parent_tool_use_id", None) or ""
                parser = self._subagent_parser if parent_tool_id else self._parser
                try:
                    event = parser.parse_sdk(msg)
                except Exception as e:
                    logger.warning("Failed to parse SDK message (%s): %r", e, msg)
                    continue

                if event:
                    event.parent_tool_id = parent_tool_id
                    self._record_tool_event(event)
                    if event.type == EventType.TOOL_USE:
                        logger.info(
                            "%s: %s(%s)",
                            "Subagent tool call" if parent_tool_id else "Tool call",
                            event.tool_name,
                            json.dumps(event.tool_input, ensure_ascii=False)[:200],
                        )
                    elif event.type == EventType.TOOL_RESULT:
                        status = "error" if event.is_error else "ok"
                        logger.info("Tool result: %s (%s, %d chars)", event.tool_name, status, len(event.text))
                    if event.parent_tool_id:
                        # Not a step of the main conversation, SubagentStreamer shows these.
                        # Subagents also work between turns, and an event in the queue would
                        # look like a new turn
                        continue
                    if event.session_id and event.type in (EventType.INIT, EventType.RESULT):
                        if event.session_id != self.session_id:
                            self.session_id = event.session_id
                            self.fork_session = False
                            self._save_persisted_session(event.session_id)
                    if event.type == EventType.INIT:
                        # Requests carry the name without a suffix such as [1m]
                        self.main_model = event.model.partition("[")[0]
                        if self._header_proxy:
                            self._header_proxy.main_model = self.main_model
                    if event.type == EventType.RESULT:
                        self._settle_prompts(msg)
                        event.active_bg_tasks = len(self._active_bg_tasks)
                        if not event.model and self._header_proxy:
                            event.model = self._header_proxy.take_models()
                        self.routed_model = ""
                    if event.type == EventType.TEXT_DELTA and isinstance(msg, AssistantMessage):
                        # A complete message, no content_block_start came before it
                        queue.put_nowait(RunnerEvent(type=EventType.TEXT_BLOCK))
                    queue.put_nowait(event)
                    self._turn_open = event.type != EventType.RESULT

            # Stream ended (EOF)
            end = _EOF(stderr=self._recent_stderr(), returncode=0)
        except asyncio.CancelledError:
            return
        except ProcessError as e:
            logger.error("Claude SDK process error: %s", e)
            stderr_text = (getattr(e, "stderr", None) or self._recent_stderr() or str(e))[:2000]
            rc = getattr(e, "exit_code", None)
            end = _EOF(stderr=stderr_text, returncode=rc if rc is not None else 1)
        except Exception as e:
            logger.error("Background SDK reader crashed: %s", e)
            end = _Error(message=str(e))

        self._connected = False
        self.clear_background_tasks()
        if self._turn_open or self._unanswered:  # else nobody waits for anything
            queue.put_nowait(end)
        self._unanswered.clear()
        await self._stop_proxy()

    async def _read_until_result(self, queue: asyncio.Queue | None = None) -> AsyncIterator[RunnerEvent]:
        """Yield events from the queue until RESULT or EOF/error sentinel."""
        if queue is None:
            queue = self._event_queue
        while True:
            try:
                async with asyncio.timeout(30):
                    item = await queue.get()
            except asyncio.TimeoutError:
                reader_alive = self._reader_task is not None and not self._reader_task.done()
                if self.process_alive and reader_alive:
                    continue  # Process running — tool may be blocking stdout
                logger.error("Process/reader dead and queue empty — ending turn")
                for event in _error_events("Process exited unexpectedly"):
                    yield event
                return

            if isinstance(item, _Cancelled):
                return

            if isinstance(item, (_EOF, _Error)):
                if isinstance(item, _Error):
                    text = f"Reader error: {item.message}"
                elif item.stderr:
                    text = f"Error: {item.stderr}"
                else:
                    # Process exited without output — never leave the user
                    # staring at a "Thinking..." placeholder that silently vanishes
                    logger.error("Process EOF with no output (rc=%d)", item.returncode)
                    text = f"Process exited without response (rc={item.returncode})"
                for event in _error_events(text):
                    yield event
                return

            yield item
            if item.type == EventType.RESULT:
                return

    def has_pending_events(self) -> bool:
        """True if a turn has begun that nobody reads yet, e.g. one that Claude started itself."""
        return not self._event_queue.empty()

    def read_pending_turn(self) -> AsyncIterator[RunnerEvent]:
        """Yield events of a turn that has begun without run(). Reads until RESULT."""
        return self._read_until_result(self._event_queue)

    async def run(self, prompt: str) -> AsyncIterator[RunnerEvent]:
        """Send prompt and yield events until turn completes (RESULT).

        If Claude has just started a turn itself, that turn comes first, from its
        beginning. It takes the prompt in, or wait_for_follow_up() reports another one.

        The SDK client is kept connected after RESULT for subsequent calls.
        If the process died, a new client is started automatically.
        Caller manages is_processing flag.
        """
        generation = self._generation
        try:
            await self._ensure_process()
            if generation != self._generation:
                return  # cancelled while Claude was starting
            queue = self._event_queue
            await self._send_prompt(prompt)
            async for event in self._read_until_result(queue):
                yield event

        except (BrokenPipeError, ConnectionResetError, CLIConnectionError) as e:
            logger.error("Claude SDK connection error: %s", e)
            for event in _error_events(f"Process error: {e}"):
                yield event

    async def inject(self, prompt: str) -> None:
        """Send a message to the running client mid-turn.

        Claude takes it in at the next step of the running turn, or else
        starts another turn for it, see wait_for_follow_up().
        """
        if not self.process_alive or self._client is None:
            raise RuntimeError("Cannot inject: process not alive")
        await self._send_prompt(prompt)
        logger.info("Injected mid-turn message (%d chars)", len(prompt))

    async def cancel(self) -> None:
        """Stop the running turn and disconnect using the public SDK API."""
        await self._shut_down(interrupt=True)

    async def stop(self) -> None:
        """Gracefully disconnect the SDK client."""
        # In the middle of a turn Claude would ignore the disconnect for 5 s
        await self._shut_down(interrupt=self.is_processing)

    async def _shut_down(self, *, interrupt: bool) -> None:
        was_processing = self.is_processing
        self._generation += 1
        await self._dispose(*self._detach(), interrupt=interrupt)
        if was_processing:  # else a turn may have begun meanwhile, with a process of its own
            self.is_processing = False
