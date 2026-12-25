"""Live progress of subagents in SEPARATE Telegram messages.

Every Task/Agent launch gets its own message, updated with the subagent's steps.
Steps are read from the subagent transcript
projects/-root/<session>/subagents/agent-<agentId>.jsonl, which is matched to the
launch through agent-<agentId>.meta.json (toolUseId == the Agent's tool_use_id).

Isolated from the main stream: one instance per turn, one asyncio.Task per
subagent (one in the background can outlive the turn); errors are swallowed so they can never break the main answer.
"""
import asyncio
import contextlib
import glob
import html
import json
import logging
import os
import re
from collections.abc import Callable
from pathlib import Path

from telegram.error import RetryAfter

from .tg_send import flood_wait, message_gone, not_modified, with_retry

logger = logging.getLogger(__name__)


def _project_dir(work_dir: str | None = None) -> str:
    """Resolve Claude Code project transcript directory for work_dir."""
    resolved = os.path.abspath(work_dir or os.getcwd())
    slug = re.sub(r"[^a-zA-Z0-9]", "-", resolved)  # the way the CLI names it
    return str(Path.home() / ".claude" / "projects" / slug)


PROJ = _project_dir()
_ICON = {"Bash": "▶️", "Read": "📄", "Write": "✏️", "Edit": "✏️",
         "Grep": "🔎", "Glob": "🔎", "Task": "🤖", "Agent": "🤖",
         "WebFetch": "🌐", "TodoWrite": "📝"}
_MAX_STEPS = 8        # last N steps shown in the message
_EDIT_EVERY = 2.0     # at most once every N seconds (Telegram rate limit)
_POLL = 1.0
_FIND_TIMEOUT = 15
_FINISH_WAIT = 0.5    # how long the turn waits for the final state to appear


def _step_line(block: dict) -> str:
    name = block.get("name", "")
    inp = block.get("input", {}) or {}
    icon = _ICON.get(name, "🔧")
    if name == "Bash":
        d = (inp.get("command", "") or "")[:50]
    elif name in ("Read", "Write", "Edit"):
        d = (inp.get("file_path", "") or "").rsplit("/", 1)[-1]
    elif name in ("Grep", "Glob"):
        d = inp.get("pattern", "")
    elif name in ("Task", "Agent"):
        d = inp.get("description", "")
    else:
        d = inp.get("description", "") or ""
    line = f"{icon} {name}: {d}" if d else f"{icon} {name}"
    return html.escape(line)


def _plural_steps(n: int) -> str:
    return f"{n} step" if n == 1 else f"{n} steps"


def _find_agent_file(tool_use_id: str, project_dir: str | None = None) -> str | None:
    """Find agent-<id>.jsonl by toolUseId in meta.json."""
    for meta in glob.glob(f"{project_dir or PROJ}/*/subagents/*.meta.json"):
        try:
            if json.loads(Path(meta).read_text(encoding="utf-8")).get("toolUseId") == tool_use_id:
                return meta[:-len(".meta.json")] + ".jsonl"
        except Exception:
            continue
    return None


def _read_new(path: str, pos: int, *, last: bool) -> tuple[str, int]:
    """Read what was added to the transcript since `pos`; a half-written line waits for the next time."""
    with open(path, "rb") as f:
        f.seek(pos)
        data = f.read()
    end = len(data) if last else data.rfind(b"\n") + 1
    return data[:end].decode("utf-8", errors="ignore"), pos + end


def _ingest(chunk: str, steps: list[str], prev_final: str) -> str:
    """Parse a chunk of the subagent transcript: append steps, return the last
    meaningful text (the subagent's final output)."""
    final = prev_final
    for line in chunk.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            e = json.loads(line)
        except Exception:
            continue
        if e.get("type") == "assistant":
            for b in (e.get("message", {}).get("content") or []):
                if isinstance(b, dict):
                    if b.get("type") == "tool_use":
                        steps.append(_step_line(b))
                    elif b.get("type") == "text" and b.get("text", "").strip():
                        final = b["text"].strip()
    return final


def _render(header: str, steps: list[str], found: bool, done: bool, final_text: str) -> str:
    lines = [header, *steps[-_MAX_STEPS:]]
    if done:
        lines.append("✅ <b>done</b>" + (f" · {_plural_steps(len(steps))}" if steps else ""))
        if final_text:
            lines.append(f"💬 {html.escape(final_text[:120])}")
    elif not steps:
        lines.append("⏳ working…" if found else "⏳ starting…")
    return "\n".join(lines)


class _ProgressMessage:
    """One message, created and then edited. A failed update is skipped, the next one shows the current state."""

    def __init__(self, bot, chat_id, message_thread_id: int | None):
        self.bot = bot
        self.chat_id = chat_id
        self._thread = {"message_thread_id": message_thread_id} if message_thread_id else {}
        self._id: int | None = None
        self._text = ""
        self._next_edit = 0.0
        self._not_before = 0.0  # flood control, or the last updates failed
        self._failures = 0
        self._deleted = False  # by the user, who does not want to see it

    async def show(self, text: str, *, final: bool = False):
        now = asyncio.get_running_loop().time
        if text == self._text or self._deleted:
            return
        if final:  # there is no next update that could make up for it
            await asyncio.sleep(max(self._not_before - now(), 0))
        elif now() < max(self._next_edit, self._not_before):
            return
        try:
            await with_retry(lambda: self._put(text), what="Subagent message", max_wait=60 if final else 0)
        except Exception as e:
            if not not_modified(e):
                pause = flood_wait(e) if isinstance(e, RetryAfter) else min(_EDIT_EVERY * 2 ** min(self._failures, 5), 30)
                self._failures += 1
                self._not_before = now() + pause
                self._deleted = message_gone(e)
                logger.warning("Subagent message not updated: %s", e)
                return
        self._text = text
        self._failures = 0
        self._next_edit = now() + _EDIT_EVERY

    async def _put(self, text: str):
        if self._id is None:
            msg = await self.bot.send_message(
                self.chat_id, text, parse_mode="HTML", disable_web_page_preview=True, **self._thread)
            self._id = msg.message_id
        else:
            await self.bot.edit_message_text(
                text=text, chat_id=self.chat_id, message_id=self._id,
                parse_mode="HTML", disable_web_page_preview=True)


class SubagentStreamer:
    """One instance per turn. Streams subagents into separate messages."""

    def __init__(
        self,
        bot,
        chat_id,
        message_thread_id: int | None = None,
        work_dir: str | None = None,
        in_background: Callable[[str], bool] = lambda tool_use_id: False,
    ):
        self.bot = bot
        # Whether a subagent goes on although its Agent call has returned
        self._in_background = in_background
        self.chat_id = chat_id
        tid = int(message_thread_id) if message_thread_id else 0
        self.message_thread_id: int | None = tid if tid > 1 else None
        self.project_dir: str | None = _project_dir(work_dir) if work_dir else None
        self._running: dict[str, tuple[asyncio.Task, asyncio.Event]] = {}

    async def start(self, tool_use_id: str, description: str, agent_type: str):
        if not tool_use_id or tool_use_id in self._running:
            return
        done = asyncio.Event()
        task = asyncio.create_task(self._run(tool_use_id, description or "subagent", agent_type or "", done))
        self._running[tool_use_id] = (task, done)

    async def finish(self, tool_use_id: str):
        await self._finish([tool_use_id])

    async def finish_all(self):
        await self._finish(list(self._running))

    async def stop_all(self):
        """Immediately cancel all active subagent progress tasks (e.g. on turn demotion)."""
        items = list(self._running.values())
        self._running.clear()
        tasks = []
        for task, done in items:
            done.set()
            if not task.done():
                task.cancel()
            tasks.append(task)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _finish(self, tool_use_ids: list[str]):
        """The Agent calls have returned: have the final state shown, now or when the subagent is done.

        If Telegram is in trouble, that goes on without the turn.
        """
        tasks = []
        for tool_use_id in tool_use_ids:
            if tool_use_id in self._running:
                task, done = self._running.pop(tool_use_id)
                done.set()
                if not self._in_background(tool_use_id):
                    tasks.append(task)
        if tasks:
            await asyncio.wait(tasks, timeout=_FINISH_WAIT)

    def tracks(self, tool_use_id: str) -> bool:
        return tool_use_id in self._running

    async def _run(self, tool_use_id: str, desc: str, atype: str, done: asyncio.Event):
        header = f"🤖 <b>Subagent</b>: {html.escape(desc)}"
        if atype:
            header += f" <i>[{html.escape(atype)}]</i>"
        message = _ProgressMessage(self.bot, self.chat_id, self.message_thread_id)
        now = asyncio.get_running_loop().time
        give_up_search = now() + _FIND_TIMEOUT
        path: str | None = None
        pos = 0
        steps: list[str] = []
        final_text = ""
        try:
            while True:
                # Checked before reading, so that the last steps are not missed
                last = done.is_set() and not self._in_background(tool_use_id)
                if path is None and (last or now() < give_up_search):
                    path = _find_agent_file(tool_use_id, self.project_dir)
                if path is not None:
                    with contextlib.suppress(OSError):
                        chunk, pos = _read_new(path, pos, last=last)
                        final_text = _ingest(chunk, steps, final_text)
                await message.show(_render(header, steps, path is not None, last, final_text), final=last)
                if last:
                    return
                if done.is_set():
                    await asyncio.sleep(_POLL)
                else:
                    with contextlib.suppress(TimeoutError):
                        async with asyncio.timeout(_POLL):
                            await done.wait()
        except Exception:
            logger.exception("Subagent progress stopped (tool_use_id=%s)", tool_use_id)
