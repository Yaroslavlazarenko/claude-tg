"""Live status message and typing heartbeat for headless background tasks."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from telegram import InlineKeyboardButton, InlineKeyboardMarkup
from telegram.error import BadRequest, Forbidden, NetworkError, RetryAfter, TelegramError, TimedOut

from .formatter import format_tool_call
from .runner import BackgroundTask

logger = logging.getLogger(__name__)

_MAX_MESSAGE_LEN = 4000
_MAX_TITLE_LEN = 48
_MAX_ACTIVITY_LEN = 60
_MAX_BUTTON_TITLE_LEN = 18
_MAX_STOP_BUTTONS = 6
_BUTTONS_PER_ROW = 2


def format_elapsed(seconds: float) -> str:
    """Format elapsed seconds compactly (e.g. '15s', '2m 10s', '1h 5m')."""
    total = max(0, int(seconds))
    if total < 60:
        return f"{total}s"
    if total < 3600:
        mins, secs = divmod(total, 60)
        return f"{mins}m {secs}s" if secs else f"{mins}m"
    hours, rem = divmod(total, 3600)
    mins = rem // 60
    return f"{hours}h {mins}m" if mins else f"{hours}h"


def _compact_text(raw: str, max_len: int) -> str:
    clean = " ".join((raw or "").replace("\r", " ").replace("\n", " ").split())
    if len(clean) <= max_len:
        return clean
    return clean[: max(1, max_len - 1)].rstrip() + "…"


def _retry_after_seconds(exc: RetryAfter, default: float = 5.0) -> float:
    val = getattr(exc, "retry_after", None)
    if val is None:
        return default
    total_seconds = getattr(val, "total_seconds", None)
    if callable(total_seconds):
        return max(0.5, float(total_seconds()))
    try:
        return max(0.5, float(val))
    except (TypeError, ValueError):
        return default


def is_active_headless_task(task: Any) -> bool:
    """Return True if task is an actively running headless background task."""
    if not getattr(task, "is_task", False):
        return False
    if getattr(task, "has_topic", False):
        return False
    if getattr(task, "status", "") == "closed":
        return False
    runner = getattr(task, "runner", None)
    is_processing = bool(getattr(runner, "is_processing", False)) if runner is not None else False
    deferred_done = bool(getattr(task, "deferred_task_done", False))
    has_bg = False
    if runner is not None and hasattr(runner, "has_active_background_tasks"):
        try:
            has_bg = bool(runner.has_active_background_tasks())
        except Exception:
            has_bg = False
    return is_processing or deferred_done or has_bg


# Raw activity such as `Bash({"command": "pytest -q"})`, usually cut off inside the JSON
_RAW_TOOL_CALL = re.compile(r"([^\s(]+)\((\{.*)?\)", re.DOTALL)
_JSON_TEXT_FIELD = re.compile(r'"(\w+)": "((?:[^"\\]|\\.)*)("?)', re.DOTALL)


def _tool_line(activity: str) -> str:
    """Show a raw tool call the way the chat does; anything else is returned as is."""
    match = _RAW_TOOL_CALL.fullmatch(activity)
    if not match:
        return activity
    args: dict[str, str] = {}
    for key, value, closed in _JSON_TEXT_FIELD.findall(match[2] or ""):
        try:
            value = json.loads(f'"{value}"')
        except ValueError:
            pass  # cut inside an escape sequence
        args.setdefault(key, value if closed else value + "…")
    return format_tool_call(match[1], args)


def _tool_in_flight(task: Any) -> str:
    """The tool call the turn is busy with, "" while Claude thinks or writes."""
    activity = task.current_activity or ""
    # Subagents are named from the runner's list, which knows when they finish
    if task.activity_over or activity.startswith(("subagent: ", "🤖")):
        return ""
    return _compact_text(_tool_line(activity), _MAX_ACTIVITY_LEN)


def _with_names(head: str, work: list[BackgroundTask]) -> str:
    names = ", ".join(t.description for t in work if t.description)
    return f"{head}: {names}" if names else head


def _work_text(work: list[BackgroundTask]) -> str:
    """Name running commands and subagents, e.g. `running: npm test · waiting for 1 subagent`."""
    agents = [t for t in work if t.kind == "agent"]
    jobs = [t for t in work if t.kind != "agent"]
    if not jobs:
        head = "waiting for subagent" if len(agents) == 1 else f"waiting for {len(agents)} subagents"
        return _compact_text(_with_names(head, agents), _MAX_ACTIVITY_LEN)
    noun = "commands" if all(t.kind == "shell" for t in jobs) else "jobs"
    head = "running" if len(jobs) == 1 else f"running {len(jobs)} {noun}"
    tail = f" · waiting for {len(agents)} subagent{'s' if len(agents) > 1 else ''}" if agents else ""
    return _compact_text(_with_names(head, jobs), _MAX_ACTIVITY_LEN - len(tail)) + tail


def _current_work(task: Any) -> tuple[str, list[BackgroundTask], float | None]:
    """What the task does, the work running beside that, and the monotonic start of a
    command or subagent it waits for (None: the activity is a step of the turn)."""
    runner = task.runner
    note = _compact_text(task.status_note or "", _MAX_ACTIVITY_LEN)
    if task.status == "needs_input":
        return f"⏳ {note or 'waiting for your answer'}", [], None

    work = runner.background_tasks()
    has_agent = any(t.kind == "agent" for t in work)
    # A command whose tool call has not returned is the current step, or a step of a subagent
    steps = [t for t in work if t.foreground and t.kind != "agent"]
    beside = [t for t in work if t.kind == "agent" or not t.foreground]
    # When the main turn and the last background work ended (only meaningful for a deferred task)
    all_over = max(runner.bg_tasks_last_cleared_at, task.deferred_done_since)

    if runner.is_processing:
        activity = _tool_in_flight(task)
        # After the main turn, a turn without new steps only wraps up, and next to a subagent
        # the steps may be the subagent's: then the background work says more than "thinking"
        wraps_up = task.deferred_task_done and (has_agent or task.activity_since <= all_over)
        if not activity and not wraps_up and not any(t.foreground for t in work):
            activity = note or "thinking…"
        if activity and (has_agent or len(steps) < 2):
            return activity, beside, None

    # Between turns, or the turn itself waits for subagents or for several commands
    shown = beside if has_agent else work
    if shown:
        return _work_text(shown), [], min(t.started_at for t in shown)
    if task.deferred_task_done:
        text = f"finishing up — {note}" if note else "finishing up"
        return _compact_text(text, _MAX_ACTIVITY_LEN), [], all_over or None
    return "", [], None


def _task_activity_text(
    task: Any,
    *,
    now: float | None = None,
    now_mono: float | None = None,
    turn_started: float = 0.0,
) -> str:
    """`activity (time; work beside it)`, or "" for an idle task.

    The time is how long the task has been doing what the text says, not the age of the turn.
    """
    activity, beside, since = _current_work(task)
    if not activity:
        return ""
    mono = time.monotonic() if now_mono is None else now_mono
    if since is not None:
        seconds = mono - since
    else:  # turns that Claude starts itself report no first step, so the turn's age is the limit
        turn_age = (time.time() if now is None else now) - (turn_started or task.turn_started or task.last_activity)
        # Without a first step (0.0) the clock itself would count: the time since the computer was started
        seconds = min(turn_age, mono - task.activity_since) if task.activity_since else turn_age
    details = format_elapsed(seconds)
    if beside:
        details += f"; {_work_text(beside)}"
    return f"{activity} ({details})"


def fit_message(lines: list[str]) -> str:
    """Join lines; those that do not fit into one message become `… and N more`."""
    length = 0
    for idx, line in enumerate(lines):
        length += len(line) + 1
        if length > _MAX_MESSAGE_LEN - 40:
            return "\n".join([*lines[:idx], f"… and {len(lines) - idx} more"])
    return "\n".join(lines)


def build_status_message(
    tasks: list[Any],
    *,
    now: float | None = None,
    now_mono: float | None = None,
    started_fallback: dict[tuple[int, int], float] | None = None,
) -> tuple[str, InlineKeyboardMarkup, tuple[tuple[tuple[str, str], ...], ...]]:
    """Render compact status text, inline stop keyboard, and a comparable markup signature."""
    lines: list[str] = [f"⚙️ Background: {len(tasks)}"]
    for task in tasks:
        tid = int(task.thread_id)
        title = _compact_text(task.title or f"Task {tid}", _MAX_TITLE_LEN)
        started = task.turn_started or (started_fallback or {}).get((int(task.chat_id), tid), 0.0)
        activity = _task_activity_text(task, now=now, now_mono=now_mono, turn_started=started)
        lines.append(f"• {title} — {activity}" if activity else f"• {title}")
    text = fit_message(lines)

    rows: list[list[InlineKeyboardButton]] = []
    if len(tasks) == 1:
        tid = int(tasks[0].thread_id)
        rows.append([InlineKeyboardButton("⏹ Stop", callback_data=f"stop_bg:{tid}")])
    elif len(tasks) > 1:
        btn_items: list[InlineKeyboardButton] = []
        for task in tasks[:_MAX_STOP_BUTTONS]:
            tid = int(task.thread_id)
            short_title = _compact_text(task.title or f"#{tid}", _MAX_BUTTON_TITLE_LEN)
            btn_items.append(
                InlineKeyboardButton(f"⏹ {short_title}", callback_data=f"stop_bg:{tid}")
            )
        for i in range(0, len(btn_items), _BUTTONS_PER_ROW):
            rows.append(btn_items[i : i + _BUTTONS_PER_ROW])

    markup = InlineKeyboardMarkup(rows)
    sig = tuple(tuple((btn.text, str(btn.callback_data or "")) for btn in row) for row in rows)
    return text, markup, sig


class BgStatusIndicator:
    """Maintains a single editable status message + typing heartbeat for headless tasks."""

    def __init__(
        self,
        *,
        chat_id: int,
        get_tasks: Callable[[], list[Any]],
        is_main_busy: Callable[[], bool] | None = None,
        state_path: Path | None = None,
        poll_interval: float = 1.0,
        edit_interval: float = 6.0,
        typing_interval: float = 4.5,
        time_fn: Callable[[], float] | None = None,
        monotonic_fn: Callable[[], float] | None = None,
    ):
        self.chat_id = int(chat_id)
        self._get_tasks = get_tasks
        self._is_main_busy = is_main_busy or (lambda: False)
        self._state_path = state_path
        self.poll_interval = float(poll_interval)
        self.edit_interval = float(edit_interval)
        self.typing_interval = float(typing_interval)
        self._time = time_fn or time.time
        self._monotonic = monotonic_fn or time.monotonic

        self._lock = asyncio.Lock()
        self._wake = asyncio.Event()
        self._message_id: int | None = None
        self._pinned: bool = False
        self._last_text: str = ""
        self._last_markup_sig: tuple[tuple[tuple[str, str], ...], ...] | None = None
        self._last_edit_at: float = 0.0
        self._last_typing_at: float = 0.0
        self._backoff_until: float = 0.0
        self._typing_backoff_until: float = 0.0
        self._pin_backoff_until: float = 0.0
        self._started_fallback: dict[tuple[int, int], float] = {}
        self._stopped: bool = False

    @property
    def message_id(self) -> int | None:
        return self._message_id

    @property
    def pinned(self) -> bool:
        return self._pinned

    def notify(self) -> None:
        """Wake the background watcher promptly after task lifecycle changes."""
        self._wake.set()

    def _load_persisted_message_id(self) -> tuple[int, int] | None:
        state = self._load_persisted_state()
        if state is None:
            return None
        return state[0], state[1]

    def _load_persisted_state(self) -> tuple[int, int, bool] | None:
        if not self._state_path or not self._state_path.is_file():
            return None
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
            cid = int(data.get("chat_id") or 0)
            mid = int(data.get("message_id") or 0)
            pinned = bool(data.get("pinned", False))
            if cid and mid:
                return cid, mid, pinned
        except Exception as e:
            logger.debug("Failed to read bg_status state from %s: %s", self._state_path, e)
        return None

    def _save_persisted_message_id(self, message_id: int, *, pinned: bool = False) -> None:
        if not self._state_path:
            return
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._state_path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(
                    {
                        "chat_id": self.chat_id,
                        "message_id": int(message_id),
                        "pinned": bool(pinned),
                    }
                ),
                encoding="utf-8",
            )
            tmp.replace(self._state_path)
        except Exception as e:
            logger.debug("Failed to save bg_status state to %s: %s", self._state_path, e)

    def _clear_persisted_message_id(self) -> None:
        if not self._state_path:
            return
        try:
            self._state_path.unlink(missing_ok=True)
        except Exception as e:
            logger.debug("Failed to remove bg_status state %s: %s", self._state_path, e)

    def _reset_local_message_state(self) -> None:
        self._message_id = None
        self._pinned = False
        self._last_text = ""
        self._last_markup_sig = None
        self._last_edit_at = 0.0

    def _active_tasks(self, now_wall: float) -> list[Any]:
        active = [t for t in self._get_tasks() if is_active_headless_task(t)]
        active.sort(
            key=lambda t: (
                float(getattr(t, "turn_started", 0.0) or 0.0)
                or float(getattr(t, "last_activity", 0.0) or 0.0),
                int(t.thread_id or 0),
            )
        )
        live_keys: set[tuple[int, int]] = set()
        for t in active:
            key = (int(t.chat_id), int(t.thread_id))
            live_keys.add(key)
            if key not in self._started_fallback:
                self._started_fallback[key] = now_wall
        for stale in list(self._started_fallback.keys()):
            if stale not in live_keys:
                self._started_fallback.pop(stale, None)
        return active

    async def _pin_message(self, bot: Any, chat_id: int, message_id: int) -> bool:
        """Silently pin a status message. Return True if pinned, False otherwise."""
        if not bot or not hasattr(bot, "pin_chat_message"):
            return False
        now_mono = self._monotonic()
        if now_mono < self._pin_backoff_until:
            return False
        try:
            res = await bot.pin_chat_message(
                chat_id=chat_id,
                message_id=message_id,
                disable_notification=True,
            )
            return res is not False
        except RetryAfter as e:
            self._pin_backoff_until = self._monotonic() + _retry_after_seconds(e)
            logger.debug("bg_status pin_chat_message RetryAfter: %s", e)
            return False
        except (Forbidden, BadRequest) as e:
            logger.debug("bg_status pin_chat_message unavailable (%s): %s", message_id, e)
            return False
        except (TimedOut, NetworkError, asyncio.TimeoutError) as e:
            logger.debug("bg_status pin_chat_message transient error (%s): %s", message_id, e)
            return False
        except TelegramError as e:
            logger.debug("bg_status pin_chat_message failed (%s): %s", message_id, e)
            return False
        except Exception as e:
            logger.debug("bg_status pin_chat_message unexpected error (%s): %s", message_id, e)
            return False

    async def _unpin_message(
        self,
        bot: Any,
        chat_id: int,
        message_id: int,
        *,
        timeout: float | None = None,
    ) -> bool:
        """Best-effort unpin of a status message before deletion."""
        if not bot or not hasattr(bot, "unpin_chat_message"):
            return False
        now_mono = self._monotonic()
        if now_mono < self._pin_backoff_until:
            return False
        coro = bot.unpin_chat_message(chat_id=chat_id, message_id=message_id)
        try:
            if timeout is not None:
                await asyncio.wait_for(coro, timeout=timeout)
            else:
                await coro
            return True
        except RetryAfter as e:
            self._pin_backoff_until = self._monotonic() + _retry_after_seconds(e)
            logger.debug("bg_status unpin_chat_message RetryAfter: %s", e)
            return False
        except (Forbidden, BadRequest) as e:
            logger.debug("bg_status unpin_chat_message skipped (%s): %s", message_id, e)
            return False
        except (TimedOut, NetworkError, asyncio.TimeoutError) as e:
            logger.debug("bg_status unpin_chat_message transient error (%s): %s", message_id, e)
            return False
        except TelegramError as e:
            logger.debug("bg_status unpin_chat_message failed (%s): %s", message_id, e)
            return False
        except Exception as e:
            logger.debug("bg_status unpin_chat_message unexpected error (%s): %s", message_id, e)
            return False

    async def _unpin_and_delete(
        self,
        bot: Any,
        chat_id: int,
        message_id: int,
        *,
        force_unpin: bool = False,
        timeout: float | None = None,
    ) -> bool:
        """Unpin best-effort (if pinned or forced) and then delete a status message."""
        if force_unpin or self._pinned:
            unpinned = await self._unpin_message(bot, chat_id, message_id, timeout=timeout)
            if unpinned and not force_unpin:
                self._pinned = False
        return await self._delete_message(bot, chat_id, message_id, timeout=timeout)

    async def _delete_message(self, bot: Any, chat_id: int, message_id: int, *, timeout: float | None = None) -> bool:
        """Delete a status message. Return True if gone (deleted or already missing)."""
        if not bot or not hasattr(bot, "delete_message"):
            return False
        coro = bot.delete_message(chat_id=chat_id, message_id=message_id)
        try:
            if timeout is not None:
                await asyncio.wait_for(coro, timeout=timeout)
            else:
                await coro
            return True
        except BadRequest as e:
            msg = str(e).lower()
            if "can't be deleted" in msg or "cant be deleted" in msg:
                # Older than 48 h: do not leave "running: …" standing in the chat
                await self._close_message(bot, chat_id, message_id)
                return True
            if "not found" in msg:
                logger.debug("bg_status message %s already gone: %s", message_id, e)
                return True
            logger.warning("bg_status delete_message BadRequest (%s): %s", message_id, e)
            return False
        except RetryAfter as e:
            self._backoff_until = self._monotonic() + _retry_after_seconds(e)
            logger.debug("bg_status delete_message RetryAfter: %s", e)
            return False
        except (TimedOut, NetworkError, asyncio.TimeoutError) as e:
            logger.debug("bg_status delete_message transient error (%s): %s", message_id, e)
            return False
        except TelegramError as e:
            logger.warning("bg_status delete_message failed (%s): %s", message_id, e)
            return False
        except Exception as e:
            logger.debug("bg_status delete_message unexpected error (%s): %s", message_id, e)
            return False

    async def _close_message(self, bot: Any, chat_id: int, message_id: int) -> None:
        """Replace a status message that Telegram no longer lets us delete (best effort)."""
        try:
            await asyncio.wait_for(
                bot.edit_message_text(chat_id=chat_id, message_id=message_id, text="⚙️ Background: finished"),
                timeout=5.0,
            )
        except (TelegramError, asyncio.TimeoutError) as e:
            logger.info("bg_status message %s could not be closed: %s", message_id, e)

    async def cleanup_stale(self, bot: Any) -> bool:
        """Unpin best-effort and delete an orphaned status message persisted from a previous bot process."""
        async with self._lock:
            persisted = self._load_persisted_state()
            if not persisted:
                return False
            cid, mid, _pinned = persisted
            if self._message_id == mid:
                return False
            gone = await self._unpin_and_delete(bot, cid, mid, force_unpin=True, timeout=5.0)
            if gone:
                self._clear_persisted_message_id()
            return gone

    async def cleanup_message(self, bot: Any, *, timeout: float = 3.0) -> bool:
        """Unpin best-effort and delete the currently live status message during stop/restart."""
        async with self._lock:
            mid = self._message_id
            cid = self.chat_id
            if mid is None:
                return False
            gone = await self._unpin_and_delete(bot, cid, mid, timeout=timeout)
            if gone:
                self._reset_local_message_state()
                self._clear_persisted_message_id()
            return gone

    async def _maybe_send_typing(self, bot: Any, now_mono: float) -> None:
        if not bot or not hasattr(bot, "send_chat_action"):
            return
        if self._is_main_busy():
            return
        if now_mono < self._typing_backoff_until:
            return
        if self._last_typing_at > 0.0 and (now_mono - self._last_typing_at) < self.typing_interval:
            return
        try:
            await bot.send_chat_action(chat_id=self.chat_id, action="typing")
            self._last_typing_at = now_mono
        except RetryAfter as e:
            self._typing_backoff_until = now_mono + _retry_after_seconds(e)
            logger.debug("bg_status typing RetryAfter: %s", e)
        except (TimedOut, NetworkError) as e:
            logger.debug("bg_status typing transient error: %s", e)
        except Exception as e:
            logger.debug("bg_status typing failed: %s", e)

    async def tick(self, bot: Any) -> None:
        """Reconcile the live status message and typing heartbeat with active headless tasks."""
        if not bot or not self.chat_id:
            return
        async with self._lock:
            now_wall = self._time()
            now_mono = self._monotonic()
            active = self._active_tasks(now_wall)

            if not active:
                self._last_typing_at = 0.0
                if self._message_id is not None and now_mono >= self._backoff_until:
                    gone = await self._unpin_and_delete(bot, self.chat_id, self._message_id)
                    if gone:
                        self._reset_local_message_state()
                        self._clear_persisted_message_id()
                return

            # Fire typing heartbeat while headless tasks are active
            await self._maybe_send_typing(bot, now_mono)

            if now_mono < self._backoff_until:
                return

            text, markup, sig = build_status_message(
                active, now=now_wall, now_mono=now_mono, started_fallback=self._started_fallback
            )

            # Create status message once when none exists
            if self._message_id is None:
                try:
                    sent = await bot.send_message(
                        chat_id=self.chat_id,
                        text=text,
                        disable_notification=True,
                        disable_web_page_preview=True,
                        reply_markup=markup,
                    )
                    mid = getattr(sent, "message_id", None)
                    if mid is not None:
                        self._message_id = int(mid)
                        self._last_text = text
                        self._last_markup_sig = sig
                        self._last_edit_at = now_mono
                        self._pinned = await self._pin_message(bot, self.chat_id, self._message_id)
                        self._save_persisted_message_id(self._message_id, pinned=self._pinned)
                except RetryAfter as e:
                    self._backoff_until = now_mono + _retry_after_seconds(e)
                    logger.debug("bg_status send_message RetryAfter: %s", e)
                except (TimedOut, NetworkError) as e:
                    logger.debug("bg_status send_message transient error: %s", e)
                except Exception as e:
                    logger.warning("bg_status send_message failed: %s", e)
                return

            # Skip edit if nothing changed
            if text == self._last_text and sig == self._last_markup_sig:
                return

            # Throttle edits to avoid flood limits
            if self._last_edit_at > 0.0 and (now_mono - self._last_edit_at) < self.edit_interval:
                return

            try:
                await bot.edit_message_text(
                    chat_id=self.chat_id,
                    message_id=self._message_id,
                    text=text,
                    disable_web_page_preview=True,
                    reply_markup=markup,
                )
                self._last_text = text
                self._last_markup_sig = sig
                self._last_edit_at = now_mono
            except BadRequest as e:
                msg = str(e).lower()
                if "message is not modified" in msg:
                    self._last_text = text
                    self._last_markup_sig = sig
                    self._last_edit_at = now_mono
                elif (
                    "message to edit not found" in msg
                    or "message_id_invalid" in msg
                    or "message can't be edited" in msg
                    or "message cant be edited" in msg
                ):
                    logger.info(
                        "bg_status message %s not editable (%s); will recreate on next tick",
                        self._message_id,
                        e,
                    )
                    self._reset_local_message_state()
                    self._clear_persisted_message_id()
                else:
                    logger.warning("bg_status edit_message_text BadRequest: %s", e)
            except RetryAfter as e:
                self._backoff_until = now_mono + _retry_after_seconds(e)
                logger.debug("bg_status edit_message_text RetryAfter: %s", e)
            except (TimedOut, NetworkError) as e:
                logger.debug("bg_status edit_message_text transient error: %s", e)
            except Exception as e:
                logger.warning("bg_status edit_message_text failed: %s", e)

    async def run(self, get_bot: Callable[[], Any]) -> None:
        """Background watcher loop. Exits cleanly when cancelled or stopped."""
        self._stopped = False
        while not self._stopped:
            try:
                self._wake.clear()
                bot = get_bot()
                if bot is not None:
                    await self.tick(bot)
                try:
                    async with asyncio.timeout(self.poll_interval):
                        await self._wake.wait()
                except asyncio.TimeoutError:
                    pass
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("bg_status watcher error")
                await asyncio.sleep(self.poll_interval)
