"""Persisted UI preferences and task list."""
import json
import logging
import os
import time

from telegram import InlineKeyboardButton, InlineKeyboardMarkup

from .message_context import normalize_thread_id
from .session import _MAX_CLOSED_TASKS, _ChatSession
from .message_chain import TOOL_MODE_DESCRIPTIONS, TOOL_MODES, normalize_tool_mode, tool_mode_button_label

logger = logging.getLogger(__name__)


class StateMixin:
    """Persisted UI preferences and task list."""

    def _load_ui_prefs(self) -> dict[str, dict]:
        if not self._ui_prefs_path.is_file():
            return {}
        try:
            data = json.loads(self._ui_prefs_path.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning("Failed to load UI prefs from %s: %s", self._ui_prefs_path, e)
            return {}
        return data if isinstance(data, dict) else {}

    def _save_ui_prefs(self) -> None:
        try:
            self._ui_prefs_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._ui_prefs_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self._ui_prefs, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self._ui_prefs_path)
        except Exception as e:
            logger.warning("Failed to save UI prefs to %s: %s", self._ui_prefs_path, e)

    def get_tool_mode(self, chat_id: int) -> str:
        """Return effective tool display mode for chat_id ('compact', 'full', or 'off')."""
        entry = self._ui_prefs.get(str(chat_id))
        if isinstance(entry, dict):
            raw = (entry.get("tool_mode") or "").strip().lower()
            if raw in TOOL_MODES:
                return raw
        return normalize_tool_mode(getattr(self.config, "tool_mode", "compact"))

    def set_tool_mode(self, chat_id: int, mode: str) -> str:
        """Persist tool display mode for chat_id and return the normalized mode."""
        normalized = normalize_tool_mode(mode)
        key = str(chat_id)
        entry = self._ui_prefs.get(key)
        if not isinstance(entry, dict):
            entry = {}
        entry["tool_mode"] = normalized
        self._ui_prefs[key] = entry
        self._save_ui_prefs()
        return normalized

    def get_main_topic_id(self, chat_id: int | None = None) -> int | None:
        """Return persisted main forum topic thread_id for chat_id, or None."""
        cid = chat_id if chat_id is not None else self.config.chat_id
        entry = self._ui_prefs.get(str(cid))
        if not isinstance(entry, dict):
            return None
        try:
            raw = entry.get("main_topic_id")
            return normalize_thread_id(int(raw)) if raw else None
        except (TypeError, ValueError):
            return None

    def set_main_topic_id(self, chat_id: int, thread_id: int | None) -> int | None:
        """Persist main forum topic thread_id for chat_id and sync the main _ChatSession."""
        tid = normalize_thread_id(thread_id)
        key = str(chat_id)
        entry = self._ui_prefs.get(key)
        if not isinstance(entry, dict):
            entry = {}
        if tid is not None:
            entry["main_topic_id"] = tid
            self._ui_prefs[key] = entry
        else:
            entry.pop("main_topic_id", None)
            if entry:
                self._ui_prefs[key] = entry
            else:
                self._ui_prefs.pop(key, None)
        self._save_ui_prefs()

        main_chat = self._chats.get(chat_id)
        if main_chat is not None:
            main_chat.is_main = True
            main_chat.thread_id = tid
            main_chat.has_topic = tid is not None
            if tid is not None:
                main_chat.runner.env_overrides["TELEGRAM_THREAD_ID"] = str(tid)
            else:
                main_chat.runner.env_overrides.pop("TELEGRAM_THREAD_ID", None)
        return tid

    def _stream_keyboard(self, chat_id: int) -> InlineKeyboardMarkup:
        mode = self.get_tool_mode(chat_id)
        return InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("🛑 Cancel", callback_data="claude_cancel"),
                    InlineKeyboardButton(
                        tool_mode_button_label(mode),
                        callback_data=f"tools:toggle:{chat_id}",
                    ),
                ]
            ]
        )

    @staticmethod
    def _tools_selector_text(mode: str) -> str:
        norm = normalize_tool_mode(mode)
        desc = TOOL_MODE_DESCRIPTIONS[norm]
        return f"🛠 Tool output: {norm} — {desc}\n\nPick a mode or use /tools [compact|full|off]"

    @staticmethod
    def _tools_selector_keyboard(current_mode: str) -> InlineKeyboardMarkup:
        cur = normalize_tool_mode(current_mode)
        buttons = []
        for mode in TOOL_MODES:
            label = tool_mode_button_label(mode)
            if mode == cur:
                label = f"✓ {label}"
            buttons.append(InlineKeyboardButton(label, callback_data=f"tools:set:{mode}"))
        return InlineKeyboardMarkup([buttons])

    def _load_tasks_state(self) -> None:
        if not self._tasks_state_path.is_file():
            return
        try:
            items = json.loads(self._tasks_state_path.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning("Failed to load tasks state: %s", e)
            return
        if not isinstance(items, list):
            return
        for item in items:
            try:
                cid = int(item["chat_id"])
                tid = normalize_thread_id(item.get("thread_id"))
                if not tid:
                    continue
                raw_main_cid = item.get("main_chat_id")
                main_cid = int(raw_main_cid) if raw_main_cid else None
                session = _ChatSession(
                    cid,
                    self.config,
                    thread_id=tid,
                    title=str(item.get("title") or ""),
                    work_dir=item.get("work_dir") or self.config.work_dir,
                    has_topic=bool(item.get("has_topic", True)),
                    main_chat_id=main_cid,
                )
                saved_status = str(item.get("status") or "idle")
                if saved_status in ("running", "working"):
                    saved_status = "idle"
                session.status = saved_status
                session.status_note = str(item.get("status_note") or "")
                session.fallback_reason = str(item.get("fallback_reason") or "")
                session.topic_deleted = bool(item.get("topic_deleted", False))
                session.last_prompt = str(item.get("last_prompt") or "")
                session.last_reply = str(item.get("last_reply") or "")
                session.last_activity = float(item.get("last_activity") or time.time())
                self._tasks[(cid, tid)] = session
            except Exception as e:
                logger.warning("Skipping invalid task state entry %r: %s", item, e)
        self._prune_closed_tasks()

    def _prune_closed_tasks(self, max_closed: int = _MAX_CLOSED_TASKS) -> int:
        """Keep at most max_closed most recent closed tasks in memory."""
        if max_closed < 0:
            return 0
        closed_items = [
            (idx, key, task)
            for idx, (key, task) in enumerate(self._tasks.items())
            if task.status == "closed"
            and not task.runner.is_processing
            and task.debounce_task is None
            and task.inject_task is None
        ]
        if len(closed_items) <= max_closed:
            return 0
        closed_items.sort(key=lambda item: (item[2].last_activity, item[0]), reverse=True)
        to_remove = closed_items[max_closed:]
        for _, key, _ in to_remove:
            self._tasks.pop(key, None)
        return len(to_remove)

    def _save_tasks_state(self) -> None:
        try:
            self._prune_closed_tasks()
            self._tasks_state_path.parent.mkdir(parents=True, exist_ok=True)
            data = []
            for t in self._tasks.values():
                entry = {
                    "chat_id": t.chat_id,
                    "thread_id": t.thread_id,
                    "has_topic": t.has_topic,
                    "title": t.title,
                    "work_dir": t.work_dir,
                    "status": "idle" if t.status in ("running", "working") else t.status,
                    "status_note": t.status_note[:300],
                    "last_prompt": t.last_prompt[:500],
                    "last_reply": t.last_reply[:1000],
                    "last_activity": t.last_activity,
                }
                if t.fallback_reason:
                    entry["fallback_reason"] = t.fallback_reason
                if t.topic_deleted:
                    entry["topic_deleted"] = True
                if t.main_chat_id is not None and t.main_chat_id != t.chat_id:
                    entry["main_chat_id"] = t.main_chat_id
                data.append(entry)
            tmp = self._tasks_state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self._tasks_state_path)
        except Exception as e:
            logger.warning("Failed to save tasks state: %s", e)
