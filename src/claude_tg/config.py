"""Configuration from environment variables."""
import logging
import os
from functools import cached_property

from .api_token import load_or_create_token

logger = logging.getLogger(__name__)

DEFAULT_TASK_EVENT_MAX_CHARS = 24000


def _parse_chat_ids(*raw_values: str) -> list[int]:
    """Parse comma/whitespace-separated Telegram chat IDs, preserving order."""
    ids: list[int] = []
    for raw in raw_values:
        if not raw:
            continue
        for part in raw.replace(" ", ",").split(","):
            part = part.strip()
            if not part:
                continue
            val = int(part)
            if val and val not in ids:
                ids.append(val)
    return ids


class Config:
    """Load and validate configuration from env vars."""

    def __init__(self):
        self.bot_token: str = os.environ.get("TELEGRAM_BOT_TOKEN", "")
        parsed_ids = _parse_chat_ids(
            os.environ.get("TELEGRAM_CHAT_ID", ""),
            os.environ.get("TELEGRAM_ALLOWED_CHAT_IDS", ""),
        )
        self.chat_id: int = parsed_ids[0] if parsed_ids else 0
        self.allowed_chat_ids: set[int] = set(parsed_ids)
        self.work_dir: str = os.environ.get("CLAUDE_WORK_DIR", os.getcwd())
        self.repo_dir: str | None = (os.environ.get("CLAUDE_TG_REPO_DIR") or "").strip() or None
        self.verbose: bool = os.environ.get("CLAUDE_TG_VERBOSE", "0") == "1"
        self.model: str | None = os.environ.get("CLAUDE_TG_MODEL")
        self.max_budget: float | None = (
            float(v) if (v := os.environ.get("CLAUDE_TG_MAX_BUDGET")) else None
        )
        self.session_timeout: int = int(
            os.environ.get("CLAUDE_TG_SESSION_TIMEOUT", "86400")
        )
        self.update_interval: float = float(
            os.environ.get("CLAUDE_TG_UPDATE_INTERVAL", "2.0")
        )
        self.groq_api_key: str | None = os.environ.get("GROQ_API_KEY")
        raw_trigger_port = os.environ.get("CLAUDE_TG_TRIGGER_PORT")
        self.trigger_port: int = (
            9357 if raw_trigger_port is None else int(raw_trigger_port.strip() or "0")
        )
        self.claude_update_interval: int = int(
            os.environ.get("CLAUDE_TG_CLAUDE_UPDATE_INTERVAL", "3600")
        )
        self.claude_update_notify: bool = (
            os.environ.get("CLAUDE_TG_CLAUDE_UPDATE_NOTIFY", "1") == "1"
        )
        self.idle_reap_seconds: int = int(
            os.environ.get("CLAUDE_TG_IDLE_REAP_SECONDS", "1800")
        )
        raw_tool_mode = (os.environ.get("CLAUDE_TG_TOOL_MODE") or "").strip().lower()
        self.tool_mode: str = (
            raw_tool_mode if raw_tool_mode in ("compact", "full", "off") else "compact"
        )
        raw_task_event_max = (os.environ.get("CLAUDE_TG_TASK_EVENT_MAX_CHARS") or "").strip()
        parsed_task_event_max = (
            int(raw_task_event_max) if raw_task_event_max else DEFAULT_TASK_EVENT_MAX_CHARS
        )
        self.task_event_max_chars: int = (
            parsed_task_event_max if parsed_task_event_max > 0 else DEFAULT_TASK_EVENT_MAX_CHARS
        )
        raw_auto_task = (
            os.environ.get("CLAUDE_TG_AUTO_TASK_SECONDS")
            or os.environ.get("CLAUDE_TG_GENERAL_TASK_TIMEOUT")
            or ""
        ).strip()
        self.auto_task_seconds: float = float(raw_auto_task) if raw_auto_task else 90.0
        if self.auto_task_seconds < 0:
            self.auto_task_seconds = 0.0
        raw_auto_confirm = (os.environ.get("CLAUDE_TG_AUTO_TASK_CONFIRM") or "").strip().lower()
        # Ask first (buttons) instead of moving a long turn to the background on its own.
        self.auto_task_confirm: bool = raw_auto_confirm not in ("0", "false", "no", "off")

    @cached_property
    def api_token(self) -> str:
        """Token for the local HTTP API; "" means that the API has to stay off.

        Resolved on first use, so that creating a Config does not write any files.
        """
        if not self.trigger_port:
            return ""
        try:
            return load_or_create_token(self.work_dir)
        except (OSError, ValueError) as e:
            logger.error("No API token, so triggers and the task API stay off: %s", e)
            return ""

    def is_chat_allowed(self, chat_id: int | None) -> bool:
        """Return True if chat_id is the primary chat or in allowed_chat_ids."""
        return bool(chat_id) and (
            chat_id == self.chat_id or chat_id in self.allowed_chat_ids
        )

    def get_allowed_chat_ids(self) -> list[int]:
        """Return all configured chat IDs with the primary chat_id first."""
        ordered: list[int] = []
        if self.chat_id:
            ordered.append(self.chat_id)
        for cid in sorted(self.allowed_chat_ids):
            if cid and cid not in ordered:
                ordered.append(cid)
        return ordered

    def validate(self) -> list[str]:
        """Return list of validation errors. Empty = valid."""
        errors = []
        if not self.bot_token:
            errors.append("TELEGRAM_BOT_TOKEN is required")
        if not self.chat_id:
            errors.append("TELEGRAM_CHAT_ID is required")
        if not os.path.isdir(self.work_dir):
            errors.append(f"CLAUDE_WORK_DIR '{self.work_dir}' is not a directory")
        return errors
