"""Global pytest isolation so tests never touch live Telegram env or work_dir data."""
import pytest


@pytest.fixture(autouse=True)
def _isolate_live_env(monkeypatch, tmp_path):
    """Strip live Telegram/work_dir env vars inherited from a running bot session."""
    for key in (
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
        "TELEGRAM_ALLOWED_CHAT_IDS",
        "TELEGRAM_THREAD_ID",
        "CLAUDE_TG_TOOL_MODE",
        "CLAUDE_TG_API_TOKEN",
        "CLAUDE_TG_TRIGGER_PORT",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("CLAUDE_WORK_DIR", str(tmp_path))
