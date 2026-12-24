"""Final answers that Telegram did not accept yet, kept on disk until delivered."""
from collections.abc import Callable
from pathlib import Path


class Outbox:
    """Persistent queue of undelivered messages, resent in order per chat."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def put(self, *, chat_id: int, text: str, thread_id: int | None = None) -> None:
        """Queue a finished message (markdown) for later delivery."""

    async def run(self, get_bot: Callable[[], object | None]) -> None:
        """Background loop: deliver queued messages until cancelled."""
