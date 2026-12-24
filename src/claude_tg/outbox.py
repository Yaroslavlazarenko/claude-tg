"""Finished messages on their way to the chat, kept on disk until they are there."""
import asyncio
import contextlib
import itertools
import json
import logging
import os
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from telegram.error import Forbidden, RetryAfter

from .tg_send import flood_wait, is_temporary, send_markdown

logger = logging.getLogger(__name__)

MAX_AGE = 48 * 3600.0
_SAVED_FIELDS = ("chat_id", "thread_id", "text", "plain", "replaces", "created")


@dataclass(eq=False)
class QueuedMessage:
    chat_id: int
    text: str  # "" if only the live message is left to delete
    created: float
    thread_id: int | None = None
    replaces: int | None = None  # live message to delete once the text is in the chat
    plain: bool = False  # not markdown
    # Not saved: after a restart everything may be tried at once
    sending: bool = False  # its stream takes care of it, see deliver()
    failures: int = 0
    next_try: float = 0.0  # event loop time
    rejected: bool = False  # Telegram refuses it as it is

    @property
    def holds_up(self) -> bool:
        """True if later messages of the chat have to wait for this one."""
        return bool(self.text) and not self.rejected


class Outbox:
    """Queue of finished messages, in order per chat.

    With path None they are not kept: what cannot be sent at once is given up.
    """

    def __init__(self, path: Path | None):
        self.path = Path(path) if path else None
        self._messages: list[QueuedMessage] = self._load()
        self._flood_until: dict[int, float] = {}  # chat -> event loop time
        self._wake = asyncio.Event()

    def pending(self, chat_id: int) -> bool:
        """True if messages are on their way to this chat."""
        return any(m.chat_id == chat_id and m.holds_up for m in self._messages)

    def put(
        self,
        *,
        chat_id: int,
        text: str,
        thread_id: int | None = None,
        replaces: int | None = None,
        plain: bool = False,
        sending: bool = False,
    ) -> QueuedMessage:
        """Queue a finished message: markdown, or text of any length with `plain`.

        run() sends it at once if it can. With `sending`, the caller does that through deliver().
        """
        message = QueuedMessage(chat_id, text, time.time(), thread_id, replaces, plain, sending)
        for other in self._messages:
            if other.chat_id == chat_id and other.holds_up:
                other.next_try = 0.0  # there is news for this chat: a good moment to try again
        self._messages.append(message)
        self._save()
        self._wake.set()
        return message

    async def deliver(
        self, message: QueuedMessage, send: Callable[[], Awaitable[None]], *, replaces: int | None = None
    ) -> None:
        """Have `send` put a message that was queued with `sending` into the chat.

        If that fails, or if earlier messages are still waiting, run() takes care of it.
        """
        if replaces:
            message.replaces = replaces
            self._save()
        earlier = itertools.takewhile(lambda m: m is not message, self._messages)
        try:
            if not any(m.chat_id == message.chat_id and m.holds_up for m in earlier):
                await send()
                self._remove(message)
        except Exception as e:
            self._failed(message, e)
        finally:
            message.sending = False
            self._wake.set()

    async def run(self, get_bot: Callable[[], object | None]) -> None:
        """Background loop: deliver queued messages until cancelled."""
        while True:
            self._wake.clear()
            pause: float | None = 5.0
            try:
                bot = get_bot()
                if bot is not None:
                    pause = await self._send_due(bot)
            except Exception:
                logger.exception("Outbox error")
            # Not wait_for(): before Python 3.12 it can swallow a cancellation
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(pause):
                    await self._wake.wait()

    async def _send_due(self, bot) -> float | None:
        """Send what may go now. Returns the time until the next attempt, None if nothing is waiting."""
        now = asyncio.get_running_loop().time
        while True:
            waiting = [(max(m.next_try, self._flood_until.get(m.chat_id, 0.0)), m) for m in self._next_in_line()]
            if not waiting:
                return None
            when, message = min(waiting, key=lambda pair: pair[0])
            if when > now():
                return when - now()
            await self._attempt(bot, message)

    def _next_in_line(self) -> list[QueuedMessage]:
        """What may go out now: the first message of each chat and those that hold up nobody."""
        line = []
        blocked = set()
        for message in self._messages:
            if message.chat_id in blocked:
                continue
            if not message.sending:
                line.append(message)
            if message.holds_up:
                blocked.add(message.chat_id)
        return line

    async def _attempt(self, bot, message: QueuedMessage) -> None:
        """Try once to send a message; then it is gone from the queue or has a date for the next try."""
        try:
            if message.text:
                await send_markdown(
                    bot, message.chat_id, message.text, thread_id=message.thread_id, plain=message.plain, max_wait=0
                )
                logger.info("Queued answer delivered to chat %s", message.chat_id)
                message.text = ""
            if message.replaces:
                await bot.delete_message(chat_id=message.chat_id, message_id=message.replaces)
        except Exception as e:
            self._failed(message, e)
        else:
            self._remove(message)

    def _failed(self, message: QueuedMessage, error: Exception) -> None:
        if not message.text and not is_temporary(error):
            self._remove(message)  # the live message is gone already or cannot be deleted
            return
        age = time.time() - message.created
        if isinstance(error, Forbidden) or age > MAX_AGE or self.path is None:
            logger.error(
                "Answer for chat %s (topic %s, %d chars) given up after %.1f h: %s",
                message.chat_id, message.thread_id, len(message.text), age / 3600, error,
            )
            self._remove(message)
            return
        if hasattr(error, "unsent"):  # the first parts are in the chat, do not repeat them
            message.text, message.plain = error.unsent, True
        self._save()
        message.rejected = not is_temporary(error)
        now = asyncio.get_running_loop().time()
        doublings = min(message.failures, 10)
        if isinstance(error, RetryAfter):
            self._flood_until[message.chat_id] = now + flood_wait(error)
        elif message.rejected:
            message.next_try = now + min(60 * 2**doublings, 3600)
        else:
            message.next_try = now + min(5 * 2**doublings, 300)
        message.failures += 1
        logger.log(
            logging.WARNING if message.failures == 1 else logging.DEBUG,
            "Message for chat %s (topic %s) stays in the outbox: %s", message.chat_id, message.thread_id, error,
        )

    def _remove(self, message: QueuedMessage) -> None:
        self._messages.remove(message)
        self._save()

    # --- File ---

    def _load(self) -> list[QueuedMessage]:
        if self.path is None:
            return []
        try:
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            return [
                QueuedMessage(
                    int(m["chat_id"]), str(m["text"]), float(m["created"]),
                    m.get("thread_id"), m.get("replaces"), bool(m.get("plain")),
                )
                for m in saved
            ]
        except FileNotFoundError:
            return []
        except Exception as e:
            aside = self.path.with_name(f"{self.path.name}.corrupt-{int(time.time())}")
            logger.error("Cannot read the outbox, moving it to %s: %s", aside, e)
            with contextlib.suppress(OSError):
                self.path.replace(aside)
            return []

    def _save(self) -> None:
        """Write the queue. The file holds chat content, so only the owner may read it."""
        if self.path is None:
            return
        try:
            if not self._messages:
                self.path.unlink(missing_ok=True)
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.unlink(missing_ok=True)
            with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
                json.dump([{k: getattr(m, k) for k in _SAVED_FIELDS} for m in self._messages], f, indent=2)
            tmp.replace(self.path)
        except Exception as e:  # still delivered from memory
            logger.error("Cannot save the outbox, a restart would lose %d message(s): %s", len(self._messages), e)
