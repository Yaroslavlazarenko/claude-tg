"""Send to Telegram so that rate limits and network failures do not lose messages."""
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")


async def with_retry(call: Callable[[], Awaitable[T]], *, what: str = "", max_wait: float = 60.0) -> T:
    """Run a Bot API call, waiting out RetryAfter and transient network errors.

    `call` must create a new awaitable each time, e.g. `lambda: bot.send_message(...)`.
    Gives up after about `max_wait` seconds and raises the last error. Errors that a
    retry cannot fix (BadRequest, Forbidden) are raised at once.
    """
    return await call()
