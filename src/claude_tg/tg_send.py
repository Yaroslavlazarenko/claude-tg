"""Send to Telegram so that rate limits and network failures do not lose messages."""
import asyncio
import logging
import os
from collections.abc import Awaitable, Callable
from datetime import timedelta
from typing import TypeVar

from telegram import InlineKeyboardMarkup, Message
from telegram.constants import ParseMode
from telegram.error import BadRequest, Forbidden, NetworkError, RetryAfter

from .formatter import md_to_html, strip_markup

logger = logging.getLogger(__name__)

T = TypeVar("T")

# Rich Messages (Bot API 10.3): Telegram renders GFM markdown natively — tables,
# headings, LaTeX, task lists, <details>. Claude already writes GFM, so we hand it
# over as is instead of squeezing it into the old HTML subset. PTB 22.x doesn't
# know rich_message, hence the raw request. CLAUDE_TG_RICH=0 turns it off.
RICH_ENABLED = os.environ.get("CLAUDE_TG_RICH", "1") != "0"

_MAX_BACKOFF = 15.0
_PLAIN_LIMIT = 4096  # UTF-16 units in an ordinary message
_TOPIC_GONE_NOTE = "🗑 From a deleted topic:"


# --- Errors ---------------------------------------------------------------


def is_temporary(error: Exception) -> bool:
    """True for flood control and network trouble: the same call can work later."""
    # PTB derives BadRequest, a request that Telegram rejected, from NetworkError
    temporary = (RetryAfter, NetworkError, ConnectionError, TimeoutError)
    return isinstance(error, temporary) and not isinstance(error, BadRequest)


def flood_wait(error: RetryAfter) -> float:
    """Seconds to pause after flood control: a little more than Telegram asks for."""
    value = error.retry_after  # int or timedelta, depending on the PTB version
    return (value.total_seconds() if isinstance(value, timedelta) else float(value)) + 0.5


def _rejected_with(error: Exception, *phrases: str) -> bool:
    return isinstance(error, BadRequest) and any(p in str(error).lower() for p in phrases)


def topic_gone(error: Exception) -> bool:
    """The topic that we write to was deleted."""
    return _rejected_with(error, "thread not found", "topic_deleted", "topic_id_invalid")


def not_a_forum(error: Exception) -> bool:
    """Forum / topic mode is disabled for this chat or bot."""
    return _rejected_with(error, "not a forum")


def not_modified(error: Exception) -> bool:
    """The message already looks like this."""
    return _rejected_with(error, "message is not modified")


def message_gone(error: Exception) -> bool:
    """The message that we edit was deleted or cannot be edited any more."""
    return _rejected_with(error, "message to edit not found", "message can't be edited", "message_id_invalid")


# --- Retry ----------------------------------------------------------------


async def with_retry(call: Callable[[], Awaitable[T]], *, what: str = "", max_wait: float = 60.0) -> T:
    """Run a Bot API call, waiting out RetryAfter and transient network errors.

    `call` must create a new awaitable each time, e.g. `lambda: bot.send_message(...)`.
    Gives up after about `max_wait` seconds and raises the last error. Errors that a
    retry cannot fix (BadRequest, Forbidden) are raised at once. A call that timed out
    is repeated too: a duplicate is better than a lost message.
    """
    clock = asyncio.get_running_loop().time
    started = clock()
    slept = 0.0
    backoff = 1.0
    while True:
        try:
            return await call()
        except Exception as e:
            if not is_temporary(e):
                raise
            if isinstance(e, RetryAfter):
                delay = flood_wait(e)
            else:
                delay = backoff
                backoff = min(backoff * 2, _MAX_BACKOFF)
            # The calls take time as well (a timeout is 20 s); the pauses count in any case
            if max(clock() - started, slept) + delay > max_wait:
                raise
            logger.warning("%s failed, trying again in %.1fs: %s", what or "Telegram call", delay, e)
            await asyncio.sleep(delay)
            slept += delay


# --- Markdown messages ----------------------------------------------------


async def _first_accepted(attempts: list[tuple[str, Callable[[], Awaitable]]], what: str) -> None:
    """Run the attempts, one per format, until Telegram accepts one.

    Another format helps only if the text itself was rejected. Every other error is raised at once.
    """
    for i, (name, attempt) in enumerate(attempts, 1):
        try:
            await attempt()
            return
        except Exception as e:
            if not_modified(e):
                return
            if i == len(attempts) or is_temporary(e) or isinstance(e, Forbidden) or topic_gone(e) or message_gone(e):
                raise
            logger.warning("%s: %s was rejected, trying a simpler format: %s", what, name, e)


def split_text(text: str, limit: int = _PLAIN_LIMIT) -> list[str]:
    """Cut text into parts of at most `limit` UTF-16 units, at a line end or a space if possible."""
    parts = []
    while text:
        size = 0
        end = len(text)
        for i, char in enumerate(text):
            size += 2 if char > "\uffff" else 1
            if size > limit:
                end = i
                break
        if end < len(text):
            breaks = (text.rfind("\n", 0, end + 1), text.rfind(" ", 0, end + 1))
            end = next((b for b in breaks if b > end // 2), end)
        if text[:end].strip():
            parts.append(text[:end])
        text = text[end:].lstrip("\n")
    return parts


async def _send_any_format(
    bot, chat_id: int, text: str, extra: dict, *, rich: bool, plain: bool, max_wait: float
) -> None:
    what = f"Message to chat {chat_id}"

    def retry(call):
        return with_retry(call, what=what, max_wait=max_wait)

    def send_rich():
        return retry(lambda: bot.do_api_request("sendRichMessage", api_kwargs={
            "chat_id": chat_id, "rich_message": {"markdown": text}, **extra,
        }))

    def send_html():
        return retry(lambda: bot.send_message(
            chat_id=chat_id, text=md_to_html(text), parse_mode=ParseMode.HTML, disable_web_page_preview=True, **extra,
        ))

    async def send_plain():
        parts = split_text(text if plain else strip_markup(text))
        for i, part in enumerate(parts):
            try:
                await retry(lambda: bot.send_message(
                    chat_id=chat_id, text=part, disable_web_page_preview=True, **extra,
                ))
            except Exception as e:
                if i:
                    e.unsent = "\n".join(parts[i:])
                raise

    attempts = [("plain text", send_plain)]
    if not plain:
        attempts.insert(0, ("HTML", send_html))
        if rich:
            attempts.insert(0, ("rich text", send_rich))
    await _first_accepted(attempts, what)


async def send_markdown(
    bot,
    chat_id: int,
    text: str,
    *,
    thread_id: int | None = None,
    plain: bool = False,
    rich: bool | None = None,
    max_wait: float = 60.0,
    raise_on_topic_gone: bool = False,
) -> None:
    """Persist a finished markdown message: rich, then HTML, then plain text in as many parts as needed.

    With `plain`, the text is not markdown and is sent as it is, also in parts if it is long.
    Flood control and network trouble are waited out for up to `max_wait` seconds per call, then
    raised. If the first parts of a long plain text are in the chat already, the error has the rest,
    which is plain text, in its `unsent` attribute. If the topic was deleted, the message goes to the
    chat itself unless `raise_on_topic_gone` is True.
    """
    rich = RICH_ENABLED if rich is None else rich
    extra = {"message_thread_id": thread_id} if thread_id else {}
    try:
        await _send_any_format(bot, chat_id, text, extra, rich=rich, plain=plain, max_wait=max_wait)
    except BadRequest as e:
        if not (thread_id and topic_gone(e)):
            raise
        if raise_on_topic_gone:
            raise
        logger.warning("Topic %s of chat %s is gone, sending to the chat itself", thread_id, chat_id)
        rest = getattr(e, "unsent", None)
        await _send_any_format(
            bot, chat_id, f"{_TOPIC_GONE_NOTE}\n\n{rest or text}", {},
            rich=rich, plain=plain or rest is not None, max_wait=max_wait,
        )


async def edit_markdown(
    bot,
    chat_id: int,
    msg: Message,
    text: str,
    *,
    reply_markup: InlineKeyboardMarkup | None = None,
    rich: bool | None = None,
    max_wait: float = 60.0,
) -> None:
    """Show markdown in an existing message: rich, then HTML, then plain text.

    Raises the last error if that does not work, e.g. because the message is gone or the text
    does not fit. Live updates pass max_wait=0: the next one replaces them anyway.
    """
    what = f"Edit in chat {chat_id}"

    def edit_rich():
        api_kwargs = {"chat_id": chat_id, "message_id": msg.message_id, "rich_message": {"markdown": text}}
        if reply_markup is not None:
            api_kwargs["reply_markup"] = reply_markup.to_dict()
        return bot.do_api_request("editMessageText", api_kwargs=api_kwargs)

    def edit_html():
        return msg.edit_text(
            md_to_html(text), parse_mode=ParseMode.HTML, reply_markup=reply_markup, disable_web_page_preview=True
        )

    def edit_plain():
        return msg.edit_text(strip_markup(text), reply_markup=reply_markup, disable_web_page_preview=True)

    calls = [("HTML", edit_html), ("plain text", edit_plain)]
    if RICH_ENABLED if rich is None else rich:
        calls.insert(0, ("rich text", edit_rich))
    await _first_accepted(
        [(name, lambda call=call: with_retry(call, what=what, max_wait=max_wait)) for name, call in calls], what
    )
