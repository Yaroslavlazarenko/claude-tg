"""Turn Telegram message metadata (forwards, replies, quotes, rich text, topics) into prompt context."""
import json

from telegram.constants import MessageOriginType
from telegram.ext import filters


def _format_forward_origin(message) -> str | None:
    """Describe where a forwarded message came from, or None if not forwarded.

    Telegram strips the original `text`/`caption` of a forwarded post and
    delivers it on the user's incoming message — but without provenance
    Feanor can't tell the post apart from the user's own words. This adds
    an explicit prefix so Claude sees: "📨 Forwarded from «X»: …".
    """
    origin = getattr(message, "forward_origin", None)
    if origin is not None:
        t = origin.type
        if t == MessageOriginType.USER:
            u = origin.sender_user
            who = u.full_name or u.username or "user"
            return f"📨 Forwarded from {who}"
        if t == MessageOriginType.HIDDEN_USER:
            return f"📨 Forwarded from {origin.sender_user_name}"
        if t == MessageOriginType.CHAT:
            c = origin.sender_chat
            return f"📨 Forwarded from «{c.title or c.username or 'chat'}»"
        if t == MessageOriginType.CHANNEL:
            c = origin.chat
            title = c.title or c.username or "channel"
            mid = origin.message_id
            if c.username and mid:
                return f"📨 Forwarded from channel «{title}» (https://t.me/{c.username}/{mid})"
            return f"📨 Forwarded from channel «{title}»"
        return "📨 Forwarded"
    # Legacy fallback (pre-PTB-22 wire format, defensive)
    if getattr(message, "forward_from", None):
        u = message.forward_from
        return f"📨 Forwarded from {u.full_name or u.username or 'user'}"
    if getattr(message, "forward_from_chat", None):
        c = message.forward_from_chat
        return f"📨 Forwarded from «{c.title or c.username or 'chat'}»"
    if getattr(message, "forward_sender_name", None):
        return f"📨 Forwarded from {message.forward_sender_name}"
    return None


_REPLY_TEXT_MAX_CHARS = 1500
_REPLY_PARENT_WITH_QUOTE_MAX_CHARS = 400
_QUOTE_TEXT_MAX_CHARS = 1500


def _truncate_reply_text(text: str, limit: int) -> str:
    clean = (text or "").strip()
    if len(clean) <= limit:
        return clean
    return clean[:limit].rstrip() + "…"


def _format_user_label(user) -> str:
    name = getattr(user, "full_name", None) or getattr(user, "first_name", None) or ""
    username = getattr(user, "username", None)
    if name and username:
        return f"{name} (@{username})"
    if name:
        return name
    if username:
        return f"@{username}"
    return "user"


def _format_origin_label(origin) -> str:
    if origin is None:
        return "external chat"
    t = getattr(origin, "type", None)
    if t == MessageOriginType.USER:
        u = getattr(origin, "sender_user", None)
        return _format_user_label(u) if u is not None else "user"
    if t == MessageOriginType.HIDDEN_USER:
        return getattr(origin, "sender_user_name", None) or "hidden user"
    if t == MessageOriginType.CHAT:
        c = getattr(origin, "sender_chat", None)
        if c is None:
            return "chat"
        title = getattr(c, "title", None)
        username = getattr(c, "username", None)
        if title:
            return f"chat «{title}»"
        if username:
            return f"@{username}"
        return "chat"
    if t == MessageOriginType.CHANNEL:
        c = getattr(origin, "chat", None)
        if c is None:
            return "channel"
        title = getattr(c, "title", None) or getattr(c, "username", None) or "channel"
        username = getattr(c, "username", None)
        mid = getattr(origin, "message_id", None)
        if username and mid:
            return f"channel «{title}» (https://t.me/{username}/{mid})"
        return f"channel «{title}»"
    return "external chat"


def _format_reply_sender(reply_msg, *, bot_id: int | None = None) -> str:
    from_user = getattr(reply_msg, "from_user", None)
    if from_user is not None:
        uid = getattr(from_user, "id", None)
        is_bot = bool(getattr(from_user, "is_bot", False))
        if isinstance(bot_id, int) and not isinstance(bot_id, bool):
            if uid == bot_id:
                return "your previous message"
        elif is_bot:
            return "your previous message"
        label = _format_user_label(from_user)
        if label == "user" and is_bot:
            return "bot"
        return label
    sender_chat = getattr(reply_msg, "sender_chat", None)
    if sender_chat is not None:
        title = getattr(sender_chat, "title", None)
        username = getattr(sender_chat, "username", None)
        if title and username:
            return f"{title} (@{username})"
        if title:
            return title
        if username:
            return f"@{username}"
        return "chat"
    return "message"


def _describe_message_media(obj) -> list[str]:
    if obj is None:
        return []
    items: list[str] = []
    if getattr(obj, "photo", None):
        items.append("photo")
    animation = getattr(obj, "animation", None)
    if animation is not None:
        fname = getattr(animation, "file_name", None)
        items.append(f"animation/GIF: {fname}" if fname else "animation/GIF")
    doc = getattr(obj, "document", None)
    if doc is not None and animation is None:
        fname = getattr(doc, "file_name", None)
        items.append(f"document: {fname}" if fname else "document")
    voice = getattr(obj, "voice", None)
    if voice is not None:
        dur = getattr(voice, "duration", None)
        items.append(f"voice, {dur}s" if isinstance(dur, int) and dur > 0 else "voice")
    audio = getattr(obj, "audio", None)
    if audio is not None:
        hint_parts = [p for p in (getattr(audio, "performer", None), getattr(audio, "title", None)) if p]
        hint = " — ".join(hint_parts) or getattr(audio, "file_name", None)
        items.append(f"audio: {hint}" if hint else "audio")
    video = getattr(obj, "video", None)
    if video is not None:
        fname = getattr(video, "file_name", None)
        items.append(f"video: {fname}" if fname else "video")
    if getattr(obj, "video_note", None) is not None:
        items.append("video note")
    sticker = getattr(obj, "sticker", None)
    if sticker is not None:
        emoji = getattr(sticker, "emoji", None)
        items.append(f"sticker {emoji}" if emoji else "sticker")
    poll = getattr(obj, "poll", None)
    if poll is not None:
        q = getattr(poll, "question", None)
        items.append(f"poll: {q}" if q else "poll")
    venue = getattr(obj, "venue", None)
    if venue is not None:
        vt = " · ".join(x for x in (getattr(venue, "title", None), getattr(venue, "address", None)) if x)
        items.append(f"venue: {vt}" if vt else "venue")
    elif getattr(obj, "location", None) is not None:
        loc = obj.location
        lat = getattr(loc, "latitude", None)
        lon = getattr(loc, "longitude", None)
        if isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
            items.append(f"location {lat:.5f},{lon:.5f}")
        else:
            items.append("location")
    contact = getattr(obj, "contact", None)
    if contact is not None:
        cname = " ".join(p for p in (getattr(contact, "first_name", None), getattr(contact, "last_name", None)) if p)
        items.append(f"contact: {cname}" if cname else "contact")
    if getattr(obj, "story", None) is not None:
        items.append("story")
    if getattr(obj, "paid_media", None) is not None:
        items.append("paid media")
    checklist = getattr(obj, "checklist", None)
    if checklist is not None:
        title = getattr(checklist, "title", None)
        items.append(f"checklist: {title}" if title else "checklist")
    lpo = getattr(obj, "link_preview_options", None)
    if lpo is not None:
        url = getattr(lpo, "url", None)
        if isinstance(url, str) and url.strip():
            items.append(f"link: {url.strip()}")
    return items


def _is_implicit_topic_parent(message, reply_msg, *, has_quote: bool, has_external: bool) -> bool:
    """Return True if reply_to_message is Telegram's implicit forum-topic root service message."""
    if reply_msg is None:
        return False
    is_topic_service = any(
        getattr(reply_msg, attr, None) is not None
        for attr in (
            "forum_topic_created",
            "general_forum_topic_hidden",
            "general_forum_topic_unhidden",
            "forum_topic_closed",
            "forum_topic_reopened",
        )
    )
    thread_id = getattr(message, "message_thread_id", None)
    reply_id = getattr(reply_msg, "message_id", None)
    is_thread_root = (
        isinstance(thread_id, int)
        and not isinstance(thread_id, bool)
        and isinstance(reply_id, int)
        and not isinstance(reply_id, bool)
        and reply_id == thread_id
    )
    if not (is_topic_service or is_thread_root):
        return False
    # If this message is an external_reply, Telegram's topic parent is still implicit.
    if has_external:
        return True
    # Otherwise, skip the implicit topic root unless the user explicitly quoted it.
    return not has_quote


def _format_reply_context(message, *, bot_id: int | None = None) -> str | None:
    """Extract reply_to_message, quote (TextQuote), and external_reply context.

    Returns a bracketed prefix string for Claude, or None if the message is not
    a reply/quote (ignoring Telegram's implicit forum-topic parent pseudo-reply).
    """
    if message is None:
        return None

    quote_obj = getattr(message, "quote", None)
    raw_quote = getattr(quote_obj, "text", None) if quote_obj is not None else None
    quote_clean = raw_quote.strip() if isinstance(raw_quote, str) and raw_quote.strip() else ""
    quote_text = _truncate_reply_text(quote_clean, _QUOTE_TEXT_MAX_CHARS) if quote_clean else ""

    ext_reply = getattr(message, "external_reply", None)
    reply_msg = getattr(message, "reply_to_message", None)
    if _is_implicit_topic_parent(
        message,
        reply_msg,
        has_quote=bool(quote_text),
        has_external=ext_reply is not None,
    ):
        reply_msg = None

    if reply_msg is None and ext_reply is None and not quote_text:
        return None

    sections: list[str] = []
    if ext_reply is not None:
        origin_label = _format_origin_label(getattr(ext_reply, "origin", None))
        media_items = _describe_message_media(ext_reply)
        media_suffix = f" ({', '.join(media_items)})" if media_items else ""
        sections.append(f"[Replying to external message from {origin_label}{media_suffix}]")
    elif reply_msg is not None:
        sender = _format_reply_sender(reply_msg, bot_id=bot_id)
        media_items = _describe_message_media(reply_msg)
        media_suffix = f" ({', '.join(media_items)})" if media_items else ""
        raw_parent = (
            getattr(reply_msg, "text", None)
            or getattr(reply_msg, "caption", None)
            or _extract_rich_text(reply_msg)
            or ""
        )
        parent_clean = raw_parent.strip() if isinstance(raw_parent, str) else ""
        if quote_text:
            if not parent_clean or parent_clean == quote_clean:
                sections.append(f"[Replying to {sender}{media_suffix}]")
            else:
                parent_brief = _truncate_reply_text(parent_clean, _REPLY_PARENT_WITH_QUOTE_MAX_CHARS)
                sections.append(f"[Replying to {sender}{media_suffix}: {parent_brief}]")
        elif parent_clean:
            parent_text = _truncate_reply_text(parent_clean, _REPLY_TEXT_MAX_CHARS)
            sections.append(f"[Replying to {sender}{media_suffix}:\n{parent_text}]")
        else:
            sections.append(f"[Replying to {sender}{media_suffix}]")

    if quote_text:
        sections.append(f'[Quoted excerpt: "{quote_text}"]')

    return "\n".join(sections)


def _extract_rich_blocks(node) -> list[str]:
    """Recursively collect plain text from structured rich_message payloads."""
    out: list[str] = []
    if isinstance(node, str):
        if node.strip():
            out.append(node)
    elif isinstance(node, list):
        for item in node:
            out.extend(_extract_rich_blocks(item))
    elif isinstance(node, dict):
        for key in ("markdown", "text", "plain_text", "html", "code", "caption", "title"):
            val = node.get(key)
            if isinstance(val, str) and val.strip():
                out.append(val)
                return out
        for key in ("blocks", "content", "items", "rows", "cells", "children", "header", "body", "elements"):
            if key in node:
                out.extend(_extract_rich_blocks(node[key]))
    return out


def _extract_rich_text(message) -> str | None:
    """Extract text/markdown from a Bot API 10.3 incoming `rich_message`.

    PTB 22.x does not know `rich_message`, so it lands in `message.api_kwargs`.
    Returns extracted text, or None if the message has no `rich_message` payload.
    """
    rich = (getattr(message, "api_kwargs", None) or {}).get("rich_message")
    if rich is None:
        return None
    if isinstance(rich, str):
        return rich.strip() or "[rich_message]"
    if isinstance(rich, dict):
        for key in ("markdown", "text", "plain_text", "html"):
            val = rich.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        parts = _extract_rich_blocks(rich)
        if parts:
            return "\n".join(parts).strip()
        return f"[rich_message: {json.dumps(rich, ensure_ascii=False)[:1000]}]"
    return str(rich).strip() or "[rich_message]"


class _RichMessageFilter(filters.MessageFilter):
    """Matches incoming Bot API 10.3 `rich_message` updates missing `message.text`."""

    name = "filters.RICH_MESSAGE"

    def filter(self, message) -> bool:
        if message is None or getattr(message, "text", None):
            return False
        api_kwargs = getattr(message, "api_kwargs", None) or {}
        return api_kwargs.get("rich_message") is not None


def normalize_thread_id(thread_id: int | None) -> int | None:
    """Normalize Telegram forum thread_id (General topic 1/0/None -> None)."""
    if not thread_id:
        return None
    tid = int(thread_id)
    return None if tid <= 1 else tid


def _extract_thread_id(message, chat_id: int | None = None) -> int | None:
    """Extract normalized forum topic thread_id from a Telegram message."""
    if message is None:
        return None
    raw_tid = getattr(message, "message_thread_id", None)
    cid = chat_id if chat_id is not None else getattr(message, "chat_id", None)
    if raw_tid and (getattr(message, "is_topic_message", False) or (cid is not None and cid < 0)):
        return normalize_thread_id(raw_tid)
    return None
