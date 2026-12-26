"""MCP server for sending files, reading conversation history, and asking user questions."""
import asyncio
import json
import os
import uuid
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from .api_token import TOKEN_ENV, read_token, token_source
from .conversation_log import ConversationLog

mcp = MCPServer("claude-tg")


def _thread_id_kwarg() -> dict[str, int]:
    """Return {'message_thread_id': tid} when running inside a Forum Topic (tid > 1)."""
    raw = (os.environ.get("TELEGRAM_THREAD_ID") or "").strip()
    try:
        tid = int(raw)
    except ValueError:
        return {}
    return {"message_thread_id": tid} if tid > 1 else {}


def _env_chat_id() -> int | None:
    """Return TELEGRAM_CHAT_ID as int if configured, else None."""
    raw = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
    try:
        val = int(raw)
    except ValueError:
        return None
    return val if val else None


@mcp.tool()
async def send_telegram_file(file_path: str, caption: str = "", temp_file: bool = True) -> str:
    """Send a file to the user via Telegram.

    temp_file=True (default): file was created specifically for sending and will be deleted after delivery.
    temp_file=False: file is part of the project and will be preserved.
    """
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")

    if not token or not chat_id:
        return "Error: TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID must be set"

    path = Path(file_path)
    if not path.is_file():
        return f"Error: File not found: {file_path}"

    from telegram import Bot

    thread_kwargs = _thread_id_kwarg()
    ext = path.suffix.lower()
    bot = Bot(token=token)
    async with bot:
        with path.open("rb") as f:
            if ext in {".ogg", ".oga", ".opus"}:
                try:
                    await bot.send_voice(
                        chat_id=int(chat_id),
                        voice=f,
                        caption=caption or None,
                        **thread_kwargs,
                    )
                except Exception:
                    f.seek(0)
                    await bot.send_audio(
                        chat_id=int(chat_id),
                        audio=f,
                        caption=caption or None,
                        **thread_kwargs,
                    )
            elif ext in {".mp3", ".m4a", ".aac", ".flac", ".wav"}:
                await bot.send_audio(
                    chat_id=int(chat_id),
                    audio=f,
                    caption=caption or None,
                    **thread_kwargs,
                )
            else:
                await bot.send_document(
                    chat_id=int(chat_id),
                    document=f,
                    filename=path.name,
                    caption=caption or None,
                    **thread_kwargs,
                )

    if temp_file:
        path.unlink(missing_ok=True)

    return f"File {path.name} sent to Telegram"


def _chunk_text(text: str, size: int = 4000) -> list[str]:
    """Split text into <=size chunks on line boundaries (Telegram cap is 4096)."""
    if len(text) <= size:
        return [text]
    chunks, cur = [], ""
    for line in text.split("\n"):
        while len(line) > size:                      # a single very long line
            if cur:
                chunks.append(cur); cur = ""
            chunks.append(line[:size]); line = line[size:]
        if len(cur) + len(line) + 1 > size:
            chunks.append(cur); cur = line
        else:
            cur = f"{cur}\n{line}" if cur else line
    if cur:
        chunks.append(cur)
    return chunks


async def _send_rich(bot, chat_id: int, markdown: str) -> bool:
    """sendRichMessage (Bot API 10.3): GFM rendered natively — tables, LaTeX,
    task lists, <details>, <tg-button>. False → caller falls back to plain text.
    CLAUDE_TG_RICH=0 turns it off."""
    if os.environ.get("CLAUDE_TG_RICH", "1") == "0":
        return False
    try:
        api_kwargs = {
            "chat_id": chat_id,
            "rich_message": {"markdown": markdown},
            **_thread_id_kwarg(),
        }
        await bot.do_api_request("sendRichMessage", api_kwargs=api_kwargs)
        return True
    except Exception:
        return False


@mcp.tool()
async def send_telegram_message(text: str, disable_preview: bool = True) -> str:
    """Send a message to the user via Telegram (proactive push).

    Text is GitHub-flavoured Markdown, rendered natively as a Telegram rich
    message: headings, tables, $LaTeX$, task lists, <details>, <tg-button>
    (see skill tg-rich). Falls back to plain text if Telegram rejects it.

    Use this to message the user from within a turn or after long background
    work finishes (e.g. "collection done") — instead of the curl DIRECT hack.
    Long text is auto-split on line boundaries to respect Telegram's 4096 cap.
    For files/voice use send_telegram_file; for choices use ask_user_with_buttons.
    """
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return "Error: TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID must be set"
    text = (text or "").strip()
    if not text:
        return "Error: empty text"

    from telegram import Bot

    thread_kwargs = _thread_id_kwarg()
    parts = _chunk_text(text)
    bot = Bot(token=token)
    async with bot:
        for part in parts:
            if await _send_rich(bot, int(chat_id), part):
                continue
            await bot.send_message(
                chat_id=int(chat_id),
                text=part,
                disable_web_page_preview=disable_preview,
                **thread_kwargs,
            )
    # Mirror the DIRECT path so get_conversation_context stays accurate.
    try:
        work_dir = os.environ.get("CLAUDE_WORK_DIR", os.getcwd())
        ConversationLog(work_dir).log_direct(text)
    except Exception:
        pass

    return f"Message sent to Telegram ({len(text)} chars, {len(parts)} part(s))"


@mcp.tool()
async def send_telegram_widget(html_path: str, caption: str = "", height: int = 0,
                               chat_data: str = "", public_data: str = "") -> str:
    """Send an interactive HTML widget (Bot API 10.4 sendWidget) into the chat.

    html_path: file with the widget HTML (<=32 KB, <=4096 B zlib-compressed;
    no network, QuickJS sandbox, theme via --tg-theme-* CSS vars — see skill
    tg-widget). caption: plain-text summary shown under it — put the key
    numbers there too, apps without widgets show only the caption.
    height: fixed height in px (50-600), 0 = auto.
    """
    import zlib
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return "Error: TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID must be set"
    path = Path(html_path)
    if not path.is_file():
        return f"Error: File not found: {html_path}"
    html = path.read_text()
    raw, packed = len(html.encode()), len(zlib.compress(html.encode(), 9))
    if raw > 32768 or packed > 4096:
        return f"Error: widget too large ({raw} B raw / {packed} B zlib; limits 32768 / 4096)"
    body = {"chat_id": int(chat_id), "html": html, **_thread_id_kwarg()}
    for k, v in (("caption", caption), ("chat_data", chat_data), ("public_data", public_data)):
        if v:
            body[k] = v
    if height:
        body["height"] = height

    from telegram import Bot
    bot = Bot(token=token)
    try:
        async with bot:
            await bot.do_api_request("sendWidget", api_kwargs=body)
    except Exception as e:
        msg = str(e)
        if "widget_not_allowed" in msg.lower():
            return ("Error: Telegram refuses widgets for this bot (INPUT_MEDIA_WIDGET_NOT_ALLOWED — "
                    "production rollout hasn't reached it). Send the same content as a rich message instead.")
        return f"Error: sendWidget failed: {msg}"
    try:
        work_dir = os.environ.get("CLAUDE_WORK_DIR", os.getcwd())
        ConversationLog(work_dir).log_direct(f"[widget] {caption}")
    except Exception:
        pass
    return f"Widget sent ({raw} B, {packed} B compressed)"


@mcp.tool()
async def get_conversation_context(limit: int = 30, max_chars: int = 100000) -> str:
    """Get recent Telegram conversation history — messages the user sees in chat.

    Includes: user messages, assistant responses, trigger prompts (heartbeat/worker),
    and DIRECT alerts. Full history is persisted in data/chat_history.md and
    data/conversation_log.jsonl.
    """
    work_dir = os.environ.get("CLAUDE_WORK_DIR", os.getcwd())
    log = ConversationLog(work_dir)
    context = log.format_context(limit=limit, max_chars=max_chars)
    return context or "(no conversation history yet)"


@mcp.tool()
async def list_recent_uploads(limit: int = 20) -> str:
    """List recent files the user uploaded via Telegram (filename, file_id, kind, ts).

    Use to find a file_id that can be passed to redownload_telegram_file when
    the local upload was wiped (e.g. by session cleanup or restart).
    """
    work_dir = os.environ.get("CLAUDE_WORK_DIR", os.getcwd())
    log = ConversationLog(work_dir)
    entries = log.get_recent(limit=400, max_chars=400000)
    by_id: dict[str, str] = {}  # file_id → line (dedup: receive and flush both log the file)
    for e in entries:
        files = e.get("files") or []
        ts = e.get("ts", "")[:19]
        for f in files:
            fid = f.get("file_id", "?")
            by_id[fid] = (
                f"{ts} | {f.get('kind','?')} | {f.get('filename','?')} | file_id={fid}"
            )
    out = list(by_id.values())
    if not out:
        return "(no uploads logged — older messages may predate file_id tracking)"
    return "\n".join(out[-limit:])


@mcp.tool()
async def redownload_telegram_file(file_id: str, filename: str | None = None) -> str:
    """Re-download a Telegram file by file_id into the uploads dir, return local path.

    Use when an earlier upload's local file was wiped (session cleanup, restart, etc).
    Get file_id via list_recent_uploads. Telegram keeps file_ids valid effectively
    forever (file path URLs expire ~1h, but file_id can be re-resolved any time).
    """
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        return "Error: TELEGRAM_BOT_TOKEN must be set"

    from telegram import Bot
    from .media import MediaHandler

    # The bot's own folder: it deletes old files there
    media = MediaHandler(os.path.join(os.environ.get("CLAUDE_WORK_DIR", os.getcwd()), "claude-tg-uploads"))
    bot = Bot(token=token)
    try:
        async with bot:
            tg_file = await bot.get_file(file_id)
            local_path = media.new_path(filename or tg_file.file_path, f"file_{file_id[:12]}")
            await tg_file.download_to_drive(local_path)
        return f"Downloaded to {local_path}"
    except Exception as e:
        return f"Error: {e}"


@mcp.tool()
async def ask_user_with_buttons(
    question: str,
    options: list[str],
    multi_select: bool = False,
    timeout: int = 120,
) -> str:
    """Ask the user a question with inline keyboard buttons in Telegram.

    Use this instead of AskUserQuestion when communicating through Telegram.
    Renders buttons that the user can tap. Returns the selected option(s).

    For multi_select=True, user can toggle multiple options and press "Done".
    An "Other" option is always added — if selected, waits for text input.
    """
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")

    if not token or not chat_id:
        return "Error: TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID must be set"

    # Create queue file
    qid = uuid.uuid4().hex[:8]
    queue_dir = Path(os.environ.get("CLAUDE_WORK_DIR", os.getcwd())) / "data" / "asking_queue"
    queue_dir.mkdir(parents=True, exist_ok=True)
    queue_file = queue_dir / f"{qid}.json"

    queue_data = {
        "id": qid,
        "question": question,
        "options": options,
        "multi_select": multi_select,
        "status": "pending",
        "answer": None,
    }
    queue_file.write_text(json.dumps(queue_data, ensure_ascii=False), encoding="utf-8")

    # Build message: full option text lives in the BODY (never truncated by Telegram),
    # buttons are compact numbers so long labels stay fully readable. (fix 2026-06-28:
    # inline-button labels were cut to ~30 chars / 2-per-row → user couldn't read them.)
    from telegram import Bot
    from telegram.error import BadRequest
    from .askq_ui import build_ask_text, build_ask_keyboard
    from .tg_send import topic_gone

    text = build_ask_text(question, options, [], multi_select)
    keyboard = build_ask_keyboard(qid, options, [], multi_select)

    thread_kwargs = _thread_id_kwarg()
    bot = Bot(token=token)
    try:
        async with bot:
            try:
                await bot.send_message(
                    chat_id=int(chat_id),
                    text=text,
                    reply_markup=keyboard,
                    **thread_kwargs,
                )
            except BadRequest as e:
                if not (thread_kwargs and topic_gone(e)):
                    raise
                await bot.send_message(
                    chat_id=int(chat_id),
                    text=text,
                    reply_markup=keyboard,
                )
    except Exception:
        queue_file.unlink(missing_ok=True)
        raise

    # Poll for answer
    elapsed = 0
    poll_interval = 0.5
    while elapsed < timeout:
        await asyncio.sleep(poll_interval)
        elapsed += poll_interval

        try:
            data = json.loads(queue_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, FileNotFoundError):
            continue

        if data.get("status") == "answered":
            answer = data["answer"]
            queue_file.unlink(missing_ok=True)
            if isinstance(answer, list):
                return "Selected: " + ", ".join(answer)
            return answer

    # Timeout
    queue_file.unlink(missing_ok=True)
    return "The user did not answer (timeout)"


def _task_api_base() -> str:
    port = os.environ.get("CLAUDE_TG_TRIGGER_PORT", "9357").strip() or "9357"
    return f"http://127.0.0.1:{port}"


def _task_api_request_sync(method: str, path: str, payload: dict | None = None, timeout: float = 20.0) -> str:
    import urllib.error
    import urllib.request

    # The bot passes its token in the environment; when started elsewhere, take it from the bot's work dir.
    work_dir = os.environ.get("CLAUDE_WORK_DIR", "")  # "" is the current directory
    try:
        token = read_token(work_dir)
    except (OSError, ValueError) as e:
        return json.dumps({"error": f"Cannot read the API token of the claude-tg bot: {e}"}, ensure_ascii=False)

    url = _task_api_base() + path
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    # Ignore http_proxy: the token must not leave this machine.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        if e.code == 401:
            used = "refused the token from" if token else "needs a token, and there is none in"
            body = (
                f"the claude-tg bot {used} {token_source(work_dir)}. Start claude-tg-mcp with CLAUDE_WORK_DIR "
                f"set to the bot's work dir, or with {TOKEN_ENV} set to its token. The bot says: {body}"
            )
        return json.dumps({"error": f"HTTP {e.code}: {body}"}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


@mcp.tool()
async def create_task(
    title: str,
    prompt: str,
    work_dir: str = "",
    fork_from_main: bool = False,
) -> str:
    """Create a new parallel Task (Telegram forum topic with its own Claude Code session) and start it immediately.

    fork_from_main=False (default): start a fresh, independent session for self-contained tasks.
    fork_from_main=True: fork the current General session so the task inherits warm context/prompt cache
    (use when spinning off an active discussion from General into a dedicated topic).
    """
    payload: dict = {"title": title, "prompt": prompt}
    if work_dir:
        payload["work_dir"] = work_dir
    if fork_from_main:
        payload["fork_from_main"] = True
    cid = _env_chat_id()
    if cid:
        payload["chat_id"] = cid
    return await asyncio.to_thread(_task_api_request_sync, "POST", "/tasks", payload)


@mcp.tool()
async def list_tasks() -> str:
    """List all active Tasks (forum topics) with their status, current activity, and thread_id.

    A task with work in the background has a `background` list with the `kind` ("shell" is a command,
    "agent" a subagent), `description` and `elapsed_seconds` of each item: do not report commands as agents.
    """
    return await asyncio.to_thread(_task_api_request_sync, "GET", "/tasks")


@mcp.tool()
async def get_task_status(thread_id: int) -> str:
    """Read live progress and recent events of a running or idle Task by its thread_id.

    If the task has work in the background, `background` lists the `kind` ("shell" is a command, "agent" a
    subagent), `description` and `elapsed_seconds` of each item: do not report commands as agents.
    """
    cid = _env_chat_id()
    path = f"/tasks/{int(thread_id)}?chat_id={cid}" if cid else f"/tasks/{int(thread_id)}"
    return await asyncio.to_thread(_task_api_request_sync, "GET", path)


@mcp.tool()
async def message_task(thread_id: int, message: str) -> str:
    """Send a follow-up message or instruction into an existing Task (forum topic)."""
    payload: dict = {"message": message}
    cid = _env_chat_id()
    if cid:
        payload["chat_id"] = cid
    return await asyncio.to_thread(
        _task_api_request_sync,
        "POST",
        f"/tasks/{int(thread_id)}/message",
        payload,
    )


def _env_task_id() -> int:
    """Return task id from TELEGRAM_THREAD_ID or CLAUDE_TG_TASK_ID (0 if unset/invalid)."""
    for var in ("TELEGRAM_THREAD_ID", "CLAUDE_TG_TASK_ID"):
        raw = (os.environ.get(var) or "").strip()
        if not raw:
            continue
        try:
            tid = int(raw)
        except ValueError:
            continue
        if tid > 1:
            return tid
    return 0


@mcp.tool()
async def set_task_status(status: str, summary: str = "", thread_id: int = 0) -> str:
    """Update a Task's status ('working', 'needs_input', or 'done') and notify the main chat when waiting for input or done.

    Inside a Task session, thread_id defaults to TELEGRAM_THREAD_ID or CLAUDE_TG_TASK_ID automatically.
    """
    tid = int(thread_id) if thread_id else _env_task_id()
    if tid <= 1:
        return json.dumps({"error": "thread_id is required when called outside a Task topic"}, ensure_ascii=False)
    payload: dict = {"status": status, "summary": summary}
    cid = _env_chat_id()
    if cid:
        payload["chat_id"] = cid
    return await asyncio.to_thread(
        _task_api_request_sync,
        "POST",
        f"/tasks/{tid}/status",
        payload,
    )


@mcp.tool()
async def close_task(
    thread_id: int,
    delete: bool | None = None,
    include_events: bool = False,
) -> str:
    """Stop a Task's Claude Code session and close or delete its Telegram topic.

    By default, private-chat (DM) topics are deleted and supergroup forum topics are closed.
    Pass delete=True to force deletion or delete=False to keep the topic (renamed with 🗄 in DMs).
    Returns a compact summary by default; pass include_events=True for full status and recent_events.
    """
    payload: dict = {}
    cid = _env_chat_id()
    if cid:
        payload["chat_id"] = cid
    if delete is not None:
        payload["delete"] = bool(delete)
    if include_events:
        payload["include_events"] = True
    return await asyncio.to_thread(_task_api_request_sync, "POST", f"/tasks/{int(thread_id)}/close", payload)


def main():
    mcp.run()


if __name__ == "__main__":
    main()
