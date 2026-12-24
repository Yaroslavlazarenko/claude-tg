"""CLI entry point for claude-tg."""
import json
import sys
import argparse
import logging
import os
from pathlib import Path

# The bot itself is imported in main(): a broken SDK must not keep the update guard from running
from .config import Config
from .update_guard import UpdateGuard


def main():
    parser = argparse.ArgumentParser(
        description="Claude Code <-> Telegram bridge",
        prog="claude-tg",
    )
    parser.add_argument(
        "--work-dir",
        help="Working directory for Claude Code (default: current directory)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show tool results in expandable blockquotes",
    )
    args = parser.parse_args()

    # CLI args override env vars
    if args.work_dir:
        os.environ["CLAUDE_WORK_DIR"] = args.work_dir
    if args.verbose:
        os.environ["CLAUDE_TG_VERBOSE"] = "1"

    # Configure logging
    log_level = os.environ.get("LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        level=getattr(logging, log_level, logging.INFO),
    )
    # httpx logs every Bot API request at INFO with the full URL, which
    # contains the bot token (~80% of journal volume). Keep only warnings.
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    config = Config()
    errors = config.validate()
    if errors:
        for e in errors:
            print(f"Error: {e}", file=sys.stderr)
        print(
            "\nRequired env vars: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID",
            file=sys.stderr,
        )
        sys.exit(1)

    guard = UpdateGuard(config.work_dir)
    guard.on_start()
    try:
        from .bot import ClaudeTelegramBot
        from .conversation_log import ConversationLog
    except Exception as e:
        guard.on_import_error(e)
        raise

    _ensure_mcp(config.work_dir)
    _ensure_skill(config.work_dir)
    ConversationLog(config.work_dir)._ensure_markdown_backfilled()

    bot = ClaudeTelegramBot(config)
    bot.run()


def _ensure_mcp(work_dir: str):
    """Register claude-tg MCP server in .mcp.json (no CLI dependency)."""
    logger = logging.getLogger(__name__)
    mcp_path = Path(work_dir) / ".mcp.json"
    entry = {"type": "stdio", "command": "claude-tg-mcp", "args": [], "env": {}}
    try:
        data = json.loads(mcp_path.read_text()) if mcp_path.exists() else {}
        servers = data.setdefault("mcpServers", {})
        if servers.get("claude-tg") == entry:
            logger.debug("claude-tg MCP server already registered")
            return
        servers["claude-tg"] = entry
        mcp_path.write_text(json.dumps(data, indent=2) + "\n")
        logger.info("Registered claude-tg MCP server in .mcp.json")
    except Exception as e:
        logger.warning(f"MCP registration failed: {e}")


def _ensure_skill(work_dir: str, home_dir: Path | None = None):
    """Install/sync bundled chat-history skill into ~/.claude/skills/."""
    logger = logging.getLogger(__name__)
    src = Path(__file__).resolve().parent / "skills" / "chat-history" / "SKILL.md"
    if not src.is_file():
        return
    base = home_dir or Path.home()
    dst_dir = base / ".claude" / "skills" / "chat-history"
    dst = dst_dir / "SKILL.md"
    try:
        rendered = src.read_text(encoding="utf-8").replace("__WORK_DIR__", str(Path(work_dir).resolve()))
        if dst.is_file() and dst.read_text(encoding="utf-8") == rendered:
            return
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst.write_text(rendered, encoding="utf-8")
        logger.info("Installed/updated Claude skill at %s", dst)
    except Exception as e:
        logger.warning(f"Skill installation failed: {e}")


if __name__ == "__main__":
    main()
