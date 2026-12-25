"""Does the installed claude-agent-sdk work with this bot? Run as `python -m claude_tg.sdk_smoke`.

The updater runs it in a throwaway environment before it installs a new version. The last line
of the output is JSON: the step that failed ("imports", "cli" or "turn", "" if none) and why.
With --turn only the test turn is done, to find out whether the gateway answers at all.
"""
import argparse
import asyncio
import dataclasses
import importlib
import json
import os
import pkgutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .update_guard import DEFAULT_PACKAGE, short_reason

_TURN_TIMEOUT = 120.0
_PROMPT = "This is an automatic test. Reply with the single word OK. Do not use any tools."
_SAFE_ENV_PREFIXES = ("ANTHROPIC_",)
_SAFE_ENV_KEYS = frozenset({
    "CLAUDE_CODE_OAUTH_TOKEN",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
    "API_TIMEOUT_MS",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "NODE_EXTRA_CA_CERTS",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
})

# What the bot reads from SDK objects. The names it imports are checked by importing the bot.
_USED_FIELDS = {
    "SystemMessage": ("subtype", "data"),
    "StreamEvent": ("event",),
    "AssistantMessage": ("content", "usage"),
    "UserMessage": ("content",),
    "ResultMessage": (
        "session_id", "duration_ms", "num_turns", "total_cost_usd", "result", "is_error", "usage",
        "model_usage", "user_message_uuids",
    ),
    "TextBlock": ("text",),
    "ToolUseBlock": ("id", "name", "input"),
    "ToolResultBlock": ("tool_use_id", "content", "is_error"),
    "ClaudeSDKClient": ("connect", "query", "receive_messages", "interrupt", "disconnect"),
}


class CheckFailed(Exception):
    """A check found something wrong; the message is meant for the user."""


def _load_user_settings() -> dict:
    """Read Claude settings.json from the real config directory before isolation.

    Returns an empty dict when the file is missing, unreadable, malformed, or not a JSON object.
    """
    config_dir = (os.environ.get("CLAUDE_CONFIG_DIR") or "").strip()
    path = Path(config_dir) / "settings.json" if config_dir else Path.home() / ".claude" / "settings.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _is_safe_env_key(name: str) -> bool:
    return name.startswith(_SAFE_ENV_PREFIXES) or name in _SAFE_ENV_KEYS


def _isolate(folder: Path) -> None:
    """Keep the user's sessions, settings and Telegram out of it. The gateway settings stay."""
    settings = _load_user_settings()
    settings_env = settings.get("env") if isinstance(settings.get("env"), dict) else {}
    for key, value in settings_env.items():
        if isinstance(key, str) and isinstance(value, str) and _is_safe_env_key(key):
            os.environ.setdefault(key, value)
    model = settings.get("model")
    if isinstance(model, str) and model.strip() and not os.environ.get("CLAUDE_TG_MODEL"):
        os.environ["CLAUDE_TG_MODEL"] = model.strip()

    for name in list(os.environ):
        if name.startswith(("TELEGRAM_", "XDG_")):
            del os.environ[name]
    for name, variables in {
        "home": ("HOME",),
        "config": ("CLAUDE_CONFIG_DIR",),
        "tmp": ("TMPDIR", "CLAUDE_CODE_TMPDIR"),
        "work": ("CLAUDE_WORK_DIR",),
    }.items():
        (folder / name).mkdir()
        os.environ.update({variable: str(folder / name) for variable in variables})
    os.environ["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    os.chdir(folder / "work")


def _new_runner(**env: str):
    """The bot's own runner with its model, but without the MCP servers of any folder above."""
    from .config import Config
    from .runner import ClaudeRunner

    class IsolatedRunner(ClaudeRunner):
        async def _build_options(self):
            return dataclasses.replace(await super()._build_options(), strict_mcp_config=True)

    return IsolatedRunner(work_dir=os.getcwd(), model=Config().model, env_overrides=env)


def check_imports() -> None:
    """Import the whole bot and look for everything it uses from the SDK."""
    package = importlib.import_module(__package__)
    for module in pkgutil.iter_modules(package.__path__):
        importlib.import_module(f"{__package__}.{module.name}")
    sdk = importlib.import_module(DEFAULT_PACKAGE.replace("-", "_"))
    for class_name, names in _USED_FIELDS.items():
        cls = getattr(sdk, class_name)
        known = {*dir(cls), *getattr(cls, "__dataclass_fields__", ())}
        missing = [name for name in names if name not in known]
        if missing:
            raise CheckFailed(f"{class_name} has no {', '.join(missing)}")
    # Refuses options the SDK does not know. No URL: the proxy is not needed for this
    asyncio.run(_new_runner(ANTHROPIC_BASE_URL="none")._build_options())


def check_cli() -> None:
    """Run the bundled CLI."""
    sdk = importlib.import_module(DEFAULT_PACKAGE.replace("-", "_"))
    cli = Path(sdk.__file__).parent / "_bundled" / "claude"
    proc = subprocess.run(
        [cli, "--version"], stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", timeout=60
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise CheckFailed(f"claude --version failed (rc={proc.returncode}): {proc.stderr or proc.stdout}")


async def _turn() -> None:
    from .runner import EventType

    runner = _new_runner()
    text, result = "", None
    try:
        async for event in runner.run(_PROMPT):
            if event.type == EventType.TEXT_DELTA:
                text += event.text
            elif event.type == EventType.RESULT:
                result = event
    finally:
        await runner.stop()
    if result is None or result.is_error:
        raise CheckFailed(f"a test turn failed: {(result and result.text) or text or 'no result'}")
    if not text.strip():
        raise CheckFailed("a test turn failed: the reply is empty")


def check_turn() -> None:
    """One real turn through the bot's runner, its gateway and its model."""
    try:
        asyncio.run(asyncio.wait_for(_turn(), _TURN_TIMEOUT))
    except TimeoutError as e:
        raise CheckFailed(f"a test turn failed: no reply within {_TURN_TIMEOUT:.0f} s") from e


def main() -> int:
    parser = argparse.ArgumentParser(prog="claude_tg.sdk_smoke")
    parser.add_argument("--turn", action="store_true", help="only do the test turn")
    checks = {"turn": check_turn}
    if not parser.parse_args().turn:
        checks = {"imports": check_imports, "cli": check_cli, **checks}

    report = {"failed": "", "error": ""}
    with tempfile.TemporaryDirectory(prefix="smoke-", ignore_cleanup_errors=True) as folder:
        _isolate(Path(folder))
        for step, check in checks.items():
            try:
                check()
            except Exception as e:
                error = str(e) if isinstance(e, CheckFailed) else f"{type(e).__name__}: {e}"
                report = {"failed": step, "error": short_reason(error)}
                break
    print(json.dumps(report))
    return 1 if report["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
