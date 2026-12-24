"""The token that every caller of the local HTTP API has to send.

A request to that API becomes a prompt for a Claude that may run any command, so being
able to connect to 127.0.0.1 must not be enough to use it.
"""
import contextlib
import fcntl
import logging
import os
import re
import secrets
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

TOKEN_ENV = "CLAUDE_TG_API_TOKEN"

_PRINTABLE = re.compile(r"[!-~]+")  # what an HTTP header can carry: ASCII without spaces
_MIN_FILE_TOKEN = 20  # ours have 43 characters, so a shorter one was cut off


def token_path(work_dir: str) -> Path:
    return Path(work_dir).absolute() / "data" / "api_token"


def token_source(work_dir: str) -> str:
    """Name the place this work_dir's token comes from, for error messages."""
    if os.environ.get(TOKEN_ENV, "").strip():
        return f"the environment variable {TOKEN_ENV}"
    return f"the file {token_path(work_dir)}"


def read_token(work_dir: str) -> str:
    """Return the token from the environment or the file, or "" if there is none."""
    return _env_token() or _read_file(token_path(work_dir))


def load_or_create_token(work_dir: str) -> str:
    """Like read_token, but create a missing file and keep other users out of it.

    Raises OSError or ValueError if there is no usable token.
    """
    if token := _env_token():
        return token
    path = token_path(work_dir)
    path.parent.mkdir(exist_ok=True)
    with _locked(path.parent):  # two bots that start at once must end up with the same token
        _tighten(path)
        return _read_file(path) or _create_file(path)


def _env_token() -> str:
    token = os.environ.get(TOKEN_ENV, "").strip()
    if token and not _PRINTABLE.fullmatch(token):
        raise ValueError(f"{TOKEN_ENV} may only contain ASCII characters without spaces")
    return token


def _read_file(path: Path) -> str:
    """Return the token in the file, or "" if the file is missing, empty or damaged."""
    try:
        token = path.read_text(encoding="ascii", errors="replace").strip()
    except FileNotFoundError:
        return ""
    return token if len(token) >= _MIN_FILE_TOKEN and _PRINTABLE.fullmatch(token) else ""


def _create_file(path: Path) -> str:
    """Write a new token. The complete file appears at once, readable only by its owner."""
    replaced = path.exists()
    token = secrets.token_urlsafe(32)
    fd, tmp = tempfile.mkstemp(prefix=".api_token-", dir=path.parent)  # has mode 0600
    try:
        with os.fdopen(fd, "w") as f:
            f.write(token)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise
    logger.info("%s API token file %s", "Replaced the damaged" if replaced else "Created the", path)
    return token


def _tighten(path: Path) -> None:
    try:
        mode = path.stat().st_mode & 0o777
    except FileNotFoundError:
        return
    if mode & ~0o600:
        path.chmod(0o600)
        logger.warning(
            "%s had mode %o, set to 600. If other users may have read it, delete it and restart the bot.",
            path, mode,
        )


@contextlib.contextmanager
def _locked(directory: Path):
    fd = os.open(directory, os.O_RDONLY)
    try:
        with contextlib.suppress(OSError):  # some network file systems have no locks
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)
