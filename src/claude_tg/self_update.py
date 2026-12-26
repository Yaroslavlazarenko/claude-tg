"""Self-update helpers: repo discovery, async git operations, and package reinstall."""
import asyncio
import importlib
import importlib.metadata
import json
import logging
import os
import signal
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

from .update_guard import find_uv_binary, redact

logger = logging.getLogger(__name__)

PACKAGE_NAME = "claude-tg"
_GIT_TIMEOUT = 60.0
_INSTALL_TIMEOUT = 300.0
_MAX_LOG_CHARS = 2500
_UNSET = object()


@dataclass(frozen=True)
class CommandResult:
    """Result of an async subprocess command."""

    returncode: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    @property
    def error_text(self) -> str:
        return (self.stderr or self.stdout or "").strip()


def is_repo_dir(path: Path) -> bool:
    """Return True if `path` looks like a claude-tg git repository checkout."""
    return (
        path.is_dir()
        and (path / ".git").exists()
        and (path / "pyproject.toml").is_file()
    )


def _repo_from_direct_url(package: str = PACKAGE_NAME) -> Path | None:
    """Inspect PEP 610 direct_url.json for a local file:// checkout."""
    try:
        dist = importlib.metadata.distribution(package)
        raw = dist.read_text("direct_url.json")
    except (importlib.metadata.PackageNotFoundError, OSError, FileNotFoundError):
        return None
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    url = data.get("url")
    if not isinstance(url, str):
        return None
    parsed = urlparse(url)
    if parsed.scheme != "file":
        return None
    local_path = Path(url2pathname(parsed.path)).expanduser().resolve()
    return local_path if is_repo_dir(local_path) else None


def resolve_repo_dir(
    configured: str | None = None,
    *,
    source_file: Path | None = None,
    package: str = PACKAGE_NAME,
) -> Path | None:
    """Locate the local claude-tg git repository.

    Resolution order (first match wins):
    1. `configured` / `CLAUDE_TG_REPO_DIR` environment variable
    2. PEP 610 `direct_url.json` local `file://` URL from installed metadata
    3. Editable/source checkout relative to this module
    """
    env_dir = configured if configured is not None else os.environ.get("CLAUDE_TG_REPO_DIR")
    if env_dir and env_dir.strip():
        candidate = Path(env_dir.strip()).expanduser().resolve()
        if is_repo_dir(candidate):
            return candidate

    from_meta = _repo_from_direct_url(package)
    if from_meta is not None:
        return from_meta

    origin = (source_file or Path(__file__)).resolve()
    if len(origin.parents) >= 3:
        candidate = origin.parents[2]
        if is_repo_dir(candidate):
            return candidate

    return None


def get_installed_version(package: str = PACKAGE_NAME) -> str:
    """Return the installed distribution version, or empty string if unavailable."""
    importlib.invalidate_caches()
    try:
        return (importlib.metadata.version(package) or "").strip()
    except (importlib.metadata.PackageNotFoundError, KeyError):
        return ""


def read_pyproject_version(repo_dir: Path) -> str:
    """Read `[project].version` from `pyproject.toml`, or empty string on failure."""
    pyproject = repo_dir / "pyproject.toml"
    try:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return ""
    project = data.get("project")
    if isinstance(project, dict):
        version = project.get("version")
        if isinstance(version, str):
            return version.strip()
    return ""


def _snapshot_package_files(pkg_dir: Path) -> dict[Path, bytes]:
    """Read non-bytecode files inside a package directory, keyed by relative path."""
    files: dict[Path, bytes] = {}
    if not pkg_dir.is_dir():
        return files
    for path in sorted(pkg_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(pkg_dir)
        if "__pycache__" in rel.parts or path.suffix in {".pyc", ".pyo"}:
            continue
        files[rel] = path.read_bytes()
    return files


def is_installed_out_of_sync(
    repo_dir: Path,
    *,
    installed_dir: Path | None = None,
    installed_version: str | None = None,
) -> bool:
    """Return True if the installed claude_tg package differs from `repo_dir`."""
    repo_ver = read_pyproject_version(repo_dir)
    cur_ver = installed_version if installed_version is not None else get_installed_version()
    if repo_ver and cur_ver and repo_ver != cur_ver:
        return True

    repo_src_dir = (repo_dir / "src" / "claude_tg").resolve()
    inst_dir = (installed_dir or Path(__file__).resolve().parent).resolve()
    if not repo_src_dir.is_dir() or not inst_dir.is_dir() or inst_dir == repo_src_dir:
        return False
    return _snapshot_package_files(repo_src_dir) != _snapshot_package_files(inst_dir)


def _is_uv_tool_env(executable: str | None = None) -> bool:
    """Return True if `executable` appears to live inside a uv tools environment."""
    exe_str = executable or sys.executable
    candidates = [Path(exe_str), Path(exe_str).resolve()]
    tool_dir_env = os.environ.get("UV_TOOL_DIR", "").strip()
    if tool_dir_env:
        tool_dir = Path(tool_dir_env).expanduser().resolve()
        for cand in candidates:
            try:
                cand.relative_to(tool_dir)
                return True
            except ValueError:
                continue
    for cand in candidates:
        parts = cand.parts
        for i in range(len(parts) - 1):
            if parts[i] == "uv" and parts[i + 1] == "tools":
                return True
    return False


def build_install_command(
    repo_dir: Path,
    *,
    executable: str | None = None,
    uv_binary: object = _UNSET,
    python_version: str | None = None,
) -> tuple[list[str], str]:
    """Choose the reinstall command and a human-readable method label."""
    exe = executable or sys.executable
    uv = find_uv_binary() if uv_binary is _UNSET else uv_binary
    if uv and _is_uv_tool_env(exe):
        py_ver = python_version or f"{sys.version_info.major}.{sys.version_info.minor}"
        return (
            [str(uv), "tool", "install", "--force", "--python", py_ver, str(repo_dir)],
            "uv tool install",
        )
    return (
        [exe, "-m", "pip", "install", "--force-reinstall", "--no-deps", str(repo_dir)],
        "pip install",
    )


def format_redacted(text: str, limit: int = 500) -> str:
    """Redact environment secrets and truncate text for Telegram replies."""
    cleaned = redact(text).strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 1] + "…"


def truncate_text(text: str, limit: int = _MAX_LOG_CHARS) -> str:
    """Truncate multi-line text cleanly to stay within Telegram message limits."""
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 1].rstrip() + "\n…"


async def run_command(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    timeout: float = _GIT_TIMEOUT,
) -> CommandResult:
    """Run a command asynchronously without blocking the event loop."""
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(cwd) if cwd is not None else None,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except BaseException:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            await proc.wait()
        except Exception:
            pass
        raise
    return CommandResult(
        returncode=proc.returncode or 0,
        stdout=stdout_b.decode(errors="replace"),
        stderr=stderr_b.decode(errors="replace"),
    )


async def git_status_porcelain(repo_dir: Path) -> CommandResult:
    return await run_command(["git", "status", "--porcelain"], cwd=repo_dir)


async def git_rev_parse(repo_dir: Path, ref: str = "HEAD", *, short: bool = True) -> CommandResult:
    cmd = ["git", "rev-parse"]
    if short:
        cmd.append("--short")
    cmd.append(ref)
    return await run_command(cmd, cwd=repo_dir)


async def git_current_branch(repo_dir: Path) -> str:
    res = await run_command(["git", "branch", "--show-current"], cwd=repo_dir)
    if res.ok and res.stdout.strip():
        return res.stdout.strip()
    return "HEAD"


async def git_fetch_tags(repo_dir: Path) -> CommandResult:
    return await run_command(["git", "fetch", "--tags"], cwd=repo_dir)


async def git_pull_ff_only(repo_dir: Path) -> CommandResult:
    return await run_command(["git", "pull", "--ff-only"], cwd=repo_dir)


async def git_log_oneline(
    repo_dir: Path,
    old_ref: str,
    new_ref: str,
    *,
    max_chars: int = _MAX_LOG_CHARS,
) -> str:
    res = await run_command(
        ["git", "log", "--oneline", f"{old_ref}..{new_ref}"],
        cwd=repo_dir,
    )
    if not res.ok:
        return ""
    return truncate_text(redact(res.stdout), limit=max_chars)


async def reinstall_package(
    repo_dir: Path,
    *,
    executable: str | None = None,
    uv_binary: object = _UNSET,
    python_version: str | None = None,
) -> tuple[bool, str, str]:
    """Reinstall claude-tg from `repo_dir`.

    Returns `(success, method, detail)` where `detail` is redacted on error.
    """
    cmd, method = build_install_command(
        repo_dir,
        executable=executable,
        uv_binary=uv_binary,
        python_version=python_version,
    )
    logger.info("Reinstalling %s using %s: %s", PACKAGE_NAME, method, " ".join(cmd))
    try:
        res = await run_command(cmd, cwd=repo_dir, timeout=_INSTALL_TIMEOUT)
    except asyncio.TimeoutError:
        return False, method, f"{method} timed out ({_INSTALL_TIMEOUT:.0f}s)"
    except OSError as e:
        return False, method, format_redacted(str(e))
    if res.ok:
        return True, method, ""
    detail = format_redacted(res.error_text or f"exit code {res.returncode}")
    return False, method, detail
