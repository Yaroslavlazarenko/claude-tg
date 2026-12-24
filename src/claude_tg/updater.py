"""Automatic periodic updater for claude-agent-sdk (and its bundled Claude Code CLI).

A new version is first tried in a throwaway environment (`verify_update`). Only the exact
set of packages that passed is installed for the bot (`apply_update`), and `update_guard`
goes back to the previous set if the bot does not come up with it.
"""
import asyncio
import contextlib
import hashlib
import importlib.util
import json
import logging
import os
import re
import shutil
import signal
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .update_guard import (
    DEFAULT_PACKAGE,
    UpdateGuard,
    find_uv_binary,
    get_installed_sdk_version,
    install_command,
    install_packages,
    redact,
    short_reason,
)

logger = logging.getLogger(__name__)

PYPI_URL_TEMPLATE = "https://pypi.org/pypi/{package}/json"
_MCP_CONSTRAINT = "mcp>=2,<3"
_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+.*)?$")
_INSTALL_TIMEOUT = 600.0
_SMOKE_TIMEOUT = 300.0
# Set for everything a trial starts, to find processes that detached themselves
_TRIAL_MARKER = "CLAUDE_TG_SDK_TRIAL"


@dataclass
class UpdateCheck:
    package: str
    current_version: str
    latest_version: str


@dataclass
class VerifiedUpdate:
    """A version that passed its check."""

    old_version: str
    new_version: str
    packages: list[str]  # the exact set that was tried, to be installed as it is
    previous: list[str]  # what the bot runs on, to go back to


@dataclass
class UpdateResult:
    updated: bool
    old_version: str
    new_version: str
    error: str | None = None


class UpdateRejected(Exception):
    """The release does not work with this bot."""


class UpdatePostponed(Exception):
    """The release could not be judged now, for example because the gateway is down."""


def parse_semver(version: str) -> tuple[tuple[int, int, int], bool, str] | None:
    """Parse semver string into ((major, minor, patch), is_stable, prerelease)."""
    m = _SEMVER_RE.match(version.strip())
    if not m:
        return None
    core = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    pre = m.group(4)
    return core, pre is None, pre or ""


def is_newer_version(latest: str, current: str) -> bool:
    """Return True if `latest` is strictly newer than `current`."""
    p_latest = parse_semver(latest)
    p_current = parse_semver(current)
    if p_latest is None or p_current is None:
        return False
    core_l, stable_l, pre_l = p_latest
    core_c, stable_c, pre_c = p_current
    if core_l != core_c:
        return core_l > core_c
    if stable_l != stable_c:
        return stable_l
    return pre_l > pre_c


def _fetch_latest_pypi_version_sync(package: str, timeout: float = 20.0) -> str | None:
    url = PYPI_URL_TEMPLATE.format(package=package)
    req = urllib.request.Request(url, headers={"User-Agent": "claude-tg-updater/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as e:
        logger.warning("Failed to query PyPI for %s: %s", package, e)
        return None
    info = data.get("info") if isinstance(data, dict) else None
    version = info.get("version") if isinstance(info, dict) else None
    return version.strip() if isinstance(version, str) and version.strip() else None


async def fetch_latest_pypi_version(package: str = DEFAULT_PACKAGE, timeout: float = 20.0) -> str | None:
    """Fetch the latest published version of `package` from PyPI."""
    return await asyncio.to_thread(_fetch_latest_pypi_version_sync, package, timeout)


async def _run_cmd(
    cmd: list[str],
    *,
    timeout: float,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> tuple[int, str, str]:
    # Files, not pipes: a pipe stays open, and waiting for its end hangs, as long as a detached child lives
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            env=env,
            cwd=cwd,
            start_new_session=True,
        )
        try:
            await asyncio.wait_for(proc.wait(), timeout=timeout)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)  # with the children it started
            await proc.wait()
            raise
        stdout.seek(0)
        stderr.seek(0)
        return (
            proc.returncode or 0,
            stdout.read().decode(errors="replace").strip(),
            stderr.read().decode(errors="replace").strip(),
        )


async def check_for_update(package: str = DEFAULT_PACKAGE) -> UpdateCheck | None:
    """Return UpdateCheck if a newer `claude-agent-sdk` is available on PyPI."""
    current = get_installed_sdk_version(package)
    if not current:
        logger.debug("%s is not installed; skipping update check", package)
        return None
    latest = await fetch_latest_pypi_version(package)
    if not latest:
        return None
    if is_newer_version(latest, current):
        return UpdateCheck(
            package=package,
            current_version=current,
            latest_version=latest,
        )
    return None


# --- Trial in a throwaway environment ---


def _trial_folder(work_dir: str) -> Path:
    """Folder for the trials of this bot, near uv's cache so that uv can link files instead of copying."""
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    bot_id = hashlib.sha256(str(Path(work_dir).resolve()).encode()).hexdigest()[:8]
    return cache / "claude-tg" / f"sdk-trial-{bot_id}"


def _trial_processes(folder: Path) -> list[int]:
    """Everything that was started from a trial folder and still runs, also if it detached itself."""
    marker = f"{_TRIAL_MARKER}={folder}".encode()
    pids = []
    for environ in Path("/proc").glob("[0-9]*/environ"):
        with contextlib.suppress(OSError):  # gone already, or not ours
            if marker in environ.read_bytes().split(b"\0"):
                pids.append(int(environ.parent.name))
    return pids


def remove_trial(work_dir: str) -> None:
    """Delete the trial folder and stop what still runs from it, also after an interrupted trial."""
    folder = _trial_folder(work_dir)
    if not folder.exists():
        return
    for pid in _trial_processes(folder):
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
    shutil.rmtree(folder, ignore_errors=True)


def _prepare_trial(folder: Path) -> None:
    folder.mkdir(mode=0o700, parents=True)
    (folder / "tmp").mkdir()
    # Only the bot's own code: with the whole site-packages in PYTHONPATH the old SDK would be loaded
    shutil.copytree(
        Path(__file__).parent, folder / "src" / "claude_tg", ignore=shutil.ignore_patterns("__pycache__")
    )


def _package_name(requirement: str) -> str:
    return re.split(r"[\s=@<>~!\[;]", requirement, maxsplit=1)[0].lower()


async def _list_packages(uv: str, python: str) -> list[str]:
    """Exact versions in an environment, without claude-tg itself."""
    rc, out, err = await _run_cmd([uv, "pip", "freeze", "--python", python], timeout=60)
    if rc != 0:
        raise UpdatePostponed(f"uv pip freeze failed: {short_reason(err)}")
    # "-e" is claude-tg in a development checkout
    lines = [line.strip() for line in out.splitlines() if line.strip() and not line.startswith(("#", "-e "))]
    return sorted(line for line in lines if _package_name(line) != "claude-tg")


async def _install_for_trial(uv: str, python: str, packages: list[str], env: dict[str, str]) -> None:
    error = ""
    for options in (["--offline"], []):  # after a postponed trial everything is in the cache
        rc, _, error = await _run_cmd(
            install_command(uv, python, packages, *options), timeout=_INSTALL_TIMEOUT, env=env
        )
        if rc == 0:
            return
    raise UpdatePostponed(short_reason(error))


async def _smoke_test(python: str, folder: Path, env: dict[str, str], *args: str) -> tuple[str, str]:
    """Run sdk_smoke with this interpreter. Returns the step that failed and why, or ("", "")."""
    try:
        rc, out, err = await _run_cmd(
            [python, "-m", "claude_tg.sdk_smoke", *args], timeout=_SMOKE_TIMEOUT, env=env, cwd=folder
        )
    except asyncio.TimeoutError:
        return "turn", f"no result after {_SMOKE_TIMEOUT:.0f} s"
    if rc in (-signal.SIGTERM, -signal.SIGKILL):  # the service is being stopped, or memory ran out
        raise UpdatePostponed("the check was killed")
    try:
        report = json.loads(out.splitlines()[-1])
        step, error = str(report["failed"]), short_reason(str(report["error"]))
    except (IndexError, KeyError, TypeError, ValueError):
        step, error = "turn", f"the check crashed (exit code {rc})"
    if step:
        logger.info("Output of the failed check: %s", redact(err)[-2000:] or "-")
    return step, error


async def verify_update(check: UpdateCheck, work_dir: str) -> VerifiedUpdate:
    """Try a new version in a throwaway environment; the one the bot runs in is not touched.

    Raises UpdateRejected if the release does not work with this bot, UpdatePostponed if that
    cannot be said now.
    """
    uv = find_uv_binary()
    if not uv:
        raise UpdatePostponed("uv not found in PATH or standard locations")
    folder = _trial_folder(work_dir)
    python = str(folder / "venv" / "bin" / "python")
    new_sdk = f"{check.package}=={check.latest_version}"
    env = {
        **os.environ,
        _TRIAL_MARKER: str(folder),
        "PYTHONPATH": str(folder / "src"),
        "TMPDIR": str(folder / "tmp"),
    }
    await asyncio.to_thread(remove_trial, work_dir)
    try:
        previous = await _list_packages(uv, sys.executable)
        await asyncio.to_thread(_prepare_trial, folder)
        rc, _, err = await _run_cmd(
            [uv, "venv", "--quiet", "--python", sys.executable, str(folder / "venv")], timeout=60, env=env
        )
        if rc != 0:
            raise UpdatePostponed(f"uv venv failed: {short_reason(err)}")
        others = [line for line in previous if _package_name(line) != check.package]
        await _install_for_trial(uv, python, [new_sdk, *others], env)
        # Everything is there now, so this only changes other packages if the new version needs that
        rc, _, err = await _run_cmd(
            [uv, "pip", "install", "--quiet", "--python", python, "--only-binary", check.package,
             new_sdk, _MCP_CONSTRAINT],
            timeout=_INSTALL_TIMEOUT, env=env,
        )
        if rc != 0:
            unsolvable = "No solution found" in err
            raise (UpdateRejected if unsolvable else UpdatePostponed)(short_reason(err))
        packages = await _list_packages(uv, python)

        step, error = await _smoke_test(python, folder, env)
        if step == "turn":
            if (await _smoke_test(sys.executable, folder, env, "--turn"))[0]:
                raise UpdatePostponed(f"a test turn fails on {check.current_version} as well: {error}")
            # Once more, because the gateway may have been away only for a moment
            step, error = await _smoke_test(python, folder, env, "--turn")
        if step:
            raise UpdateRejected(error)

        # Rehearse the way back: it has to work without the network when it is needed
        await _install_for_trial(uv, python, previous, env)
        return VerifiedUpdate(check.current_version, check.latest_version, packages, previous)
    except OSError as e:  # includes timeouts
        raise UpdatePostponed(short_reason(f"{type(e).__name__}: {e}")) from e
    finally:
        await asyncio.to_thread(remove_trial, work_dir)


async def drop_cached_versions(package: str = DEFAULT_PACKAGE) -> None:
    """Remove all versions of the SDK from uv's cache: 300 MB each, and uv keeps them forever."""
    uv = find_uv_binary()
    sdk = importlib.util.find_spec(package.replace("-", "_"))
    # In uv's symlink mode the installed files are links into the cache
    if not uv or not sdk or Path(sdk.origin).is_symlink():
        return
    try:
        # Waits while another uv process uses the cache
        await _run_cmd([uv, "cache", "clean", "--quiet", package], timeout=30)
    except OSError as e:
        logger.info("Could not clean the cache of uv: %s", type(e).__name__)


# --- Install for the bot ---


async def apply_update(update: VerifiedUpdate, work_dir: str) -> UpdateResult:
    """Install exactly what was tried. The way back is on disk before anything changes."""
    old, new = update.old_version, update.new_version
    guard = UpdateGuard(work_dir)
    uv = find_uv_binary()
    try:
        if not uv:
            raise UpdatePostponed("uv not found in PATH or standard locations")
        if await _list_packages(uv, sys.executable) != update.previous:
            raise UpdatePostponed("the installed packages have changed since the check")
        guard.begin(old, new, update.previous)
    except (UpdatePostponed, OSError) as e:
        return UpdateResult(updated=False, old_version=old, new_version=old, error=str(e))

    # In a thread, because a restart of the bot must not cancel it half-way
    error = await asyncio.to_thread(install_packages, update.packages)
    try:
        if not error and await _list_packages(uv, sys.executable) != update.packages:
            error = "the installed packages differ from the tried ones"
        if not error:
            guard.installed()
    except (UpdatePostponed, OSError) as e:
        error = str(e)
    if error:
        await asyncio.to_thread(guard.roll_back, error)
        return UpdateResult(updated=False, old_version=old, new_version=old, error=error)
    return UpdateResult(updated=True, old_version=old, new_version=new)
