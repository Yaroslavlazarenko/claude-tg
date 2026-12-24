"""Automatic periodic updater for claude-agent-sdk (and its bundled Claude Code CLI)."""
import asyncio
import importlib.metadata
import json
import logging
import re
import shutil
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_PACKAGE = "claude-agent-sdk"
PYPI_URL_TEMPLATE = "https://pypi.org/pypi/{package}/json"
_MCP_CONSTRAINT = "mcp>=2,<3"
_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+.*)?$")


@dataclass
class UpdateCheck:
    package: str
    current_version: str
    latest_version: str


@dataclass
class UpdateResult:
    updated: bool
    old_version: str
    new_version: str
    error: str | None = None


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


def get_installed_sdk_version(package: str = DEFAULT_PACKAGE) -> str:
    """Return the installed version of `package` in the current Python environment."""
    try:
        return importlib.metadata.version(package).strip()
    except importlib.metadata.PackageNotFoundError:
        return ""


def find_uv_binary() -> str | None:
    """Locate the `uv` executable, checking common install paths if absent from PATH."""
    uv = shutil.which("uv")
    if uv:
        return uv
    home = Path.home()
    for candidate in (
        home / ".local" / "bin" / "uv",
        home / ".hermes" / "bin" / "uv",
        home / ".cargo" / "bin" / "uv",
    ):
        if candidate.is_file():
            return str(candidate)
    return None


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
) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        try:
            proc.kill()
            await proc.wait()
        except ProcessLookupError:
            pass
        raise
    return (
        proc.returncode or 0,
        stdout_b.decode(errors="replace").strip(),
        stderr_b.decode(errors="replace").strip(),
    )


async def _read_installed_version_fresh(package: str) -> str:
    """Read installed version in a fresh subprocess so dist-info cache is never stale."""
    code = f"import importlib.metadata; print(importlib.metadata.version({package!r}))"
    try:
        rc, out, _ = await _run_cmd([sys.executable, "-c", code], timeout=15)
    except (OSError, asyncio.TimeoutError):
        return ""
    return out.splitlines()[-1].strip() if rc == 0 and out else ""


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


async def apply_update(check: UpdateCheck) -> UpdateResult:
    """Upgrade `claude-agent-sdk` in the current venv while keeping `mcp>=2,<3`."""
    old_version = check.current_version
    uv_bin = find_uv_binary()
    if not uv_bin:
        return UpdateResult(
            updated=False,
            old_version=old_version,
            new_version=old_version,
            error="uv not found in PATH or standard locations",
        )

    cmd = [
        uv_bin,
        "pip",
        "install",
        "--python",
        sys.executable,
        "--upgrade-package",
        check.package,
        check.package,
        _MCP_CONSTRAINT,
    ]
    try:
        rc, out, err = await _run_cmd(cmd, timeout=300)
    except asyncio.TimeoutError:
        return UpdateResult(
            updated=False,
            old_version=old_version,
            new_version=old_version,
            error="uv pip install timed out (300s)",
        )
    except OSError as e:
        return UpdateResult(
            updated=False,
            old_version=old_version,
            new_version=old_version,
            error=str(e),
        )

    if rc != 0:
        detail = (err or out or f"rc={rc}")[:400]
        return UpdateResult(
            updated=False,
            old_version=old_version,
            new_version=old_version,
            error=f"uv pip install failed (rc={rc}): {detail}",
        )

    new_version = await _read_installed_version_fresh(check.package) or old_version
    return UpdateResult(
        updated=bool(new_version and new_version != old_version),
        old_version=old_version,
        new_version=new_version,
    )
