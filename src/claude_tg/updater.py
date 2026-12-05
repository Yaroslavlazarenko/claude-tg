"""Automatic periodic updater for Claude Code CLI."""
import asyncio
import json
import logging
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_PACKAGE = "@anthropic-ai/claude-code"
_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+.*)?$")
_CLI_VERSION_RE = re.compile(r"(\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?)")


@dataclass
class ClaudeInstall:
    kind: str  # "npm" | "native"
    package: str
    version: str
    pkg_json: Path | None = None
    prefix: str | None = None


@dataclass
class UpdateCheck:
    install: ClaudeInstall
    current_version: str
    latest_version: str | None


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


def detect_claude_install(package: str = DEFAULT_PACKAGE) -> ClaudeInstall | None:
    """Inspect `claude` in PATH to determine install method and current version."""
    claude_bin = shutil.which("claude")
    if not claude_bin:
        return None

    try:
        real_bin = Path(claude_bin).resolve()
    except OSError:
        real_bin = Path(claude_bin)

    pkg_json = real_bin.parent.parent / "package.json"
    if pkg_json.is_file():
        try:
            data = json.loads(pkg_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = None
        if isinstance(data, dict) and data.get("name") == package and isinstance(data.get("version"), str):
            npm_prefix: str | None = None
            parents = pkg_json.parents
            scope = package.split("/")[0] if "/" in package else ""
            if scope:
                if (
                    len(parents) >= 5
                    and parents[1].name == scope
                    and parents[2].name == "node_modules"
                    and parents[3].name == "lib"
                ):
                    npm_prefix = str(parents[4])
            elif (
                len(parents) >= 4
                and parents[1].name == "node_modules"
                and parents[2].name == "lib"
            ):
                npm_prefix = str(parents[3])
            return ClaudeInstall(
                kind="npm",
                package=package,
                version=data["version"].strip(),
                pkg_json=pkg_json,
                prefix=npm_prefix,
            )

    return ClaudeInstall(kind="native", package=package, version="")


async def _run_cmd(
    cmd: list[str],
    *,
    timeout: float,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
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


async def get_cli_version() -> str:
    """Query `claude --version` and extract version string."""
    claude_bin = shutil.which("claude")
    if not claude_bin:
        return ""
    try:
        rc, out, _ = await _run_cmd([claude_bin, "--version"], timeout=15)
    except (OSError, asyncio.TimeoutError):
        return ""
    if rc != 0:
        return ""
    m = _CLI_VERSION_RE.search(out)
    return m.group(1) if m else ""


async def check_for_update(package: str = DEFAULT_PACKAGE) -> UpdateCheck | None:
    """Return UpdateCheck if an update should be attempted, else None."""
    install = detect_claude_install(package=package)
    if install is None:
        logger.debug("claude binary not found in PATH; skipping update check")
        return None

    if install.kind == "npm":
        npm_bin = shutil.which("npm")
        if not npm_bin:
            logger.warning("npm not found in PATH; cannot check Claude Code updates")
            return None
        try:
            rc, out, err = await _run_cmd([npm_bin, "view", install.package, "version"], timeout=30)
        except asyncio.TimeoutError:
            logger.warning("npm view timed out checking %s", install.package)
            return None
        except OSError as e:
            logger.warning("npm view failed: %s", e)
            return None
        if rc != 0 or not out:
            logger.warning("npm view returned rc=%d: %s", rc, err[:300])
            return None
        latest = out.splitlines()[-1].strip()
        if is_newer_version(latest, install.version):
            return UpdateCheck(
                install=install,
                current_version=install.version,
                latest_version=latest,
            )
        return None

    # Native installer fallback: `claude update` handles its own version check.
    current = await get_cli_version()
    return UpdateCheck(install=install, current_version=current, latest_version=None)


async def apply_update(check: UpdateCheck) -> UpdateResult:
    """Install the pending Claude Code update."""
    install = check.install
    old_version = check.current_version

    if install.kind == "npm":
        npm_bin = shutil.which("npm")
        if not npm_bin:
            return UpdateResult(
                updated=False,
                old_version=old_version,
                new_version=old_version,
                error="npm not found in PATH",
            )
        cmd = [
            npm_bin,
            "install",
            "-g",
            f"{install.package}@latest",
            "--no-audit",
            "--no-fund",
            "--loglevel=error",
        ]
        if install.prefix:
            cmd.extend(["--prefix", install.prefix])

        try:
            rc, out, err = await _run_cmd(cmd, timeout=300)
        except asyncio.TimeoutError:
            return UpdateResult(
                updated=False,
                old_version=old_version,
                new_version=old_version,
                error="npm install timed out (300s)",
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
                error=f"npm install failed (rc={rc}): {detail}",
            )

        new_install = detect_claude_install(package=install.package)
        new_version = (new_install.version if new_install and new_install.version else "") or await get_cli_version() or old_version
        return UpdateResult(
            updated=bool(new_version and new_version != old_version),
            old_version=old_version,
            new_version=new_version,
        )

    # Native fallback
    claude_bin = shutil.which("claude")
    if not claude_bin:
        return UpdateResult(
            updated=False,
            old_version=old_version,
            new_version=old_version,
            error="claude binary not found",
        )
    clean_env = {k: v for k, v in os.environ.items() if k != "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"}
    try:
        rc, out, err = await _run_cmd([claude_bin, "update"], timeout=300, env=clean_env)
    except asyncio.TimeoutError:
        return UpdateResult(
            updated=False,
            old_version=old_version,
            new_version=old_version,
            error="claude update timed out (300s)",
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
            error=f"claude update failed (rc={rc}): {detail}",
        )
    new_version = await get_cli_version() or old_version
    return UpdateResult(
        updated=bool(old_version and new_version and new_version != old_version),
        old_version=old_version,
        new_version=new_version,
    )
