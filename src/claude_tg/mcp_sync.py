"""Detect stale claude-tg-mcp installations and reap stale/idle sessions."""
import hashlib
import logging
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

logger = logging.getLogger(__name__)

DEFAULT_MCP_BINARY = "claude-tg-mcp"
_TRACKED_PACKAGE_MODULES = ("mcp_server.py", "conversation_log.py", "api_token.py")


@dataclass(frozen=True)
class MCPFingerprint:
    """Content digest of the installed MCP server entrypoint and modules."""

    digest: str
    paths: tuple[str, ...] = ()


def _read_shebang_interpreter(script_path: Path) -> Path | None:
    """Return the interpreter path from a script's shebang without resolving venv symlinks."""
    try:
        with script_path.open("rb") as f:
            first_line = f.readline(512).decode("utf-8", errors="replace").strip()
    except OSError:
        return None
    if not first_line.startswith("#!"):
        return None
    parts = first_line[2:].strip().split()
    if not parts:
        return None
    interp = Path(parts[0])
    # For `#!/usr/bin/env python3` there is no venv root encoded in the shebang.
    if interp.name == "env":
        return None
    return interp


def _site_packages_candidates(env_root: Path) -> list[Path]:
    """Return site-packages directories directly under a virtualenv/tool root."""
    candidates: list[Path] = []
    lib_dir = env_root / "lib"
    if lib_dir.is_dir():
        candidates.extend(sorted(lib_dir.glob("python*/site-packages")))
    return [p for p in candidates if p.is_dir()]


def _collect_package_files_from_site_packages(site_packages: Path) -> list[Path]:
    """Locate claude-tg-mcp implementation files for wheel or editable installs."""
    found: list[Path] = []
    pkg_dir = site_packages / "claude_tg"
    if pkg_dir.is_dir():
        for name in _TRACKED_PACKAGE_MODULES:
            mod_path = pkg_dir / name
            if mod_path.is_file():
                found.append(mod_path)

    # Editable installs via hatchling/uv write `_editable_impl_claude_tg.pth` pointing to src/.
    for pth in sorted(site_packages.glob("*claude_tg*.pth")):
        try:
            lines = pth.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            raw = line.strip()
            if not raw or raw.startswith("#") or raw.startswith("import "):
                continue
            editable_pkg = Path(raw) / "claude_tg"
            if editable_pkg.is_dir():
                for name in _TRACKED_PACKAGE_MODULES:
                    mod_path = editable_pkg / name
                    if mod_path.is_file():
                        found.append(mod_path)
    return found


def resolve_mcp_server_files(binary: str = DEFAULT_MCP_BINARY) -> tuple[Path, ...]:
    """Resolve the files backing the `claude-tg-mcp` command that Claude CLI spawns."""
    candidates: list[Path] = []
    exe = shutil.which(binary)
    if exe:
        exe_path = Path(exe)
        resolved_exe = exe_path.resolve()
        # Prefer the resolved script path so repointing a symlink alters the fingerprint.
        candidates.append(resolved_exe)

        env_roots: list[Path] = []
        interp = _read_shebang_interpreter(resolved_exe)
        if interp is not None:
            # Do NOT call interp.resolve(): uv symlinks venv python to the base interpreter dir.
            env_roots.append(interp.parent.parent)
        env_roots.append(resolved_exe.parent.parent)

        seen_roots: set[Path] = set()
        for root in env_roots:
            if root in seen_roots:
                continue
            seen_roots.add(root)
            for sp in _site_packages_candidates(root):
                candidates.extend(_collect_package_files_from_site_packages(sp))

    # Fallback to the running package's own modules when binary is missing or unmapped.
    if not any(p.name == "mcp_server.py" for p in candidates):
        local_dir = Path(__file__).resolve().parent
        for name in _TRACKED_PACKAGE_MODULES:
            mod_path = local_dir / name
            if mod_path.is_file():
                candidates.append(mod_path)

    deduped: dict[str, Path] = {}
    for path in candidates:
        key = str(path.resolve()) if path.exists() else str(path)
        deduped.setdefault(key, path)
    return tuple(sorted(deduped.values(), key=lambda p: str(p)))


def compute_mcp_fingerprint(
    binary: str = DEFAULT_MCP_BINARY,
    *,
    extra_paths: Sequence[Path] = (),
) -> MCPFingerprint:
    """Compute a deterministic SHA-256 fingerprint of the active MCP server code."""
    paths = list(resolve_mcp_server_files(binary))
    for extra in extra_paths:
        paths.append(Path(extra))

    unique_paths = sorted({p for p in paths}, key=lambda p: str(p))
    hasher = hashlib.sha256()
    recorded: list[str] = []
    for path in unique_paths:
        path_str = str(path)
        recorded.append(path_str)
        hasher.update(path_str.encode("utf-8", errors="replace"))
        hasher.update(b"\0")
        try:
            hasher.update(path.read_bytes())
        except OSError:
            hasher.update(b"<MISSING>")
        hasher.update(b"\0")
    return MCPFingerprint(digest=hasher.hexdigest(), paths=tuple(recorded))


def is_session_idle(session: Any) -> bool:
    """Return True if a chat/task session has no active turn or queued inputs."""
    runner = session.runner
    if getattr(runner, "is_processing", False):
        return False
    if (
        getattr(session, "buffer", None)
        or getattr(session, "buffer_photos", None)
        or getattr(session, "buffer_docs", None)
        or getattr(session, "buffer_triggers", None)
    ):
        return False
    has_pending = getattr(runner, "has_pending_events", None)
    if callable(has_pending) and has_pending():
        return False
    return True


def should_reap_session(
    session: Any,
    *,
    current_fingerprint: str,
    now: float,
    idle_ttl: float = 0.0,
    stale_grace: float = 0.0,
) -> str | None:
    """Return the stop reason ('mcp_stale' or 'idle_ttl') if an idle session should be stopped."""
    runner = session.runner
    if not getattr(runner, "process_alive", False):
        return None
    if not is_session_idle(session):
        return None

    last_activity = float(getattr(session, "last_activity", 0.0) or 0.0)
    idle_for = max(0.0, now - last_activity)

    runner_fp = getattr(runner, "mcp_fingerprint", "") or ""
    if current_fingerprint and runner_fp and runner_fp != current_fingerprint:
        if idle_for >= stale_grace:
            return "mcp_stale"
        return None

    if idle_ttl > 0 and idle_for >= idle_ttl:
        return "idle_ttl"

    return None


async def reap_stale_or_idle_sessions(
    sessions: Sequence[Any],
    *,
    current_fingerprint: MCPFingerprint | str | None = None,
    idle_ttl: float = 0.0,
    stale_grace: float = 0.0,
    now: float | None = None,
    fingerprint_fn: Callable[[], MCPFingerprint] = compute_mcp_fingerprint,
) -> list[tuple[Any, str]]:
    """Gracefully stop idle sessions that have stale MCP code or exceeded `idle_ttl`.

    Preserves `session_id` on every stopped runner so the next message seamlessly
    resumes via `--resume` with fresh `claude-tg-mcp` schemas (and reclaims RAM).
    """
    if current_fingerprint is None:
        target_digest = fingerprint_fn().digest
    elif isinstance(current_fingerprint, MCPFingerprint):
        target_digest = current_fingerprint.digest
    else:
        target_digest = current_fingerprint

    check_time = time.time() if now is None else now
    stopped: list[tuple[Any, str]] = []

    for session in list(sessions):
        reason = should_reap_session(
            session,
            current_fingerprint=target_digest,
            now=check_time,
            idle_ttl=idle_ttl,
            stale_grace=stale_grace,
        )
        if not reason:
            continue

        runner = session.runner
        lock = getattr(runner, "start_lock", None)
        try:
            if lock is not None:
                async with lock:
                    reason = should_reap_session(
                        session,
                        current_fingerprint=target_digest,
                        now=check_time,
                        idle_ttl=idle_ttl,
                        stale_grace=stale_grace,
                    )
                    if not reason:
                        continue
                    logger.info(
                        "Stopping idle Claude session (reason=%s, chat=%s, thread=%s, session_id=%s)",
                        reason,
                        getattr(session, "chat_id", "?"),
                        getattr(session, "thread_id", None),
                        getattr(runner, "session_id", None),
                    )
                    await runner.stop()
            else:
                logger.info(
                    "Stopping idle Claude session (reason=%s, chat=%s, thread=%s, session_id=%s)",
                    reason,
                    getattr(session, "chat_id", "?"),
                    getattr(session, "thread_id", None),
                    getattr(runner, "session_id", None),
                )
                await runner.stop()
            stopped.append((session, reason))
        except Exception as e:
            logger.warning(
                "Failed to stop idle Claude session (reason=%s, chat=%s, thread=%s): %s",
                reason,
                getattr(session, "chat_id", "?"),
                getattr(session, "thread_id", None),
                e,
            )

    return stopped
