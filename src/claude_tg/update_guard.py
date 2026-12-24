"""Way back from a claude-agent-sdk update that breaks the bot.

The updater records every update here before it installs it. Until the bot has run on the
new version for two minutes, each start is counted. If the bot cannot be imported, or starts
a third time without that confirmation, the packages from before the update are reinstalled.
The same happens at the next start if the install itself was interrupted.

Only the standard library is used: this has to work when the SDK itself is broken.
"""
import importlib
import importlib.metadata
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_PACKAGE = "claude-agent-sdk"
_MAX_STARTS = 3
_INSTALL_TIMEOUT = 600.0
_MAX_RETRY_DELAY = 3600.0
# Pause before giving up when the bot cannot run at all: systemd starts it again every 5 s
_FAILURE_PAUSE = 60.0
_SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASS|AUTH|CRED|HEADER|COOKIE", re.IGNORECASE)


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


def get_installed_sdk_version(package: str = DEFAULT_PACKAGE) -> str:
    """Return the installed version of `package` in the current Python environment."""
    importlib.invalidate_caches()
    try:
        return (importlib.metadata.version(package) or "").strip()
    except (importlib.metadata.PackageNotFoundError, KeyError):  # missing or damaged
        return ""


def redact(text: str) -> str:
    """Put names in place of environment values: the output of a child process may contain keys."""
    names: dict[str, str] = {}
    for name, value in os.environ.items():
        parts = [value]
        if _SECRET_NAME.search(name):
            parts += re.split(r"[\s,;:'\"=]+", value)  # e.g. "x-api-key: secret"
        names.update({part: f"${name}" for part in parts if len(part) >= 8})
    if names:
        pattern = "|".join(map(re.escape, sorted(names, key=len, reverse=True)))
        text = re.sub(pattern, lambda m: names[m[0]], text)
    return re.sub(r"://[^/\s@]+@", "://***@", text)


def short_reason(text: str, limit: int = 300) -> str:
    """One redacted line for a log or a message."""
    text = " ".join(redact(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def install_command(uv: str, python: str, packages: list[str], *options: str) -> list[str]:
    """Command that puts exactly `packages` into an environment and leaves the rest alone.

    The source package of the SDK has no bundled CLI, so only a wheel will do.
    """
    return [
        uv, "pip", "install", "--quiet", "--python", python, "--no-deps",
        "--only-binary", DEFAULT_PACKAGE, *options, *packages,
    ]


def _run_uv(cmd: list[str]) -> tuple[int, str]:
    """Run uv; on a timeout stop it with everything it started, which subprocess.run() would not do."""
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    with proc:
        try:
            output, _ = proc.communicate(timeout=_INSTALL_TIMEOUT)
        except BaseException:  # also Ctrl+C: leaving the block waits for the end of the process
            os.killpg(proc.pid, signal.SIGKILL)
            raise
    return proc.returncode, output


def install_packages(packages: list[str], *, repair: bool = False) -> str:
    """Install exactly `packages` into the running environment; return the error, if any.

    `repair` also replaces packages whose version is right: an interrupted install may have
    left some of their files missing.
    """
    uv = find_uv_binary()
    if not uv:
        return "uv not found in PATH or standard locations"
    error = ""
    options = ["--reinstall"] if repair else []
    # The check of the update left everything in uv's cache, so the network is the second choice
    for source in (["--offline"], []):
        try:
            rc, output = _run_uv(install_command(uv, sys.executable, packages, *source, *options))
        except subprocess.TimeoutExpired:
            error = f"uv pip install timed out ({_INSTALL_TIMEOUT:.0f}s)"
        except OSError as e:
            error = short_reason(str(e))
        else:
            if rc == 0:
                return ""
            error = short_reason(f"uv pip install failed (rc={rc}): {output}")
    return error


def _restart() -> None:
    """Run the same command again, so that nothing of the other version stays loaded."""
    os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])


class UpdateGuard:
    """Unconfirmed update, skipped versions and unsent notices, in {work_dir}/data/sdk_update.json."""

    def __init__(self, work_dir: str | Path):
        self._path = Path(work_dir) / "data" / "sdk_update.json"

    # --- State ---

    def _load(self) -> dict:
        try:
            state = json.loads(self._path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            state = {}
        except (OSError, ValueError) as e:
            logger.warning("Ignoring unreadable update state %s: %s", self._path, e)
            state = {}
        if not isinstance(state, dict):
            state = {}
        pending = state.get("pending")
        if not (
            isinstance(pending, dict)
            and all(isinstance(pending.get(key), str) for key in ("old", "new"))
            and isinstance(pending.get("packages"), list)
        ):
            state["pending"] = None
        if not isinstance(state.get("skipped"), dict):
            state["skipped"] = {}
        if not isinstance(state.get("notices"), list):
            state["notices"] = []
        return state

    def _save(self, state: dict) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())  # a power cut during the install must not lose the way back
        tmp.replace(self._path)

    @property
    def pending(self) -> dict | None:
        """The update that is not confirmed yet."""
        return self._load()["pending"]

    @property
    def notices(self) -> list[str]:
        """Messages for the user that were not delivered yet."""
        return self._load()["notices"]

    def notice_done(self, text: str) -> None:
        state = self._load()
        state["notices"] = [notice for notice in state["notices"] if notice != text]
        self._save(state)

    def is_skipped(self, version: str) -> bool:
        return version in self._load()["skipped"]

    def skip(self, old: str, new: str, reason: str) -> None:
        """Do not try this version again: it failed its check."""
        state = self._load()
        state["skipped"][new] = reason
        state["notices"].append(f"⚠️ {DEFAULT_PACKAGE} {new} failed its check, staying on {old}: {reason}")
        self._save(state)

    # --- Around an install ---

    def begin(self, old: str, new: str, packages: list[str]) -> None:
        """Record an update before it is installed. `packages` is what to go back to."""
        state = self._load()
        state["pending"] = {
            "old": old, "new": new, "time": time.time(), "installing": True, "starts": 0, "packages": packages,
        }
        self._save(state)

    def installed(self) -> None:
        """The install is complete. Without this the next start goes back: some files may be missing."""
        state = self._load()
        if state["pending"]:
            state["pending"]["installing"] = False
            self._save(state)

    def confirm(self) -> None:
        """The bot has been running for a while: the update stays, unless it is only half installed."""
        state = self._load()
        if state["pending"] and not state["pending"].get("installing"):
            state["pending"] = None
            self._save(state)
            logger.info("%s %s works, update confirmed", DEFAULT_PACKAGE, get_installed_sdk_version())

    def roll_back(self, reason: str) -> bool:
        """Reinstall the packages from before the update. True when they are back."""
        state = self._load()
        pending = state["pending"]
        if not pending or 0 < pending.get("retry_at", 0) - time.time() <= _MAX_RETRY_DELAY:
            return False
        old, new = pending["old"], pending["new"]
        logger.warning("Going back from %s %s to %s: %s", DEFAULT_PACKAGE, new, old, reason)
        error = install_packages(pending["packages"], repair=True)
        if error:
            pending["failures"] = pending.get("failures", 0) + 1
            delay = min(60.0 * 2 ** (pending["failures"] - 1), _MAX_RETRY_DELAY)
            pending["retry_at"] = time.time() + delay
            logger.error(
                "ROLLBACK FAILED: could not go back from %s %s to %s, next attempt in %.0f min: %s",
                DEFAULT_PACKAGE, new, old, delay / 60, error,
            )
            self._save(state)
            return False
        state["pending"] = None
        if not pending.get("installing"):  # else the release is not to blame and may be tried again
            state["skipped"][new] = reason
            state["notices"].append(f"↩️ {DEFAULT_PACKAGE} {new} did not start, went back to {old}")
        self._save(state)
        logger.warning("%s %s is installed again", DEFAULT_PACKAGE, old)
        return True

    # --- Start of the bot ---

    def on_start(self) -> None:
        """Count a start on an unconfirmed version; from the third one on, go back and start again."""
        try:
            state = self._load()
            pending = state["pending"]
            if not pending:
                return
            installed = get_installed_sdk_version()
            if installed and installed not in (pending["old"], pending["new"]):
                logger.info("%s %s was installed by hand, forgetting the last update", DEFAULT_PACKAGE, installed)
                state["pending"] = None
                self._save(state)
                return
            pending["starts"] += 1
            self._save(state)
            logger.info("%s %s is not confirmed yet (start %d)", DEFAULT_PACKAGE, pending["new"], pending["starts"])
            if pending.get("installing"):
                reason = "the install was interrupted"
            elif pending["starts"] >= _MAX_STARTS:
                reason = f"start {pending['starts']} without two minutes of normal running"
            else:
                return
            if self.roll_back(reason):
                _restart()
        except Exception:  # whatever is wrong here, the bot has to start
            logger.exception("Could not look after the last %s update", DEFAULT_PACKAGE)

    def on_import_error(self, error: Exception) -> None:
        """The bot cannot be imported: go back and start again if the last update is not confirmed."""
        if not self.pending:
            return
        logger.error(
            "The bot cannot be imported after an update:\n%s", redact("".join(traceback.format_exception(error)))
        )
        try:
            if self.roll_back(short_reason(f"{type(error).__name__}: {error}")):
                _restart()
        except Exception:
            logger.exception("Could not undo the last %s update", DEFAULT_PACKAGE)
        time.sleep(_FAILURE_PAUSE)
