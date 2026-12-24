"""Tests for the way back from a broken claude-agent-sdk update."""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from claude_tg import update_guard
from claude_tg.update_guard import UpdateGuard, install_packages, redact, short_reason
from test_updater import HangingChild

SRC = str(Path(update_guard.__file__).parents[1])
OLD = ["anyio==4.13.0", "claude-agent-sdk==0.2.204"]


@pytest.fixture
def world(monkeypatch):
    """What the guard does to the outside: installs, restarts, pauses."""
    w = SimpleNamespace(installed="0.2.205", installs=[], error="", restarts=0, pauses=[], now=1000.0)

    def install(packages, repair):
        w.installs.append((packages, repair))
        return w.error

    monkeypatch.setattr(update_guard, "install_packages", install)
    monkeypatch.setattr(update_guard, "get_installed_sdk_version", lambda: w.installed)
    monkeypatch.setattr(update_guard, "_restart", lambda: setattr(w, "restarts", w.restarts + 1))
    monkeypatch.setattr(update_guard, "time", SimpleNamespace(time=lambda: w.now, sleep=w.pauses.append))
    return w


@pytest.fixture
def guard(tmp_path):
    return UpdateGuard(tmp_path)


def _begin(guard):
    guard.begin("0.2.204", "0.2.205", OLD)
    guard.installed()


class TestStart:
    def test_nothing_to_do_without_an_update(self, guard, world, tmp_path):
        guard.on_start()
        guard.on_import_error(ImportError("a bug in the bot"))
        assert (world.installs, world.restarts, world.pauses) == ([], 0, [])
        assert not (tmp_path / "data").exists()

    def test_nothing_to_do_after_the_confirmation(self, guard, world):
        _begin(guard)
        guard.on_start()
        guard.confirm()
        for _ in range(5):
            guard.on_start()
        guard.on_import_error(ImportError("later"))
        assert (world.installs, world.restarts, world.pauses) == ([], 0, [])

    def test_two_starts_are_normal_the_third_goes_back(self, guard, world):
        _begin(guard)
        guard.on_start()
        guard.on_start()
        assert guard.pending["starts"] == 2
        assert (world.installs, world.restarts) == ([], 0)

        guard.on_start()
        assert (world.installs, world.restarts) == ([(OLD, True)], 1)
        assert guard.pending is None
        assert guard.is_skipped("0.2.205")
        assert guard.notices == ["↩️ claude-agent-sdk 0.2.205 did not start, went back to 0.2.204"]

        guard.on_start()  # on the old version again
        assert (len(world.installs), world.restarts) == (1, 1)

    def test_import_error_goes_back_at_once(self, guard, world):
        _begin(guard)
        guard.on_start()
        guard.on_import_error(ImportError("cannot import name 'StreamEvent'"))
        assert (world.installs, world.restarts, world.pauses[:-1]) == ([(OLD, True)], 1, [])
        assert guard.pending is None and guard.is_skipped("0.2.205")

    @pytest.mark.parametrize("installed", ["", "0.2.204", "0.2.205"])
    def test_interrupted_install_goes_back_at_the_next_start(self, guard, world, installed):
        """The import may work and only the bundled CLI may be missing, so nothing else would tell."""
        guard.begin("0.2.204", "0.2.205", OLD)
        world.installed = installed
        guard.on_start()
        assert (world.installs, world.restarts) == ([(OLD, True)], 1)
        # The release is not to blame
        assert guard.pending is None and not guard.is_skipped("0.2.205") and guard.notices == []

    def test_half_installed_version_is_never_confirmed(self, guard, world):
        guard.begin("0.2.204", "0.2.205", OLD)
        world.error = "uv not found"
        guard.on_start()  # returns, so the bot starts
        guard.confirm()
        assert guard.pending and world.restarts == 0

    def test_deployment_with_another_version_ends_the_trial(self, guard, world):
        _begin(guard)
        world.installed = "0.2.206"
        guard.on_start()
        guard.on_import_error(ImportError("a bug in the new bot"))
        assert guard.pending is None
        assert (world.installs, world.restarts, world.pauses) == ([], 0, [])


class TestFailedRollback:
    def test_import_error_pauses_and_retries_later_and_later(self, guard, world, caplog):
        _begin(guard)
        world.error = "network unreachable"
        attempts = []
        for _ in range(400):  # systemd starts the bot again after each pause
            guard.on_start()
            guard.on_import_error(ImportError("broken"))
            if len(world.installs) > len(attempts):
                attempts.append(world.now)
            assert guard.pending and not world.restarts
            world.now += world.pauses[-1] + 5
        assert set(world.pauses) == {60.0}
        gaps = [round(b - a) for a, b in zip(attempts, attempts[1:])]
        assert gaps[:3] == [65, 130, 260] and max(gaps) <= 3600 + 65 and gaps[-1] >= 3600
        assert "ROLLBACK FAILED" in caplog.text and "network unreachable" in caplog.text

        world.error = ""
        world.now += 3600
        guard.on_import_error(ImportError("broken"))
        assert world.restarts == 1 and guard.pending is None

    def test_third_start_continues_on_the_new_version(self, guard, world):
        _begin(guard)
        world.error = "uv not found"
        for _ in range(4):
            guard.on_start()  # returns, so the bot starts
        assert len(world.installs) == 1 and world.restarts == 0 and world.pauses == []
        guard.confirm()
        assert guard.pending is None

    def test_clock_set_back_does_not_block_the_rollback(self, guard, world):
        _begin(guard)
        world.error = "failed"
        guard.on_import_error(ImportError("broken"))
        world.error, world.now = "", world.now - 1e6
        guard.on_import_error(ImportError("broken"))
        assert guard.pending is None


class TestDamagedState:
    @pytest.mark.parametrize("content", [
        b"", b"{", b"\xff\xfe\x00", b"null", b"[]", b"5", b'{"pending": 5}', b'{"pending": {"old": "1"}}',
        b'{"pending": {"old": "0.2.204", "new": "0.2.205", "packages": "all"}}',
        b'{"pending": [], "skipped": [], "notices": {}}',
    ])
    def test_bot_starts_with_a_damaged_file(self, guard, world, tmp_path, content):
        (tmp_path / "data").mkdir()
        (tmp_path / "data" / "sdk_update.json").write_bytes(content)
        guard.on_start()
        guard.on_import_error(ImportError("a bug in the bot"))
        assert (world.installs, world.restarts, world.pauses) == ([], 0, [])
        assert not guard.is_skipped("0.2.205") and guard.notices == []
        _begin(guard)  # and the file is usable again
        assert guard.pending["packages"] == OLD

    def test_bot_starts_with_wrong_values(self, guard, world):
        guard._save({"pending": {"old": "0.2.204", "new": "0.2.205", "packages": OLD, "starts": "x"}})
        guard.on_start()
        guard.on_import_error(ImportError("broken"))
        assert world.installs == [(OLD, True)]

    def test_bot_starts_when_the_state_cannot_be_read_or_written(self, guard, world, tmp_path, monkeypatch):
        _begin(guard)

        def full_disk(state):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(guard, "_save", full_disk)
        for _ in range(4):
            guard.on_start()
        assert world.installs == []
        guard.on_import_error(ImportError("broken"))  # goes back, but cannot note it
        assert len(world.installs) == 1 and world.pauses == [60.0]

        (tmp_path / "data" / "sdk_update.json").unlink()
        (tmp_path / "data" / "sdk_update.json").mkdir()
        guard.on_start()

    def test_state_survives_a_crash_while_writing(self, guard, monkeypatch):
        _begin(guard)
        monkeypatch.setattr(update_guard.os, "fsync", lambda fd: (_ for _ in ()).throw(OSError("crash")))
        with pytest.raises(OSError):
            guard.skip("0.2.204", "0.2.206", "broken")
        assert guard.pending["packages"] == OLD


class TestInstall:
    def _run(self, monkeypatch, *results):
        calls, results = [], list(results)

        def run(cmd):
            calls.append(cmd)
            result = results.pop(0)
            if isinstance(result, Exception):
                raise result
            return result

        monkeypatch.setattr(update_guard, "_run_uv", run)
        monkeypatch.setattr(update_guard, "find_uv_binary", lambda: "/usr/bin/uv")
        return calls

    def test_uses_the_cache_first_and_changes_nothing_else(self, monkeypatch):
        calls = self._run(monkeypatch, (0, ""))
        assert install_packages(OLD) == ""
        [cmd] = calls
        assert cmd[:3] == ["/usr/bin/uv", "pip", "install"]
        assert cmd[cmd.index("--python") + 1] == sys.executable
        assert "--no-deps" in cmd and "--offline" in cmd and "--reinstall" not in cmd
        assert cmd[-2:] == OLD

    def test_falls_back_to_the_network(self, monkeypatch):
        calls = self._run(monkeypatch, (1, "not in the cache"), (0, ""))
        assert install_packages(OLD, repair=True) == ""
        assert ["--offline" in cmd for cmd in calls] == [True, False]
        assert all("--reinstall" in cmd for cmd in calls)

    @pytest.mark.parametrize("problem, text", [
        ((2, "error: bad token sk-very-secret"), "uv pip install failed (rc=2): error: bad token $SOME_API_KEY"),
        (subprocess.TimeoutExpired("uv", 600), "uv pip install timed out (600s)"),
        (OSError(8, "Exec format error"), "[Errno 8] Exec format error"),
    ])
    def test_reports_the_failure(self, monkeypatch, problem, text):
        monkeypatch.setenv("SOME_API_KEY", "sk-very-secret")
        self._run(monkeypatch, problem, problem)
        assert install_packages(OLD) == text

    def test_uv_that_hangs_is_stopped_with_its_children(self, tmp_path, monkeypatch):
        child = HangingChild(tmp_path)
        communicate = subprocess.Popen.communicate

        def time_is_up(proc, timeout):
            child.wait_for_start()
            return communicate(proc, timeout=0)

        monkeypatch.setattr(subprocess.Popen, "communicate", time_is_up)
        with pytest.raises(subprocess.TimeoutExpired):
            update_guard._run_uv(child.command)
        child.assert_stopped()

    def test_without_uv(self, monkeypatch):
        monkeypatch.setattr(update_guard, "find_uv_binary", lambda: None)
        assert "uv not found" in install_packages(OLD)


def test_redaction(monkeypatch):
    monkeypatch.setenv("GATEWAY_TOKEN", "tok-1234567890")
    monkeypatch.setenv("EXTRA_HEADERS", "x-key: abcdefghij, x-id: 'klmnopqrst'")
    monkeypatch.setenv("PLAIN", "/srv/some/where")
    monkeypatch.setenv("SHORT_KEY", "x")
    text = "tok-1234567890 abcdefghij klmnopqrst\n /srv/some/where/x https://u:p@host/x"
    assert redact(text) == "$GATEWAY_TOKEN $EXTRA_HEADERS $EXTRA_HEADERS\n $PLAIN/x https://***@host/x"
    assert short_reason("tok-1234567890\n\n  and more", limit=20) == "$GATEWAY_TOKEN and …"


def _python(*args: str, **env: str) -> subprocess.CompletedProcess:
    env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": SRC, "PYTHONDONTWRITEBYTECODE": "1", **env}
    return subprocess.run([sys.executable, *args], env=env, capture_output=True, text=True, timeout=60)


def test_guard_runs_without_any_installed_package():
    """-S hides site-packages: nothing on the way to the guard may need the SDK or its dependencies."""
    proc = _python("-S", "-c", "import claude_tg.__main__, claude_tg.config, claude_tg.update_guard")
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("problem", ["broken release", "interrupted install"])
def test_entry_point_goes_back_by_itself(tmp_path, problem):
    """The bot's own command, a broken SDK in front of the real one, and a uv that removes it."""
    work, broken = tmp_path / "work", tmp_path / "broken"
    package = broken / "claude_agent_sdk"
    package.mkdir(parents=True)
    work.mkdir()
    (package / "__init__.py").write_text("raise ImportError('this release is broken')")
    (broken / "sitecustomize.py").write_text(
        "import telegram.ext\n"
        "telegram.ext.Application.run_polling = lambda self, **kwargs: print('polling')\n"
    )
    uv = tmp_path / "bin" / "uv"
    uv.parent.mkdir()
    uv.write_text(f"#!/bin/sh\necho \"$@\" >> {tmp_path}/uv.log\nrm -r {package}\n")
    uv.chmod(0o755)
    guard = UpdateGuard(work)
    guard.begin("0.2.1", update_guard.get_installed_sdk_version(), ["anyio==4.13.0", "claude-agent-sdk==0.2.1"])
    if problem == "broken release":
        guard.installed()

    proc = _python(
        "-m", "claude_tg", "--work-dir", str(work),
        PATH=f"{uv.parent}:/usr/bin:/bin", PYTHONPATH=f"{broken}{os.pathsep}{SRC}", HOME=str(tmp_path / "home"),
        TELEGRAM_BOT_TOKEN="123:abc", TELEGRAM_CHAT_ID="42", CLAUDE_TG_CLAUDE_UPDATE_INTERVAL="0",
    )
    assert (proc.returncode, proc.stdout) == (0, "polling\n"), proc.stderr
    # After an interrupted install the bot is not even imported
    assert ("this release is broken" in proc.stderr) == (problem == "broken release")
    [command] = (tmp_path / "uv.log").read_text().splitlines()
    assert command.startswith("pip install") and command.endswith("anyio==4.13.0 claude-agent-sdk==0.2.1")
    assert guard.pending is None and len(guard.notices) == (problem == "broken release")
    assert json.loads((work / ".mcp.json").read_text())  # the start went on as usual
