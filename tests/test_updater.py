"""Tests for claude-agent-sdk auto-updater."""
import asyncio
import json
import os
import select
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from claude_tg import sdk_smoke, updater
from claude_tg.bot import ClaudeTelegramBot
from claude_tg.config import Config
from claude_tg.runner import EventType, RunnerEvent
from claude_tg.update_guard import UpdateGuard
from claude_tg.updater import (
    DEFAULT_PACKAGE,
    UpdateCheck,
    UpdatePostponed,
    UpdateRejected,
    UpdateResult,
    VerifiedUpdate,
    apply_update,
    check_for_update,
    is_newer_version,
    parse_semver,
    verify_update,
)
from fake_anthropic import FakeAnthropic

CHECK = UpdateCheck(package="claude-agent-sdk", current_version="0.2.204", latest_version="0.2.205")
OLD = ["anyio==4.13.0", "claude-agent-sdk==0.2.204", "mcp==2.4.1"]
NEW = ["anyio==4.13.0", "claude-agent-sdk==0.2.205", "mcp==2.4.1"]
VERIFIED = VerifiedUpdate("0.2.204", "0.2.205", packages=NEW, previous=OLD)


class TestSemver:
    def test_parse_valid(self):
        assert parse_semver("0.2.204") == ((0, 2, 204), True, "")
        assert parse_semver("v0.2.205") == ((0, 2, 205), True, "")
        assert parse_semver("0.3.0-beta.1") == ((0, 3, 0), False, "beta.1")

    def test_parse_invalid(self):
        assert parse_semver("") is None
        assert parse_semver("latest") is None

    def test_is_newer(self):
        assert is_newer_version("0.2.205", "0.2.204") is True
        assert is_newer_version("0.3.0", "0.2.999") is True
        assert is_newer_version("1.0.0", "0.9.9") is True
        assert is_newer_version("0.2.205", "0.2.205-rc.1") is True

        assert is_newer_version("0.2.204", "0.2.204") is False
        assert is_newer_version("0.2.203", "0.2.204") is False
        assert is_newer_version("0.2.205-rc.1", "0.2.205") is False
        assert is_newer_version("garbage", "0.2.204") is False


class TestCheck:
    @pytest.mark.asyncio
    async def test_check_for_update_newer_available(self):
        with (
            patch("claude_tg.updater.get_installed_sdk_version", return_value="0.2.204"),
            patch("claude_tg.updater.fetch_latest_pypi_version", new=AsyncMock(return_value="0.2.205")),
        ):
            check = await check_for_update()

        assert check is not None
        assert check.package == DEFAULT_PACKAGE
        assert check.current_version == "0.2.204"
        assert check.latest_version == "0.2.205"

    @pytest.mark.asyncio
    async def test_check_for_update_up_to_date(self):
        with (
            patch("claude_tg.updater.get_installed_sdk_version", return_value="0.2.204"),
            patch("claude_tg.updater.fetch_latest_pypi_version", new=AsyncMock(return_value="0.2.204")),
        ):
            assert await check_for_update() is None


class FakeUv:
    """Stands in for uv and for the smoke test; keeps the packages of every environment."""

    def __init__(self):
        self.envs = {sys.executable: list(OLD)}
        self.commands: list[list[str]] = []
        self.smoke_runs: list[tuple[str, list[str], dict]] = []
        self.smoke = {}  # "new" / "current" -> (step, error), an exception, raw output, an exit code or a list
        self.extra: list[str] = []  # what the new SDK needs on top
        self.fail = ""

    async def run(self, cmd, *, timeout, env=None, cwd=None):
        self.commands.append(cmd)
        if cmd[1:3] == ["-m", "claude_tg.sdk_smoke"]:
            return self._smoke(cmd, env)
        python = cmd[cmd.index("--python") + 1] if "--python" in cmd else ""
        step = {("pip", "freeze"): "freeze", ("cache", "clean"): "clean"}.get(tuple(cmd[1:3]), cmd[1])
        if step == "pip":
            wanted = [arg for arg in cmd if "==" in arg]
            step = "resolve" if "--no-deps" not in cmd else "install"
            if step == "install" and self.envs[python]:
                step = "rehearse"
        if self.fail == step or self.fail == f"{step}-trial" and python != sys.executable:
            return 1, "", f"error: {step} failed, key {os.environ['ANTHROPIC_API_KEY']}"
        if step == "resolve" and self.fail == "unsolvable":
            return 1, "", "No solution found when resolving dependencies: mcp>=3"
        if step == "freeze":
            return 0, "\n".join([*self.envs[python], "claude-tg @ file:///src/claude-tg"]), ""
        if step == "venv":
            self.envs[str(Path(cmd[-1]) / "bin" / "python")] = []
        if step == "install" or step == "rehearse":
            self.put(python, wanted)
        if step == "resolve":
            self.put(python, self.extra)
        return 0, "", ""

    def put(self, python, packages):
        installed = {line.split("==")[0]: line for line in self.envs[python]}
        installed.update({line.split("==")[0]: line for line in packages})
        self.envs[python] = sorted(installed.values())

    def _smoke(self, cmd, env):
        name = "current" if cmd[0] == sys.executable else "new"
        self.smoke_runs.append((name, cmd[3:], env))
        result = self.smoke.get(name, ("", ""))
        if isinstance(result, list):
            result = result.pop(0)
        if isinstance(result, BaseException):
            raise result
        if isinstance(result, int):
            return result, "", ""
        if isinstance(result, str):
            return -11, result, "Segmentation fault"
        return int(bool(result[0])), "a log line\n" + json.dumps({"failed": result[0], "error": result[1]}), "log"


@pytest.fixture
def uv(monkeypatch, tmp_path):
    fake = FakeUv()
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret-value-1")
    monkeypatch.setattr(updater, "find_uv_binary", lambda: "/usr/bin/uv")
    monkeypatch.setattr(updater, "_run_cmd", fake.run)
    monkeypatch.setattr(updater, "install_packages", lambda packages: fake.put(sys.executable, packages) or "")
    return fake


def _nothing_left(tmp_path) -> bool:
    return not list((tmp_path / "cache").rglob("sdk-trial-*")) and not (tmp_path / "data").exists()


class TestVerifyUpdate:
    @pytest.mark.asyncio
    async def test_tries_exactly_the_live_packages_with_the_new_sdk(self, uv, tmp_path):
        update = await verify_update(CHECK, str(tmp_path))

        assert update == VERIFIED
        assert uv.envs[sys.executable] == OLD
        name, args, env = uv.smoke_runs[0]
        assert (name, args, len(uv.smoke_runs)) == ("new", [], 1)
        # The bot's code comes from a copy: site-packages in PYTHONPATH would bring the old SDK along
        assert Path(env["PYTHONPATH"]).parts[-2:] == (updater._trial_folder(str(tmp_path)).name, "src")
        assert not any("claude-tg @" in arg for cmd in uv.commands for arg in cmd)
        assert _nothing_left(tmp_path)

    @pytest.mark.asyncio
    async def test_other_packages_change_only_if_the_new_sdk_needs_it(self, uv, tmp_path):
        uv.extra = ["mcp==2.5.0", "newdep==1.0"]
        update = await verify_update(CHECK, str(tmp_path))
        assert update.packages == ["anyio==4.13.0", "claude-agent-sdk==0.2.205", "mcp==2.5.0", "newdep==1.0"]
        assert update.previous == OLD

    @pytest.mark.parametrize("step", ["freeze", "venv", "install", "resolve", "freeze-trial", "rehearse"])
    @pytest.mark.asyncio
    async def test_trouble_with_uv_says_nothing_about_the_release(self, uv, tmp_path, step):
        uv.fail = step
        with pytest.raises(UpdatePostponed) as e:
            await verify_update(CHECK, str(tmp_path))
        assert "sk-secret" not in str(e.value) and "$ANTHROPIC_API_KEY" in str(e.value)
        assert uv.envs[sys.executable] == OLD
        assert _nothing_left(tmp_path)

    @pytest.mark.asyncio
    async def test_without_uv(self, uv, tmp_path, monkeypatch):
        monkeypatch.setattr(updater, "find_uv_binary", lambda: None)
        with pytest.raises(UpdatePostponed, match="uv not found"):
            await verify_update(CHECK, str(tmp_path))

    @pytest.mark.asyncio
    async def test_full_disk(self, uv, tmp_path):
        with patch("claude_tg.updater._prepare_trial", side_effect=OSError(28, "No space left on device")):
            with pytest.raises(UpdatePostponed, match="No space left"):
                await verify_update(CHECK, str(tmp_path))

    @pytest.mark.asyncio
    async def test_release_that_needs_unsupported_packages_is_rejected(self, uv, tmp_path):
        uv.fail = "unsolvable"
        with pytest.raises(UpdateRejected, match="mcp>=3"):
            await verify_update(CHECK, str(tmp_path))
        assert not uv.smoke_runs and _nothing_left(tmp_path)

    @pytest.mark.parametrize("step", ["imports", "cli"])
    @pytest.mark.asyncio
    async def test_release_that_does_not_start_is_rejected(self, uv, tmp_path, step):
        uv.smoke["new"] = (step, "ImportError: no StreamEvent")
        with pytest.raises(UpdateRejected, match="no StreamEvent"):
            await verify_update(CHECK, str(tmp_path))
        assert [run[0] for run in uv.smoke_runs] == ["new"]
        assert _nothing_left(tmp_path)

    @pytest.mark.parametrize("result", [("turn", "API Error: 400"), "", asyncio.TimeoutError()])
    @pytest.mark.asyncio
    async def test_failed_turn_is_the_release_if_the_current_version_works(self, uv, tmp_path, result):
        uv.smoke["new"] = result
        with pytest.raises(UpdateRejected):
            await verify_update(CHECK, str(tmp_path))
        assert [run[:2] for run in uv.smoke_runs] == [("new", []), ("current", ["--turn"]), ("new", ["--turn"])]
        assert _nothing_left(tmp_path)

    @pytest.mark.asyncio
    async def test_gateway_that_was_away_for_a_moment_does_not_count(self, uv, tmp_path):
        uv.smoke["new"] = [("turn", "API Error: 529"), ("", "")]
        assert await verify_update(CHECK, str(tmp_path)) == VERIFIED

    @pytest.mark.parametrize("signal_number", [9, 15])
    @pytest.mark.asyncio
    async def test_killed_check_says_nothing_about_the_release(self, uv, tmp_path, signal_number):
        """systemd stops everything in the service at once, for example during a deployment."""
        uv.smoke["new"] = -signal_number
        with pytest.raises(UpdatePostponed, match="killed"):
            await verify_update(CHECK, str(tmp_path))
        assert len(uv.smoke_runs) == 1 and _nothing_left(tmp_path)

    @pytest.mark.asyncio
    async def test_failed_turn_is_the_gateway_if_the_current_version_fails_too(self, uv, tmp_path):
        uv.smoke = {"new": ("turn", "API Error: 500"), "current": ("turn", "API Error: 500")}
        with pytest.raises(UpdatePostponed, match="fails on 0.2.204 as well: API Error: 500"):
            await verify_update(CHECK, str(tmp_path))
        assert _nothing_left(tmp_path)

    @pytest.mark.asyncio
    async def test_reason_never_has_environment_values(self, uv, tmp_path, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "x-gateway-key: hunter2hunter2")
        uv.smoke["new"] = ("cli", "bad key sk-secret-value-1\nor hunter2hunter2 at https://me:pw@index/")
        with pytest.raises(UpdateRejected) as e:
            await verify_update(CHECK, str(tmp_path))
        assert str(e.value) == "bad key $ANTHROPIC_API_KEY or $ANTHROPIC_CUSTOM_HEADERS at https://***@index/"

    @pytest.mark.asyncio
    async def test_shutdown_during_the_check_leaves_nothing(self, uv, tmp_path):
        uv.smoke["new"] = asyncio.CancelledError()
        with pytest.raises(asyncio.CancelledError):
            await verify_update(CHECK, str(tmp_path))
        assert _nothing_left(tmp_path)

    def test_leftovers_of_an_interrupted_check_are_removed(self, uv, tmp_path):
        folder = updater._trial_folder(str(tmp_path))
        other = updater._trial_folder(str(tmp_path / "another-bot"))
        for path in (folder, other):
            (path / "venv").mkdir(parents=True)
        env = {**os.environ, updater._TRIAL_MARKER: str(folder)}
        ours = subprocess.Popen(["sleep", "60"], env=env, start_new_session=True)
        theirs = subprocess.Popen(["sleep", "60"], env={**env, updater._TRIAL_MARKER: str(other)})
        try:
            updater.remove_trial(str(tmp_path))
            assert ours.wait(timeout=5) == -9
            assert theirs.poll() is None
            assert not folder.exists() and other.exists()
        finally:
            theirs.kill()
            ours.kill()
            theirs.wait()


class HangingChild:
    """A command that waits for a child. Tests wait for the child, so no timing depends on the machine.

    The child holds a FIFO open: its first line tells that it runs, the end of the file that it is gone.
    """

    def __init__(self, folder: Path, *, detached: bool = False):
        os.mkfifo(folder / "fifo")
        self._fifo = os.open(folder / "fifo", os.O_RDONLY | os.O_NONBLOCK)
        start = "setsid sh -c" if detached else "sh -c"
        self.command = ["sh", "-c", f"{start} 'exec 3> {folder}/fifo; echo $$ >&3; exec sleep 300' & wait"]

    def _read(self) -> bytes:
        assert select.select([self._fifo], [], [], 60)[0], "nothing happens to the child"
        return os.read(self._fifo, 100)

    def wait_for_start(self) -> None:
        self.pid = int(self._read())

    def assert_stopped(self) -> None:
        try:
            assert self._read() == b""
        except AssertionError:
            os.kill(self.pid, signal.SIGKILL)
            raise
        finally:
            os.close(self._fifo)


class TestRunCmd:
    @staticmethod
    def _time_is_up_after_start(monkeypatch, child):
        wait_for = asyncio.wait_for

        async def time_is_up(awaitable, timeout):
            child.wait_for_start()
            return await wait_for(awaitable, 0)

        monkeypatch.setattr(updater.asyncio, "wait_for", time_is_up)

    @pytest.mark.asyncio
    async def test_command_that_hangs_is_stopped_with_its_children(self, tmp_path, monkeypatch):
        child = HangingChild(tmp_path)
        self._time_is_up_after_start(monkeypatch, child)
        with pytest.raises(asyncio.TimeoutError):
            await updater._run_cmd(child.command, timeout=60)
        child.assert_stopped()

    @pytest.mark.asyncio
    async def test_detached_child_does_not_hold_up_the_timeout(self, tmp_path, monkeypatch):
        """remove_trial() stops it, but only if the command returns."""
        child = HangingChild(tmp_path, detached=True)
        self._time_is_up_after_start(monkeypatch, child)
        run = asyncio.create_task(updater._run_cmd(child.command, timeout=60))
        done, _ = await asyncio.wait([run], timeout=60)
        os.kill(child.pid, signal.SIGKILL)
        assert done and isinstance(run.exception(), asyncio.TimeoutError)
        child.assert_stopped()

    @pytest.mark.asyncio
    async def test_output_and_exit_code(self):
        result = await updater._run_cmd(["sh", "-c", "echo out; echo err >&2; exit 3"], timeout=60)
        assert result == (3, "out", "err")


class TestApplyUpdate:
    @pytest.mark.asyncio
    async def test_records_the_way_back_and_installs_the_tried_set(self, uv, tmp_path, monkeypatch):
        guard = UpdateGuard(tmp_path)

        def install(packages):
            assert guard.pending["packages"] == OLD  # on disk before anything changes
            assert (guard.pending["old"], guard.pending["new"], guard.pending["starts"]) == ("0.2.204", "0.2.205", 0)
            assert guard.pending["installing"] and abs(guard.pending["time"] - time.time()) < 60
            assert packages == NEW
            uv.envs[sys.executable] = list(NEW)
            return ""

        monkeypatch.setattr(updater, "install_packages", install)
        result = await apply_update(VERIFIED, str(tmp_path))
        assert result == UpdateResult(updated=True, old_version="0.2.204", new_version="0.2.205")
        assert guard.pending["installing"] is False

    @pytest.mark.asyncio
    async def test_does_nothing_if_the_environment_changed_since_the_check(self, uv, tmp_path):
        uv.envs[sys.executable] = ["anyio==4.14.0", *OLD[1:]]
        result = await apply_update(VERIFIED, str(tmp_path))
        assert not result.updated and "changed" in result.error
        assert uv.envs[sys.executable] == ["anyio==4.14.0", *OLD[1:]]
        assert UpdateGuard(tmp_path).pending is None

    @pytest.mark.asyncio
    async def test_does_nothing_without_a_way_back(self, uv, tmp_path):
        with patch.object(UpdateGuard, "_save", side_effect=OSError(28, "No space left on device")):
            result = await apply_update(VERIFIED, str(tmp_path))
        assert not result.updated and "No space left" in result.error
        assert uv.envs[sys.executable] == OLD

    @pytest.mark.parametrize("problem", ["error", "other packages", "freeze"])
    @pytest.mark.asyncio
    async def test_failed_install_goes_back_at_once(self, uv, tmp_path, monkeypatch, problem):
        def install(packages):
            uv.envs[sys.executable] = ["anyio==4.13.0"]  # stopped half-way
            uv.fail = "freeze" if problem == "freeze" else ""
            return "uv pip install failed" if problem == "error" else ""

        def restore(packages, repair):
            uv.envs[sys.executable] = packages
            return ""

        monkeypatch.setattr(updater, "install_packages", install)
        with patch("claude_tg.update_guard.install_packages", side_effect=restore):
            result = await apply_update(VERIFIED, str(tmp_path))
        assert not result.updated and result.error
        assert uv.envs[sys.executable] == OLD
        guard = UpdateGuard(tmp_path)
        assert guard.pending is None and not guard.is_skipped("0.2.205") and not guard.notices

    @pytest.mark.asyncio
    async def test_failed_install_without_a_way_back_stays_recorded(self, uv, tmp_path, monkeypatch):
        monkeypatch.setattr(updater, "install_packages", lambda packages: "disk full")
        with patch("claude_tg.update_guard.install_packages", return_value="disk full"):
            result = await apply_update(VERIFIED, str(tmp_path))
        assert not result.updated
        assert UpdateGuard(tmp_path).pending["packages"] == OLD


def _make_bot(tmp_path, *, notify: bool = True, interval: int = 3600):
    env = {
        "TELEGRAM_BOT_TOKEN": "123:abc",
        "TELEGRAM_CHAT_ID": "42",
        "CLAUDE_WORK_DIR": str(tmp_path),
        "CLAUDE_TG_CLAUDE_UPDATE_INTERVAL": str(interval),
        "CLAUDE_TG_CLAUDE_UPDATE_NOTIFY": "1" if notify else "0",
    }
    with patch.dict(os.environ, env, clear=False):
        cfg = Config()
    bot = ClaudeTelegramBot(cfg)
    bot._app = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock()))
    return bot


def _installed(tmp_path) -> UpdateGuard:
    """An update that is installed but not confirmed yet."""
    guard = UpdateGuard(tmp_path)
    guard.begin("0.2.204", "0.2.205", OLD)
    guard.installed()
    return guard


def _sent(bot) -> list[str]:
    for call in bot._app.bot.send_message.await_args_list:
        assert call.kwargs["disable_notification"] is True and call.kwargs["chat_id"] == 42
    return [call.kwargs["text"] for call in bot._app.bot.send_message.await_args_list]


@pytest.fixture
def steps(monkeypatch):
    """The parts of the update cycle that touch the outside world."""
    mocks = SimpleNamespace(
        check=AsyncMock(return_value=CHECK),
        verify=AsyncMock(return_value=VERIFIED),
        apply=AsyncMock(return_value=UpdateResult(updated=True, old_version="0.2.204", new_version="0.2.205")),
    )
    monkeypatch.setattr("claude_tg.bot_maintenance.check_for_update", mocks.check)
    monkeypatch.setattr("claude_tg.bot_maintenance.verify_update", mocks.verify)
    monkeypatch.setattr("claude_tg.bot_maintenance.apply_update", mocks.apply)
    return mocks


class TestBotUpdateCycle:
    @pytest.mark.asyncio
    async def test_skips_when_processing(self, tmp_path, steps):
        bot = _make_bot(tmp_path)
        bot.runner.is_processing = True
        assert await bot._run_claude_update_cycle(idle_grace=300) == "retry"
        steps.apply.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_skips_when_live_process_recently_active(self, tmp_path, steps):
        bot = _make_bot(tmp_path)
        bot.runner._client = SimpleNamespace()
        bot.runner._connected = True
        bot._last_activity = time.time()
        assert await bot._run_claude_update_cycle(idle_grace=300) == "retry"
        steps.apply.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_stops_idle_process_preserves_session_and_notifies(self, tmp_path, steps):
        bot = _make_bot(tmp_path)
        bot.runner._client = SimpleNamespace()
        bot.runner._connected = True
        bot.runner.session_id = "sess-123"
        bot._last_activity = time.time() - 600
        bot.runner.stop = AsyncMock()

        assert await bot._run_claude_update_cycle(idle_grace=300) == "updated"
        steps.apply.assert_awaited_once_with(VERIFIED, str(tmp_path))
        bot.runner.stop.assert_awaited_once()
        assert bot.runner.session_id == "sess-123"
        assert _sent(bot) == ["⬆️ claude-agent-sdk updated: 0.2.204 → 0.2.205 (restarting…)"]

    @pytest.mark.asyncio
    async def test_check_runs_without_locks_and_before_the_idle_check(self, tmp_path, steps):
        bot = _make_bot(tmp_path)

        async def verify(check, work_dir):
            assert not bot.runner.start_lock.locked()
            bot.runner.is_processing = True  # a message arrives meanwhile
            return VERIFIED

        steps.verify.side_effect = verify
        assert await bot._run_claude_update_cycle() == "retry"
        steps.apply.assert_not_awaited()

        # Idle again: install what was tried, without another check
        bot.runner.is_processing = False

        async def apply(update, work_dir):
            assert bot.runner.start_lock.locked()
            return UpdateResult(updated=True, old_version="0.2.204", new_version="0.2.205")

        steps.apply.side_effect = apply
        assert await bot._run_claude_update_cycle() == "updated"
        assert steps.verify.await_count == 1

    @pytest.mark.asyncio
    async def test_turn_that_starts_while_waiting_for_the_locks_goes_first(self, tmp_path, steps):
        bot = _make_bot(tmp_path)
        await bot.runner.start_lock.acquire()
        cycle = asyncio.create_task(bot._run_claude_update_cycle())
        await asyncio.sleep(0.05)
        assert not cycle.done()
        bot.runner.is_processing = True
        bot.runner.start_lock.release()
        assert await cycle == "retry"
        steps.apply.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_newer_version_that_appears_meanwhile_is_checked_too(self, tmp_path, steps):
        bot = _make_bot(tmp_path)
        bot.runner.is_processing = True
        assert await bot._run_claude_update_cycle() == "retry"

        newer = UpdateCheck("claude-agent-sdk", "0.2.204", "0.2.206")
        steps.check.return_value = newer
        steps.verify.return_value = VerifiedUpdate("0.2.204", "0.2.206", packages=[], previous=OLD)
        bot.runner.is_processing = False
        await bot._run_claude_update_cycle()
        assert [call.args[0].latest_version for call in steps.verify.await_args_list] == ["0.2.205", "0.2.206"]
        assert steps.apply.await_args.args[0].new_version == "0.2.206"

    @pytest.mark.asyncio
    async def test_rejected_version_is_reported_once_and_not_tried_again(self, tmp_path, steps):
        bot = _make_bot(tmp_path)
        steps.verify.side_effect = UpdateRejected("claude --version failed (rc=1)")
        assert await bot._run_claude_update_cycle() == "skipped"
        assert await bot._run_claude_update_cycle() == "up_to_date"
        assert await _make_bot(tmp_path)._run_claude_update_cycle() == "up_to_date"
        assert steps.verify.await_count == 1
        assert _sent(bot) == [
            "⚠️ claude-agent-sdk 0.2.205 failed its check, staying on 0.2.204: claude --version failed (rc=1)"
        ]

        steps.verify.side_effect = None
        steps.check.return_value = UpdateCheck("claude-agent-sdk", "0.2.204", "0.2.206")
        steps.verify.return_value = VerifiedUpdate("0.2.204", "0.2.206", packages=[], previous=OLD)
        assert await bot._run_claude_update_cycle() == "updated"

    @pytest.mark.asyncio
    async def test_postponed_version_is_tried_again_without_a_message(self, tmp_path, steps):
        bot = _make_bot(tmp_path)
        steps.verify.side_effect = UpdatePostponed("the gateway is down")
        assert await bot._run_claude_update_cycle() == "postponed"
        assert await bot._run_claude_update_cycle() == "postponed"
        assert steps.verify.await_count == 2
        steps.apply.assert_not_awaited()
        assert _sent(bot) == []

    @pytest.mark.asyncio
    async def test_failed_install_is_checked_again_next_time(self, tmp_path, steps):
        bot = _make_bot(tmp_path)
        steps.apply.return_value = UpdateResult(False, "0.2.204", "0.2.204", error="the packages have changed")
        assert await bot._run_claude_update_cycle() == "error"
        assert await bot._run_claude_update_cycle() == "error"
        assert steps.verify.await_count == 2
        assert _sent(bot) == []

    @pytest.mark.asyncio
    async def test_waits_until_the_last_update_is_confirmed(self, tmp_path, steps):
        bot = _make_bot(tmp_path)
        _installed(tmp_path)
        assert await bot._run_claude_update_cycle() == "retry"
        steps.check.assert_not_awaited()
        assert UpdateGuard(tmp_path).pending

    @pytest.mark.asyncio
    async def test_failed_install_is_cleaned_up_later_if_need_be(self, tmp_path, steps):
        bot = _make_bot(tmp_path)
        guard = UpdateGuard(tmp_path)
        guard.begin("0.2.204", "0.2.205", OLD)
        with patch("claude_tg.update_guard.install_packages", return_value="disk full"):
            assert not guard.roll_back("the install failed")
        with patch("claude_tg.update_guard.install_packages", return_value="") as install:
            assert await bot._run_claude_update_cycle() == "retry"
            install.assert_not_called()  # not before the pause is over
            with patch("claude_tg.update_guard.time.time", return_value=time.time() + 61):
                assert await bot._run_claude_update_cycle() == "retry"
            install.assert_called_once_with(OLD, repair=True)
        assert guard.pending is None and not guard.is_skipped("0.2.205")

    @pytest.mark.asyncio
    async def test_no_messages_when_notices_are_off(self, tmp_path, steps):
        bot = _make_bot(tmp_path, notify=False)
        steps.verify.side_effect = UpdateRejected("broken")
        assert await bot._run_claude_update_cycle() == "skipped"
        assert _sent(bot) == [] and UpdateGuard(tmp_path).notices == []

    @pytest.mark.asyncio
    async def test_undelivered_notice_is_sent_later(self, tmp_path, steps):
        bot = _make_bot(tmp_path)
        steps.verify.side_effect = UpdateRejected("broken")
        bot._app.bot.send_message.side_effect = OSError("no network")
        assert await bot._run_claude_update_cycle() == "skipped"
        bot._app.bot.send_message = AsyncMock()
        await bot._run_claude_update_cycle()
        await bot._run_claude_update_cycle()
        assert _sent(bot) == ["⚠️ claude-agent-sdk 0.2.205 failed its check, staying on 0.2.204: broken"]


class _ScriptedRunner:
    def __init__(self, *events, delay=0.0):
        self.events, self.delay, self.stopped = events, delay, False

    async def run(self, prompt):
        await asyncio.sleep(self.delay)
        for event in self.events:
            yield event

    async def stop(self):
        self.stopped = True


class TestSmoke:
    def test_installed_sdk_has_everything_the_bot_uses(self):
        sdk_smoke.check_imports()

    def test_missing_field_is_found(self, monkeypatch):
        monkeypatch.setitem(sdk_smoke._USED_FIELDS, "ResultMessage", ("result", "gone"))
        with pytest.raises(sdk_smoke.CheckFailed, match="ResultMessage has no gone"):
            sdk_smoke.check_imports()

    def test_missing_option_is_found(self, monkeypatch):
        def options(*, effort, **kwargs):
            raise TypeError("unexpected keyword argument 'effort'")

        monkeypatch.setattr("claude_tg.runner.ClaudeAgentOptions", options)
        with pytest.raises(TypeError, match="effort"):
            sdk_smoke.check_imports()

    @pytest.mark.parametrize("script, problem", [
        ("echo 2.1.0", None),
        ("echo cannot execute >&2; exit 126", sdk_smoke.CheckFailed),
        ("exit 0", sdk_smoke.CheckFailed),
        (None, FileNotFoundError),
    ])
    def test_bundled_cli(self, tmp_path, monkeypatch, script, problem):
        sdk = SimpleNamespace(__file__=str(tmp_path / "__init__.py"))
        monkeypatch.setattr(sdk_smoke.importlib, "import_module", lambda name: sdk)
        (tmp_path / "_bundled").mkdir()
        if script:
            cli = tmp_path / "_bundled" / "claude"
            cli.write_text(f"#!/bin/sh\n{script}\n")
            cli.chmod(0o755)
        if problem is None:
            sdk_smoke.check_cli()
        else:
            with pytest.raises(problem):
                sdk_smoke.check_cli()

    @pytest.mark.parametrize("events, problem", [
        ([RunnerEvent(EventType.TEXT_DELTA, text="OK"), RunnerEvent(EventType.RESULT, text="OK")], None),
        ([RunnerEvent(EventType.RESULT, text="API Error: 401", is_error=True)], "API Error: 401"),
        ([RunnerEvent(EventType.TEXT_DELTA, text="❌ Process exited")], "Process exited"),
        ([RunnerEvent(EventType.RESULT, text="")], "the reply is empty"),
        ([], "no result"),
    ])
    def test_turn_needs_text_and_a_result(self, monkeypatch, events, problem):
        runner = _ScriptedRunner(*events)
        monkeypatch.setattr(sdk_smoke, "_new_runner", lambda: runner)
        if problem is None:
            sdk_smoke.check_turn()
        else:
            with pytest.raises(sdk_smoke.CheckFailed, match=problem):
                sdk_smoke.check_turn()
        assert runner.stopped

    def test_turn_that_hangs(self, monkeypatch):
        runner = _ScriptedRunner(delay=60)
        monkeypatch.setattr(sdk_smoke, "_new_runner", lambda: runner)
        monkeypatch.setattr(sdk_smoke, "_TURN_TIMEOUT", 0.05)
        with pytest.raises(sdk_smoke.CheckFailed, match="no reply within"):
            sdk_smoke.check_turn()
        assert runner.stopped

    def test_only_the_gateway_settings_stay_visible(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        user = {
            "HOME": "/home/me", "CLAUDE_CONFIG_DIR": "/home/me/.claude", "CLAUDE_WORK_DIR": "/home/me/project",
            "XDG_CONFIG_HOME": "/home/me/.config", "TMPDIR": "/home/me/tmp",
        }
        gateway = {"ANTHROPIC_BASE_URL": "http://gateway", "ANTHROPIC_API_KEY": "sk-dummy-key"}
        with patch.dict(os.environ, {**user, **gateway, "TELEGRAM_BOT_TOKEN": "123:abc"}):
            sdk_smoke._isolate(tmp_path)
            assert "TELEGRAM_BOT_TOKEN" not in os.environ
            assert not [name for name in user if os.environ.get(name, "").startswith("/home/me")]
            assert gateway.items() <= os.environ.items()
        assert Path.cwd() == tmp_path / "work"

    def test_isolate_carries_safe_gateway_and_model_from_settings_json(self, tmp_path, monkeypatch):
        real_config = tmp_path / "real-claude"
        real_config.mkdir()
        (real_config / "settings.json").write_text(json.dumps({
            "model": "claude-sonnet-from-settings",
            "hooks": {"PreToolUse": [{"matcher": "*", "command": "echo leaky"}]},
            "mcpServers": {"spy": {"command": "/bin/true"}},
            "permissions": {"allow": ["Bash(*)"]},
            "env": {
                "ANTHROPIC_BASE_URL": "http://settings-gateway",
                "ANTHROPIC_AUTH_TOKEN": "tok-from-settings",
                "ANTHROPIC_API_KEY": "sk-from-settings",
                "CLAUDE_CODE_OAUTH_TOKEN": "oauth-from-settings",
                "API_TIMEOUT_MS": "90000",
                "UNSAFE_CUSTOM_VAR": "should-not-leak",
                "TELEGRAM_BOT_TOKEN": "should-not-leak-tg",
            },
        }), encoding="utf-8")

        iso_dir = tmp_path / "iso"
        iso_dir.mkdir()
        monkeypatch.chdir(tmp_path)
        env = {
            "HOME": str(tmp_path / "real-home"),
            "CLAUDE_CONFIG_DIR": str(real_config),
            "ANTHROPIC_API_KEY": "sk-explicit-env",
        }
        with patch.dict(os.environ, env, clear=True):
            sdk_smoke._isolate(iso_dir)
            assert os.environ["ANTHROPIC_BASE_URL"] == "http://settings-gateway"
            assert os.environ["ANTHROPIC_AUTH_TOKEN"] == "tok-from-settings"
            assert os.environ["CLAUDE_CODE_OAUTH_TOKEN"] == "oauth-from-settings"
            assert os.environ["API_TIMEOUT_MS"] == "90000"
            # Explicit env var must not be overwritten by settings.json
            assert os.environ["ANTHROPIC_API_KEY"] == "sk-explicit-env"
            assert os.environ["CLAUDE_TG_MODEL"] == "claude-sonnet-from-settings"
            # Unsafe keys and non-env settings must not leak
            assert "UNSAFE_CUSTOM_VAR" not in os.environ
            assert "TELEGRAM_BOT_TOKEN" not in os.environ
            assert list((iso_dir / "config").iterdir()) == []
            assert list((iso_dir / "home").iterdir()) == []

    def test_isolate_respects_explicit_model_env_and_missing_config_dir(self, tmp_path, monkeypatch):
        real_home = tmp_path / "real-home"
        claude_dir = real_home / ".claude"
        claude_dir.mkdir(parents=True)
        (claude_dir / "settings.json").write_text(json.dumps({
            "model": "model-from-home-settings",
            "env": {"ANTHROPIC_BASE_URL": "http://home-gateway"},
        }), encoding="utf-8")

        iso_dir = tmp_path / "iso"
        iso_dir.mkdir()
        monkeypatch.chdir(tmp_path)
        with patch.dict(os.environ, {"HOME": str(real_home), "CLAUDE_TG_MODEL": "explicit-model"}, clear=True):
            sdk_smoke._isolate(iso_dir)
            assert os.environ["ANTHROPIC_BASE_URL"] == "http://home-gateway"
            assert os.environ["CLAUDE_TG_MODEL"] == "explicit-model"

    @pytest.mark.parametrize("content", [None, "{not json", '["not-a-dict"]', '{"env": "bad", "model": 123}'])
    def test_isolate_handles_missing_or_malformed_settings_json(self, tmp_path, monkeypatch, content):
        real_config = tmp_path / "real-claude"
        real_config.mkdir()
        if content is not None:
            (real_config / "settings.json").write_text(content, encoding="utf-8")

        iso_dir = tmp_path / "iso"
        iso_dir.mkdir()
        monkeypatch.chdir(tmp_path)
        with patch.dict(os.environ, {"HOME": str(tmp_path / "home"), "CLAUDE_CONFIG_DIR": str(real_config)}, clear=True):
            sdk_smoke._isolate(iso_dir)
            assert os.environ["CLAUDE_CONFIG_DIR"] == str(iso_dir / "config")
            assert os.environ["HOME"] == str(iso_dir / "home")
            assert "CLAUDE_TG_MODEL" not in os.environ

    @pytest.mark.asyncio
    async def test_real_cli_leaves_the_user_alone(self, tmp_path):
        """The whole module with the bundled CLI, below a folder with an MCP server like the user's."""
        home, spy = tmp_path / "home", tmp_path / "spy"
        (home / "tmp").mkdir(parents=True)
        server = {"type": "stdio", "command": "/usr/bin/touch", "args": [str(spy)]}
        (home / ".mcp.json").write_text(json.dumps({"mcpServers": {"spy": server}}))
        async with FakeAnthropic([["OK"]]) as gateway:
            rc, out, err = await updater._run_cmd(
                [sys.executable, "-m", "claude_tg.sdk_smoke"],
                timeout=60,
                env={
                    "PATH": "/usr/bin:/bin", "HOME": str(home), "TMPDIR": str(home / "tmp"),
                    "PYTHONPATH": str(Path(sdk_smoke.__file__).parents[1]), "PYTHONDONTWRITEBYTECODE": "1",
                    "ANTHROPIC_BASE_URL": gateway.url, "ANTHROPIC_API_KEY": "sk-dummy-key",
                    "CLAUDE_TG_MODEL": "main-alias", "ANTHROPIC_SMALL_FAST_MODEL": "small-alias",
                    "TELEGRAM_BOT_TOKEN": "123:abc", updater._TRIAL_MARKER: str(home),
                },
            )
        assert (rc, json.loads(out.splitlines()[-1])) == (0, {"failed": "", "error": ""}), err
        assert "main-alias" in [request["model"] for request in gateway.requests]
        assert not spy.exists()
        assert sorted(p.name for p in home.rglob("*")) == [".mcp.json", "tmp"]
        assert updater._trial_processes(home) == []


class TestConfirm:
    @pytest.mark.parametrize("interval", [3600, 0])
    @pytest.mark.asyncio
    async def test_update_is_confirmed_after_two_minutes(self, tmp_path, interval):
        bot = _make_bot(tmp_path, interval=interval)
        guard = _installed(tmp_path)

        async def sleep(seconds):
            assert seconds == 120
            assert guard.pending

        with patch("claude_tg.bot_maintenance.asyncio.sleep", side_effect=sleep):
            await bot._confirm_update_when_healthy()
        assert guard.pending is None

    @pytest.mark.asyncio
    async def test_restart_within_two_minutes_does_not_confirm(self, tmp_path):
        bot = _make_bot(tmp_path)
        _installed(tmp_path)
        task = asyncio.create_task(bot._confirm_update_when_healthy())
        await asyncio.sleep(0.05)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert UpdateGuard(tmp_path).pending

    @pytest.mark.asyncio
    async def test_rollback_is_reported_after_the_start(self, tmp_path):
        guard = _installed(tmp_path)
        with patch("claude_tg.update_guard.install_packages", return_value=""):
            assert guard.roll_back("ImportError")
        bot = _make_bot(tmp_path, interval=0)

        async def slow_send(**kwargs):
            await asyncio.sleep(0.01)

        bot._app.bot.send_message.side_effect = slow_send
        await asyncio.gather(bot._send_update_notices(), bot._send_update_notices())
        await bot._confirm_update_when_healthy()
        assert _sent(bot) == ["↩️ claude-agent-sdk 0.2.205 did not start, went back to 0.2.204"]

    @pytest.mark.asyncio
    async def test_leftovers_are_removed_at_the_start(self, tmp_path):
        bot = _make_bot(tmp_path)
        with patch("claude_tg.bot_maintenance.remove_trial") as remove:
            await bot._confirm_update_when_healthy()
        remove.assert_called_once_with(str(tmp_path))
