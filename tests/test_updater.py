"""Tests for Claude Code CLI auto-updater."""
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from claude_tg.config import Config
from claude_tg.bot import ClaudeTelegramBot
from claude_tg.updater import (
    ClaudeInstall,
    UpdateCheck,
    UpdateResult,
    apply_update,
    check_for_update,
    detect_claude_install,
    is_newer_version,
    parse_semver,
)


class TestSemver:
    def test_parse_valid(self):
        assert parse_semver("2.1.336") == ((2, 1, 336), True, "")
        assert parse_semver("v2.1.337") == ((2, 1, 337), True, "")
        assert parse_semver("2.2.0-beta.1") == ((2, 2, 0), False, "beta.1")

    def test_parse_invalid(self):
        assert parse_semver("") is None
        assert parse_semver("latest") is None

    def test_is_newer(self):
        assert is_newer_version("2.1.337", "2.1.336") is True
        assert is_newer_version("2.2.0", "2.1.999") is True
        assert is_newer_version("3.0.0", "2.9.9") is True
        assert is_newer_version("2.1.337", "2.1.337-rc.1") is True

        assert is_newer_version("2.1.336", "2.1.336") is False
        assert is_newer_version("2.1.335", "2.1.336") is False
        assert is_newer_version("2.1.337-rc.1", "2.1.337") is False
        assert is_newer_version("garbage", "2.1.336") is False


class TestDetectInstall:
    def test_detect_npm_scoped_install(self, tmp_path):
        prefix = tmp_path / ".local"
        pkg_dir = prefix / "lib" / "node_modules" / "@anthropic-ai" / "claude-code"
        bin_dir = pkg_dir / "bin"
        bin_dir.mkdir(parents=True)
        real_bin = bin_dir / "claude.exe"
        real_bin.write_text("", encoding="utf-8")
        (pkg_dir / "package.json").write_text(
            json.dumps({"name": "@anthropic-ai/claude-code", "version": "2.1.336"}),
            encoding="utf-8",
        )
        local_bin = prefix / "bin"
        local_bin.mkdir(parents=True)
        symlink = local_bin / "claude"
        symlink.symlink_to(real_bin)

        with patch("claude_tg.updater.shutil.which", return_value=str(symlink)):
            info = detect_claude_install()

        assert info is not None
        assert info.kind == "npm"
        assert info.version == "2.1.336"
        assert info.prefix == str(prefix)

    def test_detect_native_install_when_no_package_json(self, tmp_path):
        bin_path = tmp_path / "claude"
        bin_path.write_text("", encoding="utf-8")
        with patch("claude_tg.updater.shutil.which", return_value=str(bin_path)):
            info = detect_claude_install()
        assert info is not None
        assert info.kind == "native"

    def test_detect_missing(self):
        with patch("claude_tg.updater.shutil.which", return_value=None):
            assert detect_claude_install() is None


class TestCheckAndApply:
    @pytest.mark.asyncio
    async def test_check_for_update_newer_available(self):
        install = ClaudeInstall(
            kind="npm",
            package="@anthropic-ai/claude-code",
            version="2.1.336",
            prefix="/home/ubuntu/.local",
        )
        with (
            patch("claude_tg.updater.detect_claude_install", return_value=install),
            patch("claude_tg.updater.shutil.which", return_value="/usr/bin/npm"),
            patch("claude_tg.updater._run_cmd", new=AsyncMock(return_value=(0, "2.1.337\n", ""))) as mock_cmd,
        ):
            check = await check_for_update()

        assert check is not None
        assert check.current_version == "2.1.336"
        assert check.latest_version == "2.1.337"
        mock_cmd.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_check_for_update_up_to_date(self):
        install = ClaudeInstall(
            kind="npm",
            package="@anthropic-ai/claude-code",
            version="2.1.337",
            prefix="/home/ubuntu/.local",
        )
        with (
            patch("claude_tg.updater.detect_claude_install", return_value=install),
            patch("claude_tg.updater.shutil.which", return_value="/usr/bin/npm"),
            patch("claude_tg.updater._run_cmd", new=AsyncMock(return_value=(0, "2.1.337", ""))),
        ):
            assert await check_for_update() is None

    @pytest.mark.asyncio
    async def test_apply_npm_update_uses_prefix_and_reads_new_version(self):
        old_install = ClaudeInstall(
            kind="npm",
            package="@anthropic-ai/claude-code",
            version="2.1.336",
            prefix="/home/ubuntu/.local",
        )
        new_install = ClaudeInstall(
            kind="npm",
            package="@anthropic-ai/claude-code",
            version="2.1.337",
            prefix="/home/ubuntu/.local",
        )
        check = UpdateCheck(install=old_install, current_version="2.1.336", latest_version="2.1.337")

        with (
            patch("claude_tg.updater.shutil.which", return_value="/home/ubuntu/.local/bin/npm"),
            patch("claude_tg.updater._run_cmd", new=AsyncMock(return_value=(0, "", ""))) as mock_cmd,
            patch("claude_tg.updater.detect_claude_install", return_value=new_install),
        ):
            result = await apply_update(check)

        assert result.updated is True
        assert result.old_version == "2.1.336"
        assert result.new_version == "2.1.337"
        assert result.error is None
        called_cmd = mock_cmd.call_args.args[0]
        assert called_cmd[:4] == ["/home/ubuntu/.local/bin/npm", "install", "-g", "@anthropic-ai/claude-code@latest"]
        assert "--prefix" in called_cmd
        assert "/home/ubuntu/.local" in called_cmd


class TestBotUpdateCycle:
    def _make_bot(self, tmp_path, *, notify: bool = True):
        env = {
            "TELEGRAM_BOT_TOKEN": "123:abc",
            "TELEGRAM_CHAT_ID": "42",
            "CLAUDE_WORK_DIR": str(tmp_path),
            "CLAUDE_TG_CLAUDE_UPDATE_INTERVAL": "3600",
            "CLAUDE_TG_CLAUDE_UPDATE_NOTIFY": "1" if notify else "0",
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = Config()
        bot = ClaudeTelegramBot(cfg)
        bot._app = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock()))
        return bot

    @pytest.mark.asyncio
    async def test_skips_when_processing(self, tmp_path):
        bot = self._make_bot(tmp_path)
        bot.runner.is_processing = True
        check = UpdateCheck(
            install=ClaudeInstall(kind="npm", package="@anthropic-ai/claude-code", version="2.1.336"),
            current_version="2.1.336",
            latest_version="2.1.337",
        )
        with (
            patch("claude_tg.bot.check_for_update", new=AsyncMock(return_value=check)),
            patch("claude_tg.bot.apply_update", new=AsyncMock()) as mock_apply,
        ):
            status = await bot._run_claude_update_cycle(idle_grace=300)

        assert status == "retry"
        mock_apply.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_skips_when_live_process_recently_active(self, tmp_path):
        bot = self._make_bot(tmp_path)
        bot.runner._client = SimpleNamespace()
        bot.runner._connected = True
        bot._last_activity = time.time()
        check = UpdateCheck(
            install=ClaudeInstall(kind="npm", package="@anthropic-ai/claude-code", version="2.1.336"),
            current_version="2.1.336",
            latest_version="2.1.337",
        )
        with (
            patch("claude_tg.bot.check_for_update", new=AsyncMock(return_value=check)),
            patch("claude_tg.bot.apply_update", new=AsyncMock()) as mock_apply,
        ):
            status = await bot._run_claude_update_cycle(idle_grace=300)

        assert status == "retry"
        mock_apply.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_stops_idle_process_preserves_session_and_notifies(self, tmp_path):
        bot = self._make_bot(tmp_path, notify=True)
        bot.runner._client = SimpleNamespace()
        bot.runner._connected = True
        bot.runner.session_id = "sess-123"
        bot._last_activity = time.time() - 600
        bot.runner.stop = AsyncMock()
        check = UpdateCheck(
            install=ClaudeInstall(kind="npm", package="@anthropic-ai/claude-code", version="2.1.336"),
            current_version="2.1.336",
            latest_version="2.1.337",
        )
        res = UpdateResult(updated=True, old_version="2.1.336", new_version="2.1.337")

        with (
            patch("claude_tg.bot.check_for_update", new=AsyncMock(return_value=check)),
            patch("claude_tg.bot.apply_update", new=AsyncMock(return_value=res)),
        ):
            status = await bot._run_claude_update_cycle(idle_grace=300)

        assert status == "updated"
        bot.runner.stop.assert_awaited_once()
        assert bot.runner.session_id == "sess-123"
        bot._app.bot.send_message.assert_awaited_once()
        sent_text = bot._app.bot.send_message.call_args.kwargs["text"]
        assert "2.1.336" in sent_text and "2.1.337" in sent_text
