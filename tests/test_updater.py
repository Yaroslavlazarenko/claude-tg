"""Tests for claude-agent-sdk auto-updater."""
import os
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from claude_tg.bot import ClaudeTelegramBot
from claude_tg.config import Config
from claude_tg.updater import (
    DEFAULT_PACKAGE,
    UpdateCheck,
    UpdateResult,
    apply_update,
    check_for_update,
    is_newer_version,
    parse_semver,
)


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


class TestCheckAndApply:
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

    @pytest.mark.asyncio
    async def test_apply_update_uses_uv_and_keeps_mcp_constraint(self):
        check = UpdateCheck(
            package="claude-agent-sdk",
            current_version="0.2.204",
            latest_version="0.2.205",
        )
        with (
            patch("claude_tg.updater.find_uv_binary", return_value="/home/ubuntu/.hermes/bin/uv"),
            patch("claude_tg.updater._run_cmd", new=AsyncMock(return_value=(0, "", ""))) as mock_cmd,
            patch("claude_tg.updater._read_installed_version_fresh", new=AsyncMock(return_value="0.2.205")),
        ):
            result = await apply_update(check)

        assert result.updated is True
        assert result.old_version == "0.2.204"
        assert result.new_version == "0.2.205"
        assert result.error is None
        called_cmd = mock_cmd.call_args.args[0]
        assert called_cmd[:4] == ["/home/ubuntu/.hermes/bin/uv", "pip", "install", "--python"]
        assert "--upgrade-package" in called_cmd
        assert "claude-agent-sdk" in called_cmd
        assert "mcp>=2,<3" in called_cmd

    @pytest.mark.asyncio
    async def test_apply_update_fails_without_uv(self):
        check = UpdateCheck(
            package="claude-agent-sdk",
            current_version="0.2.204",
            latest_version="0.2.205",
        )
        with patch("claude_tg.updater.find_uv_binary", return_value=None):
            result = await apply_update(check)

        assert result.updated is False
        assert result.error is not None
        assert "uv" in result.error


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
            package="claude-agent-sdk",
            current_version="0.2.204",
            latest_version="0.2.205",
        )
        with (
            patch("claude_tg.bot_maintenance.check_for_update", new=AsyncMock(return_value=check)),
            patch("claude_tg.bot_maintenance.apply_update", new=AsyncMock()) as mock_apply,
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
            package="claude-agent-sdk",
            current_version="0.2.204",
            latest_version="0.2.205",
        )
        with (
            patch("claude_tg.bot_maintenance.check_for_update", new=AsyncMock(return_value=check)),
            patch("claude_tg.bot_maintenance.apply_update", new=AsyncMock()) as mock_apply,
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
            package="claude-agent-sdk",
            current_version="0.2.204",
            latest_version="0.2.205",
        )
        res = UpdateResult(updated=True, old_version="0.2.204", new_version="0.2.205")

        with (
            patch("claude_tg.bot_maintenance.check_for_update", new=AsyncMock(return_value=check)),
            patch("claude_tg.bot_maintenance.apply_update", new=AsyncMock(return_value=res)),
        ):
            status = await bot._run_claude_update_cycle(idle_grace=300)

        assert status == "updated"
        bot.runner.stop.assert_awaited_once()
        assert bot.runner.session_id == "sess-123"
        bot._app.bot.send_message.assert_awaited_once()
