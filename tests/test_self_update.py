"""Tests for /update self-update helpers and command handler."""
import asyncio
import importlib.metadata
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from claude_tg import __version__
from claude_tg.bot import ClaudeTelegramBot
from claude_tg.config import Config
from claude_tg.self_update import (
    CommandResult,
    build_install_command,
    format_redacted,
    is_installed_out_of_sync,
    is_repo_dir,
    read_pyproject_version,
    reinstall_package,
    resolve_repo_dir,
)


def _make_fake_repo(path: Path, version: str = __version__) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / ".git").mkdir(exist_ok=True)
    (path / "pyproject.toml").write_text(
        f'[project]\nname = "claude-tg"\nversion = "{version}"\n',
        encoding="utf-8",
    )
    return path


def _make_bot(tmp_path: Path, *, repo_dir: Path | None = None, chat_id: int = 12345):
    env = {
        "TELEGRAM_BOT_TOKEN": "999:SUPER_SECRET_BOT_TOKEN",
        "TELEGRAM_CHAT_ID": str(chat_id),
        "CLAUDE_WORK_DIR": str(tmp_path),
    }
    if repo_dir is not None:
        env["CLAUDE_TG_REPO_DIR"] = str(repo_dir)
    else:
        env["CLAUDE_TG_REPO_DIR"] = ""
    with patch.dict(os.environ, env, clear=False):
        cfg = Config()
    bot = ClaudeTelegramBot(cfg)
    tg_bot = SimpleNamespace(
        send_message=AsyncMock(return_value=SimpleNamespace(message_id=1, text="ok")),
        edit_message_text=AsyncMock(),
        edit_message_reply_markup=AsyncMock(),
        set_my_commands=AsyncMock(),
        delete_message=AsyncMock(),
        unpin_chat_message=AsyncMock(),
    )
    bot._app = SimpleNamespace(bot=tg_bot)
    return bot


def _make_update(chat_id: int = 12345, thread_id: int | None = None):
    return SimpleNamespace(
        effective_chat=SimpleNamespace(id=chat_id),
        effective_message=SimpleNamespace(
            message_thread_id=thread_id,
            is_topic_message=thread_id is not None,
        ),
        message=SimpleNamespace(reply_text=AsyncMock()),
    )


def _make_context(bot, args=None):
    return SimpleNamespace(bot=bot._app.bot, args=list(args or []))


class TestRepoDiscovery:
    def test_is_repo_dir_validates_git_and_pyproject(self, tmp_path):
        assert not is_repo_dir(tmp_path)
        (tmp_path / ".git").mkdir()
        assert not is_repo_dir(tmp_path)
        (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
        assert is_repo_dir(tmp_path)

    def test_env_override_wins(self, tmp_path):
        env_repo = _make_fake_repo(tmp_path / "env_repo")
        meta_repo = _make_fake_repo(tmp_path / "meta_repo")
        fake_dist = SimpleNamespace(
            read_text=lambda name: json.dumps({"url": meta_repo.as_uri()})
            if name == "direct_url.json"
            else None
        )
        with patch("importlib.metadata.distribution", return_value=fake_dist):
            assert resolve_repo_dir(str(env_repo)) == env_repo.resolve()

    def test_direct_url_local_path_used_when_env_unset(self, tmp_path):
        meta_repo = _make_fake_repo(tmp_path / "meta_repo")
        fake_dist = SimpleNamespace(
            read_text=lambda name: json.dumps({"url": meta_repo.as_uri()})
            if name == "direct_url.json"
            else None
        )
        with (
            patch.dict(os.environ, {"CLAUDE_TG_REPO_DIR": ""}, clear=False),
            patch("importlib.metadata.distribution", return_value=fake_dist),
        ):
            assert resolve_repo_dir(None) == meta_repo.resolve()

    def test_direct_url_non_file_url_ignored_falls_back_to_source_checkout(self, tmp_path):
        source_repo = _make_fake_repo(tmp_path / "src_repo")
        fake_file = source_repo / "src" / "claude_tg" / "self_update.py"
        fake_file.parent.mkdir(parents=True)
        fake_file.write_text("", encoding="utf-8")

        fake_dist = SimpleNamespace(
            read_text=lambda name: json.dumps({"url": "https://example.com/claude_tg.whl"})
            if name == "direct_url.json"
            else None
        )
        with (
            patch.dict(os.environ, {"CLAUDE_TG_REPO_DIR": ""}, clear=False),
            patch("importlib.metadata.distribution", return_value=fake_dist),
        ):
            assert resolve_repo_dir(None, source_file=fake_file) == source_repo.resolve()

    def test_missing_repo_returns_none(self, tmp_path):
        non_repo = tmp_path / "wheel_only" / "lib" / "python3.12" / "site-packages" / "claude_tg" / "self_update.py"
        non_repo.parent.mkdir(parents=True)
        non_repo.write_text("", encoding="utf-8")

        with (
            patch.dict(os.environ, {"CLAUDE_TG_REPO_DIR": ""}, clear=False),
            patch(
                "importlib.metadata.distribution",
                side_effect=importlib.metadata.PackageNotFoundError("claude-tg"),
            ),
        ):
            assert resolve_repo_dir(None, source_file=non_repo) is None

    def test_read_pyproject_version(self, tmp_path):
        repo = _make_fake_repo(tmp_path / "repo", version="1.2.3")
        assert read_pyproject_version(repo) == "1.2.3"


class TestInstallCommandAndRedaction:
    def test_uv_tool_env_prefers_uv_tool_install_matching_python(self, tmp_path):
        repo = _make_fake_repo(tmp_path / "repo")
        exe = "/home/user/.local/share/uv/tools/claude-tg/bin/python"
        cmd, method = build_install_command(
            repo,
            executable=exe,
            uv_binary="/home/user/.local/bin/uv",
            python_version="3.12",
        )
        assert method == "uv tool install"
        assert cmd == [
            "/home/user/.local/bin/uv",
            "tool",
            "install",
            "--force",
            "--python",
            "3.12",
            str(repo),
        ]

    def test_falls_back_to_pip_when_uv_absent(self, tmp_path):
        repo = _make_fake_repo(tmp_path / "repo")
        exe = "/home/user/.local/share/uv/tools/claude-tg/bin/python"
        cmd, method = build_install_command(repo, executable=exe, uv_binary=None)
        assert method == "pip install"
        assert cmd == [exe, "-m", "pip", "install", "--force-reinstall", "--no-deps", str(repo)]

    def test_falls_back_to_pip_when_not_uv_tool_env(self, tmp_path):
        repo = _make_fake_repo(tmp_path / "repo")
        exe = "/usr/bin/python3"
        cmd, method = build_install_command(
            repo,
            executable=exe,
            uv_binary="/home/user/.local/bin/uv",
        )
        assert method == "pip install"
        assert cmd == [exe, "-m", "pip", "install", "--force-reinstall", "--no-deps", str(repo)]

    def test_format_redacts_env_secrets_and_truncates(self, monkeypatch):
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123456:supersecrettoken")
        text = "fatal: https://user:pw@github.com/org/repo.git token=123456:supersecrettoken " + "x" * 200
        redacted = format_redacted(text, limit=120)
        assert "supersecrettoken" not in redacted
        assert "user:pw" not in redacted
        assert len(redacted) <= 120

    @pytest.mark.asyncio
    async def test_reinstall_package_redacts_failure(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MY_API_KEY", "sk-verysecret12345")
        repo = _make_fake_repo(tmp_path / "repo")
        with patch(
            "claude_tg.self_update.run_command",
            AsyncMock(return_value=CommandResult(1, "", "error using sk-verysecret12345")),
        ):
            ok, method, detail = await reinstall_package(repo, executable="/usr/bin/python3", uv_binary=None)
        assert not ok
        assert method == "pip install"
        assert "sk-verysecret12345" not in detail


class TestCmdUpdate:
    @pytest.mark.asyncio
    async def test_update_registered_in_app_and_menu(self, tmp_path):
        bot = _make_bot(tmp_path)
        app = bot.build_app()
        registered = set()
        for handlers in app.handlers.values():
            for h in handlers:
                cmds = getattr(h, "commands", None)
                if cmds:
                    registered.update(cmds)
        assert "update" in registered

        tg_bot = bot._app.bot
        fake_app = SimpleNamespace(
            bot=tg_bot,
            running=True,
            updater=SimpleNamespace(stop=AsyncMock()),
            stop_running=MagicMock(),
        )
        with (
            patch.object(bot, "_start_trigger_server", AsyncMock()),
            patch.object(bot, "_watch_orphan_turns", AsyncMock()),
            patch.object(bot, "_watch_stale_sessions", AsyncMock()),
            patch.object(bot, "_confirm_update_when_healthy", AsyncMock()),
            patch.object(bot._bg_status, "cleanup_stale", AsyncMock()),
            patch.object(bot._bg_status, "run", AsyncMock()),
            patch.object(bot.outbox, "run", AsyncMock()),
            patch.object(bot, "_handle_restart_resume_on_init", AsyncMock(return_value=set())),
        ):
            await app.post_init(fake_app)
            await bot._stop_background()
        commands = tg_bot.set_my_commands.call_args[0][0]
        assert any(c.command == "update" for c in commands)
        assert any(c.command == "effort" for c in commands)
        scope_types = {call.kwargs["scope"].type for call in tg_bot.set_my_commands.call_args_list}
        assert scope_types == {
            "default",
            "all_private_chats",
            "all_group_chats",
            "all_chat_administrators",
        }

    @pytest.mark.asyncio
    async def test_missing_repo_replies_clear_error(self, tmp_path):
        bot = _make_bot(tmp_path)
        update = _make_update()
        ctx = _make_context(bot)
        with patch("claude_tg.bot_commands.resolve_repo_dir", return_value=None):
            await bot.cmd_update(update, ctx)
        msg = update.message.reply_text.call_args[0][0]
        assert "CLAUDE_TG_REPO_DIR" in msg

    @pytest.mark.asyncio
    async def test_dirty_tree_aborts_safely(self, tmp_path):
        repo = _make_fake_repo(tmp_path / "repo")
        bot = _make_bot(tmp_path, repo_dir=repo)
        update = _make_update()
        ctx = _make_context(bot)
        with (
            patch("claude_tg.bot_commands.git_current_branch", AsyncMock(return_value="main")),
            patch("claude_tg.bot_commands.git_rev_parse", AsyncMock(return_value=CommandResult(0, "abc1234\n", ""))),
            patch("claude_tg.bot_commands.git_status_porcelain", AsyncMock(return_value=CommandResult(0, " M src/claude_tg/bot.py\n", ""))),
            patch("claude_tg.bot_commands.git_pull_ff_only", AsyncMock()) as mock_pull,
            patch("os.execv") as mock_execv,
        ):
            await bot.cmd_update(update, ctx)
        mock_pull.assert_not_awaited()
        mock_execv.assert_not_called()
        msg = update.message.reply_text.call_args[0][0]
        assert "uncommitted" in msg.lower()
        assert "bot.py" in msg

    @pytest.mark.asyncio
    async def test_already_up_to_date_skips_reinstall_and_restart(self, tmp_path):
        repo = _make_fake_repo(tmp_path / "repo")
        bot = _make_bot(tmp_path, repo_dir=repo)
        update = _make_update()
        ctx = _make_context(bot)
        with (
            patch("claude_tg.bot_commands.git_current_branch", AsyncMock(return_value="main")),
            patch("claude_tg.bot_commands.git_rev_parse", AsyncMock(return_value=CommandResult(0, "abc1234\n", ""))),
            patch("claude_tg.bot_commands.git_status_porcelain", AsyncMock(return_value=CommandResult(0, "", ""))),
            patch("claude_tg.bot_commands.git_fetch_tags", AsyncMock(return_value=CommandResult(0, "", ""))),
            patch("claude_tg.bot_commands.git_pull_ff_only", AsyncMock(return_value=CommandResult(0, "Already up to date.\n", ""))),
            patch("claude_tg.bot_commands.is_installed_out_of_sync", return_value=False),
            patch("claude_tg.bot_commands.reinstall_package", AsyncMock()) as mock_reinstall,
            patch("os.execv") as mock_execv,
        ):
            await bot.cmd_update(update, ctx)
        mock_reinstall.assert_not_awaited()
        mock_execv.assert_not_called()
        msg = update.message.reply_text.call_args[0][0]
        assert "Already up to date" in msg
        assert __version__ in msg
        assert "abc1234" in msg

    @pytest.mark.asyncio
    async def test_force_reinstalls_and_restarts_when_commit_unchanged(self, tmp_path, monkeypatch):
        repo = _make_fake_repo(tmp_path / "repo", version=__version__)
        bot = _make_bot(tmp_path, repo_dir=repo)
        update = _make_update()
        ctx = _make_context(bot, args=["--force"])
        for name in ("", "_CHAT_ID", "_THREAD_ID"):
            monkeypatch.setenv(f"_CLAUDE_TG_RESTARTED{name}", "")
        with (
            patch("claude_tg.bot_commands.git_current_branch", AsyncMock(return_value="main")),
            patch("claude_tg.bot_commands.git_rev_parse", AsyncMock(return_value=CommandResult(0, "abc1234\n", ""))),
            patch("claude_tg.bot_commands.git_status_porcelain", AsyncMock(return_value=CommandResult(0, "", ""))),
            patch("claude_tg.bot_commands.git_fetch_tags", AsyncMock(return_value=CommandResult(0, "", ""))),
            patch("claude_tg.bot_commands.git_pull_ff_only", AsyncMock(return_value=CommandResult(0, "", ""))),
            patch("claude_tg.bot_commands.reinstall_package", AsyncMock(return_value=(True, "uv tool install", ""))) as mock_reinstall,
            patch("os.execv") as mock_execv,
        ):
            await bot.cmd_update(update, ctx)
        mock_reinstall.assert_awaited_once_with(repo.resolve())
        mock_execv.assert_called_once()
        msg = update.message.reply_text.call_args[0][0]
        assert "forced" in msg.lower()

    @pytest.mark.asyncio
    async def test_check_only_reports_available_update_without_pulling(self, tmp_path):
        repo = _make_fake_repo(tmp_path / "repo")
        bot = _make_bot(tmp_path, repo_dir=repo)
        update = _make_update()
        ctx = _make_context(bot, args=["check"])
        with (
            patch("claude_tg.bot_commands.git_current_branch", AsyncMock(return_value="main")),
            patch(
                "claude_tg.bot_commands.git_rev_parse",
                AsyncMock(side_effect=[
                    CommandResult(0, "1111111\n", ""),
                    CommandResult(0, "2222222\n", ""),
                ]),
            ),
            patch("claude_tg.bot_commands.git_status_porcelain", AsyncMock(return_value=CommandResult(0, "", ""))),
            patch("claude_tg.bot_commands.git_fetch_tags", AsyncMock(return_value=CommandResult(0, "", ""))),
            patch("claude_tg.bot_commands.git_log_oneline", AsyncMock(return_value="2222222 Add /update")),
            patch("claude_tg.bot_commands.git_pull_ff_only", AsyncMock()) as mock_pull,
            patch("claude_tg.bot_commands.reinstall_package", AsyncMock()) as mock_reinstall,
            patch("os.execv") as mock_execv,
        ):
            await bot.cmd_update(update, ctx)
        mock_pull.assert_not_awaited()
        mock_reinstall.assert_not_awaited()
        mock_execv.assert_not_called()
        msg = update.message.reply_text.call_args[0][0]
        assert "Update available" in msg
        assert "1111111..2222222" in msg
        assert "Add /update" in msg

    @pytest.mark.asyncio
    async def test_pull_failure_aborts_cleanly_with_redacted_stderr(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_secretvalue99999")
        repo = _make_fake_repo(tmp_path / "repo")
        bot = _make_bot(tmp_path, repo_dir=repo)
        update = _make_update()
        ctx = _make_context(bot)
        with (
            patch("claude_tg.bot_commands.git_current_branch", AsyncMock(return_value="main")),
            patch("claude_tg.bot_commands.git_rev_parse", AsyncMock(return_value=CommandResult(0, "1111111\n", ""))),
            patch("claude_tg.bot_commands.git_status_porcelain", AsyncMock(return_value=CommandResult(0, "", ""))),
            patch("claude_tg.bot_commands.git_fetch_tags", AsyncMock(return_value=CommandResult(0, "", ""))),
            patch(
                "claude_tg.bot_commands.git_pull_ff_only",
                AsyncMock(return_value=CommandResult(128, "", "fatal: Not possible to fast-forward ghp_secretvalue99999")),
            ),
            patch("claude_tg.bot_commands.reinstall_package", AsyncMock()) as mock_reinstall,
            patch("os.execv") as mock_execv,
        ):
            await bot.cmd_update(update, ctx)
        mock_reinstall.assert_not_awaited()
        mock_execv.assert_not_called()
        msg = update.message.reply_text.call_args[0][0]
        assert "diverged" in msg.lower()
        assert "ghp_secretvalue99999" not in msg

    @pytest.mark.asyncio
    async def test_reinstall_failure_does_not_restart(self, tmp_path):
        repo = _make_fake_repo(tmp_path / "repo")
        bot = _make_bot(tmp_path, repo_dir=repo)
        update = _make_update()
        ctx = _make_context(bot)
        with (
            patch("claude_tg.bot_commands.git_current_branch", AsyncMock(return_value="main")),
            patch(
                "claude_tg.bot_commands.git_rev_parse",
                AsyncMock(side_effect=[
                    CommandResult(0, "1111111\n", ""),
                    CommandResult(0, "2222222\n", ""),
                ]),
            ),
            patch("claude_tg.bot_commands.git_status_porcelain", AsyncMock(return_value=CommandResult(0, "", ""))),
            patch("claude_tg.bot_commands.git_fetch_tags", AsyncMock(return_value=CommandResult(0, "", ""))),
            patch("claude_tg.bot_commands.git_pull_ff_only", AsyncMock(return_value=CommandResult(0, "", ""))),
            patch(
                "claude_tg.bot_commands.reinstall_package",
                AsyncMock(return_value=(False, "pip install", "No module named pip")),
            ),
            patch.object(bot, "_end_sessions", AsyncMock()) as mock_end,
            patch("os.execv") as mock_execv,
        ):
            await bot.cmd_update(update, ctx)
        mock_end.assert_not_awaited()
        mock_execv.assert_not_called()
        msg = update.message.reply_text.call_args[0][0]
        assert "reinstall failed" in msg.lower()
        assert "No module named pip" in msg

    @pytest.mark.asyncio
    async def test_successful_update_pulls_reinstalls_and_restarts_in_topic(self, tmp_path, monkeypatch):
        repo = _make_fake_repo(tmp_path / "repo", version="0.11.0")
        bot = _make_bot(tmp_path, repo_dir=repo)
        # Ensure topic session exists so _chat_for_update resolves it
        update = _make_update(chat_id=12345, thread_id=42)
        ctx = _make_context(bot)
        for name in ("", "_CHAT_ID", "_THREAD_ID"):
            monkeypatch.setenv(f"_CLAUDE_TG_RESTARTED{name}", "")
        with (
            patch("claude_tg.bot_commands.git_current_branch", AsyncMock(return_value="main")),
            patch(
                "claude_tg.bot_commands.git_rev_parse",
                AsyncMock(side_effect=[
                    CommandResult(0, "1111111\n", ""),
                    CommandResult(0, "2222222\n", ""),
                ]),
            ),
            patch("claude_tg.bot_commands.git_status_porcelain", AsyncMock(return_value=CommandResult(0, "", ""))),
            patch("claude_tg.bot_commands.git_fetch_tags", AsyncMock(return_value=CommandResult(0, "", ""))),
            patch("claude_tg.bot_commands.git_pull_ff_only", AsyncMock(return_value=CommandResult(0, "", ""))),
            patch("claude_tg.bot_commands.git_log_oneline", AsyncMock(return_value="2222222 Release 0.11.0")),
            patch("claude_tg.bot_commands.reinstall_package", AsyncMock(return_value=(True, "uv tool install", ""))) as mock_reinstall,
            patch.object(bot, "_end_sessions", AsyncMock()) as mock_end,
            patch.object(bot, "_stop_background", AsyncMock()) as mock_stop,
            patch.object(bot._bg_status, "cleanup_message", AsyncMock()) as mock_cleanup,
            patch("os.execv") as mock_execv,
        ):
            await bot.cmd_update(update, ctx)
        mock_reinstall.assert_awaited_once_with(repo.resolve())
        mock_end.assert_awaited_once()
        mock_stop.assert_awaited_once()
        mock_cleanup.assert_awaited_once()
        mock_execv.assert_called_once()
        assert os.environ["_CLAUDE_TG_RESTARTED"] == "1"
        assert os.environ["_CLAUDE_TG_RESTARTED_CHAT_ID"] == "12345"
        assert os.environ["_CLAUDE_TG_RESTARTED_THREAD_ID"] == "42"
        msg = update.message.reply_text.call_args[0][0]
        assert "0.11.0" in msg
        assert "1111111..2222222" in msg
        assert "Release 0.11.0" in msg

    @pytest.mark.asyncio
    async def test_concurrent_update_guard(self, tmp_path):
        repo = _make_fake_repo(tmp_path / "repo")
        bot = _make_bot(tmp_path, repo_dir=repo)
        started = asyncio.Event()
        release = asyncio.Event()

        async def slow_status(_repo):
            started.set()
            await release.wait()
            return CommandResult(0, " M file.py\n", "")

        update1 = _make_update()
        update2 = _make_update()
        ctx = _make_context(bot)
        with (
            patch("claude_tg.bot_commands.git_current_branch", AsyncMock(return_value="main")),
            patch("claude_tg.bot_commands.git_rev_parse", AsyncMock(return_value=CommandResult(0, "1111111\n", ""))),
            patch("claude_tg.bot_commands.git_status_porcelain", side_effect=slow_status),
        ):
            task1 = asyncio.create_task(bot.cmd_update(update1, ctx))
            await started.wait()
            await bot.cmd_update(update2, ctx)
            release.set()
            await task1

        msg2 = update2.message.reply_text.call_args[0][0]
        assert "already in progress" in msg2.lower()

    def test_is_installed_out_of_sync_detects_file_and_version_drift(self, tmp_path):
        repo = _make_fake_repo(tmp_path / "repo", version=__version__)
        repo_pkg = repo / "src" / "claude_tg"
        inst_pkg = tmp_path / "site-packages" / "claude_tg"
        repo_pkg.mkdir(parents=True)
        inst_pkg.mkdir(parents=True)
        (repo_pkg / "tg_send.py").write_text("raise_on_topic_gone = True\n", encoding="utf-8")
        (inst_pkg / "tg_send.py").write_text("raise_on_topic_gone = True\n", encoding="utf-8")

        # Matching bytes & version -> in sync
        assert not is_installed_out_of_sync(repo, installed_dir=inst_pkg, installed_version=__version__)
        # Editable checkout (same dir) -> in sync when version matches
        assert not is_installed_out_of_sync(repo, installed_dir=repo_pkg, installed_version=__version__)
        # File drift -> out of sync
        (inst_pkg / "tg_send.py").write_text("old\n", encoding="utf-8")
        assert is_installed_out_of_sync(repo, installed_dir=inst_pkg, installed_version=__version__)
        # Version drift -> out of sync even when editable
        assert is_installed_out_of_sync(repo, installed_dir=repo_pkg, installed_version="0.0.1")

    @pytest.mark.asyncio
    async def test_update_reinstalls_when_head_unchanged_but_installed_out_of_sync(self, tmp_path, monkeypatch):
        repo = _make_fake_repo(tmp_path / "repo", version=__version__)
        bot = _make_bot(tmp_path, repo_dir=repo)
        update = _make_update()
        ctx = _make_context(bot)
        for name in ("", "_CHAT_ID", "_THREAD_ID"):
            monkeypatch.setenv(f"_CLAUDE_TG_RESTARTED{name}", "")
        with (
            patch("claude_tg.bot_commands.git_current_branch", AsyncMock(return_value="main")),
            patch("claude_tg.bot_commands.git_rev_parse", AsyncMock(return_value=CommandResult(0, "57f1577\n", ""))),
            patch("claude_tg.bot_commands.git_status_porcelain", AsyncMock(return_value=CommandResult(0, "", ""))),
            patch("claude_tg.bot_commands.git_fetch_tags", AsyncMock(return_value=CommandResult(0, "", ""))),
            patch("claude_tg.bot_commands.git_pull_ff_only", AsyncMock(return_value=CommandResult(0, "Already up to date.\n", ""))),
            patch("claude_tg.bot_commands.is_installed_out_of_sync", return_value=True),
            patch("claude_tg.bot_commands.reinstall_package", AsyncMock(return_value=(True, "uv tool install", ""))) as mock_reinstall,
            patch("os.execv") as mock_execv,
        ):
            await bot.cmd_update(update, ctx)
        mock_reinstall.assert_awaited_once_with(repo.resolve())
        mock_execv.assert_called_once()
        msg = update.message.reply_text.call_args[0][0]
        assert "out of sync" in msg.lower()
        assert "57f1577" in msg

    @pytest.mark.asyncio
    async def test_check_only_reports_out_of_sync_when_commits_match(self, tmp_path):
        repo = _make_fake_repo(tmp_path / "repo", version=__version__)
        bot = _make_bot(tmp_path, repo_dir=repo)
        update = _make_update()
        ctx = _make_context(bot, args=["check"])
        with (
            patch("claude_tg.bot_commands.git_current_branch", AsyncMock(return_value="main")),
            patch("claude_tg.bot_commands.git_rev_parse", AsyncMock(return_value=CommandResult(0, "57f1577\n", ""))),
            patch("claude_tg.bot_commands.git_status_porcelain", AsyncMock(return_value=CommandResult(0, "", ""))),
            patch("claude_tg.bot_commands.git_fetch_tags", AsyncMock(return_value=CommandResult(0, "", ""))),
            patch("claude_tg.bot_commands.is_installed_out_of_sync", return_value=True),
            patch("claude_tg.bot_commands.git_pull_ff_only", AsyncMock()) as mock_pull,
        ):
            await bot.cmd_update(update, ctx)
        mock_pull.assert_not_awaited()
        msg = update.message.reply_text.call_args[0][0]
        assert "out of sync" in msg.lower()
        assert "/update" in msg
