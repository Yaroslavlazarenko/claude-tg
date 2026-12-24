"""Tests for stale claude-tg-mcp detection and idle/stale session reaping."""
import asyncio
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from claude_tg.mcp_sync import (
    MCPFingerprint,
    compute_mcp_fingerprint,
    is_session_idle,
    reap_stale_or_idle_sessions,
    resolve_mcp_server_files,
    should_reap_session,
)
from claude_tg.runner import ClaudeRunner


def _make_session(
    *,
    chat_id: int = 1,
    thread_id: int | None = None,
    process_alive: bool = True,
    is_processing: bool = False,
    mcp_fingerprint: str = "fp-old",
    session_id: str | None = "sess-123",
    last_activity: float = 0.0,
    pending_events: bool = False,
    buffer: list | None = None,
    buffer_photos: list | None = None,
    buffer_docs: list | None = None,
    buffer_triggers: list | None = None,
):
    runner = SimpleNamespace(
        process_alive=process_alive,
        is_processing=is_processing,
        mcp_fingerprint=mcp_fingerprint,
        session_id=session_id,
        start_lock=asyncio.Lock(),
        has_pending_events=lambda: pending_events,
    )
    runner.stop = AsyncMock()
    return SimpleNamespace(
        chat_id=chat_id,
        thread_id=thread_id,
        runner=runner,
        last_activity=last_activity,
        buffer=list(buffer or []),
        buffer_photos=list(buffer_photos or []),
        buffer_docs=list(buffer_docs or []),
        buffer_triggers=list(buffer_triggers or []),
    )


class TestResolveAndFingerprint:
    def test_resolves_uv_tool_venv_without_following_python_symlink(self, tmp_path):
        base_python = tmp_path / "base_python" / "bin" / "python3.12"
        base_python.parent.mkdir(parents=True)
        base_python.write_text("#!/bin/sh\n", encoding="utf-8")

        venv_root = tmp_path / "tool_venv"
        venv_bin = venv_root / "bin"
        venv_bin.mkdir(parents=True)
        venv_python = venv_bin / "python"
        venv_python.symlink_to(base_python)

        script = venv_bin / "claude-tg-mcp"
        script.write_text(f"#!{venv_python}\nimport sys\n", encoding="utf-8")

        pkg_dir = venv_root / "lib" / "python3.12" / "site-packages" / "claude_tg"
        pkg_dir.mkdir(parents=True)
        mcp_file = pkg_dir / "mcp_server.py"
        conv_file = pkg_dir / "conversation_log.py"
        mcp_file.write_text("v1", encoding="utf-8")
        conv_file.write_text("c1", encoding="utf-8")

        local_bin = tmp_path / "local_bin"
        local_bin.mkdir()
        symlink_exe = local_bin / "claude-tg-mcp"
        symlink_exe.symlink_to(script)

        with patch("claude_tg.mcp_sync.shutil.which", return_value=str(symlink_exe)):
            paths = resolve_mcp_server_files("claude-tg-mcp")

        assert mcp_file in paths
        assert conv_file in paths
        assert script in paths

    def test_resolves_editable_pth_install(self, tmp_path):
        venv_root = tmp_path / "venv"
        venv_bin = venv_root / "bin"
        venv_bin.mkdir(parents=True)
        venv_python = venv_bin / "python"
        venv_python.write_text("", encoding="utf-8")
        script = venv_bin / "claude-tg-mcp"
        script.write_text(f"#!{venv_python}\n", encoding="utf-8")

        sp = venv_root / "lib" / "python3.13" / "site-packages"
        sp.mkdir(parents=True)
        repo_src = tmp_path / "repo" / "src"
        repo_pkg = repo_src / "claude_tg"
        repo_pkg.mkdir(parents=True)
        mcp_file = repo_pkg / "mcp_server.py"
        mcp_file.write_text("editable-v1", encoding="utf-8")
        (sp / "_editable_impl_claude_tg.pth").write_text(f"{repo_src}\n", encoding="utf-8")

        with patch("claude_tg.mcp_sync.shutil.which", return_value=str(script)):
            paths = resolve_mcp_server_files("claude-tg-mcp")

        assert mcp_file in paths

    def test_fallback_when_binary_missing(self):
        with patch("claude_tg.mcp_sync.shutil.which", return_value=None):
            paths = resolve_mcp_server_files("claude-tg-mcp")
        assert any(p.name == "mcp_server.py" for p in paths)

    def test_env_shebang_falls_back_to_local_package(self, tmp_path):
        script = tmp_path / "claude-tg-mcp"
        script.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
        with patch("claude_tg.mcp_sync.shutil.which", return_value=str(script)):
            paths = resolve_mcp_server_files("claude-tg-mcp")
        assert any(p.name == "mcp_server.py" for p in paths)

    def test_fingerprint_changes_on_same_length_content_edit(self, tmp_path):
        target = tmp_path / "mcp_server.py"
        target.write_text("tool_v1", encoding="utf-8")

        with patch("claude_tg.mcp_sync.resolve_mcp_server_files", return_value=(target,)):
            fp1 = compute_mcp_fingerprint()
            fp1_again = compute_mcp_fingerprint()
            target.write_text("tool_v2", encoding="utf-8")
            fp2 = compute_mcp_fingerprint()

        assert fp1.digest == fp1_again.digest
        assert fp1.digest != fp2.digest
        assert fp1.paths == (str(target),)

    def test_fingerprint_handles_missing_file(self, tmp_path):
        missing = tmp_path / "gone.py"
        with patch("claude_tg.mcp_sync.resolve_mcp_server_files", return_value=(missing,)):
            fp = compute_mcp_fingerprint()
        assert fp.digest
        assert len(fp.digest) == 64


class TestSessionReaping:
    def test_is_session_idle_checks_all_queues(self):
        assert is_session_idle(_make_session()) is True
        assert is_session_idle(_make_session(is_processing=True)) is False
        assert is_session_idle(_make_session(pending_events=True)) is False
        assert is_session_idle(_make_session(buffer=["hi"])) is False
        assert is_session_idle(_make_session(buffer_photos=["a.jpg"])) is False
        assert is_session_idle(_make_session(buffer_docs=["a.pdf"])) is False
        assert is_session_idle(_make_session(buffer_triggers=["t"])) is False

    def test_should_reap_reasons(self):
        now = 1000.0
        # Fresh and within TTL -> keep
        s_ok = _make_session(mcp_fingerprint="fp-new", last_activity=now - 10)
        assert should_reap_session(s_ok, current_fingerprint="fp-new", now=now, idle_ttl=600) is None

        # Stale MCP and idle past grace -> reap for mcp_stale
        s_stale = _make_session(mcp_fingerprint="fp-old", last_activity=now - 60)
        assert should_reap_session(s_stale, current_fingerprint="fp-new", now=now, stale_grace=30) == "mcp_stale"

        # Stale MCP but still inside stale grace -> wait
        assert should_reap_session(s_stale, current_fingerprint="fp-new", now=now, stale_grace=120) is None

        # Stale MCP but actively processing -> never reap
        s_busy = _make_session(mcp_fingerprint="fp-old", is_processing=True, last_activity=now - 500)
        assert should_reap_session(s_busy, current_fingerprint="fp-new", now=now, stale_grace=0) is None

        # Fresh MCP but idle past TTL -> reap for idle_ttl
        s_idle = _make_session(mcp_fingerprint="fp-new", last_activity=now - 900)
        assert should_reap_session(s_idle, current_fingerprint="fp-new", now=now, idle_ttl=600) == "idle_ttl"

        # Dead process -> skip
        s_dead = _make_session(process_alive=False, mcp_fingerprint="fp-old", last_activity=now - 900)
        assert should_reap_session(s_dead, current_fingerprint="fp-new", now=now, idle_ttl=600) is None

    @pytest.mark.asyncio
    async def test_reaps_only_stale_and_idle_preserving_session_id(self):
        now = time.time()
        s_stale = _make_session(chat_id=1, mcp_fingerprint="fp-old", session_id="sess-stale", last_activity=now - 60)
        s_fresh = _make_session(chat_id=2, mcp_fingerprint="fp-new", session_id="sess-fresh", last_activity=now - 60)
        s_busy = _make_session(chat_id=3, mcp_fingerprint="fp-old", is_processing=True, last_activity=now - 600)
        s_ttl = _make_session(chat_id=4, mcp_fingerprint="fp-new", session_id="sess-ttl", last_activity=now - 3600)

        stopped = await reap_stale_or_idle_sessions(
            [s_stale, s_fresh, s_busy, s_ttl],
            current_fingerprint=MCPFingerprint(digest="fp-new"),
            idle_ttl=1800,
            stale_grace=10,
            now=now,
        )

        assert stopped == [(s_stale, "mcp_stale"), (s_ttl, "idle_ttl")]
        s_stale.runner.stop.assert_awaited_once()
        s_ttl.runner.stop.assert_awaited_once()
        s_fresh.runner.stop.assert_not_awaited()
        s_busy.runner.stop.assert_not_awaited()
        assert s_stale.runner.session_id == "sess-stale"
        assert s_ttl.runner.session_id == "sess-ttl"

    @pytest.mark.asyncio
    async def test_rechecks_state_after_acquiring_start_lock(self):
        now = 1000.0
        s = _make_session(mcp_fingerprint="fp-old", last_activity=now - 60)
        await s.runner.start_lock.acquire()

        reap_task = asyncio.create_task(
            reap_stale_or_idle_sessions(
                [s],
                current_fingerprint="fp-new",
                now=now,
            )
        )
        await asyncio.sleep(0)
        # Simulate a turn starting before the reaper acquires start_lock.
        s.runner.is_processing = True
        s.runner.start_lock.release()

        stopped = await reap_task
        assert stopped == []
        s.runner.stop.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_continues_after_stop_error(self):
        now = 1000.0
        s_bad = _make_session(chat_id=1, mcp_fingerprint="fp-old", last_activity=now - 60)
        s_bad.runner.stop = AsyncMock(side_effect=RuntimeError("boom"))
        s_good = _make_session(chat_id=2, mcp_fingerprint="fp-old", last_activity=now - 60)

        stopped = await reap_stale_or_idle_sessions(
            [s_bad, s_good],
            current_fingerprint="fp-new",
            now=now,
        )

        assert stopped == [(s_good, "mcp_stale")]
        s_good.runner.stop.assert_awaited_once()


class TestRunnerMcpFingerprint:
    def test_is_mcp_stale_semantics(self, tmp_path):
        runner = ClaudeRunner(work_dir=str(tmp_path))
        assert runner.is_mcp_stale("fp-new") is False

        runner._client = SimpleNamespace()
        runner._connected = True
        # Backwards-compatible: mock clients with no recorded fingerprint are never stale.
        assert runner.is_mcp_stale("fp-new") is False

        runner._mcp_fingerprint = "fp-old"
        assert runner.is_mcp_stale("fp-old") is False
        assert runner.is_mcp_stale("fp-new") is True
        assert runner.is_mcp_stale("") is False

    @pytest.mark.asyncio
    async def test_ensure_process_respawns_stale_runner_even_when_is_processing(self, tmp_path):
        runner = ClaudeRunner(work_dir=str(tmp_path))
        runner._client = SimpleNamespace()
        runner._connected = True
        runner._mcp_fingerprint = "fp-old"
        runner.session_id = "sess-resume-me"
        # bot.py sets is_processing=True before calling runner.run() -> _ensure_process().
        runner.is_processing = True

        async def fake_spawn():
            runner._mcp_fingerprint = "fp-new"

        with (
            patch(
                "claude_tg.runner.compute_mcp_fingerprint",
                return_value=MCPFingerprint(digest="fp-new"),
            ),
            patch.object(runner, "_spawn_process", new=AsyncMock(side_effect=fake_spawn)) as mock_spawn,
        ):
            await runner._ensure_process()

        mock_spawn.assert_awaited_once()
        assert runner.session_id == "sess-resume-me"
        assert runner.mcp_fingerprint == "fp-new"

    @pytest.mark.asyncio
    async def test_ensure_process_skips_respawn_when_fresh_or_pending_events(self, tmp_path):
        runner = ClaudeRunner(work_dir=str(tmp_path))
        runner._client = SimpleNamespace()
        runner._connected = True
        runner._mcp_fingerprint = "fp-same"

        with (
            patch(
                "claude_tg.runner.compute_mcp_fingerprint",
                return_value=MCPFingerprint(digest="fp-same"),
            ),
            patch.object(runner, "_spawn_process", new=AsyncMock()) as mock_spawn,
        ):
            await runner._ensure_process()
        mock_spawn.assert_not_awaited()

        runner._mcp_fingerprint = "fp-old"
        await runner._event_queue.put(SimpleNamespace())
        with (
            patch(
                "claude_tg.runner.compute_mcp_fingerprint",
                return_value=MCPFingerprint(digest="fp-new"),
            ),
            patch.object(runner, "_spawn_process", new=AsyncMock()) as mock_spawn,
        ):
            await runner._ensure_process()
        mock_spawn.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_spawn_process_records_fingerprint_before_connect(self, tmp_path):
        runner = ClaudeRunner(work_dir=str(tmp_path))
        fake_client = SimpleNamespace(
            connect=AsyncMock(),
            disconnect=AsyncMock(),
        )

        async def fake_reader():
            await asyncio.sleep(0)

        with (
            patch(
                "claude_tg.runner.compute_mcp_fingerprint",
                return_value=MCPFingerprint(digest="fp-captured"),
            ) as mock_fp,
            patch.object(runner, "_build_options", new=AsyncMock(return_value=SimpleNamespace(fork_session=False))),
            patch("claude_tg.runner.ClaudeSDKClient", return_value=fake_client),
            patch.object(runner, "_message_reader", side_effect=fake_reader),
        ):
            await runner._spawn_process()
            await runner._cleanup_reader()

        mock_fp.assert_called_once()
        fake_client.connect.assert_awaited_once()
        assert runner.mcp_fingerprint == "fp-captured"

    @pytest.mark.asyncio
    async def test_stop_and_cancel_clear_fingerprint_preserving_session_id(self, tmp_path):
        runner = ClaudeRunner(work_dir=str(tmp_path))
        runner.session_id = "sess-keep"
        runner._client = SimpleNamespace(disconnect=AsyncMock(), interrupt=AsyncMock())
        runner._connected = True
        runner._mcp_fingerprint = "fp-old"

        await runner.stop()
        assert runner.mcp_fingerprint == ""
        assert runner.session_id == "sess-keep"

        runner._client = SimpleNamespace(disconnect=AsyncMock(), interrupt=AsyncMock())
        runner._connected = True
        runner._mcp_fingerprint = "fp-old-2"

        await runner.cancel()
        assert runner.mcp_fingerprint == ""
        assert runner.session_id == "sess-keep"


class TestBotReaperWiring:
    def test_idle_reap_seconds_config(self, monkeypatch):
        from claude_tg.config import Config

        monkeypatch.delenv("CLAUDE_TG_IDLE_REAP_SECONDS", raising=False)
        assert Config().idle_reap_seconds == 1800

        monkeypatch.setenv("CLAUDE_TG_IDLE_REAP_SECONDS", "0")
        assert Config().idle_reap_seconds == 0

        monkeypatch.setenv("CLAUDE_TG_IDLE_REAP_SECONDS", "900")
        assert Config().idle_reap_seconds == 900

    @pytest.mark.asyncio
    async def test_watch_stale_sessions_invokes_reaper_and_cancels(self, tmp_path, monkeypatch):
        import asyncio
        from claude_tg.bot import ClaudeTelegramBot
        from claude_tg.config import Config

        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-token")
        monkeypatch.setenv("TELEGRAM_CHAT_ID", "123")
        monkeypatch.setenv("CLAUDE_WORK_DIR", str(tmp_path))
        monkeypatch.setenv("CLAUDE_TG_IDLE_REAP_SECONDS", "1234")
        bot = ClaudeTelegramBot(Config())

        called = asyncio.Event()
        calls: list[tuple[int, float]] = []

        async def fake_reap(sessions, *, idle_ttl=0.0, stale_grace=0.0):
            calls.append((idle_ttl, stale_grace))
            called.set()
            if len(calls) == 1:
                raise RuntimeError("transient error")
            return []

        with patch("claude_tg.bot_maintenance.reap_stale_or_idle_sessions", side_effect=fake_reap):
            task = asyncio.create_task(bot._watch_stale_sessions(interval=0.01))
            await asyncio.wait_for(called.wait(), timeout=1.0)
            await asyncio.sleep(0.03)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        assert len(calls) >= 2
        assert calls[0] == (1234, 30.0)

