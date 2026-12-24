"""Background upkeep: SDK auto-update and idle session reaping."""
import asyncio
import logging
import os
import signal
import time

from .mcp_sync import reap_stale_or_idle_sessions
from .tg_send import with_retry
from .update_guard import UpdateGuard
from .updater import (
    UpdatePostponed,
    UpdateRejected,
    VerifiedUpdate,
    apply_update,
    check_for_update,
    drop_cached_versions,
    remove_trial,
    verify_update,
)

logger = logging.getLogger(__name__)

# A new SDK version is kept once the bot has run on it for this long
_CONFIRM_UPDATE_AFTER = 120.0


class MaintenanceMixin:
    """Background upkeep: SDK auto-update and idle session reaping."""

    _checked_version: str = ""  # the last version that was tried
    _verified_update: VerifiedUpdate | None = None  # passed its check, waits for the bot to be idle
    _sending_update_notices: bool = False

    def _can_update_claude_now(self, idle_grace: float = 300.0) -> bool:
        now = time.time()
        for chat in self._all_sessions():
            if (
                chat.runner.is_processing
                or chat.runner.has_active_background_tasks()
                or chat.buffer
                or chat.buffer_photos
                or chat.buffer_docs
                or chat.buffer_triggers
                or chat.runner.has_pending_events()
            ):
                return False
            if chat.runner.process_alive and (now - chat.last_activity) < idle_grace:
                return False
        return True

    async def _verify_claude_update(self, check) -> str:
        """Try the new version in a throwaway environment. Slow, but holds no locks."""
        old, new = check.current_version, check.latest_version
        if self._checked_version != new:
            await drop_cached_versions()
            self._checked_version = new
        logger.info("Checking claude-agent-sdk %s before the update from %s", new, old)
        started = time.monotonic()
        try:
            self._verified_update = await verify_update(check, self.config.work_dir)
        except UpdatePostponed as e:
            logger.warning("Could not check claude-agent-sdk %s, will try again later: %s", new, e)
            return "postponed"
        except UpdateRejected as e:
            logger.warning("claude-agent-sdk %s failed its check, staying on %s: %s", new, old, e)
            UpdateGuard(self.config.work_dir).skip(old, new, str(e))
            await self._send_update_notices()
            return "skipped"
        logger.info("claude-agent-sdk %s passed its check in %.0f s", new, time.monotonic() - started)
        return "verified"

    async def _run_claude_update_cycle(self, idle_grace: float = 300.0) -> str:
        """Check for a newer Claude Code CLI, try it out and install it when idle."""
        from contextlib import AsyncExitStack

        guard = UpdateGuard(self.config.work_dir)
        await self._send_update_notices()
        pending = guard.pending
        if pending:
            # Not confirmed yet, or a failed install that could not be undone
            if pending.get("installing"):
                await asyncio.to_thread(guard.roll_back, "the install failed")
            return "retry"

        check = await check_for_update()
        if check is None or guard.is_skipped(check.latest_version):
            return "up_to_date"

        verified = self._verified_update
        if verified is None or verified.new_version != check.latest_version:
            self._verified_update = None
            status = await self._verify_claude_update(check)
            if status != "verified":
                return status

        if not self._can_update_claude_now(idle_grace=idle_grace):
            logger.info(
                "Claude Code update available (%s -> %s), waiting for idle",
                check.current_version or "?",
                check.latest_version or "latest",
            )
            return "retry"

        chats = sorted(self._all_sessions(), key=lambda c: (c.chat_id, c.thread_id or 0))
        async with AsyncExitStack() as stack:
            for c in chats:
                await stack.enter_async_context(c.runner.start_lock)
            if not self._can_update_claude_now(idle_grace=idle_grace):
                return "retry"
            for c in chats:
                if c.runner.process_alive:
                    logger.info(
                        "Stopping idle Claude process before CLI update (chat=%s, session_id=%s)",
                        c.chat_id,
                        c.runner.session_id,
                    )
                    await c.runner.stop()
            verified, self._verified_update = self._verified_update, None
            result = await apply_update(verified, self.config.work_dir)

        if result.error:
            logger.warning("Claude Code auto-update failed: %s", result.error)
            return "error"

        if result.updated:
            logger.info("claude-agent-sdk auto-updated: %s -> %s", result.old_version, result.new_version)
            await self._notify_update(
                f"⬆️ claude-agent-sdk updated: {result.old_version} → {result.new_version} (restarting…)",
                max_wait=10.0,
            )
            return "updated"

        return "up_to_date"

    async def _notify_update(self, text: str, max_wait: float = 60.0) -> bool:
        """Tell the user about an update, without sound. True when that is done or not wanted."""
        if not self.config.claude_update_notify:
            return True
        if not self._app:
            return False
        try:
            await with_retry(
                lambda: self._app.bot.send_message(
                    chat_id=self.config.chat_id,
                    text=text,
                    disable_notification=True,
                ),
                what="update notice",
                max_wait=max_wait,
            )
        except Exception as e:
            logger.warning("Failed to send update notification: %s", e)
            return False
        self.conversation_log.log_direct(text, chat_id=self.config.chat_id)
        return True

    async def _send_update_notices(self) -> None:
        """Deliver what a skipped version or a rollback left for the user, each notice once."""
        if self._sending_update_notices:
            return
        self._sending_update_notices = True
        try:
            guard = UpdateGuard(self.config.work_dir)
            for text in guard.notices:
                if await self._notify_update(text):
                    guard.notice_done(text)
        finally:
            self._sending_update_notices = False

    async def _confirm_update_when_healthy(self):
        """Mark a freshly installed SDK version as good once the bot has run on it for a while."""
        guard = UpdateGuard(self.config.work_dir)
        await asyncio.to_thread(remove_trial, self.config.work_dir)
        await self._send_update_notices()
        while guard.pending:
            await asyncio.sleep(_CONFIRM_UPDATE_AFTER)
            try:
                guard.confirm()
            except OSError as e:
                logger.warning("Could not confirm the claude-agent-sdk update: %s", e)

    async def _watch_claude_updates(self):
        """Periodically check for and install claude-agent-sdk updates."""
        interval = self.config.claude_update_interval
        if interval <= 0:
            return
        await asyncio.sleep(min(30, interval))
        while True:
            next_sleep = interval
            try:
                status = await self._run_claude_update_cycle()
                if status == "retry":
                    next_sleep = min(60, interval)
                elif status == "updated":
                    logger.info("Restarting claude-tg to load updated claude-agent-sdk")
                    await asyncio.sleep(1.0)
                    os.kill(os.getpid(), signal.SIGTERM)
                    return
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("claude-agent-sdk auto-updater error")
            await asyncio.sleep(next_sleep)

    async def _watch_stale_sessions(self, interval: float = 60.0):
        """Periodically stop idle sessions with a stale MCP server or an expired idle TTL."""
        while not self._shutting_down:
            try:
                await asyncio.sleep(interval)
                if self._shutting_down:
                    break
                await reap_stale_or_idle_sessions(
                    self._all_sessions(),
                    idle_ttl=self.config.idle_reap_seconds,
                    stale_grace=30.0,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Stale/idle session reaper error")
