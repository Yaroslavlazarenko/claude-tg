"""Background upkeep: SDK auto-update and idle session reaping."""
import asyncio
import logging
import os
import signal
import time

from .mcp_sync import reap_stale_or_idle_sessions
from .updater import apply_update, check_for_update

logger = logging.getLogger(__name__)


class MaintenanceMixin:
    """Background upkeep: SDK auto-update and idle session reaping."""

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

    async def _run_claude_update_cycle(self, idle_grace: float = 300.0) -> str:
        """Check for a newer Claude Code CLI and install it when idle."""
        from contextlib import AsyncExitStack

        check = await check_for_update()
        if check is None:
            return "up_to_date"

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
            result = await apply_update(check)

        if result.error:
            logger.warning("Claude Code auto-update failed: %s", result.error)
            return "error"

        if result.updated:
            logger.info("claude-agent-sdk auto-updated: %s -> %s", result.old_version, result.new_version)
            if self.config.claude_update_notify and self._app:
                msg = f"⬆️ claude-agent-sdk updated: {result.old_version} → {result.new_version} (restarting…)"
                try:
                    await self._app.bot.send_message(
                        chat_id=self.config.chat_id,
                        text=msg,
                        disable_notification=True,
                    )
                    self.conversation_log.log_direct(msg, chat_id=self.config.chat_id)
                except Exception as e:
                    logger.warning("Failed to send update notification: %s", e)
            return "updated"

        return "up_to_date"

    async def _confirm_update_when_healthy(self):
        """Mark a freshly installed SDK version as good once the bot has run on it for a while."""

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
