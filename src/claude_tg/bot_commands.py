"""Slash commands, built-in and from {work_dir}/commands/."""
import asyncio
import logging
import os
import sys

from telegram import Update
from telegram.ext import ContextTypes

from . import __version__
from .message_chain import TOOL_MODES
from .message_context import _extract_thread_id
from .self_update import (
    format_redacted,
    get_installed_version,
    git_current_branch,
    git_fetch_tags,
    git_log_oneline,
    git_pull_ff_only,
    git_rev_parse,
    git_status_porcelain,
    is_installed_out_of_sync,
    read_pyproject_version,
    reinstall_package,
    resolve_repo_dir,
)

logger = logging.getLogger(__name__)


class CommandsMixin:
    """Slash commands, built-in and from {work_dir}/commands/."""

    async def _reply_to_chat(self, update: Update, context: ContextTypes.DEFAULT_TYPE, chat, text: str, **kwargs):
        """Reply in the chat's main topic when a main-chat command arrives from «All»/General."""
        msg = update.message
        if (
            chat.is_main
            and chat.thread_id
            and _extract_thread_id(msg, chat.chat_id) != chat.thread_id
            and getattr(context, "bot", None) is not None
        ):
            return await self._send_main_message(
                context.bot,
                chat.chat_id,
                text,
                thread_id=chat.thread_id,
                what="command reply",
                **kwargs,
            )
        return await msg.reply_text(text, **kwargs)

    async def cmd_clear(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat = self._chat_for_update(update)
        if not chat:
            return
        stream = await self._interrupt_turn(chat) if chat.runner.is_processing else None
        await chat.runner.stop()
        self._forget_session(chat)
        if stream:
            await stream.finalize(cancelled=True)
        await self._reply_to_chat(update, context, chat, "🆕 Session cleared.")

    @staticmethod
    async def _interrupt_turn(chat):
        """Stop the running turn. Returns its stream, for the caller to close as cancelled."""
        if not chat.runner.process_alive and chat.debounce_task:
            chat.debounce_task.cancel()  # Claude is still starting: there is nothing to interrupt yet
        await chat.runner.cancel()
        chat.reset_deferred_done()
        stream, chat.stream = chat.stream, None
        return stream

    async def cmd_compact(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat = self._chat_for_update(update)
        if not chat:
            return
        if chat.runner.is_processing:
            await self._reply_to_chat(update, context, chat, "⚠️ Claude is busy. Use /cancel first.")
            return
        chat.buffer.append("/compact")
        await self._process_now(context, chat)

    async def cmd_cost(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat = self._chat_for_update(update)
        if not chat:
            return
        await self._reply_to_chat(
            update,
            context,
            chat,
            f"💰 Session cost: ${chat.session_cost:.4f}",
        )

    async def cmd_cancel(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat = self._chat_for_update(update)
        if not chat:
            return
        if not chat.runner.is_processing:
            await self._reply_to_chat(update, context, chat, "Nothing running.")
            return
        if stream := await self._interrupt_turn(chat):
            await stream.finalize(cancelled=True)
        await self._reply_to_chat(update, context, chat, "🛑 Cancelled.")

    async def cmd_sa(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat = self._chat_for_update(update)
        if not chat:
            return
        question = " ".join(context.args).strip()
        if not question:
            await self._reply_to_chat(
                update,
                context,
                chat,
                "Usage: /sa <question> — ask a subagent in parallel with the current work",
            )
            return
        prompt = (
            "⚡ Parallel task for a subagent. Start a SEPARATE subagent "
            "(Task, subagent_type general-purpose) for the question below. Do NOT interrupt "
            "or wait for the current work, let it run in parallel. When the subagent returns, "
            "send its result as a separate message.\n\nQuestion: " + question
        )
        chat.buffer.append(prompt)
        await self._schedule_debounce(context, chat)
        await self._reply_to_chat(update, context, chat, f"🤖 Subagent started in parallel: {question[:60]}")

    async def cmd_model(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat = self._chat_for_update(update)
        if not chat:
            return
        if not context.args:
            current = chat.runner.model or "default"
            await self._reply_to_chat(
                update,
                context,
                chat,
                f"Current model: {current}\nUsage: /model <name>",
            )
            return
        chat.runner.model = context.args[0]
        # Stop process so next run() starts with the new model
        if chat.runner.is_processing:
            if stream := await self._interrupt_turn(chat):
                await stream.finalize(cancelled=True)
        elif chat.runner.process_alive:
            await chat.runner.stop()
            chat.reset_deferred_done()
        await self._reply_to_chat(update, context, chat, f"Model set to: {chat.runner.model}")

    async def cmd_tools(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Show or set tool call output mode (compact / full / off)."""
        chat = self._chat_for_update(update)
        if not chat:
            return
        chat_id = chat.chat_id
        if not context.args:
            mode = self.get_tool_mode(chat_id)
            await self._reply_to_chat(
                update,
                context,
                chat,
                self._tools_selector_text(mode),
                reply_markup=self._tools_selector_keyboard(mode),
            )
            return
        arg = context.args[0].strip().lower()
        if arg not in TOOL_MODES:
            await self._reply_to_chat(
                update,
                context,
                chat,
                f"Unknown mode '{arg}'. Available: /tools [compact|full|off]",
            )
            return
        mode = self.set_tool_mode(chat_id, arg)
        if chat.stream is not None and hasattr(chat.stream, "set_tool_mode"):
            await chat.stream.set_tool_mode(mode, reply_markup=self._stream_keyboard(chat_id))
        await self._reply_to_chat(
            update,
            context,
            chat,
            self._tools_selector_text(mode),
            reply_markup=self._tools_selector_keyboard(mode),
        )

    async def cmd_effort(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Set reasoning effort for the headless claude session."""
        chat = self._chat_for_update(update)
        if not chat:
            return
        levels = {"low", "medium", "high", "xhigh", "max"}
        if not context.args:
            current = "ultracode" if chat.runner.ultracode else (
                chat.runner.effort or "default (settings.json)")
            await self._reply_to_chat(
                update,
                context,
                chat,
                f"Current effort: {current}\n"
                f"Usage: /effort <low|medium|high|xhigh|max|ultracode>",
            )
            return
        level = context.args[0].lower()
        if level == "ultracode":
            chat.runner.ultracode = True
            chat.runner.effort = None
            reply = "Effort set to: ultracode (xhigh + dynamic workflows; applies on next message)"
        elif level in levels:
            chat.runner.ultracode = False
            chat.runner.effort = level
            reply = f"Effort set to: {level} (applies on next message)"
        else:
            await self._reply_to_chat(
                update,
                context,
                chat,
                f"Unknown effort '{level}'. Choose: "
                + ", ".join(sorted(levels)) + ", ultracode",
            )
            return
        # Stop process so next run() starts with the new effort
        if chat.runner.is_processing:
            if stream := await self._interrupt_turn(chat):
                await stream.finalize(cancelled=True)
        elif chat.runner.process_alive:
            await chat.runner.stop()
            chat.reset_deferred_done()
        await self._reply_to_chat(update, context, chat, reply)

    async def _restart_process(
        self,
        chat,
        bot,
        message,
        announcement: str = "🔄 Restarting bot...",
    ):
        """Gracefully stop sessions and background tasks, announce restart, and execv."""
        await self._end_sessions(bot=bot)
        await self._stop_background()
        await self._bg_status.cleanup_message(bot=bot, timeout=2.0)
        try:
            await asyncio.wait_for(message.reply_text(announcement), timeout=5.0)
        except Exception as e:  # everything is stopped by now, there is no way back
            logger.warning("Could not announce the restart: %r", e)
        os.environ["_CLAUDE_TG_RESTARTED"] = "1"
        os.environ["_CLAUDE_TG_RESTARTED_CHAT_ID"] = str(chat.chat_id)
        restart_tid = None if (chat.is_main and self._has_topics_enabled is False) else chat.thread_id
        if restart_tid:
            os.environ["_CLAUDE_TG_RESTARTED_THREAD_ID"] = str(restart_tid)
        else:
            os.environ.pop("_CLAUDE_TG_RESTARTED_THREAD_ID", None)
        os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])

    async def cmd_restart(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat = self._chat_for_update(update)
        if not chat:
            return
        bot = getattr(context, "bot", None)
        await self._restart_process(chat, bot, update.message)

    def _get_update_lock(self) -> asyncio.Lock:
        lock = getattr(self, "_update_lock", None)
        if lock is None:
            lock = asyncio.Lock()
            self._update_lock = lock
        return lock

    async def cmd_update(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Pull the latest claude-tg update, reinstall, and restart cleanly."""
        chat = self._chat_for_update(update)
        if not chat:
            return

        args = [a.strip().lower() for a in (getattr(context, "args", None) or []) if a.strip()]
        check_only = False
        force = False
        for arg in args:
            if arg == "check":
                check_only = True
            elif arg in ("force", "--force"):
                force = True
            else:
                await update.message.reply_text(
                    f"Unknown option '{arg}'. Usage: /update [check|force]"
                )
                return

        if check_only and force:
            await update.message.reply_text("Usage: /update [check|force]")
            return

        lock = self._get_update_lock()
        if lock.locked():
            await update.message.reply_text("⏳ An update is already in progress.")
            return

        async with lock:
            await self._run_self_update(update, context, chat, check_only=check_only, force=force)

    async def _run_self_update(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
        chat,
        *,
        check_only: bool,
        force: bool,
    ):
        configured = getattr(self.config, "repo_dir", None)
        repo_dir = resolve_repo_dir(configured)
        if repo_dir is None:
            await update.message.reply_text(
                "❌ Could not locate the claude-tg git repository.\n"
                "Set CLAUDE_TG_REPO_DIR to your local checkout path, or update manually."
            )
            return

        current_version = __version__
        try:
            branch = await git_current_branch(repo_dir)
            head_res = await git_rev_parse(repo_dir, "HEAD", short=True)
            if not head_res.ok:
                await update.message.reply_text(
                    f"❌ Failed to read current commit:\n{format_redacted(head_res.error_text)}"
                )
                return
            old_commit = head_res.stdout.strip()

            status_res = await git_status_porcelain(repo_dir)
            if not status_res.ok:
                await update.message.reply_text(
                    f"❌ Failed to check git status:\n{format_redacted(status_res.error_text)}"
                )
                return
            dirty_output = status_res.stdout.strip()

            if check_only:
                fetch_res = await git_fetch_tags(repo_dir)
                if not fetch_res.ok:
                    await update.message.reply_text(
                        f"❌ git fetch failed:\n{format_redacted(fetch_res.error_text)}"
                    )
                    return
                upstream_res = await git_rev_parse(repo_dir, "@{u}", short=True)
                if not upstream_res.ok:
                    await update.message.reply_text(
                        f"⚠️ No upstream branch configured for {branch} ({old_commit}).\n"
                        f"{format_redacted(upstream_res.error_text)}"
                    )
                    return
                upstream_commit = upstream_res.stdout.strip()
                dirty_note = "\n⚠️ Working tree has local changes." if dirty_output else ""
                if upstream_commit == old_commit:
                    if is_installed_out_of_sync(repo_dir):
                        await update.message.reply_text(
                            f"🆕 Installed package is out of sync with {branch} ({old_commit}).\n"
                            f"Run /update to reinstall.{dirty_note}"
                        )
                        return
                    await update.message.reply_text(
                        f"✅ Already up to date (v{current_version}, {old_commit} on {branch}).{dirty_note}"
                    )
                    return
                changes = await git_log_oneline(repo_dir, old_commit, "@{u}")
                if not changes:
                    await update.message.reply_text(
                        f"ℹ️ Local branch {branch} ({old_commit}) differs from upstream ({upstream_commit}).{dirty_note}"
                    )
                    return
                await update.message.reply_text(
                    f"🆕 Update available on {branch} ({old_commit}..{upstream_commit}):\n"
                    f"{changes}\n\n"
                    f"Run /update to install.{dirty_note}"
                )
                return

            if dirty_output:
                await update.message.reply_text(
                    "❌ Working tree has uncommitted changes; aborting update so local changes are not clobbered:\n"
                    f"{format_redacted(dirty_output)}"
                )
                return

            fetch_res = await git_fetch_tags(repo_dir)
            if not fetch_res.ok:
                await update.message.reply_text(
                    f"❌ git fetch failed:\n{format_redacted(fetch_res.error_text)}"
                )
                return

            pull_res = await git_pull_ff_only(repo_dir)
            if not pull_res.ok:
                await update.message.reply_text(
                    f"❌ git pull --ff-only failed (branch may have diverged):\n"
                    f"{format_redacted(pull_res.error_text)}"
                )
                return

            new_head_res = await git_rev_parse(repo_dir, "HEAD", short=True)
            if not new_head_res.ok:
                await update.message.reply_text(
                    f"❌ Failed to read updated commit:\n{format_redacted(new_head_res.error_text)}"
                )
                return
            new_commit = new_head_res.stdout.strip()

            out_of_sync = new_commit == old_commit and not force and is_installed_out_of_sync(repo_dir)
            if new_commit == old_commit and not force and not out_of_sync:
                await update.message.reply_text(
                    f"✅ Already up to date (v{current_version}, {old_commit} on {branch})."
                )
                return

            ok, method, detail = await reinstall_package(repo_dir)
            if not ok:
                await update.message.reply_text(
                    f"❌ Package reinstall failed ({method}):\n{detail}"
                )
                return

            new_version = read_pyproject_version(repo_dir) or get_installed_version() or current_version
            if new_commit != old_commit:
                changes = await git_log_oneline(repo_dir, old_commit, new_commit)
                version_label = (
                    f"v{current_version} → v{new_version}"
                    if new_version != current_version
                    else f"v{new_version}"
                )
                header = f"🔄 Updated {version_label} ({old_commit}..{new_commit} on {branch})"
                body = f"\n{changes}" if changes else ""
            else:
                reason = "forced" if force else "installed package was out of sync"
                header = f"🔄 Reinstalled v{new_version} ({new_commit} on {branch}, {reason})"
                body = ""

            announcement = f"{header} via {method}.{body}\nRestarting bot..."
            if len(announcement) > 4000:
                announcement = announcement[:3980].rstrip() + "\n…\nRestarting bot..."

            bot = getattr(context, "bot", None)
            await self._restart_process(chat, bot, update.message, announcement=announcement)
        except asyncio.TimeoutError:
            await update.message.reply_text("⏱ Update command timed out.")
        except Exception as e:
            logger.exception("Self-update failed")
            await update.message.reply_text(
                f"❌ Update failed: {format_redacted(str(e))}"
            )

    # --- Custom commands (from {work_dir}/commands/ directory) ---

    async def _handle_custom_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Run a script from commands/ directory and send output to Telegram."""
        if not self._is_authorized(update):
            return

        cmd = update.message.text.split()[0].lstrip("/")
        args = update.message.text.split()[1:]
        script = self._custom_commands.get(cmd)
        logger.info("Custom command /%s -> %s", cmd, script)
        if not script:
            return

        try:
            proc = await asyncio.create_subprocess_exec(
                script, *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=self.config.work_dir,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=30)
        except asyncio.TimeoutError:
            await update.message.reply_text(f"⏱ /{cmd} timed out (30s)")
            return
        except Exception as e:
            await update.message.reply_text(f"❌ /{cmd} error: {str(e)[:200]}")
            return

        output = stdout.decode(errors="replace")
        lines = output.split("\n")
        text_lines = []
        photos = []

        for line in lines:
            if line.startswith("PHOTO:"):
                photos.append(line[6:].strip())
            else:
                text_lines.append(line)

        text = "\n".join(text_lines).strip()
        logger.info("Custom command /%s rc=%s out=%d err=%d", cmd, proc.returncode, len(text), len(stderr))
        if not text and not photos:
            # Empty output used to be dropped silently and looked like "nothing came back".
            err = stderr.decode(errors="replace").strip()[-800:]
            text = f"⚠️ /{cmd}: empty output (rc={proc.returncode})" + (f"\n{err}" if err else "")
        if text:
            # Split into 4096-char chunks for Telegram limit
            for i in range(0, len(text), 4096):
                await update.message.reply_text(text[i : i + 4096])

        for photo_path in photos:
            if os.path.isfile(photo_path):
                with open(photo_path, "rb") as f:
                    await update.message.reply_photo(photo=f)

    def _discover_custom_commands(self) -> dict[str, str]:
        """Scan {work_dir}/commands/ for executable scripts."""
        cmd_dir = os.path.join(self.config.work_dir, "commands")
        commands = {}
        if not os.path.isdir(cmd_dir):
            return commands
        for entry in sorted(os.listdir(cmd_dir)):
            path = os.path.join(cmd_dir, entry)
            if not os.path.isfile(path) or not os.access(path, os.X_OK):
                continue
            name = entry.split(".")[0]
            if name and name not in commands:
                commands[name] = path
        if commands:
            logger.info("Custom commands: %s", ", ".join(f"/{k}" for k in commands))
        return commands
