"""Slash commands, built-in and from {work_dir}/commands/."""
import asyncio
import logging
import os
import sys

from telegram import Update
from telegram.ext import ContextTypes

from .message_chain import TOOL_MODES

logger = logging.getLogger(__name__)


class CommandsMixin:
    """Slash commands, built-in and from {work_dir}/commands/."""

    async def cmd_clear(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat = self._chat_for_update(update)
        if not chat:
            return
        stream = await self._interrupt_turn(chat) if chat.runner.is_processing else None
        await chat.runner.stop()
        self._forget_session(chat)
        if stream:
            await stream.finalize(cancelled=True)
        await update.message.reply_text("🆕 Session cleared.")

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
            await update.message.reply_text("⚠️ Claude is busy. Use /cancel first.")
            return
        chat.buffer.append("/compact")
        await self._process_now(context, chat)

    async def cmd_cost(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat = self._chat_for_update(update)
        if not chat:
            return
        await update.message.reply_text(
            f"💰 Session cost: ${chat.session_cost:.4f}"
        )

    async def cmd_cancel(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat = self._chat_for_update(update)
        if not chat:
            return
        if not chat.runner.is_processing:
            await update.message.reply_text("Nothing running.")
            return
        if stream := await self._interrupt_turn(chat):
            await stream.finalize(cancelled=True)
        await update.message.reply_text("🛑 Cancelled.")

    async def cmd_sa(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat = self._chat_for_update(update)
        if not chat:
            return
        question = " ".join(context.args).strip()
        if not question:
            await update.message.reply_text("Usage: /sa <question> — ask a subagent in parallel with the current work")
            return
        prompt = (
            "⚡ Parallel task for a subagent. Start a SEPARATE subagent "
            "(Task, subagent_type general-purpose) for the question below. Do NOT interrupt "
            "or wait for the current work, let it run in parallel. When the subagent returns, "
            "send its result as a separate message.\n\nQuestion: " + question
        )
        chat.buffer.append(prompt)
        await self._schedule_debounce(context, chat)
        await update.message.reply_text(f"🤖 Subagent started in parallel: {question[:60]}")

    async def cmd_model(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat = self._chat_for_update(update)
        if not chat:
            return
        if not context.args:
            current = chat.runner.model or "default"
            await update.message.reply_text(f"Current model: {current}\nUsage: /model <name>")
            return
        chat.runner.model = context.args[0]
        # Stop process so next run() starts with the new model
        if chat.runner.is_processing:
            if stream := await self._interrupt_turn(chat):
                await stream.finalize(cancelled=True)
        elif chat.runner.process_alive:
            await chat.runner.stop()
            chat.reset_deferred_done()
        await update.message.reply_text(f"Model set to: {chat.runner.model}")

    async def cmd_tools(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Show or set tool call output mode (compact / full / off)."""
        chat = self._chat_for_update(update)
        if not chat:
            return
        chat_id = chat.chat_id
        if not context.args:
            mode = self.get_tool_mode(chat_id)
            await update.message.reply_text(
                self._tools_selector_text(mode),
                reply_markup=self._tools_selector_keyboard(mode),
            )
            return
        arg = context.args[0].strip().lower()
        if arg not in TOOL_MODES:
            await update.message.reply_text(
                f"Unknown mode '{arg}'. Available: /tools [compact|full|off]"
            )
            return
        mode = self.set_tool_mode(chat_id, arg)
        if chat.stream is not None and hasattr(chat.stream, "set_tool_mode"):
            await chat.stream.set_tool_mode(mode, reply_markup=self._stream_keyboard(chat_id))
        await update.message.reply_text(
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
            await update.message.reply_text(
                f"Current effort: {current}\n"
                f"Usage: /effort <low|medium|high|xhigh|max|ultracode>"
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
            await update.message.reply_text(
                f"Unknown effort '{level}'. Choose: "
                + ", ".join(sorted(levels)) + ", ultracode"
            )
            return
        # Stop process so next run() starts with the new effort
        if chat.runner.is_processing:
            if stream := await self._interrupt_turn(chat):
                await stream.finalize(cancelled=True)
        elif chat.runner.process_alive:
            await chat.runner.stop()
            chat.reset_deferred_done()
        await update.message.reply_text(reply)

    async def cmd_restart(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat = self._chat_for_update(update)
        if not chat:
            return
        bot = getattr(context, "bot", None)
        await self._end_sessions(bot=bot)
        await self._stop_background()
        await self._bg_status.cleanup_message(bot=bot, timeout=2.0)
        try:
            await asyncio.wait_for(update.message.reply_text("🔄 Restarting bot..."), timeout=5.0)
        except Exception as e:  # everything is stopped by now, there is no way back
            logger.warning("Could not announce the restart: %r", e)
        os.environ["_CLAUDE_TG_RESTARTED"] = "1"
        os.environ["_CLAUDE_TG_RESTARTED_CHAT_ID"] = str(chat.chat_id)
        if chat.thread_id:
            os.environ["_CLAUDE_TG_RESTARTED_THREAD_ID"] = str(chat.thread_id)
        else:
            os.environ.pop("_CLAUDE_TG_RESTARTED_THREAD_ID", None)
        os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])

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
