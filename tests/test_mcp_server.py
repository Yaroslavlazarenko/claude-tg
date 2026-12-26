"""Tests for the MCP server send_telegram_file tool."""
import os
from pathlib import Path
import asyncio
from unittest.mock import AsyncMock, patch, MagicMock

import pytest

from claude_tg.mcp_server import send_telegram_file


@pytest.fixture
def tmp_file(tmp_path):
    f = tmp_path / "test.txt"
    f.write_text("hello world")
    return f


def _mock_bot():
    mock = MagicMock()
    mock.send_document = AsyncMock()
    mock.__aenter__ = AsyncMock(return_value=mock)
    mock.__aexit__ = AsyncMock(return_value=False)
    return mock


class TestSendTelegramFile:
    def test_missing_token(self):
        env = {"TELEGRAM_BOT_TOKEN": "", "TELEGRAM_CHAT_ID": "123"}
        with patch.dict(os.environ, env, clear=False):
            result = asyncio.run(send_telegram_file("/tmp/x.txt"))
        assert "Error" in result
        assert "TELEGRAM_BOT_TOKEN" in result

    def test_missing_chat_id(self):
        env = {"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": ""}
        with patch.dict(os.environ, env, clear=False):
            result = asyncio.run(send_telegram_file("/tmp/x.txt"))
        assert "Error" in result

    def test_file_not_found(self):
        env = {"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "123"}
        with patch.dict(os.environ, env, clear=False):
            result = asyncio.run(send_telegram_file("/nonexistent/file.txt"))
        assert "File not found" in result

    def test_successful_send(self, tmp_file):
        env = {"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "123"}
        mock_bot = _mock_bot()

        with patch.dict(os.environ, env, clear=False), \
             patch("telegram.Bot", return_value=mock_bot) as mock_cls:
            result = asyncio.run(send_telegram_file(str(tmp_file), caption="test"))

        mock_cls.assert_called_once_with(token="tok")
        mock_bot.send_document.assert_called_once()
        call_kwargs = mock_bot.send_document.call_args[1]
        assert call_kwargs["chat_id"] == 123
        assert call_kwargs["filename"] == "test.txt"
        assert call_kwargs["caption"] == "test"
        assert "sent to Telegram" in result

    def test_temp_file_deleted_by_default(self, tmp_file):
        """temp_file=True (default) deletes file after sending."""
        env = {"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "123"}
        mock_bot = _mock_bot()

        with patch.dict(os.environ, env, clear=False), \
             patch("telegram.Bot", return_value=mock_bot):
            asyncio.run(send_telegram_file(str(tmp_file)))

        assert not tmp_file.exists()

    def test_project_file_preserved(self, tmp_file):
        """temp_file=False preserves the file."""
        env = {"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "123"}
        mock_bot = _mock_bot()

        with patch.dict(os.environ, env, clear=False), \
             patch("telegram.Bot", return_value=mock_bot):
            asyncio.run(send_telegram_file(str(tmp_file), temp_file=False))

        assert tmp_file.exists()

    def test_send_without_caption(self, tmp_file):
        env = {"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "123"}
        mock_bot = _mock_bot()

        with patch.dict(os.environ, env, clear=False), \
             patch("telegram.Bot", return_value=mock_bot):
            result = asyncio.run(send_telegram_file(str(tmp_file)))

        call_kwargs = mock_bot.send_document.call_args[1]
        assert call_kwargs["caption"] is None
        assert "sent to Telegram" in result

    def test_telegram_error(self, tmp_file):
        env = {"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "123"}
        mock_bot = _mock_bot()
        mock_bot.send_document = AsyncMock(side_effect=Exception("API error"))

        with patch.dict(os.environ, env, clear=False), \
             patch("telegram.Bot", return_value=mock_bot):
            with pytest.raises(Exception, match="API error"):
                asyncio.run(send_telegram_file(str(tmp_file)))

    def test_sends_message_thread_id_when_in_topic(self, tmp_file):
        env = {"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "-100123", "TELEGRAM_THREAD_ID": "42"}
        mock_bot = _mock_bot()

        with patch.dict(os.environ, env, clear=False), \
             patch("telegram.Bot", return_value=mock_bot):
            asyncio.run(send_telegram_file(str(tmp_file)))

        call_kwargs = mock_bot.send_document.call_args[1]
        assert call_kwargs["message_thread_id"] == 42

    def test_omits_message_thread_id_for_general_topic(self, tmp_file):
        env = {"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "-100123", "TELEGRAM_THREAD_ID": "1"}
        mock_bot = _mock_bot()

        with patch.dict(os.environ, env, clear=False), \
             patch("telegram.Bot", return_value=mock_bot):
            asyncio.run(send_telegram_file(str(tmp_file)))

        call_kwargs = mock_bot.send_document.call_args[1]
        assert "message_thread_id" not in call_kwargs


class TestThreadIdAndChatIdPropagation:
    def test_send_telegram_message_passes_thread_id(self, tmp_path):
        from claude_tg.mcp_server import send_telegram_message

        mock_bot = MagicMock()
        mock_bot.do_api_request = AsyncMock(side_effect=Exception("no rich"))
        mock_bot.send_message = AsyncMock()
        mock_bot.__aenter__ = AsyncMock(return_value=mock_bot)
        mock_bot.__aexit__ = AsyncMock(return_value=False)

        env = {
            "TELEGRAM_BOT_TOKEN": "tok",
            "TELEGRAM_CHAT_ID": "-100123",
            "TELEGRAM_THREAD_ID": "55",
            "CLAUDE_WORK_DIR": str(tmp_path),
        }
        with patch.dict(os.environ, env, clear=False), \
             patch("telegram.Bot", return_value=mock_bot):
            res = asyncio.run(send_telegram_message("hello topic"))

        assert "Message sent" in res
        assert mock_bot.send_message.call_args.kwargs["message_thread_id"] == 55
        # _send_rich also got message_thread_id
        assert mock_bot.do_api_request.call_args.kwargs["api_kwargs"]["message_thread_id"] == 55

    def test_send_telegram_widget_passes_thread_id(self, tmp_path):
        from claude_tg.mcp_server import send_telegram_widget

        html_file = tmp_path / "w.html"
        html_file.write_text("<h1>hi</h1>")
        mock_bot = MagicMock()
        mock_bot.do_api_request = AsyncMock()
        mock_bot.__aenter__ = AsyncMock(return_value=mock_bot)
        mock_bot.__aexit__ = AsyncMock(return_value=False)

        env = {
            "TELEGRAM_BOT_TOKEN": "tok",
            "TELEGRAM_CHAT_ID": "-100123",
            "TELEGRAM_THREAD_ID": "77",
            "CLAUDE_WORK_DIR": str(tmp_path),
        }
        with patch.dict(os.environ, env, clear=False), \
             patch("telegram.Bot", return_value=mock_bot):
            res = asyncio.run(send_telegram_widget(str(html_file)))

        assert "Widget sent" in res
        assert mock_bot.do_api_request.call_args.kwargs["api_kwargs"]["message_thread_id"] == 77

    def test_ask_user_with_buttons_passes_thread_id(self, tmp_path):
        from claude_tg.mcp_server import ask_user_with_buttons

        mock_bot = MagicMock()
        mock_bot.send_message = AsyncMock()
        mock_bot.__aenter__ = AsyncMock(return_value=mock_bot)
        mock_bot.__aexit__ = AsyncMock(return_value=False)

        env = {
            "TELEGRAM_BOT_TOKEN": "tok",
            "TELEGRAM_CHAT_ID": "-100123",
            "TELEGRAM_THREAD_ID": "88",
            "CLAUDE_WORK_DIR": str(tmp_path),
        }
        with patch.dict(os.environ, env, clear=False), \
             patch("telegram.Bot", return_value=mock_bot):
            res = asyncio.run(ask_user_with_buttons("Pick one", ["A", "B"], timeout=0))

        assert "timeout" in res.lower()
        assert mock_bot.send_message.call_args.kwargs["message_thread_id"] == 88

    def test_ask_user_with_buttons_falls_back_on_topic_gone_and_cleans_queue_on_error(self, tmp_path):
        from telegram.error import BadRequest
        from claude_tg.mcp_server import ask_user_with_buttons

        mock_bot = MagicMock()
        mock_bot.send_message = AsyncMock(side_effect=[BadRequest("Message thread not found"), MagicMock()])
        mock_bot.__aenter__ = AsyncMock(return_value=mock_bot)
        mock_bot.__aexit__ = AsyncMock(return_value=False)

        env = {
            "TELEGRAM_BOT_TOKEN": "tok",
            "TELEGRAM_CHAT_ID": "964804554",
            "TELEGRAM_THREAD_ID": "1873763",
            "CLAUDE_WORK_DIR": str(tmp_path),
        }
        with patch.dict(os.environ, env, clear=False), \
             patch("telegram.Bot", return_value=mock_bot):
            res = asyncio.run(ask_user_with_buttons("Pick one", ["A", "B"], timeout=0))

        assert "timeout" in res.lower()
        assert mock_bot.send_message.await_count == 2
        assert "message_thread_id" not in mock_bot.send_message.call_args_list[1].kwargs

        # Non-recoverable send failure removes the orphaned queue file
        mock_bot_fail = MagicMock()
        mock_bot_fail.send_message = AsyncMock(side_effect=BadRequest("Chat not found"))
        mock_bot_fail.__aenter__ = AsyncMock(return_value=mock_bot_fail)
        mock_bot_fail.__aexit__ = AsyncMock(return_value=False)
        with patch.dict(os.environ, env, clear=False), \
             patch("telegram.Bot", return_value=mock_bot_fail):
            with pytest.raises(BadRequest, match="Chat not found"):
                asyncio.run(ask_user_with_buttons("Pick one", ["A", "B"], timeout=0))

        assert list((tmp_path / "data" / "asking_queue").glob("*.json")) == []

    def test_task_api_tools_include_chat_id(self):
        from claude_tg.mcp_server import close_task, get_task_status, message_task, set_task_status

        env = {"TELEGRAM_CHAT_ID": "-100999", "TELEGRAM_THREAD_ID": "12"}
        with patch.dict(os.environ, env, clear=False), \
             patch("claude_tg.mcp_server._task_api_request_sync", return_value="{}") as req:
            asyncio.run(get_task_status(12))
            assert req.call_args.args == ("GET", "/tasks/12?chat_id=-100999")

            asyncio.run(message_task(12, "ping"))
            assert req.call_args.args == ("POST", "/tasks/12/message", {"message": "ping", "chat_id": -100999})

            asyncio.run(set_task_status("done", "ok"))
            assert req.call_args.args == ("POST", "/tasks/12/status", {"status": "done", "summary": "ok", "chat_id": -100999})

            asyncio.run(close_task(12))
            assert req.call_args.args == ("POST", "/tasks/12/close", {"chat_id": -100999})

            asyncio.run(close_task(12, delete=False))
            assert req.call_args.args == ("POST", "/tasks/12/close", {"chat_id": -100999, "delete": False})

            asyncio.run(close_task(12, include_events=True))
            assert req.call_args.args == ("POST", "/tasks/12/close", {"chat_id": -100999, "include_events": True})

    def test_create_task_forwards_private_chat_id(self):
        from claude_tg.mcp_server import create_task

        env = {"TELEGRAM_CHAT_ID": "964804554"}
        with patch.dict(os.environ, env, clear=False), \
             patch("claude_tg.mcp_server._task_api_request_sync", return_value="{}") as req:
            asyncio.run(create_task("DM task", "Do work"))
            assert req.call_args.args == (
                "POST",
                "/tasks",
                {"title": "DM task", "prompt": "Do work", "chat_id": 964804554},
            )

    def test_set_task_status_uses_claude_tg_task_id_without_thread_id(self):
        from claude_tg.mcp_server import set_task_status

        env = {
            "TELEGRAM_CHAT_ID": "964804554",
            "CLAUDE_TG_IS_TASK": "1",
            "CLAUDE_TG_TASK_ID": "900000001",
        }
        with patch.dict(os.environ, env, clear=True), \
             patch("claude_tg.mcp_server._task_api_request_sync", return_value="{}") as req:
            asyncio.run(set_task_status("needs_input", "Which option?"))
            assert req.call_args.args == (
                "POST",
                "/tasks/900000001/status",
                {"status": "needs_input", "summary": "Which option?", "chat_id": 964804554},
            )

    def test_send_telegram_message_omits_thread_id_for_headless_task(self, tmp_path):
        from claude_tg.mcp_server import send_telegram_message

        mock_bot = MagicMock()
        mock_bot.do_api_request = AsyncMock(side_effect=Exception("no rich"))
        mock_bot.send_message = AsyncMock()
        mock_bot.__aenter__ = AsyncMock(return_value=mock_bot)
        mock_bot.__aexit__ = AsyncMock(return_value=False)

        env = {
            "TELEGRAM_BOT_TOKEN": "tok",
            "TELEGRAM_CHAT_ID": "964804554",
            "CLAUDE_TG_IS_TASK": "1",
            "CLAUDE_TG_TASK_ID": "900000001",
            "CLAUDE_WORK_DIR": str(tmp_path),
        }
        with patch.dict(os.environ, env, clear=True), \
             patch("telegram.Bot", return_value=mock_bot):
            res = asyncio.run(send_telegram_message("hello"))

        assert "Message sent" in res
        assert "message_thread_id" not in mock_bot.send_message.call_args.kwargs
        assert "message_thread_id" not in mock_bot.do_api_request.call_args.kwargs["api_kwargs"]


class TestRedownload:
    @pytest.mark.parametrize("filename, file_path, expected", [
        ("report.pdf", "documents/file_1.pdf", "report.pdf"),
        (None, "documents/file_1.pdf", "file_1.pdf"),
        ("../../.bashrc", None, ".bashrc"),
        ("/etc/cron.d/job", None, "job"),
        ("reports/../..", None, "file_BQACAgIAAxkB"),
        ("..", None, "file_BQACAgIAAxkB"),
        (".", None, "file_BQACAgIAAxkB"),
        (None, None, "file_BQACAgIAAxkB"),
    ])
    def test_file_always_lands_in_the_uploads_dir(self, tmp_path, filename, file_path, expected):
        from claude_tg.mcp_server import redownload_telegram_file

        tg_file = MagicMock(file_path=file_path, download_to_drive=AsyncMock())
        mock_bot = _mock_bot()
        mock_bot.get_file = AsyncMock(return_value=tg_file)
        env = {"TELEGRAM_BOT_TOKEN": "tok", "CLAUDE_WORK_DIR": str(tmp_path)}

        with patch.dict(os.environ, env, clear=False), patch("telegram.Bot", return_value=mock_bot):
            results = [asyncio.run(redownload_telegram_file("BQACAgIAAxkBAAIB", filename)) for _ in range(2)]

        paths = [Path(call.args[0]) for call in tg_file.download_to_drive.await_args_list]
        assert results == [f"Downloaded to {p}" for p in paths]
        assert [p.name for p in paths] == [expected] * 2
        # Below the folder that the bot cleans up, and not in each other's way
        assert {p.parent.parent for p in paths} == {tmp_path / "claude-tg-uploads"}
        assert paths[0] != paths[1]
