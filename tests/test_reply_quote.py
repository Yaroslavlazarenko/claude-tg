"""Tests for Telegram reply_to_message, TextQuote, and external_reply extraction."""
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram import Update

from claude_tg.bot import ClaudeTelegramBot
from claude_tg.message_context import _format_reply_context
from claude_tg.config import Config


def _make_update(msg_extra: dict, *, chat_id: int = 123, chat_type: str = "private") -> Update:
    payload = {
        "update_id": 1,
        "message": {
            "message_id": 100,
            "date": 1766509800,
            "chat": {"id": chat_id, "type": chat_type},
            "from": {"id": 123, "is_bot": False, "first_name": "Dan"},
            **msg_extra,
        },
    }
    return Update.de_json(payload, None)


def _make_bot(tmp_path) -> ClaudeTelegramBot:
    cfg = Config()
    cfg.bot_token = "tok"
    cfg.chat_id = 123
    cfg.allowed_chat_ids = [123, -100555]
    cfg.work_dir = str(tmp_path)
    cfg.groq_api_key = "groq-key"
    bot = ClaudeTelegramBot(cfg)
    bot._bot_id = 999
    bot._schedule_debounce = AsyncMock()
    return bot


class TestFormatReplyContext:
    def test_reply_to_bot_message_text_by_bot_id(self):
        u = _make_update({
            "text": "Do step 2",
            "reply_to_message": {
                "message_id": 50,
                "date": 1766509700,
                "chat": {"id": 123, "type": "private"},
                "from": {"id": 999, "is_bot": True, "first_name": "ClaudeBot", "username": "claude_bot"},
                "text": "1. Read file\n2. Edit file",
            },
        })
        ctx = _format_reply_context(u.message, bot_id=999)
        assert ctx == "[Replying to your previous message:\n1. Read file\n2. Edit file]"

    def test_reply_to_other_bot_uses_bot_name_when_bot_id_known(self):
        u = _make_update({
            "text": "Check this",
            "reply_to_message": {
                "message_id": 51,
                "date": 1766509700,
                "chat": {"id": 123, "type": "private"},
                "from": {"id": 888, "is_bot": True, "first_name": "Helper", "username": "helper_bot"},
                "text": "Alert: disk 90%",
            },
        })
        ctx = _format_reply_context(u.message, bot_id=999)
        assert ctx == "[Replying to Helper (@helper_bot):\nAlert: disk 90%]"

    def test_reply_to_user_message_with_photo_and_caption(self):
        u = _make_update({
            "text": "What is this error?",
            "reply_to_message": {
                "message_id": 52,
                "date": 1766509700,
                "chat": {"id": -100555, "type": "supergroup"},
                "from": {"id": 456, "is_bot": False, "first_name": "Alice", "last_name": "Kim", "username": "alicek"},
                "photo": [{"file_id": "p1", "file_unique_id": "pu1", "width": 800, "height": 600}],
                "caption": "Crash log screenshot",
            },
        }, chat_id=-100555, chat_type="supergroup")
        ctx = _format_reply_context(u.message, bot_id=999)
        assert ctx == "[Replying to Alice Kim (@alicek) (photo):\nCrash log screenshot]"

    def test_reply_to_document_and_other_media_without_caption(self):
        u_doc = _make_update({
            "text": "Parse this",
            "reply_to_message": {
                "message_id": 53,
                "date": 1766509700,
                "chat": {"id": 123, "type": "private"},
                "from": {"id": 999, "is_bot": True, "first_name": "ClaudeBot"},
                "document": {"file_id": "d1", "file_unique_id": "du1", "file_name": "report.pdf"},
            },
        })
        assert _format_reply_context(u_doc.message, bot_id=999) == (
            "[Replying to your previous message (document: report.pdf)]"
        )

        u_voice = _make_update({
            "text": "Repeat?",
            "reply_to_message": {
                "message_id": 54,
                "date": 1766509700,
                "chat": {"id": 123, "type": "private"},
                "from": {"id": 456, "is_bot": False, "first_name": "Bob"},
                "voice": {"file_id": "v1", "file_unique_id": "vu1", "duration": 14},
            },
        })
        assert _format_reply_context(u_voice.message, bot_id=999) == (
            "[Replying to Bob (voice, 14s)]"
        )

        u_sticker = _make_update({
            "text": "lol",
            "reply_to_message": {
                "message_id": 55,
                "date": 1766509700,
                "chat": {"id": 123, "type": "private"},
                "sender_chat": {"id": -100777, "type": "channel", "title": "Ops Alerts"},
                "sticker": {"file_id": "s1", "file_unique_id": "su1", "type": "regular", "width": 512, "height": 512, "is_animated": False, "is_video": False, "emoji": "🔥"},
            },
        })
        assert _format_reply_context(u_sticker.message, bot_id=999) == (
            "[Replying to Ops Alerts (sticker 🔥)]"
        )

    def test_partial_quote_with_reply_to_message(self):
        u = _make_update({
            "text": "Use option B",
            "reply_to_message": {
                "message_id": 60,
                "date": 1766509700,
                "chat": {"id": 123, "type": "private"},
                "from": {"id": 999, "is_bot": True, "first_name": "ClaudeBot"},
                "text": "We have two options: Option A (fast) or Option B (safe).",
            },
            "quote": {"text": "Option B (safe)", "position": 39, "is_manual": True},
        })
        ctx = _format_reply_context(u.message, bot_id=999)
        assert ctx == (
            "[Replying to your previous message: We have two options: Option A (fast) or Option B (safe).]\n"
            '[Quoted excerpt: "Option B (safe)"]'
        )

    def test_quote_equal_to_parent_avoids_duplicating_text(self):
        u = _make_update({
            "text": "Agreed",
            "reply_to_message": {
                "message_id": 61,
                "date": 1766509700,
                "chat": {"id": 123, "type": "private"},
                "from": {"id": 456, "is_bot": False, "first_name": "Alice"},
                "text": "Deploy now",
            },
            "quote": {"text": "Deploy now", "position": 0, "is_manual": True},
        })
        ctx = _format_reply_context(u.message, bot_id=999)
        assert ctx == '[Replying to Alice]\n[Quoted excerpt: "Deploy now"]'

    def test_external_reply_with_quote_and_media(self):
        u = _make_update({
            "text": "Summarize this",
            "external_reply": {
                "origin": {
                    "type": "channel",
                    "date": 1766509700,
                    "chat": {"id": -100999, "type": "channel", "title": "Tech News", "username": "technews"},
                    "message_id": 42,
                },
                "chat": {"id": -100999, "type": "channel", "title": "Tech News", "username": "technews"},
                "message_id": 42,
                "photo": [{"file_id": "ep1", "file_unique_id": "epu1", "width": 640, "height": 480}],
                "link_preview_options": {"url": "https://example.com/bench"},
            },
            "quote": {"text": "Benchmark results show 2x speedup", "position": 10},
        })
        ctx = _format_reply_context(u.message, bot_id=999)
        assert ctx == (
            "[Replying to external message from channel «Tech News» (https://t.me/technews/42) "
            "(photo, link: https://example.com/bench)]\n"
            '[Quoted excerpt: "Benchmark results show 2x speedup"]'
        )

    def test_forum_topic_implicit_root_reply_is_ignored(self):
        u = _make_update({
            "message_thread_id": 77,
            "is_topic_message": True,
            "text": "Plain topic message",
            "reply_to_message": {
                "message_id": 77,
                "date": 1766509700,
                "chat": {"id": -100555, "type": "supergroup", "is_forum": True},
                "from": {"id": 999, "is_bot": True, "first_name": "ClaudeBot"},
                "forum_topic_created": {"name": "Debug topic", "icon_color": 7322096},
            },
        }, chat_id=-100555, chat_type="supergroup")
        assert _format_reply_context(u.message, bot_id=999) is None

    @pytest.mark.parametrize("service_key", [
        "general_forum_topic_hidden",
        "forum_topic_closed",
        "forum_topic_reopened",
    ])
    def test_forum_topic_service_pseudo_replies_ignored(self, service_key):
        u = _make_update({
            "message_thread_id": 77,
            "is_topic_message": True,
            "text": "Hello",
            "reply_to_message": {
                "message_id": 10,
                "date": 1766509700,
                "chat": {"id": -100555, "type": "supergroup", "is_forum": True},
                "from": {"id": 999, "is_bot": True, "first_name": "ClaudeBot"},
                service_key: {},
            },
        }, chat_id=-100555, chat_type="supergroup")
        assert _format_reply_context(u.message, bot_id=999) is None

    def test_forum_topic_implicit_root_skipped_when_external_reply_with_quote_present(self):
        u = _make_update({
            "message_thread_id": 77,
            "is_topic_message": True,
            "text": "Compare this",
            "reply_to_message": {
                "message_id": 77,
                "date": 1766509700,
                "chat": {"id": -100555, "type": "supergroup", "is_forum": True},
                "from": {"id": 999, "is_bot": True, "first_name": "ClaudeBot"},
                "forum_topic_created": {"name": "Debug topic", "icon_color": 7322096},
            },
            "external_reply": {
                "origin": {
                    "type": "hidden_user",
                    "date": 1766509700,
                    "sender_user_name": "Anon Dev",
                },
            },
            "quote": {"text": "use --frozen", "position": 0},
        }, chat_id=-100555, chat_type="supergroup")
        ctx = _format_reply_context(u.message, bot_id=999)
        assert ctx == (
            "[Replying to external message from Anon Dev]\n"
            '[Quoted excerpt: "use --frozen"]'
        )

    def test_forum_topic_explicit_quote_without_external_is_kept(self):
        u = _make_update({
            "message_thread_id": 77,
            "is_topic_message": True,
            "text": "About this part",
            "reply_to_message": {
                "message_id": 77,
                "date": 1766509700,
                "chat": {"id": -100555, "type": "supergroup", "is_forum": True},
                "from": {"id": 123, "is_bot": False, "first_name": "Dan"},
                "text": "First message in topic",
            },
            "quote": {"text": "First message", "position": 0},
        }, chat_id=-100555, chat_type="supergroup")
        ctx = _format_reply_context(u.message, bot_id=999)
        assert ctx is not None
        assert '[Quoted excerpt: "First message"]' in ctx

    def test_long_replied_text_and_quote_truncation(self):
        long_text = "x" * 2500
        long_quote = "q" * 2500
        u = _make_update({
            "text": "Trim check",
            "reply_to_message": {
                "message_id": 70,
                "date": 1766509700,
                "chat": {"id": 123, "type": "private"},
                "from": {"id": 999, "is_bot": True, "first_name": "ClaudeBot"},
                "text": long_text,
            },
        })
        ctx = _format_reply_context(u.message, bot_id=999)
        assert ctx is not None
        assert len(ctx) < 1600
        assert ctx.endswith("…]")

        u_q = _make_update({
            "text": "Trim quote",
            "quote": {"text": long_quote, "position": 0},
        })
        ctx_q = _format_reply_context(u_q.message, bot_id=999)
        assert ctx_q is not None
        assert len(ctx_q) < 1600
        assert ctx_q.endswith('…"]')


class TestHandlerReplyWiring:
    @pytest.mark.asyncio
    async def test_handle_text_with_reply_and_topic_ignore(self, tmp_path):
        bot = _make_bot(tmp_path)
        ctx = SimpleNamespace(bot=SimpleNamespace(id=999))

        u_reply = _make_update({
            "text": "Yes, run it",
            "reply_to_message": {
                "message_id": 50,
                "date": 1766509700,
                "chat": {"id": 123, "type": "private"},
                "from": {"id": 999, "is_bot": True, "first_name": "ClaudeBot"},
                "text": "Should I run pytest?",
            },
        })
        await bot.handle_text(u_reply, ctx)
        chat = bot._get_chat(123)
        assert chat.buffer == [
            "[Replying to your previous message:\nShould I run pytest?]\n\nYes, run it"
        ]

        # Topic pseudo-reply should NOT inject fake reply context
        u_topic = _make_update({
            "message_thread_id": 77,
            "is_topic_message": True,
            "text": "Actual topic prompt",
            "reply_to_message": {
                "message_id": 77,
                "date": 1766509700,
                "chat": {"id": -100555, "type": "supergroup", "is_forum": True},
                "from": {"id": 999, "is_bot": True, "first_name": "ClaudeBot"},
                "forum_topic_created": {"name": "Topic", "icon_color": 7322096},
            },
        }, chat_id=-100555, chat_type="supergroup")
        await bot.handle_text(u_topic, ctx)
        task_chat = bot._get_chat(-100555, thread_id=77)
        assert task_chat.buffer == ["Actual topic prompt"]

    @pytest.mark.asyncio
    async def test_handle_photo_with_and_without_caption_as_reply(self, tmp_path):
        bot = _make_bot(tmp_path)
        bot.media.save_photo = AsyncMock(side_effect=["/tmp/p1.jpg", "/tmp/p2.jpg"])
        ctx = SimpleNamespace(bot=SimpleNamespace(id=999))

        # Uncaptioned photo replying to a quoted message
        u_uncap = _make_update({
            "photo": [{"file_id": "f1", "file_unique_id": "u1", "width": 100, "height": 100}],
            "reply_to_message": {
                "message_id": 80,
                "date": 1766509700,
                "chat": {"id": 123, "type": "private"},
                "from": {"id": 999, "is_bot": True, "first_name": "ClaudeBot"},
                "text": "Send a screenshot of the error dialog",
            },
            "quote": {"text": "error dialog", "position": 25},
        })
        await bot.handle_photo(u_uncap, ctx)
        chat = bot._get_chat(123)
        assert chat.buffer_photos == ["/tmp/p1.jpg"]
        assert len(chat.buffer) == 1
        assert '[Quoted excerpt: "error dialog"]' in chat.buffer[0]
        prompt = bot.media.build_prompt("\n".join(chat.buffer), chat.buffer_photos, [])
        assert prompt.startswith("[User sent a photo: /tmp/p1.jpg]\n[Replying to your previous message:")

        # Captioned photo replying to a message
        chat.buffer.clear()
        chat.buffer_photos.clear()
        u_cap = _make_update({
            "photo": [{"file_id": "f2", "file_unique_id": "u2", "width": 100, "height": 100}],
            "caption": "Here it is",
            "reply_to_message": {
                "message_id": 80,
                "date": 1766509700,
                "chat": {"id": 123, "type": "private"},
                "from": {"id": 999, "is_bot": True, "first_name": "ClaudeBot"},
                "text": "Send a screenshot",
            },
        })
        await bot.handle_photo(u_cap, ctx)
        assert chat.buffer == [
            "[Replying to your previous message:\nSend a screenshot]\n\nHere it is"
        ]

    @pytest.mark.asyncio
    async def test_handle_document_and_audio_as_reply(self, tmp_path):
        bot = _make_bot(tmp_path)
        bot.media.save_document = AsyncMock(return_value="/tmp/data.csv")
        bot.media.save_audio = AsyncMock(return_value="/tmp/track.mp3")
        ctx = SimpleNamespace(bot=SimpleNamespace(id=999))
        chat = bot._get_chat(123)

        u_doc = _make_update({
            "document": {"file_id": "d1", "file_unique_id": "du1", "file_name": "data.csv"},
            "reply_to_message": {
                "message_id": 81,
                "date": 1766509700,
                "chat": {"id": 123, "type": "private"},
                "from": {"id": 999, "is_bot": True, "first_name": "ClaudeBot"},
                "text": "Upload the CSV",
            },
        })
        await bot.handle_document(u_doc, ctx)
        assert chat.buffer == ["[Replying to your previous message:\nUpload the CSV]"]

        chat.buffer.clear()
        u_audio = _make_update({
            "audio": {"file_id": "a1", "file_unique_id": "au1", "duration": 180, "performer": "Artist", "title": "Song"},
            "reply_to_message": {
                "message_id": 82,
                "date": 1766509700,
                "chat": {"id": 123, "type": "private"},
                "from": {"id": 999, "is_bot": True, "first_name": "ClaudeBot"},
                "text": "Which track?",
            },
        })
        await bot.handle_audio(u_audio, ctx)
        assert chat.buffer == [
            "[Replying to your previous message:\nWhich track?]\n\n[audio track] Artist — Song"
        ]

    @pytest.mark.asyncio
    async def test_handle_voice_as_reply_preserves_quote_context(self, tmp_path):
        bot = _make_bot(tmp_path)
        bot.media.save_voice = AsyncMock(return_value="/tmp/v.ogg")
        bot.media.transcribe_voice = AsyncMock(return_value="Change the timeout to ten seconds")
        ctx = SimpleNamespace(bot=SimpleNamespace(id=999))

        u_voice = _make_update({
            "voice": {"file_id": "v1", "file_unique_id": "vu1", "duration": 4},
            "reply_to_message": {
                "message_id": 90,
                "date": 1766509700,
                "chat": {"id": 123, "type": "private"},
                "from": {"id": 999, "is_bot": True, "first_name": "ClaudeBot"},
                "text": "Current timeout is 3s. Keep it or change?",
            },
            "quote": {"text": "timeout is 3s", "position": 8},
        })
        await bot.handle_voice(u_voice, ctx)
        chat = bot._get_chat(123)
        assert chat.buffer == [
            "[Replying to your previous message: Current timeout is 3s. Keep it or change?]\n"
            '[Quoted excerpt: "timeout is 3s"]\n\n'
            "Change the timeout to ten seconds"
        ]

    @pytest.mark.asyncio
    async def test_handle_other_and_askq_behavior(self, tmp_path):
        bot = _make_bot(tmp_path)
        ctx = SimpleNamespace(bot=SimpleNamespace(id=999))
        chat = bot._get_chat(123)

        u_other = _make_update({
            "sticker": {"file_id": "s1", "file_unique_id": "su1", "type": "regular", "width": 512, "height": 512, "is_animated": False, "is_video": False, "emoji": "👍"},
            "reply_to_message": {
                "message_id": 91,
                "date": 1766509700,
                "chat": {"id": 123, "type": "private"},
                "from": {"id": 999, "is_bot": True, "first_name": "ClaudeBot"},
                "text": "Ship it?",
            },
        })
        await bot.handle_other(u_other, ctx)
        assert chat.buffer == ["[Replying to your previous message:\nShip it?]\n\n[sticker]"]

        # ask_user_with_buttons "Other" text reply should store clean answer without reply prefix
        chat.buffer.clear()
        qfile = bot._asking_queue_dir / "q1.json"
        qfile.write_text('{"question": "Pick one", "status": "waiting"}', encoding="utf-8")
        chat.waiting_text_for_askq = "q1"
        mock_bot = SimpleNamespace(defaults=None, send_message=AsyncMock())
        u_ask = Update.de_json({
            "update_id": 2,
            "message": {
                "message_id": 101,
                "date": 1766509800,
                "chat": {"id": 123, "type": "private"},
                "from": {"id": 123, "is_bot": False, "first_name": "Dan"},
                "text": "Custom choice",
                "reply_to_message": {
                    "message_id": 92,
                    "date": 1766509700,
                    "chat": {"id": 123, "type": "private"},
                    "from": {"id": 999, "is_bot": True, "first_name": "ClaudeBot"},
                    "text": "Pick one",
                },
            },
        }, mock_bot)
        await bot.handle_text(u_ask, ctx)
        assert '"answer": "Custom choice"' in qfile.read_text(encoding="utf-8")
        assert chat.buffer == []

    @pytest.mark.asyncio
    async def test_handle_text_with_forward_and_reply(self, tmp_path):
        bot = _make_bot(tmp_path)
        ctx = SimpleNamespace(bot=SimpleNamespace(id=999))
        u = _make_update({
            "text": "Forwarded snippet",
            "forward_origin": {
                "type": "hidden_user",
                "date": 1766509600,
                "sender_user_name": "External Author",
            },
            "reply_to_message": {
                "message_id": 93,
                "date": 1766509700,
                "chat": {"id": 123, "type": "private"},
                "from": {"id": 999, "is_bot": True, "first_name": "ClaudeBot"},
                "text": "What source are you referring to?",
            },
        })
        await bot.handle_text(u, ctx)
        chat = bot._get_chat(123)
        assert chat.buffer == [
            "[Replying to your previous message:\nWhat source are you referring to?]\n\n"
            "📨 Forwarded from External Author:\nForwarded snippet"
        ]

    @pytest.mark.asyncio
    async def test_handle_rich_message_with_reply(self, tmp_path):
        bot = _make_bot(tmp_path)
        ctx = SimpleNamespace(bot=SimpleNamespace(id=999))
        u = _make_update({
            "rich_message": {"markdown": "**Formatted** details"},
            "reply_to_message": {
                "message_id": 94,
                "date": 1766509700,
                "chat": {"id": 123, "type": "private"},
                "from": {"id": 999, "is_bot": True, "first_name": "ClaudeBot"},
                "text": "Show details",
            },
        })
        await bot.handle_rich_message(u, ctx)
        chat = bot._get_chat(123)
        assert chat.buffer == [
            "[Replying to your previous message:\nShow details]\n\n**Formatted** details"
        ]
