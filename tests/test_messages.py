"""Tests for uploads, edits, mid-turn messages, notices, errors and the shutdown."""
import asyncio
import logging
import os
import signal
import sys
import time
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from telegram import Update
from telegram.error import BadRequest, NetworkError, RetryAfter, TimedOut

from claude_tg.bot import ClaudeTelegramBot
from claude_tg.config import Config
from claude_tg.media import MediaHandler
from claude_tg.outbox import Outbox
from claude_tg.runner import ClaudeRunner, EventType, RunnerEvent

TOKEN = "123:SECRET-token"


class FakeRunner(ClaudeRunner):
    """The real runner, but its Claude is a queue of events."""

    def __init__(self, work_dir, alive=False):
        super().__init__(str(work_dir))
        self.alive, self.prompts, self.injected, self.stopped = alive, [], [], 0
        self.events: asyncio.Queue = asyncio.Queue()

    @property
    def process_alive(self):
        return self.alive

    def has_pending_events(self):
        return False

    def say(self, text):
        self.events.put_nowait(RunnerEvent(type=EventType.TEXT_DELTA, text=text))

    def finish(self):
        self.events.put_nowait(RunnerEvent(type=EventType.RESULT))

    async def run(self, prompt):
        self.alive = True
        self.prompts.append(prompt)
        while (event := await self.events.get()) is not None:
            yield event
            if event.type == EventType.RESULT:
                return

    async def inject(self, prompt):
        self.injected.append(prompt)

    async def cancel(self):
        await self.stop()
        self.events.put_nowait(None)

    async def stop(self):
        self.stopped += 1
        self.alive = self.is_processing = False


def make_bot(tmp_path, **attrs):
    cfg = Config()
    cfg.bot_token, cfg.chat_id, cfg.allowed_chat_ids = TOKEN, 1, {1, -100}
    cfg.work_dir, cfg.trigger_port, cfg.claude_update_interval = str(tmp_path), 0, 0
    for name, value in attrs.items():
        setattr(cfg, name, value)
    bot = ClaudeTelegramBot(cfg)
    tg = MagicMock(id=999)
    for method in ("do_api_request", "edit_message_text", "edit_forum_topic", "send_message", "set_my_commands"):
        setattr(tg, method, AsyncMock(return_value=MagicMock(message_id=5, edit_text=AsyncMock(), delete=AsyncMock())))
    bot._app = SimpleNamespace(bot=tg)
    return bot, SimpleNamespace(bot=tg)


def session(bot, tmp_path, *, alive=False, chat_id=1, thread_id=None):
    chat = bot._get_chat(chat_id, thread_id=thread_id)
    chat.runner = FakeRunner(tmp_path, alive=alive)
    chat.debounce_timeout = 0.01
    return chat


def update(text=None, *, mid=10, edited=False, bot=None, chat_id=1, **fields):
    message = {
        "message_id": mid, "date": 1766509800, "chat": {"id": chat_id, "type": "private"},
        "from": {"id": 1, "is_bot": False, "first_name": "U"}, **fields,
    }
    if text is not None:
        message["text"] = text
        if text.startswith("/"):
            message["entities"] = [{"type": "bot_command", "offset": 0, "length": len(text.split()[0])}]
    if edited:
        message["edit_date"] = 1766509900
    return Update.de_json({"update_id": 7, "edited_message" if edited else "message": message}, bot)


def file_fields(name):
    return dict(file_id="f-" + name, file_unique_id="u-" + name, file_name=name)


def photo(**fields):
    return update(photo=[{"file_id": "p", "file_unique_id": "up", "width": 9, "height": 9}], **fields)


async def until(condition, seconds=3.0):
    async with asyncio.timeout(seconds):
        while not condition():
            await asyncio.sleep(0.005)


def finals(tg):
    """Texts of the finished messages sent through the rich text method."""
    calls = [c for c in tg.do_api_request.call_args_list if c.args[0] == "sendRichMessage"]
    return [c.kwargs["api_kwargs"]["rich_message"]["markdown"] for c in calls]


class Downloads:
    """Stands in for the Telegram bot: every file contains its own file_id."""

    id = 999

    def __init__(self, error=None):
        self.error = error

    async def get_file(self, file_id):
        async def download_to_drive(path):
            with open(path, "w") as f:
                f.write(file_id)
            if self.error:
                raise self.error
        return SimpleNamespace(file_path="x/file.bin", download_to_drive=download_to_drive)


def doc(name, file_id="d"):
    return SimpleNamespace(file_id=file_id, file_unique_id="uid", file_name=name)


# --- Uploads ---


class TestUploads:
    async def test_files_with_the_same_name_do_not_overwrite_each_other(self, tmp_path):
        media = MediaHandler(str(tmp_path / "up"))
        paths = [await media.save_document(doc("report.pdf", i), Downloads()) for i in ("first", "second")]
        assert [open(p).read() for p in paths] == ["first", "second"]
        assert [os.path.basename(p) for p in paths] == ["report.pdf"] * 2

    @pytest.mark.parametrize("sent,stored", [
        ("../../etc/passwd", "passwd"), ("/abs/x.txt", "x.txt"), ("a\\b\\c.txt", "c.txt"),
        ("..", "file_uid"), ("", "file_uid"), ("dir/", "file_uid"), (None, "file_uid"),
        ("line\nbreak.txt", "line break.txt"), (".gitignore", ".gitignore"),
    ])
    async def test_only_the_base_name_is_used(self, tmp_path, sent, stored):
        media = MediaHandler(str(tmp_path / "up"))
        path = await media.save_document(doc(sent), Downloads())
        assert os.path.basename(path) == stored
        assert os.path.realpath(path).startswith(str(tmp_path / "up") + os.sep)

    async def test_long_names_keep_their_extension(self, tmp_path):
        path = await MediaHandler(str(tmp_path)).save_document(doc("\u00e9" * 250 + ".pdf"), Downloads())
        assert path.endswith("\u00e9.pdf") and len(os.path.basename(path).encode()) <= 200

    async def test_audio_title_with_a_slash(self, tmp_path):
        audio = SimpleNamespace(file_id="a", file_unique_id="u", file_name=None, performer="AC/DC", title="TNT")
        path = await MediaHandler(str(tmp_path)).save_audio(audio, Downloads())
        assert os.path.basename(path) == "AC_DC - TNT.bin"

    async def test_failed_download_leaves_nothing_behind(self, tmp_path):
        with pytest.raises(OSError):
            await MediaHandler(str(tmp_path)).save_document(doc("x"), Downloads(OSError("disk full")))
        assert os.listdir(tmp_path) == []

    @pytest.mark.parametrize("how", ["clear", "timeout"])
    async def test_a_new_session_deletes_only_its_own_files(self, tmp_path, how):
        bot, ctx = make_bot(tmp_path)
        main, topic = session(bot, tmp_path), session(bot, tmp_path, thread_id=77)
        ctx.bot.get_file = Downloads().get_file
        bot._schedule_debounce = AsyncMock()
        in_topic = dict(message_thread_id=77, is_topic_message=True)
        await bot.handle_document(update(document=file_fields("main.txt")), ctx)
        await bot.handle_document(update(document=file_fields("topic.txt"), **in_topic), ctx)
        old, other = main.buffer_docs.pop(), topic.buffer_docs.pop()
        await bot.handle_document(update(document=file_fields("waiting.txt")), ctx)
        if how == "clear":
            u = update("/clear")
            with patch.object(type(u.message), "reply_text", AsyncMock()):
                await bot.cmd_clear(u, ctx)
        else:
            main.runner.session_id, main.last_activity = "s", 0
            await bot._check_session_timeout(main)
        assert not os.path.exists(old) and not os.path.exists(os.path.dirname(old))
        assert os.path.exists(other) and os.path.exists(main.buffer_docs[0])

    async def test_startup_cleanup_removes_old_upload_folders_only(self, tmp_path):
        old_time = time.time() - 2 * 86400
        before = MediaHandler(str(tmp_path))
        old, fresh = [os.path.dirname(await before.save_document(doc("x"), Downloads())) for _ in range(2)]
        mixed = os.path.dirname(await before.save_document(doc("x"), Downloads()))
        open(os.path.join(mixed, "written-by-claude"), "w").close()
        (tmp_path / "foreign").mkdir()
        (tmp_path / "legacy.txt").write_text("x")
        for path in (old + "/x", old, mixed + "/x", mixed, tmp_path / "foreign", tmp_path / "legacy.txt"):
            os.utime(path, (old_time, old_time))
        MediaHandler(str(tmp_path)).cleanup_all()
        assert set(os.listdir(tmp_path)) == {os.path.basename(fresh), os.path.basename(mixed), "foreign"}


class TestVoice:
    def _groq(self, monkeypatch, create):
        client = MagicMock()
        client.audio.transcriptions.create = create
        monkeypatch.setitem(sys.modules, "groq", types.SimpleNamespace(Groq=lambda **kw: client))
        return client

    async def test_transcription_does_not_block_the_bot(self, tmp_path, monkeypatch):
        def create(**kw):
            time.sleep(0.3)
            return SimpleNamespace(text="hi")
        client = self._groq(monkeypatch, create)
        (tmp_path / "v.ogg").write_bytes(b"x")
        job = asyncio.create_task(MediaHandler(str(tmp_path)).transcribe_voice(str(tmp_path / "v.ogg"), "k"))
        ticks = 0
        while not job.done():
            await asyncio.sleep(0.01)
            ticks += 1
        assert await job == "hi" and ticks > 5
        client.close.assert_called_once()

    async def test_transcription_has_a_time_limit(self, tmp_path, monkeypatch):
        self._groq(monkeypatch, lambda **kw: time.sleep(0.4))
        monkeypatch.setattr("claude_tg.media._TRANSCRIBE_TIMEOUT", 0.05, raising=False)
        (tmp_path / "v.ogg").write_bytes(b"x")
        with pytest.raises(TimeoutError, match="no answer from Groq"):
            await MediaHandler(str(tmp_path)).transcribe_voice(str(tmp_path / "v.ogg"), "k")


# --- What Claude reads ---

FORWARDED = {"forward_origin": {"type": "hidden_user", "date": 1, "sender_user_name": "Ann"}}


@pytest.mark.parametrize("fields,expected", [
    ({"photo": 1}, []),
    ({"photo": 1, "caption": "c"}, ["c"]),
    ({"photo": 1, **FORWARDED}, ["📨 Forwarded from Ann (photo without caption)"]),
    ({"document": file_fields("a"), **FORWARDED}, ["📨 Forwarded from Ann (file without caption)"]),
    ({"document": file_fields("a"), "caption": "c", **FORWARDED}, ["📨 Forwarded from Ann:\nc"]),
    ({"audio": {**file_fields("a"), "duration": 1, "title": "T"}, "caption": "c", **FORWARDED},
     ["📨 Forwarded from Ann [audio track] T:\nc"]),
    ({"video": {**file_fields("a.mp4"), "width": 1, "height": 1, "duration": 1}, "caption": "c"}, ["c"]),
    ({"video": {**file_fields("a.mp4"), "width": 1, "height": 1, "duration": 1}, **FORWARDED},
     ["📨 Forwarded from Ann (video without caption)"]),
    ({"video_note": {"file_id": "vn", "file_unique_id": "uvn", "duration": 3, "length": 240}}, []),
    ({"video_note": {"file_id": "vn", "file_unique_id": "uvn", "duration": 3, "length": 240}, **FORWARDED},
     ["📨 Forwarded from Ann (video note without caption)"]),
    ({"animation": {**file_fields("fun.mp4"), "width": 320, "height": 240, "duration": 2}, "caption": "lol"}, ["lol"]),
    ({"animation": {**file_fields("fun.mp4"), "width": 320, "height": 240, "duration": 2}, **FORWARDED},
     ["📨 Forwarded from Ann (animation without caption)"]),
    ({"location": {"latitude": 1.5, "longitude": 2, "live_period": 60}}, ["[location 1.500000,2.000000 (live)]"]),
])
async def test_attachments_are_described(tmp_path, fields, expected):
    bot, ctx = make_bot(tmp_path)
    ctx.bot.get_file = Downloads().get_file
    bot._schedule_debounce = AsyncMock()
    kind = next(iter(fields))
    handler = getattr(bot, f"handle_{kind}", bot.handle_other)
    await handler(photo(**{k: v for k, v in fields.items() if k != "photo"}) if kind == "photo" else update(**fields), ctx)
    assert bot._get_chat(1).buffer == expected


class TestVideoMedia:
    def _setup(self, tmp_path, *, error=None):
        bot, ctx = make_bot(tmp_path)
        ctx.bot.get_file = Downloads(error=error).get_file
        bot._schedule_debounce = AsyncMock()
        return bot, ctx, bot._get_chat(1)

    async def test_video_download_buffers_file_and_logs_upload(self, tmp_path):
        bot, ctx, chat = self._setup(tmp_path)
        msg = update(
            video={**file_fields("clip.mp4"), "width": 1280, "height": 720, "duration": 12, "file_size": 1024},
            caption="check this",
        )
        await bot.handle_video(msg, ctx)
        assert len(chat.buffer_docs) == 1
        assert os.path.basename(chat.buffer_docs[0]) == "clip.mp4"
        assert chat.buffer == ["check this"]
        entries = bot.conversation_log.get_recent()
        assert entries and entries[-1]["files"][0]["kind"] == "video"

    async def test_oversized_video_sends_metadata_fallback(self, tmp_path):
        bot, ctx, chat = self._setup(tmp_path)
        huge_size = 25 * 1024 * 1024
        msg = update(
            video={**file_fields("movie.mp4"), "width": 1920, "height": 1080, "duration": 120, "file_size": huge_size},
            caption="watch",
            **FORWARDED,
        )
        await bot.handle_video(msg, ctx)
        assert chat.buffer_docs == []
        assert len(chat.buffer) == 1
        text = chat.buffer[0]
        assert "video could not be downloaded" in text
        assert "movie.mp4" in text and "25.0 MB" in text and "120s" in text and "1920x1080" in text
        assert "File is too big" in text
        assert "Forwarded from Ann" in text and "watch" in text

    async def test_failed_video_note_and_animation_send_metadata_fallback(self, tmp_path):
        bot, ctx, chat = self._setup(tmp_path, error=BadRequest("File is too big"))
        await bot.handle_video_note(
            update(video_note={"file_id": "vn", "file_unique_id": "uvn", "duration": 7, "length": 384, "file_size": 4096}),
            ctx,
        )
        await bot.handle_animation(
            update(
                animation={**file_fields("loop.mp4"), "width": 480, "height": 360, "duration": 4, "file_size": 2048},
                caption="gif",
            ),
            ctx,
        )
        assert chat.buffer_docs == []
        assert "video_note could not be downloaded: 4 KB, 7s, 384x384" in chat.buffer[0]
        assert "animation could not be downloaded: loop.mp4, 2 KB, 4s, 480x360" in chat.buffer[1]
        assert "gif" in chat.buffer[1]

    def test_build_app_routes_video_video_note_animation_before_document(self, tmp_path):
        bot, _ = make_bot(tmp_path)
        app = bot.build_app()
        tg = SimpleNamespace(username="b", defaults=None)
        cases = [
            (update(video={**file_fields("v.mp4"), "width": 1, "height": 1, "duration": 1}, bot=tg), bot.handle_video),
            (update(video_note={"file_id": "vn", "file_unique_id": "uvn", "duration": 1, "length": 1}, bot=tg), bot.handle_video_note),
            (
                update(
                    animation={**file_fields("a.mp4"), "width": 1, "height": 1, "duration": 1},
                    document=file_fields("a.mp4"),
                    bot=tg,
                ),
                bot.handle_animation,
            ),
            (update(location={"latitude": 1.0, "longitude": 2.0}, bot=tg), bot.handle_other),
        ]
        for upd, expected_cb in cases:
            first = next(h for h in app.handlers[0] if h.check_update(upd))
            assert first.callback == expected_cb


# --- Edits ---


class TestEdits:
    @pytest.fixture
    def bot(self, tmp_path):
        bot, self.ctx = make_bot(tmp_path)
        self.ctx.bot.get_file = Downloads().get_file
        bot._schedule_debounce = AsyncMock()
        self.chat = bot._get_chat(1)
        return bot

    async def edit(self, bot, text=None, **fields):
        bot._schedule_debounce.reset_mock()
        await bot.handle_edited_message(update(text, edited=True, **fields), self.ctx)

    async def test_waiting_message_is_replaced(self, bot):
        await bot.handle_text(update("tpyo", mid=10), self.ctx)
        await bot.handle_text(update("next", mid=11), self.ctx)
        await self.edit(bot, "typo", mid=10)
        assert self.chat.buffer == ["typo", "next"]

    async def test_sent_message_is_corrected_once(self, bot):
        await bot.handle_text(update("old"), self.ctx)
        self.chat.buffer.clear()
        await self.edit(bot, "new")
        await self.edit(bot, "newer")
        assert self.chat.buffer == ["[The user edited an earlier message. New text:]\nnewer"]
        bot._schedule_debounce.assert_awaited_once()

    async def test_edits_without_a_new_text_are_ignored(self, bot):
        place = {"latitude": 1.5, "longitude": 2, "live_period": 60}
        await bot.handle_text(update("same", mid=10), self.ctx)
        await bot.handle_other(update(mid=11, location=place), self.ctx)
        self.chat.buffer.clear()
        await self.edit(bot, "same", mid=10)
        await self.edit(bot, mid=11, location={**place, "latitude": 1.6})
        await self.edit(bot, "never seen", mid=12)
        assert self.chat.buffer == []
        bot._schedule_debounce.assert_not_awaited()

    async def test_an_edit_cannot_become_a_command(self, bot):
        await bot.handle_text(update("hello"), self.ctx)
        await self.edit(bot, "/clear")
        assert self.chat.buffer == ["[The user edited an earlier message. New text:]\n/clear"]

    async def test_caption_added_to_a_waiting_photo(self, bot):
        await bot.handle_photo(photo(), self.ctx)
        await self.edit(bot, photo=[{"file_id": "p", "file_unique_id": "up", "width": 9, "height": 9}], caption="look")
        assert self.chat.buffer == ["look"]

    async def test_caption_edit_keeps_the_transcript(self, bot):
        bot.config.groq_api_key = "k"
        bot.media.transcribe_voice = AsyncMock(return_value="spoken")
        voice = {"voice": {"file_id": "v", "file_unique_id": "uv", "duration": 1}}
        await bot.handle_voice(update(**voice), self.ctx)
        await self.edit(bot, caption="c", **voice)
        assert self.chat.buffer[0] == "spoken" and self.chat.buffer[1].endswith("New text:]\nc")

    async def test_only_the_last_messages_are_remembered(self, bot):
        for mid in range(60):
            await bot.handle_text(update("x", mid=mid), self.ctx)
        self.chat.buffer.clear()
        await self.edit(bot, "y", mid=0)
        assert self.chat.buffer == []
        await self.edit(bot, "y", mid=59)
        assert len(self.chat.buffer) == 1

    def test_only_the_edit_handler_gets_edits(self, bot):
        app = bot.build_app()
        tg = SimpleNamespace(username="b", defaults=None)
        for text in ("hello", "/clear", "/review", "/unknown"):
            for edited in (True, False):
                u = update(text, edited=edited, bot=tg)
                first = next(h for h in app.handlers[0] if h.check_update(u))
                assert (first.callback == bot.handle_edited_message) is edited


# --- Handing messages over ---


class TestDelivery:
    @pytest.fixture
    def bot(self, tmp_path):
        bot, self.ctx = make_bot(tmp_path)
        self.chat = session(bot, tmp_path, alive=True)
        self.runner = self.chat.runner
        return bot

    async def post(self, bot, text):
        self.chat.buffer.append(text)
        await bot._schedule_debounce(self.ctx, self.chat)

    async def start_turn(self, bot, text="first"):
        await self.post(bot, text)
        await until(lambda: self.runner.prompts)
        self.runner.say("working")

    async def test_next_message_does_not_cancel_a_send(self, bot):
        self.runner.is_processing = True
        sent = []

        async def slow(prompt):
            await asyncio.sleep(0.05)
            sent.append(prompt)
        self.runner.inject = slow
        await self.post(bot, "one")
        await until(lambda: not self.chat.buffer)
        await self.post(bot, "two")
        await until(lambda: len(sent) == 2)
        assert sent == ["one", "two"] and self.chat.pending_injections == 2

    @pytest.mark.parametrize("error", [RuntimeError("dead"), OSError("pipe"), asyncio.CancelledError()])
    async def test_failed_send_puts_everything_back_in_order(self, bot, error):
        self.runner.is_processing = True
        self.chat.buffer[:], self.chat.buffer_photos[:] = ["one", "two"], ["/p1"]
        self.chat.buffer_docs[:], self.chat.buffer_triggers[:] = ["/d1"], ["t1"]

        async def fail(prompt):
            self.chat.buffer.append("three")
            self.chat.buffer_photos.append("/p2")
            raise error
        self.runner.inject = fail
        await asyncio.gather(bot._inject_mid_turn(self.chat), return_exceptions=True)
        assert self.chat.buffer == ["one", "two", "three"] and self.chat.buffer_photos == ["/p1", "/p2"]
        assert self.chat.buffer_docs == ["/d1"] and self.chat.buffer_triggers == ["t1"]
        assert self.chat.pending_injections == 0 and self.chat.turn_triggers == []
        assert bot.conversation_log.get_recent() == []  # logged when Claude gets them, not twice

    async def test_message_waits_until_claude_has_the_prompt_of_the_turn(self, bot):
        gate = asyncio.Event()

        async def slow_telegram(*args, **kwargs):
            await gate.wait()
        self.ctx.bot.do_api_request.side_effect = slow_telegram
        await self.post(bot, "first")
        await until(lambda: self.runner.is_processing)
        await self.post(bot, "second")
        await asyncio.sleep(0.1)
        assert (self.runner.prompts, self.runner.injected) == ([], [])
        gate.set()
        await until(lambda: self.runner.prompts)
        self.runner.say("working")
        await until(lambda: self.runner.injected)
        assert (self.runner.prompts, self.runner.injected) == (["first"], ["second"])
        self.chat.debounce_task.cancel()

    async def test_schedule_from_inside_the_debounce_task(self, bot):
        turns, cancelled = [], []

        async def turn(ctx, chat):
            turns.append(list(chat.buffer))
            chat.buffer.clear()
            if len(turns) == 1:
                chat.buffer.append("second")
                await bot._schedule_debounce(ctx, chat)
                cancelled.append(asyncio.current_task().cancelling())
        bot._process_buffer = turn
        await self.post(bot, "first")
        await until(lambda: len(turns) == 2)
        await self.chat.debounce_task
        assert turns == [["first"], ["second"]]
        assert cancelled == [0]  # the task used to cancel itself, and went on only by luck

    async def test_message_does_not_cancel_the_end_of_a_turn(self, bot):
        finished = []

        async def epilogue(*args, **kwargs):
            await asyncio.sleep(0.05)
            finished.append(1)
        bot._finalize_task_status_after_turn = epilogue
        await self.start_turn(bot)
        self.runner.finish()
        await until(lambda: not self.runner.is_processing)
        await self.post(bot, "second")
        await until(lambda: len(self.runner.prompts) == 2)
        assert finished == [1]
        self.runner.finish()
        await self.chat.debounce_task

    async def test_clear_ends_the_running_turn(self, bot):
        await self.start_turn(bot)
        await until(lambda: self.chat.stream and "working" in self.chat.stream.chain.render())
        turn, u = self.chat.debounce_task, update("/clear")
        with patch.object(type(u.message), "reply_text", AsyncMock()):
            await bot.cmd_clear(u, self.ctx)
        await until(turn.done)
        assert ["Cancelled" in t for t in finals(self.ctx.bot)] == [True]

    async def test_cancel_works_while_claude_starts(self, bot):
        async def starting(prompt):
            await asyncio.sleep(60)
            yield
        self.runner.alive, self.runner.run = False, starting
        await self.post(bot, "first")
        await until(lambda: self.chat.stream)
        turn, u = self.chat.debounce_task, update("/cancel")
        with patch.object(type(u.message), "reply_text", AsyncMock()):
            await bot.cmd_cancel(u, self.ctx)
        await until(turn.done)

    @pytest.mark.parametrize("button", ["cancel", "stop"])
    async def test_buttons_work_while_claude_starts(self, bot, button):
        async def starting(prompt):
            await asyncio.sleep(60)
            yield
        self.runner.alive, self.runner.run = False, starting
        await self.post(bot, "first")
        await until(lambda: self.chat.stream and self.chat.stream.draft_id)
        turn = self.chat.debounce_task
        if button == "cancel":
            press = MagicMock(data="claude_cancel", answer=AsyncMock(), from_user=MagicMock(id=1))
            press.message = update("x").message
            await bot.handle_cancel_callback(SimpleNamespace(callback_query=press), self.ctx)
        else:
            data = {"chat": {"id": 1}, "draft_id": self.chat.stream.draft_id}
            await bot.handle_stop_generation(SimpleNamespace(api_kwargs={"stopped_message_generation": data}), self.ctx)
        await until(turn.done)
        assert ["Cancelled" in t for t in finals(self.ctx.bot)] == [True]
        assert not self.runner.is_processing

    async def test_compact_does_not_hold_up_other_updates(self, bot):
        async with asyncio.timeout(1):
            await bot.cmd_compact(update("/compact"), self.ctx)
        await self.post(bot, "next message")
        await until(lambda: self.runner.prompts)
        assert self.runner.prompts == ["/compact"]
        self.runner.finish()
        await until(lambda: len(self.runner.prompts) + len(self.runner.injected) == 2)
        self.chat.debounce_task.cancel()


# --- The notice about a new session ---


class TestSessionTimeout:
    async def expire(self, tmp_path, seconds=86400, thread_id=None, topic=True, send=None):
        bot, ctx = make_bot(tmp_path, session_timeout=seconds)
        chat = session(bot, tmp_path, thread_id=thread_id)
        chat.has_topic = bool(thread_id) and topic
        chat.runner.session_id, chat.last_activity = "s", 0
        if send:
            ctx.bot.send_message = send
        async with asyncio.timeout(2):
            await bot._check_session_timeout(chat)
        assert chat.runner.session_id is None
        return ctx.bot.send_message

    @pytest.mark.parametrize("seconds,shown", [(86400, "24 h"), (5400, "90 min"), (90, "90 s")])
    async def test_user_is_told_without_a_sound(self, tmp_path, seconds, shown):
        send = await self.expire(tmp_path, seconds)
        send.assert_awaited_once()
        assert send.call_args.args == (1, f"🆕 No messages for more than {shown}, so I started a new session. "
                                          "Earlier messages are still in the chat history.")
        assert send.call_args.kwargs == {"disable_notification": True}

    async def test_topic_and_headless_task(self, tmp_path):
        send = await self.expire(tmp_path, thread_id=77)
        assert send.call_args.kwargs["message_thread_id"] == 77
        (await self.expire(tmp_path, thread_id=78, topic=False)).assert_not_awaited()

    async def test_failed_or_hanging_notice_does_not_stop_the_turn(self, tmp_path, monkeypatch):
        monkeypatch.setattr("claude_tg.bot._NOTICE_WAIT", 0.02, raising=False)
        send = await self.expire(tmp_path, send=AsyncMock(side_effect=BadRequest("no")))
        send.assert_awaited_once()

        async def hang(*args, **kwargs):
            started.append(1)
            await asyncio.sleep(60)
        started = []
        await self.expire(tmp_path, send=hang)
        assert started == [1]


# --- Errors ---


class TestErrorHandler:
    async def report(self, bot, ctx, upd, error):
        ctx.error = error
        [handler] = bot.build_app().error_handlers
        await handler(upd, ctx)
        await asyncio.sleep(0.01)

    async def test_user_gets_one_short_answer_without_the_token(self, tmp_path, caplog):
        bot, ctx = make_bot(tmp_path)
        try:
            raise ValueError(f"https://api.telegram.org/bot{TOKEN}/x and /file/bot{TOKEN.replace(':', '%3A')}/y")
        except ValueError as e:
            for _ in range(2):
                await self.report(bot, ctx, update("hi"), e)
        ctx.bot.send_message.assert_awaited_once()
        text = ctx.bot.send_message.call_args.args[1]
        assert text.startswith("⚠️ Something went wrong while handling that: ValueError")
        assert "Traceback" in caplog.text
        assert "SECRET" not in caplog.text + text

    async def test_strangers_get_no_answer(self, tmp_path):
        bot, ctx = make_bot(tmp_path)
        await self.report(bot, ctx, update("hi", chat_id=666), ValueError("x"))
        ctx.bot.send_message.assert_not_awaited()

    @pytest.mark.parametrize("error,trace", [(NetworkError("down"), False), (TimedOut(), False), (BadRequest("x"), True)])
    async def test_polling_errors(self, tmp_path, caplog, error, trace):
        bot, ctx = make_bot(tmp_path)
        await self.report(bot, ctx, None, error)
        [record] = [r for r in caplog.records if r.name == "claude_tg.bot" and r.levelno >= logging.WARNING]
        assert ("\n" in record.getMessage()) is trace


# --- Shutdown ---


class TestShutdown:
    @pytest.fixture(autouse=True)
    def _short_limits(self, monkeypatch):
        monkeypatch.setattr("claude_tg.bot_restart._STOP_SECONDS", 0.2, raising=False)
        monkeypatch.setattr("claude_tg.bot_restart._CANCEL_SECONDS", 0.05, raising=False)

    async def hang(self):
        await asyncio.sleep(60)

    async def test_all_runners_stop_although_one_hangs(self, tmp_path):
        bot, ctx = make_bot(tmp_path)
        chats = [session(bot, tmp_path, alive=True, thread_id=t) for t in (None, 77, 78)]
        chats[0].runner.stop = self.hang
        loop_task = bot._start_background(self.hang(), "loop")
        stray = asyncio.create_task(self.hang())
        app = bot.build_app()
        async with asyncio.timeout(3):
            await app.post_shutdown(app)
        assert [c.runner.stopped for c in chats[1:]] == [1, 1]
        assert loop_task.cancelled() and stray.cancelled()
        assert asyncio.all_tasks() == {asyncio.current_task()}

    async def test_local_api_accepts_nothing_during_the_shutdown(self, tmp_path):
        bot, _ = make_bot(tmp_path, api_token="x" * 40)
        await bot._start_trigger_server(0)
        [listener] = bot._trigger_server.sockets
        address = listener.getsockname()
        seen = []

        async def connect(chats):
            try:
                await asyncio.open_connection(*address)
            except ConnectionRefusedError:
                seen.append("refused")
        bot._stop_claude = connect  # while the sessions are being stopped
        await bot._end_sessions()
        assert seen == ["refused"] * 2

    async def test_running_turn_ends_cleanly_and_is_saved(self, tmp_path, caplog):
        bot, ctx = make_bot(tmp_path)
        chat = session(bot, tmp_path)
        chat.buffer.append("question")
        await bot._schedule_debounce(ctx, chat)
        await until(lambda: chat.runner.prompts)
        chat.runner.say("Half an answer.")
        await until(lambda: chat.stream and "Half" in chat.stream.chain.render())
        turn, app = chat.debounce_task, bot.build_app()
        async with asyncio.timeout(3):
            await app.post_shutdown(app)
        assert turn.done() and not turn.cancelled() and turn.exception() is None
        [text] = finals(ctx.bot)
        assert "Half an answer." in text and "Bot is restarting" in text and "❌" not in text
        [entry] = bot._read_restart_resume_entries()
        assert entry["last_prompt"] == "question"
        assert not [r for r in caplog.records if r.levelno >= logging.ERROR]

    async def test_answer_waits_in_the_outbox_if_telegram_hangs(self, tmp_path):
        bot, ctx = make_bot(tmp_path)
        chat = session(bot, tmp_path, chat_id=-100)
        chat.buffer.append("question")
        await bot._schedule_debounce(ctx, chat)
        await until(lambda: chat.runner.prompts and chat.stream._current_msg)

        async def hang(*args, **kwargs):
            await asyncio.sleep(60)
        ctx.bot.do_api_request.side_effect = ctx.bot.edit_message_text.side_effect = hang
        ctx.bot.send_message.side_effect = hang
        chat.runner.say("Half an answer.")
        app = bot.build_app()
        async with asyncio.timeout(4):
            await app.post_shutdown(app)
        [queued] = Outbox(bot.outbox.path)._messages  # what the next start finds
        assert "Half an answer." in queued.text and "Bot is restarting" in queued.text and queued.replaces == 5
        [entry] = bot._read_restart_resume_entries()
        assert entry["msg_cleaned"]  # the outbox replaces the live message, nobody else touches it

    async def test_turn_whose_claude_still_starts_is_cancelled(self, tmp_path):
        bot, ctx = make_bot(tmp_path)
        chat = session(bot, tmp_path)

        async def starting(prompt):
            await self.hang()
            yield
        chat.runner.run = starting
        chat.buffer.append("question")
        await bot._schedule_debounce(ctx, chat)
        await until(lambda: chat.stream)
        turn, app = chat.debounce_task, bot.build_app()
        async with asyncio.timeout(3):
            await app.post_shutdown(app)
        assert turn.done() and len(bot._read_restart_resume_entries()) == 1

    async def test_restart_does_not_wait_for_a_hanging_runner(self, tmp_path, monkeypatch):
        bot, ctx = make_bot(tmp_path)
        chat = session(bot, tmp_path, alive=True)
        chat.runner.is_processing, chat.runner.cancel = True, self.hang
        loop_task = bot._start_background(self.hang(), "loop")
        for name in ("", "_CHAT_ID", "_THREAD_ID"):
            monkeypatch.setenv(f"_CLAUDE_TG_RESTARTED{name}", "")  # restored after the test
        u = update("/restart")
        with patch("os.execv") as execv, patch.object(type(u.message), "reply_text", AsyncMock(side_effect=TimedOut())):
            async with asyncio.timeout(3):
                await bot.cmd_restart(u, ctx)
        execv.assert_called_once()
        assert loop_task.cancelled()

    async def test_sigterm_ends_the_sessions_before_telegram_is_stopped(self, tmp_path):
        """systemd stops Claude at the same moment, so there is no time to wait for PTB."""
        bot, ctx = make_bot(tmp_path)
        chat = session(bot, tmp_path, alive=True)
        polling_stopped, stopped = asyncio.Event(), asyncio.Event()
        app = SimpleNamespace(
            bot=ctx.bot, running=True, updater=SimpleNamespace(stop=polling_stopped.wait), stop_running=stopped.set
        )
        await bot.build_app().post_init(app)
        assert signal.getsignal(signal.SIGTERM) != signal.SIG_DFL  # or the next line ends the test run
        os.kill(os.getpid(), signal.SIGTERM)
        await until(lambda: chat.runner.stopped)
        assert bot._shutting_down and not stopped.is_set()
        polling_stopped.set()
        await until(stopped.is_set)
        await bot._stop_background()

    async def test_restart_note_shows_no_markup(self, tmp_path):
        bot, ctx = make_bot(tmp_path)
        chat = session(bot, tmp_path, chat_id=-100)
        chat.runner.is_processing = True
        markup = "snake&#95;case\n\n<footer>5s · model-a</footer>"
        chat.stream = SimpleNamespace(
            _current_msg=SimpleNamespace(message_id=5), chain=SimpleNamespace(render=lambda: markup)
        )
        await bot._save_and_mark_restarting_sessions(bot=ctx.bot)
        text = ctx.bot.edit_message_text.call_args.kwargs["text"]
        assert text.startswith("snake_case") and "<footer>" not in text and "&#95;" not in text

    async def test_restart_between_two_parts_keeps_the_finished_part(self, tmp_path):
        bot, ctx = make_bot(tmp_path)
        chat = session(bot, tmp_path, chat_id=-100)  # a group: live messages instead of drafts
        chat.runner.is_processing = True
        stream = chat.stream = bot._new_stream(ctx, chat_id=-100)
        await stream.start()
        await until(lambda: stream._current_msg)
        assert bot._upsert_restart_resume_entry(chat)["stream_message_id"] == 5  # as on every tool call

        ctx.bot.send_message.side_effect = RetryAfter(60)  # the next live message has to wait
        await stream.push_text("Part one.===MSG===Part two.")
        await until(lambda: not stream._finished and stream._current_msg is None)
        ctx.bot.edit_message_text.reset_mock()
        [entry] = await bot._save_and_mark_restarting_sessions(bot=ctx.bot)
        stream._task.cancel()
        ctx.bot.edit_message_text.assert_not_awaited()
        assert entry["stream_message_id"] is None

    def test_message_id_is_kept_once_the_stream_is_gone(self, tmp_path):
        bot, _ = make_bot(tmp_path)
        chat = session(bot, tmp_path, chat_id=-100)
        chat.stream = SimpleNamespace(_current_msg=SimpleNamespace(message_id=5))
        bot._upsert_restart_resume_entry(chat)
        chat.stream = None
        assert bot._upsert_restart_resume_entry(chat)["stream_message_id"] == 5
