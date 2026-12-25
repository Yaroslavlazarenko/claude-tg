"""Tests for media handling."""
import os
import tempfile
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from claude_tg.media import MediaHandler, TELEGRAM_MAX_FILE_SIZE


class TestMediaHandler:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.handler = MediaHandler(upload_dir=self.tmpdir)

    def teardown_method(self):
        self.handler.cleanup()
        if os.path.exists(self.tmpdir):
            os.rmdir(self.tmpdir)

    def test_build_prompt_photo(self):
        path = os.path.join(self.tmpdir, "photo.jpg")
        open(path, "w").close()
        self.handler._files.append(path)
        result = self.handler.build_prompt("describe this", [path], [])
        assert "[User sent a photo:" in result
        assert "describe this" in result

    def test_build_prompt_document(self):
        path = os.path.join(self.tmpdir, "report.pdf")
        open(path, "w").close()
        self.handler._files.append(path)
        result = self.handler.build_prompt("analyze", [], [path])
        assert "[User sent a file:" in result

    def test_build_prompt_text_only(self):
        result = self.handler.build_prompt("hello", [], [])
        assert result == "hello"

    def test_cleanup_removes_files(self):
        path = os.path.join(self.tmpdir, "test.txt")
        with open(path, "w") as f:
            f.write("test")
        self.handler._files.append(path)
        self.handler.cleanup()
        assert not os.path.exists(path)

    def test_cleanup_on_empty(self):
        self.handler.cleanup()  # should not raise

    def test_cleanup_keep_preserves_files(self):
        keep_path = os.path.join(self.tmpdir, "keep.txt")
        wipe_path = os.path.join(self.tmpdir, "wipe.txt")
        for p in (keep_path, wipe_path):
            with open(p, "w") as f:
                f.write("x")
            self.handler._files.append(p)
        self.handler.cleanup(keep=[keep_path])
        assert os.path.exists(keep_path), "kept file should survive cleanup"
        assert not os.path.exists(wipe_path), "non-kept file should be removed"
        assert keep_path in self.handler._files
        assert wipe_path not in self.handler._files

    def test_cleanup_all_preserves_recent(self):
        import time as _t
        recent = os.path.join(self.tmpdir, "recent.txt")
        old = os.path.join(self.tmpdir, "old.txt")
        with open(recent, "w") as f:
            f.write("r")
        with open(old, "w") as f:
            f.write("o")
        # Backdate `old` by 2 days
        old_ts = _t.time() - 2 * 86400
        os.utime(old, (old_ts, old_ts))
        self.handler._files.extend([recent, old])
        self.handler.cleanup_all(max_age_seconds=86400)
        assert os.path.exists(recent), "recent file must not be wiped on startup"
        assert not os.path.exists(old), "stale file should be wiped on startup"


class _FakeBot:
    def __init__(self, file_path="videos/clip.mp4", error=None):
        self.file_path = file_path
        self.error = error
        self.calls = 0

    async def get_file(self, file_id):
        self.calls += 1
        if self.error:
            raise self.error

        async def download_to_drive(path):
            with open(path, "w") as f:
                f.write(file_id)

        return SimpleNamespace(file_path=self.file_path, download_to_drive=download_to_drive)


class TestVideoMediaSaving:
    async def test_save_video_preserves_filename_and_tracks_meta(self, tmp_path):
        media = MediaHandler(str(tmp_path))
        video = SimpleNamespace(
            file_id="v1", file_unique_id="uv1", file_name="demo.mp4", mime_type="video/mp4", file_size=1024
        )
        path = await media.save_video(video, _FakeBot("videos/tg.mp4"), owner="chat-1")
        assert os.path.basename(path) == "demo.mp4"
        assert open(path).read() == "v1"
        assert media.get_meta(path) == {"file_id": "v1", "filename": "demo.mp4", "kind": "video"}
        assert media._owners[path] == "chat-1"

    async def test_save_video_uses_mime_type_and_defaults_to_mp4(self, tmp_path):
        media = MediaHandler(str(tmp_path))
        mov = SimpleNamespace(
            file_id="v2", file_unique_id="uv2", file_name=None, mime_type="video/quicktime", file_size=100
        )
        p_mov = await media.save_video(mov, _FakeBot(file_path="videos/noext"))
        assert os.path.basename(p_mov) == "video_uv2.mov"

        bare = SimpleNamespace(
            file_id="v3", file_unique_id="uv3", file_name="clip", mime_type=None, file_size=100
        )
        p_bare = await media.save_video(bare, _FakeBot(file_path=""))
        assert os.path.basename(p_bare) == "clip.mp4"

    async def test_save_video_note_and_animation(self, tmp_path):
        media = MediaHandler(str(tmp_path))
        vnote = SimpleNamespace(file_id="vn1", file_unique_id="uvn1", duration=5, length=384, file_size=500)
        p_note = await media.save_video_note(vnote, _FakeBot(file_path=""))
        assert os.path.basename(p_note) == "video_note_uvn1.mp4"
        assert media.get_meta(p_note)["kind"] == "video_note"

        anim = SimpleNamespace(
            file_id="a1", file_unique_id="ua1", file_name="cat.gif.mp4", mime_type="video/mp4", file_size=200
        )
        p_anim = await media.save_animation(anim, _FakeBot(file_path="animations/a.mp4"))
        assert os.path.basename(p_anim) == "cat.gif.mp4"
        assert media.get_meta(p_anim)["kind"] == "animation"

    async def test_oversized_video_raises_without_calling_get_file(self, tmp_path):
        media = MediaHandler(str(tmp_path))
        bot = _FakeBot()
        huge = SimpleNamespace(
            file_id="big", file_unique_id="ubig", file_name="huge.mp4",
            mime_type="video/mp4", file_size=TELEGRAM_MAX_FILE_SIZE + 1,
        )
        with pytest.raises(ValueError, match="File is too big"):
            await media.save_video(huge, bot)
        assert bot.calls == 0

    async def test_get_file_too_big_does_not_retry(self, tmp_path):
        media = MediaHandler(str(tmp_path))
        bot = _FakeBot(error=RuntimeError("File is too big"))
        video = SimpleNamespace(file_id="v", file_unique_id="uv", file_name="v.mp4", mime_type="video/mp4")
        with pytest.raises(RuntimeError, match="File is too big"):
            await media.save_video(video, bot)
        assert bot.calls == 1
