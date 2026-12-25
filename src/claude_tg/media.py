"""Handle incoming photos and files from Telegram."""
import asyncio
import contextlib
import logging
import mimetypes
import os
import shutil
import tempfile
import time
from collections.abc import Hashable
from pathlib import Path

from telegram import PhotoSize, Document, Voice

logger = logging.getLogger(__name__)

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"}
_VIDEO_MIME_EXTS = {
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/webm": ".webm",
    "video/x-matroska": ".mkv",
    "video/x-msvideo": ".avi",
    "video/3gpp": ".3gp",
    "video/mpeg": ".mpeg",
    "image/gif": ".gif",
}
TELEGRAM_MAX_FILE_SIZE = 20 * 1024 * 1024  # standard Bot API getFile limit (20 MB)
_FOLDER_PREFIX = "upload-"  # every upload gets a folder of its own, see new_path()
_MAX_NAME_BYTES = 200  # file systems allow 255
_TRANSCRIBE_TIMEOUT = 60.0


def _media_extension(media, file_path: str | None, default_ext: str = ".mp4") -> str:
    """Resolve a sensible file extension from Telegram file_path or mime_type."""
    if file_path:
        if suffix := Path(file_path).suffix:
            return suffix
    if mime_type := getattr(media, "mime_type", None):
        mime = mime_type.split(";", 1)[0].strip().lower()
        if ext := _VIDEO_MIME_EXTS.get(mime) or mimetypes.guess_extension(mime):
            return ext
    return default_ext


def _safe_name(name: str | None, fallback: str) -> str:
    """Turn a file name sent by Telegram into one that is safe to write and easy to read."""
    base = (name or "").replace("\\", "/").rsplit("/", 1)[-1]
    base = "".join(c if c.isprintable() else " " if c.isspace() else "_" for c in base).strip()
    if not base.strip(". "):  # "", ".", ".."
        base = fallback
    if len(base.encode()) > _MAX_NAME_BYTES:
        stem, ext = os.path.splitext(base)
        if len(ext.encode()) > 20:  # a dot somewhere in a long name, not an extension
            stem, ext = base, ""
        room = _MAX_NAME_BYTES - len(ext.encode())
        base = stem.encode()[:room].decode(errors="ignore").rstrip() + ext
    return base


class MediaHandler:
    """Download, track, and clean up user-uploaded media."""

    def __init__(self, upload_dir: str | None = None):
        self.upload_dir = upload_dir or os.path.join(
            tempfile.gettempdir(), "claude-tg-uploads"
        )
        os.makedirs(self.upload_dir, exist_ok=True)
        self._files: list[str] = []
        self._meta: dict[str, dict] = {}  # local_path → {file_id, filename, kind}
        self._owners: dict[str, Hashable] = {}  # local_path → session that received the file

    def get_meta(self, local_path: str) -> dict | None:
        return self._meta.get(local_path)

    @staticmethod
    async def _get_file(file_id: str, bot, attempts: int = 3):
        """bot.get_file with retries: getFile often fails transiently on the network."""
        for attempt in range(attempts):
            try:
                return await bot.get_file(file_id)
            except Exception as e:
                if "file is too big" in str(e).lower():
                    raise
                if attempt < attempts - 1:
                    logger.warning(f"get_file attempt {attempt+1} failed: {e}, retrying...")
                    await asyncio.sleep(1)
                else:
                    raise

    def new_path(self, filename: str | None, fallback: str = "file") -> str:
        """Path for a new upload, in a folder of its own.

        The name stays readable for Claude, and files with the same name do not
        overwrite each other.
        """
        os.makedirs(self.upload_dir, exist_ok=True)
        folder = tempfile.mkdtemp(prefix=_FOLDER_PREFIX, dir=self.upload_dir)
        return os.path.join(folder, _safe_name(filename, fallback))

    async def _save(self, file, filename: str | None, *, file_id: str, kind: str, owner: Hashable, fallback: str = "file") -> str:
        """Download to a new path and remember the file. Returns the path."""
        local_path = self.new_path(filename, fallback)
        try:
            await file.download_to_drive(local_path)
        except BaseException:
            self._remove(local_path)
            raise
        self._files.append(local_path)
        self._meta[local_path] = {
            "file_id": file_id,
            "filename": os.path.basename(local_path),
            "kind": kind,
        }
        self._owners[local_path] = owner
        logger.info(f"Saved {kind}: {local_path}")
        return local_path

    async def save_photo(self, photo: PhotoSize, bot, owner: Hashable = None) -> str:
        """Download a photo and return local path."""
        file = await self._get_file(photo.file_id, bot)
        ext = Path(file.file_path).suffix if file.file_path else ".jpg"
        name = f"photo_{photo.file_unique_id}{ext}"
        return await self._save(file, name, file_id=photo.file_id, kind="photo", owner=owner)

    async def save_document(self, doc: Document, bot, owner: Hashable = None) -> str:
        """Download a document and return local path."""
        file = await self._get_file(doc.file_id, bot)
        return await self._save(
            file, doc.file_name, file_id=doc.file_id, kind="document", owner=owner,
            fallback=f"file_{doc.file_unique_id}",
        )

    async def save_audio(self, audio, bot, owner: Hashable = None) -> str:
        """Download an audio file (music track) and return local path.

        Telegram `Audio` carries file_name/performer/title; we preserve the
        original filename when present so downstream tools (music-library skill)
        get a sane name and extension."""
        file = await self._get_file(audio.file_id, bot)
        ext = (Path(file.file_path).suffix if file.file_path else "") or ".mp3"
        title = " - ".join(p for p in (audio.performer, audio.title) if p)
        name = audio.file_name or (f"{title}{ext}".replace("/", "_") if title else None)  # AC/DC
        return await self._save(
            file, name, file_id=audio.file_id, kind="audio", owner=owner,
            fallback=f"audio_{audio.file_unique_id}{ext}",
        )

    async def save_voice(self, voice: Voice, bot, owner: Hashable = None) -> str:
        """Download a voice message and return local path."""
        file = await self._get_file(voice.file_id, bot)
        name = f"voice_{voice.file_unique_id}.ogg"
        return await self._save(file, name, file_id=voice.file_id, kind="voice", owner=owner)

    async def _save_media(self, media, bot, *, kind: str, owner: Hashable = None, default_ext: str = ".mp4") -> str:
        """Download a video, video_note, or animation and return local path."""
        file_size = getattr(media, "file_size", None)
        if isinstance(file_size, int) and file_size > TELEGRAM_MAX_FILE_SIZE:
            raise ValueError(
                f"File is too big ({file_size / (1024 * 1024):.1f} MB; "
                f"Telegram Bot API limit is {TELEGRAM_MAX_FILE_SIZE // (1024 * 1024)} MB)"
            )
        file = await self._get_file(media.file_id, bot)
        ext = _media_extension(media, file.file_path, default_ext)
        fallback = f"{kind}_{media.file_unique_id}{ext}"
        file_name = getattr(media, "file_name", None)
        if file_name and not os.path.splitext(file_name)[1]:
            file_name = f"{file_name}{ext}"
        return await self._save(
            file, file_name, file_id=media.file_id, kind=kind, owner=owner, fallback=fallback,
        )

    async def save_video(self, video, bot, owner: Hashable = None) -> str:
        """Download a video message and return local path."""
        return await self._save_media(video, bot, kind="video", owner=owner)

    async def save_video_note(self, video_note, bot, owner: Hashable = None) -> str:
        """Download a video note (round video) and return local path."""
        return await self._save_media(video_note, bot, kind="video_note", owner=owner)

    async def save_animation(self, animation, bot, owner: Hashable = None) -> str:
        """Download an animation (GIF/MP4) and return local path."""
        return await self._save_media(animation, bot, kind="animation", owner=owner)

    async def redownload(self, file_id: str, filename: str, bot, owner: Hashable = None) -> str:
        """Re-download a file by its Telegram file_id (for recovering wiped uploads)."""
        file = await self._get_file(file_id, bot)
        return await self._save(file, filename, file_id=file_id, kind="redownload", owner=owner)

    async def transcribe_voice(self, ogg_path: str, api_key: str) -> str:
        """Transcribe voice message using Groq Whisper API."""
        try:
            # In a thread: the client is synchronous and would stop the whole bot meanwhile.
            return await asyncio.wait_for(
                asyncio.to_thread(self._transcribe, ogg_path, api_key), _TRANSCRIBE_TIMEOUT
            )
        except asyncio.TimeoutError:
            raise TimeoutError(f"no answer from Groq within {_TRANSCRIBE_TIMEOUT:.0f} s") from None

    @staticmethod
    def _transcribe(ogg_path: str, api_key: str) -> str:
        from groq import Groq

        # A thread cannot be cancelled: both attempts together must end within the limit.
        client = Groq(api_key=api_key, timeout=_TRANSCRIBE_TIMEOUT / 2, max_retries=1)
        try:
            with open(ogg_path, "rb") as f:
                transcription = client.audio.transcriptions.create(
                    file=(os.path.basename(ogg_path), f),
                    model="whisper-large-v3",
                )
            return transcription.text
        finally:
            with contextlib.suppress(Exception):
                client.close()

    def build_prompt(self, text: str, photo_paths: list[str], doc_paths: list[str]) -> str:
        """Build a prompt that includes references to uploaded files."""
        parts = []
        for path in photo_paths:
            parts.append(f"[User sent a photo: {path}]")
        for path in doc_paths:
            parts.append(f"[User sent a file: {path}]")
        if text:
            parts.append(text)
        return "\n".join(parts) if parts else text

    def _remove(self, path: str) -> None:
        """Delete a file and the folder that was made for it."""
        with contextlib.suppress(OSError):
            os.remove(path)
        folder = os.path.dirname(path)
        if os.path.basename(folder).startswith(_FOLDER_PREFIX):
            with contextlib.suppress(OSError):  # not empty: Claude has put something of its own there
                os.rmdir(folder)

    def reassign_owner(
        self,
        old_owner: Hashable,
        new_owner: Hashable,
        *,
        keep: list[str] | None = None,
    ) -> None:
        """Move tracked file ownership from old_owner to new_owner, except paths in keep."""
        keep_set = set(keep or [])
        for path in self._files:
            if path not in keep_set and self._owners.get(path) == old_owner:
                self._owners[path] = new_owner

    def cleanup(self, keep: list[str] | None = None, owner: Hashable = None):
        """Remove tracked files except those in `keep`; with `owner`, only that session's files.

        Files in `keep` (e.g. current buffer) survive cleanup — protects against
        wiping a file that was just downloaded for a turn that's about to start.
        """
        keep_set = set(keep or [])
        survivors: list[str] = []
        for path in self._files:
            if path in keep_set or (owner is not None and self._owners.get(path) != owner):
                survivors.append(path)
                continue
            self._remove(path)
            self._meta.pop(path, None)
            self._owners.pop(path, None)
            logger.debug(f"Cleaned up: {path}")
        self._files = survivors

    @staticmethod
    def _last_change(path: str) -> float:
        """Newest modification time of a file, or of a folder and everything in it."""
        paths = [path]
        for root, dirs, files in os.walk(path):
            paths += [os.path.join(root, name) for name in dirs + files]
        return max(os.lstat(p).st_mtime for p in paths)

    def cleanup_all(self, max_age_seconds: int = 86400):
        """Remove tracked files and stale files in upload dir.

        Files younger than `max_age_seconds` are kept — protects against wiping
        a file that arrived seconds before a bot restart, before the new session
        could read it. Default 24h.
        """
        # Wipe tracked files unconditionally except recent ones
        keep_recent: list[str] = []
        cutoff = time.time() - max_age_seconds
        for path in list(self._files):
            try:
                if os.path.getmtime(path) > cutoff:
                    keep_recent.append(path)
                    continue
            except OSError:
                pass
        self.cleanup(keep=keep_recent)

        # Also wipe strays in upload dir (not tracked by this instance): files, and
        # the folders of uploads. Only if nothing in them is newer than the cutoff.
        try:
            for f in os.listdir(self.upload_dir):
                fp = os.path.join(self.upload_dir, f)
                try:
                    if self._last_change(fp) > cutoff:
                        continue
                    if f.startswith(_FOLDER_PREFIX) and os.path.isdir(fp) and not os.path.islink(fp):
                        shutil.rmtree(fp)
                    else:
                        os.remove(fp)
                    logger.debug(f"Cleaned up stale: {fp}")
                except OSError:
                    pass
        except OSError:
            pass
