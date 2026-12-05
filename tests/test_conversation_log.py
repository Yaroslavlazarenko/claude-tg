"""Tests for ConversationLog persistence, Markdown mirror, and chat-history skill installation."""
import json
from pathlib import Path

from claude_tg.__main__ import _ensure_skill
from claude_tg.conversation_log import ConversationLog


class TestConversationLog:
    def test_writes_jsonl_and_markdown_transcript(self, tmp_path):
        log = ConversationLog(str(tmp_path))
        log.log_upload({"file_id": "f1", "filename": "doc.pdf", "kind": "document"})
        log.log_user("Привет, глянь файл", files=[{"file_id": "f1", "filename": "doc.pdf", "kind": "document"}])
        log.log_assistant("Готово, проверил doc.pdf.")
        log.log_receipt(["t1"], ok=True, reply="done")
        log.log_direct("Backup finished", source="cron")

        jsonl_lines = log.path.read_text(encoding="utf-8").strip().splitlines()
        assert len(jsonl_lines) == 5

        md_text = log.markdown_path.read_text(encoding="utf-8")
        assert "👤 user" in md_text
        assert "Привет, глянь файл" in md_text
        assert "[files: doc.pdf]" in md_text
        assert "🤖 assistant" in md_text
        assert "Готово, проверил doc.pdf." in md_text
        assert "📢 direct [cron]" in md_text
        # Service records should not clutter chat_history.md
        assert "receipt" not in md_text
        assert "upload" not in md_text

    def test_backfills_markdown_from_existing_jsonl(self, tmp_path):
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        jsonl_path = data_dir / "conversation_log.jsonl"
        jsonl_path.write_text(
            json.dumps({"role": "user", "text": "Старый вопрос про котёл", "ts": "2026-11-10T12:00:00+00:00"}, ensure_ascii=False)
            + "\n"
            + json.dumps({"role": "assistant", "text": "Ошибка LP решается вентилем", "ts": "2026-11-10T12:01:00+00:00"}, ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )

        log = ConversationLog(str(tmp_path))
        log.log_user("Новый вопрос")

        md_text = log.markdown_path.read_text(encoding="utf-8")
        assert "Старый вопрос про котёл" in md_text
        assert "Ошибка LP решается вентилем" in md_text
        assert "Новый вопрос" in md_text


class TestChatHistorySkillInstall:
    def test_ensure_skill_installs_with_resolved_work_dir(self, tmp_path):
        work_dir = tmp_path / "workspace"
        work_dir.mkdir()
        fake_home = tmp_path / "home"
        fake_home.mkdir()

        _ensure_skill(str(work_dir), home_dir=fake_home)

        skill_file = fake_home / ".claude" / "skills" / "chat-history" / "SKILL.md"
        assert skill_file.is_file()
        content = skill_file.read_text(encoding="utf-8")
        assert "name: chat-history" in content
        assert "__WORK_DIR__" not in content
        assert str(Path(work_dir).resolve()) + "/data/chat_history.md" in content
        assert str(Path(work_dir).resolve()) + "/data/conversation_log.jsonl" in content
