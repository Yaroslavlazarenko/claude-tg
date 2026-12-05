"""Tests for ConversationLog persistence, Markdown mirror, and history search."""
import asyncio
import json
import os
from unittest.mock import patch

from claude_tg.conversation_log import ConversationLog
from claude_tg.mcp_server import search_conversation_history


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

    def test_search_substring_case_insensitive_and_context(self, tmp_path):
        log = ConversationLog(str(tmp_path))
        log.log_user("Привет")
        log.log_assistant("Чем помочь?")
        log.log_user("Какой котёл у меня на квартире?")
        log.log_assistant("Airfel Digifel Duo, ошибка LP.")
        log.log_user("Спасибо")

        res = log.search("airfel", context_turns=1)
        assert "Found 1 match(es)" in res
        assert "Какой котёл у меня на квартире?" in res
        assert "Airfel Digifel Duo, ошибка LP." in res
        assert "Спасибо" in res
        assert "★" in res

    def test_search_role_date_regex_and_filename(self, tmp_path):
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        jsonl_path = data_dir / "conversation_log.jsonl"
        entries = [
            {"role": "user", "text": "Отправляю отчёт", "files": [{"filename": "G5_thesis.docx"}], "ts": "2026-11-29T10:00:00+00:00"},
            {"role": "assistant", "text": "Принял отчёт по диплому", "ts": "2026-11-29T10:01:00+00:00"},
            {"role": "user", "text": "Отчёт готов", "ts": "2026-12-03T15:00:00+00:00"},
        ]
        jsonl_path.write_text(
            "\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n",
            encoding="utf-8",
        )

        log = ConversationLog(str(tmp_path))
        assert "G5_thesis.docx" in log.search("G5_thesis")
        res_date = log.search(r"отч[её]т", role="user", since="2026-12-01", use_regex=True)
        assert "Found 1 match(es)" in res_date
        assert "Отчёт готов" in res_date
        assert "Отправляю отчёт" not in res_date

    def test_search_invalid_regex_and_empty_query(self, tmp_path):
        log = ConversationLog(str(tmp_path))
        log.log_user("hello")
        assert "Error" in log.search("")
        assert "invalid regex" in log.search("[unclosed", use_regex=True)
        assert "No matches found" in log.search("nonexistent_xyz")


class TestSearchConversationHistoryTool:
    def test_mcp_tool_searches_work_dir_log(self, tmp_path):
        log = ConversationLog(str(tmp_path))
        log.log_user("Проверь настройки MATLAB HPM16")
        log.log_assistant("fcar=53.333 kHz, Fsamp=2.24 MHz")

        with patch.dict(os.environ, {"CLAUDE_WORK_DIR": str(tmp_path)}, clear=False):
            result = asyncio.run(search_conversation_history("53.333"))

        assert "Found 1 match(es)" in result
        assert "HPM16" in result
        assert "53.333 kHz" in result
