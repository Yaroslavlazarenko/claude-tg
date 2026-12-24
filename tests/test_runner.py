"""Tests for Claude Code stream-json event parsing and queue-based reader."""
import asyncio
import json
import pytest
from claude_tg.runner import StreamParser, RunnerEvent, EventType, ClaudeRunner, _EOF, _Error, _Cancelled


def make_text_delta(text: str) -> dict:
    return {
        "type": "stream_event",
        "event": {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": text},
        },
        "session_id": "test-session",
    }


def make_tool_start(name: str, tool_id: str = "toolu_123") -> dict:
    return {
        "type": "stream_event",
        "event": {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "id": tool_id, "name": name, "input": {}},
        },
        "session_id": "test-session",
    }


def make_assistant_tool_use(name: str, input_data: dict) -> dict:
    return {
        "type": "assistant",
        "message": {
            "content": [
                {"type": "tool_use", "id": "toolu_123", "name": name, "input": input_data}
            ]
        },
        "session_id": "test-session",
    }


def make_tool_result(content: str, is_error: bool = False) -> dict:
    return {
        "type": "user",
        "message": {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "content": content,
                    "is_error": is_error,
                    "tool_use_id": "toolu_123",
                }
            ],
        },
        "session_id": "test-session",
    }


def make_result(session_id: str = "test-session", duration_ms: int = 5000, num_turns: int = 3, cost: float = 0.05) -> dict:
    return {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "duration_ms": duration_ms,
        "num_turns": num_turns,
        "total_cost_usd": cost,
        "session_id": session_id,
        "result": "final text",
    }


def make_init(session_id: str = "test-session") -> dict:
    return {
        "type": "system",
        "subtype": "init",
        "session_id": session_id,
        "tools": ["Bash", "Read"],
        "model": "claude-sonnet-4-5-20250929",
    }


class TestStreamParser:
    def setup_method(self):
        self.parser = StreamParser()

    def test_text_delta(self):
        event = self.parser.parse(make_text_delta("hello"))
        assert event.type == EventType.TEXT_DELTA
        assert event.text == "hello"

    def test_tool_start(self):
        event = self.parser.parse(make_tool_start("Read"))
        assert event.type == EventType.TOOL_START
        assert event.tool_name == "Read"

    def test_assistant_tool_use(self):
        event = self.parser.parse(
            make_assistant_tool_use("Read", {"file_path": "/tmp/test.py"})
        )
        assert event.type == EventType.TOOL_USE
        assert event.tool_name == "Read"
        assert event.tool_input == {"file_path": "/tmp/test.py"}

    def test_tool_result(self):
        event = self.parser.parse(make_tool_result("file contents here"))
        assert event.type == EventType.TOOL_RESULT
        assert event.text == "file contents here"

    def test_tool_result_error(self):
        event = self.parser.parse(make_tool_result("not found", is_error=True))
        assert event.type == EventType.TOOL_RESULT
        assert event.is_error is True

    def test_result(self):
        event = self.parser.parse(make_result())
        assert event.type == EventType.RESULT
        assert event.session_id == "test-session"
        assert event.duration_ms == 5000
        assert event.num_turns == 3

    def test_init(self):
        event = self.parser.parse(make_init())
        assert event.type == EventType.INIT
        assert event.session_id == "test-session"

    def test_unknown_event_returns_none(self):
        event = self.parser.parse({"type": "system", "subtype": "hook_started"})
        assert event is None

    def test_message_stop_returns_none(self):
        event = self.parser.parse(
            {"type": "stream_event", "event": {"type": "message_stop"}, "session_id": "x"}
        )
        assert event is None

    def test_user_string_content_does_not_crash(self):
        # /compact emits user events with string content (summary and <local-command-stdout>)
        assert self.parser.parse({
            "type": "user",
            "message": {"role": "user", "content": "<local-command-stdout>Compacted </local-command-stdout>"},
        }) is None
        assert self.parser.parse({
            "type": "assistant",
            "message": {"role": "assistant", "content": "plain string"},
        }) is None

    def test_compact_boundary_emits_summary(self):
        event = self.parser.parse({
            "type": "system",
            "subtype": "compact_boundary",
            "compact_metadata": {"trigger": "manual", "pre_tokens": 15000, "post_tokens": 3000},
        })
        assert event is not None
        assert event.type == EventType.TEXT_DELTA
        assert "15,000" in event.text and "3,000" in event.text


class TestEventQueue:
    """Tests for the queue-based background reader methods."""

    def _make_runner(self) -> ClaudeRunner:
        return ClaudeRunner("/tmp")

    @pytest.mark.asyncio
    async def test_drain_pending_empty_queue(self):
        runner = self._make_runner()
        await runner._drain_pending()
        assert runner._event_queue.empty()

    @pytest.mark.asyncio
    async def test_drain_pending_clears_events(self):
        runner = self._make_runner()
        await runner._event_queue.put(RunnerEvent(type=EventType.TEXT_DELTA, text="x"))
        await runner._event_queue.put(RunnerEvent(type=EventType.RESULT, session_id="s1"))
        await runner._drain_pending()
        assert runner._event_queue.empty()

    @pytest.mark.asyncio
    async def test_drain_pending_preserves_eof(self):
        runner = self._make_runner()
        await runner._event_queue.put(RunnerEvent(type=EventType.TEXT_DELTA, text="x"))
        await runner._event_queue.put(_EOF(stderr="died", returncode=1))
        await runner._drain_pending()
        # EOF should be back in queue
        assert not runner._event_queue.empty()
        item = runner._event_queue.get_nowait()
        assert isinstance(item, _EOF)
        assert item.stderr == "died"

    @pytest.mark.asyncio
    async def test_read_until_result_stops_at_result(self):
        runner = self._make_runner()
        await runner._event_queue.put(RunnerEvent(type=EventType.TEXT_DELTA, text="hi"))
        await runner._event_queue.put(RunnerEvent(type=EventType.RESULT, session_id="s1"))
        await runner._event_queue.put(RunnerEvent(type=EventType.TEXT_DELTA, text="orphan"))

        events = []
        async for e in runner._read_until_result():
            events.append(e)

        assert len(events) == 2
        assert events[0].type == EventType.TEXT_DELTA
        assert events[0].text == "hi"
        assert events[1].type == EventType.RESULT
        # Orphan still in queue
        assert not runner._event_queue.empty()

    @pytest.mark.asyncio
    async def test_read_until_result_handles_eof(self):
        runner = self._make_runner()
        await runner._event_queue.put(_EOF(stderr="something broke", returncode=1))

        events = []
        async for e in runner._read_until_result():
            events.append(e)

        assert len(events) == 1
        assert "something broke" in events[0].text

    @pytest.mark.asyncio
    async def test_read_until_result_handles_eof_clean(self):
        runner = self._make_runner()
        await runner._event_queue.put(_EOF(stderr="", returncode=0))

        events = []
        async for e in runner._read_until_result():
            events.append(e)

        # Даже на чистом выходе (rc=0) без вывода шлём уведомление — иначе юзер
        # залипнет на «Thinking…», которое молча исчезнет (поведение с v0.7.4).
        assert len(events) == 1
        assert "without response" in events[0].text
        assert "rc=0" in events[0].text

    @pytest.mark.asyncio
    async def test_read_until_result_handles_error(self):
        runner = self._make_runner()
        await runner._event_queue.put(_Error(message="reader crash"))

        events = []
        async for e in runner._read_until_result():
            events.append(e)

        assert len(events) == 1
        assert "reader crash" in events[0].text

    @pytest.mark.asyncio
    async def test_multiple_results_only_first_consumed(self):
        """Simulates inject creating a second turn — only first RESULT consumed."""
        runner = self._make_runner()
        # Turn 1
        await runner._event_queue.put(RunnerEvent(type=EventType.TEXT_DELTA, text="turn1"))
        await runner._event_queue.put(RunnerEvent(type=EventType.RESULT, session_id="s1"))
        # Turn 2 (from inject)
        await runner._event_queue.put(RunnerEvent(type=EventType.TEXT_DELTA, text="turn2"))
        await runner._event_queue.put(RunnerEvent(type=EventType.RESULT, session_id="s1"))

        events = []
        async for e in runner._read_until_result():
            events.append(e)

        assert len(events) == 2
        assert events[0].text == "turn1"
        assert events[1].type == EventType.RESULT

        # Turn 2 events still in queue — will be drained next run()
        assert not runner._event_queue.empty()
        remaining = []
        while not runner._event_queue.empty():
            remaining.append(runner._event_queue.get_nowait())
        assert len(remaining) == 2
        assert remaining[0].text == "turn2"

    @pytest.mark.asyncio
    async def test_read_until_result_stops_on_cancelled(self):
        runner = self._make_runner()
        await runner._event_queue.put(_Cancelled())
        events = [e async for e in runner._read_until_result()]
        assert events == []

    def test_session_id_persists_and_clears(self, tmp_path):
        state = tmp_path / "sessions" / "12345.json"
        r1 = ClaudeRunner(work_dir=str(tmp_path), session_state_path=state)
        assert r1.session_id is None
        r1._save_persisted_session("sess-abc-123")
        assert state.exists()

        r2 = ClaudeRunner(work_dir=str(tmp_path), session_state_path=state)
        assert r2.session_id == "sess-abc-123"

        r2.clear_session()
        assert r2.session_id is None
        assert not state.exists()

    def test_assistant_text_fallback_when_no_stream_delta(self):
        parser = StreamParser()
        # Non-streaming response (stream=False): text arrives only in `assistant`
        ev = parser.parse({
            "type": "assistant",
            "message": {"content": [{"type": "text", "text": "Hello from fallback"}]},
            "session_id": "s1",
        })
        assert ev is not None
        assert ev.type == EventType.TEXT_DELTA
        assert ev.text == "Hello from fallback"

        # Streaming response: text_delta already arrived, so `assistant` must not duplicate it
        parser2 = StreamParser()
        d = parser2.parse(make_text_delta("streamed"))
        assert d is not None and d.type == EventType.TEXT_DELTA
        dup = parser2.parse({
            "type": "assistant",
            "message": {"content": [{"type": "text", "text": "streamed"}]},
            "session_id": "s1",
        })
        assert dup is None

    def test_parse_sdk_messages(self):
        from claude_agent_sdk import (
            AssistantMessage,
            ResultMessage,
            StreamEvent,
            SystemMessage,
            TextBlock,
            ToolResultBlock,
            ToolUseBlock,
            UserMessage,
        )

        parser = StreamParser()

        ev = parser.parse_sdk(SystemMessage(subtype="init", data={"session_id": "s-sdk"}))
        assert ev is not None and ev.type == EventType.INIT and ev.session_id == "s-sdk"

        ev = parser.parse_sdk(
            SystemMessage(
                subtype="compact_boundary",
                data={"compact_metadata": {"pre_tokens": 50000, "post_tokens": 12000}},
            )
        )
        assert ev is not None and ev.type == EventType.TEXT_DELTA and "50,000" in ev.text

        # Non-streaming fallback via AssistantMessage
        ev = parser.parse_sdk(AssistantMessage(content=[TextBlock(text="Fallback reply")], model="m"))
        assert ev is not None and ev.type == EventType.TEXT_DELTA and ev.text == "Fallback reply"

        # Streaming delta suppresses AssistantMessage text duplication
        ev = parser.parse_sdk(
            StreamEvent(
                uuid="u1",
                session_id="s-sdk",
                event={"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hi"}},
            )
        )
        assert ev is not None and ev.type == EventType.TEXT_DELTA and ev.text == "Hi"
        dup = parser.parse_sdk(AssistantMessage(content=[TextBlock(text="Hi")], model="m"))
        assert dup is None

        # ToolUseBlock resets _saw_text_delta
        ev = parser.parse_sdk(
            AssistantMessage(
                content=[ToolUseBlock(id="t1", name="Bash", input={"command": "ls"})],
                model="m",
                usage={"input_tokens": 1000, "cache_read_input_tokens": 49000},
            )
        )
        assert ev is not None and ev.type == EventType.TOOL_USE and ev.tool_name == "Bash"

        # ToolResultBlock (including multimodal)
        ev = parser.parse_sdk(
            UserMessage(
                content=[
                    ToolResultBlock(
                        tool_use_id="t1",
                        content=[
                            {"type": "text", "text": "ok"},
                            {"type": "image", "source": {"media_type": "image/png"}},
                        ],
                        is_error=False,
                    )
                ]
            )
        )
        assert ev is not None and ev.type == EventType.TOOL_RESULT
        assert "ok" in ev.text and "[image/png]" in ev.text

        # ResultMessage computes context_pct from last turn input and model_usage
        ev = parser.parse_sdk(
            ResultMessage(
                subtype="success",
                duration_ms=1234,
                duration_api_ms=1000,
                is_error=False,
                num_turns=2,
                session_id="s-sdk",
                total_cost_usd=0.05,
                result="done",
                model_usage={"m": {"contextWindow": 200000}},
            )
        )
        assert ev is not None and ev.type == EventType.RESULT
        assert ev.session_id == "s-sdk"
        assert ev.context_pct == 25.0
        assert ev.cost_usd == 0.05
        assert ev.text == "done"


