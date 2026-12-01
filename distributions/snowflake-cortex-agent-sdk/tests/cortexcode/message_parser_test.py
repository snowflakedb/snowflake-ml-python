"""Tests for message parser - mirrors test_message_parser.py from @anthropic-ai/claude-agent-sdk."""

from __future__ import annotations

from absl.testing import absltest
from cortex_agent_test_support import CortexAgentTestCase

from snowflake.cortex.agents.cortexcode._errors import MessageParseError
from snowflake.cortex.agents.cortexcode._internal.message_parser import parse_message
from snowflake.cortex.agents.cortexcode.types import (
    AssistantMessage,
    InitSystemMessage,
    ResultMessage,
    SystemMessage,
    SystemTextMessage,
    TaskNotificationMessage,
    TaskProgressMessage,
    TaskStartedMessage,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)


class TestParseUserMessage(CortexAgentTestCase):
    def test_basic(self) -> None:
        data = {
            "type": "user",
            "message": {"content": [{"type": "text", "text": "Hello"}]},
        }
        msg = parse_message(data)
        assert isinstance(msg, UserMessage)
        self.assertEqual(len(msg.content), 1)
        assert isinstance(msg.content[0], TextBlock)
        self.assertEqual(msg.content[0].text, "Hello")

    def test_with_uuid(self) -> None:
        data = {
            "type": "user",
            "uuid": "msg-abc123",
            "message": {"content": [{"type": "text", "text": "Hello"}]},
        }
        msg = parse_message(data)
        assert isinstance(msg, UserMessage)
        self.assertEqual(msg.uuid, "msg-abc123")

    def test_with_tool_use(self) -> None:
        data = {
            "type": "user",
            "message": {
                "content": [
                    {"type": "text", "text": "Let me read this file"},
                    {
                        "type": "tool_use",
                        "id": "tool_456",
                        "name": "Read",
                        "input": {"file_path": "/example.txt"},
                    },
                ],
            },
        }
        msg = parse_message(data)
        assert isinstance(msg, UserMessage)
        self.assertEqual(len(msg.content), 2)
        assert isinstance(msg.content[0], TextBlock)
        assert isinstance(msg.content[1], ToolUseBlock)
        self.assertEqual(msg.content[1].id, "tool_456")
        self.assertEqual(msg.content[1].name, "Read")

    def test_with_tool_result(self) -> None:
        data = {
            "type": "user",
            "message": {
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tool_789",
                        "content": "File contents here",
                    }
                ],
            },
        }
        msg = parse_message(data)
        assert isinstance(msg, UserMessage)
        assert isinstance(msg.content[0], ToolResultBlock)
        self.assertEqual(msg.content[0].tool_use_id, "tool_789")

    def test_with_tool_result_error(self) -> None:
        data = {
            "type": "user",
            "message": {
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": "Not found",
                        "is_error": True,
                    }
                ],
            },
        }
        msg = parse_message(data)
        assert isinstance(msg, UserMessage)
        first_block = msg.content[0]
        assert isinstance(first_block, ToolResultBlock)
        self.assertIs(first_block.is_error, True)

    def test_inside_subagent(self) -> None:
        data = {
            "type": "user",
            "message": {"content": [{"type": "text", "text": "Hello"}]},
            "parent_tool_use_id": "toolu_01Xrwd5Y13sEHtzScxR77So8",
        }
        msg = parse_message(data)
        assert isinstance(msg, UserMessage)
        self.assertEqual(msg.parent_tool_use_id, "toolu_01Xrwd5Y13sEHtzScxR77So8")

    def test_with_tool_use_result(self) -> None:
        tool_result_data = {"filePath": "/path/to/file.py", "oldString": "old", "newString": "new"}
        data = {
            "type": "user",
            "message": {
                "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "Updated."}],
            },
            "uuid": "u1",
            "tool_use_result": tool_result_data,
        }
        msg = parse_message(data)
        assert isinstance(msg, UserMessage)
        self.assertEqual(msg.tool_use_result, tool_result_data)
        assert msg.tool_use_result is not None
        self.assertEqual(msg.tool_use_result["filePath"], "/path/to/file.py")

    def test_string_content(self) -> None:
        data = {
            "type": "user",
            "message": {"content": "Simple string content"},
        }
        msg = parse_message(data)
        assert isinstance(msg, UserMessage)
        self.assertEqual(msg.content, "Simple string content")

    def test_missing_fields(self) -> None:
        with self.assertRaisesRegex(MessageParseError, "Missing required field in user message"):
            parse_message({"type": "user"})


class TestParseAssistantMessage(CortexAgentTestCase):
    def test_basic(self) -> None:
        data = {
            "type": "assistant",
            "message": {
                "content": [{"type": "text", "text": "Hello"}],
                "model": "claude-sonnet-4-6",
            },
        }
        msg = parse_message(data)
        assert isinstance(msg, AssistantMessage)
        self.assertEqual(len(msg.content), 1)
        assert isinstance(msg.content[0], TextBlock)

    def test_with_thinking(self) -> None:
        data = {
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "thinking", "thinking": "Let me think...", "signature": "sig-123"},
                    {"type": "text", "text": "Here's my response"},
                ],
                "model": "claude-sonnet-4-6",
            },
        }
        msg = parse_message(data)
        assert isinstance(msg, AssistantMessage)
        assert isinstance(msg.content[0], ThinkingBlock)
        self.assertEqual(msg.content[0].thinking, "Let me think...")
        self.assertEqual(msg.content[0].signature, "sig-123")
        assert isinstance(msg.content[1], TextBlock)

    def test_with_tool_use(self) -> None:
        data = {
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "text", "text": "Reading file"},
                    {
                        "type": "tool_use",
                        "id": "t1",
                        "name": "Read",
                        "input": {"file_path": "/test.txt"},
                    },
                ],
                "model": "test",
            },
        }
        msg = parse_message(data)
        assert isinstance(msg, AssistantMessage)
        assert isinstance(msg.content[1], ToolUseBlock)

    def test_inside_subagent(self) -> None:
        data = {
            "type": "assistant",
            "message": {
                "content": [{"type": "text", "text": "Hello"}],
                "model": "test",
            },
            "parent_tool_use_id": "toolu_01Xrwd5Y13sEHtzScxR77So8",
        }
        msg = parse_message(data)
        assert isinstance(msg, AssistantMessage)
        self.assertEqual(msg.parent_tool_use_id, "toolu_01Xrwd5Y13sEHtzScxR77So8")

    def test_without_error(self) -> None:
        data = {
            "type": "assistant",
            "message": {
                "content": [{"type": "text", "text": "Hello"}],
                "model": "test",
            },
        }
        msg = parse_message(data)
        assert isinstance(msg, AssistantMessage)
        self.assertIsNone(msg.error)

    def test_with_authentication_error(self) -> None:
        data = {
            "type": "assistant",
            "message": {
                "content": [{"type": "text", "text": "Invalid API key"}],
                "model": "<synthetic>",
                "usage": {"input_tokens": 1, "output_tokens": 2},
            },
            "error": "authentication_failed",
        }
        msg = parse_message(data)
        assert isinstance(msg, AssistantMessage)
        self.assertEqual(msg.error, "authentication_failed")
        self.assertEqual(msg.usage, {"input_tokens": 1, "output_tokens": 2})

    def test_with_rate_limit_error(self) -> None:
        data = {
            "type": "assistant",
            "message": {
                "content": [{"type": "text", "text": "Rate limit exceeded"}],
                "model": "<synthetic>",
            },
            "error": "rate_limit",
        }
        msg = parse_message(data)
        assert isinstance(msg, AssistantMessage)
        self.assertEqual(msg.error, "rate_limit")

    def test_unknown_content_block_dropped(self) -> None:
        data = {
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "text", "text": "Hello"},
                    {"type": "future_block_type", "data": "something"},
                    {"type": "text", "text": "World"},
                ],
                "model": "test",
            },
        }
        msg = parse_message(data)
        assert isinstance(msg, AssistantMessage)
        # Unknown block should be dropped, not wrapped
        self.assertEqual(len(msg.content), 2)
        assert isinstance(msg.content[0], TextBlock)
        self.assertEqual(msg.content[0].text, "Hello")
        assert isinstance(msg.content[1], TextBlock)
        self.assertEqual(msg.content[1].text, "World")

    def test_missing_fields(self) -> None:
        with self.assertRaisesRegex(MessageParseError, "Missing required field in assistant message"):
            parse_message({"type": "assistant"})


class TestParseSystemMessage(CortexAgentTestCase):
    def test_basic(self) -> None:
        data = {"type": "system", "subtype": "start"}
        msg = parse_message(data)
        assert isinstance(msg, SystemMessage)
        self.assertEqual(msg.subtype, "start")

    def test_init(self) -> None:
        data = {
            "type": "system",
            "subtype": "init",
            "uuid": "uuid-init",
            "session_id": "session-1",
            "claude_code_version": "1.2.3",
            "cwd": "/tmp/project",
            "model": "claude-sonnet-4-5",
            "tools": ["Read", "Edit"],
            "mcp_servers": [],
            "permissionMode": "default",
            "apiKeySource": "simulator",
            "slash_commands": [],
            "output_style": "concise",
            "skills": ["test-skill"],
            "plugins": [],
        }
        msg = parse_message(data)
        assert isinstance(msg, InitSystemMessage)
        assert isinstance(msg, SystemMessage)
        self.assertEqual(msg.subtype, "init")
        self.assertEqual(msg.session_id, "session-1")
        self.assertEqual(msg.skills, ["test-skill"])
        self.assertEqual(msg.permission_mode, "default")
        self.assertEqual(msg.api_key_source, "simulator")
        self.assertIs(msg.data, data)

    def test_task_started(self) -> None:
        data = {
            "type": "system",
            "subtype": "task_started",
            "task_id": "task-abc",
            "description": "Working",
            "uuid": "uuid-1",
            "session_id": "session-1",
            "tool_use_id": "toolu_01",
            "task_type": "background",
        }
        msg = parse_message(data)
        assert isinstance(msg, TaskStartedMessage)
        self.assertEqual(msg.task_id, "task-abc")
        self.assertEqual(msg.description, "Working")
        self.assertEqual(msg.tool_use_id, "toolu_01")
        self.assertEqual(msg.task_type, "background")

    def test_task_started_optional_fields_absent(self) -> None:
        data = {
            "type": "system",
            "subtype": "task_started",
            "task_id": "t1",
            "description": "desc",
            "uuid": "u1",
            "session_id": "s1",
        }
        msg = parse_message(data)
        assert isinstance(msg, TaskStartedMessage)
        self.assertIsNone(msg.tool_use_id)
        self.assertIsNone(msg.task_type)

    def test_task_progress(self) -> None:
        data = {
            "type": "system",
            "subtype": "task_progress",
            "task_id": "task-abc",
            "description": "Halfway",
            "usage": {"total_tokens": 1234, "tool_uses": 5, "duration_ms": 9876},
            "last_tool_name": "Read",
            "uuid": "uuid-2",
            "session_id": "session-1",
        }
        msg = parse_message(data)
        assert isinstance(msg, TaskProgressMessage)
        self.assertEqual(msg.usage["total_tokens"], 1234)
        self.assertEqual(msg.last_tool_name, "Read")

    def test_task_notification(self) -> None:
        data = {
            "type": "system",
            "subtype": "task_notification",
            "task_id": "task-abc",
            "status": "completed",
            "output_file": "/tmp/out.md",
            "summary": "All done",
            "uuid": "uuid-3",
            "session_id": "session-1",
        }
        msg = parse_message(data)
        assert isinstance(msg, TaskNotificationMessage)
        self.assertEqual(msg.status, "completed")
        self.assertEqual(msg.output_file, "/tmp/out.md")

    def test_task_notification_optional_fields_absent(self) -> None:
        data = {
            "type": "system",
            "subtype": "task_notification",
            "task_id": "t1",
            "status": "failed",
            "output_file": "/o",
            "summary": "Boom",
            "uuid": "u3",
            "session_id": "s1",
        }
        msg = parse_message(data)
        assert isinstance(msg, TaskNotificationMessage)
        self.assertIsNone(msg.usage)
        self.assertIsNone(msg.tool_use_id)

    def test_backward_compat_isinstance(self) -> None:
        """Typed task messages are still SystemMessage instances."""
        data = {
            "type": "system",
            "subtype": "task_started",
            "task_id": "t1",
            "description": "desc",
            "uuid": "u1",
            "session_id": "s1",
        }
        msg = parse_message(data)
        assert isinstance(msg, SystemMessage)
        assert isinstance(msg, TaskStartedMessage)

    def test_unknown_subtype(self) -> None:
        data = {"type": "system", "subtype": "some_future_subtype", "foo": "bar"}
        msg = parse_message(data)
        assert isinstance(msg, SystemMessage)
        self.assertIs(type(msg), SystemMessage)
        self.assertEqual(msg.subtype, "some_future_subtype")

    def test_missing_fields(self) -> None:
        with self.assertRaisesRegex(MessageParseError, "Missing required field in system message"):
            parse_message({"type": "system"})

    def test_system_message_text(self) -> None:
        data = {
            "type": "system_message",
            "content": "[Hook] hello",
            "session_id": "session-123",
        }
        msg = parse_message(data)
        assert isinstance(msg, SystemTextMessage)
        assert isinstance(msg, SystemMessage)
        self.assertEqual(msg.subtype, "system_message")
        self.assertEqual(msg.content, "[Hook] hello")
        self.assertEqual(msg.session_id, "session-123")

    def test_system_message_text_missing_content(self) -> None:
        with self.assertRaisesRegex(MessageParseError, "Missing required field in system_message"):
            parse_message({"type": "system_message"})


class TestParseResultMessage(CortexAgentTestCase):
    def test_basic(self) -> None:
        data = {
            "type": "result",
            "subtype": "success",
            "duration_ms": 1000,
            "duration_api_ms": 500,
            "is_error": False,
            "num_turns": 2,
            "session_id": "session_123",
        }
        msg = parse_message(data)
        assert isinstance(msg, ResultMessage)
        self.assertEqual(msg.subtype, "success")
        self.assertIsNone(msg.stop_reason)

    def test_with_stop_reason(self) -> None:
        data = {
            "type": "result",
            "subtype": "success",
            "duration_ms": 1000,
            "duration_api_ms": 500,
            "is_error": False,
            "num_turns": 2,
            "session_id": "s1",
            "stop_reason": "end_turn",
            "result": "Done",
        }
        msg = parse_message(data)
        assert isinstance(msg, ResultMessage)
        self.assertEqual(msg.stop_reason, "end_turn")
        self.assertEqual(msg.result, "Done")

    def test_with_null_stop_reason(self) -> None:
        data = {
            "type": "result",
            "subtype": "error_max_turns",
            "duration_ms": 1000,
            "duration_api_ms": 500,
            "is_error": True,
            "num_turns": 10,
            "session_id": "s1",
            "stop_reason": None,
        }
        msg = parse_message(data)
        assert isinstance(msg, ResultMessage)
        self.assertIsNone(msg.stop_reason)

    def test_with_structured_output(self) -> None:
        data = {
            "type": "result",
            "subtype": "success",
            "duration_ms": 1000,
            "duration_api_ms": 800,
            "is_error": False,
            "num_turns": 1,
            "session_id": "s1",
            "structured_output": {"answer": 42},
        }
        msg = parse_message(data)
        assert isinstance(msg, ResultMessage)
        self.assertEqual(msg.structured_output, {"answer": 42})

    def test_with_permission_denials(self) -> None:
        data = {
            "type": "result",
            "subtype": "error_during_execution",
            "duration_ms": 1000,
            "duration_api_ms": 800,
            "is_error": True,
            "num_turns": 1,
            "session_id": "s1",
            "permission_denials": [
                {
                    "tool_name": "Bash",
                    "tool_use_id": "toolu_123",
                    "tool_input": {"command": "rm -rf /tmp/demo"},
                }
            ],
        }
        msg = parse_message(data)
        assert isinstance(msg, ResultMessage)
        self.assertIsNotNone(msg.permission_denials)
        assert msg.permission_denials is not None
        self.assertEqual(msg.permission_denials[0]["tool_name"], "Bash")

    def test_structured_output_none_when_absent(self) -> None:
        data = {
            "type": "result",
            "subtype": "success",
            "duration_ms": 100,
            "is_error": False,
            "num_turns": 1,
            "session_id": "s1",
        }
        msg = parse_message(data)
        assert isinstance(msg, ResultMessage)
        self.assertIsNone(msg.structured_output)

    def test_structured_output_validation_error(self) -> None:
        data = {
            "type": "result",
            "subtype": "error_max_structured_output_retries",
            "duration_ms": 500,
            "is_error": True,
            "num_turns": 3,
            "session_id": "s1",
            "errors": ["Output did not match the provided JSON Schema"],
        }
        msg = parse_message(data)
        assert isinstance(msg, ResultMessage)
        self.assertEqual(msg.subtype, "error_max_structured_output_retries")
        self.assertIs(msg.is_error, True)
        self.assertIsNone(msg.structured_output)
        self.assertEqual(msg.errors, ["Output did not match the provided JSON Schema"])

    def test_minimal_fields(self) -> None:
        """Coco CLI sends minimal result messages; missing fields get defaults."""
        msg = parse_message({"type": "result", "subtype": "success"})
        assert isinstance(msg, ResultMessage)
        self.assertEqual(msg.subtype, "success")
        self.assertEqual(msg.duration_ms, 0)
        self.assertEqual(msg.duration_api_ms, 0)
        self.assertIs(msg.is_error, False)
        self.assertEqual(msg.num_turns, 0)


class TestParseErrors(CortexAgentTestCase):
    def test_invalid_data_type(self) -> None:
        with self.assertRaisesRegex(MessageParseError, "Invalid message data type"):
            parse_message("not a dict")  # type: ignore[arg-type]

    def test_missing_type_field(self) -> None:
        with self.assertRaisesRegex(MessageParseError, "Message missing 'type' field"):
            parse_message({"message": {"content": []}})

    def test_unknown_message_type(self) -> None:
        result = parse_message({"type": "unknown_type"})
        self.assertIsNone(result)

    def test_error_contains_data(self) -> None:
        data = {"type": "assistant"}
        with self.assertRaises(MessageParseError) as exc_info:
            parse_message(data)
        self.assertEqual(exc_info.exception.data, data)


if __name__ == "__main__":
    absltest.main()
