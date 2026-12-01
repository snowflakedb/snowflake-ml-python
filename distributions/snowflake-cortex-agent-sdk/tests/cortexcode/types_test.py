"""Tests for Coco SDK type definitions.

Mirrors test_types.py from @anthropic-ai/claude-agent-sdk.
"""

from absl.testing import absltest
from cortex_agent_test_support import CortexAgentTestCase

from snowflake.cortex.agents.cortexcode import (
    AssistantMessage,
    CortexCodeAgentOptions,
    McpHttpServerConfig,
    McpSSEServerConfig,
    McpStdioServerConfig,
    ResultMessage,
)
from snowflake.cortex.agents.cortexcode.types import (
    PermissionMode,
    PermissionUpdate,
    TextBlock,
    ThinkingBlock,
    ToolPermissionContext,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)


class TestMessageTypes(CortexAgentTestCase):
    """Test message type creation and validation."""

    def test_user_message_creation(self) -> None:
        msg = UserMessage(content="Hello, Cortex!")
        self.assertEqual(msg.content, "Hello, Cortex!")

    def test_user_message_with_content_blocks(self) -> None:
        msg = UserMessage(content=[TextBlock(text="hello")])
        self.assertEqual(len(msg.content), 1)
        first = msg.content[0]
        assert isinstance(first, TextBlock)
        self.assertEqual(first.text, "hello")

    def test_assistant_message_with_text(self) -> None:
        text_block = TextBlock(text="Hello, human!")
        msg = AssistantMessage(content=[text_block], model="claude-sonnet-4-6")
        self.assertEqual(len(msg.content), 1)
        first = msg.content[0]
        assert isinstance(first, TextBlock)
        self.assertEqual(first.text, "Hello, human!")

    def test_assistant_message_with_thinking(self) -> None:
        thinking_block = ThinkingBlock(thinking="I'm thinking...", signature="sig-123")
        msg = AssistantMessage(content=[thinking_block], model="claude-sonnet-4-6")
        self.assertEqual(len(msg.content), 1)
        first = msg.content[0]
        assert isinstance(first, ThinkingBlock)
        self.assertEqual(first.thinking, "I'm thinking...")
        self.assertEqual(first.signature, "sig-123")

    def test_tool_use_block(self) -> None:
        block = ToolUseBlock(id="tool-123", name="Read", input={"file_path": "/test.txt"})
        self.assertEqual(block.id, "tool-123")
        self.assertEqual(block.name, "Read")
        self.assertEqual(block.input["file_path"], "/test.txt")

    def test_tool_result_block(self) -> None:
        block = ToolResultBlock(tool_use_id="tool-123", content="File contents here", is_error=False)
        self.assertEqual(block.tool_use_id, "tool-123")
        self.assertEqual(block.content, "File contents here")
        self.assertIs(block.is_error, False)

    def test_result_message(self) -> None:
        msg = ResultMessage(
            subtype="success",
            duration_ms=1500,
            duration_api_ms=1200,
            is_error=False,
            num_turns=1,
            session_id="session-123",
            total_cost_usd=0.01,
        )
        self.assertEqual(msg.subtype, "success")
        self.assertEqual(msg.total_cost_usd, 0.01)
        self.assertEqual(msg.session_id, "session-123")

    def test_result_message_stop_reason(self) -> None:
        msg = ResultMessage(
            subtype="success",
            duration_ms=1000,
            duration_api_ms=800,
            is_error=False,
            num_turns=2,
            session_id="s1",
            stop_reason="end_turn",
        )
        self.assertEqual(msg.stop_reason, "end_turn")

    def test_result_message_structured_output(self) -> None:
        msg = ResultMessage(
            subtype="success",
            duration_ms=1000,
            duration_api_ms=800,
            is_error=False,
            num_turns=1,
            session_id="s1",
            structured_output={"answer": 42},
        )
        self.assertEqual(msg.structured_output, {"answer": 42})


class TestOptions(CortexAgentTestCase):
    """Test CortexCodeAgentOptions configuration."""

    def test_default_options(self) -> None:
        options = CortexCodeAgentOptions()
        self.assertEqual(options.allowed_tools, [])
        self.assertEqual(options.disallowed_tools, [])
        self.assertIsNone(options.permission_mode)
        self.assertIsNone(options.model)
        self.assertIs(options.no_mcp, False)
        self.assertIs(options.only_explicit_plugins, False)
        self.assertIs(options.only_explicit_skills, False)
        self.assertIsNone(options.max_turns)

    def test_options_with_tools(self) -> None:
        options = CortexCodeAgentOptions(
            allowed_tools=["Read", "Write", "Edit"],
            disallowed_tools=["Bash"],
        )
        self.assertEqual(options.allowed_tools, ["Read", "Write", "Edit"])
        self.assertEqual(options.disallowed_tools, ["Bash"])

    def test_options_with_permission_mode(self) -> None:
        modes: list[PermissionMode] = ["default", "autoAcceptPlans", "plan", "bypassPermissions"]
        for mode in modes:
            options = CortexCodeAgentOptions(permission_mode=mode)
            self.assertEqual(options.permission_mode, mode)

    def test_options_with_model(self) -> None:
        options = CortexCodeAgentOptions(model="claude-sonnet-4-6")
        self.assertEqual(options.model, "claude-sonnet-4-6")

    def test_options_with_session_continuation(self) -> None:
        options = CortexCodeAgentOptions(resume="session-123")
        self.assertEqual(options.resume, "session-123")

    def test_options_with_output_format(self) -> None:
        schema = {"type": "object", "properties": {"answer": {"type": "number"}}}
        options = CortexCodeAgentOptions(output_format={"type": "json_schema", "schema": schema})
        assert options.output_format is not None
        self.assertEqual(options.output_format["schema"], schema)

    def test_options_with_system_prompt_preset_without_explicit_preset(self) -> None:
        options = CortexCodeAgentOptions(system_prompt={"type": "preset", "append": "Be concise."})
        self.assertEqual(options.system_prompt, {"type": "preset", "append": "Be concise."})

    def test_options_with_tools_preset_without_explicit_preset(self) -> None:
        options = CortexCodeAgentOptions(tools={"type": "preset"})
        self.assertEqual(options.tools, {"type": "preset"})

    def test_options_with_extra_args(self) -> None:
        options = CortexCodeAgentOptions(extra_args={"debug-to-stderr": None, "timeout": "30"})
        self.assertEqual(options.extra_args, {"debug-to-stderr": None, "timeout": "30"})

    def test_permission_update_from_dict(self) -> None:
        update = PermissionUpdate.from_dict(
            {
                "type": "addRules",
                "behavior": "allow",
                "destination": "session",
                "rules": [{"toolName": "Bash", "ruleContent": "echo:*"}],
            }
        )
        self.assertEqual(update.type, "addRules")
        self.assertEqual(update.behavior, "allow")
        self.assertEqual(update.destination, "session")
        assert update.rules is not None
        self.assertEqual(update.rules[0].tool_name, "Bash")

    def test_tool_permission_context_fields(self) -> None:
        context = ToolPermissionContext(
            blocked_path="/tmp/demo",
            decision_reason="test",
            tool_use_id="toolu_123",
            agent_id="agent-1",
        )
        self.assertEqual(context.blocked_path, "/tmp/demo")
        self.assertEqual(context.decision_reason, "test")
        self.assertEqual(context.tool_use_id, "toolu_123")
        self.assertEqual(context.agent_id, "agent-1")


class TestMcpTypes(CortexAgentTestCase):
    """Test public MCP type exports."""

    def test_transport_config_types_are_exported(self) -> None:
        stdio: McpStdioServerConfig = {"command": "node", "args": ["server.js"]}
        http: McpHttpServerConfig = {"type": "http", "url": "http://127.0.0.1/mcp"}
        sse: McpSSEServerConfig = {"type": "sse", "url": "http://127.0.0.1/sse"}

        self.assertEqual(stdio["command"], "node")
        self.assertEqual(http["type"], "http")
        self.assertEqual(sse["type"], "sse")


if __name__ == "__main__":
    absltest.main()
