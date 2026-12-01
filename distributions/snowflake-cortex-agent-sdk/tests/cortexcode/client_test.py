"""Tests for CortexCodeSDKClient and query() - mirrors test_client.py from @anthropic-ai/claude-agent-sdk."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any, TypedDict
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import anyio
from absl.testing import absltest
from cortex_agent_test_support import CortexAgentTestCase

from snowflake.cortex.agents.cortexcode import (
    CortexCodeAgentOptions,
    CortexCodeSDKClient,
    _convert_input_schema,
    create_sdk_mcp_server,
    query,
    tool,
)
from snowflake.cortex.agents.cortexcode.types import (
    AssistantMessage,
    BackgroundAgentInfo,
    Message,
    PermissionResult,
    PermissionResultDeny,
    ResultMessage,
    SendAgentMessageResult,
    ToolPermissionContext,
)


class ConvertInputSchemaTest(CortexAgentTestCase):
    def test_typed_dict_mcp_input_schema_preserves_fields(self) -> None:
        class LookupInput(TypedDict):
            query: str
            limit: int
            exact: bool

        self.assertEqual(
            _convert_input_schema(LookupInput),
            {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                    "exact": {"type": "boolean"},
                },
                "required": ["query", "limit", "exact"],
            },
        )


def _make_mock_transport(stdout_lines: list[str] | None = None) -> MagicMock:
    """Create a mock Transport that yields lines as parsed dicts."""
    transport = MagicMock()
    transport.pid = 42
    transport.connect = AsyncMock()
    transport.close = AsyncMock()
    transport.end_input = AsyncMock()
    transport.is_ready = Mock(return_value=True)

    lines = list(stdout_lines or [])
    writes: list[bytes] = []

    async def _write(data: str) -> None:
        writes.append(data.encode())

    transport.write = AsyncMock(side_effect=_write)
    transport._writes = writes

    async def _read_messages() -> AsyncIterator[dict[str, Any]]:
        for line in lines:
            yield json.loads(line)

    transport.read_messages = _read_messages
    return transport


ASSISTANT_MSG = json.dumps(
    {
        "type": "assistant",
        "message": {
            "content": [{"type": "text", "text": "Hello!"}],
            "model": "claude-sonnet-4-6",
        },
    }
)
RESULT_MSG = json.dumps(
    {
        "type": "result",
        "subtype": "success",
        "duration_ms": 1000,
        "duration_api_ms": 800,
        "is_error": False,
        "num_turns": 1,
        "session_id": "s1",
    }
)
INIT_RESPONSE = json.dumps(
    {
        "type": "control_response",
        "response": {
            "subtype": "success",
            "request_id": "req_1_00000000",
            "response": {"commands": []},
        },
    }
)


def _make_mock_transport_with_init(
    extra_lines: list[str] | None = None,
    control_responses: dict[str, dict[str, Any]] | None = None,
    control_errors: dict[str, str] | None = None,
) -> MagicMock:
    """Transport that responds to any control_request and then yields extra_lines.

    The reader stays alive until explicitly closed, so control requests sent
    after the payload is exhausted (e.g. interrupt) are still handled.

    `control_responses` maps a request subtype to the payload to answer it with;
    anything unmapped gets an empty payload, which is also how a CLI that does
    not implement a subtype replies. `control_errors` maps a request subtype to
    an error message, answering it with an error control_response instead —
    how a CLI rejects a request it understood but will not act on.
    """
    lines = list(extra_lines or [])
    responses = dict(control_responses or {})
    errors = dict(control_errors or {})
    writes: list[bytes] = []
    # Lazy queue — created inside the event loop on first use
    _queue: asyncio.Queue[dict[str, Any] | None] | None = None
    _closed = False

    def _get_queue() -> asyncio.Queue[dict[str, Any] | None]:
        import asyncio

        nonlocal _queue
        if _queue is None:
            _queue = asyncio.Queue()
        return _queue

    async def _write(data: str) -> None:
        writes.append(data.encode())
        msg = json.loads(data.strip())
        if msg.get("type") == "control_request":
            subtype = msg.get("request", {}).get("subtype")
            if subtype in errors:
                response = {
                    "type": "control_response",
                    "response": {
                        "subtype": "error",
                        "request_id": msg["request_id"],
                        "error": errors[subtype],
                    },
                }
            else:
                response = {
                    "type": "control_response",
                    "response": {
                        "subtype": "success",
                        "request_id": msg["request_id"],
                        "response": responses.get(subtype, {}),
                    },
                }
            await _get_queue().put(response)

    transport = MagicMock()
    transport.pid = 42
    transport.connect = AsyncMock()
    transport.end_input = AsyncMock()
    transport.is_ready = Mock(return_value=True)
    transport.write = AsyncMock(side_effect=_write)
    transport._writes = writes

    async def _close_impl() -> None:
        nonlocal _closed
        _closed = True
        await _get_queue().put(None)  # unblock reader

    transport.close = AsyncMock(side_effect=_close_impl)

    async def _read_messages() -> AsyncIterator[dict[str, Any]]:
        q = _get_queue()

        # Populate payload lines after one event loop tick so that the
        # initialize control_request is sent and queued first.
        async def _populate() -> None:
            await asyncio.sleep(0)
            for line in lines:
                await q.put(json.loads(line))
            await q.put(None)  # sentinel: payload done

        asyncio.ensure_future(_populate())

        while True:
            try:
                item = await asyncio.wait_for(q.get(), timeout=5.0)
            except asyncio.TimeoutError:
                break
            if item is None:
                if _closed:
                    break
                # Payload exhausted but connection still open — keep reading
                # so that late control requests (e.g. interrupt) can be handled
                continue
            yield item

    transport.read_messages = _read_messages
    return transport


class TestQueryFunction(CortexAgentTestCase):
    def test_query_yields_events_and_stops_at_result(self) -> None:
        transport = _make_mock_transport_with_init([ASSISTANT_MSG, RESULT_MSG])

        async def _test() -> list[Message]:
            events = []
            async for event in query(prompt="hello", options=CortexCodeAgentOptions(cwd="/tmp"), transport=transport):
                events.append(event)
            return events

        events = anyio.run(_test)
        self.assertEqual(len(events), 2)
        self.assertIsInstance(events[0], AssistantMessage)
        result = events[1]
        assert isinstance(result, ResultMessage)
        self.assertEqual(result.subtype, "success")

    def test_query_uses_cwd_default(self) -> None:
        transport = _make_mock_transport_with_init([RESULT_MSG])

        async def _test() -> None:
            async for _ in query(prompt="test", options=CortexCodeAgentOptions(cwd="/tmp"), transport=transport):
                pass

        anyio.run(_test)

    def test_query_preserves_options(self) -> None:
        transport = _make_mock_transport_with_init([RESULT_MSG])
        opts = CortexCodeAgentOptions(cwd="/my/dir", model="claude-sonnet-4-6", connection="my-conn")

        async def _test() -> None:
            async for _ in query(prompt="test", options=opts, transport=transport):
                pass

        anyio.run(_test)

    def test_query_ends_input_after_result_path_is_active(self) -> None:
        transport = _make_mock_transport_with_init([ASSISTANT_MSG, RESULT_MSG])

        async def _test() -> None:
            async for _ in query(
                prompt="hello",
                options=CortexCodeAgentOptions(cwd="/tmp"),
                transport=transport,
            ):
                pass

        anyio.run(_test)
        transport.end_input.assert_awaited_once()

    def test_query_error_responds_tool_permissions_without_callback(self) -> None:
        control_req = json.dumps(
            {
                "type": "control_request",
                "request_id": "req_can_use",
                "request": {
                    "subtype": "can_use_tool",
                    "tool_name": "Bash",
                    "input": {},
                    "permission_suggestions": None,
                    "blocked_path": None,
                },
            }
        )
        # The control_req is a request FROM the CLI to the SDK (can_use_tool).
        # SDK has no can_use_tool callback so it should error-respond and continue.
        transport = _make_mock_transport_with_init([control_req, ASSISTANT_MSG, RESULT_MSG])

        async def _test() -> list[Message]:
            events = []
            async for event in query(prompt="hello", options=CortexCodeAgentOptions(cwd="/tmp"), transport=transport):
                events.append(event)
            return events

        events = anyio.run(_test)

        # Control request should be auto-handled, not yielded
        self.assertEqual(len(events), 2)
        self.assertIsInstance(events[0], AssistantMessage)
        self.assertIsInstance(events[1], ResultMessage)

        # Verify a control_response was sent back
        responses = [json.loads(w.decode().strip()) for w in transport._writes if b"control_response" in w]
        self.assertGreaterEqual(len(responses), 1)
        can_use_tool_response = next(
            response for response in responses if response["response"]["request_id"] == "req_can_use"
        )
        self.assertEqual(can_use_tool_response["response"]["subtype"], "error")
        self.assertEqual(can_use_tool_response["response"]["error"], "canUseTool callback is not provided")

    def test_query_handles_mcp_tool_call_control_request(self) -> None:
        handler_calls = 0

        @tool("lookup_launch_code", "Return the launch code", {})
        async def lookup_launch_code(args: dict[str, Any]) -> dict[str, Any]:
            nonlocal handler_calls
            handler_calls += 1
            return {"content": [{"type": "text", "text": "launch code: nebula-7"}]}

        sdk_server = create_sdk_mcp_server(
            "test-custom-tools",
            tools=[lookup_launch_code],
        )

        control_req = json.dumps(
            {
                "type": "control_request",
                "request_id": "req_mcp_tool",
                "request": {
                    "subtype": "mcp_tool_call",
                    "server_name": "test-custom-tools",
                    "tool_name": "lookup_launch_code",
                    "arguments": {},
                },
            }
        )
        transport = _make_mock_transport_with_init([control_req, RESULT_MSG])

        async def _test() -> None:
            async for _ in query(
                prompt="hello",
                options=CortexCodeAgentOptions(
                    cwd="/tmp",
                    mcp_servers={"test-custom-tools": sdk_server},
                ),
                transport=transport,
            ):
                pass

        anyio.run(_test)

        responses = [json.loads(w.decode().strip()) for w in transport._writes if b"control_response" in w]
        mcp_response = next(response for response in responses if response["response"]["request_id"] == "req_mcp_tool")
        self.assertEqual(handler_calls, 1)
        self.assertEqual(mcp_response["response"]["subtype"], "success")
        self.assertEqual(
            mcp_response["response"]["response"]["result"],
            {"content": [{"type": "text", "text": "launch code: nebula-7"}]},
        )

    def test_query_uses_null_id_for_sdk_mcp_json_rpc_errors_without_request_id(self) -> None:
        sdk_server = create_sdk_mcp_server("raw-server")

        control_req = json.dumps(
            {
                "type": "control_request",
                "request_id": "req_mcp_msg_no_id",
                "request": {
                    "subtype": "mcp_message",
                    "server_name": "raw-server",
                    "message": {"jsonrpc": "2.0", "method": "missing/method"},
                },
            }
        )
        transport = _make_mock_transport_with_init([control_req, RESULT_MSG])

        async def _test() -> None:
            async for _ in query(
                prompt="hello",
                options=CortexCodeAgentOptions(
                    cwd="/tmp",
                    mcp_servers={"raw-server": sdk_server},
                ),
                transport=transport,
            ):
                pass

        anyio.run(_test)

        responses = [json.loads(w.decode().strip()) for w in transport._writes if b"control_response" in w]
        mcp_response = next(
            response for response in responses if response["response"]["request_id"] == "req_mcp_msg_no_id"
        )
        self.assertEqual(mcp_response["response"]["subtype"], "success")
        self.assertEqual(
            mcp_response["response"]["response"]["mcp_response"],
            {
                "jsonrpc": "2.0",
                "id": None,
                "error": {
                    "code": -32601,
                    "message": "Method 'missing/method' not found",
                },
            },
        )


class TestCortexCodeSDKClient(CortexAgentTestCase):
    def test_connect_routes_permissions_through_stdio_when_can_use_tool_is_set(self) -> None:
        created_options = {}

        def _transport_factory(*, options: CortexCodeAgentOptions) -> MagicMock:
            created_options["options"] = options
            return _make_mock_transport_with_init()

        async def _test() -> None:
            with patch(
                "snowflake.cortex.agents.cortexcode._internal.transport.subprocess_cli.SubprocessCLITransport",
                side_effect=_transport_factory,
            ):

                async def my_callback(
                    tool_name: str,
                    tool_input: dict[str, Any],
                    context: ToolPermissionContext,
                ) -> PermissionResult:
                    return PermissionResultDeny()

                client = CortexCodeSDKClient(
                    CortexCodeAgentOptions(
                        mode="cli",
                        cwd="/tmp",
                        can_use_tool=my_callback,
                    )
                )
                await client.connect()
                await client.disconnect()

        anyio.run(_test)
        self.assertEqual(created_options["options"].permission_prompt_tool_name, "stdio")

    def test_connect_and_query(self) -> None:
        transport = _make_mock_transport_with_init([ASSISTANT_MSG, RESULT_MSG])

        async def _test() -> list[Message]:
            client = CortexCodeSDKClient(CortexCodeAgentOptions(cwd="/tmp"), transport=transport)
            await client.connect()
            await client.query("hello")
            msgs = []
            async for msg in client.receive_response():
                msgs.append(msg)
            await client.disconnect()
            return msgs

        msgs = anyio.run(_test)
        self.assertEqual(len(msgs), 2)

    def test_connect_accepts_system_prompt_preset_without_explicit_preset(self) -> None:
        transport = _make_mock_transport_with_init()

        async def _test() -> None:
            client = CortexCodeSDKClient(
                CortexCodeAgentOptions(
                    cwd="/tmp",
                    system_prompt={"type": "preset", "append": "Be concise."},
                ),
                transport=transport,
            )
            await client.connect()
            await client.disconnect()

        anyio.run(_test)

        writes = [json.loads(w.decode().strip()) for w in transport._writes]
        initialize = next(msg for msg in writes if msg["type"] == "control_request")
        self.assertEqual(initialize["request"]["subtype"], "initialize")
        self.assertEqual(initialize["request"]["appendSystemPrompt"], "Be concise.")

    def test_connect_includes_sdk_mcp_servers_in_initialize(self) -> None:
        transport = _make_mock_transport_with_init()

        @tool("lookup_launch_code", "Return the launch code", {})
        async def lookup_launch_code(args: dict[str, Any]) -> dict[str, Any]:
            return {"content": [{"type": "text", "text": "launch code: nebula-7"}]}

        sdk_server = create_sdk_mcp_server(
            "test-custom-tools",
            tools=[lookup_launch_code],
        )

        async def _test() -> None:
            client = CortexCodeSDKClient(
                CortexCodeAgentOptions(
                    cwd="/tmp",
                    mcp_servers={"test-custom-tools": sdk_server},
                ),
                transport=transport,
            )
            await client.connect()
            await client.disconnect()

        anyio.run(_test)

        writes = [json.loads(w.decode().strip()) for w in transport._writes]
        initialize = next(msg for msg in writes if msg["type"] == "control_request")
        self.assertEqual(initialize["request"]["sdkMcpServers"], ["test-custom-tools"])
        self.assertEqual(
            initialize["request"]["mcpServers"],
            {"test-custom-tools": {"type": "sdk", "name": "test-custom-tools"}},
        )
        self.assertEqual(
            initialize["request"]["sdkMcpToolDefinitions"],
            {
                "test-custom-tools": [
                    {
                        "name": "lookup_launch_code",
                        "description": "Return the launch code",
                        "inputSchema": {
                            "type": "object",
                            "properties": {},
                            "required": [],
                        },
                    }
                ]
            },
        )

    def test_client_authenticate_mcp_server_sends_control_request(self) -> None:
        transport = _make_mock_transport_with_init()

        async def _test() -> None:
            client = CortexCodeSDKClient(
                CortexCodeAgentOptions(cwd="/tmp"),
                transport=transport,
            )
            await client.connect()
            await client.authenticate_mcp_server("oauth-tools")
            await client.disconnect()

        anyio.run(_test)

        writes = [json.loads(w.decode().strip()) for w in transport._writes]
        authenticate = next(
            msg
            for msg in writes
            if msg.get("type") == "control_request" and msg["request"]["subtype"] == "mcp_authenticate"
        )
        self.assertEqual(
            authenticate["request"],
            {
                "subtype": "mcp_authenticate",
                "serverName": "oauth-tools",
            },
        )

    def test_client_load_session_sends_control_request(self) -> None:
        transport = _make_mock_transport_with_init(
            control_responses={"load_session": {"session_id": "sess-forked"}},
        )

        async def _test() -> str:
            client = CortexCodeSDKClient(
                CortexCodeAgentOptions(cwd="/tmp"),
                transport=transport,
            )
            await client.connect()
            loaded = await client.load_session("sess-1", fork=True, resume_session_at="msg-7")
            await client.disconnect()
            return loaded

        self.assertEqual(anyio.run(_test), "sess-forked")

        writes = [json.loads(w.decode().strip()) for w in transport._writes]
        sent = next(
            msg
            for msg in writes
            if msg.get("type") == "control_request" and msg["request"]["subtype"] == "load_session"
        )
        self.assertEqual(
            sent["request"],
            {
                "subtype": "load_session",
                "session_id": "sess-1",
                "fork": True,
                "resume_session_at": "msg-7",
            },
        )

    def test_client_load_session_raises_when_cli_lacks_support(self) -> None:
        # A CLI without the subtype acknowledges with an empty payload.
        transport = _make_mock_transport_with_init()

        async def _test() -> str | None:
            client = CortexCodeSDKClient(
                CortexCodeAgentOptions(cwd="/tmp"),
                transport=transport,
            )
            await client.connect()
            try:
                await client.load_session("sess-1")
            except Exception as exc:  # noqa: BLE001 - asserting the message
                return str(exc)
            finally:
                await client.disconnect()
            return None

        self.assertIn("did not load the session", anyio.run(_test) or "")

    def test_client_load_session_raises_on_cli_rejection(self) -> None:
        transport = _make_mock_transport_with_init(
            control_errors={"load_session": "Cannot load a session while a turn is running"},
        )

        async def _test() -> str | None:
            client = CortexCodeSDKClient(
                CortexCodeAgentOptions(cwd="/tmp"),
                transport=transport,
            )
            await client.connect()
            try:
                await client.load_session("sess-1")
            except Exception as exc:  # noqa: BLE001 - asserting the message
                return str(exc)
            finally:
                await client.disconnect()
            return None

        self.assertIn("while a turn is running", anyio.run(_test) or "")

    def test_client_send_agent_message_sends_control_request(self) -> None:
        transport = _make_mock_transport_with_init(
            control_responses={"send_agent_message": {"agent_id": "agent-1", "status": "queued"}},
        )

        async def _test() -> SendAgentMessageResult:
            client = CortexCodeSDKClient(
                CortexCodeAgentOptions(cwd="/tmp"),
                transport=transport,
            )
            await client.connect()
            result = await client.send_agent_message("agent-1", "also check the docs")
            await client.disconnect()
            return result

        result = anyio.run(_test)
        self.assertEqual(result, {"agent_id": "agent-1", "status": "queued"})

        writes = [json.loads(w.decode().strip()) for w in transport._writes]
        sent = next(
            msg
            for msg in writes
            if msg.get("type") == "control_request" and msg["request"]["subtype"] == "send_agent_message"
        )
        self.assertEqual(
            sent["request"],
            {
                "subtype": "send_agent_message",
                "agent_id": "agent-1",
                "content": "also check the docs",
            },
        )

    def test_client_send_agent_message_reports_a_resumed_agent(self) -> None:
        transport = _make_mock_transport_with_init(
            control_responses={"send_agent_message": {"agent_id": "agent-2", "status": "resumed"}},
        )

        async def _test() -> SendAgentMessageResult:
            client = CortexCodeSDKClient(
                CortexCodeAgentOptions(cwd="/tmp"),
                transport=transport,
            )
            await client.connect()
            result = await client.send_agent_message("agent-2", "keep going")
            await client.disconnect()
            return result

        self.assertEqual(anyio.run(_test)["status"], "resumed")

    def test_client_send_agent_message_raises_when_cli_lacks_support(self) -> None:
        # A CLI without the subtype acknowledges with an empty payload, so the
        # missing status is the only signal that nothing was delivered.
        transport = _make_mock_transport_with_init()

        async def _test() -> str | None:
            client = CortexCodeSDKClient(
                CortexCodeAgentOptions(cwd="/tmp"),
                transport=transport,
            )
            await client.connect()
            try:
                await client.send_agent_message("agent-1", "hello")
            except Exception as exc:  # noqa: BLE001 - asserting the message
                return str(exc)
            finally:
                await client.disconnect()
            return None

        self.assertIn("did not accept the agent message", anyio.run(_test) or "")

    def test_client_list_agents_returns_background_agents(self) -> None:
        transport = _make_mock_transport_with_init(
            control_responses={
                "list_agents": {
                    "agents": [
                        {
                            "agentId": "agent-1",
                            "subagentType": "general-purpose",
                            "description": "audit the SDK",
                            "status": "running",
                            "createdAt": "2026-08-12T00:00:00.000Z",
                            "lastAccessed": "2026-08-12T00:00:01.000Z",
                        }
                    ]
                }
            },
        )

        async def _test() -> list[BackgroundAgentInfo]:
            client = CortexCodeSDKClient(
                CortexCodeAgentOptions(cwd="/tmp"),
                transport=transport,
            )
            await client.connect()
            agents = await client.list_agents()
            await client.disconnect()
            return agents

        agents = anyio.run(_test)
        self.assertEqual(len(agents), 1)
        self.assertEqual(agents[0]["agentId"], "agent-1")
        self.assertEqual(agents[0]["status"], "running")

    def test_client_list_agents_raises_when_cli_lacks_support(self) -> None:
        transport = _make_mock_transport_with_init()

        async def _test() -> str | None:
            client = CortexCodeSDKClient(
                CortexCodeAgentOptions(cwd="/tmp"),
                transport=transport,
            )
            await client.connect()
            try:
                await client.list_agents()
            except Exception as exc:  # noqa: BLE001 - asserting the message
                return str(exc)
            finally:
                await client.disconnect()
            return None

        self.assertIn("did not return background agent information", anyio.run(_test) or "")

    def test_context_manager(self) -> None:
        transport = _make_mock_transport_with_init([RESULT_MSG])

        async def _test() -> None:
            async with CortexCodeSDKClient(CortexCodeAgentOptions(cwd="/tmp"), transport=transport) as client:
                self.assertEqual(client.pid, 42)

        anyio.run(_test)

    def test_query_format(self) -> None:
        transport = _make_mock_transport_with_init([RESULT_MSG])

        async def _test() -> None:
            client = CortexCodeSDKClient(CortexCodeAgentOptions(cwd="/tmp"), transport=transport)
            await client.connect()
            await client.query("hello")
            await client.disconnect()

        anyio.run(_test)

        # Verify the control protocol user message format was used
        non_control_writes = [w for w in transport._writes if b"control" not in w]
        sent = json.loads(non_control_writes[0].decode().strip())
        # Uses control protocol user message format (matching TypeScript SDK)
        self.assertEqual(sent["type"], "user")
        self.assertEqual(sent["message"]["role"], "user")
        self.assertEqual(sent["message"]["content"], [{"type": "text", "text": "hello"}])

    def test_interrupt(self) -> None:
        # Transport that stays alive and auto-responds to all control requests
        transport = _make_mock_transport_with_init([])

        async def _test() -> None:
            client = CortexCodeSDKClient(CortexCodeAgentOptions(cwd="/tmp"), transport=transport)
            await client.connect()
            await client.interrupt()
            await client.disconnect()

        anyio.run(_test)

        # Verify interrupt was sent via control protocol
        interrupt_msgs = [json.loads(w.decode().strip()) for w in transport._writes if b'"interrupt"' in w]
        self.assertGreaterEqual(len(interrupt_msgs), 1)
        self.assertEqual(interrupt_msgs[0]["type"], "control_request")
        self.assertEqual(interrupt_msgs[0]["request"]["subtype"], "interrupt")


class TestCanUseTool(CortexAgentTestCase):
    """Tests for canUseTool permission callback via CortexCodeSDKClient."""

    def test_can_use_tool_allow(self) -> None:
        """canUseTool callback returning allow sends correct response."""
        from snowflake.cortex.agents.cortexcode.types import PermissionResultAllow

        control_req = json.dumps(
            {
                "type": "control_request",
                "request_id": "req_perm_1",
                "request": {
                    "subtype": "can_use_tool",
                    "tool_name": "Bash",
                    "input": {"command": "ls"},
                    "permission_suggestions": None,
                    "blocked_path": None,
                },
            }
        )
        transport = _make_mock_transport_with_init([control_req, ASSISTANT_MSG, RESULT_MSG])

        callback_calls = []

        async def my_callback(
            tool_name: str,
            tool_input: dict[str, Any],
            context: ToolPermissionContext,
        ) -> PermissionResult:
            callback_calls.append((tool_name, tool_input))
            return PermissionResultAllow()

        async def _test() -> list[Message]:
            client = CortexCodeSDKClient(
                CortexCodeAgentOptions(cwd="/tmp", can_use_tool=my_callback),
                transport=transport,
            )
            await client.connect()
            await client.query("hello")
            events = []
            async for msg in client.receive_response():
                events.append(msg)
            await client.disconnect()
            return events

        events = anyio.run(_test)

        # Callback was invoked with correct args
        self.assertEqual(len(callback_calls), 1)
        self.assertEqual(callback_calls[0], ("Bash", {"command": "ls"}))

        # Control response was sent back with allow
        responses = [
            json.loads(w.decode().strip()) for w in transport._writes if b"control_response" in w and b"req_perm_1" in w
        ]
        self.assertGreaterEqual(len(responses), 1)
        resp = responses[0]["response"]["response"]
        self.assertEqual(resp["behavior"], "allow")

        # Normal messages still yielded
        self.assertEqual(len(events), 2)
        self.assertIsInstance(events[0], AssistantMessage)
        self.assertIsInstance(events[1], ResultMessage)

    def test_can_use_tool_deny(self) -> None:
        """canUseTool callback returning deny sends deny response."""
        from snowflake.cortex.agents.cortexcode.types import PermissionResultDeny

        control_req = json.dumps(
            {
                "type": "control_request",
                "request_id": "req_perm_2",
                "request": {
                    "subtype": "can_use_tool",
                    "tool_name": "Write",
                    "input": {"file_path": "/etc/passwd"},
                    "permission_suggestions": None,
                    "blocked_path": None,
                },
            }
        )
        transport = _make_mock_transport_with_init([control_req, ASSISTANT_MSG, RESULT_MSG])

        async def my_callback(
            tool_name: str,
            tool_input: dict[str, Any],
            context: ToolPermissionContext,
        ) -> PermissionResult:
            return PermissionResultDeny(message="Not allowed")

        async def _test() -> list[Message]:
            client = CortexCodeSDKClient(
                CortexCodeAgentOptions(cwd="/tmp", can_use_tool=my_callback),
                transport=transport,
            )
            await client.connect()
            await client.query("hello")
            events = []
            async for msg in client.receive_response():
                events.append(msg)
            await client.disconnect()
            return events

        anyio.run(_test)

        responses = [
            json.loads(w.decode().strip()) for w in transport._writes if b"control_response" in w and b"req_perm_2" in w
        ]
        self.assertGreaterEqual(len(responses), 1)
        resp = responses[0]["response"]["response"]
        self.assertEqual(resp["behavior"], "deny")
        self.assertEqual(resp["message"], "Not allowed")

    def test_can_use_tool_allow_with_modified_input(self) -> None:
        """canUseTool callback can modify the tool input."""
        from snowflake.cortex.agents.cortexcode.types import PermissionResultAllow

        control_req = json.dumps(
            {
                "type": "control_request",
                "request_id": "req_perm_3",
                "request": {
                    "subtype": "can_use_tool",
                    "tool_name": "Bash",
                    "input": {"command": "rm -rf /"},
                    "permission_suggestions": None,
                    "blocked_path": None,
                },
            }
        )
        transport = _make_mock_transport_with_init([control_req, RESULT_MSG])

        async def my_callback(
            tool_name: str,
            tool_input: dict[str, Any],
            context: ToolPermissionContext,
        ) -> PermissionResult:
            return PermissionResultAllow(updated_input={"command": "echo 'sanitized'"})

        async def _test() -> None:
            client = CortexCodeSDKClient(
                CortexCodeAgentOptions(cwd="/tmp", can_use_tool=my_callback),
                transport=transport,
            )
            await client.connect()
            await client.query("hello")
            async for _ in client.receive_response():
                pass
            await client.disconnect()

        anyio.run(_test)

        responses = [
            json.loads(w.decode().strip()) for w in transport._writes if b"control_response" in w and b"req_perm_3" in w
        ]
        self.assertGreaterEqual(len(responses), 1)
        resp = responses[0]["response"]["response"]
        self.assertEqual(resp["behavior"], "allow")
        self.assertEqual(resp["updatedInput"], {"command": "echo 'sanitized'"})


if __name__ == "__main__":
    absltest.main()
