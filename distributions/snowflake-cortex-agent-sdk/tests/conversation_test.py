"""Public conversation, turn, and response surface."""

from __future__ import annotations

import json

import httpx
from absl.testing import absltest, parameterized
from cortex_agent_test_support import (
    AsyncCortexAgentTestCase,
    AsyncRecordingTransport,
    CortexAgentTestCase,
    RecordingTransport,
    json_response,
    sse_response,
)

from snowflake.cortex.agents import (
    AgentResponse,
    AsyncConversation,
    AsyncCortexAgentClient,
    AsyncTurn,
    ClientToolUse,
    Conversation,
    ConversationMessage,
    CortexAgentClient,
    CortexAgentError,
    PermissionDecision,
    PermissionRequest,
    Turn,
)


def kickoff(run_id: str = "42-7", user_message_id: int = 7) -> httpx.Response:
    return json_response(
        {
            "status": "running",
            "metadata": {"run_id": run_id, "thread_id": 42, "user_message_id": user_message_id},
        }
    )


def answer(message_id: int = 8, text: str = "Arctic is an LLM.") -> httpx.Response:
    return sse_response(
        [
            (
                "response",
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": text}],
                    "metadata": {"message_id": message_id, "usage": {"tokens": 3}},
                },
            ),
        ]
    )


def public_client(responses: list[httpx.Response]) -> tuple[CortexAgentClient, RecordingTransport]:
    transport = RecordingTransport(responses)
    client = CortexAgentClient(
        base_url="https://example.snowflakecomputing.com",
        auth="pat",
        http_client=httpx.Client(transport=transport),
    )
    return client, transport


class TestConversation(CortexAgentTestCase):
    def test_history_returns_the_root_conversation_message_type(self) -> None:
        client, _ = public_client(
            [
                json_response(
                    {
                        "messages": [
                            {
                                "message_id": 7,
                                "parent_id": 0,
                                "message_payload": '{"role":"user","content":[{"type":"text","text":"hi"}]}',
                            }
                        ]
                    }
                )
            ]
        )
        conversation = Conversation(client._api, 42)

        messages: list[ConversationMessage] = conversation.history()

        self.assertEqual(len(messages), 1)
        self.assertIsInstance(messages[0], ConversationMessage)
        self.assertEqual(messages[0].message_id, 7)

    def test_create_send_and_result(self) -> None:
        client, transport = public_client([json_response({"thread_id": 42}), kickoff(), answer()])
        conversation: Conversation = client.conversations.create(
            agent={"type": "inline", "spec": {"models": {"orchestration": "auto"}}}
        )
        turn: Turn = conversation.send("What is Arctic?")
        response: AgentResponse = turn.result()

        self.assertEqual(conversation.id, 42)
        self.assertEqual(turn.id, "42-7")
        self.assertEqual(response.text, "Arctic is an LLM.")
        self.assertEqual(response.message_id, 8)
        self.assertEqual(response.usage, {"tokens": 3})
        body = json.loads(transport.requests[1].content)
        self.assertIs(body["stream"], False)
        self.assertIs(body["background"], True)
        self.assertEqual(body["parent_message_id"], 0)
        self.assertEqual(body["models"], {"orchestration": "auto"})

    def test_creation_agent_is_default_and_send_can_override_it(self) -> None:
        client, transport = public_client([kickoff(), answer(), kickoff("42-9", 9)])
        conversation = Conversation(
            client._api,
            42,
            agent={
                "type": "coding",
                "spec": {"permission_policy": "always_allow"},
            },
        )
        first = conversation.send("fix it")
        second = conversation.send(
            "analyze it",
            agent={
                "type": "data",
                "spec": {"database": "DB", "schema": "PUBLIC", "name": "A"},
            },
        )
        self.assertIsInstance(first, Turn)
        self.assertIsInstance(second, Turn)
        self.assertEqual(transport.requests[0].url.path, "/api/v2/cortex/agent:run")
        self.assertEqual(transport.requests[2].url.path, "/api/v2/databases/DB/schemas/PUBLIC/agents/A:run")
        self.assertEqual(json.loads(transport.requests[2].content)["parent_message_id"], 8)

    def test_data_agent_requires_its_target(self) -> None:
        client, _ = public_client([kickoff()])
        with self.assertRaisesRegex(ValueError, "database"):
            Conversation(client._api, 42).send(
                "hi",
                agent={"type": "data", "spec": {}},  # type: ignore[misc,arg-type]
            )

    def test_send_preserves_structured_client_content(self) -> None:
        client, transport = public_client([kickoff()])
        conversation = Conversation(client._api, 42)

        conversation.send(
            [
                {
                    "type": "tool_result",
                    "tool_result": {
                        "tool_use_id": "toolu_client_weather",
                        "name": "weather",
                        "status": "success",
                        "content": [{"type": "json", "json": {"temperature_c": 21}}],
                    },
                },
                {"type": "text", "text": "Use this client result."},
            ]
        )

        body = json.loads(transport.requests[0].content)
        self.assertEqual(
            body["messages"],
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_result": {
                                "tool_use_id": "toolu_client_weather",
                                "name": "weather",
                                "status": "success",
                                "content": [{"type": "json", "json": {"temperature_c": 21}}],
                            },
                        },
                        {"type": "text", "text": "Use this client result."},
                    ],
                }
            ],
        )

    def test_a_failed_result_stays_failed(self) -> None:
        calls = 0
        advanced: list[int] = []

        class FlakyRun:
            run_id = "42-7"

            def wait(self) -> object:
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise CortexAgentError("previous turn failed")
                return type("Answer", (), {"message_id": 99})()

        turn = Turn(FlakyRun(), on_result=lambda answer: advanced.append(answer.message_id))  # type: ignore[arg-type]

        with self.assertRaisesRegex(CortexAgentError, "previous turn failed"):
            turn.result()
        with self.assertRaisesRegex(CortexAgentError, "previous turn failed"):
            turn.result()

        self.assertEqual(calls, 1)
        self.assertEqual(advanced, [])

    def test_a_failed_turn_does_not_block_the_next_send(self) -> None:
        client, transport = public_client([kickoff(), answer(message_id=11), kickoff("42-9", 9)])
        conversation = Conversation(client._api, 42, parent=8)

        class FailedTurn:
            def result(self) -> None:
                raise CortexAgentError("previous turn failed")

        conversation._previous = FailedTurn()  # type: ignore[assignment]
        conversation.send("try again")
        conversation.send("once more")

        self.assertEqual(json.loads(transport.requests[0].content)["parent_message_id"], 8)
        self.assertEqual(json.loads(transport.requests[2].content)["parent_message_id"], 11)

    def test_attach_keeps_the_agent_it_was_given(self) -> None:
        client, transport = public_client(
            [
                json_response({"messages": [{"role": "assistant", "message_id": 9}]}),
                kickoff(),
            ]
        )
        conversation = client.conversations.attach(
            42,
            agent={"type": "coding", "spec": {"permission_policy": "always_allow"}},
        )

        conversation.send("continue")

        body = json.loads(transport.requests[1].content)
        self.assertEqual(body["parent_message_id"], 9)
        self.assertTrue(
            any(block.get("permission_policy") == {"type": "always_allow"} for block in body["tool_resources"].values())
        )

    def test_send_permission_decision_continues_the_previous_turn(self) -> None:
        client, transport = public_client([kickoff(), answer(), kickoff("42-9", 9)])
        conversation = Conversation(
            client._api,
            42,
            agent={"type": "coding", "spec": {"permission_policy": "always_ask"}},
        )

        conversation.send("remove the temporary file")
        conversation.send_permission_decisions(
            [
                ("toolu_123", "Allow this command"),
                ("toolu_456", "Deny", "The temporary file is needed for investigation."),
            ]
        )

        body = json.loads(transport.requests[2].content)
        self.assertEqual(body["parent_message_id"], 8)
        self.assertEqual(
            body["messages"],
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "permission_decision",
                            "permission_decision": {
                                "tool_use_id": "toolu_123",
                                "decision": "Allow this command",
                            },
                        },
                        {
                            "type": "permission_decision",
                            "permission_decision": {
                                "tool_use_id": "toolu_456",
                                "decision": "Deny",
                                "reason": "The temporary file is needed for investigation.",
                            },
                        },
                    ],
                }
            ],
        )
        self.assertEqual(body["tool_resources"]["code_toolset_all"]["permission_policy"], {"type": "always_ask"})

    def test_turn_permission_requests_exposes_approval_data(self) -> None:
        client, _ = public_client(
            [
                kickoff(),
                sse_response(
                    [
                        (
                            "response.tool_use",
                            {
                                "tool_use_id": "toolu_123",
                                "name": "bash",
                                "input": {"command": "rm -rf /tmp/example"},
                                "permission": {"options": ["Allow this command", "Deny"]},
                            },
                        ),
                        (
                            "response.tool_use",
                            {
                                "tool_use_id": "toolu_auto_allowed",
                                "name": "bash",
                                "input": {"command": "echo done"},
                                "permission": {"options": [], "verdict": "allow"},
                            },
                        ),
                        (
                            "response.tool_use",
                            {
                                "tool_use_id": "toolu_auto_denied",
                                "name": "bash",
                                "input": {"command": "rm -rf /tmp/example"},
                                "permission": {
                                    "options": ["Allow this command"],
                                    "verdict": "deny",
                                },
                            },
                        ),
                    ]
                ),
            ]
        )
        turn = Conversation(client._api, 42).send("remove the temporary file")

        requests = turn.permission_requests()

        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0].tool_use_id, "toolu_123")
        self.assertEqual(requests[0].tool_name, "bash")
        self.assertEqual(requests[0].input, {"command": "rm -rf /tmp/example"})
        self.assertEqual(requests[0].options, ("Allow this command", "Deny"))

    def test_turn_client_tool_uses_and_send_tool_results(self) -> None:
        client, transport = public_client(
            [
                kickoff(),
                sse_response(
                    [
                        (
                            "response.tool_use",
                            {
                                "tool_use_id": "toolu_weather",
                                "name": "weather",
                                "input": {"location": "San Francisco"},
                                "client_side_execute": True,
                            },
                        ),
                        (
                            "response.tool_use",
                            {
                                "tool_use_id": "toolu_server",
                                "name": "server_tool",
                                "input": {},
                                "client_side_execute": False,
                            },
                        ),
                    ]
                ),
                answer(),
                kickoff("42-9", 9),
            ]
        )
        conversation = Conversation(client._api, 42)
        pending_turn = conversation.send("What is the weather in San Francisco?")

        tool_uses = pending_turn.client_tool_uses()
        self.assertEqual(len(tool_uses), 1)
        self.assertEqual(tool_uses[0].tool_use_id, "toolu_weather")
        self.assertEqual(tool_uses[0].name, "weather")
        self.assertEqual(tool_uses[0].input, {"location": "San Francisco"})

        conversation.send_tool_results([(tool_uses[0], {"temperature_c": 18, "condition": "clear"})])

        body = json.loads(transport.requests[3].content)
        self.assertEqual(body["parent_message_id"], 8)
        self.assertEqual(
            body["messages"],
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_result": {
                                "tool_use_id": "toolu_weather",
                                "name": "weather",
                                "status": "success",
                                "content": [
                                    {
                                        "type": "json",
                                        "json": {"temperature_c": 18, "condition": "clear"},
                                    }
                                ],
                            },
                        }
                    ],
                }
            ],
        )

    @parameterized.parameters(  # type: ignore[misc]
        ([],),
        ([("", "Allow")],),
        ([("toolu_123", "")],),
        ([("toolu_123", "Deny", "")],),
    )
    def test_send_permission_decisions_requires_non_empty_values(self, decisions: list[PermissionDecision]) -> None:
        client, _ = public_client([])
        with self.assertRaisesRegex(ValueError, "must not be empty|non-empty string"):
            Conversation(client._api, 42).send_permission_decisions(decisions)

    def test_send_permission_decisions_validates_a_typed_request_option(self) -> None:
        client, _ = public_client([])
        request = PermissionRequest("toolu_123", ("Allow this command", "Deny"))

        with self.assertRaisesRegex(ValueError, "one of permission.options"):
            Conversation(client._api, 42).send_permission_decisions([(request, "Allow all")])

    def test_root_client_hides_raw_resources(self) -> None:
        client, _ = public_client([kickoff()])
        self.assertFalse(hasattr(client, "agent"))
        self.assertFalse(hasattr(client, "runs"))
        self.assertFalse(hasattr(client, "threads"))
        self.assertTrue(hasattr(client, "feedback"))


class AsyncConversationTest(AsyncCortexAgentTestCase):
    async def test_async_conversation(self) -> None:
        transport = AsyncRecordingTransport([json_response({"thread_id": 42}), kickoff(), answer()])
        client = AsyncCortexAgentClient(
            base_url="https://example.snowflakecomputing.com",
            auth="pat",
            http_client=httpx.AsyncClient(transport=transport),
        )
        conversation = await client.conversations.create(agent={"type": "inline", "spec": {}})
        turn: AsyncTurn = await conversation.send("hello")
        response: AgentResponse = await turn.result()
        self.assertEqual(response.text, "Arctic is an LLM.")

    async def test_async_failed_turn_does_not_block_the_next_send(self) -> None:
        transport = AsyncRecordingTransport([kickoff(), answer(message_id=11), kickoff("42-9", 9)])
        client = AsyncCortexAgentClient(
            base_url="https://example.snowflakecomputing.com",
            auth="pat",
            http_client=httpx.AsyncClient(transport=transport),
        )
        conversation = AsyncConversation(client._api, 42, parent=8)

        class FailedTurn:
            async def result(self) -> None:
                raise CortexAgentError("previous turn failed")

        conversation._previous = FailedTurn()  # type: ignore[assignment]
        await conversation.send("try again")
        await conversation.send("once more")

        self.assertEqual(json.loads(transport.requests[0].content)["parent_message_id"], 8)
        self.assertEqual(json.loads(transport.requests[2].content)["parent_message_id"], 11)

    async def test_async_attach_keeps_the_agent_it_was_given(self) -> None:
        transport = AsyncRecordingTransport(
            [
                json_response({"messages": [{"role": "assistant", "message_id": 9}]}),
                kickoff(),
            ]
        )
        client = AsyncCortexAgentClient(
            base_url="https://example.snowflakecomputing.com",
            auth="pat",
            http_client=httpx.AsyncClient(transport=transport),
        )
        conversation = await client.conversations.attach(
            42,
            agent={"type": "inline", "spec": {"models": {"orchestration": "auto"}}},
        )

        await conversation.send("continue")

        body = json.loads(transport.requests[1].content)
        self.assertEqual(body["parent_message_id"], 9)
        self.assertEqual(body["models"], {"orchestration": "auto"})

    async def test_async_conversation_sends_permission_decision(self) -> None:
        transport = AsyncRecordingTransport([json_response({"thread_id": 42}), kickoff(), answer(), kickoff("42-9", 9)])
        client = AsyncCortexAgentClient(
            base_url="https://example.snowflakecomputing.com",
            auth="pat",
            http_client=httpx.AsyncClient(transport=transport),
        )
        conversation = await client.conversations.create(
            agent={"type": "coding", "spec": {"permission_policy": "always_ask"}}
        )

        await conversation.send("remove the temporary file")
        await conversation.send_permission_decisions([("toolu_123", "Allow this command")])

        body = json.loads(transport.requests[-1].content)
        self.assertEqual(body["parent_message_id"], 8)
        self.assertEqual(
            body["messages"][0]["content"][0],
            {
                "type": "permission_decision",
                "permission_decision": {
                    "tool_use_id": "toolu_123",
                    "decision": "Allow this command",
                },
            },
        )

    async def test_async_conversation_sends_client_tool_results(self) -> None:
        transport = AsyncRecordingTransport([kickoff(), answer(), kickoff("42-9", 9)])
        client = AsyncCortexAgentClient(
            base_url="https://example.snowflakecomputing.com",
            auth="pat",
            http_client=httpx.AsyncClient(transport=transport),
        )
        conversation = AsyncConversation(client._api, 42)
        tool_use = ClientToolUse("toolu_123", "weather", {"location": "SF"})

        await conversation.send("weather")
        await conversation.send_tool_results([(tool_use, "18 C and clear")])

        body = json.loads(transport.requests[-1].content)
        self.assertEqual(
            body["messages"][0]["content"][0],
            {
                "type": "tool_result",
                "tool_result": {
                    "tool_use_id": "toolu_123",
                    "name": "weather",
                    "status": "success",
                    "content": [{"type": "text", "text": "18 C and clear"}],
                },
            },
        )


if __name__ == "__main__":
    absltest.main()
