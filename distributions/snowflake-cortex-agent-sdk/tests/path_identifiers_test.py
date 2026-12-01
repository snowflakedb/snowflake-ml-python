"""Public resource operations keep identifiers inside their REST path segments."""

from collections.abc import Callable
from typing import cast

from absl.testing import absltest, parameterized
from cortex_agent_test_support import (
    AsyncCortexAgentTestCase,
    CortexAgentTestCase,
    json_response,
    make_async_client,
    make_client,
)

from snowflake.cortex.agents import CortexAgentError
from snowflake.cortex.agents.api import (
    AgentSchemaTarget,
    DataAgentTarget,
    DataAgentVersionTarget,
)

TARGET: DataAgentTarget = {"database": "DB", "schema": "PUBLIC", "name": "AGENT"}


class PathIdentifiersTest(CortexAgentTestCase):
    @parameterized.parameters(".", "..")  # type: ignore[misc]
    def test_dot_segments_are_rejected_before_requests(self, value: str) -> None:
        client, transport = make_client([json_response({})])
        operations: list[Callable[[], object]] = [
            lambda: client.agent.list(target=cast(AgentSchemaTarget, {**TARGET, "database": value})),
            lambda: client.agent.list(target=cast(AgentSchemaTarget, {**TARGET, "schema": value})),
            lambda: client.agent.delete(target=cast(DataAgentTarget, {**TARGET, "name": value})),
            lambda: client.agent.run_version(
                {"messages": []},
                target=cast(DataAgentVersionTarget, {**TARGET, "version": value}),
                version=value,
            ),
            lambda: client.feedback.send(target=cast(DataAgentTarget, {**TARGET, "database": value})),
            lambda: client.feedback.send(target=cast(DataAgentTarget, {**TARGET, "schema": value})),
            lambda: client.feedback.send(target=cast(DataAgentTarget, {**TARGET, "name": value})),
            lambda: client.runs.cancel(value),
            lambda: client.runs.recall("run", value),
            lambda: client.threads.describe(value),
        ]
        for operation in operations:
            with self.assertRaisesRegex(CortexAgentError, "dot segments"):
                operation()
        self.assertEqual(transport.call_count, 0)

    @parameterized.parameters(  # type: ignore[misc]
        ("a/b", "a%2Fb"),
        ("a/../b", "a%2F..%2Fb"),
        ("name?#\\", "name%3F%23%5C"),
        ("%2e", "%252e"),
        ("名", "%E5%90%8D"),
        ("with space", "with%20space"),
        ("!'()*", "%21%27%28%29%2A"),
    )
    def test_identifiers_stay_in_one_segment(self, value: str, encoded: str) -> None:
        client, transport = make_client([json_response({})])
        target: DataAgentTarget = {"database": value, "schema": value, "name": value}
        client.agent.delete(target=target)
        client.feedback.send(target=target)
        client.runs.recall(value, value)
        client.threads.describe(value)
        paths = [request.url.raw_path.decode() for request in transport.requests]
        self.assertEqual(
            paths,
            [
                f"/api/v2/databases/{encoded}/schemas/{encoded}/agents/{encoded}",
                f"/api/v2/databases/{encoded}/schemas/{encoded}/agents/{encoded}:feedback",
                f"/api/v2/cortex/agent/runs/{encoded}/steer/{encoded}",
                f"/api/v2/cortex/threads/{encoded}",
            ],
        )

    def test_empty_database_and_schema_defaults_remain_available(self) -> None:
        client, transport = make_client([json_response({})])
        client.agent.delete(database="", schema="", name="AGENT")
        client.feedback.send(database="", schema="", name="AGENT")
        self.assertEqual(transport.requests[0].url.raw_path, b"/api/v2/databases//schemas//agents/AGENT")
        self.assertEqual(
            transport.requests[1].url.raw_path,
            b"/api/v2/databases//schemas//agents/AGENT:feedback",
        )

    def test_empty_run_thread_and_recall_identifiers_are_rejected(self) -> None:
        client, transport = make_client([json_response({})])
        empty_id_operations: list[Callable[[], object]] = [
            lambda: client.runs.cancel(""),
            lambda: client.runs.recall("run", ""),
            lambda: client.threads.describe(""),
        ]
        for operation in empty_id_operations:
            with self.assertRaisesRegex(CortexAgentError, "empty identifiers"):
                operation()
        self.assertEqual(transport.call_count, 0)


class AsyncPathIdentifiersTest(AsyncCortexAgentTestCase):
    @parameterized.parameters(".", "..")  # type: ignore[misc]
    async def test_async_resources_reject_dot_segments(self, value: str) -> None:
        client, transport = make_async_client([json_response({})])
        async with client:
            with self.assertRaisesRegex(CortexAgentError, "dot segments"):
                await client.agent.delete(target={**TARGET, "name": value})
            with self.assertRaisesRegex(CortexAgentError, "dot segments"):
                await client.feedback.send(target={**TARGET, "schema": value})
            with self.assertRaisesRegex(CortexAgentError, "dot segments"):
                await client.runs.recall("run", value)
            with self.assertRaisesRegex(CortexAgentError, "dot segments"):
                await client.threads.describe(value)
        self.assertEqual(transport.call_count, 0)


if __name__ == "__main__":
    absltest.main()
