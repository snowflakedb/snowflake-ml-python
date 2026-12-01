"""``client.agent`` — run dispatch, path building, target resolution, CRUD."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any, cast

from absl.testing import absltest
from cortex_agent_test_support import (
    CortexAgentTestCase,
    json_response,
    make_client,
    sse_response,
)

from snowflake.cortex.agents import CortexAgentError
from snowflake.cortex.agents._generated.lite_agent import Message
from snowflake.cortex.agents.api import (
    AgentResponseView,
    AsyncRun,
    BackgroundRun,
    DataAgentTarget,
    DataAgentVersionTarget,
)
from snowflake.cortex.agents.models import AgentRunRequest

TARGET: DataAgentTarget = {"database": "DB", "schema": "PUBLIC", "name": "AGENT"}


def _event_list(
    result: Iterator[dict[str, Any]] | AgentResponseView | BackgroundRun | Any,
) -> list[dict[str, Any]]:
    assert isinstance(result, Iterator)
    return list(result)


SYNC_RESPONSE = {
    "role": "assistant",
    "content": [{"type": "text", "text": "done"}],
    "metadata": {"run_id": "42-7"},
}
BACKGROUND_RESPONSE = {"status": "in_progress", "metadata": {"run_id": "42-7"}}


class TestRunDispatch(CortexAgentTestCase):
    def test_streams_by_default(self) -> None:
        client, transport = make_client([sse_response([("response", {"role": "assistant", "content": []})])])
        events = _event_list(client.agent.run({"messages": []}))
        self.assertEqual(events[0]["event"], "response")
        self.assertEqual(transport.requests[0].headers["accept"], "text/event-stream")

    def test_stream_false_returns_a_response_view(self) -> None:
        client, _ = make_client([json_response(SYNC_RESPONSE)])
        result = client.agent.run({"messages": [], "stream": False})
        assert isinstance(result, AgentResponseView)
        self.assertEqual(result.text, "done")
        self.assertIsNone(result.events)

    def test_background_true_returns_an_async_run(self) -> None:
        client, _ = make_client([json_response(BACKGROUND_RESPONSE)])
        result = client.agent.run({"messages": [], "stream": False, "background": True})
        assert isinstance(result, AsyncRun)
        self.assertEqual(result.run_id, "42-7")
        self.assertEqual(result.initial_status, "in_progress")

    def test_rejects_a_non_object_run_response(self) -> None:
        client, _ = make_client([json_response(["nope"])])
        with self.assertRaisesRegex(CortexAgentError, "Expected a JSON object"):
            client.agent.run({"messages": [], "stream": False})

    def test_accepts_a_pydantic_request_model(self) -> None:
        client, transport = make_client([json_response(SYNC_RESPONSE)])
        user_message = cast(
            Message,
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        )
        body = AgentRunRequest(messages=[user_message], stream=False)
        client.agent.run(body)
        sent = json.loads(transport.requests[0].content)
        self.assertEqual(sent["messages"][0]["role"], "user")
        # exclude_none keeps the payload tight.
        self.assertNotIn("model", sent)


class TestPaths(CortexAgentTestCase):
    def test_lite_run_path(self) -> None:
        client, transport = make_client([sse_response([])])
        _event_list(client.agent.run({"messages": []}))
        self.assertEqual(transport.requests[0].url.path, "/api/v2/cortex/agent:run")

    def test_data_agent_run_path_from_a_target(self) -> None:
        client, transport = make_client([sse_response([])])
        _event_list(client.agent.run_data({"messages": []}, target=TARGET))
        self.assertEqual(transport.requests[0].url.path, "/api/v2/databases/DB/schemas/PUBLIC/agents/AGENT:run")

    def test_data_agent_run_path_from_keyword_arguments(self) -> None:
        client, transport = make_client([sse_response([])])
        _event_list(client.agent.run_data({"messages": []}, database="DB", schema="PUBLIC", name="AGENT"))
        self.assertEqual(transport.requests[0].url.path, "/api/v2/databases/DB/schemas/PUBLIC/agents/AGENT:run")

    def test_versioned_run_path(self) -> None:
        client, transport = make_client([sse_response([])])
        _event_list(
            client.agent.run_version({"messages": []}, target=cast(DataAgentVersionTarget, TARGET), version="VERSION$1")
        )
        self.assertEqual(
            transport.requests[0].url.path,
            "/api/v2/databases/DB/schemas/PUBLIC/agents/AGENT/versions/VERSION$1:run",
        )

    def test_version_can_come_from_the_target(self) -> None:
        client, transport = make_client([sse_response([])])
        version_target: DataAgentVersionTarget = {**TARGET, "version": "LIVE"}
        _event_list(client.agent.run_version({"messages": []}, target=version_target))
        self.assertTrue(transport.requests[0].url.path.endswith("/versions/LIVE:run"))

    def test_path_components_are_url_encoded(self) -> None:
        client, transport = make_client([sse_response([])])
        _event_list(client.agent.run_data({"messages": []}, database="MY DB", schema="PUBLIC", name="A/B"))
        self.assertIn("MY%20DB", str(transport.requests[0].url))

    def test_a_missing_target_is_rejected_client_side(self) -> None:
        client, transport = make_client([sse_response([])])
        with self.assertRaisesRegex(CortexAgentError, "target="):
            _event_list(client.agent.run_data({"messages": []}, database="DB"))
        self.assertEqual(transport.call_count, 0)

    def test_a_missing_version_is_rejected_client_side(self) -> None:
        client, _ = make_client([sse_response([])])
        with self.assertRaisesRegex(CortexAgentError, "version"):
            _event_list(client.agent.run_version({"messages": []}, target=cast(DataAgentVersionTarget, TARGET)))


class TestStreamHelpers(CortexAgentTestCase):
    def test_stream_data_returns_a_run_stream(self) -> None:
        client, transport = make_client(
            [
                sse_response(
                    [
                        ("response.text.delta", {"text": "hi"}),
                        ("response", {"role": "assistant", "content": []}),
                    ]
                )
            ]
        )
        stream = client.agent.stream_data({"messages": []}, target=TARGET)
        self.assertEqual(stream.final_text(), "hi")
        self.assertTrue(transport.requests[0].url.path.endswith("/agents/AGENT:run"))

    def test_stream_version_returns_a_run_stream(self) -> None:
        client, transport = make_client([sse_response([("response", {"content": []})])])
        client.agent.stream_version(
            {"messages": []}, target=cast(DataAgentVersionTarget, TARGET), version="LAST"
        ).done()
        self.assertIn("/versions/LAST:run", transport.requests[0].url.path)


class TestCrud(CortexAgentTestCase):
    def test_create_posts_to_the_schema_path_with_create_mode(self) -> None:
        client, transport = make_client([json_response({"status": "ok"})])
        client.agent.create({"name": "A"}, target=TARGET, create_mode="orReplace")
        request = transport.requests[0]
        self.assertEqual(request.method, "POST")
        self.assertEqual(request.url.path, "/api/v2/databases/DB/schemas/PUBLIC/agents")
        self.assertIn("createMode=orReplace", str(request.url))

    def test_list_passes_the_show_filters_through(self) -> None:
        client, transport = make_client([json_response([])])
        client.agent.list(target=TARGET, like="SDK%", from_name="A", show_limit=5)
        url = str(transport.requests[0].url)
        self.assertIn("like=SDK%25", url)
        self.assertIn("fromName=A", url)
        self.assertIn("showLimit=5", url)

    def test_describe_gets_the_agent_path(self) -> None:
        client, transport = make_client([json_response({"name": "AGENT"})])
        self.assertEqual(client.agent.describe(target=TARGET), {"name": "AGENT"})
        self.assertEqual(transport.requests[0].method, "GET")

    def test_update_puts_the_body(self) -> None:
        client, transport = make_client([json_response({"status": "ok"})])
        client.agent.update({"comment": "x"}, target=TARGET)
        self.assertEqual(transport.requests[0].method, "PUT")
        self.assertEqual(json.loads(transport.requests[0].content), {"comment": "x"})

    def test_delete_forwards_if_exists(self) -> None:
        client, transport = make_client([json_response({"status": "ok"})])
        client.agent.delete(target=TARGET, if_exists=True)
        self.assertEqual(transport.requests[0].method, "DELETE")
        self.assertIn("ifExists=true", str(transport.requests[0].url))

    def test_create_requires_a_schema_target(self) -> None:
        client, _ = make_client([json_response({})])
        with self.assertRaisesRegex(CortexAgentError, "database="):
            client.agent.create({"name": "A"}, database="DB")


class TestCodingAgentResource(CortexAgentTestCase):
    def test_stream_expands_and_posts_to_the_lite_path(self) -> None:
        client, transport = make_client([sse_response([("response", {"content": []})])])
        client.coding_agent.stream({"messages": [], "workspace_mounts": [{"name": "DB.PUBLIC.WS"}]}).done()
        body = json.loads(transport.requests[0].content)
        self.assertEqual(transport.requests[0].url.path, "/api/v2/cortex/agent:run")
        self.assertEqual(
            body["tool_resources"]["code_toolset_all"]["workspace_mounts"],
            [{"name": "DB.PUBLIC.WS", "type": "workspace"}],
        )
        self.assertNotIn("workspace_mounts", body)

    def test_run_dispatches_like_agent_run(self) -> None:
        client, _ = make_client([json_response(SYNC_RESPONSE)])
        result = client.coding_agent.run({"messages": [], "stream": False})
        self.assertIsInstance(result, AgentResponseView)


class TestFeedbackResource(CortexAgentTestCase):
    def test_builds_the_feedback_path_and_body_from_kwargs(self) -> None:
        client, transport = make_client([json_response({"status": "ok"})])
        client.feedback.send(target=TARGET, request_id="req-1", positive=False, feedback_message="wrong")
        request = transport.requests[0]
        self.assertEqual(request.url.path, "/api/v2/databases/DB/schemas/PUBLIC/agents/AGENT:feedback")
        self.assertEqual(
            json.loads(request.content),
            {
                "request_id": "req-1",
                "positive": False,
                "feedback_message": "wrong",
            },
        )

    def test_requires_an_agent_target(self) -> None:
        client, _ = make_client([json_response({})])
        with self.assertRaisesRegex(CortexAgentError, "feedback.send"):
            client.feedback.send(request_id="req-1", positive=True)


class TestRunsResource(CortexAgentTestCase):
    def test_stream_gets_the_run_path_with_starting_after(self) -> None:
        client, transport = make_client([sse_response([("response", {"content": []})])])
        list(client.runs.stream("42-7", starting_after=3))
        self.assertEqual(transport.requests[0].url.path, "/api/v2/cortex/agent/runs/42-7")
        self.assertIn("starting_after=3", str(transport.requests[0].url))

    def test_resume_returns_a_lazy_run_stream(self) -> None:
        client, transport = make_client([sse_response([("response.text.delta", {"text": "resumed"})])])
        stream = client.runs.resume("42-7")
        self.assertEqual(transport.call_count, 0)
        self.assertEqual(stream.final_text(), "resumed")

    def test_cancel_posts_to_the_cancel_path(self) -> None:
        client, transport = make_client([json_response({"status": "cancelled"})])
        client.runs.cancel("42-7")
        self.assertEqual(transport.requests[0].url.path, "/api/v2/cortex/agent/runs/42-7/cancel")


class TestThreadsResource(CortexAgentTestCase):
    def test_messages_is_an_alias_for_describe(self) -> None:
        client, transport = make_client([json_response({"messages": []})])
        client.threads.messages(42, page_size=5)
        self.assertEqual(transport.requests[0].url.path, "/api/v2/cortex/threads/42")
        self.assertIn("page_size=5", str(transport.requests[0].url))

    def test_search_requires_a_query_or_a_body(self) -> None:
        client, _ = make_client([json_response({})])
        with self.assertRaisesRegex(ValueError, "`body` or `query`"):
            client.threads.search()

    def test_search_builds_the_body_from_kwargs(self) -> None:
        client, transport = make_client([json_response({"threads": []})])
        client.threads.search(query="revenue", limit=5, query_type="FUZZY")
        self.assertEqual(
            json.loads(transport.requests[0].content),
            {
                "query": "revenue",
                "limit": 5,
                "query_type": "FUZZY",
            },
        )


if __name__ == "__main__":
    absltest.main()
