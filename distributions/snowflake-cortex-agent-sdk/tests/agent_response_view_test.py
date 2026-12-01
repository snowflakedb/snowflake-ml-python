"""``AgentResponseView`` and the shared content accessors."""

from __future__ import annotations

from absl.testing import absltest
from cortex_agent_test_support import CortexAgentTestCase

from snowflake.cortex.agents import CortexAgentError
from snowflake.cortex.agents.api import AgentResponseView, ThreadMessageView

CONTENT = [
    {"type": "text", "text": "Hello there."},
    {"type": "thinking", "thinking": {"text": "Should I call a tool?"}},
    {
        "type": "tool_use",
        "tool_use": {
            "tool_use_id": "tu-1",
            "name": "analyst",
            "input": {"question": "top stocks"},
        },
    },
    {
        "type": "tool_result",
        "tool_result": {
            "tool_use_id": "tu-1",
            "name": "analyst",
            "status": "success",
            "content": [{"type": "text", "text": "TSLA is #1"}],
        },
    },
    {"type": "text", "text": "The winner is TSLA."},
    {"type": "suggested_queries", "suggested_queries": [{"query": "top stocks last week"}]},
]

RAW = {"role": "assistant", "content": CONTENT, "metadata": {"run_id": "run-123"}}


class _FixtureViewTestCase(CortexAgentTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.view = AgentResponseView(RAW)


class TestPassthroughFields(_FixtureViewTestCase):
    def test_exposes_role_metadata_and_raw(self) -> None:
        self.assertEqual(self.view.role, "assistant")
        self.assertEqual(self.view.metadata["run_id"], "run-123")
        self.assertIs(self.view.raw, RAW)

    def test_content_returns_the_full_list_in_order(self) -> None:
        self.assertIs(self.view.content, CONTENT)

    def test_run_id_and_message_id_read_from_metadata(self) -> None:
        v = AgentResponseView({"role": "assistant", "metadata": {"run_id": "r", "message_id": 7}})
        self.assertEqual(v.run_id, "r")
        self.assertEqual(v.message_id, 7)

    def test_message_id_prefers_assistant_message_id(self) -> None:
        v = AgentResponseView({"role": "assistant", "metadata": {"assistant_message_id": 9, "message_id": 7}})
        self.assertEqual(v.message_id, 9)

    def test_message_id_falls_back_to_assistant_metadata_event(self) -> None:
        v = AgentResponseView(
            {"role": "assistant", "metadata": {}},
            events=[{"event": "metadata", "metadata": {"role": "assistant", "message_id": 11}}],
        )
        self.assertEqual(v.message_id, 11)

    def test_missing_metadata_yields_an_empty_dict(self) -> None:
        v = AgentResponseView({"role": "assistant"})
        self.assertEqual(v.metadata, {})
        self.assertIsNone(v.run_id)
        self.assertIsNone(v.message_id)


class TestContentSubsets(_FixtureViewTestCase):
    def test_texts_filters_to_text_items(self) -> None:
        self.assertEqual([t["text"] for t in self.view.texts], ["Hello there.", "The winner is TSLA."])

    def test_aggregate_text_concatenates_in_order(self) -> None:
        self.assertEqual(self.view.text, "Hello there.The winner is TSLA.")

    def test_thinkings_filters_to_thinking_items(self) -> None:
        self.assertEqual(len(self.view.thinkings), 1)

    def test_tool_uses_filters_to_tool_use_items(self) -> None:
        self.assertEqual(len(self.view.tool_uses), 1)
        self.assertEqual(self.view.tool_uses[0]["tool_use"]["name"], "analyst")

    def test_tool_results_filters_to_tool_result_items(self) -> None:
        self.assertEqual(len(self.view.tool_results), 1)
        self.assertEqual(self.view.tool_results[0]["tool_result"]["tool_use_id"], "tu-1")

    def test_suggested_queries_filters_correctly(self) -> None:
        self.assertEqual(len(self.view.suggested_queries), 1)
        self.assertEqual(self.view.suggested_queries[0]["suggested_queries"][0]["query"], "top stocks last week")

    def test_empty_subsets_return_empty_lists(self) -> None:
        self.assertEqual(self.view.tables, [])
        self.assertEqual(self.view.charts, [])
        self.assertEqual(self.view.images, [])
        self.assertEqual(self.view.documents, [])
        self.assertEqual(self.view.assets, [])
        self.assertEqual(self.view.artifacts, [])
        self.assertEqual(self.view.permission_decisions, [])
        self.assertEqual(self.view.actual_user_messages, [])
        self.assertEqual(self.view.tool_results_aggregated, [])

    def test_text_ignores_items_with_no_text_field(self) -> None:
        v = AgentResponseView({"role": "assistant", "content": [{"type": "text"}]})
        self.assertEqual(v.text, "")


class TestFinders(_FixtureViewTestCase):
    def test_find_tool_use_without_a_name_returns_the_first(self) -> None:
        found = self.view.find_tool_use()
        self.assertIsNotNone(found)
        assert found is not None
        self.assertEqual(found["tool_use"]["name"], "analyst")

    def test_find_tool_use_filters_by_name(self) -> None:
        found = self.view.find_tool_use("analyst")
        self.assertIsNotNone(found)
        assert found is not None
        self.assertEqual(found["tool_use"]["tool_use_id"], "tu-1")
        self.assertIsNone(self.view.find_tool_use("nonexistent"))

    def test_find_tool_result_without_a_name_returns_the_first(self) -> None:
        found = self.view.find_tool_result()
        self.assertIsNotNone(found)
        assert found is not None
        self.assertEqual(found["tool_result"]["tool_use_id"], "tu-1")

    def test_find_tool_result_filters_by_name(self) -> None:
        found = self.view.find_tool_result("analyst")
        self.assertIsNotNone(found)
        assert found is not None
        self.assertEqual(found["tool_result"]["status"], "success")
        self.assertIsNone(self.view.find_tool_result("nonexistent"))

    def test_get_tool_uses_by_name_returns_all_matches(self) -> None:
        self.assertEqual(len(self.view.get_tool_uses_by_name("analyst")), 1)
        self.assertEqual(self.view.get_tool_uses_by_name("nonexistent"), [])


class TestEventsAndRequestId(_FixtureViewTestCase):
    def test_both_are_none_without_stream_metadata(self) -> None:
        self.assertIsNone(self.view.events)
        self.assertIsNone(self.view.request_id)

    def test_events_is_populated_when_passed(self) -> None:
        events = [{"event": "response.text.delta", "text": "hi"}, {"event": "response"}]
        v = AgentResponseView(RAW, events=events, request_id="req-77")
        self.assertIs(v.events, events)
        self.assertEqual(v.request_id, "req-77")


class TestFromThreadMessage(CortexAgentTestCase):
    def test_builds_a_view_from_a_persisted_assistant_message(self) -> None:
        message = ThreadMessageView(
            {
                "message_id": 12,
                "request_id": "req-thread",
                "message_payload": ('{"role":"assistant","content":[{"type":"text","text":"persisted"}]}'),
            }
        )
        view = AgentResponseView.from_thread_message(message)
        self.assertEqual(view.text, "persisted")
        self.assertEqual(view.metadata["message_id"], 12)
        self.assertEqual(view.metadata["request_id"], "req-thread")
        self.assertEqual(view.request_id, "req-thread")
        # No stream was observed, so there is no event trace.
        self.assertIsNone(view.events)

    def test_omits_request_id_from_metadata_when_the_thread_record_has_none(self) -> None:
        message = ThreadMessageView({"message_id": 3, "message_payload": '{"role":"assistant","content":[]}'})
        view = AgentResponseView.from_thread_message(message)
        self.assertNotIn("request_id", view.metadata)


class TestStatus(_FixtureViewTestCase):
    def test_is_none_without_a_reported_status(self) -> None:
        self.assertIsNone(self.view.status)

    def test_takes_the_persisted_message_status(self) -> None:
        message = ThreadMessageView(
            {
                "message_id": 12,
                "message_payload": (
                    '{"role":"assistant","content":[{"type":"text","text":"failed"}],' '"status":"error"}'
                ),
            }
        )
        view = AgentResponseView.from_thread_message(message)
        self.assertEqual(view.status, "error")
        self.assertEqual(view.text, "failed")


class TestThreadMessageView(CortexAgentTestCase):
    def test_exposes_wrapper_and_payload_fields(self) -> None:
        view = ThreadMessageView(
            {
                "message_id": 5,
                "parent_id": 4,
                "created_on": 1_700_000_000_000,
                "request_id": "req-5",
                "message_type": "conversation",
                "artifact_id": "artifact-1",
                "message_payload": (
                    '{"role":"assistant","content":[{"type":"text","text":"hi"}],'
                    '"status":"success","schema_version":"2","tags":{"model":"x"}}'
                ),
            }
        )
        self.assertEqual(view.message_id, 5)
        self.assertEqual(view.parent_id, 4)
        self.assertEqual(view.created_on, 1_700_000_000_000)
        self.assertEqual(view.request_id, "req-5")
        self.assertEqual(view.message_type, "conversation")
        self.assertEqual(view.artifact_id, "artifact-1")
        self.assertEqual(view.role, "assistant")
        self.assertEqual(view.text, "hi")
        self.assertEqual(view.status, "success")
        self.assertEqual(view.schema_version, "2")
        self.assertEqual(view.tags, {"model": "x"})

    def test_defaults_missing_content_to_an_empty_list(self) -> None:
        view = ThreadMessageView({"message_id": 1, "message_payload": '{"role":"user"}'})
        self.assertEqual(view.content, [])
        self.assertEqual(view.text, "")

    def test_raises_on_a_malformed_payload(self) -> None:
        with self.assertRaisesRegex(CortexAgentError, "not valid JSON"):
            ThreadMessageView({"message_id": 1, "message_payload": "{not json"})

    def test_raises_when_the_payload_is_missing(self) -> None:
        with self.assertRaisesRegex(CortexAgentError, "message_payload missing"):
            ThreadMessageView({"message_id": 1})

    def test_tolerates_an_already_decoded_payload(self) -> None:
        view = ThreadMessageView(
            {
                "message_id": 1,
                "message_payload": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "decoded"}],
                },
            }
        )
        self.assertEqual(view.text, "decoded")

    def test_falls_back_to_the_wrapper_role_when_the_payload_omits_it(self) -> None:
        view = ThreadMessageView({"message_id": 1, "role": "user", "message_payload": '{"content":[]}'})
        self.assertEqual(view.role, "user")


if __name__ == "__main__":
    absltest.main()
