"""``AgentRunStream`` — callbacks, accumulators, and lifecycle."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx
from absl.testing import absltest
from cortex_agent_test_support import CortexAgentTestCase, make_client, sse_response

from snowflake.cortex.agents import CortexAgentError
from snowflake.cortex.agents.api import AgentRunStream, StreamEvent

FULL_RUN: list[tuple[str | None, object]] = [
    ("metadata", {"metadata": {"run_id": "42-7", "role": "assistant", "message_id": 8}}),
    ("response.thinking.delta", {"text": "hmm"}),
    ("response.thinking", {"thinking": {"text": "hmm"}}),
    ("response.text.delta", {"text": "Hel"}),
    ("response.text.delta", {"text": "lo"}),
    ("response.text", {"text": "Hello"}),
    ("response.tool_use", {"tool_use": {"tool_use_id": "tu-1", "name": "analyst"}}),
    ("response.tool_result", {"tool_result": {"tool_use_id": "tu-1", "name": "analyst"}}),
    ("response.tool_result.analyst.delta", {"text": "SELECT"}),
    ("response.tool_result.sql_explanation.delta", {"text": "picks rows"}),
    ("debug.delta", {"content": "trace"}),
    ("response.table", {"table": {}}),
    ("response.chart", {"chart": {}}),
    ("response.status", {"status": "planning"}),
    ("response.warning", {"message": "slow"}),
    ("response", {"role": "assistant", "content": [{"type": "text", "text": "Hello"}]}),
]


def stream_for(events: list[tuple[str | None, object]], **headers: str) -> AgentRunStream:
    client, _ = make_client([sse_response(events, status=200, **headers)])
    return client.agent.stream({"messages": []})


class TestAccumulators(CortexAgentTestCase):
    def test_accumulates_each_delta_channel_separately(self) -> None:
        stream = stream_for(FULL_RUN)
        stream.done()
        self.assertEqual(stream.current_text, "Hello")
        self.assertEqual(stream.current_thinking, "hmm")
        self.assertEqual(stream.current_analyst, "SELECT")
        self.assertEqual(stream.current_sql_explanation, "picks rows")
        self.assertEqual(stream.current_debug, "trace")

    def test_final_text_drains_and_returns_the_accumulated_text(self) -> None:
        self.assertEqual(stream_for(FULL_RUN).final_text(), "Hello")

    def test_debug_delta_also_accepts_a_text_field(self) -> None:
        stream = stream_for([("debug.delta", {"text": "from-text"})])
        stream.done()
        self.assertEqual(stream.current_debug, "from-text")

    def test_events_captures_every_event_in_wire_order(self) -> None:
        stream = stream_for(FULL_RUN)
        stream.done()
        self.assertEqual([e["event"] for e in stream.events], [name for name, _ in FULL_RUN])


class TestCallbacks(CortexAgentTestCase):
    def test_text_callbacks_receive_delta_and_accumulated(self) -> None:
        seen: list[tuple[str, str]] = []
        stream = stream_for(FULL_RUN).on(StreamEvent.TEXT, lambda d, a: seen.append((d, a)))
        stream.done()
        self.assertEqual(seen, [("Hel", "Hel"), ("lo", "Hello")])

    def test_the_event_channel_fires_for_every_event(self) -> None:
        seen: list[dict[str, Any]] = []
        stream = stream_for(FULL_RUN).on(StreamEvent.EVENT, seen.append)
        stream.done()
        self.assertEqual(len(seen), len(FULL_RUN))

    def test_dispatches_each_passthrough_channel(self) -> None:
        hits: dict[str, int] = {}

        def counter(channel: str) -> Callable[[dict[str, Any]], None]:
            def cb(_event: dict[str, Any]) -> None:
                hits[channel] = hits.get(channel, 0) + 1

            return cb

        channels = [
            StreamEvent.METADATA,
            StreamEvent.TEXT_COMPLETE,
            StreamEvent.THINKING_COMPLETE,
            StreamEvent.TOOL_USE,
            StreamEvent.TOOL_RESULT,
            StreamEvent.TABLE,
            StreamEvent.CHART,
            StreamEvent.STATUS,
            StreamEvent.WARNING,
            StreamEvent.END,
        ]
        stream = stream_for(FULL_RUN)
        for channel in channels:
            stream.on(channel, counter(channel))
        stream.done()
        self.assertEqual(hits, dict.fromkeys(channels, 1))

    def test_registering_an_unknown_channel_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown stream event"):
            stream_for([]).on("textComplete", lambda _e: None)

    def test_on_is_chainable(self) -> None:
        stream = stream_for([])
        self.assertIs(stream.on(StreamEvent.TEXT, lambda _d, _a: None), stream)


class TestFinalMessage(CortexAgentTestCase):
    def test_returns_the_terminal_response_event(self) -> None:
        message = stream_for(FULL_RUN).final_message()
        self.assertEqual(message["event"], "response")
        self.assertEqual(message["content"], [{"type": "text", "text": "Hello"}])

    def test_raises_when_the_stream_ends_without_a_response_event(self) -> None:
        stream = stream_for([("response.text.delta", {"text": "a"})])
        with self.assertRaisesRegex(CortexAgentError, "without a `response` event"):
            stream.final_message()

    def test_raises_the_error_event_as_an_exception(self) -> None:
        stream = stream_for([("error", {"message": "model exploded", "code": "1234"})])
        with self.assertRaisesRegex(CortexAgentError, "model exploded"):
            stream.final_message()

    def test_an_error_event_also_fires_the_error_channel(self) -> None:
        seen: list[Exception] = []
        stream = stream_for([("error", {"message": "boom"})]).on(StreamEvent.ERROR, seen.append)
        stream.done()
        self.assertEqual(len(seen), 1)
        self.assertIsNotNone(stream.error)
        self.assertEqual(str(stream.error), "boom")

    def test_an_error_event_without_a_message_gets_a_default(self) -> None:
        stream = stream_for([("error", {"code": "1"})])
        stream.done()
        self.assertEqual(str(stream.error), "Agent error")


class TestLifecycle(CortexAgentTestCase):
    def test_request_id_is_read_from_the_response_headers(self) -> None:
        stream = stream_for(FULL_RUN, **{"x-snowflake-request-id": "req-55"})
        self.assertIsNone(stream.request_id)  # not issued yet
        stream.done()
        self.assertEqual(stream.request_id, "req-55")

    def test_the_request_is_lazy_until_the_first_drain(self) -> None:
        client, transport = make_client([sse_response(FULL_RUN)])
        stream = client.agent.stream({"messages": []})
        self.assertEqual(transport.call_count, 0)
        stream.done()
        self.assertEqual(transport.call_count, 1)

    def test_re_iteration_replays_buffered_events_without_a_second_request(self) -> None:
        client, transport = make_client([sse_response(FULL_RUN)])
        stream = client.agent.stream({"messages": []})
        first = [e["event"] for e in stream]
        second = [e["event"] for e in stream]
        self.assertEqual(first, second)
        self.assertEqual(transport.call_count, 1)

    def test_done_is_idempotent(self) -> None:
        stream = stream_for(FULL_RUN)
        stream.done()
        stream.done()
        self.assertEqual(stream.current_text, "Hello")

    def test_abort_stops_iteration_at_the_next_event(self) -> None:
        from snowflake.cortex.agents import APIConnectionAbortedError

        stream = stream_for(FULL_RUN)
        seen = []
        with self.assertRaises(APIConnectionAbortedError):
            for event in stream:
                seen.append(event)
                stream.abort()
        self.assertEqual(len(seen), 1)

    def test_works_as_a_context_manager(self) -> None:
        with stream_for(FULL_RUN) as stream:
            self.assertEqual(stream.final_text(), "Hello")

    def test_requires_exactly_one_source(self) -> None:
        with self.assertRaisesRegex(ValueError, "exactly one"):
            AgentRunStream()
        with self.assertRaisesRegex(ValueError, "exactly one"):
            AgentRunStream(lambda: httpx.Response(200), events=iter(()))

    def test_stream_sets_the_stream_flag_on_the_request_body(self) -> None:
        import json

        client, transport = make_client([sse_response(FULL_RUN)])
        client.agent.stream({"messages": []}).done()
        self.assertIs(json.loads(transport.requests[0].content)["stream"], True)
        self.assertEqual(transport.requests[0].headers["accept"], "text/event-stream")


if __name__ == "__main__":
    absltest.main()
