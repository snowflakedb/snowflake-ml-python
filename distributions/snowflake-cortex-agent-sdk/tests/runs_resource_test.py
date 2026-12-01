"""Low-level ``client.runs`` behavior."""

from __future__ import annotations

import json
import threading

import httpx
from absl.testing import absltest, parameterized
from cortex_agent_test_support import (
    CortexAgentTestCase,
    json_response,
    make_async_client,
    make_client,
    run_async,
    sse_response,
)

from snowflake.cortex.agents import CortexAgentError, RateLimitError
from snowflake.cortex.agents.api import AgentRunStream
from snowflake.cortex.agents.api_response import CancelRunResponse
from snowflake.cortex.agents.errors import APIConnectionAbortedError
from snowflake.cortex.agents.resources.runs import is_run_stream_unavailable


def unavailable_response() -> httpx.Response:
    return sse_response(
        [("error", {"code": "399528", "message": "run stream not attachable"})],
        status=200,
        x_snowflake_request_id="req-unavailable",
    )


class TestRunsStream(CortexAgentTestCase):
    def test_surfaces_399528_as_a_normal_sse_error_event(self) -> None:
        client, _ = make_client([unavailable_response()])
        events = list(client.runs.stream("thread-1-99"))
        self.assertEqual(
            events,
            [
                {
                    "event": "error",
                    "code": "399528",
                    "message": "run stream not attachable",
                }
            ],
        )
        self.assertTrue(is_run_stream_unavailable(events[0]))

    def test_result_opts_into_the_thread_fallback(self) -> None:
        client, _ = make_client(
            [
                unavailable_response(),
                json_response(
                    {
                        "messages": [
                            {
                                "message_id": "100",
                                "parent_id": "99",
                                "message_payload": (
                                    '{"role":"assistant","content":' '[{"type":"text","text":"from thread"}]}'
                                ),
                            }
                        ]
                    }
                ),
            ]
        )
        view = client.runs.result("thread-1-99", fallback_to_thread=True, poll_interval=0)
        self.assertEqual(view.text, "from thread")

    def test_result_keeps_the_raw_error_unless_asked(self) -> None:
        client, transport = make_client([unavailable_response()])
        with self.assertRaisesRegex(CortexAgentError, "attachable"):
            client.runs.result("thread-1-99")
        self.assertEqual(transport.call_count, 1)

    def test_persisted_result_does_not_open_the_live_stream(self) -> None:
        client, transport = make_client(
            [
                json_response(
                    {
                        "messages": [
                            {
                                "message_id": "100",
                                "parent_id": "99",
                                "message_payload": (
                                    '{"role":"assistant","content":' '[{"type":"text","text":"stored"}]}'
                                ),
                            }
                        ]
                    }
                )
            ]
        )
        self.assertEqual(client.runs.persisted_result("thread-1-99", poll_interval=0).text, "stored")
        self.assertEqual(transport.call_count, 1)
        self.assertNotIn("/agent/runs/", str(transport.requests[0].url))

    def test_resume_is_lazy(self) -> None:
        client, transport = make_client([sse_response([("response", {"content": []})])])
        stream = client.runs.resume("thread-1-99")
        self.assertIsInstance(stream, AgentRunStream)
        self.assertEqual(transport.call_count, 0)
        stream.done()
        self.assertEqual(transport.call_count, 1)

    def test_resume_merges_starting_after_with_other_query_params(self) -> None:
        client, transport = make_client([sse_response([("response", {"content": []})])])
        client.runs.resume(
            "thread-1-99",
            starting_after=5,
            options={"extra_query": {"region": "us-west-2"}},
        ).done()
        url = str(transport.requests[0].url)
        self.assertIn("starting_after=5", url)
        self.assertIn("region=us-west-2", url)

    def test_failed_stream_open_raises_a_typed_api_error(self) -> None:
        client, _ = make_client([json_response({"message": "slow down"}, status=429)], max_retries=0)
        with self.assertRaises(RateLimitError):
            client.runs.resume("thread-1-99").done()

    def test_steer_and_recall_use_run_endpoints(self) -> None:
        client, transport = make_client(
            [
                json_response({"client_message_id": "steer-1", "duplicate": False}),
                json_response({"client_message_id": "steer-1", "outcome": "recalled"}),
            ]
        )
        self.assertEqual(
            client.runs.steer("thread-1-99", "steer-1", [{"type": "text", "text": "continue"}]),
            {"client_message_id": "steer-1", "duplicate": False},
        )
        self.assertEqual(
            client.runs.recall("thread-1-99", "steer-1"),
            {
                "client_message_id": "steer-1",
                "outcome": "recalled",
            },
        )
        self.assertEqual(transport.requests[0].url.path, "/api/v2/cortex/agent/runs/thread-1-99/steer")
        self.assertEqual(
            json.loads(transport.requests[0].content),
            {
                "client_message_id": "steer-1",
                "content": [{"type": "text", "text": "continue"}],
            },
        )
        self.assertEqual(transport.requests[1].url.path, "/api/v2/cortex/agent/runs/thread-1-99/steer/steer-1")
        self.assertEqual(transport.requests[1].method, "DELETE")

    def test_cancel_posts_to_the_cancel_endpoint(self) -> None:
        client, transport = make_client([json_response({"status": "cancelled"})])
        self.assertEqual(client.runs.cancel("thread-1-99"), {"status": "cancelled"})
        self.assertEqual(transport.requests[0].url.path, "/api/v2/cortex/agent/runs/thread-1-99/cancel")


CANCEL_PATH = "/api/v2/cortex/agent/runs/thread-1-99/cancel"


def conflict(**headers: str) -> httpx.Response:
    return json_response({"message": "run already terminal"}, 409, **headers)


class TestRunsCancelAlreadyTerminal(CortexAgentTestCase):
    def test_success_is_not_already_terminal(self) -> None:
        client, _ = make_client([json_response({"metadata": {}})])
        result = client.runs.with_raw_response.cancel("thread-1-99")
        self.assertIsInstance(result, CancelRunResponse)
        self.assertEqual(result.status_code, 200)
        self.assertIs(result.already_terminal, False)

    def test_409_is_a_noop_preserving_status(self) -> None:
        client, transport = make_client([conflict(**{"x-snowflake-request-id": "r1"})], retry_policy={"max_retries": 3})
        result = client.runs.with_raw_response.cancel("thread-1-99")
        self.assertIs(result.already_terminal, True)
        self.assertEqual(result.status_code, 409)
        self.assertEqual(result.request_id, "r1")
        self.assertEqual(transport.call_count, 1)  # 409 is never retried here

    def test_plain_call_returns_body_instead_of_raising(self) -> None:
        client, _ = make_client([conflict()])
        self.assertEqual(client.runs.cancel("thread-1-99"), {"message": "run already terminal"})

    @parameterized.parameters(400, 404, 500)  # type: ignore[misc]
    def test_other_errors_still_raise(self, status: int) -> None:
        client, _ = make_client([json_response({"message": "x"}, status)], retry_policy={"max_retries": 0})
        with self.assertRaises(CortexAgentError):
            client.runs.cancel("thread-1-99")

    def test_expired_auth_then_409(self) -> None:
        refreshed: list[object] = []
        client, transport = make_client(
            [json_response({"message": "expired"}, 401), conflict()],
            refresh_auth=lambda ctx: refreshed.append(ctx),
        )
        result = client.runs.with_raw_response.cancel("thread-1-99")
        self.assertIs(result.already_terminal, True)
        self.assertEqual(len(refreshed), 1)
        self.assertEqual(transport.call_count, 2)

    def test_caller_cancellation_beats_late_409(self) -> None:
        event = threading.Event()

        def respond(_request: httpx.Request) -> httpx.Response:
            event.set()
            return conflict()

        client, _ = make_client(respond)
        with self.assertRaises(APIConnectionAbortedError):
            client.runs.cancel("thread-1-99", options={"cancel": event})

    def test_steer_409_still_raises(self) -> None:
        client, _ = make_client([conflict()], retry_policy={"max_retries": 0})
        with self.assertRaises(CortexAgentError):
            client.runs.steer("thread-1-99", "c1", [])

    def test_async_409_is_a_noop(self) -> None:
        client, transport = make_async_client([conflict()], retry_policy={"max_retries": 3})
        result = run_async(client.runs.with_raw_response.cancel("thread-1-99"))
        self.assertIs(result.already_terminal, True)
        self.assertEqual(result.status_code, 409)
        self.assertEqual(transport.call_count, 1)

    def test_async_other_errors_still_raise(self) -> None:
        client, _ = make_async_client([json_response({"message": "x"}, 404)])
        with self.assertRaises(CortexAgentError):
            run_async(client.runs.cancel("thread-1-99"))


if __name__ == "__main__":
    absltest.main()
