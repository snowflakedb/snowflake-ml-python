"""``AsyncRun`` construction and high-level background-run waiting."""

from __future__ import annotations

from typing import Any

import httpx
from absl.testing import absltest, parameterized
from cortex_agent_test_support import (
    CortexAgentTestCase,
    json_response,
    make_client,
    sse_response,
)

from snowflake.cortex.agents import APIConnectionError, CortexAgentError
from snowflake.cortex.agents.api import AsyncRun
from snowflake.cortex.agents.api_response import APIResponse


class _StubClient:
    """Minimal stand-in — construction only needs a client object."""

    pass


class TestConstruction(CortexAgentTestCase):
    def test_populates_run_id_initial_status_and_response_body(self) -> None:
        response_body = {"status": "in_progress", "metadata": {"run_id": "8834-4442"}}
        run = AsyncRun(_StubClient(), response_body)  # type: ignore[arg-type]
        self.assertEqual(run.run_id, "8834-4442")
        self.assertEqual(run.initial_status, "in_progress")
        self.assertIs(run.response_body, response_body)
        self.assertIsNone(run.response)
        self.assertIsNone(run.request_id)

    def test_preserves_the_kickoff_response_when_built_from_api_response(self) -> None:
        response = json_response({}, status=200, **{"x-snowflake-request-id": "req-kickoff"})
        result = APIResponse(
            response,
            {"status": "in_progress", "metadata": {"run_id": "8834-4442"}},
        )
        run = AsyncRun.from_api_response(_StubClient(), result)  # type: ignore[arg-type]
        self.assertIs(run.response, response)
        self.assertEqual(run.request_id, "req-kickoff")

    @parameterized.parameters(  # type: ignore[misc]
        {"response_body": {"status": "in_progress", "metadata": {}}},
        {"response_body": {"status": "in_progress"}},
        {"response_body": {"status": "in_progress", "metadata": {"run_id": ""}}},
    )
    def test_raises_when_run_id_is_missing(self, response_body: dict[str, Any]) -> None:
        with self.assertRaises(CortexAgentError):
            AsyncRun(_StubClient(), response_body)  # type: ignore[arg-type]

    def test_the_error_message_points_at_background_true(self) -> None:
        with self.assertRaisesRegex(CortexAgentError, "background: True"):
            AsyncRun(_StubClient(), {"status": "in_progress"})  # type: ignore[arg-type]


class TestWait(CortexAgentTestCase):
    def test_wait_returns_the_streamed_view_when_live_streaming_succeeds(self) -> None:
        client, _ = make_client(
            [
                sse_response(
                    [
                        ("response.text.delta", {"text": "hi"}),
                        (
                            "response",
                            {
                                "content": [{"type": "text", "text": "hi"}],
                                "metadata": {"run_id": "42-7"},
                            },
                        ),
                    ],
                    status=200,
                    **{"x-snowflake-request-id": "req-live"},
                )
            ]
        )
        run = AsyncRun(client, {"metadata": {"run_id": "42-7"}})
        view = run.wait()
        self.assertEqual(view.text, "hi")
        self.assertEqual(view.request_id, "req-live")
        self.assertIsNotNone(view.response)
        self.assertIsNotNone(view.events)

    def test_wait_falls_back_to_the_committed_thread_reply_after_399528(self) -> None:
        client, transport = make_client(
            [
                sse_response([("error", {"code": "399528", "message": "not attachable"})]),
                json_response(
                    {
                        "messages": [
                            {
                                "message_id": 8,
                                "parent_id": 7,
                                "created_on": 2,
                                "request_id": "req-thread",
                                "message_payload": (
                                    '{"role":"assistant","content":' '[{"type":"text","text":"committed"}]}'
                                ),
                            }
                        ]
                    }
                ),
            ]
        )
        run = AsyncRun(client, {"metadata": {"run_id": "42-7"}})
        view = run.wait(poll_interval=0)
        self.assertEqual(view.text, "committed")
        self.assertIsNone(view.events)
        self.assertEqual(view.request_id, "req-thread")
        self.assertEqual(transport.call_count, 2)

    def test_wait_reports_the_live_response_event_status(self) -> None:
        client, _ = make_client(
            [
                sse_response(
                    [
                        (
                            "response",
                            {
                                "content": [],
                                "metadata": {"run_id": "42-7"},
                                "status": "cancelled",
                            },
                        ),
                    ]
                )
            ]
        )
        run = AsyncRun(client, {"metadata": {"run_id": "42-7"}})
        self.assertEqual(run.wait().status, "cancelled")

    def test_wait_reports_the_persisted_reply_status_after_falling_back(self) -> None:
        client, _ = make_client(
            [
                sse_response([("error", {"code": "399528", "message": "not attachable"})]),
                json_response(
                    {
                        "messages": [
                            {
                                "message_id": 8,
                                "parent_id": 7,
                                "created_on": 2,
                                "message_payload": (
                                    '{"role":"assistant","content":'
                                    '[{"type":"text","text":"timed out"}],"status":"timed_out"}'
                                ),
                            }
                        ]
                    }
                ),
            ]
        )
        run = AsyncRun(client, {"metadata": {"run_id": "42-7"}})
        view = run.wait(poll_interval=0)
        self.assertEqual(view.status, "timed_out")
        self.assertEqual(view.text, "timed out")

    def test_wait_falls_back_after_transport_failure(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.startswith("/api/v2/cortex/agent/runs/"):
                raise APIConnectionError("network down")
            return json_response(
                {
                    "messages": [
                        {
                            "message_id": 8,
                            "parent_id": 7,
                            "request_id": "req-thread",
                            "message_payload": (
                                '{"role":"assistant","content":' '[{"type":"text","text":"thread reply"}]}'
                            ),
                        }
                    ]
                }
            )

        client, _ = make_client(handler)
        run = AsyncRun(client, {"metadata": {"run_id": "42-7"}})
        self.assertEqual(run.wait().text, "thread reply")

    def test_wait_rethrows_the_live_stream_error_when_fallback_is_disabled(self) -> None:
        client, _ = make_client([sse_response([("error", {"code": "399528", "message": "not attachable"})])])
        run = AsyncRun(client, {"metadata": {"run_id": "42-7"}})
        with self.assertRaisesRegex(CortexAgentError, "not attachable"):
            run.wait(fallback_to_thread=False)

    def test_wait_derives_thread_and_message_ids_from_run_id(self) -> None:
        client, _ = make_client(
            [
                sse_response([("error", {"code": "399528"})]),
                json_response(
                    {
                        "messages": [
                            {
                                "message_id": 8,
                                "parent_id": 7,
                                "message_payload": (
                                    '{"role":"assistant","content":' '[{"type":"text","text":"parsed"}]}'
                                ),
                            }
                        ]
                    }
                ),
            ]
        )
        run = AsyncRun(client, {"metadata": {"run_id": "thread-with-dashes-7"}})
        self.assertEqual(run.wait(poll_interval=0).text, "parsed")

    def test_wait_times_out_when_the_persisted_reply_never_appears(self) -> None:
        client, _ = make_client(
            [
                sse_response([("error", {"code": "399528"})]),
                json_response({"messages": []}),
            ]
        )
        run = AsyncRun(client, {"metadata": {"run_id": "42-7"}})
        with self.assertRaisesRegex(CortexAgentError, "no persisted reply appeared"):
            run.wait(poll_interval=0, thread_fallback_timeout=0)

    def test_cancel_posts_to_the_cancel_endpoint_and_returns_api_response(self) -> None:
        client, transport = make_client([json_response({"status": "cancelled"})])
        run = AsyncRun(client, {"metadata": {"run_id": "42-7"}})
        result = run.cancel()
        self.assertIsInstance(result, APIResponse)
        self.assertEqual(result.response_body, {"status": "cancelled"})
        self.assertEqual(transport.requests[0].url.path, "/api/v2/cortex/agent/runs/42-7/cancel")
        self.assertEqual(transport.requests[0].method, "POST")


if __name__ == "__main__":
    absltest.main()
