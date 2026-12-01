"""Load-shed retry: ``agent:run`` is retried on HTTP 503 / 429 by default.

Those statuses mean the request was refused before it was handled (ingress load
shedding, rate limiting), so re-sending cannot duplicate a run. 502 / 504 are
never retried for non-idempotent or streaming calls: a gateway may already have
forwarded the request, and a replay could start a duplicate run. Mirrors the
Cortex Code CLI's agent:run retry (cortex#163303).
"""

from __future__ import annotations

import asyncio
import random
import time
from unittest import mock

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

from snowflake.cortex.agents import (
    APIConnectionError,
    CortexAgentError,
    InternalServerError,
    RateLimitError,
)
from snowflake.cortex.agents._constants import LOAD_SHED_STATUSES

AGENT_RUN = "/api/v2/cortex/agent:run"
BODY = {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}
TURN = [
    ("response.text.delta", {"text": "Hello"}),
    (
        "response",
        {"role": "assistant", "content": [{"type": "text", "text": "Hello"}]},
    ),
]


def error(status: int, **headers: str) -> httpx.Response:
    return json_response({"message": f"HTTP {status}"}, status=status, **headers)


def record_sleeps(test_case: absltest.TestCase) -> list[float]:
    """Record every retry sleep instead of waiting, with no jitter."""
    recorded: list[float] = []

    async def _async_sleep(seconds: float) -> None:
        recorded.append(seconds)

    for patcher in (
        mock.patch.object(time, "sleep", new=recorded.append),
        mock.patch.object(asyncio, "sleep", new=_async_sleep),
        mock.patch.object(random, "random", new=lambda: 0.0),
    ):
        patcher.start()
        test_case.addCleanup(patcher.stop)
    return recorded


class LoadShedStatusesTest(CortexAgentTestCase):
    def test_load_shed_statuses_are_429_and_503(self) -> None:
        self.assertEqual(LOAD_SHED_STATUSES, frozenset({429, 503}))


class TestLoadShedRetried(CortexAgentTestCase):
    @parameterized.parameters(503, 429)  # type: ignore[misc]
    def test_streaming_agent_run_is_retried_by_default(self, status: int) -> None:
        client, transport = make_client([error(status), sse_response(TURN)])
        self.assertEqual(client.agent.stream(BODY).final_text(), "Hello")
        self.assertEqual(transport.call_count, 2)
        self.assertTrue(all(r.method == "POST" for r in transport.requests))
        self.assertTrue(all(r.url.path == AGENT_RUN for r in transport.requests))

    @parameterized.parameters(503, 429)  # type: ignore[misc]
    def test_non_streaming_post_is_retried_by_default(self, status: int) -> None:
        client, transport = make_client([error(status), json_response({"ok": True})])
        self.assertEqual(client.request("POST", AGENT_RUN, json_body={**BODY, "stream": False}), {"ok": True})
        self.assertEqual(transport.call_count, 2)

    @parameterized.parameters(503, 429)  # type: ignore[misc]
    def test_async_streaming_agent_run_is_retried_by_default(self, status: int) -> None:
        async def go() -> tuple[str, int]:
            client, transport = make_async_client([error(status), sse_response(TURN)])
            text = await client.agent.stream(BODY).final_text()
            return text, transport.call_count

        self.assertEqual(run_async(go()), ("Hello", 2))

    def test_backs_off_3s_then_6s_matching_the_cli(self) -> None:
        sleeps = record_sleeps(self)
        client, transport = make_client([error(503)])
        with self.assertRaises(InternalServerError):
            client.agent.stream(BODY).until_done()
        self.assertEqual(transport.call_count, 3)
        self.assertEqual(sleeps, [3.0, 6.0])

    def test_async_backs_off_3s_then_6s(self) -> None:
        sleeps = record_sleeps(self)

        async def go() -> int:
            client, transport = make_async_client([error(429)])
            with self.assertRaises(RateLimitError):
                await client.agent.stream(BODY).until_done()
            return transport.call_count

        self.assertEqual(run_async(go()), 3)
        self.assertEqual(sleeps, [3.0, 6.0])

    def test_stops_after_the_default_two_retries(self) -> None:
        client, transport = make_client([error(429)])
        with self.assertRaises(RateLimitError):
            client.agent.stream(BODY).until_done()
        # Initial attempt plus two retries.
        self.assertEqual(transport.call_count, 3)

    def test_max_retries_is_the_attempt_limit(self) -> None:
        client, transport = make_client([error(503)], max_retries=1)
        with self.assertRaises(InternalServerError):
            client.agent.stream(BODY).until_done()
        self.assertEqual(transport.call_count, 2)

    def test_max_retries_zero_turns_it_off(self) -> None:
        client, transport = make_client([error(503)], max_retries=0)
        with self.assertRaises(InternalServerError):
            client.agent.stream(BODY).until_done()
        self.assertEqual(transport.call_count, 1)

    def test_honours_retry_after(self) -> None:
        sleeps = record_sleeps(self)
        client, transport = make_client([error(503, **{"retry-after": "10"}), sse_response(TURN)])
        self.assertEqual(client.agent.stream(BODY).final_text(), "Hello")
        self.assertEqual(transport.call_count, 2)
        self.assertEqual(sleeps, [10.0])

    def test_ignores_a_retry_after_over_60s(self) -> None:
        sleeps = record_sleeps(self)
        client, _ = make_client([error(429, **{"retry-after": "86400"}), sse_response(TURN)])
        self.assertEqual(client.agent.stream(BODY).final_text(), "Hello")
        self.assertEqual(sleeps, [3.0])

    def test_x_should_retry_false_still_wins(self) -> None:
        client, transport = make_client([error(503, **{"x-should-retry": "false"})])
        with self.assertRaises(InternalServerError):
            client.agent.stream(BODY).until_done()
        self.assertEqual(transport.call_count, 1)


class TestGatewayErrorsNotReplayed(CortexAgentTestCase):
    @parameterized.parameters(502, 504)  # type: ignore[misc]
    def test_streaming_agent_run_is_not_retried(self, status: int) -> None:
        client, transport = make_client([error(status), sse_response(TURN)])
        with self.assertRaises(InternalServerError):
            client.agent.stream(BODY).until_done()
        self.assertEqual(transport.call_count, 1)

    @parameterized.parameters(502, 504)  # type: ignore[misc]
    def test_streaming_agent_run_is_not_retried_even_with_retry_streaming(self, status: int) -> None:
        client, transport = make_client([error(status), sse_response(TURN)])
        with self.assertRaises(InternalServerError):
            client.agent.stream(
                BODY,
                options={"retry_policy": {"max_retries": 3, "retry_streaming": True}},
            ).until_done()
        self.assertEqual(transport.call_count, 1)

    @parameterized.parameters(502, 504)  # type: ignore[misc]
    def test_post_is_not_retried_even_with_a_per_request_policy(self, status: int) -> None:
        client, transport = make_client([error(status), json_response({"ok": True})])
        with self.assertRaises(InternalServerError):
            client.request(
                "POST",
                AGENT_RUN,
                json_body={**BODY, "stream": False},
                options={"retry_policy": {"max_retries": 3}},
            )
        self.assertEqual(transport.call_count, 1)

    @parameterized.parameters(502, 504)  # type: ignore[misc]
    def test_post_is_not_retried_even_with_x_should_retry(self, status: int) -> None:
        client, transport = make_client([error(status, **{"x-should-retry": "true"}), json_response({"ok": True})])
        with self.assertRaises(InternalServerError):
            client.request(
                "POST",
                AGENT_RUN,
                json_body=BODY,
                options={"retry_policy": {"max_retries": 3}},
            )
        self.assertEqual(transport.call_count, 1)

    @parameterized.parameters(502, 504)  # type: ignore[misc]
    def test_async_streaming_agent_run_is_not_retried(self, status: int) -> None:
        async def go() -> int:
            client, transport = make_async_client([error(status), sse_response(TURN)])
            with self.assertRaises(InternalServerError):
                await client.agent.stream(BODY).until_done()
            return transport.call_count

        self.assertEqual(run_async(go()), 1)

    @parameterized.parameters(502, 504)  # type: ignore[misc]
    def test_idempotent_get_is_still_retried(self, status: int) -> None:
        client, transport = make_client([error(status), json_response({"ok": True})])
        self.assertEqual(client.request("GET", "/api/v2/cortex/threads/1"), {"ok": True})
        self.assertEqual(transport.call_count, 2)


class TestOtherFailuresKeepTheirOptIn(CortexAgentTestCase):
    def test_streaming_agent_run_is_not_retried_on_500(self) -> None:
        client, transport = make_client([error(500), sse_response(TURN)])
        with self.assertRaises(CortexAgentError):
            client.agent.stream(BODY).until_done()
        self.assertEqual(transport.call_count, 1)

    def test_streaming_agent_run_is_not_retried_after_a_transport_error(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            raise httpx.ConnectError("boom", request=request)

        client, _ = make_client(handler)
        with self.assertRaises(APIConnectionError):
            client.agent.stream(BODY).until_done()
        self.assertEqual(calls, 1)

    def test_post_is_still_retried_on_500_with_a_per_request_policy(self) -> None:
        client, transport = make_client([error(500), json_response({"ok": True})])
        self.assertEqual(
            client.request("POST", AGENT_RUN, json_body=BODY, options={"retry_policy": {"max_retries": 1}}),
            {"ok": True},
        )
        self.assertEqual(transport.call_count, 2)


if __name__ == "__main__":
    absltest.main()
