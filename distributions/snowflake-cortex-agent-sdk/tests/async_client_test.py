"""The async client: parity with the sync one, plus the async-only mechanics."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import httpx
from absl.testing import absltest
from cortex_agent_test_support import (
    CortexAgentTestCase,
    alist,
    json_response,
    make_async_client,
    run_async,
    sse_response,
)

from snowflake.cortex.agents import (
    APIConnectionError,
    AuthRefreshContext,
    CortexAgentError,
    NotFoundError,
)
from snowflake.cortex.agents.api import (
    AgentResponseView,
    AsyncAgentRunStream,
    AsyncBackgroundRun,
    AsyncCortexAgentClient,
    AsyncThreadsPage,
    StreamEvent,
)

TURN = [
    ("metadata", {"metadata": {"role": "assistant", "message_id": 8, "run_id": "42-7"}}),
    ("response.thinking.delta", {"text": "hmm"}),
    ("response.text.delta", {"text": "Hel"}),
    ("response.text.delta", {"text": "lo"}),
    (
        "response",
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "Hello"}],
            "metadata": {"message_id": 8, "run_id": "42-7"},
        },
    ),
]


class TestLifecycle(CortexAgentTestCase):
    def test_is_an_async_context_manager(self) -> None:
        async def go() -> bool:
            client = AsyncCortexAgentClient(base_url="https://x", auth="t")
            async with client:
                pass
            return client.is_closed

        self.assertIs(run_async(go()), True)

    def test_close_is_a_no_op_for_an_injected_transport(self) -> None:
        async def go() -> bool:
            client, _ = make_async_client([json_response({})])
            http = client._http
            await client.close()
            return http.is_closed

        self.assertIs(run_async(go()), False)

    def test_exposes_all_five_resource_namespaces(self) -> None:
        client, _ = make_async_client([json_response({})])
        self.assertIsNotNone(client.agent)
        self.assertIsNotNone(client.coding_agent)
        self.assertIsNotNone(client.runs)
        self.assertIsNotNone(client.threads)
        self.assertIsNotNone(client.feedback)


class TestRequests(CortexAgentTestCase):
    def test_json_request_returns_parsed_data(self) -> None:
        async def go() -> object:
            client, _ = make_async_client([json_response({"ok": True})])
            return await client.threads.create(origin_application="a")

        self.assertEqual(run_async(go()), {"ok": True})

    def test_raises_typed_errors(self) -> None:
        async def go() -> None:
            client, _ = make_async_client([json_response({"message": "gone"}, status=404)], max_retries=0)
            await client.threads.describe(1)

        with self.assertRaises(NotFoundError):
            run_async(go())

    def test_retries_5xx_then_succeeds_without_blocking(self) -> None:
        async def go() -> tuple[list[dict[str, Any]], int]:
            client, transport = make_async_client(
                [json_response({"message": "down"}, status=503), json_response([{"thread_id": 1}])],
                max_retries=2,
            )
            data = await client.threads.list()
            return data.data, transport.call_count

        self.assertEqual(run_async(go()), ([{"thread_id": 1}], 2))

    def test_retries_transport_errors(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            raise httpx.ConnectError("boom", request=request)

        async def go() -> None:
            client, _ = make_async_client(handler, max_retries=1)
            await client.threads.list()

        with self.assertRaises(APIConnectionError):
            run_async(go())
        self.assertEqual(calls, 2)

    def test_request_with_response_carries_metadata(self) -> None:
        async def go() -> tuple[str | None, int, int, object]:
            client, _ = make_async_client([json_response({"x": 1}, status=200, **{"x-snowflake-request-id": "req-9"})])
            result = await client.request_with_response("GET", "/foo")
            return result.request_id, result.status_code, result.retries_taken, result.response_body

        self.assertEqual(run_async(go()), ("req-9", 200, 0, {"x": 1}))


class TestAuthRefresh(CortexAgentTestCase):
    def test_does_not_consume_a_successful_sse_response(self) -> None:
        class FailIfRead(httpx.AsyncByteStream):
            async def __aiter__(self) -> AsyncIterator[bytes]:
                raise AssertionError("auth refresh must not consume a live SSE response")
                yield b""  # pragma: no cover - makes this an iterator for the type checker

            async def aclose(self) -> None:
                pass

        async def go() -> None:
            client, _ = make_async_client(
                [
                    httpx.Response(
                        200,
                        headers={"content-type": "text/event-stream"},
                        stream=FailIfRead(),
                    )
                ],
                refresh_auth=lambda _context: None,
            )
            response = await client.stream("GET", "/foo")
            await response.aclose()

        run_async(go())

    def test_accepts_a_sync_refresh_callback(self) -> None:
        tokens = iter(["stale", "fresh"])
        seen = []

        def refresh_auth(context: AuthRefreshContext) -> None:
            seen.append((context.attempt, context.request_id, context.response_body["code"]))

        async def go() -> tuple[object, int, str, str]:
            client, transport = make_async_client(
                [
                    json_response(
                        {"code": "390112", "message": "expired"},
                        status=401,
                        **{"retry-after": "120"},
                    ),
                    json_response({"ok": True}),
                ],
                auth=lambda: next(tokens),
                refresh_auth=refresh_auth,
                max_retries=0,
            )
            result = await client.request("GET", "/foo")
            return (
                result,
                transport.call_count,
                transport.requests[0].headers["authorization"],
                transport.requests[1].headers["authorization"],
            )

        self.assertEqual(run_async(go()), ({"ok": True}, 2, "Bearer stale", "Bearer fresh"))
        self.assertEqual(seen, [(1, None, "390112")])

    def test_refreshes_legacy_200_expired_session_envelope(self) -> None:
        tokens = iter(["stale", "fresh"])
        called = []

        def refresh_auth(context: AuthRefreshContext) -> None:
            called.append((context.attempt, context.response_body["code"]))

        async def go() -> tuple[object, int, str, str]:
            client, transport = make_async_client(
                [
                    json_response({"code": "390112", "message": "expired"}),
                    json_response({"ok": True}),
                ],
                auth=lambda: next(tokens),
                refresh_auth=refresh_auth,
                max_retries=0,
            )
            result = await client.request("GET", "/foo")
            return (
                result,
                transport.call_count,
                transport.requests[0].headers["authorization"],
                transport.requests[1].headers["authorization"],
            )

        self.assertEqual(run_async(go()), ({"ok": True}, 2, "Bearer stale", "Bearer fresh"))
        self.assertEqual(called, [(1, "390112")])


class TestStreaming(CortexAgentTestCase):
    def test_stream_is_not_a_coroutine_and_is_lazy(self) -> None:
        client, transport = make_async_client([sse_response(TURN)])
        stream = client.agent.stream({"messages": []})
        self.assertIsInstance(stream, AsyncAgentRunStream)
        self.assertEqual(transport.call_count, 0)

    def test_async_iteration_yields_every_event(self) -> None:
        async def go() -> list[str]:
            client, _ = make_async_client([sse_response(TURN)])
            stream = client.agent.stream({"messages": []})
            return [e["event"] async for e in stream]

        self.assertEqual(run_async(go()), [name for name, _ in TURN])

    def test_text_stream_yields_only_text_deltas(self) -> None:
        async def go() -> list[str]:
            client, _ = make_async_client([sse_response(TURN)])
            stream = client.agent.stream({"messages": []})
            return await alist(stream.text_stream)

        self.assertEqual(run_async(go()), ["Hel", "lo"])

    def test_final_text_drains_and_accumulates(self) -> None:
        async def go() -> str:
            client, _ = make_async_client([sse_response(TURN)])
            return await client.agent.stream({"messages": []}).final_text()

        self.assertEqual(run_async(go()), "Hello")

    def test_callbacks_fire_during_the_drain(self) -> None:
        async def go() -> list[tuple[str, str]]:
            seen: list[tuple[str, str]] = []
            client, _ = make_async_client([sse_response(TURN)])
            stream = client.agent.stream({"messages": []})
            stream.on(StreamEvent.TEXT, lambda d, a: seen.append((d, a)))
            await stream.until_done()
            return seen

        self.assertEqual(run_async(go()), [("Hel", "Hel"), ("lo", "Hello")])

    def test_final_message_returns_the_terminal_event(self) -> None:
        async def go() -> dict[str, Any]:
            client, _ = make_async_client([sse_response(TURN)])
            return await client.agent.stream({"messages": []}).final_message()

        self.assertEqual(run_async(go())["event"], "response")

    def test_an_error_event_raises_from_final_message(self) -> None:
        async def go() -> dict[str, Any]:
            client, _ = make_async_client([sse_response([("error", {"message": "boom"})])])
            return await client.agent.stream({"messages": []}).final_message()

        with self.assertRaisesRegex(CortexAgentError, "boom"):
            run_async(go())

    def test_request_id_is_available_after_the_drain(self) -> None:
        async def go() -> str | None:
            client, _ = make_async_client([sse_response(TURN, status=200, **{"x-snowflake-request-id": "req-55"})])
            stream = client.agent.stream({"messages": []})
            await stream.until_done()
            return stream.request_id

        self.assertEqual(run_async(go()), "req-55")

    def test_works_as_an_async_context_manager(self) -> None:
        async def go() -> str:
            client, _ = make_async_client([sse_response(TURN)])
            async with client.agent.stream({"messages": []}) as stream:
                return await stream.final_text()

        self.assertEqual(run_async(go()), "Hello")

    def test_run_with_stream_true_returns_an_async_iterator(self) -> None:
        async def go() -> list[str]:
            client, _ = make_async_client([sse_response(TURN)])
            events = await client.agent.run({"messages": []})
            assert isinstance(events, AsyncIterator)
            return [e["event"] async for e in events]

        self.assertEqual(run_async(go())[-1], "response")

    def test_streaming_requests_are_not_retried_on_a_5xx(self) -> None:
        # 503/429 are the exception (load shedding); see test_load_shed_retry.py.
        async def go() -> int:
            client, transport = make_async_client([json_response({"message": "down"}, status=500)], max_retries=3)
            with self.assertRaises(CortexAgentError):
                await client.agent.stream({"messages": []}).until_done()
            return transport.call_count

        self.assertEqual(run_async(go()), 1)

    def test_cancelling_the_task_stops_the_stream(self) -> None:
        async def go() -> bool:
            client, _ = make_async_client([sse_response(TURN)])
            stream = client.agent.stream({"messages": []})

            async def drain() -> None:
                async for _ in stream:
                    await asyncio.sleep(3600)

            task = asyncio.create_task(drain())
            await asyncio.sleep(0)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                return True
            return False

        self.assertIs(run_async(go()), True)


class TestNonStreamingDispatch(CortexAgentTestCase):
    def test_stream_false_returns_a_response_view(self) -> None:
        async def go() -> AgentResponseView:
            client, _ = make_async_client(
                [json_response({"role": "assistant", "content": [{"type": "text", "text": "hi"}]})]
            )
            result = await client.agent.run({"messages": [], "stream": False})
            assert isinstance(result, AgentResponseView)
            return result

        view = run_async(go())
        self.assertIsInstance(view, AgentResponseView)
        self.assertEqual(view.text, "hi")

    def test_background_true_returns_an_async_background_run(self) -> None:
        async def go() -> AsyncBackgroundRun:
            client, _ = make_async_client([json_response({"status": "in_progress", "metadata": {"run_id": "42-7"}})])
            result = await client.agent.run({"messages": [], "stream": False, "background": True})
            assert isinstance(result, AsyncBackgroundRun)
            return result

        run = run_async(go())
        self.assertIsInstance(run, AsyncBackgroundRun)
        self.assertEqual(run.run_id, "42-7")

    def test_background_run_wait_drains_the_live_stream(self) -> None:
        async def go() -> AgentResponseView:
            client, _ = make_async_client(
                [
                    json_response({"status": "in_progress", "metadata": {"run_id": "42-7"}}),
                    sse_response(TURN),
                ]
            )
            bg_run = await client.agent.run({"messages": [], "stream": False, "background": True})
            assert isinstance(bg_run, AsyncBackgroundRun)
            return await bg_run.wait()

        view = run_async(go())
        self.assertEqual(view.text, "Hello")
        self.assertIsNotNone(view.events)

    def test_background_run_wait_falls_back_to_the_committed_reply(self) -> None:
        async def go() -> AgentResponseView:
            client, _ = make_async_client(
                [
                    json_response({"status": "in_progress", "metadata": {"run_id": "42-7"}}),
                    sse_response([("error", {"code": "399528"})]),
                    json_response(
                        {
                            "messages": [
                                {
                                    "message_id": 8,
                                    "parent_id": 7,
                                    "created_on": 2,
                                    "message_payload": (
                                        '{"role":"assistant","content":' '[{"type":"text","text":"committed"}]}'
                                    ),
                                }
                            ]
                        }
                    ),
                ]
            )
            bg_run = await client.agent.run({"messages": [], "stream": False, "background": True})
            assert isinstance(bg_run, AsyncBackgroundRun)
            return await bg_run.wait(poll_interval=0)

        view = run_async(go())
        self.assertEqual(view.text, "committed")
        self.assertIsNone(view.events)


class TestPagination(CortexAgentTestCase):
    def test_list_returns_an_async_page(self) -> None:
        async def go() -> AsyncThreadsPage:
            client, _ = make_async_client([json_response([{"thread_id": 3}])])
            return await client.threads.list(page_size=10)

        page = run_async(go())
        self.assertIsInstance(page, AsyncThreadsPage)
        self.assertEqual(page.data, [{"thread_id": 3}])
        self.assertIs(page.has_more, False)

    def test_async_iteration_walks_every_page(self) -> None:
        async def go() -> list[int]:
            client, _ = make_async_client(
                [
                    json_response([{"thread_id": 5}, {"thread_id": 4}]),
                    json_response([{"thread_id": 3}]),
                ]
            )
            page = await client.threads.list(page_size=2)
            return [t["thread_id"] async for t in page]

        self.assertEqual(run_async(go()), [5, 4, 3])

    def test_iter_pages_yields_pages(self) -> None:
        async def go() -> list[int]:
            client, _ = make_async_client(
                [
                    json_response([{"thread_id": 5}, {"thread_id": 4}]),
                    json_response([{"thread_id": 3}]),
                ]
            )
            page = await client.threads.list(page_size=2)
            return [len(p.data) async for p in page.iter_pages()]

        self.assertEqual(run_async(go()), [2, 1])

    def test_the_cursor_advances_using_the_last_thread_id(self) -> None:
        async def go() -> str:
            client, transport = make_async_client(
                [
                    json_response([{"thread_id": 5}, {"thread_id": 4}]),
                    json_response([{"thread_id": 3}]),
                ]
            )
            page = await client.threads.list(page_size=2)
            await alist(page.__aiter__())
            return str(transport.requests[1].url)

        self.assertIn("last_thread_id=4", run_async(go()))


class TestRunsResource(CortexAgentTestCase):
    def test_stream_returns_an_async_iterator(self) -> None:
        async def go() -> list[str]:
            client, transport = make_async_client([sse_response(TURN)])
            events = await client.runs.stream("42-7", starting_after=3)
            names = [e["event"] async for e in events]
            self.assertIn("starting_after=3", str(transport.requests[0].url))
            return names

        self.assertEqual(run_async(go())[-1], "response")

    def test_resume_is_lazy_and_not_a_coroutine(self) -> None:
        client, transport = make_async_client([sse_response(TURN)])
        stream = client.runs.resume("42-7")
        self.assertIsInstance(stream, AsyncAgentRunStream)
        self.assertEqual(transport.call_count, 0)

    def test_cancel_posts_to_the_cancel_path(self) -> None:
        async def go() -> str:
            client, transport = make_async_client([json_response({"status": "cancelled"})])
            await client.runs.cancel("42-7")
            return transport.requests[0].url.path

        self.assertEqual(run_async(go()), "/api/v2/cortex/agent/runs/42-7/cancel")


if __name__ == "__main__":
    absltest.main()
