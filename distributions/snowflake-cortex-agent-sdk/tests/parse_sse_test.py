"""SSE parser: the flat-vs-envelope wire reshape, sentinels, and error paths."""

from __future__ import annotations

import threading
from collections.abc import AsyncGenerator, AsyncIterator, Generator
from typing import Any, cast

import httpx
from absl.testing import absltest, parameterized
from cortex_agent_test_support import (
    AsyncCortexAgentTestCase,
    CortexAgentTestCase,
    sse_response,
)

from snowflake.cortex.agents import (
    APIConnectionAbortedError,
    APIConnectionError,
    AuthenticationError,
    BadRequestError,
    CortexAgentAPIError,
    CortexAgentError,
    InternalServerError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)
from snowflake.cortex.agents.api import aiter_sse, iter_sse


def streaming(response: httpx.Response) -> httpx.Response:
    """Re-issue ``response`` through a mock transport so it is stream-readable."""
    transport = httpx.MockTransport(lambda _request: response)
    client = httpx.Client(transport=transport)
    request = client.build_request("GET", "https://x/stream")
    return client.send(request, stream=True)


def drain(response: httpx.Response, **kwargs: object) -> list[dict[str, Any]]:
    return list(iter_sse(response, **kwargs))  # type: ignore[arg-type]


class TestEventParsing(CortexAgentTestCase):
    def test_populates_the_discriminator_from_the_sse_event_line(self) -> None:
        response = streaming(
            sse_response(
                [
                    ("response.text.delta", {"text": "hello"}),
                    ("response", {"role": "assistant", "content": []}),
                ]
            )
        )
        self.assertEqual(
            drain(response),
            [
                {"event": "response.text.delta", "text": "hello"},
                {"event": "response", "role": "assistant", "content": []},
            ],
        )

    def test_handles_the_flat_wire_format_with_event_inside_the_data(self) -> None:
        response = streaming(
            sse_response([(None, {"event": "response.text.delta", "text": "hi", "sequence_number": 1})])
        )
        self.assertEqual(drain(response), [{"event": "response.text.delta", "text": "hi", "sequence_number": 1}])

    def test_json_event_field_wins_over_the_sse_event_line(self) -> None:
        response = streaming(sse_response([("metadata", {"event": "response.text.delta", "text": "x"})]))
        self.assertEqual(drain(response)[0]["event"], "response.text.delta")

    def test_skips_the_done_sentinel(self) -> None:
        response = streaming(
            sse_response(
                [
                    ("response.text.delta", {"text": "a"}),
                    (None, "[DONE]"),
                ]
            )
        )
        events = drain(response)
        self.assertEqual(events, [{"event": "response.text.delta", "text": "a"}])

    def test_skips_frames_with_an_empty_data_line(self) -> None:
        response = streaming(sse_response([("ping", ""), ("response", {"content": []})]))
        events = drain(response)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["event"], "response")


class TestErrorHandling(CortexAgentTestCase):
    """A pre-stream HTTP failure must look exactly like a non-streaming one.

    Otherwise ``except NotFoundError`` catches a failed ``threads.describe`` but
    silently misses the identical failure on ``agent.stream``.
    """

    def test_raises_on_non_2xx_before_parsing(self) -> None:
        response = streaming(httpx.Response(500, text="nope"))
        with self.assertRaises(CortexAgentError):
            drain(response)

    @parameterized.parameters(  # type: ignore[misc]
        (400, BadRequestError),
        (401, AuthenticationError),
        (403, PermissionDeniedError),
        (404, NotFoundError),
        (429, RateLimitError),
        (500, InternalServerError),
    )
    def test_raises_the_status_specific_subclass(self, status: int, expected: type[CortexAgentAPIError]) -> None:
        response = streaming(httpx.Response(status, json={"message": "boom"}))
        with self.assertRaises(expected):
            drain(response)

    def test_surfaces_the_servers_message_not_a_generic_string(self) -> None:
        response = streaming(httpx.Response(400, json={"message": "bad model name"}))
        with self.assertRaisesRegex(CortexAgentAPIError, "bad model name"):
            drain(response)

    def test_falls_back_to_http_status_when_the_body_is_not_json(self) -> None:
        response = streaming(httpx.Response(502, text="<html>bad gateway</html>"))
        with self.assertRaisesRegex(CortexAgentAPIError, "HTTP 502") as excinfo:
            drain(response)
        self.assertEqual(excinfo.exception.body, "<html>bad gateway</html>")

    def test_carries_status_and_request_id_on_the_error(self) -> None:
        response = streaming(httpx.Response(403, text="denied", headers={"x-snowflake-request-id": "req-9"}))
        with self.assertRaises(CortexAgentAPIError) as excinfo:
            drain(response)
        self.assertEqual(excinfo.exception.status, 403)
        self.assertEqual(excinfo.exception.request_id, "req-9")

    def test_the_parsed_json_body_is_kept_on_the_error(self) -> None:
        response = streaming(httpx.Response(404, json={"message": "gone", "code": "399999"}))
        with self.assertRaises(CortexAgentAPIError) as excinfo:
            drain(response)
        self.assertEqual(excinfo.exception.body, {"message": "gone", "code": "399999"})

    def test_raises_on_a_non_json_data_line(self) -> None:
        response = streaming(sse_response([("response", "not json at all")]))
        with self.assertRaisesRegex(CortexAgentError, "non-JSON"):
            drain(response)

    def test_raises_when_the_data_line_is_not_a_json_object(self) -> None:
        response = streaming(sse_response([("response", "[1, 2]")]))
        with self.assertRaisesRegex(CortexAgentError, "JSON object"):
            drain(response)


class TestTruncatedStream(CortexAgentTestCase):
    """A server that closes the chunked body without terminating it."""

    @staticmethod
    def _truncating(events: list[tuple[str | None, object]]) -> httpx.Response:
        """A streaming response whose body raises mid-read, after ``events``."""
        body = sse_response(events).content

        def chunks() -> Generator[bytes, None, None]:
            yield body
            raise httpx.RemoteProtocolError("peer closed connection without sending complete message body")

        transport = httpx.MockTransport(
            lambda _request: httpx.Response(
                200,
                content=chunks(),
                headers={"content-type": "text/event-stream"},
            )
        )
        client = httpx.Client(transport=transport)
        return client.send(client.build_request("GET", "https://x/stream"), stream=True)

    def test_a_drop_after_the_response_event_ends_iteration_normally(self) -> None:
        response = self._truncating(
            [
                ("response.text.delta", {"text": "hi"}),
                ("response", {"role": "assistant", "content": []}),
            ]
        )
        events = drain(response)
        self.assertEqual([e["event"] for e in events], ["response.text.delta", "response"])

    def test_a_drop_after_an_error_event_ends_iteration_normally(self) -> None:
        response = self._truncating([("error", {"code": "399528"})])
        self.assertEqual([e["event"] for e in drain(response)], ["error"])

    def test_a_drop_before_a_terminal_event_raises(self) -> None:
        response = self._truncating([("response.text.delta", {"text": "partial"})])
        with self.assertRaisesRegex(APIConnectionError, "before a terminal"):
            drain(response)


class TestCancellation(CortexAgentTestCase):
    def test_a_set_cancel_event_stops_iteration(self) -> None:
        cancel = threading.Event()
        cancel.set()
        response = streaming(sse_response([("response.text.delta", {"text": "a"})]))
        with self.assertRaises(APIConnectionAbortedError):
            drain(response, cancel=cancel)

    def test_cancelling_mid_stream_stops_at_the_next_event(self) -> None:
        cancel = threading.Event()
        response = streaming(
            sse_response(
                [
                    ("response.text.delta", {"text": "a"}),
                    ("response.text.delta", {"text": "b"}),
                ]
            )
        )
        seen = []
        with self.assertRaises(APIConnectionAbortedError):
            for event in iter_sse(response, cancel=cancel):
                seen.append(event)
                cancel.set()
        self.assertEqual(len(seen), 1)


class AsyncGeneratorCloseTest(AsyncCortexAgentTestCase):
    @parameterized.parameters(False, True)  # type: ignore[misc]
    async def test_early_async_generator_close_closes_http_response(self, run_stream: bool) -> None:
        from snowflake.cortex.agents.streaming.run_stream import AsyncAgentRunStream

        class Body(httpx.AsyncByteStream):
            async def __aiter__(self) -> AsyncIterator[bytes]:
                yield b'data: {"event":"response.text.delta","text":"one"}\n\n'
                yield b'data: {"event":"response.text.delta","text":"two"}\n\n'

        response = httpx.Response(200, stream=Body(), headers={"content-type": "text/event-stream"})
        if run_stream:

            async def open_response() -> httpx.Response:
                return response

            stream = AsyncAgentRunStream(open_response=open_response)
            events = cast(AsyncGenerator[dict[str, Any], None], stream.__aiter__())
        else:
            events = cast(AsyncGenerator[dict[str, Any], None], aiter_sse(response))
        self.assertEqual((await anext(events))["text"], "one")
        self.assertFalse(response.is_closed)
        await events.aclose()
        self.assertTrue(response.is_closed)


if __name__ == "__main__":
    absltest.main()
