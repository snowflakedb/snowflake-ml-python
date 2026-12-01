"""Shared test helpers.

Everything runs against ``httpx.MockTransport`` — no network.
"""

from __future__ import annotations

import asyncio
import json
import unittest
from collections.abc import Callable, Iterable, Sequence
from typing import Any
from unittest import mock

import httpx
from absl.testing import parameterized

from snowflake.cortex.agents.api import (
    AsyncCortexAgentClient as AsyncLowLevelCortexAgentClient,
    CortexAgentClient as LowLevelCortexAgentClient,
)


def json_response(body: Any, status: int = 200, **headers: str) -> httpx.Response:
    """A JSON ``httpx.Response`` with optional extra headers."""
    return httpx.Response(
        status,
        json=body,
        headers={"content-type": "application/json", **headers},
    )


def sse_response(events: Iterable[tuple[str | None, Any]], status: int = 200, **headers: str) -> httpx.Response:
    """Build an SSE response body from ``(event_name, data)`` pairs.

    ``data`` is JSON-encoded unless it is already a string, so a raw sentinel
    such as ``"[DONE]"`` can be emitted verbatim.

    Args:
        events: Pairs of SSE event name and data; a ``None`` name emits a ``data:`` line with no ``event:`` line.
        status: HTTP status code of the response.
        **headers: Extra response headers, added after the ``content-type: text/event-stream`` header.

    Returns:
        A response whose body is the encoded SSE stream.
    """
    chunks: list[str] = []
    for name, data in events:
        payload = data if isinstance(data, str) else json.dumps(data)
        if name is not None:
            chunks.append(f"event: {name}\n")
        chunks.append(f"data: {payload}\n\n")
    return httpx.Response(
        status,
        text="".join(chunks),
        headers={"content-type": "text/event-stream", **headers},
    )


class RecordingTransport(httpx.BaseTransport):
    """Replays a queued list of responses and records every request."""

    def __init__(self, responses: Sequence[httpx.Response] | Callable[..., httpx.Response]) -> None:
        self.requests: list[httpx.Request] = []
        self._responses = responses
        self._index = 0

    @property
    def call_count(self) -> int:
        return len(self.requests)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if callable(self._responses):
            return self._responses(request)
        if self._index < len(self._responses):
            response = self._responses[self._index]
            self._index += 1
            return response
        # Repeat the last queued response for any further attempts.
        return self._responses[-1]


class AsyncRecordingTransport(httpx.AsyncBaseTransport):
    """Async twin of :class:`RecordingTransport`."""

    def __init__(self, responses: Sequence[httpx.Response] | Callable[..., httpx.Response]) -> None:
        self.requests: list[httpx.Request] = []
        self._responses = responses
        self._index = 0

    @property
    def call_count(self) -> int:
        return len(self.requests)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if callable(self._responses):
            return self._responses(request)
        if self._index < len(self._responses):
            response = self._responses[self._index]
            self._index += 1
            return response
        return self._responses[-1]


def make_client(
    responses: Sequence[httpx.Response] | Callable[..., httpx.Response],
    *,
    base_url: str = "https://example.snowflakecomputing.com",
    **kwargs: Any,
) -> tuple[LowLevelCortexAgentClient, RecordingTransport]:
    """A client wired to a ``RecordingTransport``, plus the transport itself."""
    transport = RecordingTransport(responses)
    kwargs.setdefault("auth", "pat-xyz")
    client = LowLevelCortexAgentClient(
        base_url=base_url,
        http_client=httpx.Client(transport=transport),
        **kwargs,
    )
    return client, transport


def make_async_client(
    responses: Sequence[httpx.Response] | Callable[..., httpx.Response],
    *,
    base_url: str = "https://example.snowflakecomputing.com",
    **kwargs: Any,
) -> tuple[AsyncLowLevelCortexAgentClient, AsyncRecordingTransport]:
    """An async client wired to an ``AsyncRecordingTransport``."""
    transport = AsyncRecordingTransport(responses)
    kwargs.setdefault("auth", "pat-xyz")
    client = AsyncLowLevelCortexAgentClient(
        base_url=base_url,
        http_client=httpx.AsyncClient(transport=transport),
        **kwargs,
    )
    return client, transport


class CortexAgentTestCase(parameterized.TestCase):
    """Base class that collapses retry/poll backoff so the suite stays fast.

    Patches the ``time`` and ``asyncio`` modules as the SDK sees them, so both the
    sync retry loop and the async one wake immediately.
    """

    def setUp(self) -> None:
        super().setUp()
        from snowflake.cortex.agents import _base_client
        from snowflake.cortex.agents.views import async_run as async_run_module

        async def _no_sleep(_seconds: float) -> None:
            return None

        for module in (_base_client, async_run_module):
            for patcher in (
                mock.patch.object(module.time, "sleep", lambda _s: None),
                mock.patch.object(module.asyncio, "sleep", _no_sleep),
            ):
                patcher.start()
                self.addCleanup(patcher.stop)


class AsyncCortexAgentTestCase(CortexAgentTestCase, unittest.IsolatedAsyncioTestCase):
    """:class:`CortexAgentTestCase` for tests that are ``async def`` methods."""


def run_async(coro: Any) -> Any:
    """Drive a coroutine to completion from a sync test that owns its own loop."""
    return asyncio.run(coro)


async def alist(aiterable: Any) -> list[Any]:
    """``[x async for x in aiterable]``, as a helper so tests stay one-liners."""
    return [item async for item in aiterable]
