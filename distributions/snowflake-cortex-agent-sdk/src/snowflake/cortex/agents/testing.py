"""Helpers for unit-testing application code that calls the Cortex Agent SDK.

These are not a mock of Snowflake. They script the HTTP responses a route would
see, and they build a run stream from events you already have.

    from snowflake.cortex.agents.testing import create_test_client, fake_run_stream, sse_response

``create_test_client`` returns the direct REST client (``agent``, ``runs``,
``threads``). ``create_test_app_client`` returns the conversation client.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import httpx

from .api import AgentRunStream, CortexAgentClient
from .public_client import CortexAgentClient as AppClient

JsonHandler = Callable[[httpx.Request], httpx.Response]


def encode_sse(events: Iterable[Mapping[str, Any]]) -> str:
    """Encode events as an SSE body. Each mapping is the ``event:`` name and the JSON ``data:``."""
    chunks: list[str] = []
    for event in events:
        name = event.get("event")
        if not isinstance(name, str) or not name:
            raise ValueError("Each scripted event needs a string 'event' field.")
        chunks.append(f"event: {name}\ndata: {json.dumps(dict(event))}\n\n")
    return "".join(chunks)


def sse_response(
    events: Iterable[Mapping[str, Any]],
    *,
    status: int = 200,
    headers: Mapping[str, str] | None = None,
) -> httpx.Response:
    """An SSE ``httpx.Response`` built from scripted events."""
    return httpx.Response(
        status,
        headers={"content-type": "text/event-stream", **dict(headers or {})},
        text=encode_sse(events),
    )


def json_response(
    body: Any,
    *,
    status: int = 200,
    headers: Mapping[str, str] | None = None,
) -> httpx.Response:
    """A JSON ``httpx.Response``."""
    return httpx.Response(
        status,
        json=body,
        headers={"content-type": "application/json", **dict(headers or {})},
    )


def fake_run_stream(events: Iterable[Mapping[str, Any]]) -> AgentRunStream:
    """An ``AgentRunStream`` that yields ``events`` without opening a socket."""
    return AgentRunStream(events=iter(dict(event) for event in events))


def _client_kwargs(handler: JsonHandler, kwargs: dict[str, Any]) -> dict[str, Any]:
    http = httpx.Client(transport=httpx.MockTransport(handler))
    return {
        "base_url": "https://example.snowflakecomputing.com",
        "auth": "test-token",
        "max_retries": 0,
        **kwargs,
        "http_client": http,
    }


def create_test_client(handler: JsonHandler, **kwargs: Any) -> CortexAgentClient:
    """Direct REST client whose transport calls ``handler`` for every request."""
    return CortexAgentClient(**_client_kwargs(handler, kwargs))


def create_test_app_client(handler: JsonHandler, **kwargs: Any) -> AppClient:
    """Conversation client whose transport calls ``handler`` for every request."""
    return AppClient(**_client_kwargs(handler, kwargs))


__all__ = [
    "create_test_app_client",
    "create_test_client",
    "encode_sse",
    "fake_run_stream",
    "json_response",
    "sse_response",
]
