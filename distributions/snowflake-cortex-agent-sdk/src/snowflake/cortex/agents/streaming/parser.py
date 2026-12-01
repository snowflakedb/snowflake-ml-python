"""SSE parser: turns an httpx streaming response into an iterator of events.

**Wire-format note (spec vs reality)**: the OpenAPI spec models each variant of
``ServerSentEvent`` as ``{event, data: {...}}``, but the server sends events
*flat* — all payload fields sit alongside ``event`` at the top level, because
the payload JSON is passed through as the SSE ``data:`` line verbatim without
re-wrapping. So read ``event["metadata"]``, not ``event["data"]["metadata"]``.

    for event in client.agent.run({"messages": [...]}):
        if event["event"] == EventType.RESPONSE_TEXT_DELTA:
            print(event.get("text", ""), end="", flush=True)
        elif event["event"] == EventType.METADATA:
            print(event["metadata"]["run_id"])

Events are returned as plain dicts. For typed narrowing, parse an event with
the matching Pydantic model from :mod:`snowflake.cortex.agents.models` — see
``event_model_for``.
"""

from __future__ import annotations

import json
import threading
from collections.abc import AsyncGenerator, AsyncIterator, Generator, Iterator
from typing import Any

import httpx
from httpx_sse import EventSource

from .._redact import redacted_excerpt
from ..constants import EventType
from ..errors import (
    APIConnectionAbortedError,
    APIConnectionError,
    APITimeoutError,
    CortexAgentError,
    create_api_error,
)

AgentEvent = dict[str, Any]
"""Flat SSE event payload. Discriminator is ``event["event"]``."""

#: Events after which the run has nothing more to say, so an abrupt socket close
#: is not data loss.
_TERMINAL_EVENTS = frozenset({EventType.RESPONSE, EventType.ERROR})


def iter_sse(
    response: httpx.Response,
    *,
    cancel: threading.Event | None = None,
) -> Iterator[AgentEvent]:
    """Iterate SSE events, closing the response on exhaustion or cancellation."""
    events = _iter_sse_with_size(response, cancel=cancel)
    try:
        for event, _ in events:
            yield event
    finally:
        events.close()


def _iter_sse_with_size(
    response: httpx.Response,
    *,
    cancel: threading.Event | None = None,
) -> Generator[tuple[AgentEvent, int], None, None]:
    """Iterate parsed events from an SSE ``httpx.Response``.

    Args:
        response: An un-consumed streaming response, as returned by
            :meth:`CortexAgentClient.stream <snowflake.cortex.agents.CortexAgentClient.stream>`.
        cancel: Optional cooperative cancellation. Checked at each event
            boundary; when set, iteration stops by raising
            :class:`~snowflake.cortex.agents.errors.APIConnectionAbortedError`.

    The response is closed on exhaustion, on error, and when the consumer
    abandons the iterator.

    A ``data:`` line that is not valid JSON raises
    :class:`~snowflake.cortex.agents.errors.CortexAgentError`.

    Yields:
        Each parsed event paired with its size in bytes.

    Raises:
        APIConnectionAbortedError: ``cancel`` was set at an event boundary.
        _status_error: The response is a non-2xx, raised as ``CortexAgentAPIError``. The concrete subclass
            matches the status, exactly as a non-streaming call would raise it,
            so ``except NotFoundError`` catches a failed streaming run too.
        APITimeoutError: no chunk arrived within ``stream_read_timeout``.
        APIConnectionError: the connection dropped before the run reached a
            terminal event. A drop *after* the terminal ``response`` or ``error``
            event ends iteration normally instead — the payload was already
            complete and the server just did not close the chunked body politely,
            which happens routinely on long agent runs.
    """
    if response.status_code >= 400:
        raw = response.read()
        response.close()
        raise _status_error(response, raw)

    saw_terminal_event = False
    try:
        source = EventSource(response)
        for sse in source.iter_sse():
            if cancel is not None and cancel.is_set():
                raise APIConnectionAbortedError("SSE stream cancelled by caller.")
            parsed, byte_length = _parse_message_with_size(sse.event, sse.data)
            if parsed is not None:
                if parsed.get("event") in _TERMINAL_EVENTS:
                    saw_terminal_event = True
                yield parsed, byte_length
    except httpx.ReadTimeout as exc:
        raise APITimeoutError("Stream read timed out: no data received within stream_read_timeout.") from exc
    except httpx.RemoteProtocolError as exc:
        # The server closed the connection without terminating the chunked body.
        # Harmless once the run has emitted its terminal event — the payload is
        # complete and there is nothing left to read. Before that, it means the
        # response was truncated, and silently returning would look like a short
        # answer rather than a failure.
        if not saw_terminal_event:
            raise APIConnectionError(f"SSE stream ended before a terminal `response` or `error` event: {exc}") from exc
    finally:
        response.close()


async def aiter_sse(response: httpx.Response) -> AsyncIterator[AgentEvent]:
    """Async SSE events, closing the response on exhaustion or cancellation."""
    events = _aiter_sse_with_size(response)
    try:
        async for event, _ in events:
            yield event
    finally:
        await events.aclose()


async def _aiter_sse_with_size(
    response: httpx.Response,
) -> AsyncGenerator[tuple[AgentEvent, int], None]:
    """Async twin of :func:`iter_sse`.

    Cancellation is native task cancellation, so there is no ``cancel`` argument:
    cancelling the awaiting task raises ``asyncio.CancelledError`` out of the
    iteration and the ``finally`` closes the response.

    Same truncation handling as the sync version — a drop after the terminal
    event ends iteration, a drop before one raises
    :class:`~snowflake.cortex.agents.errors.APIConnectionError`.

    Args:
        response: An un-consumed streaming response, as returned by
            :meth:`AsyncCortexAgentClient.stream <snowflake.cortex.agents.AsyncCortexAgentClient.stream>`.

    Yields:
        Each parsed event paired with its size in bytes.

    Raises:
        _status_error: The response is a non-2xx, raised as the ``CortexAgentAPIError`` subclass that matches the
            status.
        APITimeoutError: no chunk arrived within ``stream_read_timeout``.
        APIConnectionError: the connection dropped before the run reached a terminal event.
    """
    if response.status_code >= 400:
        raw = await response.aread()
        await response.aclose()
        raise _status_error(response, raw)

    saw_terminal_event = False
    try:
        source = EventSource(response)
        async for sse in source.aiter_sse():
            parsed, byte_length = _parse_message_with_size(sse.event, sse.data)
            if parsed is not None:
                if parsed.get("event") in _TERMINAL_EVENTS:
                    saw_terminal_event = True
                yield parsed, byte_length
    except httpx.ReadTimeout as exc:
        raise APITimeoutError("Stream read timed out: no data received within stream_read_timeout.") from exc
    except httpx.RemoteProtocolError as exc:
        if not saw_terminal_event:
            raise APIConnectionError(f"SSE stream ended before a terminal `response` or `error` event: {exc}") from exc
    finally:
        await response.aclose()


def _status_error(response: httpx.Response, raw: bytes) -> CortexAgentError:
    """Build the same typed error a non-streaming call would raise.

    An SSE endpoint can fail before the stream starts, and when it does the
    failure is an ordinary HTTP error. Raising the bare base class here would
    mean ``except NotFoundError`` catches a failed ``threads.describe`` but
    silently misses the identical failure on ``agent.stream`` — so the body is
    JSON-decoded (when it is JSON) and handed to the same factory the
    non-streaming path uses.

    Args:
        response: The failed HTTP response, used for its status code and request id header.
        raw: The fully read response body.

    Returns:
        The typed API error matching the response status, for the caller to raise.
    """
    text = raw.decode("utf-8", errors="replace")
    try:
        body: Any = json.loads(text)
    except json.JSONDecodeError:
        body = text
    return create_api_error(
        response.status_code,
        response.headers.get("x-snowflake-request-id"),
        body,
    )


def _parse_message(event_name: str | None, data: str) -> AgentEvent | None:
    return _parse_message_with_size(event_name, data)[0]


def _parse_message_with_size(event_name: str | None, data: str) -> tuple[AgentEvent | None, int]:
    """Count the JSON data and any header-derived discriminator retained in it."""
    # OpenAI-style terminator — not an event.
    if not data or data == "[DONE]":
        return None, 0
    try:
        parsed = json.loads(data)
    except json.JSONDecodeError as exc:
        raise CortexAgentError(f"Received non-JSON SSE message: {redacted_excerpt(data)}", body=data) from exc
    if not isinstance(parsed, dict):
        raise CortexAgentError(f"Expected a JSON object in SSE data, got {type(parsed).__name__}")
    # Some emitters set only the SSE `event:` line; patch the discriminator in
    # so consumers can always switch on `event["event"]`.
    byte_length = len(data.encode("utf-8"))
    if event_name and "event" not in parsed:
        parsed["event"] = event_name
        byte_length += len(event_name.encode("utf-8"))
    return parsed, byte_length


__all__ = ["AgentEvent", "aiter_sse", "iter_sse"]
