"""``AgentRunStream`` / ``AsyncAgentRunStream`` — one agent run's SSE stream.

Returned by ``client.agent.stream()``, ``client.coding_agent.stream()``,
and ``client.runs.resume()``.

Four ways to consume it, all the same machinery underneath:

**1. Just the text.**::

    for text in stream.text_stream:
        print(text, end="", flush=True)

**2. Just the answer.**::

    answer = stream.final_text()

**3. Callbacks.** Register handlers, then drain::

    stream = client.agent.stream({"messages": [...]})
    stream.on(StreamEvent.TEXT, lambda delta, acc: print(delta, end="", flush=True))
    stream.on(StreamEvent.TOOL_USE, lambda ev: print("tool:", ev["name"]))
    stream.until_done()

**4. Every event.** Callbacks (if any) still fire as each event passes::

    for event in stream:
        ...

The async twin is identical with ``async for`` / ``await``::

    stream = client.agent.stream({"messages": [...]})
    async for text in stream.text_stream:
        print(text, end="", flush=True)

    answer = await stream.final_text()

The HTTP request is issued lazily on the first drain, so building a stream never
blocks.

Unlike the TypeScript SDK — where registering a callback starts a background
drain — nothing is read from the socket until you iterate or call
:meth:`~AgentRunStream.until_done` / :meth:`~AgentRunStream.final_text` /
:meth:`~AgentRunStream.final_message`. Callbacks registered after a drain has
completed never fire; register them first.

A stream can be re-iterated once fully consumed, replaying the newest retained events.
Replay defaults to 1,000 events / 8 MiB of UTF-8 JSON; older events are dropped.
Set either replay limit to zero to disable retention. Live events and accumulated
text still arrive in full, so these limits do not bound total stream memory.
Use it as a context manager (``with`` / ``async with``) to release the connection
when abandoning a stream early.
"""

from __future__ import annotations

import json
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from typing import Any, Final

import httpx

from .._redact import redact_string
from ..constants import EventType
from ..errors import CortexAgentError
from .parser import AgentEvent, _aiter_sse_with_size, _iter_sse_with_size

DEFAULT_MAX_REPLAY_EVENTS: Final = 1000
# UTF-8 SSE data payload bytes; synthetic event iterators use compact JSON.
DEFAULT_MAX_REPLAY_BYTES: Final = 8 * 1024 * 1024

#: ``(delta, accumulated) -> None``
TextCallback = Callable[[str, str], None]
#: ``(event) -> None``
EventCallback = Callable[[AgentEvent], None]
#: ``(error) -> None``
ErrorCallback = Callable[[Exception], None]


class StreamEvent:
    """Callback channel names accepted by ``.on()``."""

    TEXT: Final = "text"
    TEXT_COMPLETE: Final = "text_complete"
    THINKING: Final = "thinking"
    THINKING_COMPLETE: Final = "thinking_complete"
    ANNOTATION: Final = "annotation"
    METADATA: Final = "metadata"
    TOOL_USE: Final = "tool_use"
    TOOL_USE_STATUS: Final = "tool_use_status"
    TOOL_RESULT: Final = "tool_result"
    TOOL_RESULT_STATUS: Final = "tool_result_status"
    ANALYST_DELTA: Final = "analyst_delta"
    SQL_EXPLANATION_DELTA: Final = "sql_explanation_delta"
    SUMMARIZATION: Final = "summarization"
    TABLE: Final = "table"
    CHART: Final = "chart"
    ASSET: Final = "asset"
    STATUS: Final = "status"
    WARNING: Final = "warning"
    SUBAGENT: Final = "subagent"
    GUARDRAILS: Final = "guardrails"
    SUGGESTED_QUERIES: Final = "suggested_queries"
    EXECUTION_TRACE: Final = "execution_trace"
    DEBUG: Final = "debug"
    ERROR: Final = "error"
    END: Final = "end"
    #: Fires for *every* event, before the type-specific channel.
    EVENT: Final = "event"


_CHANNELS: Final[tuple[str, ...]] = tuple(
    v for k, v in vars(StreamEvent).items() if not k.startswith("_") and isinstance(v, str)
)

#: Non-delta event types that map 1:1 onto a callback channel.
_PASSTHROUGH_CHANNELS: Final[dict[str, str]] = {
    EventType.RESPONSE_TEXT: StreamEvent.TEXT_COMPLETE,
    EventType.RESPONSE_THINKING: StreamEvent.THINKING_COMPLETE,
    EventType.RESPONSE_TEXT_ANNOTATION: StreamEvent.ANNOTATION,
    EventType.RESPONSE_TOOL_USE: StreamEvent.TOOL_USE,
    EventType.RESPONSE_TOOL_USE_STATUS: StreamEvent.TOOL_USE_STATUS,
    EventType.RESPONSE_TOOL_RESULT: StreamEvent.TOOL_RESULT,
    EventType.RESPONSE_TOOL_RESULT_STATUS: StreamEvent.TOOL_RESULT_STATUS,
    EventType.RESPONSE_SUMMARIZATION: StreamEvent.SUMMARIZATION,
    EventType.RESPONSE_TABLE: StreamEvent.TABLE,
    EventType.RESPONSE_CHART: StreamEvent.CHART,
    EventType.RESPONSE_ASSET: StreamEvent.ASSET,
    EventType.RESPONSE_STATUS: StreamEvent.STATUS,
    EventType.RESPONSE_WARNING: StreamEvent.WARNING,
    EventType.RESPONSE_SUBAGENT_EVENT: StreamEvent.SUBAGENT,
    EventType.RESPONSE_IO_GUARDRAILS: StreamEvent.GUARDRAILS,
    EventType.RESPONSE_SUGGESTED_QUERIES: StreamEvent.SUGGESTED_QUERIES,
    EventType.EXECUTION_TRACE: StreamEvent.EXECUTION_TRACE,
    EventType.METADATA: StreamEvent.METADATA,
}

#: Delta event type -> (accumulator attribute, callback channel).
_DELTA_CHANNELS: Final[dict[str, tuple[str, str]]] = {
    EventType.RESPONSE_TEXT_DELTA: ("_current_text", StreamEvent.TEXT),
    EventType.RESPONSE_THINKING_DELTA: ("_current_thinking", StreamEvent.THINKING),
    EventType.RESPONSE_TOOL_RESULT_ANALYST_DELTA: (
        "_current_analyst",
        StreamEvent.ANALYST_DELTA,
    ),
    EventType.RESPONSE_TOOL_RESULT_SQL_EXPLANATION_DELTA: (
        "_current_sql_explanation",
        StreamEvent.SQL_EXPLANATION_DELTA,
    ),
    EventType.DEBUG_DELTA: ("_current_debug", StreamEvent.DEBUG),
}


class _BaseRunStream:
    """State, callback registration, and event dispatch. No I/O."""

    def __init__(
        self,
        *,
        max_replay_events: int = DEFAULT_MAX_REPLAY_EVENTS,
        max_replay_bytes: int = DEFAULT_MAX_REPLAY_BYTES,
    ) -> None:
        for limit in (max_replay_events, max_replay_bytes):
            if isinstance(limit, bool) or not isinstance(limit, int) or not 0 <= limit <= 2**53 - 1:
                raise ValueError("Replay limits must be non-negative safe integers")
        self._event_json_bytes: int | None = None
        self._max_replay_events = max_replay_events
        self._max_replay_bytes = max_replay_bytes
        self._event_bytes: list[int] = []
        self._replay_bytes = 0
        self._callbacks: dict[str, list[Any]] = {name: [] for name in _CHANNELS}
        self._current_text = ""
        self._current_thinking = ""
        self._current_analyst = ""
        self._current_sql_explanation = ""
        self._current_debug = ""
        self._events: list[AgentEvent] = []
        self._final_response: AgentEvent | None = None
        self._error: Exception | None = None
        self._response: httpx.Response | None = None
        self._request_id: str | None = None
        self._consumed = False

    # ---- registration --------------------------------------------------------

    def on(
        self,
        event: str,
        callback: TextCallback | EventCallback | ErrorCallback,
    ) -> Any:
        """Register ``callback`` on a :class:`StreamEvent` channel. Chainable.

        Delta channels (``TEXT``, ``THINKING``, ``ANALYST_DELTA``,
        ``SQL_EXPLANATION_DELTA``, ``DEBUG``) call back with
        ``(delta, accumulated)``. ``ERROR`` calls back with the exception. Every
        other channel calls back with the raw event dict.

        Args:
            event: Name of the :class:`StreamEvent` channel to listen on.
            callback: Function invoked for each occurrence on that channel.

        Returns:
            This stream, so registrations can be chained.

        Raises:
            ValueError: ``event`` is not a known channel name.
        """
        try:
            self._callbacks[event].append(callback)
        except KeyError:
            raise ValueError(
                f"Unknown stream event {event!r}. Valid channels: {', '.join(sorted(_CHANNELS))}."
            ) from None
        return self

    # ---- accumulators --------------------------------------------------------

    @property
    def current_text(self) -> str:
        """Assistant text accumulated from ``response.text.delta`` so far."""
        return self._current_text

    @property
    def current_thinking(self) -> str:
        """Thinking text accumulated from ``response.thinking.delta`` so far."""
        return self._current_thinking

    @property
    def current_analyst(self) -> str:
        """Analyst tool-result text accumulated so far."""
        return self._current_analyst

    @property
    def current_sql_explanation(self) -> str:
        """SQL-explanation text accumulated so far."""
        return self._current_sql_explanation

    @property
    def current_debug(self) -> str:
        """Debug text accumulated from ``debug.delta`` so far."""
        return self._current_debug

    @property
    def events(self) -> list[AgentEvent]:
        """Newest retained events in wire order (default 1,000 events / 8 MiB)."""
        return list(self._events)

    def clear_replay(self) -> None:
        """Release replay history; live delivery and accumulated output are preserved."""
        self._events.clear()
        self._event_bytes.clear()
        self._replay_bytes = 0

    def _retain(self, event: AgentEvent) -> None:
        if self._max_replay_events == 0 or self._max_replay_bytes == 0:
            return
        size = self._event_json_bytes
        if size is None:
            size = len(json.dumps(event, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        if size > self._max_replay_bytes:
            # Keep replay as a contiguous suffix after an event that cannot fit.
            self.clear_replay()
            return
        self._events.append(event)
        self._event_bytes.append(size)
        self._replay_bytes += size
        while len(self._events) > self._max_replay_events or self._replay_bytes > self._max_replay_bytes:
            self._events.pop(0)
            self._replay_bytes -= self._event_bytes.pop(0)

    @property
    def error(self) -> Exception | None:
        """The error carried by an ``error`` event, if one arrived."""
        return self._error

    @property
    def response(self) -> httpx.Response | None:
        """The underlying ``httpx.Response``, once the request has been issued."""
        return self._response

    @property
    def request_id(self) -> str | None:
        """Snowflake request ID (``x-snowflake-request-id``) of the underlying call.

        ``None`` until the response headers arrive — that is, until the first
        drain begins. Use it as ``request_id`` in ``client.feedback.send(...)``.

        Returns:
            The request ID, or ``None`` before the response headers have arrived.
        """
        return self._request_id

    # ---- internal ------------------------------------------------------------

    def _note_response(self, response: httpx.Response) -> None:
        self._response = response
        self._request_id = response.headers.get("x-snowflake-request-id")

    def _resolve_final_message(self) -> AgentEvent:
        if self._error is not None:
            raise self._error
        if self._final_response is None:
            raise CortexAgentError("Stream ended without a `response` event")
        return self._final_response

    def _dispatch(self, event: AgentEvent) -> None:
        for cb in self._callbacks[StreamEvent.EVENT]:
            cb(event)

        name = event.get("event")
        if name is None:
            return

        delta_target = _DELTA_CHANNELS.get(name)
        if delta_target is not None:
            attr, channel = delta_target
            # `debug.delta` uses `content` in some builds and `text` in others.
            delta = event.get("text") or event.get("content") or ""
            if delta:
                accumulated = getattr(self, attr) + delta
                setattr(self, attr, accumulated)
                for cb in self._callbacks[channel]:
                    cb(delta, accumulated)
            return

        passthrough_channel = _PASSTHROUGH_CHANNELS.get(name)
        if passthrough_channel is not None:
            for cb in self._callbacks[passthrough_channel]:
                cb(event)
            return

        if name == EventType.RESPONSE:
            self._final_response = event
            for cb in self._callbacks[StreamEvent.END]:
                cb(event)
            return

        if name == EventType.ERROR:
            self._error = CortexAgentError(
                redact_string(event["message"] if isinstance(event.get("message"), str) else "Agent error"),
                body=event,
            )
            for cb in self._callbacks[StreamEvent.ERROR]:
                cb(self._error)


class AgentRunStream(_BaseRunStream):
    """Synchronous run stream.

    Args:
        open_response: Zero-arg callable that issues the HTTP request and returns
            an un-consumed streaming ``httpx.Response``. Called at most once, on
            first drain. Mutually exclusive with ``events``.
        events: An already-open event iterator to wrap.
        response: The response backing ``events``, used for ``request_id`` and
            for :meth:`close`.
        cancel: Cooperative cancellation shared with the caller. A private event
            is created when omitted, so :meth:`abort` always works.
    """

    def __init__(
        self,
        open_response: Callable[[], httpx.Response] | None = None,
        *,
        events: Iterator[AgentEvent] | None = None,
        response: httpx.Response | None = None,
        cancel: threading.Event | None = None,
        max_replay_events: int = DEFAULT_MAX_REPLAY_EVENTS,
        max_replay_bytes: int = DEFAULT_MAX_REPLAY_BYTES,
    ) -> None:
        if (open_response is None) == (events is None):
            raise ValueError("Pass exactly one of `open_response` or `events`.")
        super().__init__(max_replay_events=max_replay_events, max_replay_bytes=max_replay_bytes)
        self._open_response = open_response
        self._event_iter = events
        self._cancel = cancel or threading.Event()
        if response is not None:
            self._note_response(response)

    # ---- draining ------------------------------------------------------------

    def __iter__(self) -> Iterator[AgentEvent]:
        """Yield events, dispatching registered callbacks as they pass.

        Once fully consumed, re-iterating replays the buffered events without
        re-dispatching callbacks or re-issuing the request.

        Yields:
            Each event in wire order.
        """
        if self._consumed:
            yield from list(self._events)
            return
        self._consumed = True
        events = self._open_event_iter()
        try:
            for event in events:
                self._dispatch(event)
                self._retain(event)
                yield event
        finally:
            if self._response is not None:
                self._response.close()

    def _open_event_iter(self) -> Iterator[AgentEvent]:
        if self._event_iter is not None:
            return self._event_iter
        assert self._open_response is not None  # guaranteed by __init__
        response = self._open_response()
        self._note_response(response)

        def events() -> Iterator[AgentEvent]:
            source = _iter_sse_with_size(response, cancel=self._cancel)
            try:
                for event, byte_length in source:
                    self._event_json_bytes = byte_length
                    yield event
            finally:
                source.close()

        return events()

    @property
    def text_stream(self) -> Iterator[str]:
        """Iterate just the assistant's text deltas.

        The shortest way to print an answer as it arrives::

            for text in stream.text_stream:
                print(text, end="", flush=True)

        Yields:
            Each non-empty text delta, in arrival order.
        """
        for event in self:
            if event.get("event") == EventType.RESPONSE_TEXT_DELTA:
                text = event.get("text")
                if text:
                    yield text

    @property
    def thinking_stream(self) -> Iterator[str]:
        """Iterate just the thinking deltas."""
        for event in self:
            if event.get("event") == EventType.RESPONSE_THINKING_DELTA:
                text = event.get("text")
                if text:
                    yield text

    def until_done(self) -> None:
        """Drain the stream to completion, dispatching callbacks. Idempotent."""
        for _ in self:
            pass

    #: Shorter alias for :meth:`until_done`.
    done = until_done

    def final_text(self) -> str:
        """Drain the stream and return the accumulated assistant text."""
        self.until_done()
        return self._current_text

    #: Alias matching the reference SDKs' naming.
    get_final_text = final_text

    def final_message(self) -> AgentEvent:
        """Drain the stream and return the terminal ``response`` event.

        Raises :class:`~snowflake.cortex.agents.errors.CortexAgentError` if the run
        reported an ``error`` event, or the stream ended without a ``response`` event.

        Returns:
            The terminal ``response`` event.
        """
        self.until_done()
        return self._resolve_final_message()

    get_final_message = final_message

    # ---- lifecycle -----------------------------------------------------------

    def abort(self) -> None:
        """Request cancellation. In-flight iteration stops at the next event."""
        self._cancel.set()

    def close(self) -> None:
        """Release the underlying HTTP connection without draining it."""
        self._cancel.set()
        if self._response is not None:
            self._response.close()

    def __enter__(self) -> AgentRunStream:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class AsyncAgentRunStream(_BaseRunStream):
    """Asynchronous run stream.

    Same surface as :class:`AgentRunStream`, with ``async for`` and ``await``.
    Cancellation is native task cancellation, so there is no ``abort()``: cancel
    the task, or ``break`` out of the iteration and let ``aclose()`` run.
    """

    def __init__(
        self,
        open_response: Callable[[], Awaitable[httpx.Response]] | None = None,
        *,
        events: AsyncIterator[AgentEvent] | None = None,
        response: httpx.Response | None = None,
        max_replay_events: int = DEFAULT_MAX_REPLAY_EVENTS,
        max_replay_bytes: int = DEFAULT_MAX_REPLAY_BYTES,
    ) -> None:
        if (open_response is None) == (events is None):
            raise ValueError("Pass exactly one of `open_response` or `events`.")
        super().__init__(max_replay_events=max_replay_events, max_replay_bytes=max_replay_bytes)
        self._open_response = open_response
        self._event_iter = events
        if response is not None:
            self._note_response(response)

    # ---- draining ------------------------------------------------------------

    async def __aiter__(self) -> AsyncIterator[AgentEvent]:
        """Yield events, dispatching registered callbacks as they pass."""
        if self._consumed:
            for event in list(self._events):
                yield event
            return
        self._consumed = True
        events = await self._open_event_iter()
        try:
            async for event in events:
                self._dispatch(event)
                self._retain(event)
                yield event
        finally:
            if self._response is not None:
                await self._response.aclose()

    async def _open_event_iter(self) -> AsyncIterator[AgentEvent]:
        if self._event_iter is not None:
            return self._event_iter
        assert self._open_response is not None  # guaranteed by __init__
        response = await self._open_response()
        self._note_response(response)

        async def events() -> AsyncIterator[AgentEvent]:
            source = _aiter_sse_with_size(response)
            try:
                async for event, byte_length in source:
                    self._event_json_bytes = byte_length
                    yield event
            finally:
                await source.aclose()

        return events()

    @property
    async def text_stream(self) -> AsyncIterator[str]:
        """Iterate just the assistant's text deltas.

        ``async for text in stream.text_stream:``

        Yields:
            Each non-empty text delta, in arrival order.
        """
        async for event in self:
            if event.get("event") == EventType.RESPONSE_TEXT_DELTA:
                text = event.get("text")
                if text:
                    yield text

    @property
    async def thinking_stream(self) -> AsyncIterator[str]:
        """Iterate just the thinking deltas."""
        async for event in self:
            if event.get("event") == EventType.RESPONSE_THINKING_DELTA:
                text = event.get("text")
                if text:
                    yield text

    async def until_done(self) -> None:
        """Drain the stream to completion, dispatching callbacks. Idempotent."""
        async for _ in self:
            pass

    done = until_done

    async def final_text(self) -> str:
        """Drain the stream and return the accumulated assistant text."""
        await self.until_done()
        return self._current_text

    get_final_text = final_text

    async def final_message(self) -> AgentEvent:
        """Drain the stream and return the terminal ``response`` event."""
        await self.until_done()
        return self._resolve_final_message()

    get_final_message = final_message

    # ---- lifecycle -----------------------------------------------------------

    async def close(self) -> None:
        """Release the underlying HTTP connection without draining it."""
        if self._response is not None:
            await self._response.aclose()

    async def __aenter__(self) -> AsyncAgentRunStream:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()


__all__ = [
    "AgentRunStream",
    "AsyncAgentRunStream",
    "ErrorCallback",
    "EventCallback",
    "StreamEvent",
    "TextCallback",
]
