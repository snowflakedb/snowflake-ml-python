"""Typed view over an assistant response.

Adds ``role``, ``metadata``, ``events``, and a ``raw`` escape hatch on top of
the shared :class:`~snowflake.cortex.agents.views.content_view.MessageContentView`.

A view comes from one of three places:

1. A non-streaming HTTP response body (``agent.run({... "stream": False})``) —
   no events were observed, so :attr:`events` is ``None``.
2. A streaming run drained end to end
   (:meth:`AgentResponseView.from_stream`) — :attr:`events` holds the newest
   retained event dicts. The complete terminal response supplies the final
   content.
3. A persisted thread message (:meth:`AgentResponseView.from_thread_message`) —
   the server-committed reply from a background run whose live stream was
   unavailable. :attr:`events` is ``None`` because no stream was observed.

    response = client.agent.run(
        {"messages": messages, "stream": False},
    )
    print(response.text)                       # aggregated text
    for tool_use in response.tool_uses: ...    # tool_use content items
    response.events                            # None here

    stream = client.agent.stream({"messages": messages})
    view = AgentResponseView.from_stream(stream)
    view.events                                # list[AgentEvent]
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..api_response import APIResponse, ResponseCarrier
from ..constants import EventType
from ..errors import CortexAgentError
from .content_view import ContentItem, MessageContentView

if TYPE_CHECKING:
    from ..streaming.parser import AgentEvent
    from ..streaming.run_stream import AgentRunStream, AsyncAgentRunStream
    from .thread_message import ThreadMessageView


class AgentResponseView(MessageContentView):
    """View over an ``AgentResponse`` body."""

    def __init__(
        self,
        response_body: dict[str, Any],
        *,
        events: list[AgentEvent] | None = None,
        response: Any = None,
        request_id: str | None = None,
        status: str | None = None,
        message_id: int | None = None,
    ) -> None:
        self._carrier = ResponseCarrier(
            response_body,
            response=response,
            request_id=request_id,
        )
        self._events = events
        self._status = status
        self._stream_message_id = message_id

    @property
    def response_body(self) -> dict[str, Any]:
        return self._carrier.response_body

    @property
    def raw(self) -> dict[str, Any]:
        """Backward-compatible alias for :attr:`response_body`."""
        return self.response_body

    @property
    def response(self) -> Any:
        return self._carrier.response

    @property
    def role(self) -> str:
        """Always ``"assistant"`` for a response."""
        return self.response_body.get("role") or "assistant"

    @property
    def content(self) -> list[ContentItem]:
        return self.response_body.get("content") or []

    @property
    def metadata(self) -> dict[str, Any]:
        """``ResponseMetadata`` — message ids, run id, token usage, and so on."""
        return self.response_body.get("metadata") or {}

    @property
    def usage(self) -> dict[str, Any] | None:
        """Token usage reported for this response, when available."""
        value = self.metadata.get("usage")
        return value if isinstance(value, dict) else None

    @property
    def events(self) -> list[AgentEvent] | None:
        """Newest retained events from the underlying stream, in wire order.

        Populated only when this view came from :meth:`from_stream`. ``None``
        for views built from a non-streaming response body or from a persisted
        thread message.

        Returns:
            The retained events, or ``None`` when no stream was observed.
        """
        return self._events

    @property
    def status(self) -> str | None:
        """How the run ended, as reported by the server.

        ``"completed"``, ``"cancelled"``, ``"timed_out"``, or (for persisted
        thread messages) ``"error"``. Taken from the terminal ``response``
        event's ``status`` for streamed views and from the persisted message's
        ``status`` for views built from a thread message. ``None`` when the
        server did not report one, including non-streaming responses and
        servers that predate the field.

        Returns:
            The run status, or ``None`` when the server did not report one.
        """
        return self._status

    @property
    def request_id(self) -> str | None:
        """Snowflake request ID of the run that produced this response.

        Present when constructed from a stream; may be ``None`` for views built
        from persisted thread messages.

        Returns:
            The request ID, or ``None`` when it is unavailable.
        """
        return self._carrier.request_id

    @classmethod
    def from_api_response(cls, response: APIResponse) -> AgentResponseView:
        """Build a view from a completed non-streaming request."""
        if not isinstance(response.response_body, dict):
            raise CortexAgentError(
                f"Expected a JSON object from agent:run, got {type(response.response_body).__name__}"
            )
        return cls(
            response.response_body,
            response=response.response,
            request_id=response.request_id,
        )

    @property
    def message_id(self) -> int | None:
        """Assistant message id, when the server reported one.

        Pass it as ``parent_message_id`` on the next turn to continue the
        thread. The run response carries this as ``assistant_message_id``;
        thread fallbacks and metadata events use ``message_id``.

        Returns:
            The assistant message id, or ``None`` when the server did not report one.
        """
        for key in ("assistant_message_id", "message_id"):
            parsed = _optional_int(self.metadata.get(key))
            if parsed is not None:
                return parsed
        if self._stream_message_id is not None:
            return self._stream_message_id
        for event in self.events or []:
            if event.get("event") != EventType.METADATA:
                continue
            metadata = event.get("metadata")
            if not isinstance(metadata, dict) or metadata.get("role") != "assistant":
                continue
            parsed = _optional_int(metadata.get("message_id"))
            if parsed is not None:
                return parsed
        return None

    @property
    def run_id(self) -> str | None:
        """Run id, when the server reported one."""
        value = self.metadata.get("run_id")
        return value if isinstance(value, str) else None

    @classmethod
    def from_stream(cls, stream: AgentRunStream) -> AgentResponseView:
        """Drain ``stream`` and materialize a view from the accumulated events.

        The terminal ``response`` event's content becomes the view's
        :attr:`content`; the newest retained events are exposed via :attr:`events` for
        callers that need the raw wire trace.

        Uses the callback API, so other listeners already attached to the same
        stream still fire (for example the metadata listener
        :class:`~snowflake.cortex.agents.conversation.Conversation` installs).

        Args:
            stream: Run stream to consume until it finishes.

        Returns:
            A view built from the stream's terminal ``response`` event and its retained events.

        Raises:
            CortexAgentError: the stream ended without a ``response`` event, or
                the run reported an ``error`` event.
            error: The exception recorded on the stream while it was consumed, re-raised unchanged.
        """
        from ..streaming.run_stream import StreamEvent

        final: AgentEvent | None = None
        message_id: int | None = None

        def observe(event: AgentEvent) -> None:
            nonlocal final, message_id
            if event.get("event") == EventType.METADATA and message_id is None:
                metadata = event.get("metadata")
                if isinstance(metadata, dict) and metadata.get("role") == "assistant":
                    message_id = _optional_int(metadata.get("message_id"))
            if event.get("event") == EventType.RESPONSE:
                final = event

        stream.on(StreamEvent.EVENT, observe)
        stream.done()
        if stream.error is not None:
            raise stream.error
        if not final:
            raise CortexAgentError("AgentResponseView.from_stream: stream ended without a `response` event")
        return cls(
            _raw_from(final),
            events=stream.events,
            message_id=message_id,
            response=stream.response,
            request_id=stream.request_id,
            status=_status_from(final),
        )

    @classmethod
    async def from_async_stream(cls, stream: AsyncAgentRunStream) -> AgentResponseView:
        """Async twin of :meth:`from_stream`."""
        from ..streaming.run_stream import StreamEvent

        final: AgentEvent | None = None
        message_id: int | None = None

        def observe(event: AgentEvent) -> None:
            nonlocal final, message_id
            if event.get("event") == EventType.METADATA and message_id is None:
                metadata = event.get("metadata")
                if isinstance(metadata, dict) and metadata.get("role") == "assistant":
                    message_id = _optional_int(metadata.get("message_id"))
            if event.get("event") == EventType.RESPONSE:
                final = event

        stream.on(StreamEvent.EVENT, observe)
        await stream.until_done()
        if stream.error is not None:
            raise stream.error
        if not final:
            raise CortexAgentError("AgentResponseView.from_async_stream: stream ended without a `response` event")
        return cls(
            _raw_from(final),
            events=stream.events,
            message_id=message_id,
            response=stream.response,
            request_id=stream.request_id,
            status=_status_from(final),
        )

    @classmethod
    def from_thread_message(cls, message: ThreadMessageView) -> AgentResponseView:
        """Build a view from a persisted :class:`ThreadMessageView`.

        Used when the live run stream was unavailable (error 399528) but the
        assistant's reply was committed to the thread. :attr:`events` is
        ``None`` since no stream was observed, and :attr:`metadata` is the
        minimal shape recoverable from the thread record.

        Args:
            message: Persisted assistant message to convert.

        Returns:
            A view whose content, request id and status come from the thread message.
        """
        metadata: dict[str, Any] = {"message_id": message.message_id}
        if message.request_id is not None:
            metadata["request_id"] = message.request_id
        raw = {
            "role": "assistant",
            "content": message.content,
            "metadata": metadata,
        }
        return cls(raw, request_id=message.request_id, status=message.status)


def _optional_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _raw_from(final_event: AgentEvent) -> dict[str, Any]:
    """The ``AgentResponse`` body implied by a terminal ``response`` event."""
    return {
        "role": "assistant",
        "content": final_event.get("content") or [],
        "metadata": final_event.get("metadata") or {},
    }


def _status_from(final_event: AgentEvent) -> str | None:
    """The run's terminal status from a ``response`` event, when reported."""
    status = final_event.get("status")
    return status if isinstance(status, str) else None


__all__ = ["AgentResponseView"]
