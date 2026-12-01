"""``client.runs`` — operations on an **existing** agent run, keyed by ``run_id``.

A ``run_id`` is produced by any ``agent.run`` / ``agent.stream`` call and shows up
in the ``metadata`` event. You mostly reach for this resource when a run was
started with ``background=True`` (which returns immediately with a handle carrying
the id) — but the same endpoints work on runs still in flight from a normal
streaming call, for example to cancel one server-side.

Endpoints (from ``cortex-agent-runs.yaml``)::

    GET  /api/v2/cortex/agent/runs/{run_id}         stream / replay events
    POST /api/v2/cortex/agent/runs/{run_id}/cancel  cancel; partial output is saved
    POST /api/v2/cortex/agent/runs/{run_id}/steer  queue a user message
    DELETE /api/v2/cortex/agent/runs/{run_id}/steer/{steer_id} recall a pending message

Methods:

``stream``
    Raw event iterator — drive it with a ``for`` (or ``async for``) loop.
``resume``
    The same endpoint wrapped in an ``AgentRunStream``, for callbacks and
    ``text_stream``.
``cancel``
    Cancels the run. The response's ``metadata.assistant_message_id`` can be used
    as ``parent_message_id`` for follow-up turns.
``steer`` / ``recall``
    Queue or recall a user message on an active run.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator, Mapping
from typing import Any

from .._path import encode_path_segment
from .._request_options import RequestOptionsLike, normalize_options, with_sdk_operation
from .._resource import _AsyncResource, _SyncResource
from .._types import given_or
from ..api_response import APIResponse, CancelRunResponse
from ..streaming.parser import AgentEvent, aiter_sse, iter_sse
from ..streaming.run_stream import (
    DEFAULT_MAX_REPLAY_BYTES,
    DEFAULT_MAX_REPLAY_EVENTS,
    AgentRunStream,
    AsyncAgentRunStream,
)

#: The cancel endpoint answers 409 when the run is already completed/cancelled.
_CANCEL_ACCEPTED = frozenset({409})


def _as_cancel_result(result: Any) -> Any:
    if isinstance(result, APIResponse):
        return CancelRunResponse(result.response, result.response_body, retries_taken=result.retries_taken)
    return result


class RunsResource(_SyncResource):
    """Stream, resume, or cancel a run that already exists."""

    def stream(
        self,
        run_id: str,
        *,
        starting_after: int | None = None,
        options: RequestOptionsLike = None,
    ) -> Iterator[AgentEvent]:
        """GET ``/api/v2/cortex/agent/runs/{run_id}`` — resume streaming.

        Yields events past ``starting_after`` (a sequence number, exclusive). Omit
        it to replay the full run output.

        Args:
            run_id: Id of the run to attach to, as reported in the ``metadata`` event.
            starting_after: Sequence number of the last event already seen; only later events are returned.
            options: Per-request overrides such as timeout, retries, or a cancellation handle.

        Returns:
            An iterator of server-sent events from the run.
        """
        opts = normalize_options(with_sdk_operation(options, "runs.stream"))
        response = self._client.stream(
            "GET",
            _run_path(run_id),
            params={"starting_after": starting_after},
            options=opts,
        )
        return iter_sse(response, cancel=given_or(opts.cancel, None))

    def resume(
        self,
        run_id: str,
        *,
        starting_after: int | None = None,
        options: RequestOptionsLike = None,
    ) -> AgentRunStream:
        """Same endpoint as :meth:`stream`, wrapped for callbacks and ``text_stream``.

        The request is issued on first drain, so this does not block.

        Args:
            run_id: Id of the run to attach to, as reported in the ``metadata`` event.
            starting_after: Sequence number of the last event already seen; only later events are replayed.
            options: Per-request overrides such as timeout, retries, a cancellation handle, or replay buffer limits.

        Returns:
            A lazily opened stream over the run's events.
        """
        opts = normalize_options(with_sdk_operation(options, "runs.resume"))
        return AgentRunStream(
            lambda: self._client.stream(
                "GET",
                _run_path(run_id),
                params={"starting_after": starting_after},
                options=opts,
            ),
            cancel=given_or(opts.cancel, None),
            max_replay_events=given_or(opts.max_replay_events, DEFAULT_MAX_REPLAY_EVENTS),
            max_replay_bytes=given_or(opts.max_replay_bytes, DEFAULT_MAX_REPLAY_BYTES),
        )

    def cancel(self, run_id: str, *, options: RequestOptionsLike = None) -> Any:
        """POST ``/api/v2/cortex/agent/runs/{run_id}/cancel`` — cancel a run.

        Whatever the assistant produced before cancellation is saved to the
        thread, and ``metadata.assistant_message_id`` in the response can be used
        as ``parent_message_id`` for the next turn.

        HTTP 409 means the run already completed or was cancelled; it is a
        successful no-op, not an error. The plain call then returns the conflict
        body; use ``with_raw_response.cancel`` for a
        :class:`~snowflake.cortex.agents.api_response.CancelRunResponse` whose
        ``already_terminal`` tells the two apart (real status preserved). Caller
        cancellation still raises, and other statuses still raise.

        Args:
            run_id: Id of the run to cancel.
            options: Per-request overrides such as timeout, retries, or a cancellation handle.

        Returns:
            The cancel response body, or the 409 conflict body when the run was already terminal. Under
            ``with_raw_response`` this is a ``CancelRunResponse``.
        """
        result = self._request(
            "POST",
            _run_path(run_id) + "/cancel",
            options=with_sdk_operation(options, "runs.cancel"),
            accepted_statuses=_CANCEL_ACCEPTED,
        )
        return _as_cancel_result(result)

    def steer(
        self,
        run_id: str,
        client_message_id: str,
        content: list[Any],
        *,
        options: RequestOptionsLike = None,
    ) -> Any:
        """POST a user message to an active Coding Agent run.

        .. warning::
           **Experimental.** Requires the account-level
           ``CORTEX_AGENT_ENABLE_STEERING_API`` gate.

        Args:
            run_id: Id of the active run to steer.
            client_message_id: Caller-chosen id for this message; pass it to ``recall`` to withdraw it while pending.
            content: Content blocks making up the user message.
            options: Per-request overrides such as timeout, retries, or a cancellation handle.

        Returns:
            The server's response to the steering request.
        """
        return self._request(
            "POST",
            _run_path(run_id) + "/steer",
            json_body={"client_message_id": client_message_id, "content": content},
            options=options,
        )

    def recall(
        self,
        run_id: str,
        client_message_id: str,
        *,
        options: RequestOptionsLike = None,
    ) -> Any:
        """DELETE one pending steering message from an active Coding Agent run.

        .. warning::
           **Experimental.** Requires the account-level
           ``CORTEX_AGENT_ENABLE_STEERING_API`` gate.

        Args:
            run_id: Id of the active run the message was sent to.
            client_message_id: The ``client_message_id`` given when the message was steered.
            options: Per-request overrides such as timeout, retries, or a cancellation handle.

        Returns:
            The server's response to the recall request.
        """
        return self._request(
            "DELETE",
            _run_path(run_id) + "/steer/" + encode_path_segment(client_message_id),
            options=options,
        )

    def result(
        self,
        run_id: str,
        *,
        fallback_to_thread: bool = False,
        poll_interval: float | None = None,
        thread_fallback_timeout: float | None = None,
        starting_after: int | None = None,
        options: RequestOptionsLike = None,
    ) -> Any:
        """Read the live run once, optionally polling the thread on failure.

        ``fallback_to_thread`` defaults to false, so a ``399528`` error event
        still raises. Pass true for the same thread poll ``BackgroundRun.wait``
        uses. The thread id is the run id prefix before the last ``-``.

        Args:
            run_id: Id of the run to read, formatted ``{thread_id}-{user_message_id}``.
            fallback_to_thread: Whether to poll the thread for the persisted reply when the live stream fails.
            poll_interval: Seconds between thread polls during fallback; defaults to 1 second.
            thread_fallback_timeout: Maximum seconds to poll the thread during fallback; defaults to 120 seconds.
            starting_after: Sequence number of the last event already seen; only later events are read.
            options: Per-request overrides such as timeout, retries, or a cancellation handle.

        Returns:
            The agent response assembled from the live stream or, after fallback, from the persisted thread reply.

        Raises:
            APIConnectionAbortedError: If the caller aborted the connection while the live stream was being read.
            CortexAgentError: If fallback is requested but no thread id can be derived from ``run_id``.
        """
        from ..errors import APIConnectionAbortedError, CortexAgentError
        from ..views.agent_response import AgentResponseView
        from ..views.async_run import (
            _resolve_thread_locator,
            _wait_for_persisted_result,
        )

        try:
            return AgentResponseView.from_stream(self.resume(run_id, starting_after=starting_after, options=options))
        except APIConnectionAbortedError:
            raise
        except Exception as live_error:
            if not fallback_to_thread:
                raise
            # Direct run APIs have no response body, so use the run-id split fallback.
            locator = _resolve_thread_locator({}, run_id)
            if locator is None:
                raise CortexAgentError(
                    f"runs.result: cannot derive a thread id from run_id={run_id!r}. "
                    "Expected '{thread_id}-{user_message_id}'."
                ) from live_error
            return _wait_for_persisted_result(
                self._client,
                locator,
                run_id=run_id,
                cancel=given_or(normalize_options(options).cancel, None),
                poll_interval=poll_interval,
                thread_fallback_timeout=thread_fallback_timeout,
                live_error=live_error,
            )

    def persisted_result(
        self,
        run_id: str,
        *,
        poll_interval: float | None = None,
        thread_fallback_timeout: float | None = None,
        options: RequestOptionsLike = None,
    ) -> Any:
        """Poll the thread for this run's assistant reply. Does not open the live stream.

        Call this after :func:`is_run_stream_unavailable` while iterating
        ``stream()``.

        Args:
            run_id: Id of the run, formatted ``{thread_id}-{user_message_id}``.
            poll_interval: Seconds between thread polls; defaults to 1 second.
            thread_fallback_timeout: Maximum seconds to poll the thread; defaults to 120 seconds.
            options: Per-request overrides; only the cancellation handle is used.

        Returns:
            The agent response read from the persisted thread reply.

        Raises:
            CortexAgentError: If no thread id can be derived from ``run_id``.
        """
        from ..errors import CortexAgentError
        from ..views.async_run import (
            _resolve_thread_locator,
            _wait_for_persisted_result,
        )

        # Direct run APIs have no response body, so use the run-id split fallback.
        locator = _resolve_thread_locator({}, run_id)
        if locator is None:
            raise CortexAgentError(
                f"runs.persisted_result: cannot derive a thread id from run_id={run_id!r}. "
                "Expected '{thread_id}-{user_message_id}'."
            )
        return _wait_for_persisted_result(
            self._client,
            locator,
            run_id=run_id,
            cancel=given_or(normalize_options(options).cancel, None),
            poll_interval=poll_interval,
            thread_fallback_timeout=thread_fallback_timeout,
            live_error=CortexAgentError("live run stream was not attached"),
        )


class AsyncRunsResource(_AsyncResource):
    """Asyncio twin of :class:`RunsResource`."""

    async def stream(
        self,
        run_id: str,
        *,
        starting_after: int | None = None,
        options: RequestOptionsLike = None,
    ) -> AsyncIterator[AgentEvent]:
        """GET ``/api/v2/cortex/agent/runs/{run_id}`` — resume streaming."""
        response = await self._client.stream(
            "GET",
            _run_path(run_id),
            params={"starting_after": starting_after},
            options=with_sdk_operation(options, "runs.stream"),
        )
        return aiter_sse(response)

    def resume(
        self,
        run_id: str,
        *,
        starting_after: int | None = None,
        options: RequestOptionsLike = None,
    ) -> AsyncAgentRunStream:
        """Same endpoint as :meth:`stream`, wrapped for callbacks and ``text_stream``.

        Not a coroutine — the request is issued on first drain.

        Args:
            run_id: Id of the run to attach to, as reported in the ``metadata`` event.
            starting_after: Sequence number of the last event already seen; only later events are replayed.
            options: Per-request overrides such as timeout, retries, or replay buffer limits.

        Returns:
            A lazily opened asynchronous stream over the run's events.
        """
        opts = normalize_options(with_sdk_operation(options, "runs.resume"))

        async def open_response() -> Any:
            return await self._client.stream(
                "GET",
                _run_path(run_id),
                params={"starting_after": starting_after},
                options=opts,
            )

        return AsyncAgentRunStream(
            open_response,
            max_replay_events=given_or(opts.max_replay_events, DEFAULT_MAX_REPLAY_EVENTS),
            max_replay_bytes=given_or(opts.max_replay_bytes, DEFAULT_MAX_REPLAY_BYTES),
        )

    async def cancel(self, run_id: str, *, options: RequestOptionsLike = None) -> Any:
        """Async :meth:`RunsResource.cancel`; 409 (already terminal) is a no-op."""
        result = await self._request(
            "POST",
            _run_path(run_id) + "/cancel",
            options=with_sdk_operation(options, "runs.cancel"),
            accepted_statuses=_CANCEL_ACCEPTED,
        )
        return _as_cancel_result(result)

    async def steer(
        self,
        run_id: str,
        client_message_id: str,
        content: list[Any],
        *,
        options: RequestOptionsLike = None,
    ) -> Any:
        """POST a user message to an active Coding Agent run.

        .. warning::
           **Experimental.** Requires the account-level
           ``CORTEX_AGENT_ENABLE_STEERING_API`` gate.

        Args:
            run_id: Id of the active run to steer.
            client_message_id: Caller-chosen id for this message; pass it to ``recall`` to withdraw it while pending.
            content: Content blocks making up the user message.
            options: Per-request overrides such as timeout, retries, or a cancellation handle.

        Returns:
            The server's response to the steering request.
        """
        return await self._request(
            "POST",
            _run_path(run_id) + "/steer",
            json_body={"client_message_id": client_message_id, "content": content},
            options=options,
        )

    async def recall(
        self,
        run_id: str,
        client_message_id: str,
        *,
        options: RequestOptionsLike = None,
    ) -> Any:
        """DELETE one pending steering message from an active Coding Agent run.

        .. warning::
           **Experimental.** Requires the account-level
           ``CORTEX_AGENT_ENABLE_STEERING_API`` gate.

        Args:
            run_id: Id of the active run the message was sent to.
            client_message_id: The ``client_message_id`` given when the message was steered.
            options: Per-request overrides such as timeout, retries, or a cancellation handle.

        Returns:
            The server's response to the recall request.
        """
        return await self._request(
            "DELETE",
            _run_path(run_id) + "/steer/" + encode_path_segment(client_message_id),
            options=options,
        )

    async def result(
        self,
        run_id: str,
        *,
        fallback_to_thread: bool = False,
        poll_interval: float | None = None,
        thread_fallback_timeout: float | None = None,
        starting_after: int | None = None,
        options: RequestOptionsLike = None,
    ) -> Any:
        """Await :meth:`RunsResource.result`."""
        from ..errors import CortexAgentError
        from ..views.agent_response import AgentResponseView
        from ..views.async_run import (
            _async_wait_for_persisted_result,
            _resolve_thread_locator,
        )

        try:
            return await AgentResponseView.from_async_stream(
                self.resume(run_id, starting_after=starting_after, options=options)
            )
        except asyncio.CancelledError:
            raise
        except Exception as live_error:
            if not fallback_to_thread:
                raise
            # Direct run APIs have no response body, so use the run-id split fallback.
            locator = _resolve_thread_locator({}, run_id)
            if locator is None:
                raise CortexAgentError(
                    f"runs.result: cannot derive a thread id from run_id={run_id!r}. "
                    "Expected '{thread_id}-{user_message_id}'."
                ) from live_error
            return await _async_wait_for_persisted_result(
                self._client,
                locator,
                run_id=run_id,
                poll_interval=poll_interval,
                thread_fallback_timeout=thread_fallback_timeout,
                live_error=live_error,
            )

    async def persisted_result(
        self,
        run_id: str,
        *,
        poll_interval: float | None = None,
        thread_fallback_timeout: float | None = None,
        options: RequestOptionsLike = None,
    ) -> Any:
        """Await :meth:`RunsResource.persisted_result`.

        ``options`` is accepted for signature parity with the sync method. Async
        cancellation is the caller's task.

        Args:
            run_id: Id of the run, formatted ``{thread_id}-{user_message_id}``.
            poll_interval: Seconds between thread polls; defaults to 1 second.
            thread_fallback_timeout: Maximum seconds to poll the thread; defaults to 120 seconds.
            options: Ignored; accepted only for parity with the sync method.

        Returns:
            The agent response read from the persisted thread reply.

        Raises:
            CortexAgentError: If no thread id can be derived from ``run_id``.
        """
        del options
        from ..errors import CortexAgentError
        from ..views.async_run import (
            _async_wait_for_persisted_result,
            _resolve_thread_locator,
        )

        # Direct run APIs have no response body, so use the run-id split fallback.
        locator = _resolve_thread_locator({}, run_id)
        if locator is None:
            raise CortexAgentError(
                f"runs.persisted_result: cannot derive a thread id from run_id={run_id!r}. "
                "Expected '{thread_id}-{user_message_id}'."
            )
        return await _async_wait_for_persisted_result(
            self._client,
            locator,
            run_id=run_id,
            poll_interval=poll_interval,
            thread_fallback_timeout=thread_fallback_timeout,
            live_error=CortexAgentError("live run stream was not attached"),
        )


def is_run_stream_unavailable(event: Mapping[str, Any]) -> bool:
    """True for the SSE error that means the live run stream cannot be attached."""
    if event.get("event") != "error":
        return False
    code = event.get("error_code", event.get("code"))
    return code is not None and str(code) == "399528"


def _run_path(run_id: str) -> str:
    return f"/api/v2/cortex/agent/runs/{encode_path_segment(run_id)}"


__all__ = ["AsyncRunsResource", "RunsResource", "is_run_stream_unavailable"]
