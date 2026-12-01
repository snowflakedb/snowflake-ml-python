"""Background-run handles and their high-level wait semantics."""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from ..api_response import APIResponse, ResponseCarrier
from ..errors import APIConnectionAbortedError, CortexAgentError
from .agent_response import AgentResponseView
from .thread_message import ThreadMessageView

if TYPE_CHECKING:
    from ..client import AsyncCortexAgentClient, CortexAgentClient

DEFAULT_THREAD_POLL_INTERVAL_SECONDS = 1.0
DEFAULT_THREAD_FALLBACK_TIMEOUT_SECONDS = 120.0
DEFAULT_THREAD_PAGE_SIZE = 100


@dataclass(frozen=True)
class _RunThreadLocator:
    thread_id: str
    user_message_id: str


def _resume_options(
    *,
    cancel: threading.Event | None = None,
    stream_read_timeout: float | None = None,
    max_replay_events: int | None = None,
    max_replay_bytes: int | None = None,
) -> dict[str, Any]:
    """Build resume options without disabling the client read-timeout default.

    ``wait(stream_read_timeout=None)`` means "use the client default", matching
    an omitted argument. Only an explicit number overrides it.

    Args:
        cancel: Event that, when set, stops consuming the stream.
        stream_read_timeout: Seconds to wait for the next chunk before failing; ``None`` keeps the client default.
        max_replay_events: Maximum number of events kept for replay; ``None`` keeps the default.
        max_replay_bytes: Maximum number of bytes kept for replay; ``None`` keeps the default.

    Returns:
        Request options containing only the arguments that were given.
    """
    options: dict[str, Any] = {}
    if cancel is not None:
        options["cancel"] = cancel
    if stream_read_timeout is not None:
        options["stream_read_timeout"] = stream_read_timeout
    if max_replay_events is not None:
        options["max_replay_events"] = max_replay_events
    if max_replay_bytes is not None:
        options["max_replay_bytes"] = max_replay_bytes
    return options


def _run_id_of(response_body: dict[str, Any]) -> str:
    run_id = (response_body.get("metadata") or {}).get("run_id")
    if not run_id:
        raise CortexAgentError("AsyncRun: kickoff response missing metadata.run_id — was `background: True` set?")
    return str(run_id)


def _resolve_thread_locator(response_body: dict[str, Any], run_id: str) -> _RunThreadLocator | None:
    metadata = response_body.get("metadata") or {}
    thread_id = metadata.get("thread_id")
    user_message_id = metadata.get("user_message_id")
    if thread_id and user_message_id:
        return _RunThreadLocator(str(thread_id), str(user_message_id))

    split = run_id.rfind("-")
    if split <= 0 or split == len(run_id) - 1:
        return None
    return _RunThreadLocator(run_id[:split], run_id[split + 1 :])


def _find_assistant_reply(
    messages: list[dict[str, Any]] | None,
    user_message_id: str,
) -> ThreadMessageView | None:
    for raw in messages or []:
        if str(raw.get("parent_id")) != user_message_id:
            continue
        message = ThreadMessageView(raw)
        if message.role == "assistant":
            return message
    return None


class BackgroundRun(ResponseCarrier[dict[str, Any]]):
    """Handle to a background run, addressed by its ``run_id``."""

    def __init__(
        self,
        client: CortexAgentClient,
        response_body: dict[str, Any],
        *,
        response: Any = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(response_body, response=response, request_id=request_id)
        self._client = client
        self.run_id = _run_id_of(response_body)
        self.initial_status: str | None = response_body.get("status")

    @classmethod
    def from_api_response(
        cls,
        client: CortexAgentClient,
        response: APIResponse,
    ) -> BackgroundRun:
        if not isinstance(response.response_body, dict):
            raise CortexAgentError(
                "Expected a JSON object from agent:run, " f"got {type(response.response_body).__name__}"
            )
        return cls(
            client,
            response.response_body,
            response=response.response,
            request_id=response.request_id,
        )

    @property
    def raw(self) -> dict[str, Any]:
        """Backward-compatible alias for :attr:`response_body`."""
        return self.response_body

    def cancel(self, *, cancel: threading.Event | None = None) -> APIResponse:
        """Cancel the run; partial output is committed to the thread."""
        return cast(
            APIResponse,
            self._client.runs.with_raw_response.cancel(self.run_id, options={"cancel": cancel}),
        )

    def steer(
        self,
        client_message_id: str,
        content: list[dict[str, Any]],
        *,
        cancel: threading.Event | None = None,
    ) -> APIResponse:
        """Queue a user message for this active Coding Agent run.

        .. warning::
           **Experimental.** Requires the account-level
           ``CORTEX_AGENT_ENABLE_STEERING_API`` gate.

        Args:
            client_message_id: Caller-chosen id for this message; pass it to ``recall`` to withdraw it while pending.
            content: Content blocks making up the user message.
            cancel: Event that, when set, aborts the request before its next attempt.

        Returns:
            The raw API response to the steering request.
        """
        return cast(
            APIResponse,
            self._client.runs.with_raw_response.steer(
                self.run_id,
                client_message_id,
                content,
                options={"cancel": cancel},
            ),
        )

    def recall(
        self,
        client_message_id: str,
        *,
        cancel: threading.Event | None = None,
    ) -> APIResponse:
        """Recall one pending steering message.

        .. warning::
           **Experimental.** Requires the account-level
           ``CORTEX_AGENT_ENABLE_STEERING_API`` gate.

        Args:
            client_message_id: Id given to the steering message when it was queued.
            cancel: Event that, when set, aborts the request before its next attempt.

        Returns:
            The raw API response to the recall request.
        """
        return cast(
            APIResponse,
            self._client.runs.with_raw_response.recall(
                self.run_id,
                client_message_id,
                options={"cancel": cancel},
            ),
        )

    def wait(
        self,
        *,
        cancel: threading.Event | None = None,
        fallback_to_thread: bool = True,
        poll_interval: float | None = None,
        thread_fallback_timeout: float | None = None,
        stream_read_timeout: float | None = None,
        max_replay_events: int | None = None,
        max_replay_bytes: int | None = None,
    ) -> AgentResponseView:
        """Wait for the run to complete and return the final response."""
        try:
            return AgentResponseView.from_stream(
                self._client.runs.resume(
                    self.run_id,
                    options=_resume_options(
                        cancel=cancel,
                        stream_read_timeout=stream_read_timeout,
                        max_replay_events=max_replay_events,
                        max_replay_bytes=max_replay_bytes,
                    ),
                )
            )
        except APIConnectionAbortedError:
            raise
        except Exception as live_error:
            if not fallback_to_thread:
                raise
            locator = _resolve_thread_locator(self.response_body, self.run_id)
            if locator is None:
                raise
            return _wait_for_persisted_result(
                self._client,
                locator,
                run_id=self.run_id,
                cancel=cancel,
                poll_interval=poll_interval,
                thread_fallback_timeout=thread_fallback_timeout,
                live_error=live_error,
            )

    def __repr__(self) -> str:
        return f"BackgroundRun(run_id={self.run_id!r}, initial_status={self.initial_status!r})"


class AsyncBackgroundRun(ResponseCarrier[dict[str, Any]]):
    """Asyncio twin of :class:`BackgroundRun`."""

    def __init__(
        self,
        client: AsyncCortexAgentClient,
        response_body: dict[str, Any],
        *,
        response: Any = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(response_body, response=response, request_id=request_id)
        self._client = client
        self.run_id = _run_id_of(response_body)
        self.initial_status: str | None = response_body.get("status")

    @classmethod
    def from_api_response(
        cls,
        client: AsyncCortexAgentClient,
        response: APIResponse,
    ) -> AsyncBackgroundRun:
        if not isinstance(response.response_body, dict):
            raise CortexAgentError(
                "Expected a JSON object from agent:run, " f"got {type(response.response_body).__name__}"
            )
        return cls(
            client,
            response.response_body,
            response=response.response,
            request_id=response.request_id,
        )

    @property
    def raw(self) -> dict[str, Any]:
        return self.response_body

    async def cancel(self) -> APIResponse:
        """Cancel the run; partial output is committed to the thread."""
        return cast(APIResponse, await self._client.runs.with_raw_response.cancel(self.run_id))

    async def steer(
        self,
        client_message_id: str,
        content: list[dict[str, Any]],
        *,
        cancel: asyncio.Event | None = None,
    ) -> APIResponse:
        """Queue a user message for this active Coding Agent run.

        .. warning::
           **Experimental.** Requires the account-level
           ``CORTEX_AGENT_ENABLE_STEERING_API`` gate.

        Args:
            client_message_id: Caller-chosen id for this message; pass it to ``recall`` to withdraw it while pending.
            content: Content blocks making up the user message.
            cancel: Event that, when set, aborts the request before its next attempt.

        Returns:
            The raw API response to the steering request.
        """
        return cast(
            APIResponse,
            await self._client.runs.with_raw_response.steer(
                self.run_id,
                client_message_id,
                content,
                options={"cancel": cancel},
            ),
        )

    async def recall(
        self,
        client_message_id: str,
        *,
        cancel: asyncio.Event | None = None,
    ) -> APIResponse:
        """Recall one pending steering message.

        .. warning::
           **Experimental.** Requires the account-level
           ``CORTEX_AGENT_ENABLE_STEERING_API`` gate.

        Args:
            client_message_id: Id given to the steering message when it was queued.
            cancel: Event that, when set, aborts the request before its next attempt.

        Returns:
            The raw API response to the recall request.
        """
        return cast(
            APIResponse,
            await self._client.runs.with_raw_response.recall(
                self.run_id,
                client_message_id,
                options={"cancel": cancel},
            ),
        )

    async def wait(
        self,
        *,
        fallback_to_thread: bool = True,
        poll_interval: float | None = None,
        thread_fallback_timeout: float | None = None,
        stream_read_timeout: float | None = None,
        max_replay_events: int | None = None,
        max_replay_bytes: int | None = None,
    ) -> AgentResponseView:
        """Await the run's completion and return the final response."""
        try:
            return await AgentResponseView.from_async_stream(
                self._client.runs.resume(
                    self.run_id,
                    options=_resume_options(
                        stream_read_timeout=stream_read_timeout,
                        max_replay_events=max_replay_events,
                        max_replay_bytes=max_replay_bytes,
                    ),
                )
            )
        except asyncio.CancelledError:
            raise
        except Exception as live_error:
            if not fallback_to_thread:
                raise
            locator = _resolve_thread_locator(self.response_body, self.run_id)
            if locator is None:
                raise
            return await _async_wait_for_persisted_result(
                self._client,
                locator,
                run_id=self.run_id,
                poll_interval=poll_interval,
                thread_fallback_timeout=thread_fallback_timeout,
                live_error=live_error,
            )

    def __repr__(self) -> str:
        return f"AsyncBackgroundRun(run_id={self.run_id!r}, initial_status={self.initial_status!r})"


def _wait_for_persisted_result(
    client: CortexAgentClient,
    locator: _RunThreadLocator,
    *,
    run_id: str,
    cancel: threading.Event | None,
    poll_interval: float | None,
    thread_fallback_timeout: float | None,
    live_error: Exception,
) -> AgentResponseView:
    timeout_seconds = (
        DEFAULT_THREAD_FALLBACK_TIMEOUT_SECONDS if thread_fallback_timeout is None else thread_fallback_timeout
    )
    deadline = time.monotonic() + timeout_seconds
    interval = DEFAULT_THREAD_POLL_INTERVAL_SECONDS if poll_interval is None else poll_interval

    while True:
        if cancel is not None and cancel.is_set():
            raise APIConnectionAbortedError("Background run wait was cancelled.")
        detail = client.threads.describe(
            locator.thread_id,
            page_size=DEFAULT_THREAD_PAGE_SIZE,
            options={"cancel": cancel},
        )
        reply = _find_assistant_reply(detail.get("messages"), locator.user_message_id)
        if reply is not None:
            return AgentResponseView.from_thread_message(reply)

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise CortexAgentError(
                "BackgroundRun.wait: live stream was unavailable and no persisted "
                f"reply appeared within {int(timeout_seconds * 1000)}ms "
                f"(run_id={run_id}, thread_id={locator.thread_id})"
            ) from live_error
        _sleep_with_cancel(min(interval, remaining), cancel)


async def _async_wait_for_persisted_result(
    client: AsyncCortexAgentClient,
    locator: _RunThreadLocator,
    *,
    run_id: str,
    poll_interval: float | None,
    thread_fallback_timeout: float | None,
    live_error: Exception,
) -> AgentResponseView:
    timeout_seconds = (
        DEFAULT_THREAD_FALLBACK_TIMEOUT_SECONDS if thread_fallback_timeout is None else thread_fallback_timeout
    )
    deadline = time.monotonic() + timeout_seconds
    interval = DEFAULT_THREAD_POLL_INTERVAL_SECONDS if poll_interval is None else poll_interval

    while True:
        detail = await client.threads.describe(
            locator.thread_id,
            page_size=DEFAULT_THREAD_PAGE_SIZE,
        )
        reply = _find_assistant_reply(detail.get("messages"), locator.user_message_id)
        if reply is not None:
            return AgentResponseView.from_thread_message(reply)

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise CortexAgentError(
                "AsyncBackgroundRun.wait: live stream was unavailable and no persisted "
                f"reply appeared within {int(timeout_seconds * 1000)}ms "
                f"(run_id={run_id}, thread_id={locator.thread_id})"
            ) from live_error
        await asyncio.sleep(min(interval, remaining))


def _sleep_with_cancel(seconds: float, cancel: threading.Event | None) -> None:
    if cancel is not None:
        if cancel.wait(seconds):
            raise APIConnectionAbortedError("Background run wait was cancelled.")
        return
    time.sleep(seconds)


#: TypeScript-parity alias. Prefer :class:`BackgroundRun` in new code — this name
#: reads like the asyncio twin, which it is not.
AsyncRun = BackgroundRun

__all__ = ["AsyncBackgroundRun", "AsyncRun", "BackgroundRun"]
