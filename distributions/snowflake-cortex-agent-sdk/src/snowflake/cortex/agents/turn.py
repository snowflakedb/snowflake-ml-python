"""Durable handles for conversation turns."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass
from typing import Any, TypedDict

from .streaming.parser import AgentEvent
from .views.agent_response import AgentResponseView as AgentResponse
from .views.async_run import AsyncBackgroundRun, BackgroundRun


@dataclass(frozen=True)
class PermissionRequest:
    """A tool permission requested while executing a conversation turn."""

    tool_use_id: str
    options: tuple[str, ...]
    tool_name: str | None = None
    input: dict[str, Any] | None = None


@dataclass(frozen=True)
class ClientToolUse:
    """A client-side tool invocation requested by a conversation turn."""

    tool_use_id: str
    name: str
    input: dict[str, Any]


def _permission_request(event: AgentEvent) -> PermissionRequest | None:
    if event.get("event") != "response.tool_use":
        return None
    tool_use_id = event.get("tool_use_id")
    permission = event.get("permission")
    if not isinstance(tool_use_id, str) or not tool_use_id or not isinstance(permission, dict):
        return None
    raw_options = permission.get("options")
    if not isinstance(raw_options, list):
        return None
    options = tuple(option for option in raw_options if isinstance(option, str))
    # A non-empty options list is the prompt contract. Verdict-bearing tool
    # uses have already been decided by the server and must not be continued.
    if not options or permission.get("verdict") in {"allow", "deny"}:
        return None
    tool_name = event.get("name")
    input_value = event.get("input")
    return PermissionRequest(
        tool_use_id=tool_use_id,
        options=options,
        tool_name=tool_name if isinstance(tool_name, str) else None,
        input=input_value if isinstance(input_value, dict) else None,
    )


def _client_tool_use(event: AgentEvent) -> ClientToolUse | None:
    if event.get("event") != "response.tool_use" or event.get("client_side_execute") is not True:
        return None
    tool_use_id = event.get("tool_use_id")
    name = event.get("name")
    input_value = event.get("input")
    if (
        not isinstance(tool_use_id, str)
        or not tool_use_id
        or not isinstance(name, str)
        or not name
        or not isinstance(input_value, dict)
    ):
        return None
    return ClientToolUse(tool_use_id=tool_use_id, name=name, input=input_value)


class Turn:
    """A submitted turn that can be awaited, streamed, or cancelled."""

    def __init__(
        self,
        run: BackgroundRun,
        *,
        on_result: Callable[[AgentResponse], None] | None = None,
    ) -> None:
        self._run = run
        self._on_result = on_result
        self._result: AgentResponse | None = None
        self._error: Exception | None = None
        self._lock = threading.Lock()

    @property
    def id(self) -> str:
        return self._run.run_id

    def result(self, *, max_replay_events: int | None = None, max_replay_bytes: int | None = None) -> AgentResponse:
        with self._lock:
            if self._error is not None:
                raise self._error
            if self._result is None:
                try:
                    answer = self._run.wait(**_replay_options(max_replay_events, max_replay_bytes))
                except Exception as exc:
                    # Remember the failure. A later result() must not retry wait()
                    # and then run on_result after a follow-up turn has been sent.
                    self._error = exc
                    raise
                if self._on_result is not None:
                    self._on_result(answer)
                self._result = answer
            return self._result

    def events(self) -> Iterator[AgentEvent]:
        return iter(self._run._client.runs.stream(self._run.run_id))

    def permission_requests(self) -> tuple[PermissionRequest, ...]:
        """Return tool permissions requested by this turn.

        This replays the turn's durable event stream and returns every
        permission request, so callers can render the supplied options before
        continuing the conversation.

        Returns:
            The permission requests found in the turn's events, in event order.
        """
        return tuple(request for event in self.events() if (request := _permission_request(event)))

    def client_tool_uses(self) -> tuple[ClientToolUse, ...]:
        """Return client-side tool invocations requested by this turn.

        Execute every returned invocation in the application, then pass the
        results together to :meth:`Conversation.send_tool_results`.

        Returns:
            The client-side tool invocations found in the turn's events, in event order.
        """
        return tuple(tool_use for event in self.events() if (tool_use := _client_tool_use(event)))

    def cancel(self) -> None:
        self._run.cancel()


class AsyncTurn:
    """Asyncio twin of :class:`Turn`."""

    def __init__(
        self,
        run: AsyncBackgroundRun,
        *,
        on_result: Callable[[AgentResponse], None] | None = None,
    ) -> None:
        self._run = run
        self._on_result = on_result
        self._result_task: asyncio.Task[AgentResponse] | None = None

    @property
    def id(self) -> str:
        return self._run.run_id

    async def _resolve(self, max_replay_events: int | None, max_replay_bytes: int | None) -> AgentResponse:
        answer = await self._run.wait(**_replay_options(max_replay_events, max_replay_bytes))
        if self._on_result is not None:
            self._on_result(answer)
        return answer

    async def result(
        self, *, max_replay_events: int | None = None, max_replay_bytes: int | None = None
    ) -> AgentResponse:
        if self._result_task is None:
            self._result_task = asyncio.create_task(self._resolve(max_replay_events, max_replay_bytes))
        return await asyncio.shield(self._result_task)

    async def events(self) -> AsyncIterator[AgentEvent]:
        stream = await self._run._client.runs.stream(self._run.run_id)
        async for event in stream:
            yield event

    async def permission_requests(self) -> tuple[PermissionRequest, ...]:
        """Async twin of :meth:`Turn.permission_requests`."""
        requests: list[PermissionRequest] = []
        async for event in self.events():
            request = _permission_request(event)
            if request is not None:
                requests.append(request)
        return tuple(requests)

    async def client_tool_uses(self) -> tuple[ClientToolUse, ...]:
        """Async twin of :meth:`Turn.client_tool_uses`."""
        tool_uses: list[ClientToolUse] = []
        async for event in self.events():
            tool_use = _client_tool_use(event)
            if tool_use is not None:
                tool_uses.append(tool_use)
        return tuple(tool_uses)

    async def cancel(self) -> None:
        await self._run.cancel()


class _ReplayOptions(TypedDict, total=False):
    max_replay_events: int
    max_replay_bytes: int


def _replay_options(max_replay_events: int | None, max_replay_bytes: int | None) -> _ReplayOptions:
    options: _ReplayOptions = {}
    if max_replay_events is not None:
        options["max_replay_events"] = max_replay_events
    if max_replay_bytes is not None:
        options["max_replay_bytes"] = max_replay_bytes
    return options


__all__ = ["AsyncTurn", "ClientToolUse", "PermissionRequest", "Turn"]
