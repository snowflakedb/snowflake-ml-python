"""Thread-oriented conversations with a default agent and per-turn overrides."""

from __future__ import annotations

import asyncio
import threading
from typing import Any, Literal, TypedDict, cast

from typing_extensions import Required

from ._request_options import RequestOptionsLike, with_sdk_operation
from .turn import AsyncTurn, ClientToolUse, PermissionRequest, Turn
from .views.async_run import AsyncBackgroundRun, BackgroundRun
from .views.thread_message import ThreadMessageView

# A persisted message returned by ``Conversation.history()``.  The view keeps
# the thread-specific fields (for example ``message_id`` and ``parent_id``)
# together with the common response-content accessors.
ConversationMessage = ThreadMessageView

# Content for one user message. Pass a string for ordinary text, or API content
# items for structured input such as tool results, documents, images, and
# permission decisions.
ConversationInput = str | list[dict[str, Any]]


class InlineAgentSpec(TypedDict, total=False):
    models: dict[str, Any]
    instructions: str | dict[str, Any]
    tools: list[dict[str, Any]]


class DataAgentSpec(TypedDict, total=False):
    database: Required[str]
    schema: Required[str]
    name: Required[str]
    version: str
    models: dict[str, Any]


class CodingAgentSpec(TypedDict, total=False):
    models: dict[str, Any]
    instructions: str | dict[str, Any]
    permission_policy: Literal["always_allow", "always_ask"]
    workspace_mounts: list[dict[str, Any]]
    disabled_skills: list[str]
    stage_skills: list[dict[str, Any]]
    stage_mounts: list[dict[str, Any]]
    git_repos: list[dict[str, Any]]
    git_auth_mode: Literal["PREFERENCES", "DISABLED"]


class _InlineAgent(TypedDict):
    type: Required[Literal["inline"]]
    spec: Required[InlineAgentSpec]


class _DataAgent(TypedDict):
    type: Required[Literal["data"]]
    spec: Required[DataAgentSpec]


class _CodingAgent(TypedDict):
    type: Required[Literal["coding"]]
    spec: Required[CodingAgentSpec]


AgentSpec = _InlineAgent | _DataAgent | _CodingAgent
PermissionDecision = tuple[PermissionRequest | str, str] | tuple[PermissionRequest | str, str, str]


def _permission_decision_content(
    decisions: list[PermissionDecision],
) -> list[dict[str, Any]]:
    if not decisions:
        raise ValueError("decisions must not be empty")
    content: list[dict[str, Any]] = []
    for selected in decisions:
        if len(selected) not in {2, 3}:
            raise ValueError("each decision must contain a permission, decision, and optional reason")
        permission, decision = selected[:2]
        reason = selected[2] if len(selected) == 3 else None
        tool_use_id = permission.tool_use_id if isinstance(permission, PermissionRequest) else permission
        if not isinstance(tool_use_id, str) or not tool_use_id:
            raise ValueError("tool_use_id must be a non-empty string")
        if not isinstance(decision, str) or not decision:
            raise ValueError("decision must be a non-empty string")
        if isinstance(permission, PermissionRequest) and decision not in permission.options:
            raise ValueError("decision must be one of permission.options")
        if reason is not None and (not isinstance(reason, str) or not reason):
            raise ValueError("reason must be a non-empty string")
        permission_decision: dict[str, str] = {"tool_use_id": tool_use_id, "decision": decision}
        if reason is not None:
            permission_decision["reason"] = reason
        content.append(
            {
                "type": "permission_decision",
                "permission_decision": permission_decision,
            }
        )
    return content


def _request_body(
    conversation_id: int | str,
    parent_message_id: int | None,
    input: ConversationInput,
    agent: AgentSpec | None,
) -> tuple[str, dict[str, Any], dict[str, str]]:
    selected = agent or {"type": "inline", "spec": {}}
    kind = selected["type"]
    config = dict(selected["spec"])
    target: dict[str, str] = {}
    if kind == "data":
        for field in ("database", "schema", "name"):
            value = config.pop(field, None)
            if not isinstance(value, str) or not value:
                raise ValueError(f"A data agent requires a non-empty {field!r}")
            target[field] = value
        version = config.pop("version", None)
        if version is not None:
            if not isinstance(version, str) or not version:
                raise ValueError("A data agent version must be a non-empty string")
            target["version"] = version
    elif kind not in {"inline", "coding"}:
        raise ValueError(f"Unknown conversation agent type: {kind!r}")
    body = {
        **config,
        "thread_id": conversation_id,
        "parent_message_id": parent_message_id or 0,
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": input}] if isinstance(input, str) else input,
            }
        ],
        "stream": False,
        "background": True,
    }
    return kind, body, target


class Conversation:
    """A thread whose individual turns may use different agent types."""

    def __init__(
        self,
        client: Any,
        conversation_id: int | str,
        parent: int | None = None,
        agent: AgentSpec | None = None,
    ) -> None:
        self._client = client
        self.id = conversation_id
        self._parent_message_id = parent
        self._default_agent = agent
        self._previous: Turn | None = None
        self._lock = threading.Lock()

    def send(
        self,
        input: ConversationInput,
        *,
        agent: AgentSpec | None = None,
        options: RequestOptionsLike = None,
    ) -> Turn:
        """Submit a turn in the background and return its durable handle."""
        with self._lock:
            _resolve_previous_turn(self._previous)
            kind, body, target = _request_body(self.id, self._parent_message_id, input, agent or self._default_agent)
            tagged = with_sdk_operation(
                options,
                "conversation.ask_coding_agent" if kind == "coding" else "conversation.ask",
            )
            if kind == "data" and "version" in target:
                raw = self._client.agent.run_version(body, target=target, options=tagged)
            elif kind == "data":
                raw = self._client.agent.run_data(body, target=target, options=tagged)
            elif kind == "coding":
                raw = self._client.coding_agent.run(body, options=tagged)
            else:
                raw = self._client.agent.run(body, options=tagged)
            if not isinstance(raw, BackgroundRun):
                raise TypeError("Conversation.send expected a background run")
            turn = Turn(raw, on_result=self._advance)
            self._previous = turn
            return turn

    def send_permission_decisions(
        self,
        decisions: list[PermissionDecision],
        *,
        agent: AgentSpec | None = None,
        options: RequestOptionsLike = None,
    ) -> Turn:
        """Continue the conversation with decisions for pending tool permissions.

        Call this after receiving a ``response.tool_use`` event with a
        ``permission`` block. The conversation waits for the paused turn and
        automatically uses its assistant message as the follow-up parent.

        Args:
            decisions: One ``(permission, decision)`` or ``(permission, decision, reason)`` tuple per pending
                permission. ``permission`` is a :class:`PermissionRequest` or its ``tool_use_id``; when a
                request is passed, ``decision`` must be one of its ``options``.
            agent: Agent to run the follow-up turn against. Defaults to the conversation's agent.
            options: Per-request overrides such as headers, retries and cancellation.

        Returns:
            Handle for the follow-up turn, which has been submitted in the background.
        """
        content = _permission_decision_content(decisions)
        return self.send(
            content,
            agent=agent,
            options=options,
        )

    def send_tool_results(
        self,
        results: list[tuple[ClientToolUse, Any]],
        *,
        agent: AgentSpec | None = None,
        options: RequestOptionsLike = None,
    ) -> Turn:
        """Continue with results for every pending client-side tool invocation.

        Each result is encoded as text when it is a string and as JSON otherwise.
        The conversation waits for the pending turn and uses its assistant message
        as the follow-up parent automatically.

        Args:
            results: ``(tool_use, result)`` pairs, one per pending :class:`ClientToolUse`. A string result is sent
                as text; any other value is sent as JSON, so it must be JSON-serializable.
            agent: Agent to run the follow-up turn against. Defaults to the conversation's agent.
            options: Per-request overrides such as headers, retries and cancellation.

        Returns:
            Handle for the follow-up turn, which has been submitted in the background.

        Raises:
            ValueError: If ``results`` is empty.
            TypeError: If a ``tool_use`` entry is not a :class:`ClientToolUse`.
        """
        if not results:
            raise ValueError("results must not be empty")
        content: list[dict[str, Any]] = []
        for tool_use, result in results:
            if not isinstance(tool_use, ClientToolUse):
                raise TypeError("tool_use must be a ClientToolUse")
            result_content = (
                [{"type": "text", "text": result}] if isinstance(result, str) else [{"type": "json", "json": result}]
            )
            content.append(
                {
                    "type": "tool_result",
                    "tool_result": {
                        "tool_use_id": tool_use.tool_use_id,
                        "name": tool_use.name,
                        "status": "success",
                        "content": result_content,
                    },
                }
            )
        return self.send(content, agent=agent, options=options)

    def _advance(self, answer: Any) -> None:
        if answer.message_id is not None:
            self._parent_message_id = answer.message_id

    def branch(self, message_id: int) -> Conversation:
        return Conversation(self._client, self.id, message_id, self._default_agent)

    def history(self, **kwargs: Any) -> list[ConversationMessage]:
        kwargs["options"] = with_sdk_operation(kwargs.get("options"), "conversation.history")
        detail = self._client.threads.describe(self.id, **kwargs)
        return [ConversationMessage(message) for message in (detail or {}).get("messages") or []]

    def rename(self, name: str, *, options: RequestOptionsLike = None) -> Any:
        return self._client.threads.update(
            self.id,
            thread_name=name,
            options=with_sdk_operation(options, "conversation.rename"),
        )

    def delete(self, *, options: RequestOptionsLike = None) -> None:
        self._client.threads.delete(self.id, options=with_sdk_operation(options, "conversation.delete"))


class AsyncConversation:
    """Asyncio twin of :class:`Conversation`."""

    def __init__(
        self,
        client: Any,
        conversation_id: int | str,
        parent: int | None = None,
        agent: AgentSpec | None = None,
    ) -> None:
        self._client = client
        self.id = conversation_id
        self._parent_message_id = parent
        self._default_agent = agent
        self._previous: AsyncTurn | None = None
        self._lock = asyncio.Lock()

    async def send(
        self,
        input: ConversationInput,
        *,
        agent: AgentSpec | None = None,
        options: RequestOptionsLike = None,
    ) -> AsyncTurn:
        async with self._lock:
            await _resolve_previous_turn_async(self._previous)
            kind, body, target = _request_body(self.id, self._parent_message_id, input, agent or self._default_agent)
            tagged = with_sdk_operation(
                options,
                "conversation.ask_coding_agent" if kind == "coding" else "conversation.ask",
            )
            if kind == "data" and "version" in target:
                raw = await self._client.agent.run_version(body, target=target, options=tagged)
            elif kind == "data":
                raw = await self._client.agent.run_data(body, target=target, options=tagged)
            elif kind == "coding":
                raw = await self._client.coding_agent.run(body, options=tagged)
            else:
                raw = await self._client.agent.run(body, options=tagged)
            if not isinstance(raw, AsyncBackgroundRun):
                raise TypeError("AsyncConversation.send expected a background run")
            turn = AsyncTurn(raw, on_result=self._advance)
            self._previous = turn
            return turn

    async def send_permission_decisions(
        self,
        decisions: list[PermissionDecision],
        *,
        agent: AgentSpec | None = None,
        options: RequestOptionsLike = None,
    ) -> AsyncTurn:
        """Async twin of :meth:`Conversation.send_permission_decisions`."""
        content = _permission_decision_content(decisions)
        return await self.send(
            content,
            agent=agent,
            options=options,
        )

    async def send_tool_results(
        self,
        results: list[tuple[ClientToolUse, Any]],
        *,
        agent: AgentSpec | None = None,
        options: RequestOptionsLike = None,
    ) -> AsyncTurn:
        """Async twin of :meth:`Conversation.send_tool_results`."""
        if not results:
            raise ValueError("results must not be empty")
        content: list[dict[str, Any]] = []
        for tool_use, result in results:
            if not isinstance(tool_use, ClientToolUse):
                raise TypeError("tool_use must be a ClientToolUse")
            result_content = (
                [{"type": "text", "text": result}] if isinstance(result, str) else [{"type": "json", "json": result}]
            )
            content.append(
                {
                    "type": "tool_result",
                    "tool_result": {
                        "tool_use_id": tool_use.tool_use_id,
                        "name": tool_use.name,
                        "status": "success",
                        "content": result_content,
                    },
                }
            )
        return await self.send(content, agent=agent, options=options)

    def _advance(self, answer: Any) -> None:
        if answer.message_id is not None:
            self._parent_message_id = answer.message_id

    def branch(self, message_id: int) -> AsyncConversation:
        return AsyncConversation(self._client, self.id, message_id, self._default_agent)

    async def history(self, **kwargs: Any) -> list[ConversationMessage]:
        kwargs["options"] = with_sdk_operation(kwargs.get("options"), "conversation.history")
        detail = await self._client.threads.describe(self.id, **kwargs)
        return [ConversationMessage(message) for message in (detail or {}).get("messages") or []]

    async def rename(self, name: str, *, options: RequestOptionsLike = None) -> Any:
        return await self._client.threads.update(
            self.id,
            thread_name=name,
            options=with_sdk_operation(options, "conversation.rename"),
        )

    async def delete(self, *, options: RequestOptionsLike = None) -> None:
        await self._client.threads.delete(self.id, options=with_sdk_operation(options, "conversation.delete"))


class ConversationsResource:
    def __init__(self, client: Any) -> None:
        self._client = client

    def create(self, *, agent: AgentSpec | None = None, **kwargs: Any) -> Conversation:
        kwargs["options"] = with_sdk_operation(kwargs.get("options"), "conversation.create")
        thread = self._client.threads.create(**kwargs)
        return Conversation(self._client, thread["thread_id"], agent=agent)

    def attach(
        self,
        conversation_id: int | str,
        *,
        message_id: int | None = None,
        agent: AgentSpec | None = None,
        options: RequestOptionsLike = None,
    ) -> Conversation:
        if message_id is None:
            detail = self._client.threads.describe(
                conversation_id,
                page_size=100,
                options=with_sdk_operation(options, "conversation.attach"),
            )
            message_id = _latest_assistant_id(detail)
        return Conversation(self._client, conversation_id, message_id, agent)


class AsyncConversationsResource:
    def __init__(self, client: Any) -> None:
        self._client = client

    async def create(self, *, agent: AgentSpec | None = None, **kwargs: Any) -> AsyncConversation:
        kwargs["options"] = with_sdk_operation(kwargs.get("options"), "conversation.create")
        thread = await self._client.threads.create(**kwargs)
        return AsyncConversation(self._client, thread["thread_id"], agent=agent)

    async def attach(
        self,
        conversation_id: int | str,
        *,
        message_id: int | None = None,
        agent: AgentSpec | None = None,
        options: RequestOptionsLike = None,
    ) -> AsyncConversation:
        if message_id is None:
            detail = await self._client.threads.describe(
                conversation_id,
                page_size=100,
                options=with_sdk_operation(options, "conversation.attach"),
            )
            message_id = _latest_assistant_id(detail)
        return AsyncConversation(self._client, conversation_id, message_id, agent)


def _resolve_previous_turn(previous: Turn | None) -> None:
    """Wait for the prior turn, and ignore a failure so the next send can run.

    ``_advance`` runs only after a successful result, so the parent message stays
    on the last assistant message that completed.

    Args:
        previous: The conversation's most recent turn, or ``None`` if nothing has been sent yet.
    """
    if previous is None:
        return
    try:
        previous.result()
    except Exception:
        return


async def _resolve_previous_turn_async(previous: AsyncTurn | None) -> None:
    """Async twin of :func:`_resolve_previous_turn`."""
    if previous is None:
        return
    try:
        await previous.result()
    except Exception:
        return


def _latest_assistant_id(detail: Any) -> int | None:
    for message in (detail or {}).get("messages") or []:
        if message.get("role") == "assistant" and isinstance(message.get("message_id"), int):
            return cast(int, message["message_id"])
    return None


__all__ = [
    "AgentSpec",
    "AsyncConversation",
    "AsyncConversationsResource",
    "Conversation",
    "ConversationInput",
    "ConversationMessage",
    "CodingAgentSpec",
    "DataAgentSpec",
    "InlineAgentSpec",
    "ConversationsResource",
]
