"""Typed view over a message returned by ``client.threads.describe()``.

Exposes the same content accessors as
:class:`~snowflake.cortex.agents.views.agent_response.AgentResponseView`, plus
thread-specific fields (:attr:`message_id`, :attr:`parent_id`,
:attr:`created_on`) and — for assistant turns — the persisted per-turn
metadata (:attr:`status`, :attr:`schema_version`, :attr:`tags`).

The persisted content is byte-identical to a streaming or non-streaming
response's ``content``, so any historical turn is introspectable exactly like a
fresh response::

    detail = client.threads.describe(thread_id)
    for message in detail["messages"]:
        view = ThreadMessageView(message)
        print(f"{view.role}: {view.text}")
        for tool_use in view.tool_uses:
            print("  tool:", tool_use["tool_use"]["name"])
"""

from __future__ import annotations

import json
from typing import Any

from ..errors import CortexAgentError
from .content_view import ContentItem, MessageContentView

#: The thread-persisted message shape. Distinct from the runtime ``Message``:
#: this one carries ``message_id`` plus a JSON-serialized ``message_payload``,
#: not inline ``content``.
ThreadMessage = dict[str, Any]


class ThreadMessageView(MessageContentView):
    """View over one persisted thread message."""

    def __init__(self, raw: ThreadMessage) -> None:
        self.raw = raw
        payload = raw.get("message_payload")
        if isinstance(payload, str):
            try:
                parsed = json.loads(payload)
            except json.JSONDecodeError as exc:
                raise CortexAgentError(
                    f"ThreadMessageView: message_payload is not valid JSON " f"(message_id={raw.get('message_id')})"
                ) from exc
        elif isinstance(payload, dict):
            # Tolerated: some transports hand back an already-decoded payload.
            parsed = payload
        else:
            raise CortexAgentError(
                f"ThreadMessageView: message_payload missing or of unexpected type "
                f"{type(payload).__name__} (message_id={raw.get('message_id')})"
            )
        if not isinstance(parsed.get("content"), list):
            parsed["content"] = []
        self._parsed: dict[str, Any] = parsed

    # From the parsed payload

    @property
    def role(self) -> str:
        """``"user"`` or ``"assistant"``."""
        return self._parsed.get("role") or self.raw.get("role") or ""

    @property
    def content(self) -> list[ContentItem]:
        content: list[ContentItem] = self._parsed["content"]
        return content

    # From the outer thread storage wrapper

    @property
    def message_id(self) -> int:
        """Server-assigned message id. Use as ``parent_message_id`` to reply."""
        message_id: int = self.raw["message_id"]
        return message_id

    @property
    def parent_id(self) -> int | None:
        """The message this one replies to, if any."""
        return self.raw.get("parent_id")

    @property
    def created_on(self) -> int | None:
        """Creation time in milliseconds since the UNIX epoch."""
        return self.raw.get("created_on")

    @property
    def request_id(self) -> str | None:
        """Snowflake request ID of the run that produced this message."""
        return self.raw.get("request_id")

    @property
    def message_type(self) -> str | None:
        """``"conversation"`` or ``"compaction"``, when message-type filtering is on."""
        return self.raw.get("message_type")

    @property
    def artifact_id(self) -> str | None:
        """External UUID of the shared-conversation artifact this came from."""
        return self.raw.get("artifact_id")

    # Assistant-only extras (absent on user messages)

    @property
    def status(self) -> str | None:
        """Terminal status recorded for an assistant turn."""
        return self._parsed.get("status")

    @property
    def schema_version(self) -> str | None:
        """Payload schema version the server wrote this turn with."""
        return self._parsed.get("schema_version")

    @property
    def tags(self) -> dict[str, Any] | None:
        """Per-turn tags (model used, token counts, and similar)."""
        return self._parsed.get("tags")


__all__ = ["ThreadMessage", "ThreadMessageView"]
