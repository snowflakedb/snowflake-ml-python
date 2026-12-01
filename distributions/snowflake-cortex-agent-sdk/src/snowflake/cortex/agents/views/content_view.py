"""Shared view over a ``MessageContentItem[]`` list.

The same content shape appears in two places:

* ``AgentResponse.content`` — non-streaming agent responses
* ``Message.message_payload["content"]`` — thread-persisted messages

:class:`MessageContentView` exposes one typed subset property per variant of
that discriminated union (14 of them), a ``text`` aggregate, and finder
helpers. Subclasses supply the raw list:

* :class:`~snowflake.cortex.agents.views.agent_response.AgentResponseView` wraps a
  runtime ``AgentResponse``
* :class:`~snowflake.cortex.agents.views.thread_message.ThreadMessageView` wraps a
  persisted thread ``Message``

Both expose identical content accessors, so a historical thread turn is
introspectable exactly like a fresh response.

Items are returned as raw dicts, matching what the wire delivered.
"""

from __future__ import annotations

import abc
from typing import Any

from ..constants import ContentType

ContentItem = dict[str, Any]


class MessageContentView(abc.ABC):
    """Read-only accessors over a list of message content items."""

    @property
    @abc.abstractmethod
    def content(self) -> list[ContentItem]:
        """The raw content items this view reads from."""

    # --- Typed content subsets (one per MessageContentItem variant) ---

    @property
    def texts(self) -> list[ContentItem]:
        """``type: "text"`` items — the assistant's prose."""
        return self._filter(ContentType.TEXT)

    @property
    def thinkings(self) -> list[ContentItem]:
        """``type: "thinking"`` items — extended-thinking blocks."""
        return self._filter(ContentType.THINKING)

    @property
    def tool_uses(self) -> list[ContentItem]:
        """``type: "tool_use"`` items — one per tool invocation."""
        return self._filter(ContentType.TOOL_USE)

    @property
    def tool_results(self) -> list[ContentItem]:
        """``type: "tool_result"`` items — one per tool response."""
        return self._filter(ContentType.TOOL_RESULT)

    @property
    def tool_results_aggregated(self) -> list[ContentItem]:
        """``type: "tool_results"`` items — the aggregated multi-result form."""
        return self._filter(ContentType.TOOL_RESULTS)

    @property
    def tables(self) -> list[ContentItem]:
        """``type: "table"`` items — query result sets."""
        return self._filter(ContentType.TABLE)

    @property
    def charts(self) -> list[ContentItem]:
        """``type: "chart"`` items — Vega-Lite chart specs."""
        return self._filter(ContentType.CHART)

    @property
    def assets(self) -> list[ContentItem]:
        """``type: "asset"`` items — files produced by the run."""
        return self._filter(ContentType.ASSET)

    @property
    def suggested_queries(self) -> list[ContentItem]:
        """``type: "suggested_queries"`` items — follow-up prompts."""
        return self._filter(ContentType.SUGGESTED_QUERIES)

    @property
    def images(self) -> list[ContentItem]:
        """``type: "image"`` items."""
        return self._filter(ContentType.IMAGE)

    @property
    def documents(self) -> list[ContentItem]:
        """``type: "document"`` items."""
        return self._filter(ContentType.DOCUMENT)

    @property
    def artifacts(self) -> list[ContentItem]:
        """``type: "artifact"`` items — shared-conversation references."""
        return self._filter(ContentType.ARTIFACT)

    @property
    def permission_decisions(self) -> list[ContentItem]:
        """``type: "permission_decision"`` items — allow/deny records."""
        return self._filter(ContentType.PERMISSION_DECISION)

    @property
    def actual_user_messages(self) -> list[ContentItem]:
        """``type: "actual_user_message"`` items."""
        return self._filter(ContentType.ACTUAL_USER_MESSAGE)

    # --- Aggregates / conveniences ---

    @property
    def text(self) -> str:
        """Every text item's ``text`` concatenated — the final assistant answer."""
        return "".join(item.get("text") or "" for item in self.texts)

    def find_tool_use(self, name: str | None = None) -> ContentItem | None:
        """First ``tool_use`` item, optionally filtered by tool name."""
        for item in self.tool_uses:
            if name is None or (item.get("tool_use") or {}).get("name") == name:
                return item
        return None

    def find_tool_result(self, name: str | None = None) -> ContentItem | None:
        """First ``tool_result`` item, optionally filtered by tool name."""
        for item in self.tool_results:
            if name is None or (item.get("tool_result") or {}).get("name") == name:
                return item
        return None

    def get_tool_uses_by_name(self, name: str) -> list[ContentItem]:
        """All ``tool_use`` items for a given tool name."""
        return [item for item in self.tool_uses if (item.get("tool_use") or {}).get("name") == name]

    def _filter(self, content_type: str) -> list[ContentItem]:
        return [item for item in self.content if item.get("type") == content_type]


__all__ = ["ContentItem", "MessageContentView"]
