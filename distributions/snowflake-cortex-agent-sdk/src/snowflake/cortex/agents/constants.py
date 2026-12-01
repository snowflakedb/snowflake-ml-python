"""Discriminator constants for SSE events and message content items.

Two namespaces:

* :class:`EventType` — values of ``event["event"]`` on the SSE wire.
* :class:`ContentType` — values of ``item["type"]`` inside
  ``AgentResponse.content`` / ``Message.content``.

Both are plain string constants (not ``Enum``), so they compare and format
exactly like the strings the server sends::

    if event["event"] == EventType.RESPONSE_TEXT_DELTA:
        ...
"""

from __future__ import annotations

from typing import Final, Literal


class EventType:
    """SSE event names emitted by the v2 agent run endpoints."""

    RESPONSE: Final = "response"
    RESPONSE_TEXT: Final = "response.text"
    RESPONSE_TEXT_DELTA: Final = "response.text.delta"
    RESPONSE_TEXT_ANNOTATION: Final = "response.text.annotation"
    RESPONSE_THINKING: Final = "response.thinking"
    RESPONSE_THINKING_DELTA: Final = "response.thinking.delta"
    RESPONSE_TOOL_USE: Final = "response.tool_use"
    RESPONSE_TOOL_RESULT: Final = "response.tool_result"
    RESPONSE_SUMMARIZATION: Final = "response.summarization"
    RESPONSE_TOOL_RESULT_STATUS: Final = "response.tool_result.status"
    RESPONSE_TOOL_USE_STATUS: Final = "response.tool_use.status"
    RESPONSE_TOOL_RESULT_ANALYST_DELTA: Final = "response.tool_result.analyst.delta"
    RESPONSE_TOOL_RESULT_SQL_EXPLANATION_DELTA: Final = "response.tool_result.sql_explanation.delta"
    RESPONSE_TABLE: Final = "response.table"
    RESPONSE_CHART: Final = "response.chart"
    RESPONSE_STATUS: Final = "response.status"
    RESPONSE_ASSET: Final = "response.asset"
    RESPONSE_WARNING: Final = "response.warning"
    RESPONSE_SUBAGENT_EVENT: Final = "response.subagent.event"
    RESPONSE_IO_GUARDRAILS: Final = "response.io_guardrails"
    RESPONSE_SUGGESTED_QUERIES: Final = "response.suggested_queries"
    ERROR: Final = "error"
    METADATA: Final = "metadata"
    EXECUTION_TRACE: Final = "execution_trace"
    DEBUG_DELTA: Final = "debug.delta"


EventTypeName = Literal[
    "response",
    "response.text",
    "response.text.delta",
    "response.text.annotation",
    "response.thinking",
    "response.thinking.delta",
    "response.tool_use",
    "response.tool_result",
    "response.summarization",
    "response.tool_result.status",
    "response.tool_use.status",
    "response.tool_result.analyst.delta",
    "response.tool_result.sql_explanation.delta",
    "response.table",
    "response.chart",
    "response.status",
    "response.asset",
    "response.warning",
    "response.subagent.event",
    "response.io_guardrails",
    "response.suggested_queries",
    "error",
    "metadata",
    "execution_trace",
    "debug.delta",
]

ALL_EVENT_TYPES: Final[frozenset[str]] = frozenset(
    v for k, v in vars(EventType).items() if not k.startswith("_") and isinstance(v, str)
)


class ContentType:
    """Discriminator values for ``MessageContentItem.type``.

    These are the items inside ``AgentResponse.content`` and
    ``Message.content``.
    """

    TEXT: Final = "text"
    THINKING: Final = "thinking"
    TOOL_USE: Final = "tool_use"
    TOOL_RESULT: Final = "tool_result"
    TOOL_RESULTS: Final = "tool_results"
    TABLE: Final = "table"
    CHART: Final = "chart"
    ASSET: Final = "asset"
    SUGGESTED_QUERIES: Final = "suggested_queries"
    IMAGE: Final = "image"
    DOCUMENT: Final = "document"
    PERMISSION_DECISION: Final = "permission_decision"
    ARTIFACT: Final = "artifact"
    ACTUAL_USER_MESSAGE: Final = "actual_user_message"


ContentTypeName = Literal[
    "text",
    "thinking",
    "tool_use",
    "tool_result",
    "tool_results",
    "table",
    "chart",
    "asset",
    "suggested_queries",
    "image",
    "document",
    "permission_decision",
    "artifact",
    "actual_user_message",
]

ALL_CONTENT_TYPES: Final[frozenset[str]] = frozenset(
    v for k, v in vars(ContentType).items() if not k.startswith("_") and isinstance(v, str)
)

__all__ = [
    "ALL_CONTENT_TYPES",
    "ALL_EVENT_TYPES",
    "ContentType",
    "ContentTypeName",
    "EventType",
    "EventTypeName",
]
