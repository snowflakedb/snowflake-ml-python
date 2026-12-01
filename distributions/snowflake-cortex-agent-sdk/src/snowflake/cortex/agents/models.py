"""Public re-exports of the generated Pydantic v2 request/response models.

Importing from ``snowflake.cortex.agents.models`` picks a canonical class from the
per-endpoint generated modules under ``snowflake.cortex.agents._generated``. The
generated modules re-declare shared schemas (``Message``,
``CommonAgentRequest``, ...) once per spec file, so one authoritative name is
aliased for each.

Use these when you want autocomplete and Pydantic validation on request
bodies::

    from snowflake.cortex.agents import CortexAgentClient
    from snowflake.cortex.agents.models import AgentRunRequest

    body = AgentRunRequest(
        models={"orchestration": "auto"},
        messages=[{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
    )
    for event in client.agent.run(body):
        ...

Every body-accepting SDK method also accepts a plain ``dict[str, Any]`` if you
prefer to build the payload by hand — which is the escape hatch when the
vendored spec has not caught up to the server.

## Validating events

Events arrive as flat dicts (see
:mod:`snowflake.cortex.agents.streaming.parser`). The ``*EventData`` models match that
flat shape, so :func:`event_model_for` gives you the right class to validate
with::

    model = event_model_for(event["event"])
    if model is not None:
        typed = model.model_validate(event)

Note the ``*Event`` classes (``TextEvent``, ``MetadataEvent``, ...) model the
*spec's* ``{event, data: {...}}`` envelope, which the server does **not** send.
Prefer the ``*EventData`` variants for anything read off the wire.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from ._generated.data_agent import (
    AgentModels,
    AgentOrchestration,
    AgentResponse,
    AsyncAgentResponse,
    Chart,
    CortexAgentCore,
    CortexAgentCreateRequest,
    CortexAgentUpdateRequest,
    DataAgentRunRequest as DataAgentRunRequest,
    DescribeAsResourceAgentResponse,
    JSONContent,
    McpConfig,
    McpServerSpec,
    McpServerWrapper,
    RichText,
    SampleQuestion,
    SendFeedbackRequest,
    ShowAsResourceAgentResponse,
    SkillChoice,
    SuccessAcceptedResponse,
    Table,
)
from ._generated.events import (
    ActualUserMessageContentItem,
    AgentConfiguration,
    AgentInstructions,
    AgentProfile,
    AnalystToolResource,
    AnalystToolResultDeltaEvent,
    AnalystToolResultDeltaEventData,
    ArtifactContentItem,
    ArtifactReference,
    AssetContent,
    AssetContentItem,
    AssetEvent,
    AssetEventData,
    BackgroundAgentRunResponse,
    BaseSSEData,
    BudgetConfig,
    CancelAgentRunResponse,
    ChartContent,
    ChartContentItem,
    ChartEvent,
    ChartEventData,
    ContentItemEvent,
    CortexAnalystSuggestionDelta,
    CortexAnalystToolResultDelta,
    CortexSearchCitation,
    CreateAgentRequest,
    DebugDeltaEvent,
    DebugDeltaEventData,
    DocumentContentItem,
    DocumentSource,
    ErrorEvent,
    ErrorEventData,
    ErrorResponse,
    ExecutionEnvironment,
    ExecutionTraceEvent,
    ExecutionTraceEventData,
    FileSource,
    GenericToolResource,
    Identifier,
    ImageContentItem,
    ImageData,
    InputTokens,
    IOGuardrailsEvent,
    IOGuardrailsEventData,
    LiteAgentRunRequest,
    Message,
    MessageError,
    MessageTags,
    Metadata,
    MetadataEvent,
    MetadataEventData,
    ModelConfig,
    OrchestrationConfig,
    OutputTokens,
    PermissionDecision,
    PermissionDecisionContentItem,
    ResponseEvent,
    ResponseEventData,
    ResponseMetadata,
    ResponseTextAnnotationEvent,
    ResponseTextAnnotationEventData,
    ResultSet,
    ResultSetMetaData,
    RowType,
    RunRequestCommon,
    SearchToolResource,
    ServerSentEvent,
    SkillSource,
    SkillWrapper,
    SqlClassification,
    SqlExplanationToolResultDelta,
    SqlExplanationToolResultDeltaContentItem,
    SqlExplanationToolResultDeltaEvent,
    SqlExplanationToolResultDeltaEventData,
    StatusEvent,
    StatusEventData,
    SubagentEvent,
    SubagentEventData,
    SubagentEventFields,
    SuccessResponse,
    SuggestedQueriesContent,
    SuggestedQueriesContentItem,
    SuggestedQueriesEvent,
    SuggestedQueriesEventData,
    SuggestedQuery,
    SummarizationEvent,
    SummarizationEventData,
    TableContent,
    TableContentItem,
    TableEvent,
    TableEventData,
    TextContent,
    TextContentItem,
    TextDeltaContentItem,
    TextDeltaEvent,
    TextDeltaEventData,
    TextEvent,
    TextEventData,
    ThinkingContent,
    ThinkingContentItem,
    ThinkingDeltaContentItem,
    ThinkingDeltaEvent,
    ThinkingDeltaEventData,
    ThinkingEvent,
    ThinkingEventData,
    TokensConsumed,
    Tool,
    ToolBindingValue,
    ToolChoice,
    ToolClassification,
    ToolClassificationBashFacts,
    ToolClassificationBashSubCommand,
    ToolClassificationSql,
    ToolInputSchema,
    ToolResult,
    ToolResultContentDocument,
    ToolResultContentImage,
    ToolResultContentItem,
    ToolResultContentJSON,
    ToolResultContentText,
    ToolResultEvent,
    ToolResultEventData,
    ToolResultsContentItem,
    ToolResultStatusEvent,
    ToolResultStatusEventData,
    ToolSpec,
    ToolUse,
    ToolUseContentItem,
    ToolUseEvent,
    ToolUseEventData,
    ToolUsePermission,
    ToolUseStatusEvent,
    ToolUseStatusEventData,
    UpdateAgentRequest,
    UsageLimit,
    UsageMetadata,
    VariableValue,
    Warning as WarningSchema,
    WarningEvent,
    WarningEventData,
    WebSearchCitation,
    WebSearchToolResource,
)
from ._generated.lite_agent import AgentRunRequest, AnalystResource, SearchResource
from ._generated.threads import (
    AgentInfo,
    DescribeThreadsResponse,
    Message as ThreadMessage,
    SearchThreadsRequest,
    SearchThreadsResponse,
    ThreadMetadata,
    UpdateThreadRequest,
)
from .constants import EventType

#: ``event["event"]`` -> the flat Pydantic model matching what the server sends.
EVENT_DATA_MODELS: dict[str, type[BaseModel]] = {
    EventType.RESPONSE: ResponseEventData,
    EventType.RESPONSE_TEXT: TextEventData,
    EventType.RESPONSE_TEXT_DELTA: TextDeltaEventData,
    EventType.RESPONSE_TEXT_ANNOTATION: ResponseTextAnnotationEventData,
    EventType.RESPONSE_THINKING: ThinkingEventData,
    EventType.RESPONSE_THINKING_DELTA: ThinkingDeltaEventData,
    EventType.RESPONSE_TOOL_USE: ToolUseEventData,
    EventType.RESPONSE_TOOL_RESULT: ToolResultEventData,
    EventType.RESPONSE_SUMMARIZATION: SummarizationEventData,
    EventType.RESPONSE_TOOL_RESULT_STATUS: ToolResultStatusEventData,
    EventType.RESPONSE_TOOL_USE_STATUS: ToolUseStatusEventData,
    EventType.RESPONSE_TOOL_RESULT_ANALYST_DELTA: AnalystToolResultDeltaEventData,
    EventType.RESPONSE_TOOL_RESULT_SQL_EXPLANATION_DELTA: (SqlExplanationToolResultDeltaEventData),
    EventType.RESPONSE_TABLE: TableEventData,
    EventType.RESPONSE_CHART: ChartEventData,
    EventType.RESPONSE_STATUS: StatusEventData,
    EventType.RESPONSE_ASSET: AssetEventData,
    EventType.RESPONSE_WARNING: WarningEventData,
    EventType.RESPONSE_SUBAGENT_EVENT: SubagentEventData,
    EventType.RESPONSE_IO_GUARDRAILS: IOGuardrailsEventData,
    EventType.RESPONSE_SUGGESTED_QUERIES: SuggestedQueriesEventData,
    EventType.ERROR: ErrorEventData,
    EventType.METADATA: MetadataEventData,
    EventType.EXECUTION_TRACE: ExecutionTraceEventData,
    EventType.DEBUG_DELTA: DebugDeltaEventData,
}


def event_model_for(event_name: str | None) -> type[BaseModel] | None:
    """Return the flat model for an SSE event name, or ``None`` if unknown.

    Unknown names are expected: the server ships new event types ahead of the
    vendored spec, and callers should ignore what they do not recognize rather
    than fail.

    Args:
        event_name: SSE event name, or ``None`` when the event carried no name.

    Returns:
        The model class for ``event_name``, or ``None`` if the name is missing or not recognized.
    """
    if event_name is None:
        return None
    return EVENT_DATA_MODELS.get(event_name)


def parse_event(event: dict[str, Any]) -> BaseModel | dict[str, Any]:
    """Validate one wire event into its model, or pass the dict through.

    Returns the original dict when the event type is not in the vendored spec,
    so this is safe to call on every event in a loop.

    Args:
        event: Decoded SSE event holding the event name and its data.

    Returns:
        The validated model instance, or ``event`` itself when its type is unknown.
    """
    model = event_model_for(event.get("event"))
    if model is None:
        return event
    return model.model_validate(event)


__all__ = [
    "EVENT_DATA_MODELS",
    "ActualUserMessageContentItem",
    "AgentConfiguration",
    "AgentInfo",
    "AgentInstructions",
    "AgentModels",
    "AgentOrchestration",
    "AgentProfile",
    "AgentResponse",
    "AgentRunRequest",
    "AnalystResource",
    "AnalystToolResource",
    "AnalystToolResultDeltaEvent",
    "AnalystToolResultDeltaEventData",
    "ArtifactContentItem",
    "ArtifactReference",
    "AssetContent",
    "AssetContentItem",
    "AssetEvent",
    "AssetEventData",
    "AsyncAgentResponse",
    "BackgroundAgentRunResponse",
    "BaseSSEData",
    "BudgetConfig",
    "CancelAgentRunResponse",
    "Chart",
    "ChartContent",
    "ChartContentItem",
    "ChartEvent",
    "ChartEventData",
    "ContentItemEvent",
    "CortexAgentCore",
    "CortexAgentCreateRequest",
    "CortexAgentUpdateRequest",
    "CortexAnalystSuggestionDelta",
    "CortexAnalystToolResultDelta",
    "CortexSearchCitation",
    "CreateAgentRequest",
    "DataAgentRunRequest",
    "DebugDeltaEvent",
    "DebugDeltaEventData",
    "DescribeAsResourceAgentResponse",
    "DescribeThreadsResponse",
    "DocumentContentItem",
    "DocumentSource",
    "ErrorEvent",
    "ErrorEventData",
    "ErrorResponse",
    "ExecutionEnvironment",
    "ExecutionTraceEvent",
    "ExecutionTraceEventData",
    "FileSource",
    "GenericToolResource",
    "IOGuardrailsEvent",
    "IOGuardrailsEventData",
    "Identifier",
    "ImageContentItem",
    "ImageData",
    "InputTokens",
    "JSONContent",
    "LiteAgentRunRequest",
    "McpConfig",
    "McpServerSpec",
    "McpServerWrapper",
    "Message",
    "MessageError",
    "MessageTags",
    "Metadata",
    "MetadataEvent",
    "MetadataEventData",
    "ModelConfig",
    "OrchestrationConfig",
    "OutputTokens",
    "PermissionDecision",
    "PermissionDecisionContentItem",
    "ResponseEvent",
    "ResponseEventData",
    "ResponseMetadata",
    "ResponseTextAnnotationEvent",
    "ResponseTextAnnotationEventData",
    "ResultSet",
    "ResultSetMetaData",
    "RichText",
    "RowType",
    "RunRequestCommon",
    "SampleQuestion",
    "SearchResource",
    "SearchThreadsRequest",
    "SearchThreadsResponse",
    "SearchToolResource",
    "SendFeedbackRequest",
    "ServerSentEvent",
    "ShowAsResourceAgentResponse",
    "SkillChoice",
    "SkillSource",
    "SkillWrapper",
    "SqlClassification",
    "SqlExplanationToolResultDelta",
    "SqlExplanationToolResultDeltaContentItem",
    "SqlExplanationToolResultDeltaEvent",
    "SqlExplanationToolResultDeltaEventData",
    "StatusEvent",
    "StatusEventData",
    "SubagentEvent",
    "SubagentEventData",
    "SubagentEventFields",
    "SuccessAcceptedResponse",
    "SuccessResponse",
    "SuggestedQueriesContent",
    "SuggestedQueriesContentItem",
    "SuggestedQueriesEvent",
    "SuggestedQueriesEventData",
    "SuggestedQuery",
    "SummarizationEvent",
    "SummarizationEventData",
    "Table",
    "TableContent",
    "TableContentItem",
    "TableEvent",
    "TableEventData",
    "TextContent",
    "TextContentItem",
    "TextDeltaContentItem",
    "TextDeltaEvent",
    "TextDeltaEventData",
    "TextEvent",
    "TextEventData",
    "ThinkingContent",
    "ThinkingContentItem",
    "ThinkingDeltaContentItem",
    "ThinkingDeltaEvent",
    "ThinkingDeltaEventData",
    "ThinkingEvent",
    "ThinkingEventData",
    "ThreadMessage",
    "ThreadMetadata",
    "TokensConsumed",
    "Tool",
    "ToolBindingValue",
    "ToolChoice",
    "ToolClassification",
    "ToolClassificationBashFacts",
    "ToolClassificationBashSubCommand",
    "ToolClassificationSql",
    "ToolInputSchema",
    "ToolResult",
    "ToolResultContentDocument",
    "ToolResultContentImage",
    "ToolResultContentItem",
    "ToolResultContentJSON",
    "ToolResultContentText",
    "ToolResultEvent",
    "ToolResultEventData",
    "ToolResultStatusEvent",
    "ToolResultStatusEventData",
    "ToolResultsContentItem",
    "ToolSpec",
    "ToolUse",
    "ToolUseContentItem",
    "ToolUseEvent",
    "ToolUseEventData",
    "ToolUsePermission",
    "ToolUseStatusEvent",
    "ToolUseStatusEventData",
    "UpdateAgentRequest",
    "UpdateThreadRequest",
    "UsageLimit",
    "UsageMetadata",
    "VariableValue",
    "WarningSchema",
    "WarningEvent",
    "WarningEventData",
    "WebSearchCitation",
    "WebSearchToolResource",
    "event_model_for",
    "parse_event",
]
