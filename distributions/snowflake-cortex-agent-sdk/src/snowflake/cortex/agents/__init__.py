"""Snowflake Cortex Agent SDK (Python).

Sync::

    from snowflake.cortex.agents import AgentResponse, Conversation, CortexAgentClient, Turn

    client = CortexAgentClient(account="myacct", auth="<pat>")
    conversation: Conversation = client.conversations.create(
        origin_application="cortex_agent_sdk", agent={"type": "inline", "spec": {}}
    )
    turn: Turn = conversation.send("What is Snowflake Arctic?")
    answer: AgentResponse = turn.result()
    print(answer.text)

Async::

    import asyncio
    from snowflake.cortex.agents import AsyncConversation, AsyncCortexAgentClient

    async def main():
        async with AsyncCortexAgentClient(account="myacct", auth="<pat>") as client:
            conversation: AsyncConversation = await client.conversations.create(
                origin_application="cortex_agent_sdk", agent={"type": "inline", "spec": {}}
            )
            turn: AsyncTurn = await conversation.send("What is Snowflake Arctic?")
            answer: AgentResponse = await turn.result()
            print(answer.text)

    asyncio.run(main())

Start with ``docs/01-getting-started.md``.
"""

from __future__ import annotations

from ._request_options import RequestOptions
from ._transport import AuthRefreshContext, RetryPolicy
from ._version import __title__, __version__
from .auth import (
    Authenticator,
    CallableAuth,
    KeyPairJwtAuth,
    OAuthAuth,
    PatAuth,
    SnowflakeSessionTokenAuth,
    SnowflakeTokenAuth,
    SnowflakeTokenType,
)
from .conversation import (
    AgentSpec,
    AsyncConversation,
    CodingAgentSpec,
    Conversation,
    ConversationInput,
    ConversationMessage,
    DataAgentSpec,
    InlineAgentSpec,
    PermissionDecision,
)
from .errors import (
    APIConnectionAbortedError,
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    AuthRefreshFailureContext,
    BadRequestError,
    ConflictError,
    CortexAgentAPIError,
    CortexAgentError,
    InternalServerError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
    UnprocessableEntityError,
)
from .public_client import AsyncCortexAgentClient, CortexAgentClient
from .resources.automations import AutomationResult, AutomationWaitTimeoutError
from .turn import AsyncTurn, ClientToolUse, PermissionRequest, Turn
from .views.agent_response import AgentResponseView as AgentResponse

__all__ = [
    "AutomationResult",
    "AutomationWaitTimeoutError",
    # Core clients + config
    "AgentSpec",
    "AgentResponse",
    "AuthRefreshContext",
    "AsyncConversation",
    "AsyncCortexAgentClient",
    "AsyncTurn",
    "Conversation",
    "ConversationInput",
    "ConversationMessage",
    "CodingAgentSpec",
    "ClientToolUse",
    "DataAgentSpec",
    "InlineAgentSpec",
    "CortexAgentClient",
    "RequestOptions",
    "RetryPolicy",
    "Turn",
    # Auth
    "Authenticator",
    "CallableAuth",
    "KeyPairJwtAuth",
    "OAuthAuth",
    "PatAuth",
    "PermissionRequest",
    "PermissionDecision",
    "SnowflakeSessionTokenAuth",
    "SnowflakeTokenAuth",
    "SnowflakeTokenType",
    # Errors
    "APIConnectionAbortedError",
    "APIConnectionError",
    "APIStatusError",
    "APITimeoutError",
    "AuthRefreshFailureContext",
    "AuthenticationError",
    "BadRequestError",
    "ConflictError",
    "CortexAgentAPIError",
    "CortexAgentError",
    "InternalServerError",
    "NotFoundError",
    "PermissionDeniedError",
    "RateLimitError",
    "UnprocessableEntityError",
    # Metadata
    "__title__",
    "__version__",
]
