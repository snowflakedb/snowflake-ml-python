"""Resource namespaces hung off the clients."""

from __future__ import annotations

from .agent import AgentResource, AsyncAgentResource
from .automations import AsyncAutomationsResource, AutomationsResource
from .coding_agent import AsyncCodingAgentResource, CodingAgentResource
from .feedback import AsyncFeedbackResource, FeedbackResource
from .runs import AsyncRunsResource, RunsResource
from .threads import AsyncThreadsResource, ThreadsResource

__all__ = [
    "AsyncAutomationsResource",
    "AutomationsResource",
    "AgentResource",
    "AsyncAgentResource",
    "AsyncCodingAgentResource",
    "AsyncFeedbackResource",
    "AsyncRunsResource",
    "AsyncThreadsResource",
    "CodingAgentResource",
    "FeedbackResource",
    "RunsResource",
    "ThreadsResource",
]
