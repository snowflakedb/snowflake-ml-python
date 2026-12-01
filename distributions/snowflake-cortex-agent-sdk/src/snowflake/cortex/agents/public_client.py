"""Small customer-facing clients built on the direct API transport client."""

from __future__ import annotations

from typing import Any

from .client import (
    AsyncCortexAgentClient as AsyncApiCortexAgentClient,
    CortexAgentClient as ApiCortexAgentClient,
)
from .conversation import AsyncConversationsResource, ConversationsResource


class CortexAgentClient:
    """Synchronous Cortex Agent client focused on conversations and turns."""

    def __init__(self, **kwargs: Any) -> None:
        self._api = ApiCortexAgentClient(**kwargs)
        self.conversations = ConversationsResource(self._api)
        self.feedback = self._api.feedback
        self.automations = self._api.automations

    @property
    def is_closed(self) -> bool:
        return self._api.is_closed

    def close(self) -> None:
        self._api.close()

    def __enter__(self) -> CortexAgentClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class AsyncCortexAgentClient:
    """Asynchronous Cortex Agent client focused on conversations and turns."""

    def __init__(self, **kwargs: Any) -> None:
        self._api = AsyncApiCortexAgentClient(**kwargs)
        self.conversations = AsyncConversationsResource(self._api)
        self.feedback = self._api.feedback
        self.automations = self._api.automations

    @property
    def is_closed(self) -> bool:
        return self._api.is_closed

    async def close(self) -> None:
        await self._api.close()

    async def __aenter__(self) -> AsyncCortexAgentClient:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()


__all__ = ["AsyncCortexAgentClient", "CortexAgentClient"]
