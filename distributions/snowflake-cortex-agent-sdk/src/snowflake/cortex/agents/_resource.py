"""Resource base classes.

Every resource comes in three flavours built from one implementation:

* the sync resource (``client.threads``)
* the async resource (``client.threads`` on an async client)
* a raw-response variant (``client.threads.with_raw_response``) that returns
  :class:`~snowflake.cortex.agents.api_response.APIResponse` — body plus headers, status,
  and ``retries_taken`` — instead of just the parsed body

The raw-response variant is the *same class* with ``_raw=True``, rather than a
hand-written wrapper per method. Methods route their HTTP call through
:meth:`_SyncResource._request`, which returns the ``APIResponse`` when ``_raw`` is
set; the handful of methods that post-process a body into a view or a page check
:attr:`_raw` and hand the response back untouched.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, TypeVar

from ._request_options import RequestOptionsLike
from .api_response import APIResponse

if TYPE_CHECKING:
    from .client import AsyncCortexAgentClient, CortexAgentClient

_SyncT = TypeVar("_SyncT", bound="_SyncResource")
_AsyncT = TypeVar("_AsyncT", bound="_AsyncResource")


class _SyncResource:
    """Base for resources on :class:`~snowflake.cortex.agents.CortexAgentClient`."""

    def __init__(self, client: CortexAgentClient, *, raw: bool = False) -> None:
        self._client = client
        self._raw = raw

    @property
    def with_raw_response(self: _SyncT) -> _SyncT:
        """The same resource, returning ``APIResponse`` instead of parsed bodies.

        ``APIResponse`` carries ``.response_body``, ``.headers``, ``.status_code``,
        ``.request_id``, and ``.retries_taken``::

            response = client.threads.with_raw_response.list()
            response.request_id
            response.response_body

        Streaming methods are unaffected — an ``AgentRunStream`` already exposes
        ``.response`` and ``.request_id``.

        Returns:
            A new resource of the same type that returns ``APIResponse`` objects.
        """
        return type(self)(self._client, raw=True)

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json_body: Any = None,
        options: RequestOptionsLike = None,
        accepted_statuses: frozenset[int] = frozenset(),
    ) -> Any:
        result = self._client.request_with_response(
            method,
            path,
            params=params,
            json_body=json_body,
            options=options,
            accepted_statuses=accepted_statuses,
        )
        return result if self._raw else result.response_body


class _AsyncResource:
    """Base for resources on :class:`~snowflake.cortex.agents.AsyncCortexAgentClient`."""

    def __init__(self, client: AsyncCortexAgentClient, *, raw: bool = False) -> None:
        self._client = client
        self._raw = raw

    @property
    def with_raw_response(self: _AsyncT) -> _AsyncT:
        """The same resource, returning ``APIResponse`` instead of parsed bodies."""
        return type(self)(self._client, raw=True)

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json_body: Any = None,
        options: RequestOptionsLike = None,
        accepted_statuses: frozenset[int] = frozenset(),
    ) -> Any:
        result = await self._client.request_with_response(
            method,
            path,
            params=params,
            json_body=json_body,
            options=options,
            accepted_statuses=accepted_statuses,
        )
        return result if self._raw else result.response_body


def unwrap(value: Any) -> Any:
    """The parsed body, whether ``value`` is one or an :class:`APIResponse`."""
    return value.response_body if isinstance(value, APIResponse) else value


__all__ = ["_AsyncResource", "_SyncResource", "unwrap"]
