"""The two clients: :class:`CortexAgentClient` and :class:`AsyncCortexAgentClient`.

Both expose the same resource namespaces and the same methods; the async one
returns awaitables and async iterators.

=======================  ======================================================
``client.agent``         run an agent (lite / data / versioned) + data-agent CRUD
``client.coding_agent``  coding-agent runs (``code_toolset_all`` sandbox)
``client.runs``          act on an existing run: stream, resume, cancel
``client.threads``       thread CRUD, paginated listing, search
``client.feedback``      thumbs-up / thumbs-down on a data-agent response
``client.automations``   scheduled agent tasks in the personal database
=======================  ======================================================

    from snowflake.cortex.agents import CortexAgentClient

    with CortexAgentClient(account="myaccount", auth="<pat>") as client:
        print(client.agent.stream({"messages": [...]}).final_text())

    from snowflake.cortex.agents import AsyncCortexAgentClient

    async with AsyncCortexAgentClient(account="myaccount", auth="<pat>") as client:
        print(await client.agent.stream({"messages": [...]}).final_text())

Transport, retries, and option merging live in
:mod:`snowflake.cortex.agents._base_client`, shared by both, so the two cannot drift.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import httpx

from ._base_client import AsyncAPIClient, SyncAPIClient
from ._constants import DEFAULT_MAX_RETRIES
from ._transport import AuthRefreshContext, RetryPolicy, normalize_retry_policy
from ._types import NotGiven, is_given, not_given
from .api_response import APIResponse, ResponseCarrier
from .auth import Authenticator

if TYPE_CHECKING:
    from .resources.agent import AgentResource, AsyncAgentResource
    from .resources.automations import AsyncAutomationsResource, AutomationsResource
    from .resources.coding_agent import AsyncCodingAgentResource, CodingAgentResource
    from .resources.feedback import AsyncFeedbackResource, FeedbackResource
    from .resources.runs import AsyncRunsResource, RunsResource
    from .resources.threads import AsyncThreadsResource, ThreadsResource

_CLIENT_DOC = """
Args:
    account: The ``<account>`` in ``https://<account>.snowflakecomputing.com``.
        Either ``account`` or ``base_url`` is required. Account identifiers that
        contain ``_`` are normalized to Snowflake's hyphenated host form when
        the SDK derives this URL.
    base_url: Full base URL (a regional host, a preprod deployment, or a proxy).
        Takes precedence over ``account``.
    auth: A PAT string, a zero-arg callable returning a token, or an
        :class:`~snowflake.cortex.agents.auth.Authenticator`. Called for every request
        attempt, including retries and auth-refresh replays.
    timeout: Request timeout. Defaults to 10 minutes total with a 5-second
        connect timeout — agent runs that call tools routinely exceed a minute.
        Streaming calls use it for connect/write only. ``stream_read_timeout``
        bounds the gap between SSE chunks and defaults to 10 minutes. Pass
        ``None`` to wait indefinitely.
    retry_policy: Default transport retry policy. A 503 or 429 (refused before
        it was handled) is retried for every request, streaming ``agent:run``
        included, up to ``max_retries``. Other failures are retried
        automatically only for retry-safe reads (``GET`` / ``HEAD`` /
        ``OPTIONS``); mutating requests opt in per call via
        ``options={"retry_policy": ...}``. A 502 / 504 is never retried for a
        mutating or streaming request.
    max_retries: Shorthand for ``retry_policy={"max_retries": ...}``.
    refresh_auth: Called after a 401, a 403 carrying a known expired-session
        code, or a legacy 200 JSON expired-session envelope, before the client
        asks ``auth`` for headers again and replays the same request.
    auth_refresh_max_retries: Maximum number of auth-refresh replays per request.
        Defaults to one replay.
    default_headers: Headers added to every request.
    partner_application: Exact Connection String Identifier registered in the
        Snowflake Partner Network. Used as the request User-Agent for partner
        consumption attribution.
    default_query: Query parameters added to every request.
    http_client: Bring your own transport (proxy, mTLS, test double). When
        passed, the caller owns its lifecycle and ``close()`` is a no-op.
"""


class CortexAgentClient(SyncAPIClient):
    __doc__ = f"""Synchronous client for the Snowflake Cortex Agent REST API.
{_CLIENT_DOC}"""

    agent: AgentResource
    coding_agent: CodingAgentResource
    runs: RunsResource
    threads: ThreadsResource
    feedback: FeedbackResource
    automations: AutomationsResource

    def __init__(
        self,
        *,
        account: str | None = None,
        base_url: str | None = None,
        auth: str | Authenticator | Any,
        timeout: float | httpx.Timeout | None | NotGiven = not_given,
        stream_read_timeout: float | None | NotGiven = not_given,
        retry_policy: RetryPolicy | Mapping[str, Any] | None = None,
        max_retries: int | None = None,
        refresh_auth: Callable[[AuthRefreshContext], None] | None = None,
        auth_refresh_max_retries: int = 1,
        default_headers: Mapping[str, str] | None = None,
        default_query: Mapping[str, Any] | None = None,
        partner_application: str | None = None,
        sdk_surface: str = "agent",
        http_client: httpx.Client | None = None,
    ) -> None:
        super().__init__(
            account=account,
            base_url=base_url,
            auth=auth,
            timeout=timeout,
            stream_read_timeout=stream_read_timeout,
            retry_policy=_resolve_client_retry_policy(retry_policy, max_retries),
            refresh_auth=refresh_auth,
            auth_refresh_max_retries=auth_refresh_max_retries,
            default_headers=default_headers,
            default_query=default_query,
            partner_application=partner_application,
            sdk_surface=sdk_surface,
        )
        self._http = http_client or httpx.Client(timeout=self.timeout)
        self._owns_http = http_client is None

        # Imported here rather than at module scope to avoid a circular import.
        from .resources.agent import AgentResource
        from .resources.automations import AutomationsResource
        from .resources.coding_agent import CodingAgentResource
        from .resources.feedback import FeedbackResource
        from .resources.runs import RunsResource
        from .resources.threads import ThreadsResource

        self.agent = AgentResource(self)
        self.coding_agent = CodingAgentResource(self)
        self.runs = RunsResource(self)
        self.threads = ThreadsResource(self)
        self.feedback = FeedbackResource(self)
        self.automations = AutomationsResource(self)

    # ---- lifecycle -----------------------------------------------------------

    @property
    def is_closed(self) -> bool:
        return self._http.is_closed

    def close(self) -> None:
        """Close the underlying transport, unless the caller supplied it."""
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> CortexAgentClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # ---- derived clients -----------------------------------------------------

    def copy(
        self,
        *,
        base_url: str | None = None,
        auth: str | Authenticator | Any | NotGiven = not_given,
        timeout: float | httpx.Timeout | None | NotGiven = not_given,
        stream_read_timeout: float | None | NotGiven = not_given,
        retry_policy: RetryPolicy | Mapping[str, Any] | None | NotGiven = not_given,
        max_retries: int | NotGiven = not_given,
        refresh_auth: Callable[[AuthRefreshContext], None] | NotGiven = not_given,
        auth_refresh_max_retries: int | NotGiven = not_given,
        default_headers: Mapping[str, str] | None = None,
        set_default_headers: Mapping[str, str] | None = None,
        default_query: Mapping[str, Any] | None = None,
        set_default_query: Mapping[str, Any] | None = None,
        http_client: httpx.Client | None = None,
    ) -> CortexAgentClient:
        """A new client with the same config, selectively overridden.

        ``default_headers`` merges over the current defaults; the
        ``set_default_*`` forms replace them outright. Passing both of a pair is
        an error.

        The derived client shares the transport, so closing either closes both.

        Args:
            base_url: Replacement base URL.
            auth: Replacement PAT string, token callable or
                :class:`~snowflake.cortex.agents.auth.Authenticator`.
            timeout: Replacement request timeout; ``None`` waits indefinitely.
            stream_read_timeout: Replacement maximum gap in seconds between SSE chunks; ``None`` disables it.
            retry_policy: Replacement default transport retry policy.
            max_retries: Shorthand for ``retry_policy={"max_retries": ...}``. Cannot be combined with a
                ``retry_policy`` that sets ``max_retries``.
            refresh_auth: Replacement callback invoked after an expired-session response, before the request
                is replayed.
            auth_refresh_max_retries: Replacement maximum number of auth-refresh replays per request.
            default_headers: Headers merged over the current default headers.
            set_default_headers: Headers that replace the current default headers outright.
            default_query: Query parameters merged over the current default query parameters.
            set_default_query: Query parameters that replace the current default query parameters outright.
            http_client: Transport for the new client. Defaults to the transport of this client.

        Returns:
            A new client with the given overrides applied, using this client's transport unless
            ``http_client`` is given.
        """
        kwargs = _copy_kwargs(
            self,
            base_url=base_url,
            auth=auth,
            timeout=timeout,
            stream_read_timeout=stream_read_timeout,
            retry_policy=retry_policy,
            max_retries=max_retries,
            refresh_auth=refresh_auth,
            auth_refresh_max_retries=auth_refresh_max_retries,
            default_headers=default_headers,
            set_default_headers=set_default_headers,
            default_query=default_query,
            set_default_query=set_default_query,
        )
        derived = CortexAgentClient(**kwargs, http_client=http_client or self._http)
        # A derived client never owns a transport it did not create.
        derived._owns_http = False
        return derived

    #: ``client.with_options(timeout=10).agent.run(...)``
    with_options = copy

    @property
    def with_raw_response(self) -> RawResponseClient:
        """Resource namespaces that return :class:`APIResponse` instead of parsed data.

        Use it to reach response headers and status without dropping to
        :meth:`request_with_response`::

            response = client.threads.with_raw_response.list()
            response.request_id
            response.response_body

        Returns:
            A namespace exposing every resource of this client in its raw-response form.
        """
        return RawResponseClient(self)


class AsyncCortexAgentClient(AsyncAPIClient):
    __doc__ = f"""Asynchronous client for the Snowflake Cortex Agent REST API.

Every method mirrors :class:`CortexAgentClient`, awaited. Cancellation is native
task cancellation — ``options={{"cancel": ...}}`` is sync-only.
{_CLIENT_DOC}"""

    agent: AsyncAgentResource
    coding_agent: AsyncCodingAgentResource
    runs: AsyncRunsResource
    threads: AsyncThreadsResource
    feedback: AsyncFeedbackResource
    automations: AsyncAutomationsResource

    def __init__(
        self,
        *,
        account: str | None = None,
        base_url: str | None = None,
        auth: str | Authenticator | Any,
        timeout: float | httpx.Timeout | None | NotGiven = not_given,
        stream_read_timeout: float | None | NotGiven = not_given,
        retry_policy: RetryPolicy | Mapping[str, Any] | None = None,
        max_retries: int | None = None,
        refresh_auth: Callable[[AuthRefreshContext], Any] | None = None,
        auth_refresh_max_retries: int = 1,
        default_headers: Mapping[str, str] | None = None,
        default_query: Mapping[str, Any] | None = None,
        partner_application: str | None = None,
        sdk_surface: str = "agent",
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            account=account,
            base_url=base_url,
            auth=auth,
            timeout=timeout,
            stream_read_timeout=stream_read_timeout,
            retry_policy=_resolve_client_retry_policy(retry_policy, max_retries),
            refresh_auth=refresh_auth,
            auth_refresh_max_retries=auth_refresh_max_retries,
            default_headers=default_headers,
            default_query=default_query,
            partner_application=partner_application,
            sdk_surface=sdk_surface,
        )
        self._http = http_client or httpx.AsyncClient(timeout=self.timeout)
        self._owns_http = http_client is None

        from .resources.agent import AsyncAgentResource
        from .resources.automations import AsyncAutomationsResource
        from .resources.coding_agent import AsyncCodingAgentResource
        from .resources.feedback import AsyncFeedbackResource
        from .resources.runs import AsyncRunsResource
        from .resources.threads import AsyncThreadsResource

        self.agent = AsyncAgentResource(self)
        self.coding_agent = AsyncCodingAgentResource(self)
        self.runs = AsyncRunsResource(self)
        self.threads = AsyncThreadsResource(self)
        self.feedback = AsyncFeedbackResource(self)
        self.automations = AsyncAutomationsResource(self)

    # ---- lifecycle -----------------------------------------------------------

    @property
    def is_closed(self) -> bool:
        return self._http.is_closed

    async def close(self) -> None:
        """Close the underlying transport, unless the caller supplied it."""
        if self._owns_http:
            await self._http.aclose()

    async def __aenter__(self) -> AsyncCortexAgentClient:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()

    # ---- derived clients -----------------------------------------------------

    def copy(
        self,
        *,
        base_url: str | None = None,
        auth: str | Authenticator | Any | NotGiven = not_given,
        timeout: float | httpx.Timeout | None | NotGiven = not_given,
        stream_read_timeout: float | None | NotGiven = not_given,
        retry_policy: RetryPolicy | Mapping[str, Any] | None | NotGiven = not_given,
        max_retries: int | NotGiven = not_given,
        refresh_auth: Callable[[AuthRefreshContext], Any] | NotGiven = not_given,
        auth_refresh_max_retries: int | NotGiven = not_given,
        default_headers: Mapping[str, str] | None = None,
        set_default_headers: Mapping[str, str] | None = None,
        default_query: Mapping[str, Any] | None = None,
        set_default_query: Mapping[str, Any] | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> AsyncCortexAgentClient:
        """A new client with the same config, selectively overridden.

        See :meth:`CortexAgentClient.copy`.

        Args:
            base_url: Replacement base URL.
            auth: Replacement PAT string, token callable or
                :class:`~snowflake.cortex.agents.auth.Authenticator`.
            timeout: Replacement request timeout; ``None`` waits indefinitely.
            stream_read_timeout: Replacement maximum gap in seconds between SSE chunks; ``None`` disables it.
            retry_policy: Replacement default transport retry policy.
            max_retries: Shorthand for ``retry_policy={"max_retries": ...}``. Cannot be combined with a
                ``retry_policy`` that sets ``max_retries``.
            refresh_auth: Replacement callback invoked after an expired-session response, before the request
                is replayed.
            auth_refresh_max_retries: Replacement maximum number of auth-refresh replays per request.
            default_headers: Headers merged over the current default headers.
            set_default_headers: Headers that replace the current default headers outright.
            default_query: Query parameters merged over the current default query parameters.
            set_default_query: Query parameters that replace the current default query parameters outright.
            http_client: Transport for the new client. Defaults to the transport of this client.

        Returns:
            A new client with the given overrides applied, using this client's transport unless
            ``http_client`` is given.
        """
        kwargs = _copy_kwargs(
            self,
            base_url=base_url,
            auth=auth,
            timeout=timeout,
            stream_read_timeout=stream_read_timeout,
            retry_policy=retry_policy,
            max_retries=max_retries,
            refresh_auth=refresh_auth,
            auth_refresh_max_retries=auth_refresh_max_retries,
            default_headers=default_headers,
            set_default_headers=set_default_headers,
            default_query=default_query,
            set_default_query=set_default_query,
        )
        derived = AsyncCortexAgentClient(**kwargs, http_client=http_client or self._http)
        derived._owns_http = False
        return derived

    with_options = copy

    @property
    def with_raw_response(self) -> AsyncRawResponseClient:
        """Resource namespaces that return :class:`APIResponse` instead of parsed data."""
        return AsyncRawResponseClient(self)


class RawResponseClient:
    """``client.with_raw_response`` — the same resources, returning ``APIResponse``."""

    def __init__(self, client: CortexAgentClient) -> None:
        self.agent = client.agent.with_raw_response
        self.coding_agent = client.coding_agent.with_raw_response
        self.runs = client.runs.with_raw_response
        self.threads = client.threads.with_raw_response
        self.feedback = client.feedback.with_raw_response
        self.automations = client.automations.with_raw_response


class AsyncRawResponseClient:
    """``client.with_raw_response`` for the async client."""

    def __init__(self, client: AsyncCortexAgentClient) -> None:
        self.agent = client.agent.with_raw_response
        self.coding_agent = client.coding_agent.with_raw_response
        self.runs = client.runs.with_raw_response
        self.threads = client.threads.with_raw_response
        self.feedback = client.feedback.with_raw_response
        self.automations = client.automations.with_raw_response


def _copy_kwargs(
    client: CortexAgentClient | AsyncCortexAgentClient,
    *,
    base_url: str | None,
    auth: Any,
    timeout: Any,
    stream_read_timeout: Any,
    retry_policy: Any,
    max_retries: Any,
    refresh_auth: Any,
    auth_refresh_max_retries: Any,
    default_headers: Mapping[str, str] | None,
    set_default_headers: Mapping[str, str] | None,
    default_query: Mapping[str, Any] | None,
    set_default_query: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if default_headers is not None and set_default_headers is not None:
        raise ValueError(
            "`default_headers` and `set_default_headers` are mutually exclusive — "
            "the first merges over the current defaults, the second replaces them."
        )
    if default_query is not None and set_default_query is not None:
        raise ValueError("`default_query` and `set_default_query` are mutually exclusive.")
    if is_given(retry_policy) and is_given(max_retries):
        normalized = normalize_retry_policy(retry_policy)
        if normalized is not None and normalized.max_retries is not None:
            raise ValueError("`retry_policy.max_retries` and `max_retries` are mutually exclusive.")

    headers = dict(client.default_headers)
    if default_headers is not None:
        headers.update(default_headers)
    elif set_default_headers is not None:
        headers = dict(set_default_headers)

    query = dict(client.default_query)
    if default_query is not None:
        query.update(default_query)
    elif set_default_query is not None:
        query = dict(set_default_query)

    return {
        "base_url": base_url or client.base_url,
        "auth": auth if is_given(auth) else client.auth,
        "timeout": timeout if is_given(timeout) else client.timeout,
        "stream_read_timeout": (stream_read_timeout if is_given(stream_read_timeout) else client.stream_read_timeout),
        "retry_policy": _coalesce_copy_retry_policy(client, retry_policy, max_retries),
        "refresh_auth": (refresh_auth if is_given(refresh_auth) else client.refresh_auth),
        "auth_refresh_max_retries": (
            auth_refresh_max_retries if is_given(auth_refresh_max_retries) else client.auth_refresh_max_retries
        ),
        "default_headers": headers,
        "default_query": query,
        "partner_application": client.partner_application,
        "sdk_surface": client.sdk_surface,
    }


def _resolve_client_retry_policy(
    retry_policy: RetryPolicy | Mapping[str, Any] | None,
    max_retries: int | None,
) -> RetryPolicy:
    normalized = normalize_retry_policy(retry_policy)
    if max_retries is None:
        return normalized or RetryPolicy(max_retries=DEFAULT_MAX_RETRIES)
    if normalized is not None and normalized.max_retries is not None:
        raise ValueError("`retry_policy.max_retries` and `max_retries` are mutually exclusive.")
    if normalized is None:
        return RetryPolicy(max_retries=max_retries)
    return RetryPolicy(
        max_retries=max_retries,
        retry_streaming=normalized.retry_streaming,
    )


def _coalesce_copy_retry_policy(
    client: CortexAgentClient | AsyncCortexAgentClient,
    retry_policy: Any,
    max_retries: Any,
) -> RetryPolicy:
    if is_given(retry_policy):
        normalized = normalize_retry_policy(retry_policy)
        if is_given(max_retries):
            return _resolve_client_retry_policy(normalized, max_retries)
        if normalized is None:
            return client.retry_policy
        return RetryPolicy(
            max_retries=(
                normalized.max_retries if normalized.max_retries is not None else client.retry_policy.max_retries
            ),
            retry_streaming=(
                normalized.retry_streaming
                if normalized.retry_streaming is not None
                else client.retry_policy.retry_streaming
            ),
        )
    if is_given(max_retries):
        return RetryPolicy(
            max_retries=max_retries,
            retry_streaming=client.retry_policy.retry_streaming,
        )
    return client.retry_policy


__all__ = [
    "APIResponse",
    "AuthRefreshContext",
    "AsyncCortexAgentClient",
    "AsyncRawResponseClient",
    "CortexAgentClient",
    "RawResponseClient",
    "ResponseCarrier",
    "RetryPolicy",
]
