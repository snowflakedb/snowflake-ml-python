"""``client.agent`` — everything an agent does *besides* thread management.

Three concerns live here.

**1. Run an agent** (streaming or not)

=====================  ========================================================
``stream``             lite path: inline agent spec in the request
``stream_data``        a named data agent (created via ``create``)
``stream_version``     a specific pinned version of a data agent
=====================  ========================================================

The ``stream*`` methods return an
:class:`~snowflake.cortex.agents.streaming.run_stream.AgentRunStream` (callbacks,
iteration, ``text_stream``). ``run``, ``run_data``, and ``run_version`` are the
same endpoints, dispatching on the ``stream`` / ``background`` fields in the body:

===================================  =========================================
``stream`` not ``False`` (default)   ``Iterator[AgentEvent]``
``stream=False``                     :class:`~snowflake.cortex.agents.views.agent_response.AgentResponseView`
``stream=False, background=True``    :class:`~snowflake.cortex.agents.views.async_run.BackgroundRun`
===================================  =========================================

Endpoints::

    POST /api/v2/cortex/agent:run                                          (lite)
    POST /api/v2/databases/{db}/schemas/{s}/agents/{name}:run               (data)
    POST /api/v2/databases/{db}/schemas/{s}/agents/{name}/versions/{v}:run

**2. CRUD on data-agent definitions** — ``create``, ``list``, ``describe``,
``update``, ``delete``, against
``/api/v2/databases/{db}/schemas/{s}/agents[/{name}]``.

**3. Request shape.** Every body-accepting method takes either a raw ``dict`` or a
generated Pydantic model (see :mod:`snowflake.cortex.agents.models`). The model gets you
autocomplete and validation at construction time; a dict bypasses validation and
is the most flexible option when the vendored spec has not caught up to the
server yet.

.. note::
   Do not set the top-level ``model`` field on a v2 run. It routes to the legacy
   v1 execution path, which emits ``message.delta`` events instead of the v2 spec
   events. Use ``models={"orchestration": "auto"}`` instead.

See :class:`~snowflake.cortex.agents.resources.runs.RunsResource` (``client.runs``) for
low-level live access to an *existing* run.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator, Mapping
from typing import TYPE_CHECKING, Any, Literal, TypedDict

import httpx
from pydantic import BaseModel

from .._generated.data_agent import (
    CortexAgentCreateRequest,
    CortexAgentUpdateRequest,
    DataAgentRunRequest,
)
from .._generated.lite_agent import AgentRunRequest
from .._path import encode_path_segment
from .._request_options import (
    RequestOptionsLike,
    normalize_options,
    with_overrides,
    with_sdk_operation,
)
from .._resource import _AsyncResource, _SyncResource
from .._types import Headers, NotGiven, Query, given_or, not_given
from ..errors import CortexAgentError
from ..origin import with_public_sdk_origin
from ..streaming.parser import AgentEvent, aiter_sse, iter_sse
from ..streaming.run_stream import (
    DEFAULT_MAX_REPLAY_BYTES,
    DEFAULT_MAX_REPLAY_EVENTS,
    AgentRunStream,
    AsyncAgentRunStream,
)
from ..views.agent_response import AgentResponseView
from ..views.async_run import AsyncBackgroundRun, BackgroundRun

if TYPE_CHECKING:
    pass

CreateMode = Literal["errorIfExists", "orReplace", "ifNotExists"]

AgentRunBody = AgentRunRequest | dict[str, Any]
DataAgentRunBody = DataAgentRunRequest | dict[str, Any]
AgentCreateBody = CortexAgentCreateRequest | dict[str, Any]
AgentUpdateBody = CortexAgentUpdateRequest | dict[str, Any]

LITE_RUN_PATH = "/api/v2/cortex/agent:run"


class AgentSchemaTarget(TypedDict):
    """Where data agents live: a database + schema."""

    database: str
    schema: str


class DataAgentTarget(AgentSchemaTarget):
    """A named data agent."""

    name: str


class DataAgentVersionTarget(DataAgentTarget, total=False):
    """A named data agent pinned to a version.

    ``version`` may be a version name (``VERSION$1``), a user-defined alias, or a
    system shortcut (``FIRST``, ``LAST``, ``DEFAULT``, ``LIVE``).
    """

    version: str


class AgentResource(_SyncResource):
    """Agent runs plus data-agent CRUD."""

    # ---- streaming helpers ---------------------------------------------------

    def stream(
        self,
        body: AgentRunBody,
        *,
        options: RequestOptionsLike = None,
        timeout: float | httpx.Timeout | None | NotGiven = not_given,
        extra_headers: Headers | NotGiven = not_given,
        extra_query: Query | NotGiven = not_given,
        extra_body: Mapping[str, Any] | NotGiven = not_given,
    ) -> AgentRunStream:
        """Stream a lite-agent run (inline agent spec).

        Returns an :class:`~snowflake.cortex.agents.streaming.run_stream.AgentRunStream`
        — iterate ``text_stream``, register callbacks, or just call
        ``final_text()``. The HTTP request is issued on first drain, so this call
        does not block.

        Args:
            body: Lite-agent run request, as an ``AgentRunRequest`` model or a dict. ``stream`` is forced to ``True``.
            options: Per-request overrides such as retries and headers.
            timeout: Total request timeout in seconds, or an ``httpx.Timeout``. ``None`` disables the timeout; when
                omitted the client default applies. Takes precedence over ``options``.
            extra_headers: Headers merged on top of the client defaults for this request. Takes precedence over
                ``options``.
            extra_query: Query parameters merged on top of the client defaults for this request. Takes precedence
                over ``options``.
            extra_body: Keys merged into the JSON request body. Takes precedence over ``options``.

        Returns:
            A stream handle over the run's events; no request is sent until it is first consumed.
        """
        opts = with_overrides(
            options,
            timeout=timeout,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
        )
        return self._open_stream(LITE_RUN_PATH, body, with_sdk_operation(opts, "agent.stream"))

    def stream_data(
        self,
        body: DataAgentRunBody,
        *,
        target: DataAgentTarget | None = None,
        database: str | None = None,
        schema: str | None = None,
        name: str | None = None,
        options: RequestOptionsLike = None,
    ) -> AgentRunStream:
        """Stream a run against a named data agent.

        Identify the agent either with ``target={"database":..., "schema":...,
        "name":...}`` or with the three keyword arguments.

        Args:
            body: Data-agent run request, as a ``DataAgentRunRequest`` model or a dict. ``stream`` is forced to
                ``True``.
            target: Mapping with ``database``, ``schema`` and ``name`` identifying the agent. Takes precedence over
                the individual keyword arguments.
            database: Database containing the agent. Used when ``target`` is not given.
            schema: Schema containing the agent. Used when ``target`` is not given.
            name: Name of the data agent. Used when ``target`` is not given.
            options: Per-request overrides such as timeout, retries and headers.

        Returns:
            A stream handle over the run's events; no request is sent until it is first consumed.
        """
        db, sch, nm = _resolve_agent_target(target, database, schema, name)
        return self._open_stream(
            _agent_path(db, sch, nm) + ":run",
            body,
            with_sdk_operation(options, "agent.stream_data"),
        )

    def stream_version(
        self,
        body: DataAgentRunBody,
        *,
        target: DataAgentVersionTarget | None = None,
        database: str | None = None,
        schema: str | None = None,
        name: str | None = None,
        version: str | None = None,
        options: RequestOptionsLike = None,
    ) -> AgentRunStream:
        """Stream a run against a specific pinned version of a data agent."""
        path = _version_run_path(target, database, schema, name, version)
        return self._open_stream(path, body, with_sdk_operation(options, "agent.stream_version"))

    # ---- run (dispatching) ---------------------------------------------------

    def run(
        self,
        body: AgentRunBody,
        *,
        options: RequestOptionsLike = None,
        timeout: float | httpx.Timeout | None | NotGiven = not_given,
        extra_headers: Headers | NotGiven = not_given,
        extra_query: Query | NotGiven = not_given,
        extra_body: Mapping[str, Any] | NotGiven = not_given,
    ) -> Iterator[AgentEvent] | AgentResponseView | BackgroundRun | Any:
        """POST ``/api/v2/cortex/agent:run`` — the "lite" agent endpoint.

        Streaming by default. Set ``stream=False`` in the body for a single-shot
        JSON response, and add ``background=True`` for a
        :class:`~snowflake.cortex.agents.views.async_run.BackgroundRun` handle instead of
        waiting.

        Args:
            body: Lite-agent run request, as an ``AgentRunRequest`` model or a dict. Its ``stream`` and
                ``background`` fields select the response mode.
            options: Per-request overrides such as retries and headers.
            timeout: Total request timeout in seconds, or an ``httpx.Timeout``. ``None`` disables the timeout; when
                omitted the client default applies. Takes precedence over ``options``.
            extra_headers: Headers merged on top of the client defaults for this request. Takes precedence over
                ``options``.
            extra_query: Query parameters merged on top of the client defaults for this request. Takes precedence
                over ``options``.
            extra_body: Keys merged into the JSON request body. Takes precedence over ``options``.

        Returns:
            An iterator of events when streaming, an ``AgentResponseView`` for a single-shot response, or a
            ``BackgroundRun`` handle when ``background=True``. With ``with_raw_response`` the raw ``APIResponse`` is
            returned for non-streaming requests.
        """
        opts = with_overrides(
            options,
            timeout=timeout,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
        )
        return self._dispatch(LITE_RUN_PATH, body, with_sdk_operation(opts, "agent.run"))

    def run_data(
        self,
        body: DataAgentRunBody,
        *,
        target: DataAgentTarget | None = None,
        database: str | None = None,
        schema: str | None = None,
        name: str | None = None,
        options: RequestOptionsLike = None,
    ) -> Iterator[AgentEvent] | AgentResponseView | BackgroundRun | Any:
        """POST ``/api/v2/databases/{db}/schemas/{sch}/agents/{name}:run``."""
        db, sch, nm = _resolve_agent_target(target, database, schema, name)
        return self._dispatch(
            _agent_path(db, sch, nm) + ":run",
            body,
            with_sdk_operation(options, "agent.run_data"),
        )

    def run_version(
        self,
        body: DataAgentRunBody,
        *,
        target: DataAgentVersionTarget | None = None,
        database: str | None = None,
        schema: str | None = None,
        name: str | None = None,
        version: str | None = None,
        options: RequestOptionsLike = None,
    ) -> Iterator[AgentEvent] | AgentResponseView | BackgroundRun | Any:
        """POST ``/.../agents/{name}/versions/{version}:run``."""
        return self._dispatch(
            _version_run_path(target, database, schema, name, version),
            body,
            with_sdk_operation(options, "agent.run_version"),
        )

    # ---- CRUD ---------------------------------------------------------------

    def create(
        self,
        body: AgentCreateBody,
        *,
        target: AgentSchemaTarget | None = None,
        database: str | None = None,
        schema: str | None = None,
        create_mode: CreateMode | None = None,
        options: RequestOptionsLike = None,
    ) -> Any:
        """POST ``/.../agents`` — create a data agent.

        ``create_mode`` is ``"errorIfExists"`` (server default), ``"orReplace"``,
        or ``"ifNotExists"``.

        Args:
            body: Data-agent definition, as a ``CortexAgentCreateRequest`` model or a dict.
            target: Mapping with ``database`` and ``schema`` of the schema to create the agent in. Takes precedence
                over the individual keyword arguments.
            database: Database to create the agent in. Used when ``target`` is not given.
            schema: Schema to create the agent in. Used when ``target`` is not given.
            create_mode: Behavior when an agent with the same name already exists. When omitted the server default
                applies.
            options: Per-request overrides such as timeout, retries and headers.

        Returns:
            The parsed JSON response from the server.
        """
        db, sch = _resolve_schema_target(target, database, schema)
        return self._request(
            "POST",
            _schema_path(db, sch),
            params={"createMode": create_mode} if create_mode is not None else None,
            json_body=to_dict(body),
            options=with_sdk_operation(options, "agent.create"),
        )

    def list(
        self,
        *,
        target: AgentSchemaTarget | None = None,
        database: str | None = None,
        schema: str | None = None,
        like: str | None = None,
        from_name: str | None = None,
        show_limit: int | None = None,
        options: RequestOptionsLike = None,
    ) -> list[dict[str, Any]] | Any:
        """GET ``/.../agents`` — list data agents in the given schema."""
        db, sch = _resolve_schema_target(target, database, schema)
        return self._request(
            "GET",
            _schema_path(db, sch),
            params={"like": like, "fromName": from_name, "showLimit": show_limit},
            options=with_sdk_operation(options, "agent.list"),
        )

    def describe(
        self,
        *,
        target: DataAgentTarget | None = None,
        database: str | None = None,
        schema: str | None = None,
        name: str | None = None,
        options: RequestOptionsLike = None,
    ) -> dict[str, Any] | Any:
        """GET ``/.../agents/{name}`` — describe a data agent."""
        db, sch, nm = _resolve_agent_target(target, database, schema, name)
        return self._request(
            "GET",
            _agent_path(db, sch, nm),
            options=with_sdk_operation(options, "agent.describe"),
        )

    def update(
        self,
        body: AgentUpdateBody,
        *,
        target: DataAgentTarget | None = None,
        database: str | None = None,
        schema: str | None = None,
        name: str | None = None,
        options: RequestOptionsLike = None,
    ) -> Any:
        """PUT ``/.../agents/{name}`` — update attributes / spec."""
        db, sch, nm = _resolve_agent_target(target, database, schema, name)
        return self._request(
            "PUT",
            _agent_path(db, sch, nm),
            json_body=to_dict(body),
            options=with_sdk_operation(options, "agent.update"),
        )

    def delete(
        self,
        *,
        target: DataAgentTarget | None = None,
        database: str | None = None,
        schema: str | None = None,
        name: str | None = None,
        if_exists: bool | None = None,
        options: RequestOptionsLike = None,
    ) -> Any:
        """DELETE ``/.../agents/{name}`` — drop the agent.

        Pass ``if_exists=True`` to succeed even when the agent does not exist.

        Args:
            target: Mapping with ``database``, ``schema`` and ``name`` identifying the agent. Takes precedence over
                the individual keyword arguments.
            database: Database containing the agent. Used when ``target`` is not given.
            schema: Schema containing the agent. Used when ``target`` is not given.
            name: Name of the data agent to drop. Used when ``target`` is not given.
            if_exists: When ``True``, do not fail if the agent does not exist. When omitted the server default
                applies.
            options: Per-request overrides such as timeout, retries and headers.

        Returns:
            The parsed JSON response from the server.
        """
        db, sch, nm = _resolve_agent_target(target, database, schema, name)
        return self._request(
            "DELETE",
            _agent_path(db, sch, nm),
            params={"ifExists": if_exists} if if_exists is not None else None,
            options=with_sdk_operation(options, "agent.delete"),
        )

    # ---- internal -----------------------------------------------------------

    def _open_stream(self, path: str, body: Any, options: RequestOptionsLike) -> AgentRunStream:
        payload = with_public_sdk_origin({**to_dict(body), "stream": True})
        opts = normalize_options(options)
        return AgentRunStream(
            lambda: self._client.stream("POST", path, json_body=payload, options=opts),
            cancel=given_or(opts.cancel, None),
            max_replay_events=given_or(opts.max_replay_events, DEFAULT_MAX_REPLAY_EVENTS),
            max_replay_bytes=given_or(opts.max_replay_bytes, DEFAULT_MAX_REPLAY_BYTES),
        )

    def _dispatch(
        self, path: str, body: Any, options: RequestOptionsLike
    ) -> Iterator[AgentEvent] | AgentResponseView | BackgroundRun | Any:
        payload = with_public_sdk_origin(to_dict(body))
        if payload.get("stream") is not False:
            opts = normalize_options(options)
            response = self._client.stream("POST", path, json_body=payload, options=opts)
            return iter_sse(response, cancel=given_or(opts.cancel, None))
        raw = self._client.request_with_response("POST", path, json_body=payload, options=options)
        if self._raw:
            return raw
        return _view_for_response(self._client, raw, BackgroundRun)


class AsyncAgentResource(_AsyncResource):
    """Asyncio twin of :class:`AgentResource`."""

    # ---- streaming helpers ---------------------------------------------------

    def stream(
        self,
        body: AgentRunBody,
        *,
        options: RequestOptionsLike = None,
        timeout: float | httpx.Timeout | None | NotGiven = not_given,
        extra_headers: Headers | NotGiven = not_given,
        extra_query: Query | NotGiven = not_given,
        extra_body: Mapping[str, Any] | NotGiven = not_given,
    ) -> AsyncAgentRunStream:
        """Stream a lite-agent run. Not a coroutine — the request is issued on
        first drain, so there is nothing to await here.

        Args:
            body: Lite-agent run request, as an ``AgentRunRequest`` model or a dict. ``stream`` is forced to ``True``.
            options: Per-request overrides such as retries and headers.
            timeout: Total request timeout in seconds, or an ``httpx.Timeout``. ``None`` disables the timeout; when
                omitted the client default applies. Takes precedence over ``options``.
            extra_headers: Headers merged on top of the client defaults for this request. Takes precedence over
                ``options``.
            extra_query: Query parameters merged on top of the client defaults for this request. Takes precedence
                over ``options``.
            extra_body: Keys merged into the JSON request body. Takes precedence over ``options``.

        Returns:
            A stream handle over the run's events; no request is sent until it is first consumed.
        """
        opts = with_overrides(
            options,
            timeout=timeout,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
        )
        return self._open_stream(LITE_RUN_PATH, body, with_sdk_operation(opts, "agent.stream"))

    def stream_data(
        self,
        body: DataAgentRunBody,
        *,
        target: DataAgentTarget | None = None,
        database: str | None = None,
        schema: str | None = None,
        name: str | None = None,
        options: RequestOptionsLike = None,
    ) -> AsyncAgentRunStream:
        """Stream a run against a named data agent."""
        db, sch, nm = _resolve_agent_target(target, database, schema, name)
        return self._open_stream(
            _agent_path(db, sch, nm) + ":run",
            body,
            with_sdk_operation(options, "agent.stream_data"),
        )

    def stream_version(
        self,
        body: DataAgentRunBody,
        *,
        target: DataAgentVersionTarget | None = None,
        database: str | None = None,
        schema: str | None = None,
        name: str | None = None,
        version: str | None = None,
        options: RequestOptionsLike = None,
    ) -> AsyncAgentRunStream:
        """Stream a run against a specific pinned version of a data agent."""
        path = _version_run_path(target, database, schema, name, version)
        return self._open_stream(path, body, with_sdk_operation(options, "agent.stream_version"))

    # ---- run (dispatching) ---------------------------------------------------

    async def run(
        self,
        body: AgentRunBody,
        *,
        options: RequestOptionsLike = None,
        timeout: float | httpx.Timeout | None | NotGiven = not_given,
        extra_headers: Headers | NotGiven = not_given,
        extra_query: Query | NotGiven = not_given,
        extra_body: Mapping[str, Any] | NotGiven = not_given,
    ) -> AsyncIterator[AgentEvent] | AgentResponseView | AsyncBackgroundRun | Any:
        """POST ``/api/v2/cortex/agent:run``.

        Streaming by default, in which case the awaited result is an **async
        iterator** of events.

        Args:
            body: Lite-agent run request, as an ``AgentRunRequest`` model or a dict. Its ``stream`` and
                ``background`` fields select the response mode.
            options: Per-request overrides such as retries and headers.
            timeout: Total request timeout in seconds, or an ``httpx.Timeout``. ``None`` disables the timeout; when
                omitted the client default applies. Takes precedence over ``options``.
            extra_headers: Headers merged on top of the client defaults for this request. Takes precedence over
                ``options``.
            extra_query: Query parameters merged on top of the client defaults for this request. Takes precedence
                over ``options``.
            extra_body: Keys merged into the JSON request body. Takes precedence over ``options``.

        Returns:
            An async iterator of events when streaming, an ``AgentResponseView`` for a single-shot response, or an
            ``AsyncBackgroundRun`` handle when ``background=True``. With ``with_raw_response`` the raw ``APIResponse``
            is returned for non-streaming requests.
        """
        opts = with_overrides(
            options,
            timeout=timeout,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
        )
        return await self._dispatch(LITE_RUN_PATH, body, with_sdk_operation(opts, "agent.run"))

    async def run_data(
        self,
        body: DataAgentRunBody,
        *,
        target: DataAgentTarget | None = None,
        database: str | None = None,
        schema: str | None = None,
        name: str | None = None,
        options: RequestOptionsLike = None,
    ) -> AsyncIterator[AgentEvent] | AgentResponseView | AsyncBackgroundRun | Any:
        """POST ``/api/v2/databases/{db}/schemas/{sch}/agents/{name}:run``."""
        db, sch, nm = _resolve_agent_target(target, database, schema, name)
        return await self._dispatch(
            _agent_path(db, sch, nm) + ":run",
            body,
            with_sdk_operation(options, "agent.run_data"),
        )

    async def run_version(
        self,
        body: DataAgentRunBody,
        *,
        target: DataAgentVersionTarget | None = None,
        database: str | None = None,
        schema: str | None = None,
        name: str | None = None,
        version: str | None = None,
        options: RequestOptionsLike = None,
    ) -> AsyncIterator[AgentEvent] | AgentResponseView | AsyncBackgroundRun | Any:
        """POST ``/.../agents/{name}/versions/{version}:run``."""
        return await self._dispatch(
            _version_run_path(target, database, schema, name, version),
            body,
            with_sdk_operation(options, "agent.run_version"),
        )

    # ---- CRUD ---------------------------------------------------------------

    async def create(
        self,
        body: AgentCreateBody,
        *,
        target: AgentSchemaTarget | None = None,
        database: str | None = None,
        schema: str | None = None,
        create_mode: CreateMode | None = None,
        options: RequestOptionsLike = None,
    ) -> Any:
        """POST ``/.../agents`` — create a data agent."""
        db, sch = _resolve_schema_target(target, database, schema)
        return await self._request(
            "POST",
            _schema_path(db, sch),
            params={"createMode": create_mode} if create_mode is not None else None,
            json_body=to_dict(body),
            options=with_sdk_operation(options, "agent.create"),
        )

    async def list(
        self,
        *,
        target: AgentSchemaTarget | None = None,
        database: str | None = None,
        schema: str | None = None,
        like: str | None = None,
        from_name: str | None = None,
        show_limit: int | None = None,
        options: RequestOptionsLike = None,
    ) -> list[dict[str, Any]] | Any:
        """GET ``/.../agents`` — list data agents in the given schema."""
        db, sch = _resolve_schema_target(target, database, schema)
        return await self._request(
            "GET",
            _schema_path(db, sch),
            params={"like": like, "fromName": from_name, "showLimit": show_limit},
            options=with_sdk_operation(options, "agent.list"),
        )

    async def describe(
        self,
        *,
        target: DataAgentTarget | None = None,
        database: str | None = None,
        schema: str | None = None,
        name: str | None = None,
        options: RequestOptionsLike = None,
    ) -> dict[str, Any] | Any:
        """GET ``/.../agents/{name}`` — describe a data agent."""
        db, sch, nm = _resolve_agent_target(target, database, schema, name)
        return await self._request(
            "GET",
            _agent_path(db, sch, nm),
            options=with_sdk_operation(options, "agent.describe"),
        )

    async def update(
        self,
        body: AgentUpdateBody,
        *,
        target: DataAgentTarget | None = None,
        database: str | None = None,
        schema: str | None = None,
        name: str | None = None,
        options: RequestOptionsLike = None,
    ) -> Any:
        """PUT ``/.../agents/{name}`` — update attributes / spec."""
        db, sch, nm = _resolve_agent_target(target, database, schema, name)
        return await self._request(
            "PUT",
            _agent_path(db, sch, nm),
            json_body=to_dict(body),
            options=with_sdk_operation(options, "agent.update"),
        )

    async def delete(
        self,
        *,
        target: DataAgentTarget | None = None,
        database: str | None = None,
        schema: str | None = None,
        name: str | None = None,
        if_exists: bool | None = None,
        options: RequestOptionsLike = None,
    ) -> Any:
        """DELETE ``/.../agents/{name}`` — drop the agent."""
        db, sch, nm = _resolve_agent_target(target, database, schema, name)
        return await self._request(
            "DELETE",
            _agent_path(db, sch, nm),
            params={"ifExists": if_exists} if if_exists is not None else None,
            options=with_sdk_operation(options, "agent.delete"),
        )

    # ---- internal -----------------------------------------------------------

    def _open_stream(self, path: str, body: Any, options: RequestOptionsLike) -> AsyncAgentRunStream:
        payload = with_public_sdk_origin({**to_dict(body), "stream": True})
        opts = normalize_options(options)

        async def open_response() -> httpx.Response:
            return await self._client.stream("POST", path, json_body=payload, options=opts)

        return AsyncAgentRunStream(
            open_response,
            max_replay_events=given_or(opts.max_replay_events, DEFAULT_MAX_REPLAY_EVENTS),
            max_replay_bytes=given_or(opts.max_replay_bytes, DEFAULT_MAX_REPLAY_BYTES),
        )

    async def _dispatch(
        self, path: str, body: Any, options: RequestOptionsLike
    ) -> AsyncIterator[AgentEvent] | AgentResponseView | AsyncBackgroundRun | Any:
        payload = with_public_sdk_origin(to_dict(body))
        if payload.get("stream") is not False:
            response = await self._client.stream("POST", path, json_body=payload, options=options)
            return aiter_sse(response)
        raw = await self._client.request_with_response("POST", path, json_body=payload, options=options)
        if self._raw:
            return raw
        return _view_for_response(self._client, raw, AsyncBackgroundRun)


# ---- shared helpers ---------------------------------------------------------


def to_dict(body: Any) -> dict[str, Any]:
    """Accept either a Pydantic model or a plain dict; return a JSON-safe dict."""
    if isinstance(body, BaseModel):
        return body.model_dump(mode="json", exclude_none=True, by_alias=True)
    if body is None:
        return {}
    return dict(body)


def _view_for_response(client: Any, raw: Any, background_cls: Any) -> Any:
    """Pick the right view for a non-streaming run response.

    ``AsyncAgentResponse`` (background mode) has no ``role`` — only ``status``
    plus ``metadata``. A synchronous ``AgentResponse`` has ``role: "assistant"``.

    Args:
        client: The client that issued the request; handed to the background-run handle so it can poll the run.
        raw: The ``APIResponse`` returned for the non-streaming run request.
        background_cls: The background-run handle class to build when the response is not a synchronous response.

    Returns:
        An ``AgentResponseView`` for a synchronous response, otherwise an instance of ``background_cls``.

    Raises:
        CortexAgentError: ``raw`` is not an ``APIResponse`` or its body is not a JSON object.
    """
    if not hasattr(raw, "response_body"):
        raise CortexAgentError(f"Expected an APIResponse from agent:run, got {type(raw).__name__}")
    if not isinstance(raw.response_body, dict):
        raise CortexAgentError(f"Expected a JSON object from agent:run, got {type(raw.response_body).__name__}")
    if "role" in raw.response_body:
        return AgentResponseView.from_api_response(raw)
    return background_cls.from_api_response(client, raw)


def _resolve_schema_target(
    target: AgentSchemaTarget | None, database: str | None, schema: str | None
) -> tuple[str, str]:
    db = target.get("database") if target else database
    sch = target.get("schema") if target else schema
    if db is None or sch is None:
        raise CortexAgentError("Pass either target={'database': ..., 'schema': ...} or database= and schema=.")
    return db, sch


def _resolve_agent_target(
    target: DataAgentTarget | None,
    database: str | None,
    schema: str | None,
    name: str | None,
) -> tuple[str, str, str]:
    if target:
        db, sch, nm = target.get("database"), target.get("schema"), target.get("name")
    else:
        db, sch, nm = database, schema, name
    if db is None or sch is None or not nm:
        raise CortexAgentError(
            "Pass either target={'database': ..., 'schema': ..., 'name': ...} or " "database=, schema=, and name=."
        )
    return db, sch, nm


def _resolve_version(target: DataAgentVersionTarget | None, version: str | None) -> str:
    ver = version if version is not None else (target.get("version") if target is not None else None)
    if not ver:
        raise CortexAgentError("A version is required. Pass version= or include it in target={'version': ...}.")
    return ver


def _version_run_path(
    target: DataAgentVersionTarget | None,
    database: str | None,
    schema: str | None,
    name: str | None,
    version: str | None,
) -> str:
    db, sch, nm = _resolve_agent_target(target, database, schema, name)
    return f"{_agent_path(db, sch, nm)}/versions/{encode_path_segment(_resolve_version(target, version))}:run"


def _schema_path(database: str, schema: str) -> str:
    database_segment = encode_path_segment(database, allow_empty=True)
    schema_segment = encode_path_segment(schema, allow_empty=True)
    return f"/api/v2/databases/{database_segment}/schemas/{schema_segment}/agents"


def _agent_path(database: str, schema: str, name: str) -> str:
    return f"{_schema_path(database, schema)}/{encode_path_segment(name)}"


__all__ = [
    "AgentCreateBody",
    "AgentResource",
    "AgentRunBody",
    "AgentSchemaTarget",
    "AgentUpdateBody",
    "AsyncAgentResource",
    "CreateMode",
    "DataAgentRunBody",
    "DataAgentTarget",
    "DataAgentVersionTarget",
]
