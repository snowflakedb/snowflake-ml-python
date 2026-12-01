"""``client.threads`` — server-side conversation threads.

A thread stores the ordered message history for a multi-turn interaction; passing
``thread_id`` + ``parent_message_id`` on an agent run appends to it. Endpoints
(from ``cortex-threads.yaml``)::

    POST   /api/v2/cortex/threads            create
    GET    /api/v2/cortex/threads            list (paginated)
    GET    /api/v2/cortex/threads/{id}       describe (metadata + messages[])
    POST   /api/v2/cortex/threads/{id}       update (rename, ...)
    DELETE /api/v2/cortex/threads/{id}       delete
    POST   /api/v2/cortex/threads/search     fuzzy search across threads

``list()`` returns a :class:`~snowflake.cortex.agents.threads_page.ThreadsPage` (or
``AsyncThreadsPage``), which auto-paginates when iterated, walks page-at-a-time via
``iter_pages()``, or pages manually via ``get_next_page()``.

``describe()`` returns messages whose ``message_payload`` is a JSON *string* of the
persisted turn — wrap each in
:class:`~snowflake.cortex.agents.views.thread_message.ThreadMessageView` for typed access.

**Ordering (list and describe): newest first.** In ``list()`` the newest thread is
at index 0 of the page; in ``describe()`` the newest message is at index 0 of
``response["messages"]``. Pagination cursors (``last_thread_id``,
``last_message_id``) advance backward in time.

Body-accepting methods (``update``, ``search``) take either the generated Pydantic
model from :mod:`snowflake.cortex.agents.models` or a plain ``dict``. If you pass
individual kwargs instead, the SDK builds the body — usually the more ergonomic
path.

Higher-level ergonomics live in
:class:`~snowflake.cortex.agents.conversation.Conversation`, which wraps this resource and
threads message ids across turns automatically.

.. note::
   ``origin_application`` is capped at **16 bytes** server-side.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel

from .._generated.threads import SearchThreadsRequest, UpdateThreadRequest
from .._path import encode_path_segment
from .._request_options import RequestOptionsLike, with_sdk_operation
from .._resource import _AsyncResource, _SyncResource
from ..origin import with_public_sdk_origin_if_unset
from ..threads_page import AsyncThreadsPage, ThreadsPage

UpdateBody = UpdateThreadRequest | dict[str, Any]
SearchBody = SearchThreadsRequest | dict[str, Any]

THREADS_PATH = "/api/v2/cortex/threads"
DEFAULT_PAGE_SIZE = 100


def _to_dict(body: Any) -> dict[str, Any]:
    if isinstance(body, BaseModel):
        return body.model_dump(mode="json", exclude_none=True, by_alias=True)
    if body is None:
        return {}
    return dict(body)


def _create_body(
    body: dict[str, Any] | None,
    origin_application: str | None,
    artifact_reference_ids: list[str] | None,
    parent_thread_id: str | None,
    parent_thread_message_id: str | None,
) -> dict[str, Any]:
    if body is not None:
        return with_public_sdk_origin_if_unset(_to_dict(body))
    built: dict[str, Any] = {}
    if origin_application is not None:
        built["origin_application"] = origin_application
    if artifact_reference_ids is not None:
        built["artifact_reference_ids"] = artifact_reference_ids
    if parent_thread_id is not None:
        built["parent_thread_id"] = parent_thread_id
    if parent_thread_message_id is not None:
        built["parent_thread_message_id"] = parent_thread_message_id
    return with_public_sdk_origin_if_unset(built)


def _list_params(
    origin_application: str | None,
    task_name: str | None,
    task_id: str | None,
) -> dict[str, Any]:
    return {
        "origin_application": origin_application,
        "task_name": task_name,
        "task_id": task_id,
    }


def _describe_params(
    page_size: int | None,
    last_message_id: int | None,
    message_type: str | None,
) -> dict[str, Any]:
    return {
        "page_size": page_size,
        "last_message_id": last_message_id,
        "message_type": message_type,
    }


def _search_body(
    body: SearchBody | None,
    query: str | None,
    limit: int | None,
    query_type: str | None,
    agent_id: int | None,
    filter_expression: str | None,
) -> dict[str, Any]:
    if body is not None:
        return _to_dict(body)
    if query is None:
        raise ValueError("search: either `body` or `query` must be provided")
    built: dict[str, Any] = {"query": query}
    for key, value in (
        ("limit", limit),
        ("query_type", query_type),
        ("agent_id", agent_id),
        ("filter_expression", filter_expression),
    ):
        if value is not None:
            built[key] = value
    return built


class ThreadsResource(_SyncResource):
    """Thread CRUD, paginated listing, and search."""

    def create(
        self,
        body: dict[str, Any] | None = None,
        *,
        origin_application: str | None = None,
        artifact_reference_ids: list[str] | None = None,
        parent_thread_id: str | None = None,
        parent_thread_message_id: str | None = None,
        options: RequestOptionsLike = None,
    ) -> dict[str, Any] | Any:
        """POST ``/api/v2/cortex/threads`` — create a thread; returns ``ThreadMetadata``.

        Either pass a ready-made body dict as the first positional argument, or
        pass the individual kwargs and the SDK builds it.

        .. note::
           The spec advertises this endpoint as returning ``type: string``, but
           the server returns a ``ThreadMetadata`` object (verified on preprod6).

        Args:
            body: Ready-made request body; when given, the individual keyword arguments are ignored.
            origin_application: Name of the application creating the thread, at most 16 bytes.
            artifact_reference_ids: Artifact UUIDs of a shared conversation to continue in the new thread.
            parent_thread_id: Id of a parent thread this thread is associated with.
            parent_thread_message_id: Id of a message in the parent thread this thread is associated with.
            options: Per-request overrides such as timeout, retries, or a cancellation handle.

        Returns:
            The metadata of the newly created thread.
        """
        return self._request(
            "POST",
            THREADS_PATH,
            json_body=_create_body(
                body,
                origin_application,
                artifact_reference_ids,
                parent_thread_id,
                parent_thread_message_id,
            ),
            options=with_sdk_operation(options, "threads.create"),
        )

    def list(
        self,
        *,
        origin_application: str | None = None,
        page_size: int | None = None,
        last_thread_id: int | None = None,
        task_name: str | None = None,
        task_id: str | None = None,
        options: RequestOptionsLike = None,
    ) -> ThreadsPage | Any:
        """GET ``/api/v2/cortex/threads`` — list threads, newest first.

        Returns a :class:`~snowflake.cortex.agents.threads_page.ThreadsPage`: read
        ``.data`` for this page only, iterate the page to walk every thread, or
        use ``iter_pages()`` for page-at-a-time.

        Args:
            origin_application: Only list threads created by this application.
            page_size: Maximum threads per page; defaults to 100.
            last_thread_id: Pagination cursor; only threads older than this thread id are returned.
            task_name: Only list threads associated with this task name.
            task_id: Only list threads associated with this task id.
            options: Per-request overrides such as timeout, retries, or a cancellation handle.

        Returns:
            A page of threads, or the raw list response under ``with_raw_response``.
        """
        size = page_size or DEFAULT_PAGE_SIZE
        filters = _list_params(origin_application, task_name, task_id)
        data = self._request(
            "GET",
            THREADS_PATH,
            params={**filters, "page_size": size, "last_thread_id": last_thread_id},
            options=with_sdk_operation(options, "threads.list"),
        )
        if self._raw:
            return data
        return ThreadsPage(
            self._client,
            THREADS_PATH,
            {k: v for k, v in filters.items() if v is not None},
            list(data or []),
            size,
            with_sdk_operation(options, "threads.list"),
        )

    def describe(
        self,
        thread_id: int | str,
        *,
        page_size: int | None = None,
        last_message_id: int | None = None,
        message_type: Literal["conversation", "compaction"] | None = None,
        options: RequestOptionsLike = None,
    ) -> dict[str, Any] | Any:
        """GET ``/api/v2/cortex/threads/{id}`` — metadata plus a page of messages.

        Messages come back newest first.

        Args:
            thread_id: Id of the thread to describe.
            page_size: Maximum number of messages to return.
            last_message_id: Pagination cursor; only messages older than this message id are returned.
            message_type: Restrict the returned messages to this type.
            options: Per-request overrides such as timeout, retries, or a cancellation handle.

        Returns:
            The thread metadata together with a page of its messages.
        """
        return self._request(
            "GET",
            _thread_path(thread_id),
            params=_describe_params(page_size, last_message_id, message_type),
            options=with_sdk_operation(options, "threads.describe"),
        )

    def messages(
        self,
        thread_id: int | str,
        *,
        page_size: int | None = None,
        last_message_id: int | None = None,
        message_type: Literal["conversation", "compaction"] | None = None,
        options: RequestOptionsLike = None,
    ) -> dict[str, Any] | Any:
        """Alias for :meth:`describe`, for when you only care about the messages."""
        return self.describe(
            thread_id,
            page_size=page_size,
            last_message_id=last_message_id,
            message_type=message_type,
            options=with_sdk_operation(options, "threads.messages"),
        )

    def update(
        self,
        thread_id: int | str,
        body: UpdateBody | None = None,
        *,
        thread_name: str | None = None,
        options: RequestOptionsLike = None,
    ) -> Any:
        """POST ``/api/v2/cortex/threads/{id}`` — update thread metadata (rename)."""
        payload = (
            _to_dict(body) if body is not None else ({"thread_name": thread_name} if thread_name is not None else {})
        )
        return self._request(
            "POST",
            _thread_path(thread_id),
            json_body=payload,
            options=with_sdk_operation(options, "threads.update"),
        )

    def delete(self, thread_id: int | str, *, options: RequestOptionsLike = None) -> Any:
        """DELETE ``/api/v2/cortex/threads/{id}`` — delete a thread and its messages."""
        return self._request(
            "DELETE",
            _thread_path(thread_id),
            options=with_sdk_operation(options, "threads.delete"),
        )

    def search(
        self,
        body: SearchBody | None = None,
        *,
        query: str | None = None,
        limit: int | None = None,
        query_type: Literal["FUZZY", "REGEX"] | None = None,
        agent_id: int | None = None,
        filter_expression: str | None = None,
        options: RequestOptionsLike = None,
    ) -> dict[str, Any] | Any:
        """POST ``/api/v2/cortex/threads/search`` — natural-language search.

        Either pass ``body=SearchThreadsRequest(...)`` or use the kwargs. ``query``
        is required unless a body is passed.

        Args:
            body: Ready-made search request; when given, the individual keyword arguments are ignored.
            query: Text to search for; required when ``body`` is not given.
            limit: Maximum number of matching threads to return.
            query_type: Matching mode, either ``"FUZZY"`` or ``"REGEX"``.
            agent_id: Restrict the search to this agent; when omitted, the search is scoped to the calling user.
            filter_expression: Filter expression the server applies to candidate matches before returning them.
            options: Per-request overrides such as timeout, retries, or a cancellation handle.

        Returns:
            The matching threads.
        """
        return self._request(
            "POST",
            THREADS_PATH + "/search",
            json_body=_search_body(body, query, limit, query_type, agent_id, filter_expression),
            options=with_sdk_operation(options, "threads.search"),
        )


class AsyncThreadsResource(_AsyncResource):
    """Asyncio twin of :class:`ThreadsResource`."""

    async def create(
        self,
        body: dict[str, Any] | None = None,
        *,
        origin_application: str | None = None,
        artifact_reference_ids: list[str] | None = None,
        parent_thread_id: str | None = None,
        parent_thread_message_id: str | None = None,
        options: RequestOptionsLike = None,
    ) -> dict[str, Any] | Any:
        """POST ``/api/v2/cortex/threads`` — create a thread."""
        return await self._request(
            "POST",
            THREADS_PATH,
            json_body=_create_body(
                body,
                origin_application,
                artifact_reference_ids,
                parent_thread_id,
                parent_thread_message_id,
            ),
            options=with_sdk_operation(options, "threads.create"),
        )

    async def list(
        self,
        *,
        origin_application: str | None = None,
        page_size: int | None = None,
        last_thread_id: int | None = None,
        task_name: str | None = None,
        task_id: str | None = None,
        options: RequestOptionsLike = None,
    ) -> AsyncThreadsPage | Any:
        """GET ``/api/v2/cortex/threads`` — list threads, newest first.

        Returns an :class:`~snowflake.cortex.agents.threads_page.AsyncThreadsPage`, which
        supports ``async for``.

        Args:
            origin_application: Only list threads created by this application.
            page_size: Maximum threads per page; defaults to 100.
            last_thread_id: Pagination cursor; only threads older than this thread id are returned.
            task_name: Only list threads associated with this task name.
            task_id: Only list threads associated with this task id.
            options: Per-request overrides such as timeout, retries, or a cancellation handle.

        Returns:
            A page of threads, or the raw list response under ``with_raw_response``.
        """
        size = page_size or DEFAULT_PAGE_SIZE
        filters = _list_params(origin_application, task_name, task_id)
        data = await self._request(
            "GET",
            THREADS_PATH,
            params={**filters, "page_size": size, "last_thread_id": last_thread_id},
            options=with_sdk_operation(options, "threads.list"),
        )
        if self._raw:
            return data
        return AsyncThreadsPage(
            self._client,
            THREADS_PATH,
            {k: v for k, v in filters.items() if v is not None},
            list(data or []),
            size,
            with_sdk_operation(options, "threads.list"),
        )

    async def describe(
        self,
        thread_id: int | str,
        *,
        page_size: int | None = None,
        last_message_id: int | None = None,
        message_type: Literal["conversation", "compaction"] | None = None,
        options: RequestOptionsLike = None,
    ) -> dict[str, Any] | Any:
        """GET ``/api/v2/cortex/threads/{id}`` — metadata plus a page of messages."""
        return await self._request(
            "GET",
            _thread_path(thread_id),
            params=_describe_params(page_size, last_message_id, message_type),
            options=with_sdk_operation(options, "threads.describe"),
        )

    async def messages(
        self,
        thread_id: int | str,
        *,
        page_size: int | None = None,
        last_message_id: int | None = None,
        message_type: Literal["conversation", "compaction"] | None = None,
        options: RequestOptionsLike = None,
    ) -> dict[str, Any] | Any:
        """Alias for :meth:`describe`."""
        return await self.describe(
            thread_id,
            page_size=page_size,
            last_message_id=last_message_id,
            message_type=message_type,
            options=with_sdk_operation(options, "threads.messages"),
        )

    async def update(
        self,
        thread_id: int | str,
        body: UpdateBody | None = None,
        *,
        thread_name: str | None = None,
        options: RequestOptionsLike = None,
    ) -> Any:
        """POST ``/api/v2/cortex/threads/{id}`` — update thread metadata (rename)."""
        payload = (
            _to_dict(body) if body is not None else ({"thread_name": thread_name} if thread_name is not None else {})
        )
        return await self._request(
            "POST",
            _thread_path(thread_id),
            json_body=payload,
            options=with_sdk_operation(options, "threads.update"),
        )

    async def delete(self, thread_id: int | str, *, options: RequestOptionsLike = None) -> Any:
        """DELETE ``/api/v2/cortex/threads/{id}``."""
        return await self._request(
            "DELETE",
            _thread_path(thread_id),
            options=with_sdk_operation(options, "threads.delete"),
        )

    async def search(
        self,
        body: SearchBody | None = None,
        *,
        query: str | None = None,
        limit: int | None = None,
        query_type: Literal["FUZZY", "REGEX"] | None = None,
        agent_id: int | None = None,
        filter_expression: str | None = None,
        options: RequestOptionsLike = None,
    ) -> dict[str, Any] | Any:
        """POST ``/api/v2/cortex/threads/search`` — natural-language search."""
        return await self._request(
            "POST",
            THREADS_PATH + "/search",
            json_body=_search_body(body, query, limit, query_type, agent_id, filter_expression),
            options=with_sdk_operation(options, "threads.search"),
        )


def _thread_path(thread_id: int | str) -> str:
    return f"{THREADS_PATH}/{encode_path_segment(str(thread_id))}"


__all__ = ["AsyncThreadsResource", "ThreadsResource"]
