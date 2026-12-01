"""``client.feedback`` — end-user feedback on a specific agent run.

Logs thumbs-up / thumbs-down and optional free text against a ``request_id``
produced by a prior ``agent.run(...)`` call, feeding Snowflake's internal
feedback dataset for the named data agent.

Endpoint (from ``cortex-data-agent.yaml``)::

    POST /api/v2/databases/{db}/schemas/{s}/agents/{name}:feedback

Requires a registered data agent (see
:meth:`AgentResource.create <snowflake.cortex.agents.resources.agent.AgentResource.create>`).
The lite path (inline agent spec) has no feedback endpoint.

The ``request_id`` to send is the ``x-snowflake-request-id`` of the run — read it
from :attr:`AgentRunStream.request_id
<snowflake.cortex.agents.streaming.run_stream.AgentRunStream.request_id>`,
:attr:`AgentResponseView.request_id
<snowflake.cortex.agents.views.agent_response.AgentResponseView.request_id>`, or
``client.request_with_response(...).request_id``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from .._generated.data_agent import SendFeedbackRequest
from .._path import encode_path_segment
from .._request_options import RequestOptionsLike, with_sdk_operation
from .._resource import _AsyncResource, _SyncResource
from ..errors import CortexAgentError

if TYPE_CHECKING:
    from .agent import DataAgentTarget

FeedbackBody = SendFeedbackRequest | dict[str, Any]


def _to_dict(body: Any) -> dict[str, Any]:
    if isinstance(body, BaseModel):
        return body.model_dump(mode="json", exclude_none=True, by_alias=True)
    if body is None:
        return {}
    return dict(body)


def _feedback_path(db: str, sch: str, nm: str) -> str:
    database_segment = encode_path_segment(db, allow_empty=True)
    schema_segment = encode_path_segment(sch, allow_empty=True)
    return f"/api/v2/databases/{database_segment}/schemas/{schema_segment}/agents/{encode_path_segment(nm)}:feedback"


def _feedback_body(
    body: Any,
    request_id: str | None,
    orig_request_id: str | None,
    positive: bool | None,
    feedback_message: str | None,
    categories: list[str] | None,
    thread_id: int | None,
) -> dict[str, Any]:
    if body is not None:
        return _to_dict(body)
    built: dict[str, Any] = {}
    for key, value in (
        ("request_id", request_id),
        ("orig_request_id", orig_request_id),
        ("positive", positive),
        ("feedback_message", feedback_message),
        ("categories", categories),
        ("thread_id", thread_id),
    ):
        if value is not None:
            built[key] = value
    return built


class FeedbackResource(_SyncResource):
    """Send feedback on a data-agent response."""

    def send(
        self,
        body: FeedbackBody | None = None,
        *,
        target: DataAgentTarget | None = None,
        database: str | None = None,
        schema: str | None = None,
        name: str | None = None,
        request_id: str | None = None,
        orig_request_id: str | None = None,
        positive: bool | None = None,
        feedback_message: str | None = None,
        categories: list[str] | None = None,
        thread_id: int | None = None,
        options: RequestOptionsLike = None,
    ) -> Any:
        """POST ``/api/v2/databases/{db}/schemas/{sch}/agents/{name}:feedback``.

        Identify the agent with ``target={"database":..., "schema":..., "name":...}``
        or the three keyword arguments. Pass ``body=SendFeedbackRequest(...)`` for
        typed input, or use the individual kwargs (``request_id=...``,
        ``positive=...``, ...).

        Args:
            body: Feedback request, as a ``SendFeedbackRequest`` model or a dict. When given, the individual feedback
                keyword arguments are ignored.
            target: Mapping with ``database``, ``schema`` and ``name`` identifying the agent. Takes precedence over
                the individual keyword arguments.
            database: Database containing the agent. Used when ``target`` is not given.
            schema: Schema containing the agent. Used when ``target`` is not given.
            name: Name of the data agent the feedback is for. Used when ``target`` is not given.
            request_id: Id of the message the feedback refers to, typically the ``x-snowflake-request-id`` of the
                agent run.
            orig_request_id: Request id of the message associated with the feedback.
            positive: ``True`` for thumbs-up, ``False`` for thumbs-down.
            feedback_message: Optional free-text feedback.
            categories: Optional list of category labels describing the feedback.
            thread_id: Optional id of the thread the run belongs to.
            options: Per-request overrides such as timeout, retries and headers.

        Returns:
            The parsed JSON response from the server.
        """
        db, sch, nm = _resolve_target(target, database, schema, name)
        return self._request(
            "POST",
            _feedback_path(db, sch, nm),
            json_body=_feedback_body(
                body,
                request_id,
                orig_request_id,
                positive,
                feedback_message,
                categories,
                thread_id,
            ),
            options=with_sdk_operation(options, "feedback.send"),
        )


class AsyncFeedbackResource(_AsyncResource):
    """Asyncio twin of :class:`FeedbackResource`."""

    async def send(
        self,
        body: FeedbackBody | None = None,
        *,
        target: DataAgentTarget | None = None,
        database: str | None = None,
        schema: str | None = None,
        name: str | None = None,
        request_id: str | None = None,
        orig_request_id: str | None = None,
        positive: bool | None = None,
        feedback_message: str | None = None,
        categories: list[str] | None = None,
        thread_id: int | None = None,
        options: RequestOptionsLike = None,
    ) -> Any:
        """POST ``/api/v2/databases/{db}/schemas/{sch}/agents/{name}:feedback``."""
        db, sch, nm = _resolve_target(target, database, schema, name)
        return await self._request(
            "POST",
            _feedback_path(db, sch, nm),
            json_body=_feedback_body(
                body,
                request_id,
                orig_request_id,
                positive,
                feedback_message,
                categories,
                thread_id,
            ),
            options=with_sdk_operation(options, "feedback.send"),
        )


def _resolve_target(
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
            "feedback.send: pass either target={'database': ..., 'schema': ..., 'name': ...} "
            "or database=, schema=, and name=."
        )
    return db, sch, nm


__all__ = ["AsyncFeedbackResource", "FeedbackBody", "FeedbackResource"]
