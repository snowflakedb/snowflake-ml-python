"""Snowflake-hosted automations backed by AGENT TASKs in USER$.PUBLIC."""

from __future__ import annotations

import asyncio
import json
import math
import time
import uuid
from dataclasses import dataclass, replace
from typing import Any, Literal

import httpx

from .._path import encode_path_segment
from .._request_options import RequestOptions, RequestOptionsLike, with_sdk_operation
from .._resource import _AsyncResource, _SyncResource
from .._types import given_or
from ..api_response import APIResponse
from ..errors import APIConnectionAbortedError, CortexAgentError
from ._automation_update import update_plan, validate_patch
from ._coding_automation import coding_specification
from .agent import DataAgentTarget

_SQL_PATH = "/api/v2/statements"


@dataclass(frozen=True)
class AutomationResult:
    """SQL result, with all partitions mapped to column names.

    Values retain SQL API representation (usually strings or None).
    ``response`` is the original, unmodified first-partition HTTP response.
    An ``execute`` result confirms task submission, not completion of the agent run.
    """

    rows: list[dict[str, Any]]
    statement_handle: str
    response: APIResponse


class AutomationWaitTimeoutError(CortexAgentError):
    """Stopped waiting for SQL. The statement may still execute on Snowflake."""

    def __init__(self, statement_handle: str | None) -> None:
        self.statement_handle = statement_handle
        super().__init__(
            f"Stopped waiting for automation SQL (statement handle: {statement_handle}). "
            "The statement may still execute; check its status before resubmitting."
        )


def _identifier(value: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 255:
        raise CortexAgentError("Identifiers must be nonempty strings of at most 255 characters.")
    if any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise CortexAgentError("Identifiers cannot contain control characters.")
    return '"' + value.replace('"', '""') + '"'


def _task(name: str) -> str:
    return f"USER$.PUBLIC.{_identifier(name)}"


def _create_sql(name: str, schedule: str, specification: dict[str, Any]) -> str:
    if not isinstance(schedule, str) or not schedule.strip():
        raise CortexAgentError("schedule must be a nonempty Snowflake interval or USING CRON string.")
    schedule_literal = "'" + schedule.replace("\\", "\\\\").replace("'", "''") + "'"
    # JSON escapes round-trip dollars without letting a prompt close the SQL $$ literal.
    payload = json.dumps(specification, ensure_ascii=True, allow_nan=False).replace("$", "\\u0024")
    return f"CREATE AGENT TASK {_task(name)} SCHEDULE = {schedule_literal} FROM SPECIFICATION $${payload}$$"


def _agent_spec(agent: DataAgentTarget, prompt: str, resume_thread: bool) -> dict[str, Any]:
    if not isinstance(prompt, str) or not prompt.strip():
        raise CortexAgentError("prompt must be a nonempty string.")
    if not isinstance(resume_thread, bool):
        raise CortexAgentError("resume_thread must be a boolean.")
    specification: dict[str, Any] = {
        "agent_name": ".".join(
            (
                _identifier(agent["database"]),
                _identifier(agent["schema"]),
                _identifier(agent["name"]),
            )
        ),
        "origin_application": "sql_function",
        "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
    }
    if resume_thread:
        specification["resume_thread"] = True
    return specification


def _creation_spec(
    name: str,
    type: Literal["agent", "coding"],
    agent: DataAgentTarget | None,
    prompt: str,
    model: str,
    workspace_stage: str | None,
    resume_thread: bool,
    disable_email: bool,
) -> dict[str, Any]:
    if type == "coding":
        if agent is not None:
            raise CortexAgentError("agent is only supported for type='agent'.")
        return coding_specification(
            name,
            prompt,
            model=model,
            workspace_stage=workspace_stage,
            resume_thread=resume_thread,
            disable_email=disable_email,
        )
    if type != "agent":
        raise CortexAgentError("type must be 'agent' or 'coding'.")
    if agent is None:
        raise CortexAgentError("agent is required for type='agent'.")
    if model != "auto" or workspace_stage != "USER$.PUBLIC.DEFAULT$" or disable_email is not False:
        raise CortexAgentError("model, workspace_stage and disable_email require type='coding'.")
    return _agent_spec(agent, prompt, resume_thread)


class _Execution:
    def __init__(self, options: RequestOptionsLike, operation: str, wait_timeout: float) -> None:
        if not math.isfinite(wait_timeout) or wait_timeout <= 0:
            raise CortexAgentError("wait_timeout must be a positive finite number of seconds.")
        self.deadline = time.monotonic() + wait_timeout
        self.options = with_sdk_operation(options, operation)
        self.handle: str | None = None

    def remaining(self) -> float:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise AutomationWaitTimeoutError(self.handle)
        return remaining

    def request_options(
        self, client_timeout: httpx.Timeout | float | None, query: dict[str, Any] | None = None
    ) -> RequestOptions:
        self.check_cancel()
        remaining = self.remaining()
        timeout = given_or(self.options.timeout, client_timeout)
        if isinstance(timeout, httpx.Timeout):
            capped = httpx.Timeout(
                **{k: min(v, remaining) if v is not None else remaining for k, v in timeout.as_dict().items()}
            )
        else:
            capped = httpx.Timeout(min(timeout, remaining) if timeout is not None else remaining)
        return replace(
            self.options,
            timeout=capped,
            extra_query={**given_or(self.options.extra_query, {}), **(query or {})},
        )

    def check_cancel(self) -> None:
        cancel = given_or(self.options.cancel, None)
        if cancel is not None and cancel.is_set():
            raise APIConnectionAbortedError("Stopped waiting for automation SQL; it may still execute.")

    def pending(self, response: APIResponse) -> bool:
        body = response.response_body
        if not isinstance(body, dict):
            raise CortexAgentError("Expected an object from the SQL API.")
        handle = body.get("statementHandle")
        if isinstance(handle, str) and handle:
            self.handle = handle
        if response.status_code in (202, 429):
            if not self.handle:
                raise CortexAgentError("Pending SQL response did not include a statement handle.")
            return True
        return False

    def path(self) -> str:
        if not self.handle:
            raise CortexAgentError("SQL response did not include a statement handle.")
        return f"{_SQL_PATH}/{encode_path_segment(self.handle)}"

    def pause(self) -> None:
        delay = min(0.5, self.remaining())
        cancel = given_or(self.options.cancel, None)
        if cancel is not None:
            cancel.wait(delay)
        else:
            time.sleep(delay)
        self.check_cancel()


def _partitions(response: APIResponse) -> int:
    return len(response.response_body.get("resultSetMetaData", {}).get("partitionInfo", []))


def _result(response: APIResponse, extra_rows: list[list[Any]]) -> AutomationResult:
    body = response.response_body
    columns = [column["name"] for column in body.get("resultSetMetaData", {}).get("rowType", [])]
    data = [*body.get("data", []), *extra_rows]
    if any(len(row) != len(columns) for row in data):
        raise CortexAgentError("SQL result row width did not match column metadata.")
    handle = body.get("statementHandle")
    if not isinstance(handle, str) or not handle:
        raise CortexAgentError("SQL response did not include a statement handle.")
    return AutomationResult([dict(zip(columns, row, strict=True)) for row in data], handle, response)


def _partition_rows(response: APIResponse) -> list[list[Any]]:
    data = response.response_body
    if not isinstance(data, list) or any(not isinstance(row, list) for row in data):
        raise CortexAgentError("Expected an array of rows from a SQL result partition.")
    return data


class AutomationsResource(_SyncResource):
    """Manage personal AGENT TASKs using the client's existing SQL API authentication.

    Names are exact, case-sensitive identifiers. Creation never replaces a task
    and leaves it suspended by default; pass ``enabled=True`` or call ``resume``
    to enable its schedule.
    Tasks run under their owner's default role and default secondary roles.
    """

    def create(
        self,
        name: str,
        *,
        prompt: str,
        schedule: str,
        type: Literal["agent", "coding"] = "agent",
        agent: DataAgentTarget | None = None,
        model: str = "auto",
        workspace_stage: str | None = "USER$.PUBLIC.DEFAULT$",
        enabled: bool = False,
        resume_thread: bool = False,
        disable_email: bool = False,
        options: RequestOptionsLike = None,
        wait_timeout: float = 60,
    ) -> AutomationResult | APIResponse:
        """Create a saved-agent or CoCo automation, selected by type.

        type="agent" (default) requires an agent target; type="coding" supports
        model, workspace_stage and disable_email for unattended sandbox runs.
        enabled=True sends RESUME after CREATE. If resumption fails, the task
        already exists; check its state before retrying.

        Args:
            name: Exact, case-sensitive task name, created in ``USER$.PUBLIC``.
            prompt: User message the task sends to the agent on every run. Must be nonempty.
            schedule: Snowflake interval or ``USING CRON`` string that triggers the task.
            type: ``"agent"`` runs a saved data agent; ``"coding"`` runs an unattended CoCo sandbox session.
            agent: Database, schema and name of the saved agent to run. Required for ``type="agent"`` and
                rejected for ``type="coding"``.
            model: Model for a coding run; ``"auto"`` lets the service choose. Only valid for ``type="coding"``.
            workspace_stage: Fully qualified stage that holds the coding workspace, or ``None`` for no stage.
                Only valid for ``type="coding"``.
            enabled: Whether to resume the task after creating it. By default the task is created suspended.
            resume_thread: Whether each run continues the previous run's thread instead of starting a new one.
            disable_email: Whether to suppress the completion email for a coding run. Only valid for
                ``type="coding"``.
            options: Per-request overrides such as headers, retries and cancellation. A ``timeout`` here is
                capped by the time remaining in ``wait_timeout``.
            wait_timeout: Maximum seconds to wait for each SQL statement to finish. Must be positive and finite.

        Returns:
            The :class:`AutomationResult` for the CREATE statement, or its raw :class:`APIResponse` when called
            through ``with_raw_response``.
        """
        return self._create_specification(
            name,
            schedule,
            _creation_spec(name, type, agent, prompt, model, workspace_stage, resume_thread, disable_email),
            options,
            wait_timeout,
            enabled=enabled,
        )

    def _create_specification(
        self,
        name: str,
        schedule: str,
        specification: dict[str, Any],
        options: RequestOptionsLike,
        wait_timeout: float,
        *,
        enabled: bool = False,
    ) -> AutomationResult | APIResponse:
        if not isinstance(enabled, bool):
            raise CortexAgentError("enabled must be a boolean.")
        result = self._execute(_create_sql(name, schedule, specification), "automations.create", options, wait_timeout)
        if enabled:
            self.resume(name, options=options, wait_timeout=wait_timeout)
        return result

    def update(
        self,
        name: str,
        *,
        prompt: str | None = None,
        schedule: str | None = None,
        model: str | None = None,
        display_name: str | None = None,
        options: RequestOptionsLike = None,
    ) -> APIResponse:
        """Partially update a task, preserving unspecified configuration.

        Started tasks are suspended, altered, then resumed. An alter failure
        leaves the task suspended; a resume failure leaves the changes applied.
        Returns the alter endpoint's original response. Edits are not atomic;
        avoid concurrent updates to the same task.

        Args:
            name: Exact, case-sensitive name of the task in ``USER$.PUBLIC``.
            prompt: New prompt, replacing the user message stored in the task specification.
            schedule: New schedule, either at least ``60 MINUTES`` or a ``USING CRON`` expression with a time zone.
            model: New model for a coding task.
            display_name: New display name, stored as the task comment. At most 500 characters, without ``$$``.
            options: Per-request overrides such as headers, retries and cancellation.

        Returns:
            The original response from the alter endpoint.
        """
        body = validate_patch(prompt, schedule, model, display_name)
        path = "/api/v2/databases/%22USER%24%22/schemas/PUBLIC/agent-tasks/" + encode_path_segment(_identifier(name))
        request_options = with_sdk_operation(options, "automations.update")
        snapshot = self._client.request_with_response("GET", path, options=request_options)
        body, was_started = update_plan(snapshot.response_body, body, prompt, model)
        if was_started:
            self._client.request_with_response("POST", path + ":suspend", options=request_options)
        result = self._client.request_with_response("POST", path + ":alter", json_body=body, options=request_options)
        if was_started:
            self._client.request_with_response("POST", path + ":resume", options=request_options)
        return result

    def list(self, *, options: RequestOptionsLike = None, wait_timeout: float = 60) -> AutomationResult | APIResponse:
        """List all AGENT TASKs in USER$.PUBLIC, including tasks created outside this SDK."""
        return self._execute("SHOW AGENT TASKS IN SCHEMA USER$.PUBLIC", "automations.list", options, wait_timeout)

    def describe(
        self, name: str, *, options: RequestOptionsLike = None, wait_timeout: float = 60
    ) -> AutomationResult | APIResponse:
        """Read the task definition, schedule, and state."""
        return self._execute(f"DESCRIBE TASK {_task(name)}", "automations.describe", options, wait_timeout)

    def execute(
        self, name: str, *, options: RequestOptionsLike = None, wait_timeout: float = 60
    ) -> AutomationResult | APIResponse:
        """Submit an immediate run; does not wait for the agent run to finish."""
        return self._execute(f"EXECUTE TASK {_task(name)}", "automations.execute", options, wait_timeout)

    def suspend(
        self, name: str, *, options: RequestOptionsLike = None, wait_timeout: float = 60
    ) -> AutomationResult | APIResponse:
        """Pause the task's schedule."""
        return self._execute(f"ALTER TASK {_task(name)} SUSPEND", "automations.suspend", options, wait_timeout)

    def resume(
        self, name: str, *, options: RequestOptionsLike = None, wait_timeout: float = 60
    ) -> AutomationResult | APIResponse:
        """Enable the task's schedule."""
        return self._execute(f"ALTER TASK {_task(name)} RESUME", "automations.resume", options, wait_timeout)

    def delete(
        self, name: str, *, options: RequestOptionsLike = None, wait_timeout: float = 60
    ) -> AutomationResult | APIResponse:
        """Drop the AGENT TASK."""
        return self._execute(f"DROP TASK {_task(name)}", "automations.delete", options, wait_timeout)

    def _execute(
        self, sql: str, operation: str, options: RequestOptionsLike, wait_timeout: float
    ) -> AutomationResult | APIResponse:
        execution = _Execution(options, operation, wait_timeout)
        # The transport can replay POSTs on retries/auth refresh; keep those replays deduplicated.
        response = self._client.request_with_response(
            "POST",
            _SQL_PATH,
            json_body={"statement": sql},
            options=execution.request_options(self._client.timeout, {"requestId": str(uuid.uuid4()), "retry": "true"}),
        )
        while execution.pending(response):
            execution.pause()
            response = self._client.request_with_response(
                "GET",
                execution.path(),
                accepted_statuses=frozenset({429}),
                options=execution.request_options(self._client.timeout),
            )
        if self._raw:
            return response
        extra_rows: list[list[Any]] = []
        for partition in range(1, _partitions(response)):
            extra_rows.extend(
                _partition_rows(
                    self._client.request_with_response(
                        "GET",
                        execution.path(),
                        options=execution.request_options(self._client.timeout, {"partition": partition}),
                    )
                )
            )
        return _result(response, extra_rows)


class AsyncAutomationsResource(_AsyncResource):
    """Asyncio twin of AutomationsResource. Cancel the task to stop waiting locally."""

    async def create(
        self,
        name: str,
        *,
        prompt: str,
        schedule: str,
        type: Literal["agent", "coding"] = "agent",
        agent: DataAgentTarget | None = None,
        model: str = "auto",
        workspace_stage: str | None = "USER$.PUBLIC.DEFAULT$",
        enabled: bool = False,
        resume_thread: bool = False,
        disable_email: bool = False,
        options: RequestOptionsLike = None,
        wait_timeout: float = 60,
    ) -> AutomationResult | APIResponse:
        """Create a saved-agent or CoCo automation, selected by type.

        type="agent" (default) requires an agent target; type="coding" supports
        model, workspace_stage and disable_email for unattended sandbox runs.
        enabled=True sends RESUME after CREATE. If resumption fails, the task
        already exists; check its state before retrying.

        Args:
            name: Exact, case-sensitive task name, created in ``USER$.PUBLIC``.
            prompt: User message the task sends to the agent on every run. Must be nonempty.
            schedule: Snowflake interval or ``USING CRON`` string that triggers the task.
            type: ``"agent"`` runs a saved data agent; ``"coding"`` runs an unattended CoCo sandbox session.
            agent: Database, schema and name of the saved agent to run. Required for ``type="agent"`` and
                rejected for ``type="coding"``.
            model: Model for a coding run; ``"auto"`` lets the service choose. Only valid for ``type="coding"``.
            workspace_stage: Fully qualified stage that holds the coding workspace, or ``None`` for no stage.
                Only valid for ``type="coding"``.
            enabled: Whether to resume the task after creating it. By default the task is created suspended.
            resume_thread: Whether each run continues the previous run's thread instead of starting a new one.
            disable_email: Whether to suppress the completion email for a coding run. Only valid for
                ``type="coding"``.
            options: Per-request overrides such as headers, retries and cancellation. A ``timeout`` here is
                capped by the time remaining in ``wait_timeout``.
            wait_timeout: Maximum seconds to wait for each SQL statement to finish. Must be positive and finite.

        Returns:
            The :class:`AutomationResult` for the CREATE statement, or its raw :class:`APIResponse` when called
            through ``with_raw_response``.
        """
        return await self._create_specification(
            name,
            schedule,
            _creation_spec(name, type, agent, prompt, model, workspace_stage, resume_thread, disable_email),
            options,
            wait_timeout,
            enabled=enabled,
        )

    async def _create_specification(
        self,
        name: str,
        schedule: str,
        specification: dict[str, Any],
        options: RequestOptionsLike,
        wait_timeout: float,
        *,
        enabled: bool = False,
    ) -> AutomationResult | APIResponse:
        if not isinstance(enabled, bool):
            raise CortexAgentError("enabled must be a boolean.")
        result = await self._execute(
            _create_sql(name, schedule, specification), "automations.create", options, wait_timeout
        )
        if enabled:
            await self.resume(name, options=options, wait_timeout=wait_timeout)
        return result

    async def update(
        self,
        name: str,
        *,
        prompt: str | None = None,
        schedule: str | None = None,
        model: str | None = None,
        display_name: str | None = None,
        options: RequestOptionsLike = None,
    ) -> APIResponse:
        """Partially update a task, preserving unspecified configuration.

        Started tasks are suspended, altered, then resumed. An alter failure
        leaves the task suspended; a resume failure leaves the changes applied.
        Returns the alter endpoint's original response. Edits are not atomic;
        avoid concurrent updates to the same task.

        Args:
            name: Exact, case-sensitive name of the task in ``USER$.PUBLIC``.
            prompt: New prompt, replacing the user message stored in the task specification.
            schedule: New schedule, either at least ``60 MINUTES`` or a ``USING CRON`` expression with a time zone.
            model: New model for a coding task.
            display_name: New display name, stored as the task comment. At most 500 characters, without ``$$``.
            options: Per-request overrides such as headers, retries and cancellation.

        Returns:
            The original response from the alter endpoint.
        """
        body = validate_patch(prompt, schedule, model, display_name)
        path = "/api/v2/databases/%22USER%24%22/schemas/PUBLIC/agent-tasks/" + encode_path_segment(_identifier(name))
        request_options = with_sdk_operation(options, "automations.update")
        snapshot = await self._client.request_with_response("GET", path, options=request_options)
        body, was_started = update_plan(snapshot.response_body, body, prompt, model)
        if was_started:
            await self._client.request_with_response("POST", path + ":suspend", options=request_options)
        result = await self._client.request_with_response(
            "POST", path + ":alter", json_body=body, options=request_options
        )
        if was_started:
            await self._client.request_with_response("POST", path + ":resume", options=request_options)
        return result

    async def list(
        self, *, options: RequestOptionsLike = None, wait_timeout: float = 60
    ) -> AutomationResult | APIResponse:
        """List AGENT TASKs in USER$.PUBLIC."""
        return await self._execute("SHOW AGENT TASKS IN SCHEMA USER$.PUBLIC", "automations.list", options, wait_timeout)

    async def describe(
        self, name: str, *, options: RequestOptionsLike = None, wait_timeout: float = 60
    ) -> AutomationResult | APIResponse:
        return await self._execute(f"DESCRIBE TASK {_task(name)}", "automations.describe", options, wait_timeout)

    async def execute(
        self, name: str, *, options: RequestOptionsLike = None, wait_timeout: float = 60
    ) -> AutomationResult | APIResponse:
        """Submit an immediate run; does not wait for the agent run to finish."""
        return await self._execute(f"EXECUTE TASK {_task(name)}", "automations.execute", options, wait_timeout)

    async def suspend(
        self, name: str, *, options: RequestOptionsLike = None, wait_timeout: float = 60
    ) -> AutomationResult | APIResponse:
        return await self._execute(f"ALTER TASK {_task(name)} SUSPEND", "automations.suspend", options, wait_timeout)

    async def resume(
        self, name: str, *, options: RequestOptionsLike = None, wait_timeout: float = 60
    ) -> AutomationResult | APIResponse:
        return await self._execute(f"ALTER TASK {_task(name)} RESUME", "automations.resume", options, wait_timeout)

    async def delete(
        self, name: str, *, options: RequestOptionsLike = None, wait_timeout: float = 60
    ) -> AutomationResult | APIResponse:
        return await self._execute(f"DROP TASK {_task(name)}", "automations.delete", options, wait_timeout)

    async def _execute(
        self, sql: str, operation: str, options: RequestOptionsLike, wait_timeout: float
    ) -> AutomationResult | APIResponse:
        execution = _Execution(options, operation, wait_timeout)
        response = await self._client.request_with_response(
            "POST",
            _SQL_PATH,
            json_body={"statement": sql},
            options=execution.request_options(self._client.timeout, {"requestId": str(uuid.uuid4()), "retry": "true"}),
        )
        while execution.pending(response):
            await asyncio.sleep(min(0.5, execution.remaining()))
            response = await self._client.request_with_response(
                "GET",
                execution.path(),
                accepted_statuses=frozenset({429}),
                options=execution.request_options(self._client.timeout),
            )
        if self._raw:
            return response
        extra_rows: list[list[Any]] = []
        for partition in range(1, _partitions(response)):
            extra_rows.extend(
                _partition_rows(
                    await self._client.request_with_response(
                        "GET",
                        execution.path(),
                        options=execution.request_options(self._client.timeout, {"partition": partition}),
                    )
                )
            )
        return _result(response, extra_rows)


__all__ = [
    "AutomationResult",
    "AutomationsResource",
    "AutomationWaitTimeoutError",
    "AsyncAutomationsResource",
]
