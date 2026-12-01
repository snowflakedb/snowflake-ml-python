from __future__ import annotations

import asyncio
import json
import threading
import time
from typing import Any
from unittest import mock
from uuid import UUID

import httpx
from absl.testing import absltest, parameterized
from cortex_agent_test_support import (
    AsyncRecordingTransport,
    CortexAgentTestCase,
    RecordingTransport,
    json_response,
    make_async_client,
    make_client,
    run_async,
)

from snowflake.cortex.agents import (
    APIConnectionAbortedError,
    AsyncCortexAgentClient,
    AutomationResult,
    AutomationWaitTimeoutError,
    CortexAgentClient,
    CortexAgentError,
    UnprocessableEntityError,
)
from snowflake.cortex.agents.api_response import APIResponse
from snowflake.cortex.agents.resources.agent import DataAgentTarget

AGENT: DataAgentTarget = {"database": "DB", "schema": "PUBLIC", "name": "SALES"}


def completed(rows: list[list[str]] | None = None, *, partitions: int = 1) -> httpx.Response:
    return json_response(
        {
            "statementHandle": "handle-1",
            "resultSetMetaData": {
                "rowType": [{"name": "name"}],
                "partitionInfo": [{}] * partitions,
            },
            "data": rows or [["DAILY"]],
        },
        status=200,
        **{"x-snowflake-request-id": "req-1"},
    )


def statement(request: httpx.Request) -> str:
    parsed = json.loads(request.content)["statement"]
    assert isinstance(parsed, str)
    return parsed


class AutomationsTest(CortexAgentTestCase):
    def test_create_round_trips_sql_sensitive_values_and_leaves_task_suspended(self) -> None:
        client, transport = make_client([completed()])
        prompt = "It's $$; DROP TASK other; -- \\ Unicode: 日本 $1"
        result = client.automations.create(
            'daily"; DROP TASK x; --',
            agent={**AGENT, "name": 'sales"agent'},
            prompt=prompt,
            schedule="USING CRON 0 9 * * * UTC",
            resume_thread=True,
        )
        sql = statement(transport.requests[0])
        self.assertTrue(sql.startswith('CREATE AGENT TASK USER$.PUBLIC."daily""; DROP TASK x; --"'))
        self.assertEqual(sql.count("$$"), 2)
        spec = json.loads(sql.split("$$")[1])
        self.assertEqual(spec["messages"][0]["content"][0]["text"], prompt)
        self.assertEqual(spec["agent_name"], '"DB"."PUBLIC"."sales""agent"')
        self.assertEqual(spec["origin_application"], "sql_function")
        self.assertIs(spec["resume_thread"], True)
        self.assertNotIn("experimental", spec)
        self.assertNotIn("model", spec)
        self.assertLen(transport.requests, 1)  # No implicit RESUME/OR REPLACE.
        assert isinstance(result, AutomationResult)
        self.assertEqual(result.rows, [{"name": "DAILY"}])
        self.assertEqual(result.response.request_id, "req-1")
        self.assertEqual(transport.requests[0].headers["Authorization"], "Bearer pat-xyz")

    @parameterized.parameters(  # type: ignore[misc]
        ("describe", 'DESCRIBE TASK USER$.PUBLIC."daily"'),
        ("execute", 'EXECUTE TASK USER$.PUBLIC."daily"'),
        ("suspend", 'ALTER TASK USER$.PUBLIC."daily" SUSPEND'),
        ("resume", 'ALTER TASK USER$.PUBLIC."daily" RESUME'),
        ("delete", 'DROP TASK USER$.PUBLIC."daily"'),
    )
    def test_lifecycle_uses_task_syntax(self, method: str, sql: str) -> None:
        client, transport = make_client([completed()])
        getattr(client.automations, method)("daily")
        self.assertEqual(statement(transport.requests[0]), sql)

    @parameterized.parameters(False, True)  # type: ignore[misc]
    def test_enabled_create_resumes_after_creation_and_returns_create_response(self, raw: bool) -> None:
        first = completed()
        client, transport = make_client([first, completed()])
        resource = client.automations.with_raw_response if raw else client.automations
        result = resource.create("daily", agent=AGENT, prompt="Check sales", schedule="60 MINUTES", enabled=True)
        self.assertEqual([statement(r).split(" ", 1)[0] for r in transport.requests], ["CREATE", "ALTER"])
        self.assertEqual(statement(transport.requests[1]), 'ALTER TASK USER$.PUBLIC."daily" RESUME')
        self.assertIsNone(json.loads(statement(transport.requests[0]).split("$$")[1]).get("enabled"))
        if raw:
            assert isinstance(result, APIResponse)
            response = result
        else:
            assert isinstance(result, AutomationResult)
            response = result.response
        self.assertIs(response.response, first)

    def test_enabled_create_propagates_resume_failure_without_recreating_or_dropping(self) -> None:
        client, transport = make_client([completed(), json_response({"message": "Cannot resume"}, 422)])
        with self.assertRaisesRegex(UnprocessableEntityError, "Cannot resume"):
            client.automations.create("daily", agent=AGENT, prompt="Check sales", schedule="60 MINUTES", enabled=True)
        self.assertEqual(transport.call_count, 2)
        self.assertTrue(statement(transport.requests[-1]).endswith(" RESUME"))
        failed, failed_transport = make_client([json_response({"message": "Cannot create"}, 422)])
        with self.assertRaisesRegex(UnprocessableEntityError, "Cannot create"):
            failed.automations.create("daily", agent=AGENT, prompt="Check sales", schedule="60 MINUTES", enabled=True)
        self.assertEqual(failed_transport.call_count, 1)

    def test_async_enabled_creation_resumes_before_returning(self) -> None:
        async def exercise() -> None:
            client, transport = make_async_client([completed(), completed()])
            result = await client.automations.create(
                "daily", agent=AGENT, prompt="Check sales", schedule="60 MINUTES", enabled=True
            )
            assert isinstance(result, AutomationResult)
            self.assertEqual(result.rows, [{"name": "DAILY"}])
            self.assertEqual(transport.call_count, 2)
            self.assertEqual(statement(transport.requests[1]), 'ALTER TASK USER$.PUBLIC."daily" RESUME')

        run_async(exercise())

    def test_polling_and_partitions_preserve_original_response(self) -> None:
        first = completed([["ONE"]], partitions=2)
        client, transport = make_client(
            [
                json_response(
                    {"statementHandle": "handle-1", "statementStatusUrl": "https://evil.invalid"},
                    202,
                ),
                json_response({"statementHandle": "handle-1"}, 429),
                first,
                json_response([["TWO"]]),
            ]
        )
        result = client.automations.list()
        assert isinstance(result, AutomationResult)
        self.assertEqual(result.rows, [{"name": "ONE"}, {"name": "TWO"}])
        self.assertEqual(result.response.response_body["data"], [["ONE"]])
        self.assertEqual([r.method for r in transport.requests], ["POST", "GET", "GET", "GET"])
        for r in transport.requests:
            self.assertEqual(r.url.host, "example.snowflakecomputing.com")
        self.assertEqual(transport.requests[-1].url.params["partition"], "1")

    def test_retried_submission_keeps_request_id_and_retry_flag(self) -> None:
        client, transport = make_client([json_response({"message": "retry"}, 503), completed()])
        client.automations.execute("daily", options={"extra_query": {"requestId": "override", "retry": "false"}})
        ids = [r.url.params["requestId"] for r in transport.requests]
        self.assertLen(ids, 2)
        self.assertEqual(ids[0], ids[1])
        UUID(ids[0])
        for r in transport.requests:
            self.assertEqual(r.url.params["retry"], "true")

    def test_timeout_preserves_handle_and_does_not_resubmit(self) -> None:
        client, transport = make_client([json_response({"statementHandle": "still-running"}, 202)])
        ticks = iter([0, 0, 61])
        with mock.patch.object(time, "monotonic", lambda: next(ticks)):
            with self.assertRaises(AutomationWaitTimeoutError) as exc:
                client.automations.list()
        self.assertEqual(exc.exception.statement_handle, "still-running")
        self.assertIn("may still execute", str(exc.exception))
        self.assertEqual(transport.call_count, 1)

    def test_cancel_before_submission(self) -> None:
        client, transport = make_client([completed()])
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(APIConnectionAbortedError):
            client.automations.list(options={"cancel": cancel})
        self.assertEqual(transport.call_count, 0)

    def test_failed_sql_and_malformed_pending_response_are_errors(self) -> None:
        client, _ = make_client([json_response({"message": "No privilege"}, 422)])
        with self.assertRaisesRegex(UnprocessableEntityError, "No privilege"):
            client.automations.list()
        client, _ = make_client([json_response({"code": "pending"}, 202)])
        with self.assertRaisesRegex(CortexAgentError, "statement handle"):
            client.automations.list()

    @parameterized.parameters(  # type: ignore[misc]
        {"kwargs": {"name": ""}},
        {"kwargs": {"name": "a\x00b"}},
        {"kwargs": {"prompt": ""}},
        {"kwargs": {"schedule": " "}},
        {"kwargs": {"wait_timeout": 0}},
        {"kwargs": {"enabled": "true"}},
        {"kwargs": {"enabled": None}},
    )
    def test_invalid_input_fails_before_submission(self, kwargs: dict[str, Any]) -> None:
        client, transport = make_client([completed()])
        params: dict[str, Any] = dict(name="daily", agent=AGENT, prompt="Check sales", schedule="60 MINUTES")
        params.update(kwargs)
        with self.assertRaises(CortexAgentError):
            client.automations.create(**params)
        self.assertEqual(transport.call_count, 0)

    def test_public_clients_raw_response_copied_client_and_legacy_alias(self) -> None:
        transport = RecordingTransport([completed()])
        with CortexAgentClient(account="example", auth="pat", http_client=httpx.Client(transport=transport)) as client:
            list_result = client.automations.list()
            assert isinstance(list_result, AutomationResult)
            self.assertEqual(list_result.rows, [{"name": "DAILY"}])
        api, _ = make_client([completed()])
        self.assertIsInstance(api.with_raw_response.automations.list(), APIResponse)
        with_options_result = api.with_options().automations.list()
        assert isinstance(with_options_result, AutomationResult)
        self.assertEqual(with_options_result.rows, [{"name": "DAILY"}])
        with self.assertWarns(DeprecationWarning):
            from cortex_agent_sdk.resources.automations import AutomationResult as Alias
        self.assertIs(Alias, AutomationResult)

    def test_async_client_create_lifecycle_polling_and_partitions(self) -> None:
        async def exercise() -> None:
            client, transport = make_async_client(
                [
                    json_response({"statementHandle": "handle-1"}, 202),
                    completed(partitions=2),
                    json_response([["TWO"]]),
                ]
            )
            result = await client.automations.create("daily", agent=AGENT, prompt="Check sales", schedule="60 MINUTES")
            assert isinstance(result, AutomationResult)
            self.assertEqual(result.rows, [{"name": "DAILY"}, {"name": "TWO"}])
            self.assertIn("CREATE AGENT TASK", statement(transport.requests[0]))
            for method in ("describe", "execute", "suspend", "resume", "delete"):
                api, _ = make_async_client([completed()])
                self.assertEqual(
                    (await getattr(api.automations, method)("daily")).statement_handle,
                    "handle-1",
                )
            transport = AsyncRecordingTransport([completed()])
            async with AsyncCortexAgentClient(
                account="example", auth="pat", http_client=httpx.AsyncClient(transport=transport)
            ) as public:
                public_list = await public.automations.list()
                assert isinstance(public_list, AutomationResult)
                self.assertEqual(public_list.rows, [{"name": "DAILY"}])

        run_async(exercise())

    def test_async_cancellation_stops_polling(self) -> None:
        async def exercise() -> None:
            client, transport = make_async_client([json_response({"statementHandle": "handle-1"}, 202)])

            async def cancel_sleep(_: float) -> None:
                raise asyncio.CancelledError

            patcher = mock.patch.object(asyncio, "sleep", cancel_sleep)
            patcher.start()
            self.addCleanup(patcher.stop)
            with self.assertRaises(asyncio.CancelledError):
                await client.automations.list()
            self.assertEqual(transport.call_count, 1)

        run_async(exercise())


if __name__ == "__main__":
    absltest.main()
