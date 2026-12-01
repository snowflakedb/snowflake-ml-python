from __future__ import annotations

import json
from typing import Any

import httpx
from absl.testing import absltest, parameterized
from cortex_agent_test_support import (
    CortexAgentTestCase,
    json_response,
    make_async_client,
    make_client,
    run_async,
)

from snowflake.cortex.agents import CortexAgentError
from snowflake.cortex.agents.api_response import APIResponse

SPEC = {
    "origin_application": "coding_agent",
    "model": "auto",
    "messages": [
        {
            "role": "user",
            "content": [{"type": "text", "text": {"text": "old", "metadata": 1}, "future": True}],
        }
    ],
    "experimental": {
        "LastUserPromptInfo": {"LastUserPrompt": "old"},
        "codingAgent": {"Automation": True, "SandboxHooks": {"keep": 1}},
    },
    "mcp_servers": [{"keep": True}],
    "future": {"keep": 1},
}


def snapshot(state: str = "started", spec: dict[str, Any] = SPEC, **extra: Any) -> httpx.Response:
    return json_response({"state": state, "specification": json.dumps(spec), **extra})


class AutomationUpdateTest(CortexAgentTestCase):
    @parameterized.product(async_=[False, True], started=[False, True])  # type: ignore[misc]
    def test_partial_update_preserves_config_state_exact_name_and_alter_response(
        self, async_: bool, started: bool
    ) -> None:
        responses = [snapshot("started" if started else "suspended")]
        if started:
            responses.append(json_response({}))
        responses.append(json_response({"updated": True}, status=200, **{"x-snowflake-request-id": "alter-id"}))
        if started:
            responses.append(json_response({}))
        client, transport = (make_async_client if async_ else make_client)(responses)
        kwargs: dict[str, Any] = dict(
            prompt="new $$ ' \\ 日本",
            model="new-model",
            schedule="USING CRON 0 9 * * * UTC",
            display_name="Daily check",
        )
        name = 'Mixed"/Case'
        if async_:
            result = run_async(client.automations.update(name, **kwargs))
        else:
            result = client.automations.update(name, **kwargs)
        assert isinstance(result, APIResponse)
        self.assertEqual(result.response_body, {"updated": True})
        self.assertEqual(result.request_id, "alter-id")
        paths = [r.url.raw_path.decode() for r in transport.requests]
        base = "/api/v2/databases/%22USER%24%22/schemas/PUBLIC/agent-tasks/%22Mixed%22%22%2FCase%22"
        self.assertEqual(
            paths,
            ([base, base + ":suspend", base + ":alter", base + ":resume"] if started else [base, base + ":alter"]),
        )
        alter = json.loads(transport.requests[-2 if started else -1].content)
        self.assertEqual(alter["comment"], "Daily check")
        self.assertEqual(
            alter["schedule"],
            {
                "schedule_type": "CRON_TYPE",
                "cron_expr": "0 9 * * *",
                "timezone": "UTC",
            },
        )
        self.assertNotIn("$$", alter["specification"])
        actual = json.loads(alter["specification"])
        expected = json.loads(json.dumps(SPEC))
        expected["model"] = "new-model"
        expected["messages"][0]["content"][0]["text"]["text"] = kwargs["prompt"]
        expected["experimental"]["LastUserPromptInfo"]["LastUserPrompt"] = kwargs["prompt"]
        self.assertEqual(actual, expected)
        for r in transport.requests:
            self.assertEqual(r.headers["x-cortex-agent-sdk-operation"], "automations.update")

    @parameterized.parameters("dollar", "single")  # type: ignore[misc]
    def test_generated_sql_restores_saved_agent_target(self, literal: str) -> None:
        spec = {
            "messages": [{"role": "user", "content": [{"type": "text", "text": "old"}]}],
            "future": True,
        }
        payload = json.dumps(spec)
        target = '"DB"."PUBLIC"."Agent"'
        if literal == "dollar":
            definition = f"SELECT SYSTEM$CORTEX_DATA_AGENT_RUN_V2($${target}$$, $${payload}$$)"
        else:
            definition = (
                "SELECT SYSTEM$CORTEX_DATA_AGENT_RUN_V2('"
                + target
                + "', '"
                + payload.replace("\\", "\\\\").replace("'", "''")
                + "')"
            )
        client, transport = make_client(
            [json_response({"state": "suspended", "definition": definition}), json_response({})]
        )
        client.automations.update("TASK", prompt="new")
        actual = json.loads(json.loads(transport.requests[-1].content)["specification"])
        self.assertEqual(actual["agent_name"], target)
        self.assertIs(actual["future"], True)
        self.assertEqual(actual["messages"][0]["content"][0]["text"], "new")

    def test_schedule_only_update_does_not_need_or_replace_a_spec(self) -> None:
        client, transport = make_client([json_response({"state": "suspended"}), json_response({})])
        client.automations.update("TASK", schedule="120 MINUTES")
        self.assertEqual(
            json.loads(transport.requests[-1].content),
            {"schedule": {"schedule_type": "MINUTES_TYPE", "minutes": 120}},
        )

    @parameterized.product(async_=[False, True], failure=["get", "suspend", "alter", "resume"])  # type: ignore[misc]
    def test_failure_stops_sequence_without_restoring_uncertain_state(self, async_: bool, failure: str) -> None:
        order = ["get", "suspend", "alter", "resume"]
        index = order.index(failure)
        responses = [snapshot(), json_response({}), json_response({}), json_response({})][:index]
        responses.append(json_response({"message": "failed"}, 422))
        client, transport = (make_async_client if async_ else make_client)(responses)
        with self.assertRaises(CortexAgentError):
            if async_:
                run_async(client.automations.update("TASK", prompt="new"))
            else:
                client.automations.update("TASK", prompt="new")
        self.assertEqual(transport.call_count, index + 1)

    @parameterized.parameters(  # type: ignore[misc]
        {"params": {}},
        {"params": {"prompt": ""}},
        {"params": {"model": " "}},
        {"params": {"schedule": "1 MINUTE"}},
        {"params": {"schedule": "bad"}},
        {"params": {"display_name": "$$"}},
        {"params": {"display_name": "x" * 501}},
    )
    def test_invalid_patch_fails_before_read(self, params: dict[str, Any]) -> None:
        client, transport = make_client([snapshot()])
        with self.assertRaises(CortexAgentError):
            client.automations.update("TASK", **params)
        self.assertEqual(transport.call_count, 0)

    @parameterized.parameters(  # type: ignore[misc]
        ({"state": "unknown"}, {"prompt": "new"}),
        ({"state": "started", "specification": "invalid"}, {"prompt": "new"}),
        ({"state": "started", "specification": "{}"}, {"prompt": "new"}),
        (
            {"state": "started", "specification": '{"agent_name":"DB.PUBLIC.AGENT"}'},
            {"model": "new"},
        ),
    )
    def test_unrecoverable_spec_or_unsupported_state_fails_before_suspend(
        self, body: dict[str, Any], patch: dict[str, Any]
    ) -> None:
        client, transport = make_client([json_response(body)])
        with self.assertRaises(CortexAgentError):
            client.automations.update("TASK", **patch)
        self.assertEqual(transport.call_count, 1)


if __name__ == "__main__":
    absltest.main()
