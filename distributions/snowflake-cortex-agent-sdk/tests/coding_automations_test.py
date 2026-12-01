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
from snowflake.cortex.agents.resources.agent import DataAgentTarget


def completed() -> httpx.Response:
    return json_response({"statementHandle": "handle-1", "data": [], "resultSetMetaData": {"rowType": []}})


def specification(request: httpx.Request) -> dict[str, Any]:
    sql = json.loads(request.content)["statement"]
    assert sql.startswith('CREATE AGENT TASK USER$.PUBLIC."DAILY_CHECK"')
    assert sql.count("$$") == 2
    parsed = json.loads(sql.split("$$")[1])
    assert isinstance(parsed, dict)
    return parsed


class CodingAutomationsTest(CortexAgentTestCase):
    def test_coco_unattended_contract_default_scope_and_workspace(self) -> None:
        client, transport = make_client([completed()])
        prompt = "Review the workspace; don't change anything. $$ 日本 \\ $1"
        client.automations.create("DAILY_CHECK", type="coding", prompt=prompt, schedule="60 MINUTES")
        spec = specification(transport.requests[0])
        self.assertEqual(spec["origin_application"], "coding_agent")
        self.assertNotIn("agent_name", spec)
        self.assertEqual(spec["model"], "auto")
        self.assertEqual(
            spec["messages"][0]["content"][0],
            {
                "type": "text",
                "text": prompt,
                "is_user_prompt": True,
            },
        )
        exp = spec["experimental"]
        self.assertIs(exp["EnableSandboxPermissionSystem"], False)
        self.assertIs(exp["EnableToolPermissionSystem"], False)
        self.assertEqual(exp["LastUserPromptInfo"]["LastUserPrompt"], prompt)
        coding = exp["codingAgent"]
        self.assertIs(coding["SandboxEnable"], True)
        self.assertIs(coding["HeadlessSandboxClient"], True)
        self.assertIs(coding["Automation"], True)  # CoCo's default read-only Snowflake scope.
        self.assertEqual(coding["sessionId"], "coco-routine:daily_check")
        self.assertEqual(coding["systemPromptInternal"]["attributes"]["WorkingDirectory"], "/workspace")
        self.assertNotIn("restricted_session_scope", exp)
        self.assertNotIn("disableAutomationEmail", coding)
        self.assertEqual(
            exp["VStages"],
            [
                {
                    "stage_name": "USER$.PUBLIC.DEFAULT$",
                    "vstage_namespace": "workspace",
                    "mount_path": "/workspace",
                }
            ],
        )
        self.assertNotIn("resume_thread", spec)
        self.assertEqual(transport.call_count, 1)  # Creation stays suspended.
        self.assertEqual(transport.requests[0].headers["x-cortex-agent-sdk-operation"], "automations.create")

    def test_coco_model_workspace_resume_and_email_options(self) -> None:
        client, transport = make_client([completed()])
        stage = '"Mixed.Db"."PUBLIC"."work""space"'
        client.automations.create(
            "DAILY_CHECK",
            type="coding",
            prompt="Check sales",
            schedule="60 MINUTES",
            model="custom-model",
            workspace_stage=stage,
            resume_thread=True,
            disable_email=True,
        )
        spec = specification(transport.requests[0])
        self.assertEqual(spec["model"], "custom-model")
        self.assertIs(spec["resume_thread"], True)
        self.assertEqual(spec["experimental"]["VStages"][0]["stage_name"], stage)
        self.assertIs(spec["experimental"]["codingAgent"]["disableAutomationEmail"], True)
        client.automations.create(
            "DAILY_CHECK",
            type="coding",
            prompt="Check sales",
            schedule="60 MINUTES",
            workspace_stage=None,
        )
        self.assertNotIn("VStages", specification(transport.requests[1])["experimental"])

    def test_coco_enabled_creation_activates_the_schedule(self) -> None:
        client, transport = make_client([completed(), completed()])
        client.automations.create(
            "DAILY_CHECK", type="coding", prompt="Check sales", schedule="60 MINUTES", enabled=True
        )
        self.assertEqual(transport.call_count, 2)
        self.assertEqual(
            json.loads(transport.requests[1].content)["statement"],
            'ALTER TASK USER$.PUBLIC."DAILY_CHECK" RESUME',
        )
        self.assertNotIn("enabled", specification(transport.requests[0]))

    def test_async_coco_enabled_creation_activates_the_schedule(self) -> None:
        async def exercise() -> None:
            client, transport = make_async_client([completed(), completed()])
            await client.automations.create(
                "DAILY_CHECK",
                type="coding",
                prompt="Check sales",
                schedule="60 MINUTES",
                enabled=True,
            )
            self.assertEqual(transport.call_count, 2)
            self.assertTrue(json.loads(transport.requests[1].content)["statement"].endswith(" RESUME"))

        run_async(exercise())

    @parameterized.parameters(  # type: ignore[misc]
        {"overrides": {"prompt": ""}},
        {"overrides": {"model": " "}},
        {"overrides": {"workspace_stage": "STAGE"}},
        {"overrides": {"workspace_stage": "DB.PUBLIC.STAGE; DROP TASK x"}},
        {"overrides": {"workspace_stage": "DB.PUBLIC.STAGE\n"}},
        {"overrides": {"resume_thread": "true"}},
        {"overrides": {"disable_email": 1}},
    )
    def test_invalid_coco_setup_fails_before_submission(self, overrides: dict[str, Any]) -> None:
        client, transport = make_client([completed()])
        params: dict[str, Any] = dict(prompt="Check sales", schedule="60 MINUTES")
        params.update(overrides)
        with self.assertRaises(CortexAgentError):
            client.automations.create("DAILY_CHECK", type="coding", **params)
        self.assertEqual(transport.call_count, 0)

    def test_async_coco_uses_the_same_specification_and_task_lifecycle(self) -> None:
        async def exercise() -> None:
            sync, transport = make_client([completed()])
            sync.automations.create("DAILY_CHECK", type="coding", prompt="Check sales", schedule="60 MINUTES")
            async_client, async_transport = make_async_client([completed()])
            await async_client.automations.create(
                "DAILY_CHECK", type="coding", prompt="Check sales", schedule="60 MINUTES"
            )
            self.assertEqual(specification(async_transport.requests[0]), specification(transport.requests[0]))
            await async_client.automations.resume("DAILY_CHECK")
            self.assertEqual(
                json.loads(async_transport.requests[1].content)["statement"],
                'ALTER TASK USER$.PUBLIC."DAILY_CHECK" RESUME',
            )

        run_async(exercise())

    @parameterized.parameters(False, True)  # type: ignore[misc]
    def test_explicit_agent_type_matches_existing_default(self, async_client: bool) -> None:
        agent: DataAgentTarget = {"database": "DB", "schema": "PUBLIC", "name": "AGENT"}
        params: dict[str, Any] = dict(agent=agent, prompt="Check sales", schedule="60 MINUTES")
        default, default_transport = make_client([completed()])
        default.automations.create("DAILY_CHECK", **params)
        if async_client:

            async def exercise() -> None:
                client, transport = make_async_client([completed()])
                await client.automations.create("DAILY_CHECK", type="agent", **params)
                self.assertEqual(
                    specification(transport.requests[0]),
                    specification(default_transport.requests[0]),
                )

            run_async(exercise())
        else:
            client, transport = make_client([completed()])
            client.automations.create("DAILY_CHECK", type="agent", **params)
            self.assertEqual(specification(transport.requests[0]), specification(default_transport.requests[0]))

    @parameterized.product(  # type: ignore[misc]
        async_client=[False, True],
        params=[
            {"type": "unknown"},
            {"type": None},
            {"type": "agent"},
            {"type": "coding", "agent": {"database": "DB", "schema": "PUBLIC", "name": "AGENT"}},
            {
                "type": "agent",
                "agent": {"database": "DB", "schema": "PUBLIC", "name": "AGENT"},
                "model": "custom",
            },
            {"type": "coding", "enabled": "true"},
        ],
    )
    def test_invalid_type_or_incompatible_options_fail_before_submission(
        self, async_client: bool, params: dict[str, Any]
    ) -> None:
        if async_client:

            async def exercise() -> None:
                client, transport = make_async_client([completed()])
                with self.assertRaises(CortexAgentError):
                    await client.automations.create("DAILY_CHECK", prompt="Check", schedule="60 MINUTES", **params)
                self.assertEqual(transport.call_count, 0)

            run_async(exercise())
        else:
            client, transport = make_client([completed()])
            with self.assertRaises(CortexAgentError):
                client.automations.create("DAILY_CHECK", prompt="Check", schedule="60 MINUTES", **params)
            self.assertEqual(transport.call_count, 0)


if __name__ == "__main__":
    absltest.main()
