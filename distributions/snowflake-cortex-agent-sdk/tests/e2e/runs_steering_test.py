"""Live and mock-Corvo E2E coverage for public SDK run steering.

This suite intentionally has no replay mode: it crosses a real GS and
orchestrator, using either real Corvo or the prompt-routed mock Corvo service.
"""

from __future__ import annotations

import asyncio
import os
from uuid import uuid4

import httpx
from absl.testing import absltest
from cortex_agent_test_support import AsyncCortexAgentTestCase

_SIMULATED_CORVO_RESPONSE_DELAY_SECONDS = 5


@absltest.skipIf(
    os.environ.get("COCO_E2E_MODE") != "live",
    "Requires live Corvo or GS/orchestrator-backed mock Corvo",
)
class RunsSteeringE2ETest(AsyncCortexAgentTestCase):
    async def test_background_coding_agent_run_steers_and_recalls(self) -> None:
        """The public SDK observes queued and recalled lifecycle SSE events."""
        try:
            import snowflake.connector as snowflake_connector
        except ImportError:
            self.skipTest("snowflake.connector is not installed")
        from snowflake.cortex.agents import SnowflakeSessionTokenAuth
        from snowflake.cortex.agents.api import AsyncCortexAgentClient

        marker = f"E2E_CASE=public-agent-sdk-python-runs-steering-{uuid4()}"
        expected = f"E2E_RESPONSE=public-agent-sdk-python-runs-steering-{uuid4()}"
        await _register_mock_corvo_response(marker, expected)

        connection = snowflake_connector.connect(connection_name=os.environ.get("COCO_E2E_CONNECTION", "snowhouse"))

        def session_token() -> str:
            rest = connection.rest
            if rest is None or not isinstance(rest.token, str):
                raise RuntimeError("The Snowflake connection did not yield a session token")
            return rest.token

        # Account identifiers can contain underscores while URL hostnames use hyphens.
        host = connection.host.replace("_", "-")
        scheme = getattr(connection, "_protocol", "https")
        client = AsyncCortexAgentClient(
            base_url=f"{scheme}://{host}:{connection.port}",
            auth=SnowflakeSessionTokenAuth(session_token),
            max_retries=0,
        )

        try:
            thread = await client.threads.create()
            steer_id = f"steer-{uuid4()}"
            steer_text = "This message will be recalled before it is consumed."
            run = await client.coding_agent.run(
                {
                    "models": {"orchestration": "claude-sonnet-4-5"},
                    # E2E setup signal for servers that still require the per-run gate.
                    "experimental": {"CodingAgent": {"ServerSideSteering": True}},
                    "permission_policy": "always_allow",
                    "thread_id": thread["thread_id"],
                    "parent_message_id": "0",
                    "background": True,
                    "stream": False,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": f"{marker}\nReply with exactly this text and nothing else:\n{expected}",
                                }
                            ],
                        }
                    ],
                }
            )

            # Subscribe before the controls are posted. The mock route remains at
            # its inference boundary for five seconds, leaving a deterministic
            # window for queued/recalled events to enter this stream.
            response_task = asyncio.create_task(run.wait(fallback_to_thread=True))
            await asyncio.sleep(0.1)

            queued = await run.steer(steer_id, [{"type": "text", "text": steer_text}])
            self.assertEqual(queued.response_body, {"client_message_id": steer_id, "duplicate": False})

            recalled = await run.recall(steer_id)
            self.assertEqual(
                recalled.response_body,
                {"client_message_id": steer_id, "outcome": "recalled"},
            )

            response = await response_task
            self.assertEqual(response.text.strip(), expected)
            steering_events = [
                event
                for event in response.events or []
                if event["event"] in {"response.steering.queued", "response.steering.recalled"}
            ]
            self.assertLen(steering_events, 2)
            self.assertEqual(steering_events[0]["event"], "response.steering.queued")
            self.assertEqual(steering_events[0]["client_message_id"], steer_id)
            self.assertEqual(steering_events[0]["content"], [{"type": "text", "text": steer_text}])
            self.assertEqual(steering_events[1]["event"], "response.steering.recalled")
            self.assertEqual(steering_events[1]["client_message_id"], steer_id)
            self.assertLess(steering_events[0]["sequence_number"], steering_events[1]["sequence_number"])
        finally:
            await client.close()
            connection.close()


async def _register_mock_corvo_response(marker: str, expected: str) -> None:
    control_url = os.environ.get("COCO_CORVO_CONTROL_URL")
    if control_url is None:
        return

    async with httpx.AsyncClient() as client:
        response = await client.post(
            control_url,
            json={
                "match": marker,
                "responses": [
                    {
                        "text": expected,
                        "delay_ms": _SIMULATED_CORVO_RESPONSE_DELAY_SECONDS * 1000,
                    }
                ],
            },
        )
        response.raise_for_status()


if __name__ == "__main__":
    absltest.main()
