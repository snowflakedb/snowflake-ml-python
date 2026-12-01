"""Replay limits apply to public result/wait helpers and their response views."""

from __future__ import annotations

import json
import unittest
from typing import Any

import httpx
from absl.testing import absltest, parameterized
from cortex_agent_test_support import (
    AsyncCortexAgentTestCase,
    CortexAgentTestCase,
    make_async_client,
    make_client,
    sse_response,
)

from snowflake.cortex.agents.api import (
    AgentResponseView,
    AsyncBackgroundRun,
    BackgroundRun,
)
from snowflake.cortex.agents.turn import AsyncTurn, Turn


def response() -> httpx.Response:
    events = [("response.text.delta", {"text": "é", "index": i}) for i in range(1200)]
    events.insert(0, ("metadata", {"metadata": {"role": "assistant", "message_id": 8}}))
    events.append(("response", {"content": [{"type": "text", "text": "final answer"}], "metadata": {}}))
    return sse_response(events)


CASES = [
    ({}, 1000),
    ({"max_replay_events": 3}, 3),
    ({"max_replay_events": 0}, 0),
    ({"max_replay_bytes": 0}, 0),
    ({"max_replay_bytes": 1}, 0),
    ({"max_replay_bytes": 160}, 2),
]


SURFACES = ["view", "runs", "background", "turn"]
OPTION_COUNT_CASES = [dict(options=options, count=count) for options, count in CASES]


def check(test: unittest.TestCase, view: AgentResponseView, options: dict[str, Any], count: int) -> None:
    events = view.events
    assert events is not None
    test.assertEqual(len(events), count)
    test.assertEqual(view.text, "final answer")
    test.assertEqual(view.message_id, 8)
    if count:
        test.assertEqual(events[-1]["event"], "response")
    if "max_replay_bytes" in options:
        # sse_response puts the discriminator in event:, not the JSON data.
        size = sum(
            len(json.dumps({k: v for k, v in e.items() if k != "event"}).encode()) + len(e["event"].encode())
            for e in events
        )
        test.assertLessEqual(size, options["max_replay_bytes"])


class SyncResultReplayTest(CortexAgentTestCase):
    @parameterized.product(OPTION_COUNT_CASES, surface=SURFACES)  # type: ignore[misc]
    def test_sync_results(self, surface: str, options: dict[str, Any], count: int) -> None:
        client, _ = make_client([response()])
        run = BackgroundRun(client, {"metadata": {"run_id": "42-7"}})
        if surface == "view":
            view = AgentResponseView.from_stream(client.runs.resume("42-7", options=options))
        elif surface == "runs":
            view = client.runs.result("42-7", options=options)
        elif surface == "background":
            view = run.wait(fallback_to_thread=False, **options)
        else:
            view = Turn(run).result(**options)
        check(self, view, options, count)


class AsyncResultReplayTest(AsyncCortexAgentTestCase):
    @parameterized.product(OPTION_COUNT_CASES, surface=SURFACES)  # type: ignore[misc]
    async def test_async_results(self, surface: str, options: dict[str, Any], count: int) -> None:
        client, _ = make_async_client([response()])
        run = AsyncBackgroundRun(client, {"metadata": {"run_id": "42-7"}})
        if surface == "view":
            view = await AgentResponseView.from_async_stream(client.runs.resume("42-7", options=options))
        elif surface == "runs":
            view = await client.runs.result("42-7", options=options)
        elif surface == "background":
            view = await run.wait(fallback_to_thread=False, **options)
        else:
            view = await AsyncTurn(run).result(**options)
        check(self, view, options, count)


if __name__ == "__main__":
    absltest.main()
