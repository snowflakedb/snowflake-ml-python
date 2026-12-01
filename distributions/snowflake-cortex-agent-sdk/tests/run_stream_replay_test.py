import itertools
import json
import re
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import httpx
from absl.testing import absltest, parameterized
from cortex_agent_test_support import (
    AsyncCortexAgentTestCase,
    CortexAgentTestCase,
    make_client,
    sse_response,
)

from snowflake.cortex.agents.streaming.run_stream import (
    AgentRunStream,
    AsyncAgentRunStream,
)


def events(texts: list[str]) -> list[dict[str, str]]:
    return [{"event": "response.text.delta", "text": text} for text in texts]


WIRE_CASES = json.loads((Path(__file__).resolve().parent / "fixtures/replay-byte-cases.json").read_text())


def _wire_case_parameters() -> Iterator[dict[str, Any]]:
    for case, asynchronous, callbacks in itertools.product(WIRE_CASES, [False, True], [False, True]):
        case_id = re.sub(r"\W+", "_", case["name"])
        yield dict(
            testcase_name=f"_{case_id}_asynchronous_{asynchronous}_callbacks_{callbacks}",
            case=case,
            asynchronous=asynchronous,
            callbacks=callbacks,
        )


class RunStreamReplayTest(CortexAgentTestCase):
    def test_live_delivery_replay_eviction_and_clear(self) -> None:
        stream = AgentRunStream(events=iter(events(["a", "b", "c"])), max_replay_events=2)
        self.assertEqual([e["text"] for e in stream], ["a", "b", "c"])
        self.assertEqual([e["text"] for e in stream], ["b", "c"])
        self.assertEqual(stream.final_text(), "abc")
        stream.events.clear()
        self.assertLen(stream.events, 2)
        stream.clear_replay()
        self.assertEqual(list(stream), [])
        self.assertEqual(stream.final_text(), "abc")

    def test_byte_limit_oversized_and_disable(self) -> None:
        stream = AgentRunStream(events=iter(events(["é", "b", "x" * 1000, "z"])), max_replay_bytes=100)
        self.assertLen(list(stream), 4)
        self.assertEqual([e["text"] for e in stream], ["z"])
        disabled = AgentRunStream(events=iter(events(["a", "b"])), max_replay_bytes=0)
        self.assertEqual(disabled.final_text(), "ab")
        self.assertEqual(list(disabled), [])

    def test_default_cap(self) -> None:
        stream = AgentRunStream(events=iter(events([str(i) for i in range(1005)])))
        self.assertLen(list(stream), 1005)
        self.assertLen(stream.events, 1000)
        self.assertEqual(stream.events[0]["text"], "5")

    @parameterized.parameters(-1, True, 1.5, float("inf"), 2**53)  # type: ignore[misc]
    def test_invalid_limit(self, limit: object) -> None:
        with self.assertRaises(ValueError):
            AgentRunStream(events=iter([]), max_replay_events=limit)  # type: ignore[arg-type]

    def test_utf8_byte_eviction(self) -> None:
        event = events(["é"])[0]
        size = len(json.dumps(event, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        stream = AgentRunStream(events=iter(events(["é", "é", "é"])), max_replay_bytes=size * 2 - 1)
        self.assertLen(list(stream), 3)
        self.assertEqual([event["text"] for event in stream], ["é"])

    def test_public_resource_options(self) -> None:
        payload = [("response.text.delta", {"text": text}) for text in "abc"]
        client, _ = make_client([sse_response(payload), sse_response(payload)])
        stream = client.agent.stream({"messages": []}, options={"max_replay_events": 1})
        self.assertLen(list(stream), 3)
        self.assertEqual([event["text"] for event in stream], ["c"])
        resumed = client.runs.resume("run", options={"max_replay_events": 0})
        self.assertLen(list(resumed), 3)
        self.assertEqual(list(resumed), [])

    def test_accepts_maximum_shared_safe_integer_budget(self) -> None:
        stream = AgentRunStream(
            events=iter(events(["hi"])), max_replay_events=2**53 - 1, max_replay_bytes=2**53 - 1
        )
        self.assertEqual(stream.final_text(), "hi")


class AsyncRunStreamReplayTest(AsyncCortexAgentTestCase):
    async def test_async_retention_and_callbacks(self) -> None:
        async def source() -> AsyncIterator[dict[str, str]]:
            for event in events(["a", "b", "c"]):
                yield event

        stream = AsyncAgentRunStream(events=source(), max_replay_events=1)
        live = []
        stream.on("text", lambda delta, accumulated: live.append(delta))
        self.assertEqual(await stream.final_text(), "abc")
        self.assertEqual(live, ["a", "b", "c"])
        self.assertEqual([e["text"] async for e in stream], ["c"])

    @parameterized.product(asynchronous=[False, True], case=["fifo", "oversized", "exact"])  # type: ignore[misc]
    async def test_byte_budget_replay_boundaries(self, asynchronous: bool, case: str) -> None:
        large = "é" * 12
        budget = len(json.dumps(events(["a"])[0], separators=(",", ":")).encode()) * 3
        if case == "fifo":
            values = ["a", "b", "c", large, "d"]
            expected = [["a"], ["a", "b"], ["a", "b", "c"], ["c", large], [large, "d"]]
        elif case == "oversized":
            values = ["a", "b", "x" * 1000, "c", "d"]
            expected = [["a"], ["a", "b"], [], ["c"], ["c", "d"]]
        else:
            values = ["é"]
            budget = len(json.dumps(events(values)[0], ensure_ascii=False, separators=(",", ":")).encode())
            expected = [["é"]]
        snapshots = []
        if asynchronous:

            async def source() -> AsyncIterator[dict[str, str]]:
                for event in events(values):
                    yield event

            async_stream = AsyncAgentRunStream(events=source(), max_replay_bytes=budget)
            async for _ in async_stream:
                snapshots.append([event["text"] for event in async_stream.events])
            self.assertEqual(await async_stream.final_text(), "".join(values))
            self.assertEqual([event["text"] async for event in async_stream], expected[-1])
        else:
            sync_stream = AgentRunStream(events=iter(events(values)), max_replay_bytes=budget)
            for _ in sync_stream:
                snapshots.append([event["text"] for event in sync_stream.events])
            self.assertEqual(sync_stream.final_text(), "".join(values))
            self.assertEqual([event["text"] for event in sync_stream], expected[-1])
        self.assertEqual(snapshots, expected)

    @parameterized.named_parameters(_wire_case_parameters())  # type: ignore[misc]
    async def test_sse_wire_byte_boundaries(self, case: dict[str, Any], asynchronous: bool, callbacks: bool) -> None:
        self.assertEqual(
            len(case["data"].encode())
            + (
                len((case.get("injectedName") or case["eventName"]).encode())
                if (case.get("injectedName") or case["eventName"])
                else 0
            ),
            case["bytes"],
        )
        raw = f"event: {case['eventName']}\n" if case["eventName"] is not None else ""
        raw += "".join(f"data: {line}\n" for line in case["data"].split("\n")) + "\n"
        for budget in (case["bytes"] - 1, case["bytes"]):
            response = httpx.Response(200, text=raw, headers={"content-type": "text/event-stream"})
            live: list[dict[str, Any]] = []
            if asynchronous:

                async def open_response(response: httpx.Response = response) -> httpx.Response:
                    return response

                async_stream = AsyncAgentRunStream(open_response=open_response, max_replay_bytes=budget)
                if callbacks:
                    async_stream.on("event", live.append)
                    await async_stream.final_text()
                else:
                    live = [event async for event in async_stream]
                self.assertEqual(await async_stream.final_text(), case["text"])
                replay_events = async_stream.events
            else:

                def open_response_sync(response: httpx.Response = response) -> httpx.Response:
                    return response

                sync_stream = AgentRunStream(open_response=open_response_sync, max_replay_bytes=budget)
                if callbacks:
                    sync_stream.on("event", live.append)
                    sync_stream.final_text()
                else:
                    live = list(sync_stream)
                self.assertEqual(sync_stream.final_text(), case["text"])
                replay_events = sync_stream.events
            self.assertLen(live, 1)
            if case.get("injectedName"):
                self.assertEqual(live[0]["event"], case["injectedName"])
            self.assertLen(replay_events, 1 if budget == case["bytes"] else 0)
            self.assertTrue(response.is_closed)

    @parameterized.parameters(False, True)  # type: ignore[misc]
    async def test_wire_size_fifo(self, asynchronous: bool) -> None:
        data = '{"event":"response.text.delta","text":"hello","score":1.0}'
        response = httpx.Response(
            200,
            text=f"data: {data}\n\ndata: {data}\n\n",
            headers={"content-type": "text/event-stream"},
        )
        if asynchronous:

            async def open_response() -> httpx.Response:
                return response

            async_stream = AsyncAgentRunStream(open_response=open_response, max_replay_bytes=113)
            self.assertEqual([e["text"] async for e in async_stream], ["hello", "hello"])
            self.assertEqual([e["text"] async for e in async_stream], ["hello"])
            self.assertEqual(await async_stream.final_text(), "hellohello")
        else:
            sync_stream = AgentRunStream(open_response=lambda: response, max_replay_bytes=113)
            self.assertEqual([e["text"] for e in sync_stream], ["hello", "hello"])
            self.assertEqual([e["text"] for e in sync_stream], ["hello"])
            self.assertEqual(sync_stream.final_text(), "hellohello")


if __name__ == "__main__":
    absltest.main()
