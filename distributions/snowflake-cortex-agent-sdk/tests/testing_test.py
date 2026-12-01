import collections.abc

import httpx
from absl.testing import absltest
from cortex_agent_test_support import CortexAgentTestCase

from snowflake.cortex.agents.testing import (
    create_test_client,
    fake_run_stream,
    json_response,
    sse_response,
)


class TestingModuleTest(CortexAgentTestCase):
    def test_fake_run_stream_yields_scripted_events(self) -> None:
        stream = fake_run_stream(
            [
                {"event": "response.text.delta", "text": "hi"},
                {"event": "response", "content": [], "metadata": {}},
            ]
        )
        self.assertEqual(stream.final_text(), "hi")

    def test_create_test_client_scripts_routes(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/v2/cortex/agent:run":
                return sse_response([{"event": "response.text.delta", "text": "ok"}])
            if request.url.path == "/api/v2/cortex/threads/thread-1":
                return json_response({"messages": []})
            raise AssertionError(f"unexpected {request.method} {request.url.path}")

        client = create_test_client(handler)
        run = client.agent.run({"messages": []})
        assert isinstance(run, collections.abc.Iterator)
        events = [event["event"] for event in run]
        detail = client.threads.describe("thread-1")
        self.assertEqual(events, ["response.text.delta"])
        self.assertEqual(detail, {"messages": []})


if __name__ == "__main__":
    absltest.main()
