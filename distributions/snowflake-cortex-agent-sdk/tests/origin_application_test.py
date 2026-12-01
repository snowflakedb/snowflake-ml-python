"""Public SDK ``origin_application`` attribution."""

from __future__ import annotations

import json

from absl.testing import absltest
from cortex_agent_test_support import (
    CortexAgentTestCase,
    json_response,
    make_client,
    sse_response,
)


class OriginApplicationTest(CortexAgentTestCase):
    def test_agent_stream_stamps_sdk_origin_when_omitted(self) -> None:
        client, transport = make_client([sse_response([])])

        client.agent.stream({"messages": []}).until_done()

        body = json.loads(transport.requests[0].content)
        self.assertEqual(body["origin_application"], "cortex_agent_sdk")
        self.assertIs(body["stream"], True)

    def test_coding_agent_run_overwrites_explicit_origin(self) -> None:
        client, transport = make_client([json_response({"role": "assistant", "content": []})])

        client.coding_agent.run(
            {
                "messages": [],
                "stream": False,
                "origin_application": "coding_agent",
            }
        )

        body = json.loads(transport.requests[0].content)
        self.assertEqual(body["origin_application"], "cortex_agent_sdk")
        self.assertIs(body["stream"], False)

    def test_thread_create_stamps_sdk_origin_when_omitted(self) -> None:
        client, transport = make_client([json_response({"thread_id": 42})])

        client.threads.create()

        body = json.loads(transport.requests[0].content)
        self.assertEqual(body["origin_application"], "cortex_agent_sdk")

    def test_thread_create_preserves_explicit_origin(self) -> None:
        client, transport = make_client([json_response({"thread_id": 42})])

        client.threads.create({"origin_application": "my-app"})

        body = json.loads(transport.requests[0].content)
        self.assertEqual(body["origin_application"], "my-app")


if __name__ == "__main__":
    absltest.main()
