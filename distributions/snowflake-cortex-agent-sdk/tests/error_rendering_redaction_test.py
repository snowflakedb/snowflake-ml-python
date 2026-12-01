from __future__ import annotations

import json

from absl.testing import absltest, parameterized
from cortex_agent_test_support import (
    AsyncCortexAgentTestCase,
    CortexAgentTestCase,
    make_async_client,
    make_client,
    sse_response,
)

from snowflake.cortex.agents import AuthenticationError, CortexAgentError
from snowflake.cortex.agents.api import StreamEvent
from snowflake.cortex.agents.errors import (
    AuthRefreshFailureContext,
    attach_auth_refresh_failure_context,
    create_api_error,
)

SECRET = "fake-secret-" * 30
ECHOES = [
    f"Authorization: Bearer {SECRET}",
    f"Authorization: Basic {SECRET}",
    f'Snowflake Token="{SECRET}"',
    json.dumps({"access_token": SECRET}),
    json.dumps({"password": SECRET}),
    json.dumps({"password": f'prefix"{SECRET}'}),
]


def assert_safe(test_case: absltest.TestCase, error: Exception) -> None:
    test_case.assertIn("[REDACTED]", str(error))
    test_case.assertNotIn("fake-secret-", str(error))
    test_case.assertNotIn("fake-secret-", repr(error))


class ApiErrorRenderingTest(CortexAgentTestCase):
    @parameterized.product(field=["message", "error"], echo=ECHOES)  # type: ignore[misc]
    def test_api_error_rendering_preserves_status_and_raw_body(self, field: str, echo: str) -> None:
        body = {field: echo, "code": "390112"}
        error = create_api_error(401, "request-id", body)
        self.assertIsInstance(error, AuthenticationError)
        assert_safe(self, error)
        self.assertIs(error.body, body)
        self.assertEqual(error.status, 401)
        self.assertEqual(error.request_id, "request-id")
        attach_auth_refresh_failure_context(error, AuthRefreshFailureContext(1, "OAuthAuth"))
        assert_safe(self, error)
        self.assertIn("auth refresh failed for OAuthAuth", str(error))

    def test_api_error_preserves_complete_structured_message(self) -> None:
        message = f"{'server detail ' * 100} {ECHOES[0]} useful tail"
        body = {"message": message}
        error = create_api_error(400, "request-id", body)
        assert_safe(self, error)
        self.assertIn("server detail " * 100, str(error))
        self.assertIn("useful tail", str(error))
        self.assertIs(error.body, body)


class SseErrorEventRenderingTest(AsyncCortexAgentTestCase):
    @parameterized.product(asynchronous=[False, True], echo=ECHOES)  # type: ignore[misc]
    async def test_valid_sse_error_event_callbacks_and_final_message(self, echo: str, asynchronous: bool) -> None:
        data = {"message": f"{'agent detail ' * 100} {echo} useful tail", "code": "390112"}
        response = sse_response([("error", data)])
        seen: list[Exception] = []
        if asynchronous:
            async_client, _ = make_async_client([response])
            stream = async_client.agent.stream({"messages": []}).on(StreamEvent.ERROR, seen.append)
            with self.assertRaises(CortexAgentError) as excinfo:
                await stream.final_message()
            await async_client.close()
        else:
            sync_client, _ = make_client([response])
            stream = sync_client.agent.stream({"messages": []}).on(StreamEvent.ERROR, seen.append)
            with self.assertRaises(CortexAgentError) as excinfo:
                stream.final_message()
            sync_client.close()
        error = excinfo.exception
        assert_safe(self, error)
        self.assertIn("agent detail " * 100, str(error))
        self.assertIn("useful tail", str(error))
        self.assertEqual(seen, [error])
        self.assertEqual(error.body, {"event": "error", **data})


if __name__ == "__main__":
    absltest.main()
