from __future__ import annotations

import json
import traceback

import httpx
from absl.testing import absltest, parameterized
from cortex_agent_test_support import AsyncCortexAgentTestCase

from snowflake.cortex.agents import AuthenticationError, CortexAgentError
from snowflake.cortex.agents.streaming.parser import aiter_sse, iter_sse

SECRET = "fake-secret-" * 30
ECHOES = [
    f"Authorization: Bearer {SECRET}",
    f"Authorization: Basic {SECRET}",
    f'Snowflake Token="{SECRET}"',
    f'{{"access_token":"{SECRET}"}}',
    f'{{"password":"{SECRET}"}}',
    json.dumps({"password": f'prefix"{SECRET}'}),
]


async def consume(response: httpx.Response, asynchronous: bool) -> None:
    if asynchronous:
        async for _event in aiter_sse(response):
            pass
    else:
        list(iter_sse(response))


class SseRedactionTest(AsyncCortexAgentTestCase):
    @parameterized.product(asynchronous=[False, True], echo=ECHOES)  # type: ignore[misc]
    async def test_status_error_redacts_rendering_and_preserves_body(self, echo: str, asynchronous: bool) -> None:
        body = {"message": echo, "code": "390112"}
        response = httpx.Response(401, json=body)
        with self.assertRaises(AuthenticationError) as excinfo:
            await consume(response, asynchronous)
        error = excinfo.exception
        self.assertIn("[REDACTED]", str(error))
        self.assertNotIn("fake-secret-", str(error))
        self.assertNotIn("fake-secret-", repr(error))
        self.assertEqual(error.body, body)
        self.assertTrue(response.is_closed)

    @parameterized.product(asynchronous=[False, True], echo=ECHOES)  # type: ignore[misc]
    async def test_malformed_frame_redacts_before_truncation(self, echo: str, asynchronous: bool) -> None:
        data = f"not JSON {echo}"
        response = httpx.Response(200, text=f"data: {data}\n\n", headers={"content-type": "text/event-stream"})
        with self.assertRaises(CortexAgentError) as excinfo:
            await consume(response, asynchronous)
        error = excinfo.exception
        self.assertIn("[REDACTED]", str(error))
        self.assertNotIn("fake-secret-", str(error))
        self.assertNotIn("fake-secret-", "".join(traceback.format_exception_only(type(error), error)))
        self.assertEqual(error.body, data)
        self.assertTrue(response.is_closed)

    @parameterized.parameters(False, True)  # type: ignore[misc]
    async def test_unicode_excerpt_counts_200_code_points(self, asynchronous: bool) -> None:
        data = "😀" * 201 + " Authorization: Bearer fake-canary"
        response = httpx.Response(200, text=f"data: {data}\n\n", headers={"content-type": "text/event-stream"})
        with self.assertRaises(CortexAgentError) as excinfo:
            await consume(response, asynchronous)
        self.assertEqual(excinfo.exception.message, "Received non-JSON SSE message: " + "😀" * 200)
        self.assertEqual(excinfo.exception.body, data)


if __name__ == "__main__":
    absltest.main()
