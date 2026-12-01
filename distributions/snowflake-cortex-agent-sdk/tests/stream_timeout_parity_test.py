import asyncio
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from absl.testing import absltest, parameterized
from cortex_agent_test_support import AsyncCortexAgentTestCase

from snowflake.cortex.agents.api import AsyncCortexAgentClient, CortexAgentClient
from snowflake.cortex.agents.errors import APIConnectionError, APITimeoutError

TIMEOUT_CASES = [
    dict(general=general, read=read, succeed=succeed)
    for general, read, succeed in [
        (0.05, 1.0, True),
        (1.0, 0.05, False),
        (1.0, 0.0, False),
        (0.05, None, True),
    ]
]


class StreamTimeoutParityTest(AsyncCortexAgentTestCase):
    @parameterized.product(TIMEOUT_CASES, asynchronous=[False, True])  # type: ignore[misc]
    async def test_stream_header_timeout_precedence(
        self, asynchronous: bool, general: float, read: float | None, succeed: bool
    ) -> None:
        # HTTPX's zero-deadline sync socket can report EAGAIN as a connection error.
        failure = (APITimeoutError, APIConnectionError) if read == 0 else APITimeoutError

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
                threading.Event().wait(0.25)
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(
                        b'data: {"event":"response.text.delta","text":"ok"}\n\ndata: {"event":"response"}\n\n'
                    )
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, format: str, *args: Any) -> None:
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{server.server_port}"
        stream_options = {"timeout": general, "stream_read_timeout": read}
        try:
            if asynchronous:
                async with AsyncCortexAgentClient(
                    base_url=base_url,
                    auth="fake",
                    timeout=general,
                    stream_read_timeout=1.0,
                    retry_policy={"max_retries": 0},
                ) as async_client:
                    async_stream = async_client.agent.stream({"messages": []}, options=stream_options)
                    if succeed:
                        self.assertEqual(await async_stream.final_text(), "ok")
                    else:
                        with self.assertRaises(failure):
                            await async_stream.final_text()
            else:
                with CortexAgentClient(
                    base_url=base_url,
                    auth="fake",
                    timeout=general,
                    stream_read_timeout=1.0,
                    retry_policy={"max_retries": 0},
                ) as sync_client:
                    sync_stream = sync_client.agent.stream({"messages": []}, options=stream_options)
                    if succeed:
                        self.assertEqual(sync_stream.final_text(), "ok")
                    else:
                        with self.assertRaises(failure):
                            sync_stream.final_text()
        finally:
            await asyncio.to_thread(server.shutdown)
            server.server_close()
            thread.join()


if __name__ == "__main__":
    absltest.main()
