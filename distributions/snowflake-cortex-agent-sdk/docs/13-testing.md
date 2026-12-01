# Testing routes

The SDK does not talk to Snowflake in a unit test. `snowflake.cortex.agents.testing` scripts the
HTTP responses your route would see.

```python
from snowflake.cortex.agents.testing import create_test_client, json_response, sse_response

def test_chat_route():
    def handler(request):
        if request.url.path == "/api/v2/cortex/threads":
            return json_response({"thread_id": 1})
        if request.url.path == "/api/v2/cortex/agent:run":
            return sse_response([
                {"event": "response.text.delta", "text": "hello"},
                {"event": "response", "content": [{"type": "text", "text": "hello"}], "metadata": {}},
            ])
        raise AssertionError(request.url.path)

    client = create_test_client(handler)
    assert handle_chat(client) == "hello"
```

`create_test_client` returns the direct REST client (`agent`, `runs`, `threads`).
`create_test_app_client` returns the conversation client (`conversations`). An unexpected path
should raise from your handler so the test fails instead of hanging.

## A stream with no HTTP

```python
from snowflake.cortex.agents.testing import fake_run_stream

stream = fake_run_stream([
    {"event": "response.text.delta", "text": "hi"},
    {"event": "response", "content": [], "metadata": {}},
])
assert stream.final_text() == "hi"
```

Pass `stream_read_timeout=None` when constructing a test client whose scripted stream is
intentionally quiet. The client default fails a silent socket after 10 minutes.

## What this does not replace

The helpers do not check authentication against Snowflake, and they do not simulate a dropped socket
unless your handler does. End-to-end tests still need an account.
