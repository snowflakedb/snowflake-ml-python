# Feedback

Log thumbs-up / thumbs-down and optional free text against a specific agent run.
This feeds Snowflake's internal feedback dataset for the named data agent.

```text
POST /api/v2/databases/{db}/schemas/{s}/agents/{name}:feedback
```

Requires a **registered data agent** — see
[07 · Data agents](./07-data-agents.md). The lite path (inline agent spec) has no
feedback endpoint.

## The request ID is not the run ID

Feedback keys off `request_id`: the value of the `x-snowflake-request-id` **HTTP
response header** on the run. It is *not* the `run_id` from an SSE `metadata`
event. Three ways to get it:

```python
# 1. From a stream, after the response headers arrive
stream = client.agent.stream_data({"messages": [...]}, target=target)
stream.done()
request_id = stream.request_id

# 2. From a view built out of a stream
view = AgentResponseView.from_stream(client.agent.stream_data(body, target=target))
request_id = view.request_id

# 3. From any non-streaming call
result = client.request_with_response("POST", path, json_body=body)
request_id = result.request_id
```

`stream.request_id` is `None` until the first drain begins, so read it after
`done()` / `final_text()` / `final_message()`.

## Sending

```python
target = {"database": "MY_DB", "schema": "PUBLIC", "name": "STOCKS_AGENT"}

client.feedback.send(
    target=target,
    request_id=request_id,
    positive=True,
    feedback_message="Great response!",
    categories=["helpful"],
)
```

Fields:

| Field | Meaning |
|---|---|
| `request_id` | The run being rated |
| `orig_request_id` | The original run, when rating a retry |
| `positive` | `True` = thumbs up, `False` = thumbs down |
| `feedback_message` | Free text from the end user |
| `categories` | Tags, e.g. `["helpful"]`, `["wrong_sql", "hallucination"]` |
| `thread_id` | The thread the run belonged to |

As elsewhere, the agent can be addressed with `target=` or with `database=` /
`schema=` / `name=`. Omitting all of them raises `CortexAgentError` before
anything is sent.

Typed input works too:

```python
from snowflake.cortex.agents.models import SendFeedbackRequest

client.feedback.send(
    SendFeedbackRequest(request_id=request_id, positive=False, feedback_message="wrong SQL"),
    target=target,
)
```

## Full example

`examples/send_feedback.py` creates a data agent, runs it, captures
`stream.request_id`, sends feedback, and cleans up.

## Next

- [07 · Data agents](./07-data-agents.md)
- [11 · Errors and retries](./11-errors-retries.md)
