# Streaming events

## Events are flat dicts

The SDK yields each SSE frame as a plain `dict`. The discriminator is
`event["event"]`; every payload field sits alongside it at the top level.

```python
for event in client.agent.run({"messages": [...]}):
    if event["event"] == "response.text.delta":
        print(event.get("text", ""), end="", flush=True)
    elif event["event"] == "metadata":
        print(event["metadata"]["run_id"])
```

Use `EventType` instead of raw strings — it is the same set of 25 values the v2
spec defines:

```python
from snowflake.cortex.agents import EventType

EventType.RESPONSE_TEXT_DELTA        # "response.text.delta"
EventType.RESPONSE_TOOL_USE          # "response.tool_use"
EventType.METADATA                   # "metadata"
```

`snowflake.cortex.agents.constants.ALL_EVENT_TYPES` is the full frozenset. New event
types ship ahead of the vendored spec, so treat an unrecognized `event["event"]`
as something to ignore, not an error.

### Wire vs spec

The OpenAPI spec models each variant as `{event, data: {...}}`, but the server
sends events **flat** — the payload JSON is passed through as the SSE `data:` line
verbatim, without re-wrapping. So read `event["metadata"]`, not
`event["data"]["metadata"]`.

### Validating with a model

The generated `*EventData` models match the flat wire shape:

```python
from snowflake.cortex.agents.models import parse_event

for event in client.agent.run({"messages": [...]}):
    typed = parse_event(event)      # a Pydantic model, or the dict if unrecognized
```

`parse_event` returns the input dict unchanged for event types the vendored spec
does not know, so it is safe to call on every event. Use
`models.event_model_for(name)` if you want the class rather than the instance.

The `*Event` classes (`TextEvent`, `MetadataEvent`, ...) model the spec's
`{event, data}` envelope, which the server does not send. Prefer the
`*EventData` variants for anything read off the wire.

## `text_stream` — just the text

The shortest useful thing you can do with a stream:

```python
stream = client.agent.stream({"messages": [...]})
for text in stream.text_stream:
    print(text, end="", flush=True)
```

`thinking_stream` does the same for thinking deltas. Both skip empty deltas.

## `AgentRunStream` — the callback API

```python
from snowflake.cortex.agents import StreamEvent

stream = client.agent.stream({"messages": [...]})

stream.on(StreamEvent.TEXT, lambda delta, acc: print(delta, end="", flush=True))
stream.on(StreamEvent.TOOL_USE, lambda ev: print("tool:", ev["name"]))
stream.on(StreamEvent.STATUS, lambda ev: print(ev["status"], ev["message"]))
stream.on(StreamEvent.ERROR, lambda err: print("error:", err))

stream.done()
```

`on()` is chainable and returns the stream.

**Nothing is read from the socket until you drain.** Unlike the TypeScript SDK —
where registering a callback starts a background drain — this is a synchronous
class. Iterate the stream, or call `done()`, `final_text()`, or
`final_message()`. Callbacks registered *after* a drain completes never fire, so
register them first.

### Channels

Delta channels call back with `(delta, accumulated)`:

`TEXT`, `THINKING`, `ANALYST_DELTA`, `SQL_EXPLANATION_DELTA`, `DEBUG`

`ERROR` calls back with the exception. Every other channel gets the raw event dict:

`TEXT_COMPLETE`, `THINKING_COMPLETE`, `ANNOTATION`, `METADATA`, `TOOL_USE`,
`TOOL_USE_STATUS`, `TOOL_RESULT`, `TOOL_RESULT_STATUS`, `SUMMARIZATION`, `TABLE`,
`CHART`, `ASSET`, `STATUS`, `WARNING`, `SUBAGENT`, `GUARDRAILS`,
`SUGGESTED_QUERIES`, `EXECUTION_TRACE`, `END`

Registering an unknown channel name raises `ValueError` rather than silently
never firing.

### Every event via one handler

```python
stream.on(StreamEvent.EVENT, lambda ev: log(ev["event"]))
```

`EVENT` fires for every event, before the type-specific channel.

### Accumulators

```python
stream.done()
stream.current_text              # from response.text.delta
stream.current_thinking          # from response.thinking.delta
stream.current_analyst           # from response.tool_result.analyst.delta
stream.current_sql_explanation   # from response.tool_result.sql_explanation.delta
stream.current_debug             # from debug.delta
stream.events                    # newest retained events, in wire order
```

### Terminal helpers

```python
text = stream.final_text()          # drain, return the accumulated text
final = stream.final_message()      # drain, return the terminal `response` event
stream.until_done()                 # drain, return nothing (idempotent)
```

``done()`` is an alias for ``until_done()``, and ``get_final_text()`` /
``get_final_message()`` alias their counterparts — both spellings exist so code
written against the `anthropic` SDK reads the same here.

Nothing is read, and nothing raises, until you iterate or call one of these
methods. There is no background task, so a failed run or a disconnected client
cannot surface as an unhandled exception while you are only holding the stream.
The async methods reject only the coroutine you awaited.

`final_message()` raises if the run reported an `error` event or ended without a
`response` event. `final_text()` and `done()` do not — check `stream.error`
yourself if you need to distinguish a partial answer from a complete one. An
SSE ``error`` event, including code ``399528``, is a normal event. It does not
raise from ``done()``.

### Request ID

```python
stream.done()
stream.request_id                # x-snowflake-request-id
```

`None` until the response headers arrive, which happens at the start of the first
drain. This is the value [`feedback.send()`](./09-feedback.md) wants.

### Iterating an `AgentRunStream`

```python
for event in stream:
    ...
```

Callbacks still fire as each event passes. Once fully consumed, re-iterating
replays the newest retained events without re-issuing the request.

## Cancellation

Python has no `AbortSignal`, so the SDK uses `threading.Event` as its
cancellation token.

### 1. `stream.abort()`

```python
def cap_at_50(delta: str, accumulated: str) -> None:
    print(delta, end="", flush=True)
    if len(accumulated) > 50:
        stream.abort()

stream.on(StreamEvent.TEXT, cap_at_50)
try:
    stream.done()
except APIConnectionAbortedError:
    print("\n[aborted]")
```

### 2. A shared cancellation event

```python
import threading

cancel = threading.Event()
threading.Timer(5.0, cancel.set).start()

stream = client.agent.stream(body, options={"cancel": cancel})
```

Both close the client's HTTP socket at the next event boundary. Neither stops
server-side work on a **background** run — for that you need
[`client.runs.cancel(run_id)`](./04-background-runs.md#cancel--stop-the-run).

### 3. `stream.close()`

Releases the connection without draining. `AgentRunStream` is also a context
manager, which closes on exit:

```python
with client.agent.stream(body) as stream:
    for event in stream:
        if done_enough(event):
            break
```

## Per-read timeout (dead-socket detector)

The client fails a stream when no chunk arrives for 10 minutes
(``DEFAULT_STREAM_READ_TIMEOUT``). Override it per call, or pass ``None`` to
wait indefinitely:

```python
stream = client.agent.stream(body, options={"stream_read_timeout": 60.0})
client = CortexAgentClient(..., stream_read_timeout=None)  # previous behavior
```

If no chunk arrives within the budget, the drain raises `APITimeoutError`. This
bounds the *gap between chunks*, not the total run duration. A tool call that
stays quiet longer than the gap will trip it; raise the timeout for that call.

## Common patterns

### Print text as it streams, then keep the whole thing

```python
stream = client.agent.stream(body)
stream.on(StreamEvent.TEXT, lambda delta, _acc: print(delta, end="", flush=True))
full_answer = stream.final_text()
```

### Capture everything, materialize a view

```python
from snowflake.cortex.agents import AgentResponseView

view = AgentResponseView.from_stream(client.agent.stream(body))

view.text                # aggregated assistant text
view.tool_uses           # typed content subsets
view.events              # the raw ordered event trace
view.request_id
```

### Tally what an agent actually emits

```python
from collections import Counter

counts = Counter(event["event"] for event in client.agent.run(body))
```

## Async streams

Identical, with `async for` and `await` — see [12 · Async](./12-async.md):

```python
stream = client.agent.stream({"messages": [...]})    # no await; lazy
async for text in stream.text_stream:
    ...
answer = await stream.final_text()
```

## Next

- [12 · Async](./12-async.md)
- [04 · Background runs](./04-background-runs.md)
- [10 · Response views](./10-response-views.md)
- [11 · Errors and retries](./11-errors-retries.md)

## Bounded replay retention

`AgentRunStream` and `AsyncAgentRunStream` retain the newest 1,000 events, up to 8 MiB of serialized
UTF-8 JSON, by default. Configure `max_replay_events` and `max_replay_bytes` through `options` or
the stream constructor; set either to zero to disable replay. Call `stream.clear_replay()` to
release history. The `events` property returns a snapshot of retained events.

Events are evicted oldest-first until the newest event fits both limits. An event larger than the
entire byte budget clears replay history and is delivered live without being retained; subsequent
events start a new replay window. This keeps replay a contiguous suffix of the live stream. Live
delivery, callbacks, accumulated output, and final responses remain complete. These limits bound
replay payload retention, not aggregate stream memory; callers that need only event delivery can use
the raw streaming iterator to avoid text accumulators.

Stream-derived response views and result/wait helpers expose the same bounded replay snapshot in
`events`. Their final response content and assistant message ID remain complete even when replay is
disabled or the terminal response exceeds the byte budget.

Pass `max_replay_events` / `max_replay_bytes` to `BackgroundRun.wait()` or `Turn.result()`, or
through `options` to `runs.result()`. Stream-to-view helpers inherit the stream limits; async twins
behave the same way. Cached turn results use the options from the first call.
