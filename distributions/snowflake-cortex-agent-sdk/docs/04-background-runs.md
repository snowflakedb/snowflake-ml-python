# Background Runs and `client.runs.*`

A background run returns immediately with a `run_id`, keeps executing on the
server, and commits its reply to a thread.

## Kickoff

```python
thread = client.threads.create(origin_application="my-app")

run = client.agent.run(
    {
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Long question."}]}],
        "thread_id": thread["thread_id"],
        "parent_message_id": 0,
        "stream": False,
        "background": True,
    }
)
```

`thread_id` is required so the server has somewhere to persist the eventual
assistant reply.

## `BackgroundRun`

```python
run.run_id
run.initial_status
run.response_body
run.response
run.request_id

view = run.wait()      # final AgentResponseView
result = run.cancel()  # APIResponse
```

The handle is also exported as `AsyncRun` for TypeScript parity. Prefer
`BackgroundRun` in Python; `AsyncRun` reads like the asyncio twin, which is
actually `AsyncBackgroundRun`.

### `wait()` is the high-level path

`BackgroundRun.wait()` first tries the live run stream once. If that fails, or
the stream ends without a terminal `response` event, it falls back to polling
the thread for the committed assistant reply. The returned
[`AgentResponseView`](./10-response-views.md) reflects whichever path succeeded:

- live stream succeeded: `view.events` is the observed event trace
- thread fallback succeeded: `view.events` is `None`

You can turn the fallback off:

```python
view = run.wait(fallback_to_thread=False)
```

And you can bound how long the thread fallback polls:

```python
view = run.wait(
    poll_interval=1.0,
    thread_fallback_timeout=120.0,
)
```

For sync code, `cancel=` is still a `threading.Event`.

### `cancel()` returns an `APIResponse`

```python
result = run.cancel()
assistant_message_id = result.response_body["metadata"]["assistant_message_id"]
```

The server saves whatever the assistant produced up to cancellation.

If the run has already completed or been cancelled the server answers 409, which
the SDK treats as a successful no-op for `cancel` only (steer and other 409s still
raise). `run.cancel()` / `client.runs.with_raw_response.cancel(...)` return a
`CancelRunResponse` whose `already_terminal` is true, with the real 409
`status_code` preserved (`response_body` is then the conflict body). The plain
`client.runs.cancel(...)` returns the parsed body, so use `with_raw_response` to
tell the cases apart. Caller cancellation still raises
`APIConnectionAbortedError` even if a 409 arrives late.

**Compatibility:** code that caught a 409 `CortexAgentError` from cancel to mean
"already done" no longer sees it; that branch is now dead.

### `steer()` and `recall()`

> **Experimental:** Steering is currently supported for active, background
> Coding Agent runs. The account-level `CORTEX_AGENT_ENABLE_STEERING_API` gate
> controls availability; no request-level experimental value is required.

```python
run = client.coding_agent.run(
    {
        # ...messages, thread_id, parent_message_id,
        "stream": False,
        "background": True,
    }
)
run.steer("steer-1", [{"type": "text", "text": "Use the test environment."}])
run.recall("steer-1")
```

The async equivalents are `await run.steer(...)` and `await run.recall(...)`.
The run SSE stream emits `response.steering.queued`,
`response.steering.recalled`, or `response.steering.consumed`; consumed
steering is persisted in assistant content as `{"type": "steer", "steer":
{"content": [...]}}`.

## `client.runs.*` on a bare `run_id`

Low-level live access stays on `client.runs`:

```python
for event in client.runs.stream(run.run_id):
    ...

stream = client.runs.resume(run.run_id)
stream.on(StreamEvent.TEXT, lambda delta, _acc: print(delta, end="", flush=True))
stream.done()

client.runs.cancel(run.run_id)
```

`stream()` and `resume()` expose the live SSE path only. If the server answers
with SSE error `399528`, those methods surface it as an ordinary `error` event.
`runs.result(run_id, fallback_to_thread=True)` opts into the same thread poll
`BackgroundRun.wait()` uses; the default is false.
`runs.persisted_result(run_id)` skips the live stream. A streaming UI that is
already iterating `stream()` should call it after
`is_run_stream_unavailable(event)` instead of attaching twice:

```python
from snowflake.cortex.agents.resources.runs import is_run_stream_unavailable

for event in client.runs.stream(run_id):
    if is_run_stream_unavailable(event):
        print(client.runs.persisted_result(run_id).text)
        break
```

Both helpers derive the thread as the run id prefix before the last `-`
(`{thread_id}-{user_message_id}`).

### `starting_after`

```python
for event in client.runs.stream(run_id, starting_after=42):
    ...
```

This skips events at or below that sequence number, which is useful for
reconnects.

## Rule of Thumb

Use foreground streaming when a human is watching output arrive and the run
finishes quickly. Use background runs when the work is long-lived, needs to
survive a client restart, or you care more about the final answer than the live
token stream.
