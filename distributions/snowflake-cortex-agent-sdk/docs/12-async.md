# Async

`AsyncCortexAgentClient` is the asyncio version of the conversation-first
client. It creates `AsyncConversation` objects, whose `send()` calls return an
`AsyncTurn` without blocking the event loop.

```python
import asyncio
from snowflake.cortex.agents import AgentResponse, AsyncConversation, AsyncCortexAgentClient, AsyncTurn

async def main() -> None:
    async with AsyncCortexAgentClient(account="myaccount", auth="<pat>") as client:
        conversation: AsyncConversation = await client.conversations.create(
            origin_application="cortex_agent_sdk"
        )
        turn: AsyncTurn = await conversation.send("What is Snowflake Arctic?")
        async for event in turn.events():
            print(event)
        answer: AgentResponse = await turn.result()
        print(answer.text)

asyncio.run(main())
```

## Why it exists

Async is a *deployment* concern in Python, not a style preference. Inside FastAPI,
an async worker, or a notebook event loop, a blocking client burns a thread per
call. And when you have independent runs to make, one event loop finishes them
together instead of one after another. The [async example](../examples/async_client.py)
compares both approaches. Timing from one run (results vary):

```text
=== 3. three concurrent runs vs three sequential ===
  concurrent: 7.3s
  sequential: 14.6s
  speedup:    2.0x
```

## Sync and async conversations

| Sync | Async |
|---|---|
| `CortexAgentClient` | `AsyncCortexAgentClient` |
| `Conversation` | `AsyncConversation` |
| `Turn` | `AsyncTurn` |
| `turn.result()` | `await turn.result()` |
| `for event in turn.events()` | `async for event in turn.events()` |

The root client exposes `conversations` and `feedback`. For direct streaming,
explicit runs, or thread resources, use the lower-level
`snowflake.cortex.agents.api.AsyncCortexAgentClient`.

## Low-level API mapping

| Sync | Async |
|---|---|
| `CortexAgentClient` | `AsyncCortexAgentClient` |
| `AgentResource` | `AsyncAgentResource` |
| `CodingAgentResource` | `AsyncCodingAgentResource` |
| `RunsResource` | `AsyncRunsResource` |
| `ThreadsResource` | `AsyncThreadsResource` |
| `FeedbackResource` | `AsyncFeedbackResource` |
| `AgentRunStream` | `AsyncAgentRunStream` |
| `ThreadsPage` | `AsyncThreadsPage` |
| `BackgroundRun` | `AsyncBackgroundRun` |
| `iter_sse` | `aiter_sse` |

The retry policy, header construction, option merging, and response parsing are
**shared** — they live in `snowflake.cortex.agents._base_client`, so the two clients
cannot drift.

## What differs, and why

### Cancellation is task cancellation

The sync client takes a `threading.Event` because a blocking call has no other way
to be interrupted. The async client does not need one:

```python
task = asyncio.create_task(drain(stream))
task.cancel()          # CancelledError propagates out; the response is closed
```

`options={"cancel": ...}` is accepted but ignored on the async path, and
`AsyncAgentRunStream` has no `abort()`. `await stream.close()` still releases the
connection without draining.

### Retry sleeps yield

The sync loop uses `time.sleep`; the async loop uses `asyncio.sleep`, so a
retrying request never blocks the loop.

### `stream()` and `resume()` are not coroutines

They return a stream object immediately — the HTTP request goes out on the first
drain. So there is nothing to `await`:

```python
stream = client.agent.stream({"messages": [...]})     # no await
answer = await stream.final_text()                    # await here
```

`run()` *is* a coroutine, because it has to read the response to decide what to
return. When the body streams, the awaited result is an async iterator:

```python
events = await client.agent.run({"messages": [...]})
async for event in events:
    ...
```

### `__aiter__` / `__aenter__`

Streams and pages use the async protocols:

```python
async with client.agent.stream(body) as stream:
    async for event in stream:
        ...

page = await client.threads.list(page_size=50)
async for thread in page:                  # auto-paginating
    ...
async for page in page.iter_pages():       # page at a time
    ...
```

## Streams

For direct stream control, use the low-level API client. Everything the sync
stream offers is awaited:

```python
from snowflake.cortex.agents.api import AsyncCortexAgentClient

client = AsyncCortexAgentClient(account="myaccount", auth="<pat>")
stream = client.agent.stream({"messages": [...]})

async for text in stream.text_stream:      # just the text deltas
    ...
async for text in stream.thinking_stream:  # just the thinking deltas
    ...

stream.on(StreamEvent.TOOL_USE, lambda ev: ...)   # callbacks: not awaited
await stream.until_done()

answer = await stream.final_text()
final = await stream.final_message()

stream.current_text        # accumulators are plain properties
stream.request_id
stream.response
stream.error
```

Callbacks are ordinary sync functions — they run inline as each event is
dispatched, so keep them cheap and do not block in them.

## Conversation

```python
from snowflake.cortex.agents import (
    AgentResponse,
    AsyncConversation,
    AsyncCortexAgentClient,
    AsyncTurn,
    ConversationMessage,
)

async with AsyncCortexAgentClient(account="myaccount", auth="<pat>") as client:
    convo: AsyncConversation = await client.conversations.create(origin_application="my-app")
    first: AsyncTurn = await convo.send("What is Snowflake Arctic?")
    first_answer: AgentResponse = await first.result()
    second: AsyncTurn = await convo.send("Name one advantage over Llama 3.")

    history: list[ConversationMessage] = await convo.history()
    await convo.rename("Arctic Q&A")
    await convo.delete()
```

Overlapping `send()` coroutines serialize on an `asyncio.Lock`, so
`parent_message_id` is always the id of the last completed turn:

```python
# The second turn still threads off the first one's reply.
first, second = await asyncio.gather(convo.send("one"), convo.send("two"))
```

To actually run turns in parallel, use separate conversations — a single thread is
inherently ordered.

## Background runs

Background runs are a lower-level API primitive; conversations create and
manage them internally.

```python
from snowflake.cortex.agents.api import AsyncCortexAgentClient

client = AsyncCortexAgentClient(account="myaccount", auth="<pat>")
run = await client.agent.run(
    {..., "thread_id": tid, "parent_message_id": 0, "stream": False, "background": True}
)
view = await run.wait()          # live stream first, then thread fallback if needed
await run.cancel()
```

`wait()` has no deadline. Wrap it:

```python
view = await asyncio.wait_for(run.wait(), timeout=300)
```

## Raw responses

```python
from snowflake.cortex.agents.api import AsyncCortexAgentClient

client = AsyncCortexAgentClient(account="myaccount", auth="<pat>")
raw = await client.threads.with_raw_response.list(page_size=1)
raw.status_code, raw.request_id, raw.retries_taken, raw.response_body
```

## Bring your own transport

```python
import httpx
from snowflake.cortex.agents import AsyncCortexAgentClient

client = AsyncCortexAgentClient(
    account="myaccount",
    auth="<pat>",
    http_client=httpx.AsyncClient(proxy="http://localhost:8080"),
)
```

When you pass one, you own its lifecycle — `await client.close()` is a no-op.

## Full example

[The async example](../examples/async_client.py) covers `text_stream`, callbacks, concurrent runs with a
sequential baseline, async pagination, `AsyncConversation`, a background run,
mid-stream cancellation, and `with_raw_response`.

## Next

- [03 · Streaming](./03-streaming.md) — the event union and callback channels
- [04 · Background runs](./04-background-runs.md)
- [11 · Errors and retries](./11-errors-retries.md)
