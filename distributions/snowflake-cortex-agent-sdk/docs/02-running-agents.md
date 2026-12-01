# Running agents

Three kinds of agent, three endpoints, one request shape:

| Kind | Where the spec lives | Method |
|---|---|---|
| **Lite agent** | inline in the request body | `client.agent.stream` / `run` |
| **Data agent** | registered via `client.agent.create` | `client.agent.stream_data` / `run_data` |
| **Pinned version** | a specific version of a data agent | `client.agent.stream_version` / `run_version` |
| **Coding agent** | lite agent plus the `code_toolset_all` sandbox | `client.coding_agent.stream` / `run` |

Everything else — event stream, response shape, threading, retries — is
identical across them.

## Lite agent

### Streaming with callbacks

```python
from snowflake.cortex.agents import StreamEvent

stream = client.agent.stream(
    {
        "models": {"orchestration": "claude-sonnet-4-5"},
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi."}]}],
    }
)
stream.on(StreamEvent.TEXT, lambda delta, _acc: print(delta, end="", flush=True))
stream.done()
```

`stream()` returns an [`AgentRunStream`](./03-streaming.md). The HTTP request is
issued on the first drain, so building the stream never blocks.

### Raw iterator

```python
from snowflake.cortex.agents import EventType

for event in client.agent.run({"messages": [...]}):
    if event["event"] == EventType.RESPONSE_TEXT_DELTA:
        print(event.get("text", ""), end="", flush=True)
```

`run()` streams by default and yields plain dicts. Use it when you want a `for`
loop and none of the callback ergonomics.

### One-shot final answer

```python
response = client.agent.run({"messages": [...], "stream": False})
print(response.text)                     # aggregated assistant text
print(len(response.tool_uses))           # typed content accessors
print(response.run_id)
```

With `stream=False` the SDK returns an
[`AgentResponseView`](./10-response-views.md) over the complete JSON body.

### Background kickoff

```python
run = client.agent.run(
    {
        "messages": [...],
        "thread_id": thread["thread_id"],
        "parent_message_id": 0,
        "stream": False,
        "background": True,
    }
)
print(run.run_id, run.initial_status)

view = run.wait()                        # block until done -> AgentResponseView
```

With `background=True` the call returns immediately with an
[`BackgroundRun`](./04-background-runs.md) handle. Background runs need a
`thread_id`: the server writes the reply into the thread rather than into your
HTTP response.

## Data agents

Register the spec once, then run it by name:

```python
target = {"database": "MY_DB", "schema": "PUBLIC", "name": "STOCKS_AGENT"}

client.agent.create(
    {
        "name": "STOCKS_AGENT",
        "models": {"orchestration": "auto"},
        "instructions": {"orchestration": "Use the analyst tool.", "response": "Be concise."},
        "tools": [{"tool_spec": {"type": "cortex_analyst_text_to_sql", "name": "analyst"}}],
        "tool_resources": {
            "analyst": {
                "semantic_view": "MY_DB.PUBLIC.STOCKS_DATA",
                "execution_environment": {"type": "warehouse", "warehouse": "MY_WH"},
            }
        },
    },
    target={"database": "MY_DB", "schema": "PUBLIC"},
    create_mode="orReplace",
)

stream = client.agent.stream_data({"messages": [...]}, target=target)
```

Every method that addresses a data agent accepts either `target=` (a dict) or the
individual `database=` / `schema=` / `name=` keyword arguments — whichever reads
better at the call site.

Full CRUD lifecycle: [07 · Data agents](./07-data-agents.md).

### Pinned version

Every newly created data agent gets a default `VERSION$1`.

```python
version_target = {**target, "version": "VERSION$1"}

client.agent.stream_version({"messages": [...]}, target=version_target)
client.agent.run_version({"messages": [...], "stream": False}, target=version_target)
```

`version` may be a version name (`VERSION$1`), a user-defined alias, or a system
shortcut (`FIRST`, `LAST`, `DEFAULT`, `LIVE`).

## Coding agent

```python
stream = client.coding_agent.stream(
    {
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Run: ls /workspace"}]}],
        "permission_policy": "always_allow",
        "workspace_mounts": [{"name": "USER$ME.PUBLIC.DEFAULT$", "mount_path": "/workspace"}],
        "models": {"orchestration": "claude-sonnet-4-5"},
    }
)
```

`client.coding_agent` takes flat, top-level fields (`permission_policy`,
`disabled_skills`, `workspace_mounts`, `stage_skills`), expands them into the
nested `tools` / `tool_resources` / `skills` wire shape, and delegates to
`client.agent`. Details: [06 · Coding agent](./06-coding-agent.md).

## Threading turns

Pass `thread_id` and `parent_message_id` to append to an existing conversation:

```python
client.agent.stream(
    {
        "thread_id": thread_id,
        "parent_message_id": previous_assistant_message_id,
        "messages": [...],
    }
)
```

`parent_message_id` is `0` for the first message on a thread. The assistant's own
`message_id` arrives on the `metadata` event — capture it for the next turn, or
let [`Conversation`](./05-conversation.md) do the bookkeeping.

## Passthrough fields

Request bodies are forwarded verbatim, so any field the API accepts works even if
the vendored spec has not caught up:

```python
client.agent.stream(
    {
        "messages": [...],
        "models": {"orchestration": "claude-sonnet-4-5"},
        "instructions": {"orchestration": "...", "response": "...", "system": "..."},
        "orchestration": {"budget": {"seconds": 60}},
        "tool_choice": {"type": "auto"},
        "experimental": {"SomeNewFlag": True},
    }
)
```

Bodies also accept a Pydantic model from
[`snowflake.cortex.agents.models`](./10-response-views.md#validating-with-generated-models)
if you want construction-time validation instead.

## Choosing a return type

`run` / `run_data` / `run_version` / `coding_agent.run` all dispatch on two body
fields:

| Body | Returns |
|---|---|
| `stream` unset or `True` (default) | `Iterator[AgentEvent]` — plain dicts |
| `stream=False` | `AgentResponseView` |
| `stream=False, background=True` | `BackgroundRun` |

The `stream*` methods always return `AgentRunStream` regardless of the body.

## Next

- [03 · Streaming](./03-streaming.md)
- [04 · Background runs](./04-background-runs.md)
- [10 · Response views](./10-response-views.md)
