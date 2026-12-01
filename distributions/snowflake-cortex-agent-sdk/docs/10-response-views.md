# Response views

A view is a read-only wrapper over a `content` list that gives you typed subsets
instead of hand-filtering on `item["type"]`.

The same content shape appears in two places, so both get the same accessors:

| View | Wraps |
|---|---|
| `AgentResponseView` | a runtime `AgentResponse` (non-streaming body, a drained stream, or a persisted reply) |
| `ThreadMessageView` | a message from `threads.describe()` |

Because the persisted content is byte-identical to a live response's, a
historical turn is introspectable exactly like a fresh one.

Items are returned as raw dicts, matching what the wire delivered.

## Where views come from

```python
# 1. A non-streaming run
view = client.agent.run({"messages": [...], "stream": False})

# 2. A drained stream — .events holds the retained wire trace
view = AgentResponseView.from_stream(client.agent.stream({"messages": [...]}))

# 3. A background run
view = client.agent.run({..., "stream": False, "background": True}).wait()

# 4. A persisted thread message
view = ThreadMessageView(client.threads.describe(tid)["messages"][0])

# 5. A persisted reply, presented as a response
view = AgentResponseView.from_thread_message(thread_message_view)
```

## Content accessors

One property per variant of the discriminated union:

```python
view.texts                     # type: "text"
view.thinkings                 # type: "thinking"
view.tool_uses                 # type: "tool_use"
view.tool_results              # type: "tool_result"
view.tool_results_aggregated   # type: "tool_results"
view.tables                    # type: "table"
view.charts                    # type: "chart"
view.assets                    # type: "asset"
view.suggested_queries         # type: "suggested_queries"
view.images                    # type: "image"
view.documents                 # type: "document"
view.artifacts                 # type: "artifact"
view.permission_decisions      # type: "permission_decision"
view.actual_user_messages      # type: "actual_user_message"
```

Each returns `[]` when nothing matched. `view.content` is the full list, in order.

### Aggregates and finders

```python
view.text                              # every text item's `text`, concatenated
view.find_tool_use()                   # first tool_use, or None
view.find_tool_use("analyst")          # first tool_use with that tool name
view.find_tool_result("analyst")
view.get_tool_uses_by_name("analyst")  # all matches
```

```python
for tool_use in view.tool_uses:
    print(tool_use["tool_use"]["name"], tool_use["tool_use"]["input"])

for table in view.tables:
    print(table["table"]["query_id"])
```

## `AgentResponseView` extras

```python
view.role            # "assistant"
view.metadata        # ResponseMetadata dict — ids, token usage, ...
view.message_id      # metadata.message_id, or None
view.run_id          # metadata.run_id, or None
view.request_id      # x-snowflake-request-id, when known
view.events          # list[AgentEvent] from a stream, else None
view.raw             # the underlying body
```

`events` is the discriminator for how the view was built: a list means it came
from a live stream, `None` means a non-streaming body or a persisted reply. This
matters after `BackgroundRun.wait()`, where either path is possible.

## `ThreadMessageView` extras

```python
view.role            # "user" | "assistant"
view.message_id      # use as parent_message_id to reply
view.parent_id
view.created_on      # ms since epoch
view.request_id
view.message_type    # "conversation" | "compaction"
view.artifact_id
view.raw

# Assistant turns only:
view.status
view.schema_version
view.tags            # model used, token counts, ...
```

A malformed or missing `message_payload` raises `CortexAgentError` naming the
`message_id`, rather than failing later with a `KeyError`.

## Validating with generated models

Views hand back dicts. When you want Pydantic validation instead, the generated
models are re-exported from `snowflake.cortex.agents.models`:

```python
from snowflake.cortex.agents.models import AgentResponse, ToolUseContentItem

typed = AgentResponse.model_validate(view.raw)
```

For request bodies:

```python
from snowflake.cortex.agents.models import AgentRunRequest

body = AgentRunRequest(
    models={"orchestration": "auto"},
    messages=[{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
)
client.agent.run(body)
```

Every body-accepting method takes a model or a plain dict. The model gets you
construction-time validation; a dict is the escape hatch when the vendored spec
has not caught up to the server.

For SSE events, use `models.parse_event` — see
[03 · Streaming](./03-streaming.md#validating-with-a-model).

## Next

- [03 · Streaming](./03-streaming.md)
- [08 · Threads](./08-threads.md)

Stream-derived response views and result/wait helpers expose the same bounded replay snapshot in
`events`. Their final response content remains complete even when replay is disabled or the terminal
response exceeds the byte budget.
