# Threads (low-level)

A thread stores the ordered message history for a multi-turn interaction. Passing
`thread_id` + `parent_message_id` on an agent run appends to it, and the server
persists both the user turn and the assistant's reply.

[`Conversation`](./05-conversation.md) wraps this resource and threads the ids for
you. Use `client.threads` directly when you need to build request bodies by hand,
branch a thread in unusual ways, or integrate with code that already tracks ids.

## Identifiers

Thread and message ids are Python `int`s. Python integers are unbounded, so a
value above `2**53 - 1` round-trips exactly; this is the opposite of the
TypeScript SDK, which keeps the same ids as decimal strings so they cannot be
rounded by `Number`. The first parent on a thread is the integer `0`:

```python
{"thread_id": thread_id, "parent_message_id": 0}
```

`threads.describe` / `update` / `delete` also accept a decimal `str` if you
already have one. Do not pass a float.

## Create

```python
thread = client.threads.create(origin_application="my-app")
thread_id = thread["thread_id"]
```

Optional fields:

```python
client.threads.create(
    origin_application="my-app",         # max 16 bytes
    artifact_reference_ids=["..."],
    parent_thread_id="...",              # fork from another thread
    parent_thread_message_id="...",
)
```

> `origin_application` is capped at **16 bytes**. Longer values are a 400.

The spec advertises this endpoint as returning `type: string`, but the server
returns a `ThreadMetadata` object (verified on preprod6).

## Run an agent in a thread

```python
for event in client.agent.run(
    {
        "thread_id": thread_id,
        "parent_message_id": 0,              # 0 for the first message
        "models": {"orchestration": "auto"},
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi."}]}],
    }
):
    ...
```

The assistant's own `message_id` arrives on the `metadata` event — capture it and
pass it as `parent_message_id` on the next turn:

```python
assistant_message_id = None

def capture(event):
    global assistant_message_id
    metadata = event.get("metadata") or {}
    if metadata.get("role") == "assistant" and isinstance(metadata.get("message_id"), int):
        assistant_message_id = metadata["message_id"]

stream = client.agent.stream({...})
stream.on(StreamEvent.METADATA, capture)
stream.done()
```

## List

```python
page = client.threads.list(page_size=50)

for thread in page.data:                 # this page only
    ...

for thread in page:                      # every thread, auto-paginating
    ...
```

`list()` returns a [`ThreadsPage`](#pagination). Filters:

```python
client.threads.list(
    origin_application="my-app",
    page_size=50,
    last_thread_id=8834747996186,        # cursor: threads older than this
    task_name="...",
    task_id="...",
)
```

**Ordering: newest first.** The newest thread is at index 0, and the cursor
advances backward in time.

### Pagination

```python
page = client.threads.list(page_size=2)

page.data                # list[dict] — this page
page.has_more            # whether another page may exist
page.page_size
page.get_next_page()     # -> ThreadsPage
len(page), page[0]       # this page's length and items
```

Iterating the page walks every thread, fetching pages as needed. `has_more` is
`len(data) >= page_size`, so a full *final* page costs one extra empty request —
the API exposes no total count.

## Describe (fetch messages)

```python
detail = client.threads.describe(thread_id, page_size=20)
detail["messages"]                       # newest first
```

`threads.messages(...)` is an alias for the same endpoint.

Each message's `message_payload` is a JSON **string** of the persisted turn. Wrap
it for typed access:

```python
from snowflake.cortex.agents import ThreadMessageView

for raw in detail["messages"]:
    view = ThreadMessageView(raw)
    print(f"#{view.message_id} [{view.role}] {view.text}")
    for tool_use in view.tool_uses:
        print("  tool:", tool_use["tool_use"]["name"])
```

The persisted content is byte-identical to a live response's `content`, so a
historical turn is introspectable exactly like a fresh one. See
[10 · Response views](./10-response-views.md).

Filters:

```python
client.threads.describe(
    thread_id,
    page_size=20,
    last_message_id=1234,                     # cursor: messages older than this
    message_type="conversation",              # or "compaction"
)
```

## Rename / update

```python
client.threads.update(thread_id, thread_name="Q3 revenue")

# Or with the generated model:
from snowflake.cortex.agents.models import UpdateThreadRequest
client.threads.update(thread_id, UpdateThreadRequest(thread_name="Q3 revenue"))
```

## Delete

```python
client.threads.delete(thread_id)
```

Deletes the thread and every message in it.

## Search

```python
result = client.threads.search(query="data warehouse", limit=5)
result["threads"]
```

```python
client.threads.search(
    query="data warehouse",
    limit=5,
    query_type="FUZZY",                  # or "REGEX"
    agent_id=42,
    filter_expression="...",
)
```

Calling `search()` with neither `body` nor `query` raises `ValueError` before
anything is sent.

## Endpoints

```text
POST   /api/v2/cortex/threads            create
GET    /api/v2/cortex/threads            list (paginated)
GET    /api/v2/cortex/threads/{id}       describe (metadata + messages[])
POST   /api/v2/cortex/threads/{id}       update (rename, ...)
DELETE /api/v2/cortex/threads/{id}       delete
POST   /api/v2/cortex/threads/search     fuzzy search across threads
```

## Next

- [05 · Conversation](./05-conversation.md) — the same thing, without the id bookkeeping
- [10 · Response views](./10-response-views.md)
