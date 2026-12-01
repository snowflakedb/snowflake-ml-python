# Conversations and turns

`Conversation` represents a Snowflake thread. It hides run IDs, message-parent
bookkeeping, and the background execution wire fields. Choose a default agent
when creating the conversation, then consume the returned durable `Turn`.

```python
from snowflake.cortex.agents import (
    AgentResponse,
    Conversation,
    ConversationMessage,
    CortexAgentClient,
    Turn,
)

client: CortexAgentClient = CortexAgentClient(account="myaccount", auth="<pat>")
conversation: Conversation = client.conversations.create(
    origin_application="my-app",
    agent={"type": "inline", "spec": {"models": {"orchestration": "auto"}}},
)
turn: Turn = conversation.send("What is Snowflake Arctic?")
answer: AgentResponse = turn.result()
print(answer.text)
```

`send()` returns after the server accepts the request. `result()` waits for the
completed response. Every turn uses durable asynchronous execution internally.

## Choose a default agent, then override a turn

Inline agent:

```python
inline_conversation: Conversation = client.conversations.create(
    agent={"type": "inline", "spec": {"models": {"orchestration": "auto"}}}
)
turn: Turn = inline_conversation.send("Summarize the context.")
```

Named data agent:

```python
data_conversation: Conversation = client.conversations.create(
    agent={
        "type": "data",
        "spec": {
            "database": "MY_DB",
            "schema": "PUBLIC",
            "name": "STOCKS_AGENT",
            "version": "VERSION$2",  # optional
        },
    },
)
turn: Turn = data_conversation.send("What is the highest closing price?")
```

Coding agent:

```python
coding_conversation: Conversation = client.conversations.create(
    agent={
        "type": "coding",
        "spec": {
            "models": {"orchestration": "claude-sonnet-4-5"},
            "permission_policy": "always_allow",
            "workspace_mounts": [{"name": "USER$ME.PUBLIC.DEFAULT$"}],
        },
    },
)
turn: Turn = coding_conversation.send("Write hello.py in the workspace and run it.")
```

## Respond to a tool permission

For a coding conversation configured with ``permission_policy="always_ask"``,
call ``permission_requests()`` on the pending turn. Render the returned
request's options, then pass the request and selected option to
``send_permission_decisions``. The conversation waits for the paused turn and
uses its assistant message as the follow-up parent automatically.

```python
pending_turn = coding_conversation.send("Delete the temporary file.")

permission_requests = pending_turn.permission_requests()

def selected_decision_for(permission) -> str:
    return "Allow this command" if "Allow this command" in permission.options else "Deny"

if permission_requests:
    continued_turn = coding_conversation.send_permission_decisions(
        [
            (permission, selected_decision_for(permission))
            for permission in permission_requests
        ]
    )
    response = continued_turn.result()
else:
    response = pending_turn.result()

print(response.text)
```

See ``examples/conversation_permission_decision.py`` for a complete example.
Send a decision for every returned request: an omitted pending request is denied.
When passing a ``PermissionRequest`` to ``send_permission_decisions``, the SDK
rejects a decision that is not one of its ``options``.
To tell the model why a tool was denied, add an optional third ``reason`` item
to that decision tuple: ``(permission, "Deny", "The operation is not approved.")``.

## Execute client-side tools

When an inline agent emits a tool use with ``client_side_execute: true``, call
``client_tool_uses()``. Execute all returned invocations in your application,
then pass their plain text or JSON results together to ``send_tool_results``.
The helper builds the required ``tool_result`` content and uses the paused
assistant message as the follow-up parent.

```python
pending_turn = conversation.send("What is the weather in San Francisco?")
tool_uses = pending_turn.client_tool_uses()

if tool_uses:
    continued_turn = conversation.send_tool_results(
        [(tool_use, execute_client_tool(tool_use)) for tool_use in tool_uses]
    )
    response = continued_turn.result()
else:
    response = pending_turn.result()
```

See ``examples/conversation_client_tool.py`` for a complete generic-tool example.

`AgentSpec` is the public discriminated type: `type` selects `inline`, `data`,
or `coding`, and `spec` contains the configuration for that agent kind. Override
the default only for a turn that needs a different agent:

```python
turn: Turn = conversation.send(
    "Use the data agent for this question.",
    agent={
        "type": "data",
        "spec": {"database": "MY_DB", "schema": "PUBLIC", "name": "STOCKS_AGENT"},
    },
)
```

## Consume a turn

```python
answer: AgentResponse = turn.result()

for event in turn.events():
    print(event)

turn.cancel()
```

## Follow up, attach, and branch

Calls are automatically ordered. A later `send()` waits for the previous turn
and continues from the last successful assistant response. A failed turn does
not advance the conversation, and it does not block the next `send()`.

```python
first: Turn = conversation.send("Summarize quarterly revenue.")
first_answer: AgentResponse = first.result()
second: Turn = conversation.send("Now break it down by region.")

restored_conversation: Conversation = client.conversations.attach(
    conversation.id,
    agent={"type": "data", "spec": {"database": "MY_DB", "schema": "PUBLIC", "name": "STOCKS_AGENT"}},
)
branch: Conversation = restored_conversation.branch(earlier_assistant_message_id)
```

Pass `agent` to `attach()`. The agent from `create()` is not stored on the thread,
and omitting it makes later `send()` calls use an empty inline agent.

## Inspect and manage the thread

```python
messages: list[ConversationMessage] = conversation.history(page_size=100)
conversation.rename("Q3 revenue analysis")
conversation.delete()
```

Use `snowflake.cortex.agents.api` only when you need explicit run, thread, or streaming
resources.
