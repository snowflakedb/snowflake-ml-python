# Data agents (named and versioned)

A data agent is an agent spec registered in a Snowflake schema. Instead of
inlining `models` / `instructions` / `tools` / `tool_resources` on every request,
you register them once and run the agent by name.

Everything addressing a data agent accepts either `target={...}` or the individual
`database=` / `schema=` / `name=` keyword arguments.

## CRUD lifecycle

```python
schema_target = {"database": "MY_DB", "schema": "PUBLIC"}
agent_target = {**schema_target, "name": "STOCKS_AGENT"}

client.agent.create(spec, target=schema_target, create_mode="orReplace")
client.agent.list(target=schema_target)
client.agent.describe(target=agent_target)
client.agent.update({"comment": "..."}, target=agent_target)
client.agent.delete(target=agent_target, if_exists=True)
```

### Create

```python
client.agent.create(
    {
        "name": "STOCKS_AGENT",
        "comment": "Answers questions about stock prices",
        "models": {"orchestration": "auto"},
        "instructions": {
            "orchestration": "Use the analyst tool for stock questions.",
            "response": "Be concise.",
        },
        "tools": [
            {
                "tool_spec": {
                    "type": "cortex_analyst_text_to_sql",
                    "name": "analyst",
                    "description": "Query stock prices",
                }
            }
        ],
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
```

`create_mode` is `"errorIfExists"` (the server default), `"orReplace"`, or
`"ifNotExists"`.

An analyst tool needs an `execution_environment`. Without one the server rejects
the tool with `391920`, which arrives as an **error event** on the stream rather
than a raised exception — so a run can look successful while producing nothing.

Creating an agent also creates a default `VERSION$1`.

### List

```python
agents = client.agent.list(target=schema_target, like="SDK%", show_limit=10)
for agent in agents:
    print(agent["name"], agent["owner"])
```

Filters: `like` (SQL pattern), `from_name` (start after a name), `show_limit`.

### Describe

```python
info = client.agent.describe(target=agent_target)
info["name"], info["owner"], info["database_name"], info["schema_name"]
```

### Update

```python
client.agent.update({"comment": "Updated by the SDK"}, target=agent_target)
```

Takes the same shape as `create`, minus `name`.

### Delete

```python
client.agent.delete(target=agent_target, if_exists=True)
```

`if_exists=True` makes deleting a nonexistent agent a success instead of a 404.

## Running a data agent

Same four shapes as a lite agent — see
[02 · Running agents](./02-running-agents.md):

```python
# Streaming, callback API
stream = client.agent.stream_data({"messages": [...]}, target=agent_target)

# Raw iterator
for event in client.agent.run_data({"messages": [...]}, target=agent_target):
    ...

# One-shot
view = client.agent.run_data({"messages": [...], "stream": False}, target=agent_target)

# Background
run = client.agent.run_data(
    {"messages": [...], "thread_id": tid, "parent_message_id": 0,
     "stream": False, "background": True},
    target=agent_target,
)
```

The run body carries only the turn — `messages`, `thread_id`,
`parent_message_id`, `stream`, `background`. The agent's own spec comes from the
registration, though `models` / `instructions` / `tools` can still be supplied
per run to override it.

## Versioned runs

```python
version_target = {**agent_target, "version": "VERSION$1"}

client.agent.stream_version({"messages": [...]}, target=version_target)
client.agent.run_version({"messages": [...], "stream": False}, target=version_target)
```

`version` may be a version name (`VERSION$1`), a user-defined alias, or a system
shortcut: `FIRST`, `LAST`, `DEFAULT`, `LIVE`. It can live in the target dict or be
passed as `version=`; omitting both raises `CortexAgentError` before any request
is sent.

Pin a version when you want reproducibility across an agent edit.

## Feedback

The feedback endpoint only exists for registered data agents — the lite path has
no equivalent. See [09 · Feedback](./09-feedback.md).

## Combining with the coding agent

`client.coding_agent` targets the lite endpoint only. To combine a sandbox with a
data agent's tools, register the code toolset in the agent spec itself, or pass
`tools` / `tool_resources` per run through `client.agent.*`.

## Full example

`examples/data_agent_crud.py` walks create → list → describe → update →
`stream_data` → `stream_version` → `run_version` (non-streaming, raw iterator, and
background) → delete.

## Next

- [02 · Running agents](./02-running-agents.md)
- [09 · Feedback](./09-feedback.md)
