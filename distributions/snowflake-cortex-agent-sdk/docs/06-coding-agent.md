# Coding agent

> **Recommended replacement for Cortex Code Agent API mode.** For server-side
> coding work, use `coding_agent` through a durable `Conversation` rather than
> `CortexCodeAgentOptions(mode="api")`. This is the public
> `code_toolset_all` contract and returns a durable `Turn` whose events can be
> handled directly.

A coding-agent run is a lite-agent run augmented with a `code_toolset_all` tool
that gives the model a sandbox: bash, file editors, bundled skills, and
optionally a mounted Snowflake workspace.

## Quick start

```python
stream = client.coding_agent.stream(
    {
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Run: ls -la"}]}],
        "permission_policy": "always_allow",
        "models": {"orchestration": "claude-sonnet-4-5"},
    }
)
stream.on(StreamEvent.TEXT, lambda delta, _acc: print(delta, end="", flush=True))
stream.done()
```

## API surface

```python
client.coding_agent.stream(body, options=...)   # -> AgentRunStream
client.coding_agent.run(body, options=...)      # dispatches like client.agent.run
expand_coding_agent_request(body)               # -> the plain agent request it sends
```

`run()` dispatches on the same two body fields as
[`client.agent.run`](./02-running-agents.md#choosing-a-return-type):

| Body | Returns |
|---|---|
| `stream` unset or `True` | `Iterator[AgentEvent]` |
| `stream=False` | `AgentResponseView` |
| `stream=False, background=True` | `BackgroundRun` |

For multi-turn coding work, use
[`client.conversations.create(agent={"type": "coding", "spec": ...})`](./05-conversation.md#choose-a-default-agent-then-override-a-turn).

## Migrate from Cortex Code API mode

```python
conversation = client.conversations.create(
    origin_application="cortex_agent_sdk",
    agent={
        "type": "coding",
        "spec": {
            "models": {"orchestration": "claude-sonnet-4-5"},
            "instructions": {"system": "Be concise."},
            "permission_policy": "always_allow",
            "workspace_mounts": [{"name": "USER$MYUSER.PUBLIC.DEFAULT$"}],
        },
    },
)
turn = conversation.send("Inspect /workspace and summarize the project.")
for event in turn.events():
    pass  # Render or handle Agent API events.
print(turn.result().text)
```

<!-- markdownlint-disable MD013 -->

| Cortex Code API mode | `coding_agent` / conversation replacement |
| --- | --- |
| `client.query()` / event stream | `conversation.send()` + `turn.events()` / `turn.result()` |
| `model` | `models: {"orchestration": ...}` |
| `system_prompt` / `append_system_prompt` | `instructions` |
| `snowflake_sandbox=True` | Automatic: `code_toolset_all` is always included |
| `api.v_stages` | `workspace_mounts` |
| `disallowed_tools`, sandbox-tool, and server-tool configuration | Managed by the public `code_toolset_all` backend contract; no experimental client configuration |
| `effort` | Managed by coding-agent model defaults (adaptive coding-agent models default to `medium`) |

<!-- markdownlint-enable MD013 -->

Hooks, MCP, and arbitrary client-side tool execution remain CLI-mode features;
server-side sandbox tools execute as part of the coding-agent run.

## What you pass

The REST surface nests these knobs several levels deep:

```text
tools[]:              {"tool_spec": {"type": "code_toolset_all", "name": <label>}}
tool_resources[<label>]:
  permission_policy:   {"type": "always_allow" | "always_ask"}
  disabled_skills:     ["dashboard", ...]
  workspace_mounts:    [{"name": ..., "type": "workspace", "mount_path": ...}]
skills[]:             [{"name": ..., "source": {"type": "STAGE", "path": ...}}]
```

`client.coding_agent` takes them flat, at the top level, and expands them. Every
standard run-request field (`messages`, `models`, `instructions`,
`orchestration`, `thread_id`, `parent_message_id`, `stream`, `background`, ...)
passes through unchanged.

### `permission_policy`

`"always_allow"` or `"always_ask"`. Omit it and the server default applies —
typically `always_ask` wherever prompting is enabled.

```python
{"permission_policy": "always_allow"}
```

With `always_allow`, destructive-looking commands run unprompted: `tool_use`
events carry no `permission` field, and status never reaches
`client_tool_use_request`. `examples/coding_agent_run.py` asserts both.

### `disabled_skills`

Names of bundled sandbox skills to hide from the LLM:

```python
{"disabled_skills": ["dashboard", "data-cleanrooms"]}
```

They are removed from the skill tool's description before the model sees it. This
does **not** apply to individual sandbox tools like `bash` or `web_search` — it
only filters skills.

An empty list is omitted from the wire payload rather than sent.

### `workspace_mounts`

```python
{
    "workspace_mounts": [
        {"name": "USER$TEST_USER_238.PUBLIC.DEFAULT$", "mount_path": "/workspace"},
    ]
}
```

`name` is a workspace FQN and must be a WORKSPACE object with a live version.
Regular stages silently no-mount — nothing fails, the directory is just empty.

Files persist across turns **and across threads**: workspace scope is user-level,
not thread-level. `examples/coding_agent_run.py` proves this by writing a marker
in one thread and reading it back in another.

#### `mount_path` restrictions

`mount_path` defaults to `/workspace` and must be a top-level path directly under
`/`. Nested paths fail *silently* server-side, because the server does not create
intermediate parent directories — so the SDK rejects them client-side instead:

```python
# raises CortexAgentError before anything is sent
{"workspace_mounts": [{"name": ws, "mount_path": "/workspace/nested"}]}
```

An empty or whitespace-only `name` is rejected the same way.

### `stage_skills`

Custom skills loaded from a Snowflake stage:

```python
{
    "stage_skills": [
        {"name": "probe", "path": "@DB.SCHEMA.STAGE/skills/probe"},
    ]
}
```

`name` must match the skill name declared in the stage's `SKILL.md` frontmatter,
and `path` must start with `@` (validated client-side).

Requires the `CORTEX_AGENT_ENABLE_COCO_STAGE_SKILL_MOUNTS` account parameter; the
server rejects the field otherwise.

### `git_repos` and `git_auth_mode`

Work on a git repository:

```python
client.coding_agent.run({
    "messages": [...],
    "git_repos": [{"url": "https://github.com/org/repo", "ref": "main", "mount_path": "/repos/repo"}],
    "git_auth_mode": "PREFERENCES",  # default when git_repos is set
})
```

Wire shape (`experimental`, merged with any `experimental` you pass):

```json
{"experimental": {"CodingAgent": {
  "GitAuthMode": "PREFERENCES",
  "GitRepos": [{"Url": "https://github.com/org/repo", "Ref": "main", "MountPath": "/repos/repo"}]
}}}
```

- `url` must be `https` without embedded credentials; at most 5 repos. `ref` defaults to `main`.
  `mount_path` is required when `/workspace` is itself a workspace or stage mount.
- `git_auth_mode="PREFERENCES"` uses the user's saved Git credential (the GitHub account connected in
  Snowsight, or a saved GitHub integration); `"DISABLED"` attaches none. `integration_name` per repo
  picks an integration instead.
- **Requires** the Git repository mounts feature to be enabled for your account; the service ignores
  `git_repos` otherwise.
- Commit and push are done by the agent in the sandbox with `git` / `gh`, using the same credential.
  There is no separate push API.

### `tools` and `tool_resources`

Extra tools to expose **in addition to** the code toolset:

```python
{
    "permission_policy": "always_allow",
    "tools": [{"tool_spec": {"type": "cortex_search", "name": "wiki"}}],
    "tool_resources": {"wiki": {"search_service": "DB.SCHEMA.SERVICE", "max_results": 3}},
}
```

The code toolset is always injected first and yours are appended — passing
`tools` never removes the sandbox. A `tool_resources` key colliding with
`tool_name` overwrites the code toolset's own block.

### `tool_name` (advanced)

The label used for the code toolset tool, which also becomes its
`tool_resources` key. Defaults to `"code_toolset_all"`.

**Do not override lightly.** Although the API generally requires
`tool_resources` keys to match the tool `name` — which the SDK handles correctly
for any override — the server-side `workspace_mounts` extraction currently reads
config keyed by the tool **type** (`"code_toolset_all"`), not the tool name. Set
`tool_name` to anything else and `workspace_mounts` silently no-mounts.
`permission_policy` and `disabled_skills` are unaffected.

## Inspecting the wire shape

`expand_coding_agent_request` is exported so you can see exactly what the SDK will
send, without sending it:

```python
from snowflake.cortex.agents import expand_coding_agent_request

wire = expand_coding_agent_request(
    {
        "messages": [...],
        "permission_policy": "always_allow",
        "disabled_skills": ["dashboard"],
        "workspace_mounts": [{"name": ws, "mount_path": "/workspace"}],
    }
)
wire["tools"]
# [{'tool_spec': {'type': 'code_toolset_all', 'name': 'code_toolset_all'}}]
wire["tool_resources"]
# {'code_toolset_all': {'permission_policy': {'type': 'always_allow'},
#                       'disabled_skills': ['dashboard'],
#                       'workspace_mounts': [{'name': ..., 'type': 'workspace',
#                                             'mount_path': '/workspace'}]}}
```

Client-side validation runs here, so this is also the cheapest way to check a
mount configuration.

## What this resource does NOT expose

- **No workspace liveness / stage-vs-workspace check.** That is a Snowflake-side
  setup concern (`ALTER WORKSPACE ... ADD LIVE VERSION`), and there is no cheap
  client-side detection.
- **No `code_execution` (legacy).** `code_toolset_all` supersedes it and the two
  are mutually exclusive server-side. Only the newer form is emitted.
- **No workflow-fields path** (top-level `model` / `response_instruction`). Those
  are mutually exclusive with LLM-orchestration fields server-side. Drop to
  `client.agent.*` if you need them.
- **No `experimental.VStages`.** It duplicates `workspace_mounts` at the wire
  level and behaves identically.

## Workspace mount troubleshooting

<!-- markdownlint-disable MD013 -->

| Symptom | Likely cause |
|---|---|
| `/workspace` exists but is empty | `name` is a stage, not a WORKSPACE with a live version |
| Mount path missing entirely | `mount_path` was nested — the SDK rejects these, so this means the request bypassed `expand_coding_agent_request` |
| Mounts ignored, permissions fine | `tool_name` was overridden; the server keys mount extraction off the tool *type* |
| Server rejects `skills` | `CORTEX_AGENT_ENABLE_COCO_STAGE_SKILL_MOUNTS` is off for the account |

<!-- markdownlint-enable MD013 -->

## Full example

`examples/coding_agent_run.py` covers streaming, non-streaming, wire-shape
inspection, workspace mounts, cross-thread persistence, the raw iterator,
background runs, and client-side validation.

## Next

- [05 · Conversation](./05-conversation.md)
- [02 · Running agents](./02-running-agents.md)
