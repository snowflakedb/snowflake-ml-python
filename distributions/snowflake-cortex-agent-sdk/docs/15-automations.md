# Automations

These methods manage Snowflake-hosted `AGENT TASK`s in your personal database,
`USER$.PUBLIC`. They reuse the client's authentication through the Snowflake SQL API;
no additional connector or ML package is required. Your user needs the `EXECUTE AGENT TASK`
account privilege and access to the saved agent. Automations execute as the owning user
with that user's **default role and default secondary roles**, rather than the role
active when the task was created. See the [automations documentation](https://docs.snowflake.com/en/user-guide/cortex-code/cortex-code-automations)
for availability, scheduling limits, access, and billing.

Task names and each component of the agent target are exact, case-sensitive names;
use `SALES_AGENT` to refer to an agent created as the unquoted identifier `SALES_AGENT`.
Do not include SQL quoting around the names; the SDK quotes them for you.

Creation leaves the task **suspended by default** and fails if its name already exists. Resuming
it enables the schedule; executing it submits one immediate run. Supported schedules
run at most once per hour: use `60 MINUTES`, a longer interval, or a suitable
`USING CRON ...` expression. Schedule validation is performed by Snowflake.

```python
import os
from snowflake.cortex.agents import CortexAgentClient

with CortexAgentClient(account="myaccount", auth=os.environ["SNOWFLAKE_PAT"]) as client:
    client.automations.create(
        "DAILY_SALES",
        agent={"database": "ANALYTICS", "schema": "PUBLIC", "name": "SALES_AGENT"},
        prompt="Summarize yesterday's sales.",
        schedule="USING CRON 0 9 * * * UTC",
        enabled=True,
    )
    print(client.automations.list().rows)
```

Pass `enabled=True` to create and enable the schedule in one SDK call; the default
`enabled=False` leaves it suspended. This is separate from `resume_thread`, which
controls conversation reuse.

Creation and resumption are separate SQL statements. If creation succeeds but
resumption fails, the error is propagated and the task already exists. Check its
state with `describe`/`list` before retrying, and call `resume` as needed. The SDK
does not automatically drop a successfully created task. The returned result is
the original creation response, even when the schedule is subsequently enabled.

For a complete runnable lifecycle, see [the saved-agent example](../examples/automations.py).
It creates a temporary saved agent/task, checks suspended/started states, executes once, verifies the response
in an automation-owned thread, prints its full response as JSON with nested message
payloads decoded, and removes its tasks, threads, and agent in cleanup.
An annual schedule prevents unintended scheduled runs during the example.

From the Python SDK directory, load your connection profile and run the example:

```bash
source scripts/lib_conn.sh
load_connection my_connection
uv run python examples/automations.py
```

`AsyncCortexAgentClient` exposes the same methods, awaited. Set `resume_thread=True`
on `create` to continue the task's previous conversation on subsequent runs.

- `list()` lists all agent tasks in `USER$.PUBLIC`, including tasks created elsewhere.
- `describe(name)` returns the stored SQL definition, schedule, and state.
- `execute(name)` submits an immediate run; its result does **not** mean the agent has finished.
- `suspend(name)` pauses scheduling; `resume(name)` enables it.
- `delete(name)` drops the task.

SQL-backed lifecycle methods return an `AutomationResult`: `.rows` contains all result partitions mapped
to column names, `.statement_handle` identifies the SQL statement, and `.response`
contains its unmodified first-partition `APIResponse`, including headers and request ID.
Values retain SQL API formatting (usually strings or `None`). The direct API resource's
`with_raw_response` variant returns the first completed SQL response without collecting
additional partitions.

SQL statements that return HTTP 202 are polled until complete. `wait_timeout=60`
controls the waiting budget for each SQL statement, and `options=` accepts the normal request overrides.
`AutomationWaitTimeoutError.statement_handle` identifies the pending SQL statement;
timing out or cancelling the local wait does **not** cancel SQL or an agent run on
Snowflake. Check its status before submitting the operation again. Sync callers can
pass `options={"cancel": event}`; async callers can cancel their asyncio task.

`create` handles both automation kinds. `type="agent"` is the default and requires
an `agent` target, preserving existing saved-agent calls. Coding options apply only
to `type="coding"`; the type field selects the specification and is not sent to SQL.

## Update an automation

Use `update` to change an existing task in place, retaining its task ID and unspecified
settings. Both automation types support `prompt`, `schedule`, and `display_name`
(the task comment, not an identifier rename); `model` applies to CoCo tasks.
Omit a field or pass `None` to leave it unchanged. At least one change is required.

```python
response = client.automations.update(
    "DAILY_SALES",
    prompt="Summarize this week's sales.",
    schedule="USING CRON 0 9 * * MON UTC",
    display_name="Weekly sales summary",
)
print(response.status_code)
```

`AsyncCortexAgentClient` exposes the same method, awaited. Unlike SQL-backed lifecycle
methods, `update` returns the alter endpoint's `APIResponse` directly, including its
body, headers, and request ID. Use normal `options` (including `timeout` and
cancellation) for these REST calls; `wait_timeout` doesn't apply.

The SDK reads the stored task, patches its specification without rebuilding it,
and suspends a started task before altering it. It resumes only after a successful
alter if the task was started beforehand. An already-suspended task stays suspended.
If alter fails, the task remains suspended; if resume fails, the update has already
been applied. Inspect the task before retrying. This sequence is not atomic; avoid
concurrent edits to the same task.

Updates accept the same minute-interval and cron schedule strings as the examples
above. Display names must be nonempty, at most 500 characters, and cannot contain
`$$`. Updating does not change the task's automation type, agent target, workspace,
hooks, or attached integrations. To change fields outside this partial-update API,
use another supported automation interface or recreate the task.

See the [runnable update example](../examples/automation_updates.py). It updates temporary
saved-agent and CoCo tasks, verifies their IDs and both scheduling states, and cleans up.

## Cortex Code (CoCo) automations

Use `create` with `type="coding"` for a scheduled CoCo sandbox run instead of targeting a saved agent:

```python
client.automations.create(
    "DAILY_CHECK",
    type="coding",
    prompt="Check yesterday's failed tasks and summarize the likely causes.",
    schedule="USING CRON 0 9 * * * UTC",
    model="auto",
    enabled=True,
)
```

The async client exposes the same method, awaited. List, describe, execute, suspend,
resume, and delete work on both kinds of tasks.

CoCo runs unattended: there is no interactive client to approve tool calls. The
specification enables the headless sandbox and disables interactive permission
requests, matching CoCo's cloud-automation builder. `Automation=true` selects CoCo's
default read-only Snowflake session scope; this does not make sandbox files read-only.
Server privileges and feature availability still govern execution. The CoCo fields
use the existing cloud-automation specification, including its `experimental` settings.

`workspace_stage` defaults to `USER$.PUBLIC.DEFAULT$`, mounted at `/workspace`.
Pass a fully qualified workspace FQN (quoted identifiers are supported) to mount an
existing workspace with a live version, or `None` to omit the mount. `resume_thread=True`
continues the previous conversation; `disable_email=True` suppresses the owner's
automation report email. Creation is suspended by default; `enabled=True` activates the schedule after creation.

This helper covers core scheduled sandbox runs. Git repository provisioning,
network integrations, secrets, MCP attachments, and custom hooks are not configured
by this creation API.

See the [runnable CoCo example](../examples/coding_automations.py). It omits workspace
mounts for an isolated sandbox and disables report email, runs a harmless `printf`
through the bash tool, verifies the persisted assistant response and tool invocation,
prints the full thread response with decoded message payloads, and deletes the task
and its thread.

After loading the connection profile as above, run the example:

```bash
uv run python examples/coding_automations.py
```
