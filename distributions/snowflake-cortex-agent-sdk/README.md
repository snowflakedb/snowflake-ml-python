# Snowflake Cortex Agent SDK for Python

Python SDK for the Snowflake Cortex Agent REST API. Covers the current public surface:

- Durable lite, data-agent, and coding-agent conversations
- Named + versioned data agents through the direct API client
- Coding-agent runs with sandbox, bash, skills, and workspace mounts
- Threads, background runs, streaming, and feedback through `snowflake.cortex.agents.api`
- High-level `Conversation.send()` -> `Turn` abstraction
- Route-test helpers in `snowflake.cortex.agents.testing` (see `docs/13-testing.md`)
- Curated `AgentResponse` content and usage view
- Synchronous and asyncio clients
- Claude-shaped local Cortex Code sessions via `snowflake.cortex.agents.cortexcode`

## Automations

Schedule saved Cortex Agents and CoCo sandbox runs with `client.automations`.
Create, list, inspect, run,
pause, resume, and delete personal agent tasks using the same client authentication.
See [Automations](docs/15-automations.md) for examples and execution semantics.

## Install

[View `snowflake-cortex-agent-sdk` on PyPI](https://pypi.org/project/snowflake-cortex-agent-sdk/).

```bash
pip install snowflake-cortex-agent-sdk
```

Requires Python 3.10 or newer.

Import the SDK from `snowflake.cortex.agents`. The install name remains
`snowflake-cortex-agent-sdk`; `snowflake-ml-python` separately provides ML APIs
under `snowflake.ml` and Cortex functions under `snowflake.cortex`.

Existing `cortex_agent_sdk` imports, including submodules such as
`cortex_agent_sdk.api`, continue to work as deprecated aliases. They issue a
`DeprecationWarning`; update imports to `snowflake.cortex.agents` when convenient.

## Quickstart

```python
import os
from snowflake.cortex.agents import (
    AgentResponse,
    Conversation,
    ConversationMessage,
    CortexAgentClient,
    Turn,
)

client: CortexAgentClient = CortexAgentClient(
    account="my_account",
    auth=os.environ["SNOWFLAKE_PAT"],
)

conversation: Conversation = client.conversations.create(
    origin_application="cortex_agent_sdk",
    agent={"type": "inline", "spec": {"models": {"orchestration": "claude-sonnet-4-5"}}},
)

turn: Turn = conversation.send("What is Snowflake Arctic?")
print(f"run: {turn.id}")

answer: AgentResponse = turn.result()
print(answer.text)

history: list[ConversationMessage] = conversation.history()
```

Set a default agent when creating a conversation. A send can override it for one
turn when needed:

```python
inline_turn: Turn = conversation.send(
    "Summarize the context.",
    agent={"type": "inline", "spec": {"models": {"orchestration": "auto"}}},
)

data_turn: Turn = conversation.send(
    "Which products grew fastest?",
    agent={
        "type": "data",
        "spec": {"database": "ANALYTICS", "schema": "PUBLIC", "name": "SALES_AGENT"},
    },
)

coding_turn: Turn = conversation.send(
    "Fix the failing test.",
    agent={
        "type": "coding",
        "spec": {
            "models": {"orchestration": "claude-sonnet-4-5"},
            "permission_policy": "always_allow",
            "workspace_mounts": [{"name": "USER$MY_USER.PUBLIC.DEFAULT$"}],
        },
    },
)
```

Use `turn.events()` for event-level progress and `turn.cancel()` to stop a run.

## Async

The asynchronous API mirrors the sync API:

```python
from snowflake.cortex.agents import AgentResponse, AsyncConversation, AsyncCortexAgentClient, AsyncTurn

async with AsyncCortexAgentClient(account="my_account", auth="<token>") as client:
    conversation: AsyncConversation = await client.conversations.create(
        origin_application="cortex_agent_sdk",
        agent={"type": "inline", "spec": {"models": {"orchestration": "auto"}}},
    )
    turn: AsyncTurn = await conversation.send("Analyze this data.")
    answer: AgentResponse = await turn.result()
```

## Cortex Code sessions (`snowflake.cortex.agents.cortexcode`)

`snowflake.cortex.agents.cortexcode` is the Cortex Code SDK for driving the local
`cortex` binary from Python. It exposes one-shot `query()` calls and long-lived
`CortexCodeSDKClient` sessions with permissions, hooks, MCP, plugins, structured
output, and session controls.

```python
import asyncio
from snowflake.cortex.agents.cortexcode import AssistantMessage, ResultMessage, query

async def main() -> None:
    async for message in query(prompt="Summarize this repository"):
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if hasattr(block, "text"):
                    print(block.text, end="")
        elif isinstance(message, ResultMessage):
            print(f"\nDone: {message.subtype}")

asyncio.run(main())
```

This entry point runs the local Cortex Code CLI. For server-side integrations,
use the package-root `CortexAgentClient` with a coding-agent conversation
instead.

## Resources at a glance

| Resource | Purpose |
| --- | --- |
| `client.conversations` | Create, attach, list, and search conversations |
| `client.feedback` | Send feedback for a data-agent turn |

`Conversation` binds a thread to an inline, data, or coding agent and hides
message and run plumbing. `send()` returns a `Turn` with `id`, `result()`,
`events()`, and `cancel()`.

For direct REST request shapes, streaming modes, raw response wrappers, or SSE
parsing, import `CortexAgentClient` and related types from
`snowflake.cortex.agents.api`.

Separate entry point, not a `client.*` resource:

<!-- markdownlint-disable MD013 -->

| Entry point | Purpose |
| --- | --- |
| `snowflake.cortex.agents.cortexcode` | Python SDK for the local Cortex Code CLI: permissions, hooks, MCP, plugins, and session controls |

<!-- markdownlint-enable MD013 -->

## Auth at a glance

Authentication headers are rebuilt for every attempt. `refresh_auth` runs only
for recognized token/session expiry responses, including legacy `200` JSON error
envelopes; by default the SDK refreshes once
and replays the request once. SDK-generated errors do not include credential
values.

<!-- markdownlint-disable MD013 -->

| Class | For | Header shape |
| --- | --- | --- |
| `PatAuth` (or string shorthand) | Programmatic Access Token | `Authorization: Bearer <token>` + `X-Snowflake-Authorization-Token-Type: PROGRAMMATIC_ACCESS_TOKEN` |
| `OAuthAuth` | External OAuth / Snowflake OAuth access tokens | `Authorization: Bearer <token>` + `X-Snowflake-Authorization-Token-Type: OAUTH` |
| `KeyPairJwtAuth` | Key-pair JWT auth | `Authorization: Bearer <token>` + `X-Snowflake-Authorization-Token-Type: KEYPAIR_JWT` |
| `SnowflakeSessionTokenAuth` | `snowflake-connector-python` session tokens | `Authorization: Snowflake Token="<token>"` |
| `CallableAuth` | Lazy token minting | Bearer + configurable token-type header |
| Custom `Authenticator` | Anything else | You return the header map |

<!-- markdownlint-enable MD013 -->

## Status

Preview. Expect breaking changes as the underlying API stabilizes.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).

### Cross-language stream limits

The REST stream replay budget counts the UTF-8 bytes of each SSE JSON `data`
payload before parsing (including JSON whitespace and number spelling, excluding
SSE field prefixes). A discriminator injected from an SSE `event` header also
charges the UTF-8 bytes of that name (the SSE default is `message`). Multiline
data is counted after SSE joins the lines with newlines. The newest contiguous
suffix is retained; eviction and `clearReplay()` / `clear_replay()` preserve the
accumulated final response. Python synthetic `events=` iterators have no wire
payload, so their budget uses compact JSON.

Streaming response headers and subsequent chunk gaps use `streamReadTimeoutMs` /
`stream_read_timeout` (10 minutes by default; `null` / `None` disables the read
limit). A general request timeout does not override that streaming read deadline.
Fetch has no separate connection/write deadlines; Python HTTPX still applies its
general timeout to connection and write operations. Non-streaming timeout behavior
is unchanged.

Built-in authenticators mask normal logging and exclude credential fields from
ordinary object enumeration. Explicit token/header access remains supported;
Python slot inspection is not equivalent to JavaScript runtime-private fields.
Both SDKs require non-negative safe integers (at most `2**53 - 1`) for replay
limits and count rendered error excerpts in Unicode code points; credential
redaction and raw programmatic bodies are preserved.
