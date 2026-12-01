# Getting started

## Prerequisites

- Python 3.10+
- A Snowflake account with Cortex Agents enabled
- A credential: a Programmatic Access Token (PAT), a key-pair JWT, an OAuth
  access token, or a live `snowflake-connector-python` session

## Install

```bash
pip install snowflake-cortex-agent-sdk
```

Depends on `httpx`, `httpx-sse`, and `pydantic` v2.

## Configure the client

```python
from snowflake.cortex.agents import CortexAgentClient

client = CortexAgentClient(account="myaccount", auth="<pat>")
```

`account` is expanded to `https://<account>.snowflakecomputing.com`. If the
account identifier contains `_`, the SDK uses Snowflake's canonical hyphenated
host form for the derived URL. Pass `base_url` instead when you need a full URL
— a regional host, a preprod deployment, or a proxy:

```python
client = CortexAgentClient(
    base_url="https://myaccount.us-west-2.aws.snowflakecomputing.com",
    auth="<pat>",
)
```

`base_url` **must be `https://`**. Every request carries a credential in an
`Authorization` header, so the SDK refuses a plaintext endpoint rather than
putting your PAT on the wire in clear text. The one exception is a loopback host
(`http://localhost`, `http://127.0.0.1`), where a local mock server is a normal
thing to point at and nothing leaves the machine.

The client owns an `httpx.Client`. Close it when you are done, or use it as a
context manager:

```python
with CortexAgentClient(account="myaccount", auth="<pat>") as client:
    ...
```

### Client-wide config

```python
client = CortexAgentClient(
    account="myaccount",
    auth="<pat>",
    timeout=30.0,                          # seconds, non-streaming calls
    max_retries=3,                         # 408 / 409 / 429 / 5xx / transport errors
    default_headers={"X-App": "my-app"},   # added to every request
    default_query={"tenant": "acme"},      # added to every request
    http_client=my_httpx_client,           # bring your own transport / proxy / mTLS
)
```

Every one of these can be overridden per call — see
[11 · Errors and retries](./11-errors-retries.md).

## Auth

`auth=` accepts a PAT string, a zero-argument callable returning a token, or any
object with `get_auth_headers()`.

`get_auth_headers()` runs for every request attempt, including transport retries
and auth-refresh replays. `refresh_auth` is the reactive fallback: it runs only
after the API returns a recognized token/session expiry response, then the SDK
asks `auth` for headers again and replays the request. The default is one
refresh and one replay.

If `refresh_auth` fails, the SDK raises the original API error with
`err.auth_refresh.provider`, `err.auth_refresh.attempt`, and
`err.auth_refresh.request_id` attached for diagnostics. SDK-generated errors do
not include authorization headers or credential values.

### 1. PAT (Programmatic Access Token) — the common case

```python
import os
from snowflake.cortex.agents import CortexAgentClient, PatAuth

client = CortexAgentClient(account="myaccount", auth=os.environ["SNOWFLAKE_PAT"])

# Equivalent, and what the string shorthand builds internally:
client = CortexAgentClient(account="myaccount", auth=PatAuth(os.environ["SNOWFLAKE_PAT"]))
```

Sends `Authorization: Bearer <token>` plus
`X-Snowflake-Authorization-Token-Type: PROGRAMMATIC_ACCESS_TOKEN`.

`PatAuth` also takes a callable, for a token read from a rotating secret store:

```python
PatAuth(lambda: pathlib.Path("/var/run/secrets/pat").read_text().strip())
```

### 2. Key-pair JWT — server-to-server integrations

The SDK does not sign JWTs. Hand it a callable that returns a currently-valid
signed JWT; the callable runs on every request, so expiry is handled by your own
signer.

```python
from snowflake.cortex.agents import KeyPairJwtAuth

client = CortexAgentClient(account="myaccount", auth=KeyPairJwtAuth(mint_jwt))
```

Sends `X-Snowflake-Authorization-Token-Type: KEYPAIR_JWT`.

### 3. OAuth (External OAuth or Snowflake OAuth)

```python
from snowflake.cortex.agents import OAuthAuth

client = CortexAgentClient(account="myaccount", auth=OAuthAuth(access_token))

# Or refreshed per request:
client = CortexAgentClient(account="myaccount", auth=OAuthAuth(lambda: refresh_token()))
```

Sends `X-Snowflake-Authorization-Token-Type: OAUTH`.

### 4. Reusing a `snowflake-connector-python` connection

A connector session token uses a different header shape —
`Authorization: Snowflake Token="..."`, with no token-type header.

```python
import snowflake.connector
from snowflake.cortex.agents import CortexAgentClient, SnowflakeSessionTokenAuth

conn = snowflake.connector.connect(...)
client = CortexAgentClient(
    base_url=f"https://{conn.host}",
    auth=SnowflakeSessionTokenAuth(lambda: conn.rest.token),
)
```

Prefer the callable form so token renewal inside the connector is picked up
automatically.

The SDK intentionally does not expose `from_snowflake_connection()` until the
connector documents stable public accessors for both the current session token
and the API host. Keep the token supplier and `base_url` explicit in
application code.

### 5. Custom authenticator

Anything with `get_auth_headers() -> dict[str, str]` works:

```python
class VaultAuth:
    def get_auth_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {vault.read('cortex/pat')}",
            "X-Snowflake-Authorization-Token-Type": "PROGRAMMATIC_ACCESS_TOKEN",
        }

client = CortexAgentClient(account="myaccount", auth=VaultAuth())
```

`get_auth_headers()` is called once per request attempt, including retries and
auth-refresh replays, so a refreshed token is picked up mid-retry.

## Your first agent run

```python
import os
from snowflake.cortex.agents import CortexAgentClient, EventType

client = CortexAgentClient(account="myaccount", auth=os.environ["SNOWFLAKE_PAT"])

for event in client.agent.run(
    {
        "models": {"orchestration": "claude-sonnet-4-5"},
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "What is Snowflake Arctic?"}]}
        ],
    }
):
    if event["event"] == EventType.RESPONSE_TEXT_DELTA:
        print(event.get("text", ""), end="", flush=True)
```

Or, with the callback API and a single terminal call:

```python
from snowflake.cortex.agents import StreamEvent

stream = client.agent.stream(
    {
        "models": {"orchestration": "claude-sonnet-4-5"},
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi."}]}],
    }
)
stream.on(StreamEvent.TEXT, lambda delta, _acc: print(delta, end="", flush=True))
print(f"\n{len(stream.final_text())} chars")
```

Or, if you only want the answer:

```python
answer = client.agent.stream({"messages": [...]}).final_text()
```

> Do not set a top-level `model` field. It routes to the legacy v1 execution
> path, which emits `message.delta` events instead of the v2 spec events. Use
> `models={"orchestration": ...}`.

## Async

The same surface, awaited:

```python
import asyncio
from snowflake.cortex.agents import AsyncCortexAgentClient

async def main() -> None:
    async with AsyncCortexAgentClient(account="myaccount", auth="<pat>") as client:
        stream = client.agent.stream({"messages": [...]})
        async for text in stream.text_stream:
            print(text, end="", flush=True)

asyncio.run(main())
```

Reach for it inside FastAPI, an async worker, a notebook event loop, or whenever
you have independent runs to make concurrently. See [12 · Async](./12-async.md).

## Where to go next

- [02 · Running agents](./02-running-agents.md) — lite, data agent, versioned,
  coding agent; picking a return type
- [03 · Streaming](./03-streaming.md) — the event union, callbacks, cancellation
- [05 · Conversation](./05-conversation.md) — multi-turn without hand-managing ids
- [11 · Errors and retries](./11-errors-retries.md) — the exception hierarchy and
  per-request options
- [12 · Async](./12-async.md) — `AsyncCortexAgentClient`
