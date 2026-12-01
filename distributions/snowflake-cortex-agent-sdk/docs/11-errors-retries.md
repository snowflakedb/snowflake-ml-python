# Errors, retries, per-request options

## Exception hierarchy

```text
Exception
└── CortexAgentError                    base; also raised for client-side problems
    ├── CortexAgentAPIError             any non-2xx response
    │   ├── BadRequestError             400
    │   ├── AuthenticationError         401
    │   ├── PermissionDeniedError       403
    │   ├── NotFoundError               404
    │   ├── ConflictError               409
    │   ├── UnprocessableEntityError    422
    │   ├── RateLimitError              429
    │   └── InternalServerError         5xx
    ├── APIConnectionError              transport failure that survived retries
    │   └── APITimeoutError             a request, or one stream read, timed out
    └── APIConnectionAbortedError       your `cancel` event was set
```

Any status not listed above falls back to `InternalServerError` for 5xx and
`CortexAgentAPIError` otherwise, so an unrecognized status is never a bare
`Exception`.

Every `CortexAgentAPIError` carries:

```python
err.status        # int
err.request_id    # x-snowflake-request-id, when the server sent one
err.body          # parsed JSON body, or the raw text
err.message       # body["message"], else body["error"], else "HTTP <status>"
err.auth_refresh  # safe refresh-failure context, only when refresh_auth failed
```

`request_id` is the single most useful thing to log — it is what a Snowflake
support ticket or an internal trace lookup needs.

```python
from snowflake.cortex.agents import CortexAgentAPIError, NotFoundError

try:
    client.threads.describe(999999999)
except NotFoundError as err:
    ...                                  # 404 only
except CortexAgentAPIError as err:
    log.warning("cortex %s (request_id=%s): %s", err.status, err.request_id, err)
```

`create_api_error(status, request_id, body)` is exported if you need to build one
yourself — for example in a test double.

### Streaming and non-streaming raise the same thing

A streaming endpoint can fail *before* the stream starts, and when it does the
failure is an ordinary HTTP error. It raises the status-specific subclass, with
the server's message and the parsed JSON body, exactly as the non-streaming path
would:

```python
try:
    client.agent.stream(body).until_done()
except NotFoundError as err:      # works for streaming and non-streaming alike
    ...
```

Errors that arrive *during* a stream are different — see the `error` **event** row
in the table below.

## What gets raised where

<!-- markdownlint-disable MD013 -->

| Situation | Raised |
|---|---|
| Non-2xx on a JSON call | the matching `CortexAgentAPIError` subclass |
| Non-2xx on a streaming call | the **same** `CortexAgentAPIError` subclass a non-streaming call raises, at first drain |
| An `error` **event** mid-stream | nothing — recorded on `stream.error`, and re-raised by `final_message()` |
| Malformed SSE `data:` line | `CortexAgentError` |
| Connection dropped before the terminal event | `APIConnectionError` |
| Connection dropped *after* the terminal event | nothing — the payload was complete |
| No chunk within `stream_read_timeout` | `APITimeoutError` |
| DNS / TLS / reset, retries exhausted | `APIConnectionError` |
| `cancel` event set | `APIConnectionAbortedError` |
| Async task cancelled | `asyncio.CancelledError`, as normal |
| Missing `account` / `base_url`, a plaintext `base_url`, bad workspace mount, unparsable `run_id` | `CortexAgentError`, before any request |

<!-- markdownlint-enable MD013 -->

The third row is the one to watch: a server-side failure often arrives as an SSE
`error` event on an HTTP 200, not as a non-2xx. A run can look successful and
produce nothing. Either attach an `ERROR` callback, or use `final_message()`,
which raises.

## Retries

What is retried depends on the status and on whether the request is safe to
send twice:

<!-- markdownlint-disable MD013 -->

| Failure | Retried for |
|---|---|
| **503** (service unavailable), **429** (rate limit) | **Every request**, including `POST` and streaming `agent:run` |
| 408, 409, 500 and other 5xx | `GET` / `HEAD` / `OPTIONS`; other methods with a per-request `retry_policy`; streams with `retry_streaming` too |
| **502, 504** (gateway errors) | Non-streaming `GET` / `HEAD` / `OPTIONS` only. **Never** for `POST`/`PUT`/`DELETE` or any stream, even when opted in |
| Transport errors (DNS, TLS, connection reset) | Same as 408 / 5xx |
| Other 4xx | Never — a bad request will not become good |

<!-- markdownlint-enable MD013 -->

503 and 429 mean the request was refused before it was handled, by the ingress
shedding load or by rate limiting, so re-sending cannot start a duplicate run. A
502 or 504 comes from a gateway that may already have forwarded the request, so
replaying an `agent:run` could start a second run. The Cortex Code CLI retries
`agent:run` by the same rule.

Otherwise, streaming requests are not retried by default: once the request has
been handled, replaying could duplicate work. Opt in per call with
`options={"retry_policy": {"max_retries": 1, "retry_streaming": True}}`, for
example when reconnecting to a run stream.

A server can override the policy with an `x-should-retry: true|false` response
header. `false` always wins; `true` can force a retry of another status only on
a request that may be replayed, and never of a 502 / 504 on a non-idempotent or
streaming request.

### Timing

Backoff is `0.5 × 2^attempt` seconds, **capped at 8 s**, with jitter that only
ever shortens the wait (`× (0.75, 1.0]`) — so the cap is a real cap. Without the
ceiling, `max_retries=10` would end in a 512-second sleep. After a 503 or 429 the
backoff starts at 3 s instead (3 s, then 6 s, matching the CLI), because the
server is overloaded.

`Retry-After` is honoured when it is sane: `retry-after-ms` is preferred (more
precise), then `retry-after` as seconds, then as an HTTP date. A value outside
`0 < n ≤ 60` seconds is **ignored** in favour of normal backoff, so a server
answering `Retry-After: 86400` cannot park the caller for a day.

Auth headers are rebuilt on every attempt, so a callable authenticator can hand
back a refreshed token mid-retry.

Auth refresh is separate from transport retry. The SDK calls `refresh_auth` only
after a recognized token/session expiry response (including legacy `200` JSON
error envelopes), then asks `auth` for headers
again and replays the request. The default is one refresh and one replay. If the
refresh callback fails, the original API error is raised with
`err.auth_refresh.provider`, `err.auth_refresh.attempt`, and
`err.auth_refresh.request_id`; SDK-generated error messages do not include
authorization headers or token values.

### Configuration

```python
client = CortexAgentClient(account="...", auth="...", max_retries=3)   # default 2

client.threads.list(options={"max_retries": 0})                       # per call
```

`max_retries` also caps the 503 / 429 retries. Set `max_retries=0` to turn every
retry off: when the caller has its own retry policy, or when you want failures to
surface immediately.

## Per-request options

Every method takes `options=`, as a dict or a `RequestOptions`:

```python
from snowflake.cortex.agents import RequestOptions

client.threads.list(options={"timeout": 5.0, "max_retries": 0})
client.threads.list(options=RequestOptions(extra_headers={"X-Debug": "1"}))
```

| Option | Meaning |
|---|---|
| `timeout` | Total request timeout, seconds |
| `max_retries` | Retry budget for this call |
| `headers` | Headers replacing the client defaults |
| `query` | Query parameters |
| `extra_headers` | Headers merged on top of everything |
| `extra_query` | Query parameters merged on top |
| `extra_body` | Keys merged into the JSON body |
| `stream_read_timeout` | Streaming only: max gap between chunks, seconds. Default 600. `None` waits forever |
| `cancel` | A `threading.Event` for cooperative cancellation (sync client only) |

Anything left unset falls back to the client-level default. An unknown key raises
`TypeError` rather than being silently ignored.

The four most common ones are also **trailing keyword arguments** on resource
methods, so code written against the `anthropic` / `openai` SDKs reads the same
here:

```python
client.agent.stream(body, timeout=30.0, extra_headers={"X-Debug": "1"})
```

Trailing kwargs win over the same key in `options=`.

Unset is not the same as `None`: `timeout=None` means *no timeout*, while omitting
it means *use the client's*. That distinction is what
`snowflake.cortex.agents.NOT_GIVEN` exists for.

### `extra_body` — fields the spec has not caught up to

```python
client.agent.run(
    {"messages": [...], "stream": False},
    options={"extra_body": {"experimental": {"SomeNewFlag": True}}},
)
```

Merged over the body, so it can also override a field the SDK set. Requires the
body to be a mapping.

### `cancel` — the AbortSignal equivalent

```python
import threading

cancel = threading.Event()
threading.Timer(30.0, cancel.set).start()

client.agent.stream(body, options={"cancel": cancel}).done()
```

Checked before each attempt, during retry sleeps, and at every SSE event
boundary. Raises `APIConnectionAbortedError`.

`AgentRunStream.abort()` sets the stream's own event and needs no plumbing.

### `timeout` vs `stream_read_timeout`

`timeout` bounds a whole non-streaming request. For a stream it only bounds
connect and write, because a long agent run legitimately takes minutes.

`stream_read_timeout` bounds the **gap between chunks** on a stream — a
dead-socket detector, not a total-duration cap. The default is 10 minutes.
Pass ``None`` to wait indefinitely:

```python
client.agent.stream(body, options={"stream_read_timeout": 60.0})
```

Neither bounds `BackgroundRun.wait()`, which polls until a live result or a
committed thread reply appears. Use `cancel` for that path.

## Getting a request ID on success

The idiomatic way is `with_raw_response`, which keeps the resource method's
signature and returns an `APIResponse`:

```python
response = client.threads.with_raw_response.list(page_size=1)
response.response_body   # parsed body
response.request_id      # x-snowflake-request-id
response.status_code
response.headers
response.retries_taken   # how many retries it took to get here
response.response        # the httpx.Response
```

`client.request_with_response(...)` is the same thing one level lower, for paths
the resources do not cover.

On a stream, read `stream.request_id` after the first drain.

## Next

- [01 · Getting started](./01-getting-started.md)
- [03 · Streaming](./03-streaming.md)
- [09 · Feedback](./09-feedback.md) — where `request_id` is actually used
