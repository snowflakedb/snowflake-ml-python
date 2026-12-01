# Changelog

## Unreleased

### Added

- **`client.coding_agent` accepts `git_repos` and `git_auth_mode`** to mount git repositories in the
  sandbox. They expand to `experimental.CodingAgent.GitRepos` and
  `GitAuthMode`, merged with any `experimental` you pass. Requires the Git repository mounts
  feature to be enabled for your account. See `docs/06-coding-agent.md`.

### Changed

- **SDK imports move from `cortex_agent_sdk` to `snowflake.cortex.agents`.**
  Old imports continue to work as aliases with a `DeprecationWarning`.
  The PyPI install name remains
  `snowflake-cortex-agent-sdk`. The SDK owns only the `agents` subpackage and
  shares its parent namespaces with other Snowflake packages.
- **`agent:run` is retried on HTTP 503 and 429 by default.** These statuses mean the request was
  refused before it was handled (the ingress shedding load, or rate limiting), so re-sending cannot
  start a duplicate run. They are now retried for every request, including `POST` and streaming
  calls such as `client.agent.stream()` and `client.agent.run()`, without a per-request
  `retry_policy` or `retry_streaming`. The budget is `max_retries` (default 2), and
  `max_retries=0` still turns all retries off. An `x-should-retry: false` response header still
  suppresses the retry. This matches the Cortex Code CLI.
- After a 503 or 429 the backoff starts at 3 s (3 s, then 6 s) instead of 0.5 s, still capped at
  8 s with jitter that only shortens the wait. A `Retry-After` of up to 60 s still wins.
- **HTTP 502 and 504 are no longer retried for non-idempotent or streaming requests**, even with a
  per-request `retry_policy`, `retry_streaming=True`, or an `x-should-retry: true` header: a gateway
  may already have forwarded the request, so a replay could start a duplicate run. Non-streaming
  `GET` / `HEAD` / `OPTIONS` still retry them.

Unchanged: 408, 409, 500 and other 5xx, and transport errors are retried as before (automatically
for `GET` / `HEAD` / `OPTIONS`; for other methods with a per-request `retry_policy`; for streams
only with `retry_streaming`).
