"""Live smoke test against ~/.snowflake/config.toml.

    uv run python scripts/smoke_test.py                     # uses [connections.snowpilot_test]
    CORTEX_CONN=myacct uv run python scripts/smoke_test.py

Same coverage as the TypeScript SDK's smoke test — verifies auth, streaming
plumbing, thread CRUD, and error handling. Does NOT assert on event shapes
(preprod may emit legacy `message.delta` events instead of the spec's
`response.text.delta`).
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

from snowflake.cortex.agents import CortexAgentAPIError, CortexAgentClient

CONN = os.environ.get("CORTEX_CONN", "snowpilot_test")

config = (Path.home() / ".snowflake" / "config.toml").read_text()
match = re.search(rf"\[connections\.{re.escape(CONN)}\](.*?)(?=\n\[|\Z)", config, re.S)
if not match:
    raise SystemExit(f"no [connections.{CONN}] section in ~/.snowflake/config.toml")
section = match.group(1)


def get(key: str) -> str:
    m = re.search(rf'^{key}\s*=\s*"(.*)"', section, re.M)
    if not m:
        raise SystemExit(f"missing {key} in [connections.{CONN}]")
    return m.group(1)


# Preprod accounts with underscores in the hostname (e.g. `snowpilot_test`)
# have TLS certs that don't include the underscore hostname in their SAN. This
# is fine for the smoke test — set CORTEX_SSL_VERIFY=0 to disable verification.
import httpx  # noqa: E402

verify = os.environ.get("CORTEX_SSL_VERIFY", "1") != "0"
http_client = httpx.Client(timeout=60.0, verify=verify)
client = CortexAgentClient(base_url=f"https://{get('host')}", auth=get("password"), http_client=http_client)

print(f"connection: {CONN}")
print(f"host:       {get('host')}")
print(f"user:       {get('user')}")

pass_count = 0
fail_count = 0


def step(label: str, fn):
    global pass_count, fail_count
    print(f"\n{label}")
    try:
        fn()
        pass_count += 1
        print("  PASS")
    except CortexAgentAPIError as e:
        fail_count += 1
        print(f"  FAIL: HTTP {e.status} req={e.request_id}")
        print(f"  body: {str(e.body)[:400]}")
    except Exception as e:
        fail_count += 1
        print(f"  FAIL: {e!r}")


thread_id: int = 0


def t_list():
    threads = client.threads.list(page_size=5)
    print(f"  got {len(threads)} thread(s)")


def t_create():
    global thread_id
    meta = client.threads.create(origin_application="external")
    thread_id = meta["thread_id"]
    print(f"  thread_id={thread_id} origin={meta.get('origin_application')} created_on={meta.get('created_on')}")


def t_stream():
    events = 0
    text_chunks = 0
    text_len = 0
    kinds: set[str] = set()
    for ev in client.agent.run(
        {
            "model": os.environ.get("CORTEX_MODEL", "llama3.1-70b"),
            "messages": [{"role": "user", "content": [{"type": "text", "text": "One sentence about MPP databases."}]}],
        }
    ):
        events += 1
        kind = ev.get("event")
        kinds.add(kind)
        # Handle both spec's `response.text.delta` and preprod's `message.delta`.
        if kind == "response.text.delta":
            text_chunks += 1
            text_len += len(ev.get("text") or "")
        elif kind == "message.delta":
            delta = ev.get("delta") or {}
            content = delta.get("content") or [{}]
            chunk = content[0].get("text") or ""
            if chunk:
                text_chunks += 1
                text_len += len(chunk)
    print(f"  events={events} kinds={','.join(sorted(kinds))} textChunks={text_chunks} textLen={text_len}")
    if events == 0:
        raise RuntimeError("no events received")


def t_describe():
    detail = client.threads.describe(thread_id, page_size=20)
    print(f"  thread={detail.get('metadata', {}).get('thread_id')} messages={len(detail.get('messages') or [])}")


def t_rename():
    client.threads.update(thread_id, thread_name="cortex-agent-sdk smoke test (py)")
    detail = client.threads.describe(thread_id, page_size=0)
    print(f"  new name: \"{detail.get('metadata', {}).get('thread_name')}\"")


def t_search():
    res = client.threads.search(query="smoke test", limit=5)
    print(f"  matched {len(res.get('threads') or [])} thread(s)")


# ---- data agent CRUD (opt-in via CORTEX_AGENT_DB/SCHEMA; default SNOWFLAKE_INTELLIGENCE.PUBLIC) ----

agent_db = os.environ.get("CORTEX_AGENT_DB", "SNOWFLAKE_INTELLIGENCE")
agent_schema = os.environ.get("CORTEX_AGENT_SCHEMA", "PUBLIC")
test_agent_name = os.environ.get("CORTEX_AGENT_TEST_NAME", "cortex_agent_sdk_smoke_test_py")
created_agent = False


def t_agent_list():
    try:
        agents = client.agent.list(database=agent_db, schema=agent_schema, show_limit=10)
        print(f"  got {len(agents)} data agent(s)")
    except CortexAgentAPIError as e:
        if e.status in (401, 403, 404):
            print(f"  SKIP: HTTP {e.status} — set CORTEX_AGENT_DB/SCHEMA to a schema you own")
            return
        raise


def t_agent_create():
    global created_agent
    try:
        client.agent.create(
            database=agent_db,
            schema=agent_schema,
            body={"name": test_agent_name, "comment": "smoke test — safe to delete"},
            create_mode="ifNotExists",
        )
        created_agent = True
        print(f"  created {agent_db}.{agent_schema}.{test_agent_name}")
    except CortexAgentAPIError as e:
        if e.status in (401, 403, 404):
            print(f"  SKIP: HTTP {e.status} — need CREATE AGENT on {agent_db}.{agent_schema}")
            return
        raise


def t_agent_describe():
    detail = client.agent.describe(database=agent_db, schema=agent_schema, name=test_agent_name)
    print(
        f"  name={detail.get('name') or '-'} owner={detail.get('owner') or '-'} "
        f"db={detail.get('database_name') or '-'}"
    )


def t_agent_update():
    client.agent.update(
        database=agent_db,
        schema=agent_schema,
        name=test_agent_name,
        body={"comment": "smoke test — updated"},
    )
    print("  updated")


def t_agent_delete():
    client.agent.delete(database=agent_db, schema=agent_schema, name=test_agent_name, if_exists=True)
    print(f"  deleted {agent_db}.{agent_schema}.{test_agent_name}")


def t_feedback_shape():
    try:
        client.feedback.send(
            database="NONEXISTENT_DB",
            schema="PUBLIC",
            name="NONEXISTENT_AGENT",
            request_id="test-run",
            positive=True,
            feedback_message="smoke-test",
        )
        raise RuntimeError("feedback unexpectedly succeeded")
    except CortexAgentAPIError as e:
        print(f"  got expected error HTTP {e.status} — SDK request/error handling works")


def t_delete():
    client.threads.delete(thread_id)
    print(f"  deleted {thread_id}")


step("threads.list (initial)", t_list)
step("threads.create → returns ThreadMetadata (spec bug: spec says 'string')", t_create)
step("agent.run streaming — plumbing (auth + SSE + iterator)", t_stream)
step("threads.describe", t_describe)
step("threads.update rename", t_rename)
step("threads.search (fuzzy)", t_search)
step(f"agent.list {agent_db}.{agent_schema}", t_agent_list)
step(f"agent.create {test_agent_name} (ifNotExists)", t_agent_create)
if created_agent:
    step("agent.describe", t_agent_describe)
    step("agent.update (comment)", t_agent_update)
    step("agent.delete cleanup (ifExists)", t_agent_delete)
step("feedback.send — expect domain error for nonexistent agent (SDK shape only)", t_feedback_shape)
step("threads.delete cleanup", t_delete)

print(f"\n=== summary: {pass_count} passed, {fail_count} failed ===")
sys.exit(0 if fail_count == 0 else 1)
