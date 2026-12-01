"""Live fixture-free REST parity checks using a configured Snowflake profile."""

import os
import uuid

import snowflake.connector
from snowflake.connector.config_manager import CONFIG_MANAGER
from snowflake.cortex.agents import (
    CortexAgentClient,
    PatAuth,
    SnowflakeSessionTokenAuth,
)
from snowflake.cortex.agents.api import CortexAgentClient as ApiClient


def main():
    profile = os.getenv("CORTEX_EXAMPLE_CONNECTION", "snowpilot_test")
    configuration = CONFIG_MANAGER["connections"][profile]
    host = configuration.get("host")
    overrides = {"host": host.replace("_", "-")} if isinstance(host, str) else {}
    auth_mode = os.getenv("CORTEX_EXAMPLE_AUTH", "session")
    assert auth_mode in ("session", "pat"), "Unknown example auth mode"
    connection = snowflake.connector.connect(connection_name=profile, **overrides) if auth_mode == "session" else None
    try:

        def token():
            assert connection is not None
            assert connection.rest is not None and isinstance(connection.rest.token, str)
            return connection.rest.token

        if auth_mode == "session":
            assert connection is not None
            config = dict(
                base_url=f"https://{connection.host.replace('_', '-')}",
                auth=SnowflakeSessionTokenAuth(token),
            )
        else:
            assert isinstance(configuration.get("password"), str), "Profile has no configured PAT"
            config = dict(account=configuration["account"], auth=PatAuth(configuration["password"]))
            if isinstance(host, str):
                config["base_url"] = f"https://{host.replace('_', '-')}"
        print(f"backend=live account_profile={profile} language=python auth={auth_mode}")

        def body(case, expected):
            return {
                "models": {"orchestration": "auto"},
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    f"E2E_CASE=public-agent-sdk-python-{case}-{uuid.uuid4()}. "
                                    f"Reply with exactly: {expected}"
                                ),
                            }
                        ],
                    }
                ],
            }

        def check(events, text, expected):
            assert text.strip() == expected
            assert any(event["event"] == "response.text.delta" for event in events)
            assert any(event["event"] == "response" for event in events)
            assert not any(event["event"] in ("error", "response.tool_use") for event in events)

        with ApiClient(**config) as client:
            raw = list(client.agent.run(body("stream", "SDK_PARITY_STREAM_OK")))
            text = "".join(event.get("text", "") for event in raw if event["event"] == "response.text.delta")
            check(raw, text, "SDK_PARITY_STREAM_OK")
            print(f"stream.events={len(raw)} terminal=response text={text.strip()} PASS")
            bounded = client.agent.stream(body("replay", "SDK_PARITY_REPLAY_OK"), options={"max_replay_events": 2})
            live = list(bounded)
            final = bounded.final_text()
            check(live, final, "SDK_PARITY_REPLAY_OK")
            assert len(live) > 2, "Live run did not exercise eviction"
            assert bounded.events == live[-2:]
            bounded.clear_replay()
            assert bounded.events == []
            assert bounded.final_text() == final
            print(f"replay.live={len(live)} retained=2 clear=0 text={final.strip()} PASS")
        with CortexAgentClient(**config) as client:
            conversation = client.conversations.create(
                origin_application="cortex_agent_sdk",
                agent={"type": "inline", "spec": {"models": {"orchestration": "auto"}}},
            )
            try:
                turn = conversation.send(
                    f"E2E_CASE=public-agent-sdk-python-auth-{uuid.uuid4()}. "
                    "Reply with exactly: authentication succeeded"
                )
                result = turn.result()
                assert conversation.id and turn.id
                assert result.text.strip() == "authentication succeeded"
                print(f"auth.conversation={conversation.id} run={turn.id} response={result.text!r} PASS")
            finally:
                conversation.delete()
        print("parity-smoke PASS")
    finally:
        if connection is not None:
            connection.close()


if __name__ == "__main__":
    main()
