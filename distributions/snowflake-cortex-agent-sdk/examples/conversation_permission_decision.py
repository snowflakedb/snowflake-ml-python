"""Continue a coding conversation after a tool-permission prompt.

Usage:
    SNOWFLAKE_ACCOUNT=... SNOWFLAKE_PAT=... python examples/conversation_permission_decision.py

For regional, PrivateLink, pre-production, or proxy endpoints, set
SNOWFLAKE_BASE_URL instead of SNOWFLAKE_ACCOUNT.
"""

from __future__ import annotations

import os

from snowflake.cortex.agents import CortexAgentClient, PermissionRequest

client = CortexAgentClient(
    base_url=os.getenv("SNOWFLAKE_BASE_URL"),
    account=None if os.getenv("SNOWFLAKE_BASE_URL") else os.environ["SNOWFLAKE_ACCOUNT"],
    auth=os.environ["SNOWFLAKE_PAT"],
)

prompt = (
    "Run this exact bash command and report the stdout: "
    "rm -rf /tmp/cortex-agent-sdk-conversation-permission-example-does-not-exist "
    "&& echo conversation-permission-example-ok"
)

try:
    conversation = client.conversations.create(
        origin_application="cortex_agent_sdk",
        agent={
            "type": "coding",
            "spec": {
                "permission_policy": "always_ask",
                "models": {"orchestration": "claude-sonnet-4-5"},
            },
        },
    )
    pending_turn = conversation.send(prompt)

    permission_requests = pending_turn.permission_requests()

    def selected_decision_for(permission: PermissionRequest) -> str:
        return "Allow this command" if "Allow this command" in permission.options else "Deny"

    if permission_requests:
        for permission in permission_requests:
            print("permission request")
            print(f"  tool: {permission.tool_name}")
            print(f"  options: {list(permission.options)}")
            print(f"  selected decision: {selected_decision_for(permission)}")

        # The helper waits for the paused turn, tracks its parent message, and
        # sends all structured permission decisions in one follow-up.
        continued_turn = conversation.send_permission_decisions(
            [(permission, selected_decision_for(permission)) for permission in permission_requests]
        )
        response = continued_turn.result()
    else:
        response = pending_turn.result()
    print(f"  continued text: {response.text.strip()}")
finally:
    client.close()
