"""Validate structured input and run one legitimate turn through the local CLI."""

import asyncio
import os
import tempfile
import uuid
from pathlib import Path

from snowflake.cortex.agents.cortexcode import (
    AssistantMessage,
    CortexCodeAgentOptions,
    CortexCodeSDKClient,
    ResultMessage,
    TextBlock,
    ToolUseBlock,
)


async def items(value):
    yield value


async def main():
    profile = os.getenv("CORTEX_EXAMPLE_CONNECTION", "snowpilot_test")
    with tempfile.TemporaryDirectory(prefix="sdk-parity-python-") as workdir:
        options = CortexCodeAgentOptions(
            connection=profile,
            mode="cli",
            cwd=Path(workdir),
            cli_path=os.getenv("CORTEX_CODE_CLI_PATH"),
            env={"CORTEX_HOME": str(Path(workdir) / "profile")},
            setting_sources=[],
            extra_args={"no-auto-update": None, "no-mcp": None},
        )
        async with CortexCodeSDKClient(options) as client:
            print(f"backend=live account_profile={profile} language=python")
            valid = {
                "type": "user",
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                f"E2E_CASE=public-agent-sdk-python-input-{uuid.uuid4()}. "
                                "Reply with exactly: SDK_PARITY_INPUT_OK"
                            ),
                        }
                    ],
                },
                "uuid": "caller-id",
                "session_id": "caller-session",
                "parent_tool_use_id": "caller-parent",
                "isSynthetic": True,
                "tool_use_result": {"ignored": True},
            }
            for invalid in (
                {**valid, "extra": "diagnostic"},
                {
                    "type": "user",
                    "message": {"role": "user", "content": [{"type": "text", "text": 123}]},
                },
            ):
                try:
                    await client.query(items(invalid))
                except TypeError:
                    pass
                else:
                    raise AssertionError("Malformed user input was accepted")
            print("input.unknown=rejected malformed=rejected PASS")
            assert isinstance(await client.list_agents(), list)
            assert await client.get_server_info() is not None
            print("control.list_agents=ok server_info=ok PASS")
            await client.query(items(valid))
            messages = [message async for message in client.receive_response()]
            result = next(message for message in messages if isinstance(message, ResultMessage))
            assert result.subtype == "success" and not result.is_error
            blocks = [
                block for message in messages if isinstance(message, AssistantMessage) for block in message.content
            ]
            assert not any(isinstance(block, ToolUseBlock) for block in blocks)
            text = "".join(block.text for block in blocks if isinstance(block, TextBlock))
            assert text.strip() == "SDK_PARITY_INPUT_OK"
            print(f"input.result=success text={text.strip()} tools=0 PASS")
            print("parity-input PASS")


if __name__ == "__main__":
    asyncio.run(main())
