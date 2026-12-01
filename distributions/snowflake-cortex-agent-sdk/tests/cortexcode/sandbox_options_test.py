"""Unit tests for the snowflake_sandbox option."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

from absl.testing import absltest
from cortex_agent_test_support import CortexAgentTestCase

from snowflake.cortex.agents.cortexcode import (
    CortexCodeAgentOptions,
    SnowflakeSandboxOptions,
)
from snowflake.cortex.agents.cortexcode._internal.transport.subprocess_cli import (
    SubprocessCLITransport,
)


def _transport(**option_kwargs: Any) -> SubprocessCLITransport:
    options = CortexCodeAgentOptions(cli_path="/tmp/cortex", **option_kwargs)
    return SubprocessCLITransport(options=options)


class TestSandboxOption(CortexAgentTestCase):
    def test_enabled_adds_flag_and_env(self) -> None:
        transport = _transport(
            snowflake_sandbox=SnowflakeSandboxOptions(enabled=True),
        )
        args = transport._build_command()
        self.assertIn("--snowflake-sandbox", args)

        env = transport._build_env()
        self.assertEqual(env.get("ENABLE_COCO_CNG_SANDBOX"), "1")

    def test_disabled_no_flag_no_env(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            transport = _transport(
                snowflake_sandbox=SnowflakeSandboxOptions(enabled=False),
            )
            self.assertNotIn("--snowflake-sandbox", transport._build_command())
            self.assertNotIn("ENABLE_COCO_CNG_SANDBOX", transport._build_env())

    def test_omitted_no_flag_no_env(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            transport = _transport()
            self.assertNotIn("--snowflake-sandbox", transport._build_command())
            self.assertNotIn("ENABLE_COCO_CNG_SANDBOX", transport._build_env())

    def test_caller_env_override_wins(self) -> None:
        env = _transport(
            snowflake_sandbox=SnowflakeSandboxOptions(enabled=True),
            env={"ENABLE_COCO_CNG_SANDBOX": "0"},
        )._build_env()
        self.assertEqual(env["ENABLE_COCO_CNG_SANDBOX"], "0")


if __name__ == "__main__":
    absltest.main()
