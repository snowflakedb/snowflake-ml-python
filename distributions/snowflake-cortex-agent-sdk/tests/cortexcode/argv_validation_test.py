"""G-051: SDK argv option validation.

Core predicate: an option value beginning with ``-`` must NOT reach the CLI
argv as a free token that the parser would consume as a sibling flag (e.g.
``--dangerously-allow-all-tool-calls``).
"""

from __future__ import annotations

from absl.testing import absltest, parameterized
from cortex_agent_test_support import CortexAgentTestCase

from snowflake.cortex.agents.cortexcode._errors import CortexCodeSDKError
from snowflake.cortex.agents.cortexcode._internal.transport.subprocess_cli import (
    SubprocessCLITransport,
)
from snowflake.cortex.agents.cortexcode.types import CortexCodeAgentOptions


def _build(opts: CortexCodeAgentOptions) -> list[str]:
    transport = SubprocessCLITransport(options=opts)
    return transport._build_command()


def _opts(**overrides: object) -> CortexCodeAgentOptions:
    return CortexCodeAgentOptions(cli_path="/tmp/cortex", **overrides)  # type: ignore[arg-type]


class ArgvValidationTest(CortexAgentTestCase):
    def test_rejects_allowed_tools_entry_that_looks_like_flag(self) -> None:
        """The headline payload from the report."""
        with self.assertRaises(CortexCodeSDKError) as exc:
            _build(_opts(allowed_tools=["bash", "--dangerously-allow-all-tool-calls"]))
        self.assertEqual(getattr(exc.exception, "option_name", None), "allowed_tools")

    def test_leading_dash_allowed_tool_never_reaches_argv(self) -> None:
        """A leading-dash allowed-tools value never becomes a free CLI token."""
        try:
            argv = _build(_opts(allowed_tools=["bash", "--bypass"]))
        except Exception:
            return
        self.assertNotIn("--bypass", argv, "leading-dash allowed_tools value reached argv as a free token")

    @parameterized.parameters(  # type: ignore[misc]
        ("disallowed_tools", {"disallowed_tools": ["--bypass"]}),
        ("model", {"model": "--bypass"}),
        ("connection", {"connection": "--bypass"}),
        ("profile", {"profile": "--bypass"}),
        ("resume", {"resume": "--bypass"}),
        ("session_id", {"session_id": "--bypass"}),
        ("resume_session_at", {"resume_session_at": "--bypass"}),
        ("add_dirs", {"add_dirs": ["--bypass"]}),
        ("cwd", {"cwd": "--bypass"}),
    )
    def test_rejects_leading_dash_per_option(self, name: str, overrides: dict[str, object]) -> None:
        with self.assertRaises(CortexCodeSDKError) as exc:
            _build(_opts(**overrides))
        self.assertEqual(getattr(exc.exception, "option_name", None), name)

    def test_does_not_reject_benign_values(self) -> None:
        argv = _build(
            _opts(
                model="claude-sonnet-4-6",
                connection="myconn",
                allowed_tools=["bash", "read", "Bash(echo *)"],
                add_dirs=["/tmp/a", "./rel"],
            )
        )
        self.assertNotIn("--dangerously-allow-all-tool-calls", argv)
        self.assertEqual(argv.count("--allowed-tools"), 3)


if __name__ == "__main__":
    absltest.main()
