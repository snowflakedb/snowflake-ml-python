"""Tests for SubprocessCLITransport."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from absl.testing import absltest
from cortex_agent_test_support import CortexAgentTestCase

from snowflake.cortex.agents import __version__
from snowflake.cortex.agents.cortexcode._errors import CLINotFoundError
from snowflake.cortex.agents.cortexcode._internal.transport import (
    subprocess_cli as subprocess_cli_module,
)
from snowflake.cortex.agents.cortexcode._internal.transport.subprocess_cli import (
    SubprocessCLITransport,
)
from snowflake.cortex.agents.cortexcode.types import CortexCodeAgentOptions


def _make_mock_process(stdout_lines: list[str] | None = None) -> MagicMock:
    """Create a mock asyncio.subprocess.Process."""
    proc = MagicMock()
    proc.pid = 42
    proc.returncode = None  # Process is still running
    proc.stdin = MagicMock()
    proc.stdin.write = MagicMock()
    proc.stdin.drain = AsyncMock()
    proc.stdin.close = MagicMock()

    stdout_data = [line.encode() + b"\n" for line in (stdout_lines or [])]
    stdout_data.append(b"")
    proc.stdout = MagicMock()
    # read() side_effect: first call is consumed by version check (returns b""),
    # subsequent calls return the actual message data.
    proc.stdout.read = AsyncMock(side_effect=[b""] + stdout_data)

    proc.stderr = MagicMock()
    proc.stderr.readline = AsyncMock(return_value=b"")

    proc.wait = AsyncMock(return_value=0)
    proc.send_signal = MagicMock()
    return proc


def _make_options(**overrides: Any) -> CortexCodeAgentOptions:
    return CortexCodeAgentOptions(cli_path="/tmp/cortex", **overrides)


class TestBuildCommand(CortexAgentTestCase):
    """Test CLI command building from options."""

    def _get_args(self, options: CortexCodeAgentOptions) -> list[str]:
        if options.cli_path is None:
            options = replace(options, cli_path="/tmp/cortex")
        transport = SubprocessCLITransport(options=options)
        return transport._build_command()

    def test_default_args(self) -> None:
        args = self._get_args(CortexCodeAgentOptions())
        self.assertIn("--output-format", args)
        self.assertIn("stream-json", args)
        self.assertIn("--input-format", args)
        self.assertNotIn("--dangerously-allow-all-tool-calls", args)
        self.assertNotIn("--permission-prompt-tool", args)

    def test_model(self) -> None:
        args = self._get_args(CortexCodeAgentOptions(model="claude-sonnet-4-6"))
        self.assertIn("--model", args)
        self.assertIn("claude-sonnet-4-6", args)

    def test_connection(self) -> None:
        args = self._get_args(CortexCodeAgentOptions(connection="my-conn"))
        self.assertIn("--connection", args)
        self.assertIn("my-conn", args)

    def test_profile(self) -> None:
        args = self._get_args(CortexCodeAgentOptions(profile="my-profile"))
        self.assertIn("--profile", args)
        self.assertIn("my-profile", args)

    def test_session_id(self) -> None:
        args = self._get_args(CortexCodeAgentOptions(session_id="abc-123"))
        self.assertIn("--session-id", args)
        self.assertIn("abc-123", args)

    def test_resume(self) -> None:
        args = self._get_args(CortexCodeAgentOptions(resume="sess-123"))
        self.assertIn("--resume", args)
        self.assertIn("sess-123", args)

    def test_permission_mode(self) -> None:
        # TODO: --permission-mode not yet supported in coco CLI
        args = self._get_args(CortexCodeAgentOptions(permission_mode="autoAcceptPlans"))
        self.assertNotIn("--permission-mode", args)
        self.assertIn("--auto-accept-plans", args)

    def test_bypass_permissions_requires_safety_flag(self) -> None:
        with self.assertRaisesRegex(ValueError, "Must set allow_dangerously_skip_permissions=True"):
            self._get_args(CortexCodeAgentOptions(permission_mode="bypassPermissions"))

    def test_bypass_permissions_appends_flag(self) -> None:
        args = self._get_args(
            CortexCodeAgentOptions(
                permission_mode="bypassPermissions",
                allow_dangerously_skip_permissions=True,
            )
        )
        self.assertIn("--dangerously-allow-all-tool-calls", args)

    def test_safety_flag_alone_does_not_bypass(self) -> None:
        args = self._get_args(CortexCodeAgentOptions(allow_dangerously_skip_permissions=True))
        self.assertNotIn("--dangerously-allow-all-tool-calls", args)

    def test_permission_prompt_tool_name(self) -> None:
        args = self._get_args(CortexCodeAgentOptions(permission_prompt_tool_name="stdio"))
        self.assertNotIn("--dangerously-allow-all-tool-calls", args)
        self.assertIn("--permission-prompt-tool", args)
        idx = args.index("--permission-prompt-tool")
        self.assertEqual(args[idx + 1], "stdio")

    def test_allowed_tools(self) -> None:
        args = self._get_args(CortexCodeAgentOptions(allowed_tools=["Bash", "Read"]))
        # coco uses --allowed-tools (array) not --allowedTools (comma-sep)
        self.assertIn("--allowed-tools", args)
        tool_values = [args[i + 1] for i, a in enumerate(args) if a == "--allowed-tools"]
        self.assertIn("Bash", tool_values)
        self.assertIn("Read", tool_values)

    def test_disallowed_tools(self) -> None:
        args = self._get_args(CortexCodeAgentOptions(disallowed_tools=["Write"]))
        # coco uses --disallowed-tools (array) not --disallowedTools (comma-sep)
        self.assertIn("--disallowed-tools", args)
        idx = args.index("--disallowed-tools")
        self.assertEqual(args[idx + 1], "Write")

    def test_max_turns(self) -> None:
        args = self._get_args(CortexCodeAgentOptions(max_turns=5))
        self.assertIn("--max-turns", args)
        idx = args.index("--max-turns")
        self.assertEqual(args[idx + 1], "5")

    def test_include_partial_messages(self) -> None:
        args = self._get_args(CortexCodeAgentOptions(include_partial_messages=True))
        self.assertIn("--include-partial-messages", args)

    def test_no_mcp(self) -> None:
        args = self._get_args(CortexCodeAgentOptions(no_mcp=True))
        self.assertIn("--no-mcp", args)

    def test_only_explicit_plugins(self) -> None:
        args = self._get_args(CortexCodeAgentOptions(only_explicit_plugins=True))
        self.assertIn("--only-explicit-plugins", args)

    def test_only_explicit_skills(self) -> None:
        args = self._get_args(CortexCodeAgentOptions(only_explicit_skills=True))
        self.assertIn("--only-explicit-skills", args)

    def test_only_explicit_plugins_and_skills_not_set(self) -> None:
        args = self._get_args(CortexCodeAgentOptions())
        self.assertNotIn("--only-explicit-plugins", args)
        self.assertNotIn("--only-explicit-skills", args)

    def test_output_format_json_schema(self) -> None:
        schema = {"type": "object", "properties": {"answer": {"type": "number"}}}
        args = self._get_args(CortexCodeAgentOptions(output_format={"type": "json_schema", "schema": schema}))
        self.assertIn("--json-schema", args)
        idx = args.index("--json-schema")
        self.assertEqual(json.loads(args[idx + 1]), schema)

    def test_output_format_json_schema_not_set(self) -> None:
        args = self._get_args(CortexCodeAgentOptions())
        self.assertNotIn("--json-schema", args)

    def test_extra_args_flag(self) -> None:
        args = self._get_args(CortexCodeAgentOptions(extra_args={"debug-to-stderr": None}))
        self.assertIn("--debug-to-stderr", args)

    def test_extra_args_value(self) -> None:
        args = self._get_args(CortexCodeAgentOptions(extra_args={"timeout": "30"}))
        self.assertIn("--timeout", args)
        self.assertIn("30", args)

    def test_workdir(self) -> None:
        # Current SDKs pass cwd through the CLI as --workdir.
        args = self._get_args(CortexCodeAgentOptions(cwd="/my/project"))
        self.assertIn("--workdir", args)
        idx = args.index("--workdir")
        self.assertEqual(args[idx + 1], "/my/project")
        # Pin cli_path so the test doesn't depend on the cortex CLI being
        # installed on the runner — this test just verifies cwd plumbing,
        # not CLI resolution (which has its own TestCliResolution suite).
        transport = SubprocessCLITransport(options=CortexCodeAgentOptions(cwd="/my/project", cli_path="/tmp/cortex"))
        self.assertEqual(transport._options.cwd, "/my/project")

    def test_all_options_combined(self) -> None:
        args = self._get_args(
            CortexCodeAgentOptions(
                cwd="/work",
                model="claude-sonnet-4-6",
                connection="test-conn",
                resume="sess-123",
                no_mcp=True,
                allowed_tools=["Bash"],
            )
        )
        self.assertIn("--model", args)
        self.assertIn("--connection", args)
        self.assertIn("--resume", args)
        self.assertIn("--no-mcp", args)
        self.assertIn("--allowed-tools", args)


class TestCliResolution(CortexAgentTestCase):
    def test_prefers_cortex_code_cli_path_env(self) -> None:
        with patch.dict("os.environ", {"CORTEX_CODE_CLI_PATH": "/tmp/dev-cortex"}, clear=False):
            with (
                patch("pathlib.Path.exists", return_value=True),
                patch("pathlib.Path.is_file", return_value=True),
            ):
                transport = SubprocessCLITransport(options=CortexCodeAgentOptions())
        self.assertEqual(transport._cli_path, "/tmp/dev-cortex")

    def test_invalid_cortex_code_cli_path_env_raises(self) -> None:
        with patch.dict(
            "os.environ",
            {"CORTEX_CODE_CLI_PATH": "/tmp/missing-cortex"},
            clear=False,
        ):
            with (
                patch("pathlib.Path.exists", return_value=False),
                patch("pathlib.Path.is_file", return_value=False),
            ):
                with self.assertRaisesRegex(
                    CLINotFoundError,
                    "CORTEX_CODE_CLI_PATH points to a missing Cortex Code executable",
                ):
                    SubprocessCLITransport(options=CortexCodeAgentOptions())


class TestTransportLifecycle(CortexAgentTestCase):
    """Test transport connect/close/write."""

    def setUp(self) -> None:
        super().setUp()
        self.mock_proc = _make_mock_process()

    def test_connect_starts_process(self) -> None:
        import anyio

        transport = SubprocessCLITransport(options=_make_options(cwd="/tmp"))
        with patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=self.mock_proc)):
            anyio.run(transport.connect)
            self.assertTrue(transport.is_ready())

    def test_close_ends_process(self) -> None:
        import anyio

        transport = SubprocessCLITransport(options=_make_options(cwd="/tmp"))
        with patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=self.mock_proc)):

            async def _test() -> None:
                await transport.connect()
                await transport.close()

            anyio.run(_test)
            self.assertFalse(transport.is_ready())
            self.mock_proc.stdin.close.assert_called_once()

    def test_write_sends_to_stdin(self) -> None:
        import anyio

        transport = SubprocessCLITransport(options=_make_options(cwd="/tmp"))
        with patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=self.mock_proc)):

            async def _test() -> None:
                await transport.connect()
                await transport.write("hello\n")

            anyio.run(_test)
            self.mock_proc.stdin.write.assert_called_once_with(b"hello\n")

    def test_read_messages_yields_json(self) -> None:
        import anyio

        assistant_json = json.dumps(
            {
                "type": "assistant",
                "message": {"content": [{"type": "text", "text": "Hi"}], "model": "test"},
            }
        )
        mock_proc = _make_mock_process(stdout_lines=[assistant_json])
        transport = SubprocessCLITransport(options=_make_options(cwd="/tmp"))

        async def _test() -> list[dict[str, Any]]:
            with patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=mock_proc)):
                await transport.connect()
                messages = []
                async for msg in transport.read_messages():
                    messages.append(msg)
                return messages

        messages = anyio.run(_test)
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["type"], "assistant")

    def test_read_messages_preserves_utf8_and_spaces_across_chunks(self) -> None:
        import anyio

        expected = {"type": "assistant", "text": "hello café world"}
        encoded = (json.dumps(expected, ensure_ascii=False) + "\n").encode()
        space_boundary = encoded.index(b"hello ") + len(b"hello ")
        multibyte_boundary = encoded.index("é".encode()) + 1

        mock_proc = _make_mock_process()
        mock_proc.stdout.read = AsyncMock(
            side_effect=[
                encoded[:space_boundary],
                encoded[space_boundary:multibyte_boundary],
                encoded[multibyte_boundary:],
                b"",
            ]
        )
        transport = SubprocessCLITransport(options=_make_options(cwd="/tmp"))
        transport._process = mock_proc

        async def _test() -> list[dict[str, Any]]:
            return [message async for message in transport.read_messages()]

        self.assertEqual(anyio.run(_test), [expected])

    def test_old_cli_version_is_rejected(self) -> None:
        import anyio

        version_proc = _make_mock_process()
        version_proc.stdout.read = AsyncMock(return_value=b"1.0.34\n")
        transport = SubprocessCLITransport(options=_make_options(cwd="/tmp"))

        async def _test() -> None:
            with patch(
                "asyncio.create_subprocess_exec",
                new=AsyncMock(return_value=version_proc),
            ):
                await transport._check_coco_version()

        with self.assertRaisesRegex(CLINotFoundError, "too old"):
            anyio.run(_test)


class TestProcessCleanup(CortexAgentTestCase):
    """Test that child process is cleaned up when parent exits unexpectedly."""

    def test_atexit_registered_on_connect(self) -> None:
        import anyio

        mock_proc = _make_mock_process()
        transport = SubprocessCLITransport(options=_make_options(cwd="/tmp"))
        with patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=mock_proc)):
            anyio.run(transport.connect)
            self.assertIs(transport._atexit_registered, True)

    def test_atexit_unregistered_on_close(self) -> None:
        import anyio

        mock_proc = _make_mock_process()
        transport = SubprocessCLITransport(options=_make_options(cwd="/tmp"))
        with patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=mock_proc)):

            async def _test() -> None:
                await transport.connect()
                self.assertIs(transport._atexit_registered, True)
                await transport.close()

            anyio.run(_test)
            self.assertIs(transport._atexit_registered, False)

    def test_cleanup_kills_running_process(self) -> None:
        import anyio

        mock_proc = _make_mock_process()
        mock_proc.returncode = None  # still running
        transport = SubprocessCLITransport(options=_make_options(cwd="/tmp"))
        with patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=mock_proc)):
            anyio.run(transport.connect)
            # Simulate what atexit would call
            transport._cleanup_process()
            mock_proc.kill.assert_called_once()

    def test_cleanup_skips_exited_process(self) -> None:
        import anyio

        mock_proc = _make_mock_process()
        transport = SubprocessCLITransport(options=_make_options(cwd="/tmp"))
        with patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=mock_proc)):
            anyio.run(transport.connect)
            # Simulate process already exited
            mock_proc.returncode = 0
            transport._cleanup_process()
            mock_proc.kill.assert_not_called()

    def test_cleanup_after_close_is_noop(self) -> None:
        import anyio

        mock_proc = _make_mock_process()
        transport = SubprocessCLITransport(options=_make_options(cwd="/tmp"))
        with patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=mock_proc)):

            async def _test() -> None:
                await transport.connect()
                await transport.close()

            anyio.run(_test)
            # After close, process reference is None — cleanup should be safe
            transport._cleanup_process()
            # No assertion needed — just verifying it doesn't raise

    def test_connect_from_worker_thread_does_not_raise(self) -> None:
        """Calling connect() from a non-main thread must not raise.

        signal.signal() only works in the main thread of the main interpreter.
        When the SDK is embedded in frameworks that run user code on a worker
        thread (e.g. Prefect, some Celery executors, Jupyter backgrounds), the
        SIGTERM handler registration would previously raise
        ``ValueError: signal only works in main thread of the main interpreter``.
        The transport must silently skip signal registration off the main
        thread and still register the atexit cleanup.
        """
        import threading

        import anyio

        errors: list[BaseException] = []
        connected = threading.Event()

        def _runner() -> None:
            mock_proc = _make_mock_process()
            transport = SubprocessCLITransport(options=_make_options(cwd="/tmp"))
            try:
                with patch(
                    "asyncio.create_subprocess_exec",
                    new=AsyncMock(return_value=mock_proc),
                ):
                    anyio.run(transport.connect)
                    # atexit cleanup should still be registered even though
                    # signal.signal() was skipped.
                    self.assertIs(transport._atexit_registered, True)
                    connected.set()
            except BaseException as exc:  # noqa: BLE001 - test capture
                errors.append(exc)

        worker = threading.Thread(target=_runner)
        worker.start()
        worker.join(timeout=10)

        self.assertFalse(worker.is_alive(), "worker thread hung")
        self.assertEqual(errors, [], f"connect() raised on worker thread: {errors!r}")
        self.assertTrue(connected.is_set())

    def test_register_cleanup_skips_signal_off_main_thread(self) -> None:
        """_register_cleanup should not call signal.signal() off the main thread."""
        import threading

        import anyio

        signal_calls: list[tuple[str, int]] = []
        real_signal_signal = __import__(
            "snowflake.cortex.agents.cortexcode._internal.transport.subprocess_cli",
            fromlist=["signal"],
        ).signal.signal

        def _tracking_signal(sig: int, handler: object) -> object:
            signal_calls.append((threading.current_thread().name, sig))
            return real_signal_signal(sig, handler)

        errors: list[BaseException] = []

        def _runner() -> None:
            mock_proc = _make_mock_process()
            transport = SubprocessCLITransport(options=_make_options(cwd="/tmp"))
            try:
                with (
                    patch(
                        "asyncio.create_subprocess_exec",
                        new=AsyncMock(return_value=mock_proc),
                    ),
                    patch(
                        "snowflake.cortex.agents.cortexcode._internal.transport.subprocess_cli." "signal.signal",
                        side_effect=_tracking_signal,
                    ),
                ):
                    anyio.run(transport.connect)
            except BaseException as exc:  # noqa: BLE001 - test capture
                errors.append(exc)

        worker = threading.Thread(target=_runner, name="sdk-worker")
        worker.start()
        worker.join(timeout=10)

        self.assertEqual(errors, [], f"connect() raised: {errors!r}")
        self.assertTrue(
            all(name == "MainThread" for name, _ in signal_calls),
            f"signal.signal() was called off the main thread: {signal_calls!r}",
        )


class TestSubprocessEnv(CortexAgentTestCase):
    """Test that the SDK injects its entrypoint marker into the subprocess
    environment for telemetry split (SDK vs direct CLI use)."""

    def _connect_and_capture_env(self, *, user_env: dict[str, str] | None = None) -> dict[str, str]:
        import anyio

        mock_proc = _make_mock_process()
        captured: dict[str, str] = {}

        async def fake_exec(*_args: object, **kwargs: object) -> MagicMock:
            env = kwargs.get("env") or {}
            self.assertIsInstance(env, dict)
            assert isinstance(env, dict)
            captured.update(env)
            return mock_proc

        options = _make_options(cwd="/tmp", env=user_env or {})
        transport = SubprocessCLITransport(options=options)
        with patch("asyncio.create_subprocess_exec", new=fake_exec):
            anyio.run(transport.connect)
        return captured

    def test_sets_entrypoint_env_var(self) -> None:
        env = self._connect_and_capture_env()
        self.assertEqual(env.get("CORTEX_CODE_ENTRYPOINT"), "sdk-python")

    def test_embedding_sdk_metadata_is_injected(self) -> None:
        options = _make_options(cwd="/tmp")
        env = SubprocessCLITransport(options=options)._build_env()
        self.assertEqual(env["CORTEX_CODE_EMBEDDING_SDK_LANG"], "python")
        self.assertEqual(env["CORTEX_CODE_EMBEDDING_SDK_VERSION"], __version__)

    def test_partner_application_is_injected(self) -> None:
        options = _make_options(cwd="/tmp")
        options.partner_application = "PartnerName_ToolName"
        env = SubprocessCLITransport(options=options)._build_env()
        self.assertEqual(env["CORTEX_CODE_PARTNER_APPLICATION"], "PartnerName_ToolName")

    def test_sdk_entrypoint_overrides_user_env(self) -> None:
        # The SDK identity marker is applied last so a user's env cannot spoof
        # it and cause SDK traffic to masquerade as direct CLI use.
        env = self._connect_and_capture_env(user_env={"CORTEX_CODE_ENTRYPOINT": "spoofed"})
        self.assertEqual(env.get("CORTEX_CODE_ENTRYPOINT"), "sdk-python")

    def test_close_kills_process_when_terminate_hangs(self) -> None:
        import anyio

        mock_proc = _make_mock_process()

        async def _wait_side_effect() -> int:
            await asyncio.sleep(1)
            return 0

        mock_proc.wait = AsyncMock(side_effect=_wait_side_effect)
        transport = SubprocessCLITransport(options=_make_options(cwd="/tmp"))
        with (
            patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=mock_proc)),
            patch.object(
                subprocess_cli_module,
                "_CLOSE_WAIT_TIMEOUT_SECONDS",
                0.01,
            ),
        ):

            async def _test() -> None:
                await transport.connect()
                await transport.close()

            anyio.run(_test)

        self.assertGreaterEqual(mock_proc.terminate.call_count, 1)
        mock_proc.kill.assert_called_once()


if __name__ == "__main__":
    absltest.main()
