"""Cortex Code SDK Client."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterable, AsyncIterator
from dataclasses import asdict, replace
from typing import Any

from ._errors import CLIConnectionError
from ._internal.transport import Transport
from ._user_input import canonical_user_message
from .types import (
    BackgroundAgentInfo,
    CortexCodeAgentOptions,
    HookEvent,
    HookMatcher,
    McpSetServersConfig,
    McpSetServersResult,
    McpStatusResponse,
    Message,
    ResultMessage,
    SendAgentMessageResult,
)


class CortexCodeSDKClient:
    """Client for bidirectional, interactive conversations with Cortex Code.

    This client provides full control over the conversation flow with support
    for streaming, interrupts, and dynamic message sending. For simple one-shot
    queries, consider using the query() function instead.

    Usage::

        async with CortexCodeSDKClient(options) as client:
            await client.query("What is 2+2?")
            async for msg in client.receive_response():
                print(msg)
    """

    def __init__(
        self,
        options: CortexCodeAgentOptions | None = None,
        transport: Transport | None = None,
    ) -> None:
        if options is None:
            options = CortexCodeAgentOptions()
        self.options = options
        self._custom_transport = transport
        self._transport: Transport | None = None
        self._query: Any | None = None
        self._abort_task: asyncio.Task[None] | None = None

    @property
    def pid(self) -> int | None:
        """Process ID of the underlying CLI process."""
        if self._transport is not None:
            return self._transport.pid
        return None

    def _convert_hooks_to_internal_format(
        self, hooks: dict[HookEvent, list[HookMatcher]]
    ) -> dict[str, list[dict[str, Any]]]:
        """Convert HookMatcher format to internal Query format."""
        internal_hooks: dict[str, list[dict[str, Any]]] = {}
        for event, matchers in hooks.items():
            internal_hooks[event] = []
            for matcher in matchers:
                internal_matcher: dict[str, Any] = {
                    "matcher": matcher.matcher if hasattr(matcher, "matcher") else None,
                    "hooks": matcher.hooks if hasattr(matcher, "hooks") else [],
                }
                if hasattr(matcher, "timeout") and matcher.timeout is not None:
                    internal_matcher["timeout"] = matcher.timeout
                internal_hooks[event].append(internal_matcher)
        return internal_hooks

    async def connect(self) -> None:
        """Connect to the CLI process.

        Examples::

            client = CortexCodeSDKClient(options)
            await client.connect()
            await client.query("First turn")
            async for message in client.receive_response():
                print(message)

        Raises:
            ValueError: ``can_use_tool`` is set together with ``permission_prompt_tool_name``.
        """
        from ._internal.query import Query
        from ._internal.transport.subprocess_cli import SubprocessCLITransport

        # Validate and configure permission settings
        if self.options.can_use_tool:
            if self.options.permission_prompt_tool_name:
                raise ValueError(
                    "can_use_tool callback cannot be used with permission_prompt_tool_name. "
                    "Please use one or the other."
                )
            options = replace(self.options, permission_prompt_tool_name="stdio")
        else:
            options = self.options

        if self._custom_transport:
            self._transport = self._custom_transport
        else:
            self._transport = SubprocessCLITransport(
                options=options,
            )
        await self._transport.connect()

        # Extract SDK MCP servers from options
        sdk_mcp_servers = {}
        if self.options.mcp_servers and isinstance(self.options.mcp_servers, dict):
            for name, config in self.options.mcp_servers.items():
                if isinstance(config, dict) and config.get("type") == "sdk":
                    sdk_mcp_servers[name] = config["instance"]  # type: ignore[typeddict-item]

        # Calculate initialize timeout from env var if set
        initialize_timeout_ms = int(os.environ.get("CORTEX_CODE_STREAM_CLOSE_TIMEOUT", "60000"))
        initialize_timeout = max(initialize_timeout_ms / 1000.0, 60.0)

        # Convert agents to dict format for initialize request
        agents_dict: dict[str, dict[str, Any]] | None = None
        if self.options.agents:
            agents_dict = {
                name: {k: v for k, v in asdict(agent_def).items() if v is not None}
                for name, agent_def in self.options.agents.items()
            }

        # Resolve system prompt for initialize
        system_prompt_str: str | None = None
        append_system_prompt_str: str | None = None
        if self.options.system_prompt is not None:
            if isinstance(self.options.system_prompt, str):
                system_prompt_str = self.options.system_prompt
            elif isinstance(self.options.system_prompt, dict) and self.options.system_prompt.get("type") == "preset":
                append_val = self.options.system_prompt.get("append")
                if append_val:
                    append_system_prompt_str = append_val

        # Handle direct append_system_prompt option (like TypeScript SDK)
        if self.options.append_system_prompt is not None:
            if append_system_prompt_str:
                # Combine with preset append value
                append_system_prompt_str = append_system_prompt_str + "\n" + self.options.append_system_prompt
            else:
                append_system_prompt_str = self.options.append_system_prompt

        self._query = Query(
            transport=self._transport,
            is_streaming_mode=True,
            can_use_tool=self.options.can_use_tool,
            hooks=self._convert_hooks_to_internal_format(self.options.hooks) if self.options.hooks else None,
            sdk_mcp_servers=sdk_mcp_servers,
            initialize_timeout=initialize_timeout,
            agents=agents_dict,
            system_prompt=system_prompt_str,
            append_system_prompt=append_system_prompt_str,
            setting_sources=list(self.options.setting_sources) if self.options.setting_sources is not None else None,
        )

        await self._query.start()
        # Initialize control protocol (sends hooks, agents, etc.)
        await self._query.initialize()

        # Wire abort_event to send interrupt when set
        if self.options.abort_event is not None:
            self._abort_task = asyncio.create_task(self._watch_abort_event(self.options.abort_event))

    async def query(
        self,
        prompt: str | AsyncIterable[dict[str, Any]],
        session_id: str = "default",
    ) -> None:
        """Send a prompt to the agent.

        Args:
            prompt: Either a string message or an async iterable of message dicts.
            session_id: Session identifier for the conversation.

        Raises:
            CLIConnectionError: The client is not connected; call ``connect()`` first.
        """
        if not self._query or not self._transport:
            raise CLIConnectionError("Not connected. Call connect() first.")

        if isinstance(prompt, str):
            frame = canonical_user_message(prompt)
            frame.update(session_id=session_id, parent_tool_use_id=None)
            await self._transport.write(json.dumps(frame) + "\n")
        else:
            async for message in prompt:
                frame = canonical_user_message(message)
                frame.update(session_id=session_id, parent_tool_use_id=None)
                await self._transport.write(json.dumps(frame) + "\n")

    async def receive_messages(self) -> AsyncIterator[Message]:
        """Receive all messages from the agent."""
        if not self._query:
            raise CLIConnectionError("Not connected. Call connect() first.")

        from ._internal.message_parser import parse_message

        async for data in self._query.receive_messages():
            message = parse_message(data)
            if message is not None:
                yield message

    async def receive_response(self) -> AsyncIterator[Message]:
        """Receive messages until a ResultMessage (inclusive)."""
        async for message in self.receive_messages():
            yield message
            if isinstance(message, ResultMessage):
                return

    async def interrupt(self) -> None:
        """Send interrupt via control protocol."""
        if not self._query:
            raise CLIConnectionError("Not connected. Call connect() first.")
        await self._query.interrupt()

    async def set_model(self, model: str | None = None) -> None:
        """Change the model during conversation."""
        if not self._query:
            raise CLIConnectionError("Not connected. Call connect() first.")
        await self._query.set_model(model)

    async def set_permission_mode(self, mode: str) -> None:
        """Change permission mode during conversation."""
        if not self._query:
            raise CLIConnectionError("Not connected. Call connect() first.")
        await self._query.set_permission_mode(mode)

    async def reconnect_mcp_server(self, server_name: str) -> None:
        """Reconnect a specific MCP server.

        Args:
            server_name: Name of the MCP server to reconnect.

        Raises:
            CLIConnectionError: The client is not connected; call ``connect()`` first.
        """
        if not self._query:
            raise CLIConnectionError("Not connected. Call connect() first.")
        await self._query.reconnect_mcp_server(server_name)

    async def authenticate_mcp_server(self, server_name: str) -> None:
        """Authenticate an OAuth-backed MCP server.

        Args:
            server_name: Name of the MCP server to authenticate.

        Raises:
            CLIConnectionError: The client is not connected; call ``connect()`` first.
        """
        if not self._query:
            raise CLIConnectionError("Not connected. Call connect() first.")
        await self._query.authenticate_mcp_server(server_name)

    async def toggle_mcp_server(self, server_name: str, enabled: bool) -> None:
        """Enable or disable a specific MCP server.

        Args:
            server_name: Name of the MCP server to toggle.
            enabled: True to enable, False to disable.

        Raises:
            CLIConnectionError: The client is not connected; call ``connect()`` first.
        """
        if not self._query:
            raise CLIConnectionError("Not connected. Call connect() first.")
        await self._query.toggle_mcp_server(server_name, enabled)

    async def set_mcp_servers(self, servers: dict[str, McpSetServersConfig]) -> McpSetServersResult:
        """Replace the session-scoped external MCP server configuration.

        Passing an empty dict clears SDK-managed session MCP servers.

        Args:
            servers: Mapping of MCP server name to stdio/http/sse config.

        Returns:
            The result of applying the new server configuration.

        Raises:
            CLIConnectionError: The client is not connected; call ``connect()`` first.
        """
        if not self._query:
            raise CLIConnectionError("Not connected. Call connect() first.")
        result: McpSetServersResult = await self._query.set_mcp_servers(servers)
        return result

    async def load_session(
        self,
        session_id: str,
        *,
        fork: bool = False,
        resume_session_at: str | None = None,
    ) -> str:
        """Switch this running CLI process to a stored session.

        The process keeps its MCP connections, profile, and options; only the
        conversation changes. Needs a CLI that implements ``load_session``;
        older CLIs fail fast. If the CLI rejects the request, discard the process.

        Args:
            session_id: Session to load; its files must be in ``CORTEX_HOME``.
            fork: Continue in a new session id instead of in place.
            resume_session_at: With ``fork``, copy history only up to this message id.

        Returns:
            The session id later messages carry (new when forking).

        Raises:
            CLIConnectionError: The client is not connected; call ``connect()`` first.
        """
        if not self._query:
            raise CLIConnectionError("Not connected. Call connect() first.")
        loaded: str = await self._query.load_session(session_id, fork=fork, resume_session_at=resume_session_at)
        return loaded

    async def stop_task(self, task_id: str) -> None:
        """Stop a running subagent task.

        Args:
            task_id: ID of the task to stop.

        Raises:
            CLIConnectionError: The client is not connected; call ``connect()`` first.
        """
        if not self._query:
            raise CLIConnectionError("Not connected. Call connect() first.")
        await self._query.stop_task(task_id)

    async def send_agent_message(self, agent_id: str, content: str) -> SendAgentMessageResult:
        """Send a message to a background agent this session spawned.

        While the agent is running the message is queued and folded into its
        conversation at the next turn boundary, so it keeps working instead of
        finishing (``status="queued"``). Once the agent has returned, the same
        call re-runs it against its own transcript with this message as the new
        prompt (``status="resumed"``) — the agent keeps its id either way.

        Args:
            agent_id: Agent id reported by the `task` tool (same id
                ``stop_task`` takes); ``list_agents`` enumerates them.
            content: Message to deliver.

        Returns:
            The delivery result, whose ``status`` is ``"queued"`` or ``"resumed"``.

        Raises:
            CLIConnectionError: The client is not connected; call ``connect()`` first.
        """
        if not self._query:
            raise CLIConnectionError("Not connected. Call connect() first.")
        result: SendAgentMessageResult = await self._query.send_agent_message(agent_id, content)
        return result

    async def list_agents(self) -> list[BackgroundAgentInfo]:
        """List the background agents of this session."""
        if not self._query:
            raise CLIConnectionError("Not connected. Call connect() first.")
        agents: list[BackgroundAgentInfo] = await self._query.list_agents()
        return agents

    async def get_mcp_status(self) -> McpStatusResponse:
        """Get current MCP server connection status."""
        if not self._query:
            raise CLIConnectionError("Not connected. Call connect() first.")
        result: McpStatusResponse = await self._query.get_mcp_status()
        return result

    async def get_server_info(self) -> dict[str, Any] | None:
        """Get server initialization info including available commands."""
        if not self._query:
            raise CLIConnectionError("Not connected. Call connect() first.")
        return getattr(self._query, "_initialization_result", None)

    async def _watch_abort_event(self, event: asyncio.Event) -> None:
        """Watch an asyncio.Event and send interrupt when it is set."""
        await event.wait()
        if self._query:
            await self._query.interrupt()

    async def disconnect(self) -> None:
        """Disconnect from the CLI process."""
        if self._abort_task is not None:
            self._abort_task.cancel()
            self._abort_task = None
        if self._query:
            await self._query.close()
            self._query = None
        self._transport = None

    async def __aenter__(self) -> CortexCodeSDKClient:
        """Enter async context - connects automatically."""
        await self.connect()
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        """Exit async context - always disconnects."""
        await self.disconnect()
        return False
