"""Backwards-compatible alias for :mod:`snowflake.cortex.agents.streaming.parser`.

The SSE parser moved into the ``streaming`` package alongside
:class:`~snowflake.cortex.agents.streaming.run_stream.AgentRunStream`. ``from
snowflake.cortex.agents.stream import iter_sse`` keeps working.
"""

from __future__ import annotations

from .streaming.parser import AgentEvent, iter_sse

__all__ = ["AgentEvent", "iter_sse"]
