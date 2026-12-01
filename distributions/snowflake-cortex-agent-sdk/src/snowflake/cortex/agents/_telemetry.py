"""Bounded request metadata used for SDK telemetry."""

from __future__ import annotations

from ._version import __version__

SDK_OPERATION_HEADER = "x-cortex-agent-sdk-operation"
SDK_SURFACE_HEADER = "x-cortex-agent-sdk-surface"


def identity_headers(*, surface: str = "agent") -> dict[str, str]:
    return {
        "User-Agent": f"cortex-agent-sdk-python/{__version__}",
        "x-cortex-agent-sdk-lang": "python",
        "x-cortex-agent-sdk-version": __version__,
        SDK_SURFACE_HEADER: surface,
    }


__all__ = [
    "SDK_OPERATION_HEADER",
    "SDK_SURFACE_HEADER",
    "identity_headers",
]
