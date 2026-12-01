"""Request-origin helpers for the public Cortex Agent SDK."""

from __future__ import annotations

from typing import Any, Final

PUBLIC_SDK_ORIGIN_APPLICATION: Final = "cortex_agent_sdk"


def with_public_sdk_origin(body: dict[str, Any]) -> dict[str, Any]:
    """Identify an agent run as originating from this SDK."""
    return {**body, "origin_application": PUBLIC_SDK_ORIGIN_APPLICATION}


def with_public_sdk_origin_if_unset(body: dict[str, Any]) -> dict[str, Any]:
    """Identify a thread created without an explicit application origin."""
    origin = body.get("origin_application")
    if origin is not None and origin != "":
        return body
    return with_public_sdk_origin(body)
