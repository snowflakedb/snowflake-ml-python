"""Partner attribution helpers for REST requests."""

from __future__ import annotations

from .errors import CortexAgentError


def validate_partner_application(value: str | None) -> str | None:
    if value is None:
        return None
    if not value:
        raise CortexAgentError("`partner_application` must not be empty.")
    if "\r" in value or "\n" in value:
        raise CortexAgentError("`partner_application` must not contain CR or LF characters.")
    return value


__all__ = ["validate_partner_application"]
