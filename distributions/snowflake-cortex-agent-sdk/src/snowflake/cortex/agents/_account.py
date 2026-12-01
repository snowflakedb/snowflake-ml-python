"""Derive an API origin from a Snowflake account identifier."""

from __future__ import annotations

import re
from urllib.parse import urlsplit, urlunsplit

from .errors import CortexAgentError


def account_base_url(account: str | None) -> str:
    account_host = account.replace("_", "-").lower() if isinstance(account, str) else ""
    host = f"{account_host}.snowflakecomputing.com"
    # DNS limits are 63 characters per label and 253 per hostname.
    if len(host) > 253 or any(
        re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label) is None for label in account_host.split(".")
    ):
        raise CortexAgentError(
            "Invalid account identifier. Use a Snowflake account identifier, " "or base_url for an explicit API origin."
        )
    origin = urlunsplit(("https", host, "", "", ""))
    parsed = urlsplit(origin)
    if (
        parsed.scheme != "https"
        or parsed.hostname != host
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port is not None
        or parsed.path
        or parsed.query
        or parsed.fragment
    ):
        raise CortexAgentError("Invalid derived Snowflake account origin.")
    return origin
