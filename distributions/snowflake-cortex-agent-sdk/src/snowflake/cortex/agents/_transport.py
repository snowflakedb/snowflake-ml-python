"""Shared transport-side value objects and policy helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import httpx

from ._constants import DEFAULT_MAX_RETRIES, REQUEST_ID_HEADER

# Known Snowflake session-expired / invalid-token application codes carried in
# HTTP 403 responses or legacy HTTP 200 JSON error envelopes. Both should
# trigger credential refresh + replay.
AUTH_EXPIRED_RESPONSE_CODES = frozenset(
    {
        "390100",
        "390103",
        "390104",
        "390111",
        "390112",
        "390114",
        "390195",
        "390303",
        "390318",
        "394400",
        "394401",
        "394402",
        "394407",
        "407002",
    }
)


@dataclass(frozen=True)
class RetryPolicy:
    """Explicit retry settings for one request or a whole client."""

    max_retries: int | None = None
    retry_streaming: bool | None = None


@dataclass
class AuthRefreshContext:
    """What the client knew when it decided the credential looked expired."""

    attempt: int
    method: str
    path: str
    response: httpx.Response
    response_body: Any = None
    request_id: str | None = None
    stream: bool = False

    def __post_init__(self) -> None:
        if self.request_id is None:
            self.request_id = self.response.headers.get(REQUEST_ID_HEADER)


def normalize_retry_policy(
    policy: RetryPolicy | Mapping[str, Any] | None,
    *,
    arg_name: str = "retry_policy",
) -> RetryPolicy | None:
    if policy is None or isinstance(policy, RetryPolicy):
        return policy
    unknown = set(policy) - {"max_retries", "retry_streaming"}
    if unknown:
        raise TypeError(
            f"Unknown {arg_name} key(s): {', '.join(sorted(unknown))}. " "Valid keys: max_retries, retry_streaming."
        )
    return RetryPolicy(**dict(policy))


def merge_retry_policies(
    base: RetryPolicy | None,
    override: RetryPolicy | None,
) -> RetryPolicy:
    """Merge request-level overrides over client defaults, then fill SDK defaults."""
    base_max_retries = base.max_retries if base is not None else None
    override_max_retries = override.max_retries if override is not None else None
    base_retry_streaming = base.retry_streaming if base is not None else None
    override_retry_streaming = override.retry_streaming if override is not None else None
    return RetryPolicy(
        max_retries=(
            override_max_retries
            if override_max_retries is not None
            else (base_max_retries if base_max_retries is not None else DEFAULT_MAX_RETRIES)
        ),
        retry_streaming=(
            override_retry_streaming
            if override_retry_streaming is not None
            else (base_retry_streaming if base_retry_streaming is not None else False)
        ),
    )


def is_transport_retry_safe_by_default(method: str) -> bool:
    return method.upper() in {"GET", "HEAD", "OPTIONS"}


def is_auth_expired_response(status: int, response_body: Any) -> bool:
    if status == 401:
        return True
    if status not in {200, 403} or not isinstance(response_body, dict):
        return False
    code = response_body.get("error_code", response_body.get("code"))
    if code is None:
        return False
    return str(code) in AUTH_EXPIRED_RESPONSE_CODES
