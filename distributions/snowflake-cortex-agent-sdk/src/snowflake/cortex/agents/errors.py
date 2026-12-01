"""Exception hierarchy for the Cortex Agent SDK.

``CortexAgentError`` is the base for everything the SDK raises. HTTP failures
raise a :class:`CortexAgentAPIError` subclass chosen by status code — catch the
specific class you care about, or the base when you don't::

    try:
        client.threads.describe(thread_id)
    except NotFoundError:
        ...                       # 404 only
    except CortexAgentAPIError as e:
        print(e.status, e.request_id)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ._redact import redact_string


@dataclass(frozen=True)
class AuthRefreshFailureContext:
    """Safe context for a failed auth-refresh callback.

    Contains only SDK metadata. It never includes headers, tokens, or values
    returned by the authenticator.
    """

    attempt: int
    provider: str
    request_id: str | None = None


class CortexAgentError(Exception):
    """Base error raised by the SDK.

    Also raised directly for client-side problems that never reach the wire
    (missing config, malformed SSE, client-side validation failures).
    """

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        request_id: str | None = None,
        body: Any = None,
        auth_refresh: AuthRefreshFailureContext | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status = status
        self.request_id = request_id
        self.body = body
        self.auth_refresh = auth_refresh


class CortexAgentAPIError(CortexAgentError):
    """Raised when the API returns a non-2xx response."""

    def __init__(self, status: int, request_id: str | None, body: Any) -> None:
        message = redact_string(_extract_message(body) or f"HTTP {status}")
        super().__init__(message, status=status, request_id=request_id, body=body)


#: Alias matching the `anthropic` / `openai` SDKs' name for the status-error base.
#: Same class, so ``except APIStatusError`` and ``except CortexAgentAPIError``
#: are interchangeable.
APIStatusError = CortexAgentAPIError


class BadRequestError(CortexAgentAPIError):
    """HTTP 400."""


class AuthenticationError(CortexAgentAPIError):
    """HTTP 401 — token missing, expired, or of the wrong type."""


class PermissionDeniedError(CortexAgentAPIError):
    """HTTP 403 — the role lacks a required privilege."""


class NotFoundError(CortexAgentAPIError):
    """HTTP 404."""


class ConflictError(CortexAgentAPIError):
    """HTTP 409."""


class UnprocessableEntityError(CortexAgentAPIError):
    """HTTP 422."""


class RateLimitError(CortexAgentAPIError):
    """HTTP 429 — retried automatically up to ``max_retries``."""


class InternalServerError(CortexAgentAPIError):
    """HTTP 5xx — retried automatically up to ``max_retries``."""


class APIConnectionError(CortexAgentError):
    """Transport-level failure (DNS, TLS, connection reset) that survived retries."""


class APITimeoutError(APIConnectionError):
    """The request, or a single stream read, exceeded its timeout."""


class APIConnectionAbortedError(CortexAgentError):
    """The caller's ``cancel`` event was set while a request was in flight."""


#: Exact-status -> class. Anything unlisted falls through to the 5xx / default
#: branch in :func:`create_api_error`.
_STATUS_ERROR_CLASSES: dict[int, type[CortexAgentAPIError]] = {
    400: BadRequestError,
    401: AuthenticationError,
    403: PermissionDeniedError,
    404: NotFoundError,
    409: ConflictError,
    422: UnprocessableEntityError,
    429: RateLimitError,
}


def create_api_error(status: int, request_id: str | None, body: Any) -> CortexAgentAPIError:
    """Build the most specific :class:`CortexAgentAPIError` for ``status``."""
    error_class = _STATUS_ERROR_CLASSES.get(status)
    if error_class is None:
        error_class = InternalServerError if status >= 500 else CortexAgentAPIError
    return error_class(status, request_id, body)


def attach_auth_refresh_failure_context(
    error: CortexAgentAPIError,
    context: AuthRefreshFailureContext,
) -> CortexAgentAPIError:
    """Attach safe refresh metadata and update the error message/args in place."""
    error.auth_refresh = context
    request_id = f", request_id={context.request_id}" if context.request_id else ""
    error.message = (
        f"{error.message} (auth refresh failed for {context.provider}, " f"attempt {context.attempt}{request_id})"
    )
    error.args = (error.message,)
    return error


def _extract_message(body: Any) -> str | None:
    if isinstance(body, dict):
        for key in ("message", "error"):
            v = body.get(key)
            if isinstance(v, str):
                return v
    return None


__all__ = [
    "APIConnectionAbortedError",
    "APIStatusError",
    "APIConnectionError",
    "APITimeoutError",
    "AuthRefreshFailureContext",
    "AuthenticationError",
    "BadRequestError",
    "ConflictError",
    "CortexAgentAPIError",
    "CortexAgentError",
    "InternalServerError",
    "attach_auth_refresh_failure_context",
    "NotFoundError",
    "PermissionDeniedError",
    "RateLimitError",
    "UnprocessableEntityError",
    "create_api_error",
]
