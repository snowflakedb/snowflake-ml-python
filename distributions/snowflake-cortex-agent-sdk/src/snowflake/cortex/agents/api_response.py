"""Response wrappers shared across the SDK surface."""

from __future__ import annotations

from typing import Any, Generic, TypeVar

import httpx

from ._constants import REQUEST_ID_HEADER

_T = TypeVar("_T")


class ResponseCarrier(Generic[_T]):
    """Anything that carries a parsed response body and its transport metadata."""

    def __init__(
        self,
        response_body: _T,
        *,
        response: httpx.Response | None = None,
        request_id: str | None = None,
    ) -> None:
        self.response_body = response_body
        self.response = response
        self.request_id = request_id or (response.headers.get(REQUEST_ID_HEADER) if response is not None else None)

    @property
    def data(self) -> _T:
        """Backward-compatible alias for :attr:`response_body`."""
        return self.response_body


class APIResponse(ResponseCarrier[Any]):
    """A parsed body plus the HTTP response that produced it."""

    response: httpx.Response

    def __init__(self, response: httpx.Response, response_body: Any, *, retries_taken: int = 0) -> None:
        super().__init__(response_body, response=response)
        self.retries_taken = retries_taken

    @property
    def headers(self) -> httpx.Headers:
        return self.response.headers

    @property
    def status_code(self) -> int:
        return self.response.status_code


class CancelRunResponse(APIResponse):
    """Result of ``with_raw_response.cancel``.

    :attr:`already_terminal` is true when the server answered 409 because the run
    had already completed or been cancelled: the caller's intent is satisfied, so
    this is a no-op, not an error. :attr:`status_code` keeps the real HTTP status
    (200 or 409); for a 409, :attr:`response_body` is the server's conflict body.
    """

    @property
    def already_terminal(self) -> bool:
        return self.response.status_code == 409
