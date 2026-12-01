"""Transport shared by the sync and async clients.

Three layers:

* :class:`BaseClient` — everything with no I/O in it: URL resolution, option
  merging, header construction, the retry *decision*, and response parsing.
  Having it here is what stops the two clients from drifting apart.
* :class:`SyncAPIClient` — blocking request methods.
* :class:`AsyncAPIClient` — the same methods with ``await``, sleeping on
  ``asyncio.sleep`` so retries never block the event loop.

Callers should not import from this module; use
:class:`~snowflake.cortex.agents.CortexAgentClient` or
:class:`~snowflake.cortex.agents.AsyncCortexAgentClient`.
"""

from __future__ import annotations

import asyncio
import email.utils
import inspect
import json
import platform
import random
import re
import time
from collections.abc import Mapping
from dataclasses import replace
from typing import Any
from urllib.parse import urlparse

import httpx

from ._account import account_base_url
from ._constants import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_STREAM_READ_TIMEOUT,
    DEFAULT_TIMEOUT,
    GATEWAY_FORWARDED_STATUSES,
    INITIAL_RETRY_DELAY,
    LOAD_SHED_INITIAL_RETRY_DELAY,
    LOAD_SHED_STATUSES,
    MAX_RETRY_AFTER_DELAY,
    MAX_RETRY_DELAY,
    REQUEST_ID_HEADER,
    RETRY_STATUSES,
    SHOULD_RETRY_HEADER,
)
from ._partner_attribution import validate_partner_application
from ._request_options import RequestOptions, RequestOptionsLike, normalize_options
from ._telemetry import SDK_OPERATION_HEADER, identity_headers
from ._transport import (
    AuthRefreshContext,
    RetryPolicy,
    is_auth_expired_response,
    is_transport_retry_safe_by_default,
    merge_retry_policies,
    normalize_retry_policy,
)
from ._types import NotGiven, Omit, given_or, is_given, not_given
from ._version import __version__
from .api_response import APIResponse
from .auth import Authenticator, coerce_authenticator
from .errors import (
    APIConnectionAbortedError,
    APIConnectionError,
    APITimeoutError,
    AuthRefreshFailureContext,
    CortexAgentError,
    attach_auth_refresh_failure_context,
    create_api_error,
)


class _ResolvedRetryPolicy:
    """The retry rules for one request.

    ``max_retries`` is the budget; load-shed statuses (429/503) always draw on
    it. ``replay_allowed`` says whether any other failure (408/409/5xx, a
    transport error) may be replayed: a retry-safe method or an explicit
    per-request ``retry_policy``, and for a stream, ``retry_streaming`` too.
    ``idempotent`` is a non-streaming GET/HEAD/OPTIONS; anything else is never
    replayed after a gateway error (502/504), because the request may already
    have reached the server.
    """

    def __init__(self, *, max_retries: int, replay_allowed: bool, idempotent: bool) -> None:
        self.max_retries = max_retries
        self.replay_allowed = replay_allowed
        self.idempotent = idempotent


class BaseClient:
    """Config, option merging, and the retry policy. No I/O."""

    def __init__(
        self,
        *,
        account: str | None,
        base_url: str | None,
        auth: str | Authenticator | Any,
        timeout: float | httpx.Timeout | None | NotGiven,
        stream_read_timeout: float | None | NotGiven = not_given,
        retry_policy: RetryPolicy | None,
        refresh_auth: Any,
        auth_refresh_max_retries: int,
        default_headers: Mapping[str, str] | None,
        default_query: Mapping[str, Any] | None,
        partner_application: str | None = None,
        sdk_surface: str = "agent",
    ) -> None:
        if base_url is None and account is None:
            raise CortexAgentError("Either `account` or `base_url` is required.")
        resolved_base_url = base_url if base_url is not None else account_base_url(account)
        self.base_url = _validate_base_url(resolved_base_url.rstrip("/"))
        self.auth: Authenticator = coerce_authenticator(auth)
        self.retry_policy = merge_retry_policies(None, retry_policy)
        self.max_retries = (
            self.retry_policy.max_retries if self.retry_policy.max_retries is not None else DEFAULT_MAX_RETRIES
        )
        self.refresh_auth = refresh_auth
        self.auth_refresh_max_retries = auth_refresh_max_retries
        self.timeout: float | httpx.Timeout | None = given_or(timeout, DEFAULT_TIMEOUT)
        # ``None`` disables the gap timeout. Omitted uses the 10-minute default.
        self.stream_read_timeout: float | None = given_or(stream_read_timeout, DEFAULT_STREAM_READ_TIMEOUT)
        identity = identity_headers(surface=sdk_surface)
        application = validate_partner_application(partner_application)
        configured_user_agent = next(
            (value for name, value in (default_headers or {}).items() if name.lower() == "user-agent"),
            None,
        )
        if application is not None and configured_user_agent is not None and configured_user_agent != application:
            raise CortexAgentError(
                "Configure partner attribution with `partner_application`, not a "
                "conflicting `default_headers['User-Agent']`."
            )
        attribution_headers = {"User-Agent": application} if application else {}
        self.partner_application = application
        self.sdk_surface = sdk_surface
        self.default_headers: dict[str, str] = {
            **identity,
            **attribution_headers,
            **dict(default_headers or {}),
        }
        self.default_query: dict[str, Any] = dict(default_query or {})
        # Kept for copy()/with_options(), which must reproduce the original args.
        self._account = account

    # ---- identifying headers ------------------------------------------------

    @property
    def user_agent(self) -> str:
        return f"cortex-agent-sdk-python/{__version__}"

    def platform_headers(self) -> dict[str, str]:
        """Client-identifying headers, so server-side telemetry can attribute traffic.

        Deliberately *not* the `X-Stainless-*` names the reference SDKs use — that
        namespace is theirs.

        Returns:
            Header names mapped to values describing the SDK version, operating system, CPU architecture and Python
            runtime.
        """
        return {
            "x-cortex-agent-sdk-lang": "python",
            "x-cortex-agent-sdk-version": __version__,
            "x-cortex-agent-sdk-os": platform.system() or "Unknown",
            "x-cortex-agent-sdk-arch": platform.machine() or "unknown",
            "x-cortex-agent-sdk-runtime": platform.python_implementation(),
            "x-cortex-agent-sdk-runtime-version": platform.python_version(),
        }

    # ---- request construction ----------------------------------------------

    def _build_headers(self, *, stream: bool, has_body: bool, opts: RequestOptions) -> dict[str, str]:
        headers: dict[str, str | Omit] = {
            "Accept": "text/event-stream" if stream else "application/json",
            "User-Agent": self.user_agent,
            **self.platform_headers(),
        }
        # Auth last of the SDK-set headers so a caller cannot accidentally shadow
        # it with a default, but before the explicit per-request overrides.
        headers.update(self.auth.get_auth_headers())
        headers.update(self.default_headers)
        if opts.headers:
            headers.update(opts.headers)
        if opts.extra_headers:
            headers.update(opts.extra_headers)
        if is_given(opts.sdk_operation):
            headers[SDK_OPERATION_HEADER] = str(opts.sdk_operation)
        if has_body:
            headers.setdefault("Content-Type", "application/json")
        # `omit` removes a header the SDK would otherwise send.
        return {k: v for k, v in headers.items() if not isinstance(v, Omit)}

    def _build_query(self, params: Mapping[str, Any] | None, opts: RequestOptions) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        for source in (self.default_query, params, opts.query, opts.extra_query):
            if source:
                merged.update(source)
        # httpx renders bools as "True"/"False"; the REST API wants JSON spelling.
        return {
            k: ("true" if v is True else "false" if v is False else v)
            for k, v in merged.items()
            if v is not None and not isinstance(v, NotGiven)
        }

    def _build_body(self, json_body: Any, opts: RequestOptions) -> Any:
        if not opts.extra_body:
            return json_body
        if json_body is None:
            return dict(opts.extra_body)
        if isinstance(json_body, Mapping):
            return {**json_body, **opts.extra_body}
        raise CortexAgentError("extra_body requires the request body to be a mapping.")

    def _timeout_for(self, stream: bool, opts: RequestOptions) -> httpx.Timeout | float | None:
        base = given_or(opts.timeout, self.timeout)
        if not stream:
            return base
        # A long-running SSE response legitimately has long gaps between chunks.
        # `read` uses the client default (10 minutes) unless this request sets
        # `stream_read_timeout`. Explicit ``None`` waits indefinitely.
        connect = base.connect if isinstance(base, httpx.Timeout) else base
        return httpx.Timeout(
            None,
            connect=connect,
            read=given_or(opts.stream_read_timeout, self.stream_read_timeout),
            write=connect,
        )

    def _resolve_retry_policy(
        self,
        method: str,
        *,
        stream: bool,
        opts: RequestOptions,
    ) -> _ResolvedRetryPolicy:
        request_retry_policy = normalize_retry_policy(given_or(opts.retry_policy, None))
        merged = merge_retry_policies(self.retry_policy, request_retry_policy)
        retry_safe_method = is_transport_retry_safe_by_default(method)
        method_replay_allowed = request_retry_policy is not None or retry_safe_method
        max_retries = merged.max_retries if merged.max_retries is not None else DEFAULT_MAX_RETRIES
        return _ResolvedRetryPolicy(
            max_retries=max_retries,
            replay_allowed=method_replay_allowed and (not stream or bool(merged.retry_streaming)),
            idempotent=retry_safe_method and not stream,
        )

    # ---- retry policy -------------------------------------------------------

    def _should_retry(
        self,
        response: httpx.Response,
        retry_policy: _ResolvedRetryPolicy,
        *,
        stream: bool,
    ) -> bool:
        status = response.status_code
        directive = response.headers.get(SHOULD_RETRY_HEADER)
        if directive == "false":
            return False
        # Refused before it was handled: safe to re-send for any request.
        if status in LOAD_SHED_STATUSES:
            return True
        if not retry_policy.replay_allowed:
            return False
        # The gateway may have forwarded the request: a replay could start a
        # duplicate run.
        if status in GATEWAY_FORWARDED_STATUSES and not retry_policy.idempotent:
            return False
        if directive == "true":
            return True
        return status in RETRY_STATUSES or status >= 500

    @staticmethod
    def _should_retry_network_error(
        retry_policy: _ResolvedRetryPolicy,
        *,
        stream: bool,
    ) -> bool:
        return retry_policy.replay_allowed

    def _retry_delay(self, attempt: int, response: httpx.Response | None) -> float:
        """Seconds to wait before retry ``attempt`` (0-based).

        Honours a sane ``Retry-After``; otherwise capped exponential backoff with
        jitter that only ever *shortens* the wait, so the cap is a real cap.
        A load-shed status (429/503) starts the backoff at 3 s instead of 0.5 s.

        Args:
            attempt: Zero-based index of the retry about to be made; the nominal backoff doubles with each attempt.
            response: Response that triggered the retry, whose ``Retry-After`` header and status code influence the
                delay, or ``None`` when the failure produced no response (for example a network error).

        Returns:
            Seconds to wait before the next attempt.
        """
        initial = INITIAL_RETRY_DELAY
        if response is not None:
            retry_after = _parse_retry_after(response.headers)
            if retry_after is not None and 0 < retry_after <= MAX_RETRY_AFTER_DELAY:
                return retry_after
            if response.status_code in LOAD_SHED_STATUSES:
                initial = LOAD_SHED_INITIAL_RETRY_DELAY
        nominal = min(initial * (2.0**attempt), MAX_RETRY_DELAY)
        return max(0.0, nominal * (1 - 0.25 * random.random()))

    # ---- response handling --------------------------------------------------

    @staticmethod
    def _parse(
        response: httpx.Response,
        *,
        retries_taken: int = 0,
        accepted_statuses: frozenset[int] = frozenset(),
    ) -> APIResponse:
        request_id = response.headers.get(REQUEST_ID_HEADER)
        body = BaseClient._parse_raw_content(response.content)
        if response.status_code >= 400 and response.status_code not in accepted_statuses:
            raise create_api_error(response.status_code, request_id, body)
        return APIResponse(response, body, retries_taken=retries_taken)

    @staticmethod
    def _parse_raw_content(raw: bytes) -> Any:
        if not raw:
            return None
        try:
            return json.loads(raw)
        except ValueError:
            return raw.decode("utf-8", errors="replace")

    @staticmethod
    def _read_response_body(response: httpx.Response) -> Any:
        return BaseClient._parse_raw_content(response.read())

    @staticmethod
    async def _aread_response_body(response: httpx.Response) -> Any:
        return BaseClient._parse_raw_content(await response.aread())

    def _build_auth_refresh_context(
        self,
        method: str,
        path: str,
        response: httpx.Response,
        *,
        stream: bool,
        attempt: int,
    ) -> AuthRefreshContext | None:
        if self.refresh_auth is None or attempt > self.auth_refresh_max_retries:
            return None
        # A successful SSE response is a live stream; only a non-SSE 200 can
        # be the legacy JSON expired-session envelope.
        if stream and response.status_code == 200 and _is_sse_response(response):
            return None
        if response.status_code not in {200, 401, 403}:
            return None
        response_body = self._read_response_body(response)
        if not is_auth_expired_response(response.status_code, response_body):
            return None
        return AuthRefreshContext(
            attempt=attempt,
            method=method,
            path=path,
            response=response,
            response_body=response_body,
            request_id=response.headers.get(REQUEST_ID_HEADER),
            stream=stream,
        )

    async def _abuild_auth_refresh_context(
        self,
        method: str,
        path: str,
        response: httpx.Response,
        *,
        stream: bool,
        attempt: int,
    ) -> AuthRefreshContext | None:
        if self.refresh_auth is None or attempt > self.auth_refresh_max_retries:
            return None
        # A successful SSE response is a live stream; only a non-SSE 200 can
        # be the legacy JSON expired-session envelope.
        if stream and response.status_code == 200 and _is_sse_response(response):
            return None
        if response.status_code not in {200, 401, 403}:
            return None
        response_body = await self._aread_response_body(response)
        if not is_auth_expired_response(response.status_code, response_body):
            return None
        return AuthRefreshContext(
            attempt=attempt,
            method=method,
            path=path,
            response=response,
            response_body=response_body,
            request_id=response.headers.get(REQUEST_ID_HEADER),
            stream=stream,
        )

    @staticmethod
    def _raise_stream_response_error(response: httpx.Response) -> None:
        try:
            raise create_api_error(
                response.status_code,
                response.headers.get(REQUEST_ID_HEADER),
                BaseClient._read_response_body(response),
            )
        finally:
            response.close()

    @staticmethod
    async def _araise_stream_response_error(response: httpx.Response) -> None:
        try:
            raise create_api_error(
                response.status_code,
                response.headers.get(REQUEST_ID_HEADER),
                await BaseClient._aread_response_body(response),
            )
        finally:
            await response.aclose()

    def _prepare(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None,
        json_body: Any,
        stream: bool,
        options: RequestOptionsLike,
    ) -> tuple[RequestOptions, dict[str, Any], _ResolvedRetryPolicy, Any, Any]:
        """Resolve options once, before the retry loop."""
        opts = normalize_options(options)
        if not is_given(opts.sdk_operation):
            opts = replace(opts, sdk_operation="client.request")
        return (
            opts,
            self._build_query(params, opts),
            self._resolve_retry_policy(method, stream=stream, opts=opts),
            self._build_body(json_body, opts),
            self._timeout_for(stream, opts),
        )

    def _new_request(
        self,
        http: httpx.Client | httpx.AsyncClient,
        method: str,
        path: str,
        *,
        query: dict[str, Any],
        body: Any,
        stream: bool,
        opts: RequestOptions,
        timeout: Any,
    ) -> httpx.Request:
        # Headers are rebuilt per attempt so a callable authenticator can hand
        # back a refreshed token mid-retry.
        return http.build_request(
            method,
            self.base_url + path,
            headers=self._build_headers(stream=stream, has_body=body is not None, opts=opts),
            params=query or None,
            content=json.dumps(body) if body is not None else None,
            timeout=timeout,
        )

    def _copy_kwargs(self) -> dict[str, Any]:
        """The ctor arguments needed to reproduce this client."""
        return {
            "account": self._account,
            "base_url": self.base_url,
            "auth": self.auth,
            "timeout": self.timeout,
            "stream_read_timeout": self.stream_read_timeout,
            "retry_policy": self.retry_policy,
            "refresh_auth": self.refresh_auth,
            "auth_refresh_max_retries": self.auth_refresh_max_retries,
            "default_headers": self.default_headers,
            "default_query": self.default_query,
            "partner_application": self.partner_application,
            "sdk_surface": self.sdk_surface,
        }


class SyncAPIClient(BaseClient):
    """Blocking request methods."""

    _http: httpx.Client

    def request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json_body: Any = None,
        options: RequestOptionsLike = None,
    ) -> Any:
        """Non-streaming JSON request. Returns parsed JSON, or ``None`` if empty."""
        return self.request_with_response(method, path, params=params, json_body=json_body, options=options).data

    def request_with_response(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json_body: Any = None,
        options: RequestOptionsLike = None,
        accepted_statuses: frozenset[int] = frozenset(),
    ) -> APIResponse:
        """Like :meth:`request`, but also hands back the ``httpx.Response``.

        Prefer ``client.<resource>.with_raw_response.<method>(...)``, which keeps
        the resource method's signature.

        Args:
            method: HTTP method, such as ``"GET"`` or ``"POST"``.
            path: Request path, relative to the client's base URL.
            params: Query-string parameters for this request.
            json_body: Value to send as the JSON request body, or ``None`` to send no body.
            options: Per-request overrides such as timeout, retries and extra headers.
            accepted_statuses: HTTP error status codes that are returned as a normal response instead of raising an
                API error.

        Returns:
            The parsed response, exposing the decoded body together with the underlying ``httpx.Response``.
        """
        response, retries = self._send(
            method,
            path,
            params=params,
            json_body=json_body,
            stream=False,
            options=options,
            accepted_statuses=accepted_statuses,
        )
        return self._parse(response, retries_taken=retries, accepted_statuses=accepted_statuses)

    def stream(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json_body: Any = None,
        options: RequestOptionsLike = None,
    ) -> httpx.Response:
        """Open an SSE request and return the un-consumed streaming response.

        The caller owns closing it — pass it to ``iter_sse`` or an
        ``AgentRunStream``.

        Args:
            method: HTTP method, such as ``"GET"`` or ``"POST"``.
            path: Request path, relative to the client's base URL.
            params: Query-string parameters for this request.
            json_body: Value to send as the JSON request body, or ``None`` to send no body.
            options: Per-request overrides such as timeout, retries and extra headers.

        Returns:
            The open streaming response, whose body has not been read.
        """
        response = self.raw_request(method, path, params=params, json_body=json_body, stream=True, options=options)
        if response.status_code >= 400:
            self._raise_stream_response_error(response)
        return response

    def raw_request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json_body: Any = None,
        stream: bool = False,
        options: RequestOptionsLike = None,
    ) -> httpx.Response:
        """Send with retries and return the raw response, without status checking."""
        response, _ = self._send(method, path, params=params, json_body=json_body, stream=stream, options=options)
        return response

    def _send(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None,
        json_body: Any,
        stream: bool,
        options: RequestOptionsLike,
        accepted_statuses: frozenset[int] = frozenset(),
    ) -> tuple[httpx.Response, int]:
        opts, query, retry_policy, body, timeout = self._prepare(
            method, path, params=params, json_body=json_body, stream=stream, options=options
        )
        last_exc: Exception | None = None
        auth_refresh_attempt = 0
        transport_attempt = 0

        while True:
            _raise_if_cancelled(opts)
            request = self._new_request(
                self._http,
                method,
                path,
                query=query,
                body=body,
                stream=stream,
                opts=opts,
                timeout=timeout,
            )
            try:
                response = self._http.send(request, stream=stream)
            except httpx.TimeoutException as exc:
                last_exc = APITimeoutError(f"{method} {path} timed out: {exc}")
                if transport_attempt >= retry_policy.max_retries or not self._should_retry_network_error(
                    retry_policy, stream=stream
                ):
                    raise last_exc from exc
                delay = self._retry_delay(transport_attempt, None)
                transport_attempt += 1
            except httpx.TransportError as exc:
                last_exc = APIConnectionError(f"{method} {path} failed to connect: {exc}")
                if transport_attempt >= retry_policy.max_retries or not self._should_retry_network_error(
                    retry_policy, stream=stream
                ):
                    raise last_exc from exc
                delay = self._retry_delay(transport_attempt, None)
                transport_attempt += 1
            else:
                refresh_context = self._build_auth_refresh_context(
                    method,
                    path,
                    response,
                    stream=stream,
                    attempt=auth_refresh_attempt + 1,
                )
                if refresh_context is not None:
                    response.close()
                    try:
                        self.refresh_auth(refresh_context)
                    except Exception as exc:
                        api_error = create_api_error(
                            response.status_code,
                            refresh_context.request_id,
                            refresh_context.response_body,
                        )
                        raise attach_auth_refresh_failure_context(
                            api_error,
                            AuthRefreshFailureContext(
                                attempt=refresh_context.attempt,
                                provider=_auth_provider_name(self.auth),
                                request_id=refresh_context.request_id,
                            ),
                        ) from exc
                    auth_refresh_attempt += 1
                    continue
                if response.status_code in accepted_statuses:
                    # Operation-specific non-2xx result (e.g. cancel's 409): never
                    # retried, but a caller cancellation observed now still wins.
                    _raise_if_cancelled(opts)
                    return response, transport_attempt
                if (
                    not self._should_retry(response, retry_policy, stream=stream)
                    or transport_attempt >= retry_policy.max_retries
                ):
                    return response, transport_attempt
                delay = self._retry_delay(transport_attempt, response)
                transport_attempt += 1
                response.close()
            _sleep(delay, opts)


class AsyncAPIClient(BaseClient):
    """The same methods, awaited. Retry sleeps yield to the event loop."""

    _http: httpx.AsyncClient

    async def _call_refresh_auth(self, context: AuthRefreshContext) -> None:
        result = self.refresh_auth(context)
        if inspect.isawaitable(result):
            await result

    async def request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json_body: Any = None,
        options: RequestOptionsLike = None,
    ) -> Any:
        """Non-streaming JSON request. Returns parsed JSON, or ``None`` if empty."""
        result = await self.request_with_response(method, path, params=params, json_body=json_body, options=options)
        return result.data

    async def request_with_response(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json_body: Any = None,
        options: RequestOptionsLike = None,
        accepted_statuses: frozenset[int] = frozenset(),
    ) -> APIResponse:
        """Like :meth:`request`, but also hands back the ``httpx.Response``."""
        response, retries = await self._send(
            method,
            path,
            params=params,
            json_body=json_body,
            stream=False,
            options=options,
            accepted_statuses=accepted_statuses,
        )
        return self._parse(response, retries_taken=retries, accepted_statuses=accepted_statuses)

    async def stream(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json_body: Any = None,
        options: RequestOptionsLike = None,
    ) -> httpx.Response:
        """Open an SSE request and return the un-consumed streaming response."""
        response = await self.raw_request(
            method, path, params=params, json_body=json_body, stream=True, options=options
        )
        if response.status_code >= 400:
            await self._araise_stream_response_error(response)
        return response

    async def raw_request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json_body: Any = None,
        stream: bool = False,
        options: RequestOptionsLike = None,
    ) -> httpx.Response:
        """Send with retries and return the raw response, without status checking."""
        response, _ = await self._send(method, path, params=params, json_body=json_body, stream=stream, options=options)
        return response

    async def _send(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None,
        json_body: Any,
        stream: bool,
        options: RequestOptionsLike,
        accepted_statuses: frozenset[int] = frozenset(),
    ) -> tuple[httpx.Response, int]:
        opts, query, retry_policy, body, timeout = self._prepare(
            method, path, params=params, json_body=json_body, stream=stream, options=options
        )
        last_exc: Exception | None = None
        auth_refresh_attempt = 0
        transport_attempt = 0

        while True:
            _raise_if_cancelled(opts)
            request = self._new_request(
                self._http,
                method,
                path,
                query=query,
                body=body,
                stream=stream,
                opts=opts,
                timeout=timeout,
            )
            try:
                response = await self._http.send(request, stream=stream)
            except httpx.TimeoutException as exc:
                last_exc = APITimeoutError(f"{method} {path} timed out: {exc}")
                if transport_attempt >= retry_policy.max_retries or not self._should_retry_network_error(
                    retry_policy, stream=stream
                ):
                    raise last_exc from exc
                delay = self._retry_delay(transport_attempt, None)
                transport_attempt += 1
            except httpx.TransportError as exc:
                last_exc = APIConnectionError(f"{method} {path} failed to connect: {exc}")
                if transport_attempt >= retry_policy.max_retries or not self._should_retry_network_error(
                    retry_policy, stream=stream
                ):
                    raise last_exc from exc
                delay = self._retry_delay(transport_attempt, None)
                transport_attempt += 1
            else:
                refresh_context = await self._abuild_auth_refresh_context(
                    method,
                    path,
                    response,
                    stream=stream,
                    attempt=auth_refresh_attempt + 1,
                )
                if refresh_context is not None:
                    await response.aclose()
                    try:
                        await self._call_refresh_auth(refresh_context)
                    except Exception as exc:
                        api_error = create_api_error(
                            response.status_code,
                            refresh_context.request_id,
                            refresh_context.response_body,
                        )
                        raise attach_auth_refresh_failure_context(
                            api_error,
                            AuthRefreshFailureContext(
                                attempt=refresh_context.attempt,
                                provider=_auth_provider_name(self.auth),
                                request_id=refresh_context.request_id,
                            ),
                        ) from exc
                    auth_refresh_attempt += 1
                    continue
                if response.status_code in accepted_statuses:
                    # Operation-specific non-2xx result (e.g. cancel's 409): never
                    # retried, but a caller cancellation observed now still wins.
                    _raise_if_cancelled(opts)
                    return response, transport_attempt
                if (
                    not self._should_retry(response, retry_policy, stream=stream)
                    or transport_attempt >= retry_policy.max_retries
                ):
                    return response, transport_attempt
                delay = self._retry_delay(transport_attempt, response)
                transport_attempt += 1
                await response.aclose()
            await asyncio.sleep(delay)


_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "[::1]"})


def _is_sse_response(response: httpx.Response) -> bool:
    return "text/event-stream" in response.headers.get("content-type", "").lower()


def _validate_base_url(base_url: str) -> str:
    """Reject a base URL that would put the credential on the wire in clear text.

    Every request carries a PAT, JWT, or session token in an ``Authorization``
    header, so a plaintext ``http://`` endpoint hands it to any observer on the
    path. ``https://`` is required, with one carve-out: a loopback host, where a
    local mock server is a normal thing to point at and nothing leaves the
    machine.

    Args:
        base_url: Base URL the client will send requests to.

    Returns:
        ``base_url`` unchanged, once it has passed validation.

    Raises:
        CortexAgentError: If the URL lacks a scheme or host, contains userinfo or control characters, has an invalid
            port, or uses plaintext ``http://`` for a non-loopback host.
    """
    authority = re.match(r"^https?://([^/?#]+)", base_url, re.IGNORECASE)
    if (
        not authority
        or re.search(r"[@%\\\s]", authority[1])
        or re.search(r"[\x00-\x1f\x7f\\]", base_url)
        or base_url.strip() != base_url
    ):
        raise CortexAgentError("base_url must include a scheme and a host without userinfo; use https.")
    try:
        parsed = urlparse(base_url)
        _ = parsed.port
    except ValueError as exc:
        raise CortexAgentError("base_url must use https with a valid host and port.") from exc
    if not parsed.hostname:
        raise CortexAgentError("base_url must use https with a valid host.")
    if parsed.scheme == "https":
        return base_url
    host = re.fullmatch(r"(\[[^\]]+\]|[^:]+)(?::\d+)?", authority[1])
    if parsed.scheme == "http" and host and host[1].lower() in _LOCAL_HOSTS:
        return base_url
    raise CortexAgentError(
        f"base_url must use https — got {parsed.scheme!r}. Every "
        f"request sends a credential in an Authorization header, so a plaintext "
        f"endpoint would expose it to anyone on the network path. "
        "(http:// is allowed only for localhost, 127.0.0.1, or [::1].)"
    )


def _auth_provider_name(auth: Authenticator) -> str:
    name = type(auth).__name__
    return name if name != "object" else "Authenticator"


def _parse_retry_after(headers: httpx.Headers) -> float | None:
    """Seconds from ``retry-after-ms`` (preferred), ``retry-after``, or an HTTP date."""
    ms = headers.get("retry-after-ms")
    if ms is not None:
        try:
            return float(ms) / 1000
        except ValueError:
            pass
    raw = headers.get("retry-after")
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        pass
    parsed = email.utils.parsedate_tz(raw)
    if parsed is None:
        return None
    return email.utils.mktime_tz(parsed) - time.time()


def _sleep(seconds: float, opts: RequestOptions) -> None:
    """Sleep, waking early (and raising) if the caller cancels."""
    cancel = given_or(opts.cancel, None)
    if cancel is not None:
        if cancel.wait(seconds):
            raise APIConnectionAbortedError("Request cancelled while waiting to retry.")
        return
    time.sleep(seconds)


def _raise_if_cancelled(opts: RequestOptions) -> None:
    cancel = given_or(opts.cancel, None)
    if cancel is not None and cancel.is_set():
        raise APIConnectionAbortedError("Request cancelled before it was sent.")


__all__ = ["APIResponse", "AsyncAPIClient", "BaseClient", "SyncAPIClient"]
