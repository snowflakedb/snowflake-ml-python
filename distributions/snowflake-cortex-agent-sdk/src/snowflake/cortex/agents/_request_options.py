"""Per-request overrides accepted by every SDK method.

The four most common ones — ``timeout``, ``extra_headers``, ``extra_query``,
``extra_body`` — are also trailing keyword arguments on every resource method, so
code written against the `anthropic` / `openai` SDKs reads the same here::

    client.threads.list(timeout=5.0, extra_headers={"X-Debug": "1"})

``options=`` carries the rest (``retry_policy``, ``cancel``,
``stream_read_timeout``) rather than growing every signature by seven
parameters. It takes a :class:`RequestOptions` or a plain dict::

    client.threads.list(options={"retry_policy": {"max_retries": 0}})
    client.threads.list(options=RequestOptions(cancel=my_event))

Fields left at :data:`~snowflake.cortex.agents._types.not_given` fall back to the
client-level default. That is distinct from an explicit ``None``: ``timeout=None``
means *no timeout*, while omitting it means *use the client's*.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import httpx

from ._transport import RetryPolicy, normalize_retry_policy
from ._types import Headers, NotGiven, Query, is_given, not_given


@dataclass
class RequestOptions:
    """Per-request overrides. Every field is optional."""

    #: Total request timeout. ``None`` means no timeout at all; omitting it uses
    #: the client default.
    timeout: float | httpx.Timeout | None | NotGiven = not_given

    #: Explicit retry settings for this request.
    retry_policy: RetryPolicy | dict[str, Any] | None | NotGiven = not_given

    #: Backward-compatible shorthand for ``retry_policy={"max_retries": ...}``.
    max_retries: int | NotGiven = not_given

    #: Headers replacing the client defaults for this request.
    headers: Headers | NotGiven = not_given

    #: Query parameters for this request.
    query: Query | NotGiven = not_given

    #: Headers merged on top of the client defaults and ``headers``. A value of
    #: :data:`~snowflake.cortex.agents._types.omit` drops a header the SDK would send.
    extra_headers: Headers | NotGiven = not_given

    #: Query parameters merged on top of the client defaults and ``query``.
    extra_query: Query | NotGiven = not_given

    #: Keys merged into the JSON request body. Useful for fields the vendored
    #: spec has not caught up to yet.
    extra_body: Mapping[str, Any] | NotGiven = not_given

    #: Streaming only: fail with
    #: :class:`~snowflake.cortex.agents.errors.APITimeoutError` if no chunk arrives
    #: within this many seconds. A dead-socket detector, not a total-duration cap.
    stream_read_timeout: float | None | NotGiven = not_given

    #: Replay keeps the newest 1,000 events / 8 MiB by default. Zero disables it.
    max_replay_events: int | NotGiven = not_given
    max_replay_bytes: int | NotGiven = not_given

    #: Cooperative cancellation for the **sync** client: set the event to abort a
    #: request before its next attempt, or to stop consuming an SSE stream at the
    #: next event boundary. The async client uses task cancellation instead.
    cancel: threading.Event | None | NotGiven = field(default=not_given, repr=False)

    #: Internal stable, low-cardinality public SDK operation name.
    sdk_operation: str | NotGiven = field(default=not_given, repr=False)

    def merge(self, other: RequestOptions | None) -> RequestOptions:
        """A copy with every *given* field of ``other`` layered on top."""
        if other is None:
            return self
        return replace(self, **{k: v for k, v in other.__dict__.items() if is_given(v)})


#: What resource methods accept for ``options=``.
RequestOptionsLike = RequestOptions | Mapping[str, Any] | None

_EMPTY = RequestOptions()


def normalize_options(options: RequestOptionsLike) -> RequestOptions:
    """Coerce ``options=`` into a :class:`RequestOptions`."""
    if options is None:
        return _EMPTY
    if isinstance(options, RequestOptions):
        return _normalize_retry_fields(options)
    unknown = set(options) - set(RequestOptions.__dataclass_fields__)
    if unknown:
        raise TypeError(
            f"Unknown request option(s): {', '.join(sorted(unknown))}. "
            f"Valid keys: {', '.join(sorted(RequestOptions.__dataclass_fields__))}."
        )
    return _normalize_retry_fields(RequestOptions(**dict(options)))


def _normalize_retry_fields(options: RequestOptions) -> RequestOptions:
    retry_policy = (
        normalize_retry_policy(options.retry_policy, arg_name="retry_policy")
        if is_given(options.retry_policy)
        else None
    )
    if is_given(options.max_retries):
        if retry_policy is None:
            retry_policy = RetryPolicy(max_retries=options.max_retries)
        elif retry_policy.max_retries is not None:
            raise TypeError("`options.max_retries` and `options.retry_policy.max_retries` are " "mutually exclusive.")
        else:
            retry_policy = RetryPolicy(
                max_retries=options.max_retries,
                retry_streaming=retry_policy.retry_streaming,
            )
    if not is_given(options.retry_policy) and not is_given(options.max_retries):
        return options
    return replace(
        options,
        retry_policy=retry_policy,
        max_retries=not_given,
    )


def with_overrides(
    options: RequestOptionsLike,
    *,
    timeout: float | httpx.Timeout | None | NotGiven = not_given,
    extra_headers: Headers | NotGiven = not_given,
    extra_query: Query | NotGiven = not_given,
    extra_body: Mapping[str, Any] | NotGiven = not_given,
) -> RequestOptions:
    """Fold a method's trailing option kwargs into its ``options=`` argument.

    The trailing kwargs win, matching how the reference SDKs describe them
    ("the extra values given here take precedence").

    Args:
        options: Existing per-request options, given as a ``RequestOptions``, a mapping of option names, or ``None``.
        timeout: Replacement request timeout; a plain number is in seconds, and ``None`` disables the timeout.
        extra_headers: Headers to send in addition to the client's defaults for this request.
        extra_query: Query-string parameters to add to this request.
        extra_body: Values to merge into the JSON request body.

    Returns:
        The normalized options with every argument that was given applied on top.
    """
    base = normalize_options(options)
    overrides: dict[str, Any] = {
        k: v
        for k, v in (
            ("timeout", timeout),
            ("extra_headers", extra_headers),
            ("extra_query", extra_query),
            ("extra_body", extra_body),
        )
        if is_given(v)
    }
    return replace(base, **overrides) if overrides else base


def with_sdk_operation(options: RequestOptionsLike, operation: str) -> RequestOptions:
    """Set the semantic operation unless an outer SDK wrapper already set it."""
    base = normalize_options(options)
    return base if is_given(base.sdk_operation) else replace(base, sdk_operation=operation)


__all__ = [
    "RequestOptions",
    "RequestOptionsLike",
    "normalize_options",
    "with_overrides",
    "with_sdk_operation",
]
