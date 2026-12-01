"""Tunables shared by the sync and async clients.

The values match the `anthropic` and `openai` Python SDKs, which have converged on
them across several major versions. See
``internal_docs/PYTHON_SDK_CONVENTIONS.md`` for the comparison.
"""

from __future__ import annotations

from typing import Final

import httpx

#: Ten minutes total, five seconds to connect. Agent runs that call tools
#: routinely take more than a minute, so a short total timeout produces spurious
#: ``APITimeoutError``s; a short *connect* timeout still fails fast on a bad host.
DEFAULT_TIMEOUT: Final = httpx.Timeout(600.0, connect=5.0)

#: Max gap between SSE chunks before a stream fails. Matches the 10-minute
#: total timeout: long enough for a quiet tool call, short enough that a dead
#: socket does not wait forever. Pass ``stream_read_timeout=None`` to disable.
DEFAULT_STREAM_READ_TIMEOUT: Final = 600.0

DEFAULT_MAX_RETRIES: Final = 2

#: First retry delay, doubled per attempt up to :data:`MAX_RETRY_DELAY`.
INITIAL_RETRY_DELAY: Final = 0.5

#: Ceiling for computed backoff. Without it, ``max_retries=10`` ends in a
#: ~512-second sleep.
MAX_RETRY_DELAY: Final = 8.0

#: A ``Retry-After`` longer than this is ignored in favour of normal backoff. A
#: server answering ``Retry-After: 86400`` should not park the caller for a day.
MAX_RETRY_AFTER_DELAY: Final = 60.0

#: Statuses retried on a replayable request: request timeout, lock timeout,
#: and anything 5xx (except :data:`GATEWAY_FORWARDED_STATUSES` on a
#: non-idempotent or streaming request).
RETRY_STATUSES: Final[frozenset[int]] = frozenset({408, 409})

#: Statuses that mean the request was refused before it was handled: the
#: ingress shedding load (503) or rate limiting (429). Re-sending cannot
#: duplicate a run, so these are retried for every method, streaming included
#: (``agent:run`` is a streaming POST). Matches the Cortex Code CLI's
#: ``isLoadShedStatus``.
LOAD_SHED_STATUSES: Final[frozenset[int]] = frozenset({429, 503})

#: Gateway errors after which the request may already have been forwarded
#: upstream. Replaying a non-idempotent or streaming request could start a
#: duplicate run, so these are retried only for idempotent, non-streaming calls.
GATEWAY_FORWARDED_STATUSES: Final[frozenset[int]] = frozenset({502, 504})

#: First backoff after a load-shed status. The server is overloaded, so the SDK
#: waits longer than for other failures; 3 s then 6 s matches the CLI's
#: ``CONNECT_RETRY_DELAYS_MS``.
LOAD_SHED_INITIAL_RETRY_DELAY: Final = 3.0

#: Header a server can use to override the retry policy either way.
SHOULD_RETRY_HEADER: Final = "x-should-retry"

#: Snowflake's request-correlation header, echoed on every response.
REQUEST_ID_HEADER: Final = "x-snowflake-request-id"

__all__ = [
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_TIMEOUT",
    "GATEWAY_FORWARDED_STATUSES",
    "INITIAL_RETRY_DELAY",
    "LOAD_SHED_INITIAL_RETRY_DELAY",
    "LOAD_SHED_STATUSES",
    "MAX_RETRY_AFTER_DELAY",
    "MAX_RETRY_DELAY",
    "REQUEST_ID_HEADER",
    "RETRY_STATUSES",
    "SHOULD_RETRY_HEADER",
]
