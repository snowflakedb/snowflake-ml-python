"""Sentinels and small type aliases.

Mirrors the `anthropic` / `openai` SDKs, so code written against either reads the
same way here.

``not_given`` distinguishes "the caller did not pass this" from "the caller passed
``None``", which matters whenever ``None`` is itself meaningful — a timeout of
``None`` means *no timeout*, not *use the default*.

``omit`` drops a header the SDK would otherwise set.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, TypeGuard, TypeVar

_T = TypeVar("_T")

#: A query-parameter mapping. Values are stringified; ``None`` drops the key.
Query = Mapping[str, Any]

#: A JSON request body.
Body = Any


class NotGiven:
    """Sentinel for "argument not supplied".

    For parameters where ``None`` is meaningful, this separates the two cases::

        def run(timeout: float | None | NotGiven = not_given): ...

        run(timeout=5)     # 5 second timeout
        run(timeout=None)  # no timeout at all
        run()              # whatever the client default is

    Falsy, so ``if not timeout`` behaves as you would expect.
    """

    def __bool__(self) -> Literal[False]:
        return False

    def __repr__(self) -> str:
        return "NOT_GIVEN"


#: The singleton. Both spellings exist because both reference SDKs export both.
not_given = NotGiven()
NOT_GIVEN = not_given


class Omit:
    """Sentinel for "drop this header entirely".

    The SDK sets ``Accept`` and ``Content-Type`` itself. Passing a replacement
    value overrides them; passing ``omit`` removes them::

        client.agent.run(body, extra_headers={"Accept": omit})
    """

    def __bool__(self) -> Literal[False]:
        return False

    def __repr__(self) -> str:
        return "omit"


omit = Omit()

#: Header values may be ``omit`` to remove a header the SDK would otherwise send.
Headers = Mapping[str, str | Omit]


def is_given(value: _T | NotGiven) -> TypeGuard[_T]:
    """``False`` only for :data:`not_given` — unlike ``bool(value)``."""
    return not isinstance(value, NotGiven)


def given_or(value: _T | NotGiven, fallback: _T) -> _T:
    """``value`` unless it is :data:`not_given`, in which case ``fallback``."""
    return fallback if isinstance(value, NotGiven) else value


__all__ = [
    "NOT_GIVEN",
    "Body",
    "Headers",
    "NotGiven",
    "Omit",
    "Query",
    "given_or",
    "is_given",
    "not_given",
    "omit",
]
