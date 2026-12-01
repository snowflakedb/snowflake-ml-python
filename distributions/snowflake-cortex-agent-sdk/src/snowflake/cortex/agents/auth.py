"""Authentication providers.

An authenticator produces the request headers used to authenticate a Cortex
Agent API call. ``get_auth_headers()`` is the primitive the client calls, once
per attempt — so a callable-backed authenticator picks up refreshed tokens
without the client needing to know.

For the common Snowflake token-type flow (PAT, OAuth, JWT), subclass
:class:`SnowflakeTokenAuth`: set ``token_type`` and implement ``get_token()``,
and the base builds ``Authorization: Bearer <token>`` plus
``X-Snowflake-Authorization-Token-Type``.

For the legacy ``Authorization: Snowflake Token="..."`` style used by
``snowflake-connector-python`` session tokens, use
:class:`SnowflakeSessionTokenAuth`, which sends no token-type header.

    from snowflake.cortex.agents.auth import CallableAuth, OAuthAuth, PatAuth

    PatAuth("<pat>")                                # static PAT
    OAuthAuth(lambda: refresh_my_token())           # refreshed per request
    CallableAuth(read_token_from_disk)              # PAT obtained lazily
"""

from __future__ import annotations

import abc
from collections.abc import Callable
from typing import Literal, Protocol, runtime_checkable

SnowflakeTokenType = Literal[
    "PROGRAMMATIC_ACCESS_TOKEN",
    "KEYPAIR_JWT",
    "OAUTH",
    "SNOWFLAKE_JWT",
]

#: Either a fixed token or a zero-arg callable that returns one. Callables are
#: invoked on every request, so token refresh is picked up automatically.
TokenSource = str | Callable[[], str]


@runtime_checkable
class Authenticator(Protocol):
    """Anything that can produce auth headers for a request."""

    def get_auth_headers(self) -> dict[str, str]:
        ...


@runtime_checkable
class TokenAuthenticator(Protocol):
    """Legacy protocol: a token plus its Snowflake token type.

    Objects implementing only this are still accepted by
    :class:`~snowflake.cortex.agents.client.CortexAgentClient` — they are adapted to
    the header-based protocol internally.
    """

    token_type: SnowflakeTokenType

    def get_token(self) -> str:
        ...


def _resolve(source: TokenSource) -> str:
    return source() if callable(source) else source


class SnowflakeTokenAuth(abc.ABC):
    """Base for the "Bearer + token-type header" flow.

    Subclasses supply :attr:`token_type` and :meth:`get_token`.
    """

    __slots__ = ()

    token_type: SnowflakeTokenType

    @abc.abstractmethod
    def get_token(self) -> str:
        """Return the token to send. Called once per request attempt."""

    def get_auth_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.get_token()}",
            "X-Snowflake-Authorization-Token-Type": self.token_type,
        }

    def __repr__(self) -> str:
        """Never renders the token.

        The default dataclass-ish repr would be safe here too, but an explicit
        one stops a future field from leaking into a log line or a traceback.

        Returns:
            A representation that shows the token as ``'***'`` along with the token type.
        """
        return f"{type(self).__name__}(token='***', token_type={self.token_type!r})"


class PatAuth(SnowflakeTokenAuth):
    """Programmatic Access Token authenticator.

    Accepts a static string or a callable for lazily-read / rotated tokens.
    """

    __slots__ = ("_token",)

    token_type: SnowflakeTokenType = "PROGRAMMATIC_ACCESS_TOKEN"

    def __init__(self, token: TokenSource) -> None:
        self._token = token

    def get_token(self) -> str:
        return _resolve(self._token)


class OAuthAuth(SnowflakeTokenAuth):
    """OAuth access-token authenticator.

    Sends ``Authorization: Bearer <token>`` plus
    ``X-Snowflake-Authorization-Token-Type: OAUTH``. Use with tokens from an
    external IdP (External OAuth) or Snowflake's own OAuth server.

    Pass a static string when the token outlives the process, or a callable
    when it needs periodic refresh — the callable runs on every request so a
    refreshed token is picked up automatically.
    """

    __slots__ = ("_source",)

    token_type: SnowflakeTokenType = "OAUTH"

    def __init__(self, source: TokenSource) -> None:
        self._source = source

    def get_token(self) -> str:
        return _resolve(self._source)


class KeyPairJwtAuth(SnowflakeTokenAuth):
    """Key-pair JWT authenticator.

    The SDK does not sign JWTs — pass a callable that returns a currently-valid
    signed JWT (for example from
    ``snowflake.connector.auth.AuthByKeyPair``), and it is re-invoked on every
    request so expiry is handled by your own signer.
    """

    __slots__ = ("_source",)

    token_type: SnowflakeTokenType = "KEYPAIR_JWT"

    def __init__(self, source: TokenSource) -> None:
        self._source = source

    def get_token(self) -> str:
        return _resolve(self._source)


class CallableAuth(SnowflakeTokenAuth):
    """Generic callable form of :class:`SnowflakeTokenAuth`.

    Defaults to the PAT token type; pass ``token_type`` for OAuth/JWT tokens
    obtained lazily.
    """

    __slots__ = ("_fn", "token_type")

    def __init__(
        self,
        fn: Callable[[], str],
        token_type: SnowflakeTokenType = "PROGRAMMATIC_ACCESS_TOKEN",
    ) -> None:
        self._fn = fn
        self.token_type = token_type

    def get_token(self) -> str:
        return self._fn()


class SnowflakeSessionTokenAuth:
    """Snowflake **session token** authenticator.

    Sends ``Authorization: Snowflake Token="<token>"`` with no token-type
    header. This is the style used by ``snowflake-connector-python``
    connections (post-connect, ``conn.rest.token``), distinct from the
    PAT/OAuth bearer flow.

    Prefer the callable form so token renewal inside the connector is picked
    up automatically::

        SnowflakeSessionTokenAuth(lambda: conn.rest.token)
    """

    __slots__ = ("_source",)

    def __init__(self, source: TokenSource) -> None:
        self._source = source

    def get_token(self) -> str:
        return _resolve(self._source)

    def get_auth_headers(self) -> dict[str, str]:
        return {"Authorization": f'Snowflake Token="{self.get_token()}"'}

    def __repr__(self) -> str:
        """Never renders the token."""
        return f"{type(self).__name__}(token='***')"


class _TokenAuthAdapter:
    """Adapts a legacy ``get_token()``/``token_type`` object to the header protocol."""

    __slots__ = ("_inner",)

    def __init__(self, inner: TokenAuthenticator) -> None:
        self._inner = inner

    def __repr__(self) -> str:
        return f"_TokenAuthAdapter(inner={type(self._inner).__name__})"

    def get_auth_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._inner.get_token()}",
            "X-Snowflake-Authorization-Token-Type": self._inner.token_type,
        }


def coerce_authenticator(auth: str | Callable[[], str] | Authenticator) -> Authenticator:
    """Normalize the ``auth=`` argument accepted by the client.

    * ``str`` -> :class:`PatAuth`
    * zero-arg callable -> :class:`CallableAuth` (PAT token type)
    * object with ``get_auth_headers()`` -> used as-is
    * object with ``get_token()`` + ``token_type`` -> wrapped

    Args:
        auth: PAT string, zero-argument callable returning a token, or an authenticator-like object.

    Returns:
        An ``Authenticator`` that produces the authorization headers for ``auth``.

    Raises:
        TypeError: If ``auth`` is none of the supported forms.
    """
    if isinstance(auth, str):
        return PatAuth(auth)
    if hasattr(auth, "get_auth_headers"):
        return auth
    if hasattr(auth, "get_token") and hasattr(auth, "token_type"):
        return _TokenAuthAdapter(auth)
    if callable(auth):
        return CallableAuth(auth)
    raise TypeError(
        "auth must be a PAT string, a zero-arg callable returning a token, or an "
        "object implementing get_auth_headers()."
    )


__all__ = [
    "Authenticator",
    "CallableAuth",
    "KeyPairJwtAuth",
    "OAuthAuth",
    "PatAuth",
    "SnowflakeSessionTokenAuth",
    "SnowflakeTokenAuth",
    "SnowflakeTokenType",
    "TokenAuthenticator",
    "TokenSource",
    "coerce_authenticator",
]
