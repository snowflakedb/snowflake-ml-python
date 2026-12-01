"""Auth header composition for each authenticator."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from absl.testing import absltest, parameterized
from cortex_agent_test_support import CortexAgentTestCase

from snowflake.cortex.agents import (
    CallableAuth,
    KeyPairJwtAuth,
    OAuthAuth,
    PatAuth,
    SnowflakeSessionTokenAuth,
    SnowflakeTokenAuth,
)
from snowflake.cortex.agents.auth import coerce_authenticator


class TestPatAuth(CortexAgentTestCase):
    def test_emits_bearer_and_pat_token_type(self) -> None:
        self.assertEqual(
            PatAuth("t123").get_auth_headers(),
            {
                "Authorization": "Bearer t123",
                "X-Snowflake-Authorization-Token-Type": "PROGRAMMATIC_ACCESS_TOKEN",
            },
        )

    def test_accepts_a_callable_for_rotated_tokens(self) -> None:
        calls = iter(["a", "b"])
        auth = PatAuth(lambda: next(calls))
        self.assertEqual(auth.get_auth_headers()["Authorization"], "Bearer a")
        self.assertEqual(auth.get_auth_headers()["Authorization"], "Bearer b")


class TestOAuthAuth(CortexAgentTestCase):
    def test_emits_bearer_and_oauth_token_type(self) -> None:
        self.assertEqual(
            OAuthAuth("oauth-tok").get_auth_headers(),
            {
                "Authorization": "Bearer oauth-tok",
                "X-Snowflake-Authorization-Token-Type": "OAUTH",
            },
        )

    def test_invokes_callable_on_every_call(self) -> None:
        calls = 0

        def mint() -> str:
            nonlocal calls
            calls += 1
            return f"tok-{calls}"

        auth = OAuthAuth(mint)
        self.assertEqual(auth.get_auth_headers()["Authorization"], "Bearer tok-1")
        self.assertEqual(auth.get_auth_headers()["Authorization"], "Bearer tok-2")
        self.assertEqual(calls, 2)


class TestKeyPairJwtAuth(CortexAgentTestCase):
    def test_emits_keypair_jwt_token_type(self) -> None:
        headers = KeyPairJwtAuth(lambda: "signed.jwt").get_auth_headers()
        self.assertEqual(headers["X-Snowflake-Authorization-Token-Type"], "KEYPAIR_JWT")
        self.assertEqual(headers["Authorization"], "Bearer signed.jwt")


class TestCallableAuth(CortexAgentTestCase):
    def test_defaults_token_type_to_pat(self) -> None:
        headers = CallableAuth(lambda: "abc").get_auth_headers()
        self.assertEqual(headers["X-Snowflake-Authorization-Token-Type"], "PROGRAMMATIC_ACCESS_TOKEN")

    def test_honors_an_explicit_token_type_override(self) -> None:
        headers = CallableAuth(lambda: "abc", "KEYPAIR_JWT").get_auth_headers()
        self.assertEqual(headers["X-Snowflake-Authorization-Token-Type"], "KEYPAIR_JWT")


class TestSnowflakeSessionTokenAuth(CortexAgentTestCase):
    def test_emits_snowflake_token_style_with_no_token_type_header(self) -> None:
        headers = SnowflakeSessionTokenAuth("sess-abc").get_auth_headers()
        self.assertEqual(headers, {"Authorization": 'Snowflake Token="sess-abc"'})
        self.assertNotIn("X-Snowflake-Authorization-Token-Type", headers)

    def test_callable_re_reads_on_every_request(self) -> None:
        n = 0

        def rotate() -> str:
            nonlocal n
            n += 1
            return f"rot-{n}"

        auth = SnowflakeSessionTokenAuth(rotate)
        self.assertEqual(auth.get_auth_headers()["Authorization"], 'Snowflake Token="rot-1"')
        self.assertEqual(auth.get_auth_headers()["Authorization"], 'Snowflake Token="rot-2"')


class TestSnowflakeTokenAuthBase(CortexAgentTestCase):
    def test_subclasses_inherit_header_composition(self) -> None:
        class MyJwt(SnowflakeTokenAuth):
            token_type = "SNOWFLAKE_JWT"

            def get_token(self) -> str:
                return "custom-jwt"

        self.assertEqual(
            MyJwt().get_auth_headers(),
            {
                "Authorization": "Bearer custom-jwt",
                "X-Snowflake-Authorization-Token-Type": "SNOWFLAKE_JWT",
            },
        )


class TestCoerceAuthenticator(CortexAgentTestCase):
    def test_string_becomes_pat_auth(self) -> None:
        auth = coerce_authenticator("pat-1")
        self.assertIsInstance(auth, PatAuth)

    def test_callable_becomes_callable_auth(self) -> None:
        auth = coerce_authenticator(lambda: "tok")
        self.assertIsInstance(auth, CallableAuth)
        self.assertEqual(auth.get_auth_headers()["Authorization"], "Bearer tok")

    def test_header_protocol_object_passes_through(self) -> None:
        sentinel = PatAuth("x")
        self.assertIs(coerce_authenticator(sentinel), sentinel)

    def test_legacy_get_token_object_is_adapted(self) -> None:
        class Legacy:
            token_type = "OAUTH"

            def get_token(self) -> str:
                return "legacy-tok"

        headers = coerce_authenticator(Legacy()).get_auth_headers()  # type: ignore[arg-type]
        self.assertEqual(
            headers,
            {
                "Authorization": "Bearer legacy-tok",
                "X-Snowflake-Authorization-Token-Type": "OAUTH",
            },
        )

    def test_rejects_an_unusable_value(self) -> None:
        with self.assertRaisesRegex(TypeError, "auth must be"):
            coerce_authenticator(object())  # type: ignore[arg-type]


class CredentialEnumerationTest(CortexAgentTestCase):
    @parameterized.parameters(  # type: ignore[misc]
        PatAuth,
        OAuthAuth,
        KeyPairJwtAuth,
        SnowflakeSessionTokenAuth,
        lambda token: CallableAuth(lambda: token),
    )
    def test_builtin_credentials_are_not_enumerable(self, factory: Callable[[str], Any]) -> None:
        token = "fake-credential-enumeration-canary"
        auth = factory(token)
        self.assertNotIn(token, repr(auth))
        self.assertFalse(hasattr(auth, "__dict__"))
        with self.assertRaises(TypeError):
            vars(auth)
        self.assertIn(token, auth.get_auth_headers()["Authorization"])

    def test_legacy_adapter_does_not_enumerate_inner_authenticator(self) -> None:
        class Legacy:
            token_type = "OAUTH"

            def get_token(self) -> str:
                return "fake-legacy-canary"

        auth = coerce_authenticator(Legacy())  # type: ignore[arg-type]
        self.assertFalse(hasattr(auth, "__dict__"))
        self.assertNotIn("fake-legacy-canary", repr(auth))
        self.assertEqual(auth.get_auth_headers()["Authorization"], "Bearer fake-legacy-canary")


if __name__ == "__main__":
    absltest.main()
