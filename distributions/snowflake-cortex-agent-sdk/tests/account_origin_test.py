"""Account selectors must not change the destination that receives authorization."""

from urllib.parse import urlsplit

import httpx
from absl.testing import absltest, parameterized
from cortex_agent_test_support import (
    CortexAgentTestCase,
    RecordingTransport,
    json_response,
)

from snowflake.cortex.agents import CortexAgentError
from snowflake.cortex.agents.api import AsyncCortexAgentClient, CortexAgentClient

INVALID_ACCOUNTS = [
    "invalid.example/path#",
    "user@invalid.example",
    "account:443",
    "account\\path",
    "account?query",
    "account#fragment",
    "account%2fpath",
    "account%40host",
    "account%23fragment",
    " account",
    "account ",
    "account\n",
    "account\t",
    "account\x00",
    "a..b",
    ".account",
    "account.",
    "-account",
    "account-",
    "snowflaké",
    "a" * 64,
    ".".join(["a" * 63] * 5),
]


class AccountOriginTest(CortexAgentTestCase):
    @parameterized.product(  # type: ignore[misc]
        client_type=[CortexAgentClient, AsyncCortexAgentClient],
        account=INVALID_ACCOUNTS,
    )
    def test_rejects_invalid_account_before_auth(
        self, client_type: type[CortexAgentClient] | type[AsyncCortexAgentClient], account: str
    ) -> None:
        auth_calls: list[bool] = []

        def record_auth() -> str:
            auth_calls.append(True)
            return "test-token"

        with self.assertRaisesRegex(CortexAgentError, "account identifier"):
            client_type(account=account, auth=record_auth)
        self.assertEqual(auth_calls, [])

    @parameterized.parameters(  # type: ignore[misc]
        "org-account",
        "org_account",
        "xy12345.us-west-2.aws",
        "snowpilot_test.preprod6.us-west-2.aws",
        "ORG_ACCOUNT",
    )
    def test_complete_derived_destination(self, account: str) -> None:
        transport = RecordingTransport([json_response({})])
        with CortexAgentClient(
            account=account, auth="test-token", http_client=httpx.Client(transport=transport)
        ) as client:
            client.request("GET", "/api/v2/cortex/threads")
        destination = urlsplit(str(transport.requests[0].url))
        self.assertEqual(destination.scheme, "https")
        self.assertEqual(destination.hostname, account.replace("_", "-").lower() + ".snowflakecomputing.com")
        self.assertIsNone(destination.username)
        self.assertIsNone(destination.password)
        self.assertIsNone(destination.port)
        self.assertEqual(destination.path, "/api/v2/cortex/threads")
        self.assertEqual(destination.query, "")
        self.assertEqual(destination.fragment, "")

    def test_explicit_origin_is_independent_of_ignored_account(self) -> None:
        transport = RecordingTransport([json_response({})])
        with CortexAgentClient(
            account="ignored/path#",
            base_url="https://explicit.example",
            auth="test-token",
            http_client=httpx.Client(transport=transport),
        ) as client:
            client.request("GET", "/foo")
        self.assertEqual(str(transport.requests[0].url), "https://explicit.example/foo")


if __name__ == "__main__":
    absltest.main()
