"""Conventions adopted from the `anthropic` / `openai` SDKs.

See ``internal_docs/PYTHON_SDK_CONVENTIONS.md`` for what each one is and why.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx
from absl.testing import absltest, parameterized
from cortex_agent_test_support import (
    CortexAgentTestCase,
    json_response,
    make_async_client,
    make_client,
    run_async,
    sse_response,
)

from snowflake.cortex.agents import (
    APIStatusError,
    CallableAuth,
    CortexAgentAPIError,
    CortexAgentError,
    KeyPairJwtAuth,
    OAuthAuth,
    PatAuth,
    RequestOptions,
    SnowflakeSessionTokenAuth,
    __version__,
)
from snowflake.cortex.agents._base_client import _parse_retry_after
from snowflake.cortex.agents._constants import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_TIMEOUT,
    MAX_RETRY_AFTER_DELAY,
    MAX_RETRY_DELAY,
)
from snowflake.cortex.agents.api import (
    APIResponse,
    AsyncCortexAgentClient,
    CortexAgentClient,
    NotGiven,
    not_given,
    omit,
)

BASE_URL_CASES = json.loads((Path(__file__).resolve().parent / "fixtures/base-url-cases.json").read_text())


def _base_url_case_name(index: int, url: str) -> str:
    """A unique test-name suffix; raw URLs contain spaces, newlines, and punctuation."""
    return f"{index}_{re.sub(r'[^0-9A-Za-z]+', '_', url).strip('_')}"


class TestSentinels(CortexAgentTestCase):
    def test_not_given_is_falsy_and_reprs_readably(self) -> None:
        self.assertIs(bool(not_given), False)
        self.assertEqual(repr(not_given), "NOT_GIVEN")

    def test_omit_is_falsy(self) -> None:
        self.assertIs(bool(omit), False)
        self.assertEqual(repr(omit), "omit")

    def test_an_explicit_none_timeout_means_no_timeout(self) -> None:
        client, transport = make_client([json_response({})], timeout=30.0)
        client.request("GET", "/foo", options={"timeout": None})
        self.assertEqual(
            transport.requests[0].extensions["timeout"],
            {
                "connect": None,
                "pool": None,
                "read": None,
                "write": None,
            },
        )

    def test_an_omitted_timeout_uses_the_client_default(self) -> None:
        client, transport = make_client([json_response({})], timeout=30.0)
        client.request("GET", "/foo")
        self.assertEqual(transport.requests[0].extensions["timeout"]["read"], 30.0)

    def test_omit_drops_a_header_the_sdk_would_send(self) -> None:
        # httpx substitutes its own `accept: */*` once ours is gone, so the
        # assertion is that the SDK's value is no longer there.
        client, transport = make_client([json_response({}), json_response({})])
        client.request("GET", "/foo")
        self.assertEqual(transport.requests[0].headers["accept"], "application/json")

        # The low-level request() takes the options bag; resource methods also
        # accept extra_headers= directly.
        client.request("GET", "/foo", options={"extra_headers": {"Accept": omit}})
        self.assertNotEqual(transport.requests[1].headers["accept"], "application/json")

    def test_omit_works_through_a_resource_methods_extra_headers(self) -> None:
        client, transport = make_client([sse_response([])])
        client.agent.stream({"messages": []}, extra_headers={"Accept": omit}).until_done()
        self.assertNotEqual(transport.requests[0].headers["accept"], "text/event-stream")

    def test_is_given_distinguishes_none_from_not_given(self) -> None:
        from snowflake.cortex.agents._types import is_given

        self.assertIs(is_given(None), True)
        self.assertIs(is_given(not_given), False)
        self.assertIs(is_given(NotGiven()), False)


class TestDefaults(CortexAgentTestCase):
    def test_default_timeout_is_ten_minutes_with_a_short_connect(self) -> None:
        self.assertEqual(DEFAULT_TIMEOUT.read, 600.0)
        self.assertEqual(DEFAULT_TIMEOUT.connect, 5.0)

    def test_default_max_retries_is_two(self) -> None:
        self.assertEqual(DEFAULT_MAX_RETRIES, 2)
        client, _ = make_client([json_response({})])
        self.assertEqual(client.max_retries, 2)

    def test_the_client_default_timeout_is_applied(self) -> None:
        client, transport = make_client([json_response({})])
        client.request("GET", "/foo")
        self.assertEqual(transport.requests[0].extensions["timeout"]["read"], 600.0)

    def test_a_stream_defaults_to_a_ten_minute_read_timeout(self) -> None:
        client, transport = make_client([sse_response([])])
        client.agent.stream({"messages": []}).until_done()
        timeout = transport.requests[0].extensions["timeout"]
        self.assertEqual(timeout["read"], 600.0)
        self.assertEqual(timeout["connect"], 5.0)

    def test_stream_read_timeout_none_waits_indefinitely(self) -> None:
        client, transport = make_client([sse_response([])])
        client.agent.stream({"messages": []}, options={"stream_read_timeout": None}).until_done()
        self.assertIsNone(transport.requests[0].extensions["timeout"]["read"])

    def test_stream_read_timeout_caps_the_gap_between_chunks(self) -> None:
        client, transport = make_client([sse_response([])])
        client.agent.stream({"messages": []}, options={"stream_read_timeout": 12.0}).until_done()
        self.assertEqual(transport.requests[0].extensions["timeout"]["read"], 12.0)


class TestIdentifyingHeaders(CortexAgentTestCase):
    def test_sends_a_user_agent_naming_the_sdk_and_version(self) -> None:
        client, transport = make_client([json_response({})])
        client.request("GET", "/foo")
        self.assertEqual(transport.requests[0].headers["user-agent"], f"cortex-agent-sdk-python/{__version__}")

    def test_sends_platform_headers(self) -> None:
        client, transport = make_client([json_response({})])
        client.request("GET", "/foo")
        headers = transport.requests[0].headers
        self.assertEqual(headers["x-cortex-agent-sdk-lang"], "python")
        self.assertEqual(headers["x-cortex-agent-sdk-version"], __version__)
        for key in ("os", "arch", "runtime", "runtime-version"):
            self.assertTrue(headers[f"x-cortex-agent-sdk-{key}"])

    def test_does_not_borrow_the_stainless_namespace(self) -> None:
        client, transport = make_client([json_response({})])
        client.request("GET", "/foo")
        self.assertFalse(any(k.lower().startswith("x-stainless") for k in transport.requests[0].headers))

    def test_the_async_client_sends_the_same_headers(self) -> None:
        async def go() -> str:
            client, transport = make_async_client([json_response({})])
            await client.request("GET", "/foo")
            return transport.requests[0].headers["user-agent"]

        self.assertEqual(run_async(go()), f"cortex-agent-sdk-python/{__version__}")

    def test_semantic_operation_is_stamped(self) -> None:
        client, transport = make_client([json_response({"thread_id": "1"})])
        client.threads.create()
        headers = transport.requests[0].headers
        self.assertEqual(headers["user-agent"], f"cortex-agent-sdk-python/{__version__}")
        self.assertEqual(headers["x-cortex-agent-sdk-surface"], "agent")
        self.assertEqual(headers["x-cortex-agent-sdk-operation"], "threads.create")

    def test_partner_application_becomes_user_agent_only(self) -> None:
        client, transport = make_client(
            [json_response({})],
            partner_application="PartnerName_ToolName",
        )
        client.request("GET", "/foo")
        headers = transport.requests[0].headers
        self.assertEqual(headers["user-agent"], "PartnerName_ToolName")
        self.assertNotIn("x-snowflake-application", headers)

    @parameterized.parameters("", "partner\r\nspoof")  # type: ignore[misc]
    def test_rejects_an_unsafe_partner_application(self, value: str) -> None:
        with self.assertRaises(CortexAgentError):
            make_client([json_response({})], partner_application=value)

    def test_rejects_a_conflicting_user_agent(self) -> None:
        with self.assertRaisesRegex(CortexAgentError, "conflicting"):
            make_client(
                [json_response({})],
                partner_application="partner",
                default_headers={"User-Agent": "different"},
            )


class TestRetryAfterParsing(CortexAgentTestCase):
    @parameterized.parameters(  # type: ignore[misc]
        ({"retry-after-ms": "1500"}, 1.5),
        ({"retry-after": "3"}, 3.0),
        ({"retry-after": "2.5"}, 2.5),
        # retry-after-ms wins: it is more precise.
        ({"retry-after-ms": "250", "retry-after": "9"}, 0.25),
        ({}, None),
        ({"retry-after": "not-a-number"}, None),
    )
    def test_parses_the_precise_header_first(self, headers: dict[str, str], expected: float | None) -> None:
        self.assertEqual(_parse_retry_after(httpx.Headers(headers)), expected)

    def test_parses_an_http_date(self) -> None:
        # A date in the past yields a negative delay, which the caller then ignores.
        value = _parse_retry_after(httpx.Headers({"retry-after": "Wed, 21 Oct 2015 07:28:00 GMT"}))
        self.assertIsNotNone(value)
        self.assertLess(value, 0)


class TestRetryTiming(CortexAgentTestCase):
    def test_honours_a_sane_retry_after(self) -> None:
        client, _ = make_client([json_response({})])
        response = httpx.Response(429, headers={"retry-after": "3"})
        self.assertEqual(client._retry_delay(0, response), 3.0)

    def test_ignores_an_absurd_retry_after(self) -> None:
        """A `Retry-After: 86400` must not park the caller for a day."""
        client, _ = make_client([json_response({})])
        response = httpx.Response(429, headers={"retry-after": "86400"})
        delay = client._retry_delay(0, response)
        self.assertLessEqual(delay, MAX_RETRY_DELAY)
        self.assertLess(MAX_RETRY_AFTER_DELAY, 86400)

    def test_ignores_a_negative_retry_after(self) -> None:
        client, _ = make_client([json_response({})])
        response = httpx.Response(429, headers={"retry-after": "-5"})
        self.assertLessEqual(client._retry_delay(0, response), MAX_RETRY_DELAY)

    def test_backoff_is_capped(self) -> None:
        client, _ = make_client([json_response({})])
        self.assertLessEqual(client._retry_delay(20, None), MAX_RETRY_DELAY)

    def test_jitter_only_ever_shortens_the_wait(self) -> None:
        client, _ = make_client([json_response({})])
        # attempt 0 is nominally 0.5s; jitter multiplies by (0.75, 1.0].
        delays = [client._retry_delay(0, None) for _ in range(50)]
        self.assertTrue(all(0.375 <= d <= 0.5 for d in delays))


class TestShouldRetryHeader(CortexAgentTestCase):
    def test_x_should_retry_false_suppresses_a_retry_on_a_5xx(self) -> None:
        client, transport = make_client(
            [json_response({"message": "terminal"}, status=500, **{"x-should-retry": "false"})],
            max_retries=3,
        )
        with self.assertRaises(CortexAgentAPIError):
            client.request("GET", "/foo")
        self.assertEqual(transport.call_count, 1)

    def test_x_should_retry_true_forces_a_retry_on_a_400(self) -> None:
        client, transport = make_client(
            [
                json_response({"message": "transient"}, status=400, **{"x-should-retry": "true"}),
                json_response({"ok": True}),
            ],
            max_retries=2,
        )
        self.assertEqual(client.request("GET", "/foo"), {"ok": True})
        self.assertEqual(transport.call_count, 2)


class TestCopyAndWithOptions(CortexAgentTestCase):
    def test_with_options_overrides_a_single_setting(self) -> None:
        client, _ = make_client([json_response({})], max_retries=5)
        derived = client.with_options(max_retries=0)
        self.assertEqual(derived.max_retries, 0)
        self.assertEqual(client.max_retries, 5)

    def test_derived_clients_share_the_transport(self) -> None:
        client, transport = make_client([json_response({}), json_response({})])
        client.with_options(timeout=1.0).request("GET", "/foo")
        self.assertEqual(transport.call_count, 1)

    def test_default_headers_merge_over_the_current_defaults(self) -> None:
        client, transport = make_client([json_response({})], default_headers={"X-A": "1"})
        client.with_options(default_headers={"X-B": "2"}).request("GET", "/foo")
        headers = transport.requests[0].headers
        self.assertEqual(headers["x-a"], "1")
        self.assertEqual(headers["x-b"], "2")

    def test_set_default_headers_replaces_them(self) -> None:
        client, transport = make_client([json_response({})], default_headers={"X-A": "1"})
        client.with_options(set_default_headers={"X-B": "2"}).request("GET", "/foo")
        headers = transport.requests[0].headers
        self.assertNotIn("x-a", headers)
        self.assertEqual(headers["x-b"], "2")

    def test_passing_both_header_forms_is_an_error(self) -> None:
        client, _ = make_client([json_response({})])
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            client.with_options(default_headers={"a": "1"}, set_default_headers={"b": "2"})

    def test_query_defaults_merge_and_replace_the_same_way(self) -> None:
        client, transport = make_client([json_response({}), json_response({})], default_query={"a": "1"})
        client.with_options(default_query={"b": "2"}).request("GET", "/foo")
        client.with_options(set_default_query={"c": "3"}).request("GET", "/foo")
        self.assertIn("a=1", str(transport.requests[0].url))
        self.assertIn("b=2", str(transport.requests[0].url))
        self.assertNotIn("a=1", str(transport.requests[1].url))
        self.assertIn("c=3", str(transport.requests[1].url))

    def test_copy_is_the_same_method_as_with_options(self) -> None:
        self.assertIs(CortexAgentClient.with_options, CortexAgentClient.copy)

    def test_the_async_client_copies_too(self) -> None:
        client, _ = make_async_client([json_response({})], max_retries=5)
        self.assertEqual(client.with_options(max_retries=1).max_retries, 1)


class TestWithRawResponse(CortexAgentTestCase):
    def test_returns_an_api_response_instead_of_parsed_data(self) -> None:
        client, _ = make_client([json_response({"thread_id": 1}, status=200, **{"x-snowflake-request-id": "req-7"})])
        result = client.threads.with_raw_response.create()
        self.assertIsInstance(result, APIResponse)
        assert isinstance(result, APIResponse)
        self.assertEqual(result.response_body, {"thread_id": 1})
        self.assertEqual(result.request_id, "req-7")
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.headers["x-snowflake-request-id"], "req-7")

    def test_reports_how_many_retries_it_took(self) -> None:
        client, _ = make_client(
            [json_response({"message": "down"}, status=503), json_response({"ok": True})],
            max_retries=2,
        )
        list_result = client.threads.with_raw_response.list()
        assert isinstance(list_result, APIResponse)
        self.assertEqual(list_result.retries_taken, 1)

    def test_skips_the_page_wrapper_on_list(self) -> None:
        client, _ = make_client([json_response([{"thread_id": 1}])])
        result = client.threads.with_raw_response.list()
        self.assertIsInstance(result, APIResponse)
        assert isinstance(result, APIResponse)
        self.assertEqual(result.response_body, [{"thread_id": 1}])

    def test_skips_the_view_wrapper_on_a_non_streaming_run(self) -> None:
        client, _ = make_client([json_response({"role": "assistant", "content": []})])
        result = client.agent.with_raw_response.run({"messages": [], "stream": False})
        self.assertIsInstance(result, APIResponse)

    def test_the_plain_resource_is_unaffected(self) -> None:
        client, _ = make_client([json_response([{"thread_id": 1}])])
        self.assertNotIsInstance(client.threads.list(), APIResponse)

    def test_is_reachable_from_the_client(self) -> None:
        client, _ = make_client([json_response({"thread_id": 1})])
        self.assertIsInstance(client.with_raw_response.threads.create(), APIResponse)

    def test_covers_every_resource(self) -> None:
        client, _ = make_client([json_response({})])
        raw = client.with_raw_response
        for name in ("agent", "coding_agent", "runs", "threads", "feedback"):
            self.assertIs(getattr(raw, name)._raw, True)

    def test_the_async_client_has_it_too(self) -> None:
        async def go() -> APIResponse:
            client, _ = make_async_client([json_response({"thread_id": 1})])
            raw_result = await client.threads.with_raw_response.create()
            assert isinstance(raw_result, APIResponse)
            return raw_result

        self.assertIsInstance(run_async(go()), APIResponse)


class TestTrailingOptionKwargs(CortexAgentTestCase):
    def test_timeout_and_extras_are_accepted_positionally_after_the_body(self) -> None:
        client, transport = make_client([sse_response([])])
        client.agent.stream(
            {"messages": []},
            timeout=7.0,
            extra_headers={"X-Trace": "t"},
            extra_query={"region": "us-west-2"},
        ).until_done()
        request = transport.requests[0]
        self.assertEqual(request.headers["x-trace"], "t")
        self.assertIn("region=us-west-2", str(request.url))

    def test_extra_body_merges_into_the_payload(self) -> None:
        client, transport = make_client([sse_response([])])
        client.agent.stream({"messages": []}, extra_body={"experimental": {"Flag": True}}).until_done()
        self.assertEqual(json.loads(transport.requests[0].content)["experimental"], {"Flag": True})

    def test_trailing_kwargs_win_over_the_options_bag(self) -> None:
        client, transport = make_client([json_response({})])
        client.request("GET", "/foo")  # warm-up so the queue does not run dry
        from snowflake.cortex.agents._request_options import with_overrides

        merged = with_overrides(
            RequestOptions(extra_headers={"X": "from-options"}),
            extra_headers={"X": "from-kwarg"},
        )
        self.assertEqual(merged.extra_headers, {"X": "from-kwarg"})


class TestNamingAliases(CortexAgentTestCase):
    def test_api_status_error_is_the_status_error_base(self) -> None:
        self.assertIs(APIStatusError, CortexAgentAPIError)

    def test_stream_terminal_helpers_have_reference_sdk_aliases(self) -> None:
        from snowflake.cortex.agents.api import AgentRunStream

        self.assertIs(AgentRunStream.get_final_text, AgentRunStream.final_text)
        self.assertIs(AgentRunStream.get_final_message, AgentRunStream.final_message)
        self.assertIs(AgentRunStream.done, AgentRunStream.until_done)

    def test_background_run_keeps_the_typescript_name_as_an_alias(self) -> None:
        from snowflake.cortex.agents.api import AsyncRun, BackgroundRun

        self.assertIs(AsyncRun, BackgroundRun)


class TestTextStream(CortexAgentTestCase):
    def test_yields_only_text_deltas(self) -> None:
        client, _ = make_client(
            [
                sse_response(
                    [
                        ("response.thinking.delta", {"text": "ignored"}),
                        ("response.text.delta", {"text": "Hel"}),
                        ("response.text.delta", {"text": "lo"}),
                        ("response", {"content": []}),
                    ]
                )
            ]
        )
        self.assertEqual(list(client.agent.stream({"messages": []}).text_stream), ["Hel", "lo"])

    def test_thinking_stream_yields_only_thinking_deltas(self) -> None:
        client, _ = make_client(
            [
                sse_response(
                    [
                        ("response.thinking.delta", {"text": "hmm"}),
                        ("response.text.delta", {"text": "ignored"}),
                    ]
                )
            ]
        )
        self.assertEqual(list(client.agent.stream({"messages": []}).thinking_stream), ["hmm"])

    def test_skips_empty_deltas(self) -> None:
        client, _ = make_client([sse_response([("response.text.delta", {"text": ""}), ("response.text.delta", {})])])
        self.assertEqual(list(client.agent.stream({"messages": []}).text_stream), [])

    def test_the_stream_exposes_its_response(self) -> None:
        client, _ = make_client([sse_response([("response", {"content": []})])])
        stream = client.agent.stream({"messages": []})
        self.assertIsNone(stream.response)
        stream.until_done()
        response = stream.response
        self.assertIsNotNone(response)
        assert response is not None
        self.assertEqual(response.status_code, 200)


class TestIterPages(CortexAgentTestCase):
    def test_yields_each_page(self) -> None:
        client, _ = make_client(
            [
                json_response([{"thread_id": 5}, {"thread_id": 4}]),
                json_response([{"thread_id": 3}]),
            ]
        )
        pages = list(client.threads.list(page_size=2).iter_pages())
        self.assertEqual([len(p.data) for p in pages], [2, 1])

    def test_a_single_page_yields_once(self) -> None:
        client, transport = make_client([json_response([{"thread_id": 1}])])
        self.assertEqual(len(list(client.threads.list(page_size=10).iter_pages())), 1)
        self.assertEqual(transport.call_count, 1)


class TestBaseUrlMustBeHttps(CortexAgentTestCase):
    """Every request carries a credential in an Authorization header, so a
    plaintext endpoint would hand it to anyone on the network path."""

    @parameterized.parameters(  # type: ignore[misc]
        "http://myacct.snowflakecomputing.com",
        "http://10.0.0.5:8080",
        "http://evil.example.com",
    )
    def test_rejects_plaintext_http(self, base_url: str) -> None:
        with self.assertRaisesRegex(CortexAgentError, "must use https"):
            CortexAgentClient(base_url=base_url, auth="pat")

    @parameterized.parameters(  # type: ignore[misc]
        "http://localhost:8080",
        "http://127.0.0.1:2030",
        "http://[::1]:8082",
    )
    def test_allows_plaintext_for_local_development(self, base_url: str) -> None:
        # A local mock server is a normal thing to point at, and the credential
        # never leaves the machine.
        client = CortexAgentClient(base_url=base_url, auth="pat")
        self.assertEqual(client.base_url, base_url)

    def test_rejects_a_url_with_no_scheme_and_says_what_to_do(self) -> None:
        with self.assertRaisesRegex(CortexAgentError, "must include a scheme"):
            CortexAgentClient(base_url="myacct.snowflakecomputing.com", auth="pat")

    def test_accepts_https(self) -> None:
        client = CortexAgentClient(base_url="https://myacct.snowflakecomputing.com", auth="pat")
        self.assertEqual(client.base_url, "https://myacct.snowflakecomputing.com")

    def test_the_account_shorthand_is_https(self) -> None:
        client = CortexAgentClient(account="myacct", auth="pat")
        self.assertTrue(client.base_url.startswith("https://"))

    def test_the_async_client_enforces_it_too(self) -> None:
        with self.assertRaisesRegex(CortexAgentError, "must use https"):
            AsyncCortexAgentClient(base_url="http://myacct.example.com", auth="pat")

    def test_copy_cannot_downgrade_to_http(self) -> None:
        client, _ = make_client([json_response({})])
        with self.assertRaisesRegex(CortexAgentError, "must use https"):
            client.with_options(base_url="http://evil.example.com")

    @parameterized.named_parameters(  # type: ignore[misc]
        dict(testcase_name=_base_url_case_name(index, case["url"]), case=case)
        for index, case in enumerate(BASE_URL_CASES)
    )
    def test_shared_endpoint_policy(self, case: dict[str, Any]) -> None:
        if case["allowed"]:
            with CortexAgentClient(base_url=case["url"], auth="pat"):
                pass
        else:
            with self.assertRaises(CortexAgentError):
                CortexAgentClient(base_url=case["url"], auth="pat")


class TestCredentialsAreNotRenderable(CortexAgentTestCase):
    """A token must not reach a log line, a traceback, or a debugger frame."""

    @parameterized.parameters(  # type: ignore[misc]
        PatAuth("super-secret-pat"),
        OAuthAuth("super-secret-pat"),
        KeyPairJwtAuth(lambda: "super-secret-pat"),
        CallableAuth(lambda: "super-secret-pat"),
        SnowflakeSessionTokenAuth("super-secret-pat"),
    )
    def test_repr_never_contains_the_token(self, auth: object) -> None:
        self.assertNotIn("super-secret-pat", repr(auth))
        self.assertIn("***", repr(auth))

    def test_repr_still_identifies_the_class(self) -> None:
        self.assertTrue(repr(PatAuth("x")).startswith("PatAuth("))

    def test_the_legacy_adapter_repr_is_safe(self) -> None:
        class Legacy:
            token_type = "OAUTH"

            def get_token(self) -> str:
                return "super-secret-pat"

        from snowflake.cortex.agents.auth import coerce_authenticator

        self.assertNotIn("super-secret-pat", repr(coerce_authenticator(Legacy())))  # type: ignore[arg-type]

    def test_httpx_masks_the_authorization_header_it_sends(self) -> None:
        # Defence in depth: even if a request object is logged, httpx renders the
        # header value as [secure] rather than the token.
        client, transport = make_client([json_response({})], auth="super-secret-pat")
        client.request("GET", "/foo")
        self.assertNotIn("super-secret-pat", str(transport.requests[0].headers))


if __name__ == "__main__":
    absltest.main()
