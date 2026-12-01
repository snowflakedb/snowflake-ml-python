"""Client-level tests over ``httpx.MockTransport`` — no network.

Covers the non-streaming request path: the retry loop with 429/5xx, Retry-After,
error mapping, auth-header emission, default/extra header and query merging,
``extra_body``, cancellation, auth refresh, and ``request_with_response``'s request-id
extraction.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator

import httpx
from absl.testing import absltest
from cortex_agent_test_support import (
    CortexAgentTestCase,
    RecordingTransport,
    json_response,
    make_client,
)

from snowflake.cortex.agents import (
    APIConnectionAbortedError,
    APIConnectionError,
    AuthRefreshContext,
    CortexAgentError,
    NotFoundError,
    RateLimitError,
    RequestOptions,
)
from snowflake.cortex.agents.api import CortexAgentClient


def error_response(status: int, body: object, **headers: str) -> httpx.Response:
    return json_response(body, status=status, **headers)


class TestAuthHeaders(CortexAgentTestCase):
    def test_normalizes_underscores_when_deriving_the_api_host(self) -> None:
        transport = RecordingTransport([json_response({"ok": True})])
        client = CortexAgentClient(
            account="snowpilot_test",
            auth="pat-xyz",
            http_client=httpx.Client(transport=transport),
        )
        client.request("GET", "/foo")
        self.assertEqual(transport.requests[0].url.host, "snowpilot-test.snowflakecomputing.com")

    def test_sends_bearer_and_pat_type_for_the_string_shorthand(self) -> None:
        client, transport = make_client([json_response({"ok": True})], auth="pat-xyz")
        client.request("GET", "/foo")
        headers = transport.requests[0].headers
        self.assertEqual(headers["authorization"], "Bearer pat-xyz")
        self.assertEqual(headers["x-snowflake-authorization-token-type"], "PROGRAMMATIC_ACCESS_TOKEN")

    def test_rebuilds_auth_headers_on_every_retry_attempt(self) -> None:
        tokens = iter(["first", "second"])
        client, transport = make_client(
            [error_response(503, {"message": "down"}), json_response({"ok": True})],
            auth=lambda: next(tokens),
        )
        client.request("GET", "/foo")
        self.assertEqual(transport.requests[0].headers["authorization"], "Bearer first")
        self.assertEqual(transport.requests[1].headers["authorization"], "Bearer second")

    def test_accept_header_is_json_for_non_streaming(self) -> None:
        client, transport = make_client([json_response({})])
        client.request("GET", "/foo")
        self.assertEqual(transport.requests[0].headers["accept"], "application/json")


class TestRetries(CortexAgentTestCase):
    def test_retries_429_honoring_retry_after_then_succeeds(self) -> None:
        client, transport = make_client(
            [
                error_response(429, {"message": "slow down"}, **{"retry-after": "0"}),
                json_response({"ok": True}),
            ],
            max_retries=2,
        )
        self.assertEqual(client.request("GET", "/foo"), {"ok": True})
        self.assertEqual(transport.call_count, 2)

    def test_retries_5xx_up_to_max_retries_then_raises(self) -> None:
        client, transport = make_client([error_response(503, {"message": "down"})], max_retries=2)
        with self.assertRaises(CortexAgentError):
            client.request("GET", "/foo")
        # Initial attempt plus two retries.
        self.assertEqual(transport.call_count, 3)

    def test_does_not_retry_4xx(self) -> None:
        client, transport = make_client([error_response(404, {"message": "gone"})], max_retries=3)
        with self.assertRaises(NotFoundError):
            client.request("GET", "/foo")
        self.assertEqual(transport.call_count, 1)

    def test_respects_a_per_request_max_retries_override(self) -> None:
        client, transport = make_client(
            [error_response(429, {"message": "rate"}, **{"retry-after": "0"})],
            max_retries=5,
        )
        with self.assertRaises(RateLimitError):
            client.request(
                "GET",
                "/foo",
                options={"retry_policy": {"max_retries": 0}},
            )
        self.assertEqual(transport.call_count, 1)

    def test_client_level_retries_do_not_apply_to_post_by_default(self) -> None:
        # 503/429 are retried for every method (load shedding); see test_load_shed_retry.py.
        client, transport = make_client([error_response(500, {"message": "down"})], max_retries=3)
        with self.assertRaises(CortexAgentError):
            client.request("POST", "/foo", json_body={"x": 1})
        self.assertEqual(transport.call_count, 1)

    def test_retries_transport_errors_then_surfaces_a_connection_error(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            raise httpx.ConnectError("boom", request=request)

        client, _ = make_client(handler, max_retries=1)
        with self.assertRaises(APIConnectionError):
            client.request("GET", "/foo")
        self.assertEqual(calls, 2)

    def test_a_transport_error_that_later_succeeds_is_recovered(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise httpx.ConnectError("boom", request=request)
            return json_response({"ok": True})

        client, _ = make_client(handler, max_retries=2)
        self.assertEqual(client.request("GET", "/foo"), {"ok": True})
        self.assertEqual(calls, 2)


class TestRequestOptions(CortexAgentTestCase):
    def test_merges_extra_headers_and_extra_query(self) -> None:
        client, transport = make_client([json_response({"ok": True})])
        client.request(
            "GET",
            "/foo",
            options={"extra_headers": {"X-Trace": "abc"}, "extra_query": {"region": "us-west-2"}},
        )
        request = transport.requests[0]
        self.assertEqual(request.headers["x-trace"], "abc")
        self.assertIn("region=us-west-2", str(request.url))

    def test_accepts_a_request_options_dataclass(self) -> None:
        client, transport = make_client([json_response({"ok": True})])
        client.request("GET", "/foo", options=RequestOptions(extra_headers={"X-Trace": "d"}))
        self.assertEqual(transport.requests[0].headers["x-trace"], "d")

    def test_rejects_an_unknown_option_key(self) -> None:
        client, _ = make_client([json_response({})])
        with self.assertRaisesRegex(TypeError, "Unknown request option"):
            client.request("GET", "/foo", options={"timeoutMs": 5})

    def test_default_headers_and_query_are_merged_into_every_request(self) -> None:
        client, transport = make_client(
            [json_response({"ok": True})],
            default_headers={"X-App": "test"},
            default_query={"tenant": "acme"},
        )
        client.request("GET", "/foo")
        request = transport.requests[0]
        self.assertEqual(request.headers["x-app"], "test")
        self.assertIn("tenant=acme", str(request.url))

    def test_per_request_headers_override_client_defaults(self) -> None:
        client, transport = make_client([json_response({})], default_headers={"X-App": "default"})
        client.request("GET", "/foo", options={"headers": {"X-App": "override"}})
        self.assertEqual(transport.requests[0].headers["x-app"], "override")

    def test_extra_body_is_merged_into_the_json_payload(self) -> None:
        client, transport = make_client([json_response({})])
        client.request(
            "POST",
            "/foo",
            json_body={"a": 1},
            options={"extra_body": {"b": 2}},
        )
        self.assertEqual(json.loads(transport.requests[0].content), {"a": 1, "b": 2})

    def test_extra_body_on_a_non_mapping_body_is_rejected(self) -> None:
        client, _ = make_client([json_response({})])
        with self.assertRaisesRegex(CortexAgentError, "extra_body requires"):
            client.request("POST", "/foo", json_body=[1, 2], options={"extra_body": {"b": 2}})

    def test_none_valued_query_params_are_dropped(self) -> None:
        client, transport = make_client([json_response({})])
        client.request("GET", "/foo", params={"keep": "1", "drop": None})
        url = str(transport.requests[0].url)
        self.assertIn("keep=1", url)
        self.assertNotIn("drop", url)

    def test_bools_are_serialized_lowercase(self) -> None:
        client, transport = make_client([json_response({})])
        client.request("GET", "/foo", params={"ifExists": True, "dryRun": False})
        url = str(transport.requests[0].url)
        self.assertIn("ifExists=true", url)
        self.assertIn("dryRun=false", url)

    def test_a_set_cancel_event_aborts_before_sending(self) -> None:
        cancel = threading.Event()
        cancel.set()
        client, transport = make_client([json_response({})])
        with self.assertRaises(APIConnectionAbortedError):
            client.request("GET", "/foo", options={"cancel": cancel})
        self.assertEqual(transport.call_count, 0)

    def test_a_content_type_header_is_only_set_when_there_is_a_body(self) -> None:
        client, transport = make_client([json_response({}), json_response({})])
        client.request("GET", "/foo")
        client.request("POST", "/foo", json_body={"a": 1})
        self.assertNotIn("content-type", transport.requests[0].headers)
        self.assertEqual(transport.requests[1].headers["content-type"], "application/json")


class TestRequestWithResponse(CortexAgentTestCase):
    def test_returns_data_response_and_request_id(self) -> None:
        client, _ = make_client([json_response({"x": 1}, status=200, **{"x-snowflake-request-id": "req-abc-123"})])
        result = client.request_with_response("GET", "/foo")
        self.assertEqual(result.response_body, {"x": 1})
        self.assertEqual(result.request_id, "req-abc-123")
        self.assertEqual(result.response.status_code, 200)

    def test_raises_a_typed_error_carrying_request_id_on_4xx(self) -> None:
        client, _ = make_client(
            [
                error_response(
                    404,
                    {"message": "gone", "code": "404"},
                    **{"x-snowflake-request-id": "req-err"},
                )
            ],
            max_retries=0,
        )
        with self.assertRaises(NotFoundError) as excinfo:
            client.request_with_response("GET", "/foo")
        self.assertEqual(excinfo.exception.request_id, "req-err")

    def test_an_empty_body_parses_to_none(self) -> None:
        client, _ = make_client([httpx.Response(200)])
        self.assertIsNone(client.request("DELETE", "/foo"))

    def test_a_non_json_body_falls_back_to_text(self) -> None:
        client, _ = make_client([httpx.Response(200, text="plain words")])
        self.assertEqual(client.request("GET", "/foo"), "plain words")


class TestAuthRefresh(CortexAgentTestCase):
    def test_does_not_consume_a_successful_sse_response(self) -> None:
        class FailIfRead(httpx.SyncByteStream):
            def __iter__(self) -> Iterator[bytes]:
                raise AssertionError("auth refresh must not consume a live SSE response")
                yield b""  # pragma: no cover - makes this an iterator for the type checker

            def close(self) -> None:
                pass

        client, _ = make_client(
            [
                httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    stream=FailIfRead(),
                )
            ],
            refresh_auth=lambda _context: None,
        )

        response = client.stream("GET", "/foo")
        response.close()

    def test_refreshes_auth_once_then_replays_immediately(self) -> None:
        tokens = iter(["stale", "fresh"])
        seen = []

        def refresh_auth(context: AuthRefreshContext) -> None:
            seen.append((context.attempt, context.request_id, context.response_body["code"]))

        client, transport = make_client(
            [
                error_response(401, {"code": "390112", "message": "expired"}, **{"retry-after": "120"}),
                json_response({"ok": True}),
            ],
            auth=lambda: next(tokens),
            refresh_auth=refresh_auth,
            max_retries=0,
        )

        self.assertEqual(client.request("GET", "/foo"), {"ok": True})
        self.assertEqual(transport.call_count, 2)
        self.assertEqual(transport.requests[0].headers["authorization"], "Bearer stale")
        self.assertEqual(transport.requests[1].headers["authorization"], "Bearer fresh")
        self.assertEqual(seen, [(1, None, "390112")])

    def test_refreshes_403_only_for_known_expired_session_codes(self) -> None:
        tokens = iter(["stale", "fresh"])
        called = []

        def refresh_auth(context: AuthRefreshContext) -> None:
            called.append(context.attempt)

        client, transport = make_client(
            [
                error_response(403, {"code": 390112, "message": "expired"}),
                json_response({"ok": True}),
            ],
            auth=lambda: next(tokens),
            refresh_auth=refresh_auth,
            max_retries=0,
        )

        self.assertEqual(client.request("GET", "/foo"), {"ok": True})
        self.assertEqual(called, [1])
        self.assertEqual(transport.call_count, 2)

    def test_refreshes_legacy_200_expired_session_envelope(self) -> None:
        tokens = iter(["stale", "fresh"])
        called = []

        def refresh_auth(context: AuthRefreshContext) -> None:
            called.append((context.attempt, context.response_body["code"]))

        client, transport = make_client(
            [
                json_response({"code": "390112", "message": "expired"}),
                json_response({"ok": True}),
            ],
            auth=lambda: next(tokens),
            refresh_auth=refresh_auth,
            max_retries=0,
        )

        self.assertEqual(client.request("GET", "/foo"), {"ok": True})
        self.assertEqual(called, [(1, "390112")])
        self.assertEqual(transport.call_count, 2)
        self.assertEqual(transport.requests[0].headers["authorization"], "Bearer stale")
        self.assertEqual(transport.requests[1].headers["authorization"], "Bearer fresh")

    def test_refresh_failure_preserves_the_original_api_error(self) -> None:
        client, _ = make_client(
            [
                error_response(
                    401,
                    {"code": "390112", "message": "expired"},
                    **{"x-snowflake-request-id": "req-orig"},
                )
            ],
            auth="secret-token-value",
            refresh_auth=lambda _context: (_ for _ in ()).throw(RuntimeError("no refresh")),
            max_retries=0,
        )
        with self.assertRaisesRegex(CortexAgentError, "expired") as excinfo:
            client.request("GET", "/foo")
        self.assertIsInstance(excinfo.exception.__cause__, RuntimeError)
        self.assertEqual(excinfo.exception.request_id, "req-orig")
        self.assertIsNotNone(excinfo.exception.auth_refresh)
        self.assertEqual(excinfo.exception.auth_refresh.attempt, 1)
        self.assertEqual(excinfo.exception.auth_refresh.provider, "PatAuth")
        self.assertEqual(excinfo.exception.auth_refresh.request_id, "req-orig")
        self.assertIn("auth refresh failed for PatAuth, attempt 1", excinfo.exception.message)
        self.assertIn("request_id=req-orig", excinfo.exception.message)
        self.assertNotIn("secret-token-value", excinfo.exception.message)


class TestConstructor(CortexAgentTestCase):
    def test_requires_account_or_base_url(self) -> None:
        with self.assertRaisesRegex(CortexAgentError, "account.*base_url"):
            CortexAgentClient(auth="t")

    def test_normalizes_account_to_a_snowflakecomputing_url(self) -> None:
        client, transport = make_client([json_response({})])
        # make_client always sets base_url, so build this one directly.
        client = CortexAgentClient(
            account="myacct",
            auth="t",
            http_client=httpx.Client(transport=transport),
        )
        client.request("GET", "/x")
        self.assertTrue(str(transport.requests[-1].url).startswith("https://myacct.snowflakecomputing.com/x"))

    def test_strips_a_trailing_slash_from_base_url(self) -> None:
        client, transport = make_client([json_response({})], base_url="https://x.example.com/")
        client.request("GET", "/foo")
        self.assertEqual(str(transport.requests[0].url), "https://x.example.com/foo")

    def test_exposes_all_five_resource_namespaces(self) -> None:
        client, _ = make_client([json_response({})])
        self.assertIsNotNone(client.agent)
        self.assertIsNotNone(client.coding_agent)
        self.assertIsNotNone(client.runs)
        self.assertIsNotNone(client.threads)
        self.assertIsNotNone(client.feedback)

    def test_close_is_a_no_op_for_an_injected_http_client(self) -> None:
        transport = httpx.MockTransport(lambda _r: httpx.Response(200, json={}))
        http = httpx.Client(transport=transport)
        client = CortexAgentClient(base_url="https://x", auth="t", http_client=http)
        client.close()
        self.assertFalse(http.is_closed)

    def test_context_manager_closes_an_owned_http_client(self) -> None:
        with CortexAgentClient(base_url="https://x", auth="t") as client:
            http = client._http
        self.assertTrue(http.is_closed)


if __name__ == "__main__":
    absltest.main()
