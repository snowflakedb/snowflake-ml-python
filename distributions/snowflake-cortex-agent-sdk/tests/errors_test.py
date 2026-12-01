"""Status-to-exception mapping and error field preservation."""

from __future__ import annotations

from absl.testing import absltest, parameterized
from cortex_agent_test_support import CortexAgentTestCase

from snowflake.cortex.agents import (
    AuthenticationError,
    BadRequestError,
    ConflictError,
    CortexAgentAPIError,
    CortexAgentError,
    InternalServerError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
    UnprocessableEntityError,
)
from snowflake.cortex.agents.errors import create_api_error

STATUS_CASES = [
    (400, BadRequestError),
    (401, AuthenticationError),
    (403, PermissionDeniedError),
    (404, NotFoundError),
    (409, ConflictError),
    (422, UnprocessableEntityError),
    (429, RateLimitError),
    (500, InternalServerError),
    (502, InternalServerError),
    (503, InternalServerError),
    (504, InternalServerError),
]


class CreateApiErrorTest(CortexAgentTestCase):
    @parameterized.parameters(*STATUS_CASES)  # type: ignore[misc]
    def test_maps_status_to_class(self, status: int, expected: type[CortexAgentAPIError]) -> None:
        err = create_api_error(status, "req-abc", {"message": "boom"})
        self.assertIsInstance(err, expected)
        self.assertIsInstance(err, CortexAgentAPIError)
        self.assertIsInstance(err, CortexAgentError)
        self.assertIsInstance(err, Exception)

    def test_falls_back_to_base_api_error_for_unknown_4xx(self) -> None:
        err = create_api_error(418, None, {"message": "teapot"})
        self.assertIs(type(err), CortexAgentAPIError)
        self.assertEqual(err.status, 418)

    def test_preserves_status_request_id_and_body(self) -> None:
        body = {"message": "nope", "code": "12345"}
        err = create_api_error(404, "req-42", body)
        self.assertEqual(err.status, 404)
        self.assertEqual(err.request_id, "req-42")
        self.assertEqual(err.body, body)

    def test_uses_body_message_as_the_error_message(self) -> None:
        err = create_api_error(400, None, {"message": "you sent garbage"})
        self.assertEqual(str(err), "you sent garbage")

    def test_uses_body_error_when_message_is_absent(self) -> None:
        err = create_api_error(400, None, {"error": "invalid model"})
        self.assertEqual(str(err), "invalid model")

    def test_falls_back_to_http_status_when_body_has_no_message(self) -> None:
        err = create_api_error(500, None, {"unrelated": 1})
        self.assertEqual(str(err), "HTTP 500")

    def test_tolerates_a_non_dict_body(self) -> None:
        err = create_api_error(502, None, "<html>bad gateway</html>")
        self.assertEqual(str(err), "HTTP 502")
        self.assertEqual(err.body, "<html>bad gateway</html>")


class TestCortexAgentErrorBase(CortexAgentTestCase):
    def test_carries_optional_status_request_id_and_body(self) -> None:
        err = CortexAgentError("boom", status=502, request_id="r-1", body="raw")
        self.assertEqual(err.status, 502)
        self.assertEqual(err.request_id, "r-1")
        self.assertEqual(err.body, "raw")
        self.assertEqual(err.message, "boom")

    def test_defaults_optional_fields_to_none(self) -> None:
        err = CortexAgentError("boom")
        self.assertIsNone(err.status)
        self.assertIsNone(err.request_id)
        self.assertIsNone(err.body)


if __name__ == "__main__":
    absltest.main()
