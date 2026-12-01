"""``ThreadsPage`` auto-pagination."""

from __future__ import annotations

import httpx
from absl.testing import absltest
from cortex_agent_test_support import CortexAgentTestCase, json_response, make_client


def page(ids: list[int]) -> httpx.Response:
    return json_response([{"thread_id": i, "thread_name": f"t{i}"} for i in ids])


class TestSinglePage(CortexAgentTestCase):
    def test_data_holds_the_current_page(self) -> None:
        client, _ = make_client([page([3, 2, 1])])
        result = client.threads.list(page_size=10)
        self.assertEqual([t["thread_id"] for t in result.data], [3, 2, 1])

    def test_a_short_page_reports_no_more(self) -> None:
        client, _ = make_client([page([3, 2, 1])])
        self.assertIs(client.threads.list(page_size=10).has_more, False)

    def test_a_full_page_reports_more(self) -> None:
        client, _ = make_client([page([3, 2, 1])])
        self.assertIs(client.threads.list(page_size=3).has_more, True)

    def test_len_and_indexing_read_the_current_page(self) -> None:
        client, _ = make_client([page([3, 2])])
        result = client.threads.list(page_size=10)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["thread_id"], 3)

    def test_page_size_defaults_to_100(self) -> None:
        client, transport = make_client([page([1])])
        result = client.threads.list()
        self.assertEqual(result.page_size, 100)
        self.assertIn("page_size=100", str(transport.requests[0].url))


class TestAutoPagination(CortexAgentTestCase):
    def test_iterating_walks_every_page(self) -> None:
        client, transport = make_client([page([5, 4]), page([3, 2]), page([1])])
        result = client.threads.list(page_size=2)
        self.assertEqual([t["thread_id"] for t in result], [5, 4, 3, 2, 1])
        self.assertEqual(transport.call_count, 3)

    def test_the_cursor_advances_using_the_last_thread_id(self) -> None:
        client, transport = make_client([page([5, 4]), page([3])])
        list(client.threads.list(page_size=2))
        self.assertIn("last_thread_id=4", str(transport.requests[1].url))

    def test_get_next_page_pages_manually(self) -> None:
        client, _ = make_client([page([5, 4]), page([3])])
        first = client.threads.list(page_size=2)
        second = first.get_next_page()
        self.assertEqual([t["thread_id"] for t in second.data], [3])
        self.assertIs(second.has_more, False)

    def test_filters_are_preserved_across_pages(self) -> None:
        client, transport = make_client([page([5, 4]), page([3])])
        list(client.threads.list(page_size=2, origin_application="my-app"))
        self.assertIn("origin_application=my-app", str(transport.requests[1].url))

    def test_a_full_final_page_costs_one_extra_empty_request(self) -> None:
        client, transport = make_client([page([2, 1]), json_response([])])
        self.assertEqual([t["thread_id"] for t in client.threads.list(page_size=2)], [2, 1])
        self.assertEqual(transport.call_count, 2)

    def test_an_empty_first_page_iterates_to_nothing(self) -> None:
        client, transport = make_client([json_response([])])
        self.assertEqual(list(client.threads.list(page_size=10)), [])
        self.assertEqual(transport.call_count, 1)

    def test_a_null_body_is_treated_as_an_empty_page(self) -> None:
        import httpx

        client, _ = make_client([httpx.Response(200)])
        result = client.threads.list(page_size=10)
        self.assertEqual(result.data, [])
        self.assertIs(result.has_more, False)


if __name__ == "__main__":
    absltest.main()
