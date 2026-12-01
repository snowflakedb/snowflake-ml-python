"""``ThreadsPage`` / ``AsyncThreadsPage`` — one page of threads, with auto-paging.

``client.threads.list()`` returns a page rather than a bare list. The current page
is in :attr:`~ThreadsPage.data`; iterating the page walks *every* thread, fetching
subsequent pages as needed::

    page = client.threads.list(page_size=50)

    for thread in page.data:            # this page only
        ...

    for thread in page:                 # all threads, auto-paginating
        ...

    for page in page.iter_pages():      # page at a time
        ...

    if page.has_more:                   # manual paging
        page = page.get_next_page()

The async twin is identical with ``async for``::

    page = await client.threads.list(page_size=50)
    async for thread in page:
        ...

The API paginates by cursor: each request asks for threads older than
``last_thread_id``. Ordering is **newest first**, so the cursor advances backward
in time.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from typing import TYPE_CHECKING, Any

from ._request_options import RequestOptionsLike

if TYPE_CHECKING:
    from .client import AsyncCortexAgentClient, CortexAgentClient

ThreadRecord = dict[str, Any]


class _BasePage:
    """Cursor bookkeeping shared by the sync and async pages."""

    def __init__(
        self,
        path: str,
        params: dict[str, Any],
        data: list[ThreadRecord],
        page_size: int,
        options: RequestOptionsLike = None,
    ) -> None:
        self._path = path
        self._params = params
        self._page_size = page_size
        self._options = options
        #: Thread records in this page, newest first.
        self.data: list[ThreadRecord] = data

    @property
    def page_size(self) -> int:
        """The ``page_size`` used to fetch this page and the next."""
        return self._page_size

    @property
    def has_more(self) -> bool:
        """Whether another page may exist.

        A full page implies more results; a short page is the last one. The API
        exposes no total count, so a full *final* page costs one extra empty
        request.

        Returns:
            ``True`` if the page holds at least ``page_size`` threads.
        """
        return len(self.data) >= self._page_size

    def _next_params(self) -> dict[str, Any]:
        params = dict(self._params)
        params["page_size"] = self._page_size
        if self.data:
            params["last_thread_id"] = self.data[-1].get("thread_id")
        return params

    def __len__(self) -> int:
        """Number of records in *this* page."""
        return len(self.data)

    def __getitem__(self, index: int) -> ThreadRecord:
        return self.data[index]

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(count={len(self.data)}, " f"page_size={self._page_size}, has_more={self.has_more})"
        )


class ThreadsPage(_BasePage):
    """A page of thread records plus the cursor needed to fetch the next one."""

    def __init__(
        self,
        client: CortexAgentClient,
        path: str,
        params: dict[str, Any],
        data: list[ThreadRecord],
        page_size: int,
        options: RequestOptionsLike = None,
    ) -> None:
        super().__init__(path, params, data, page_size, options)
        self._client = client

    def get_next_page(self) -> ThreadsPage:
        """Fetch the page after this one. Empty when there is nothing left."""
        data = self._client.request("GET", self._path, params=self._next_params(), options=self._options)
        return ThreadsPage(
            self._client,
            self._path,
            self._params,
            list(data or []),
            self._page_size,
            self._options,
        )

    def iter_pages(self) -> Iterator[ThreadsPage]:
        """Yield this page, then each subsequent one."""
        page = self
        while True:
            yield page
            if not page.has_more:
                return
            page = page.get_next_page()

    def __iter__(self) -> Iterator[ThreadRecord]:
        """Walk every thread from this page onward, fetching pages as needed."""
        for page in self.iter_pages():
            yield from page.data


class AsyncThreadsPage(_BasePage):
    """Asyncio twin of :class:`ThreadsPage`."""

    def __init__(
        self,
        client: AsyncCortexAgentClient,
        path: str,
        params: dict[str, Any],
        data: list[ThreadRecord],
        page_size: int,
        options: RequestOptionsLike = None,
    ) -> None:
        super().__init__(path, params, data, page_size, options)
        self._client = client

    async def get_next_page(self) -> AsyncThreadsPage:
        """Fetch the page after this one. Empty when there is nothing left."""
        data = await self._client.request("GET", self._path, params=self._next_params(), options=self._options)
        return AsyncThreadsPage(
            self._client,
            self._path,
            self._params,
            list(data or []),
            self._page_size,
            self._options,
        )

    async def iter_pages(self) -> AsyncIterator[AsyncThreadsPage]:
        """Yield this page, then each subsequent one."""
        page = self
        while True:
            yield page
            if not page.has_more:
                return
            page = await page.get_next_page()

    async def __aiter__(self) -> AsyncIterator[ThreadRecord]:
        """Walk every thread from this page onward, fetching pages as needed."""
        async for page in self.iter_pages():
            for record in page.data:
                yield record


__all__ = ["AsyncThreadsPage", "ThreadRecord", "ThreadsPage"]
