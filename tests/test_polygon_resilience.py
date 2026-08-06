"""Offline tests for the Polygon client's resilience + pagination behavior.

Uses ``httpx.MockTransport`` so no network or API key is required. Retry sleeps
are patched to no-ops so the suite runs instantly.
"""

from __future__ import annotations

import httpx
import pytest

from em_core import polygon
from em_core.polygon import (
    AsyncPolygonClient,
    PolygonAuthError,
    PolygonRateLimited,
    SyncPolygonClient,
    TickerNotFound,
)


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    """Make backoff instant in tests (sync + async)."""
    monkeypatch.setattr(polygon.time, "sleep", lambda *_a, **_k: None)

    async def _ainstant(*_a, **_k):
        return None

    monkeypatch.setattr(polygon.asyncio, "sleep", _ainstant)


def _sync_client(handler, **kwargs) -> SyncPolygonClient:
    return SyncPolygonClient(
        api_key="TEST", transport=httpx.MockTransport(handler), **kwargs
    )


def _async_client(handler, **kwargs) -> AsyncPolygonClient:
    return AsyncPolygonClient(
        api_key="TEST", transport=httpx.MockTransport(handler), **kwargs
    )


# ─── RETRY BEHAVIOR ──────────────────────────────────────────────────────
def test_sync_retries_429_then_succeeds():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, json={"error": "rate limited"})
        return httpx.Response(200, json={"ticker": {"day": {"c": 100}}})

    with _sync_client(handler, max_retries=2) as c:
        snap = c.get_stock_snapshot("SPY")

    assert calls["n"] == 2  # one retry
    assert snap == {"day": {"c": 100}}


def test_sync_gives_up_after_max_retries_and_raises_rate_limited():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(429, json={"error": "rate limited"})

    with _sync_client(handler, max_retries=2) as c:
        with pytest.raises(PolygonRateLimited):
            c.get_stock_snapshot("SPY")

    assert calls["n"] == 3  # initial + 2 retries, then raise


def test_sync_does_not_retry_auth_error():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(403, text="forbidden")

    with _sync_client(handler, max_retries=3) as c:
        with pytest.raises(PolygonAuthError):
            c.get_daily_bars("SPX")

    assert calls["n"] == 1  # 401/403 are terminal, no retries


def test_sync_stock_snapshot_404_returns_none_without_retry():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(404, text="not found")

    with _sync_client(handler, max_retries=3) as c:
        assert c.get_stock_snapshot("NOPE") is None

    assert calls["n"] == 1


def test_default_client_does_not_retry():
    # Default (no max_retries passed) must be non-regressive: one attempt only,
    # so a slow/hung upstream can't be amplified into deeper worker starvation.
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(503, text="down")

    with _sync_client(handler) as c:  # no max_retries → DEFAULT_MAX_RETRIES (0)
        with pytest.raises(polygon.PolygonError):
            c.get_stock_snapshot("SPY")

    assert calls["n"] == 1


def test_retries_disabled_when_max_retries_zero():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(503, text="down")

    with _sync_client(handler, max_retries=0) as c:
        with pytest.raises(polygon.PolygonError):
            c.get_stock_snapshot("SPY")

    assert calls["n"] == 1


# ─── PAGINATION BEHAVIOR ─────────────────────────────────────────────────
def _paged_handler(total_pages: int, per_page: int = 2):
    """Return a handler that serves ``total_pages`` pages via next_url cursor."""

    def handler(request: httpx.Request) -> httpx.Response:
        # apiKey must always be forwarded, including on next_url follow-ups.
        assert request.url.params.get("apiKey") == "TEST"
        cursor = request.url.params.get("cursor")
        page = int(cursor) if cursor is not None else 0
        results = [
            {"details": {"strike_price": page * per_page + i}} for i in range(per_page)
        ]
        body: dict = {"results": results}
        if page + 1 < total_pages:
            body["next_url"] = (
                f"https://api.polygon.io/v3/snapshot/options/SPY?cursor={page + 1}"
            )
        return httpx.Response(200, json=body)

    return handler


def test_default_returns_first_page_only():
    with _sync_client(_paged_handler(total_pages=3)) as c:
        results = c.get_options_snapshot("SPY")
    assert len(results) == 2  # only the first page, historical behavior


def test_follow_pagination_walks_all_pages():
    with _sync_client(_paged_handler(total_pages=3)) as c:
        results = c.get_options_snapshot("SPY", follow_pagination=True)
    assert len(results) == 6  # 3 pages * 2
    strikes = [r["details"]["strike_price"] for r in results]
    assert strikes == [0, 1, 2, 3, 4, 5]


def test_pagination_bounded_by_max_pages():
    # 100 pages available, but max_pages caps the walk.
    with _sync_client(_paged_handler(total_pages=100)) as c:
        results = c.get_options_snapshot("SPY", follow_pagination=True, max_pages=4)
    assert len(results) == 8  # 4 pages * 2, hard stop


# ─── ASYNC PARITY ────────────────────────────────────────────────────────
async def test_async_retries_429_then_succeeds():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, json={"error": "rate limited"})
        return httpx.Response(200, json={"ticker": {"day": {"c": 100}}})

    async with _async_client(handler, max_retries=2) as c:
        snap = await c.get_stock_snapshot("SPY")

    assert calls["n"] == 2
    assert snap == {"day": {"c": 100}}


async def test_async_follow_pagination_walks_all_pages():
    async with _async_client(_paged_handler(total_pages=3)) as c:
        results = await c.get_options_snapshot("SPY", follow_pagination=True)
    assert len(results) == 6
