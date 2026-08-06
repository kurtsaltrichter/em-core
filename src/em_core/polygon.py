"""
Polygon.io REST client for em-core.

Exposes both a synchronous and an asynchronous client sharing the same URL
builders, response parsers, and exception hierarchy. The EM Dashboard (Flask,
sync, ThreadPoolExecutor) uses :class:`SyncPolygonClient`; the TripWire bot
(python-telegram-bot, asyncio) uses :class:`AsyncPolygonClient`.

Both clients expose the same method surface so dashboard and bot code can share
helpers in :mod:`em_core.iv`, :mod:`em_core.earnings`, etc.

Environment
-----------
Reads ``POLYGON_API_KEY`` from the environment by default. Override by passing
``api_key=`` to the client constructors.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from datetime import datetime, timedelta
from typing import Any, Optional

import httpx

log = logging.getLogger(__name__)

BASE_URL = "https://api.polygon.io"
DEFAULT_TIMEOUT = 10.0

# Transient-failure retry policy. Polygon returns 429 under rate limiting and
# occasional 5xx during maintenance; a bounded exponential backoff lets a caller
# ride out a blip instead of failing outright.
#
# Retries default to OFF (0). On a latency-critical request path (the Flask
# dashboard), a slow/hung upstream can starve the worker pool; retrying would
# hold each worker even longer and deepen an outage. Background callers that are
# not latency-critical (the TripWire scanner) can opt in with max_retries=N.
DEFAULT_MAX_RETRIES = 0
RETRYABLE_STATUS: frozenset[int] = frozenset({429, 500, 502, 503, 504})
_BACKOFF_BASE = 0.5
_BACKOFF_CAP = 8.0

# Default ceiling on pages followed when ``follow_pagination=True``. A full SPX
# option chain is a few thousand contracts (~250/page), so 20 pages is a safe
# upper bound that still prevents an unbounded fan-out if Polygon keeps handing
# back a ``next_url``.
DEFAULT_MAX_PAGES = 20

# Index tickers need special handling — Polygon aggs use I:SPX style,
# snapshot endpoints use I:SPX, but the dashboard's display layer uses "SPX".
INDEX_TICKERS: dict[str, str] = {
    "SPX": "I:SPX",
    "NDX": "I:NDX",
    "RUT": "I:RUT",
    "VIX": "I:VIX",
    "DJI": "I:DJI",
}


# ─── EXCEPTIONS ──────────────────────────────────────────────────────────
class PolygonError(Exception):
    """Base class for all Polygon client errors."""


class TickerNotFound(PolygonError):
    """Ticker does not exist or has no data for the requested endpoint."""


class PolygonRateLimited(PolygonError):
    """Polygon returned HTTP 429."""


class PolygonAuthError(PolygonError):
    """Polygon returned HTTP 401 or 403 — check POLYGON_API_KEY."""


# ─── URL BUILDERS (pure, shared by sync + async) ─────────────────────────
def _resolve_ticker(ticker: str) -> str:
    """Map display ticker (SPX) to Polygon API ticker (I:SPX). Non-index
    tickers pass through unchanged."""
    t = ticker.upper()
    return INDEX_TICKERS.get(t, t)


def _url_daily_bars(ticker: str, start: str, end: str) -> str:
    api_ticker = _resolve_ticker(ticker)
    return f"/v2/aggs/ticker/{api_ticker}/range/1/day/{start}/{end}"


def _url_options_snapshot(underlying: str) -> str:
    return f"/v3/snapshot/options/{underlying.upper()}"


def _url_stock_snapshot(ticker: str) -> str:
    return f"/v2/snapshot/locale/us/markets/stocks/tickers/{ticker.upper()}"


def _url_universal_snapshot() -> str:
    return "/v3/snapshot"


# ─── RESPONSE HANDLING ───────────────────────────────────────────────────
def _handle_status(status_code: int, body_preview: str, ticker: str | None = None) -> None:
    """Raise the appropriate PolygonError subclass for a non-2xx response."""
    if status_code == 404:
        raise TickerNotFound(
            f"Polygon 404 for ticker {ticker!r}" if ticker else "Polygon 404"
        )
    if status_code == 429:
        raise PolygonRateLimited("Polygon rate limit hit (HTTP 429)")
    if status_code in (401, 403):
        raise PolygonAuthError(
            f"Polygon auth error HTTP {status_code}: {body_preview[:200]}"
        )
    if status_code >= 400:
        raise PolygonError(f"Polygon HTTP {status_code}: {body_preview[:200]}")


def _parse_daily_bars(data: dict[str, Any] | None) -> list[dict[str, Any]] | None:
    if not data or not data.get("results"):
        return None
    return data["results"]


# ─── RETRY / PAGINATION HELPERS (pure, shared by sync + async) ────────────
def _is_retryable_status(status_code: int) -> bool:
    """True for statuses worth retrying (rate limit + transient server errors)."""
    return status_code in RETRYABLE_STATUS


def _retry_after_seconds(headers: Any) -> float | None:
    """Parse a ``Retry-After`` header (seconds form) if present and numeric."""
    if not headers:
        return None
    val = headers.get("Retry-After")
    if not val:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _backoff_seconds(attempt: int, retry_after: float | None = None) -> float:
    """Backoff before the next attempt (0-indexed). Honors ``Retry-After`` when
    the server supplies it, otherwise exponential base*2**attempt, both capped."""
    if retry_after is not None and retry_after >= 0:
        return min(retry_after, _BACKOFF_CAP)
    return min(_BACKOFF_BASE * (2 ** attempt), _BACKOFF_CAP)


def _next_url(data: dict[str, Any] | None) -> str | None:
    """Return Polygon's ``next_url`` cursor for paginated endpoints, or None."""
    if not data:
        return None
    return data.get("next_url") or None


def _next_request_target(next_url: str) -> tuple[str, dict[str, Any]]:
    """Split an absolute ``next_url`` into (path, query params).

    We forward the path + its query params explicitly rather than handing the
    absolute URL to httpx with a separate ``params`` dict, because that combo
    can drop the URL's own cursor param. ``apiKey`` is stripped here since the
    client re-adds it via :meth:`_params_with_auth`.
    """
    from urllib.parse import parse_qsl, urlsplit

    parts = urlsplit(next_url)
    path = parts.path or "/"
    params = {k: v for k, v in parse_qsl(parts.query) if k != "apiKey"}
    return path, params


# ─── BASE CLIENT (shared config) ─────────────────────────────────────────
class _BasePolygonClient:
    """Config holder shared by sync and async variants."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = BASE_URL,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ):
        self.api_key = api_key or os.environ.get("POLYGON_API_KEY", "")
        if not self.api_key:
            log.warning("PolygonClient initialized with no API key")
        self.base_url = base_url
        self.timeout = timeout
        self.max_retries = max(0, int(max_retries))

    def _params_with_auth(self, params: dict[str, Any] | None) -> dict[str, Any]:
        out = dict(params) if params else {}
        out["apiKey"] = self.api_key
        return out


# ─── SYNC CLIENT (for EM Dashboard) ──────────────────────────────────────
class SyncPolygonClient(_BasePolygonClient):
    """Synchronous Polygon client built on ``httpx.Client``.

    Safe to call from Flask request handlers and from threads in a
    ``ThreadPoolExecutor``. Each client instance holds one underlying
    connection pool; create one per process and share it across threads.
    """

    def __init__(self, *args, transport: httpx.BaseTransport | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        client_kwargs: dict[str, Any] = {
            "base_url": self.base_url,
            "timeout": httpx.Timeout(self.timeout, connect=3.0),
        }
        if transport is not None:
            client_kwargs["transport"] = transport
        self._client = httpx.Client(**client_kwargs)

    # context manager support
    def __enter__(self) -> "SyncPolygonClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def _get(self, path: str, params: dict[str, Any] | None = None, ticker: str | None = None) -> dict[str, Any]:
        full_params = self._params_with_auth(params)
        attempt = 0
        while True:
            try:
                resp = self._client.get(path, params=full_params)
            except (httpx.TimeoutException, httpx.ConnectError) as e:
                if attempt < self.max_retries:
                    time.sleep(_backoff_seconds(attempt))
                    attempt += 1
                    continue
                if isinstance(e, httpx.ConnectError):
                    raise PolygonError(f"Connection error: {e}") from e
                raise PolygonError(f"Timeout: {e}") from e
            if _is_retryable_status(resp.status_code) and attempt < self.max_retries:
                time.sleep(_backoff_seconds(attempt, _retry_after_seconds(resp.headers)))
                attempt += 1
                continue
            _handle_status(resp.status_code, resp.text, ticker=ticker)
            return resp.json()

    # ─── public methods ──────────────────────────────────────────────
    def get_daily_bars(self, ticker: str, days: int = 55) -> list[dict[str, Any]] | None:
        """Return the last ``days`` daily bars for ``ticker``, newest first."""
        today = datetime.now().strftime("%Y-%m-%d")
        start = (datetime.now() - timedelta(days=days + 40)).strftime("%Y-%m-%d")
        data = self._get(
            _url_daily_bars(ticker, start, today),
            {"adjusted": "true", "sort": "desc", "limit": str(days + 5)},
            ticker=ticker,
        )
        return _parse_daily_bars(data)

    def get_options_snapshot(
        self,
        underlying: str,
        expiration_date: str | None = None,
        expiration_date_gte: str | None = None,
        expiration_date_lte: str | None = None,
        limit: int = 250,
        follow_pagination: bool = False,
        max_pages: int = DEFAULT_MAX_PAGES,
    ) -> list[dict[str, Any]]:
        """Fetch option contracts for ``underlying``. Returns the raw
        ``results`` list (may be empty).

        By default this returns only the first page (up to ``limit`` contracts),
        matching historical behavior. Set ``follow_pagination=True`` to walk
        Polygon's ``next_url`` cursor and return the *full* chain — needed for
        the Market Structure / gamma view, where a partial chain silently skews
        the aggregate. Pagination is bounded by ``max_pages`` to cap fan-out.
        """
        params: dict[str, Any] = {"limit": str(limit)}
        if expiration_date:
            params["expiration_date"] = expiration_date
        if expiration_date_gte:
            params["expiration_date.gte"] = expiration_date_gte
        if expiration_date_lte:
            params["expiration_date.lte"] = expiration_date_lte
        data = self._get(_url_options_snapshot(underlying), params, ticker=underlying)
        results = data.get("results", []) or []
        if not follow_pagination:
            return results
        pages = 1
        nxt = _next_url(data)
        while nxt and pages < max_pages:
            path, page_params = _next_request_target(nxt)
            data = self._get(path, page_params, ticker=underlying)
            results.extend(data.get("results", []) or [])
            nxt = _next_url(data)
            pages += 1
        return results

    def get_stock_snapshot(self, ticker: str) -> dict[str, Any] | None:
        """Fetch the v2 single-ticker snapshot."""
        try:
            data = self._get(_url_stock_snapshot(ticker), ticker=ticker)
        except TickerNotFound:
            return None
        return data.get("ticker")

    def get_universal_snapshot(self, tickers: list[str] | str) -> list[dict[str, Any]]:
        """Fetch v3 universal snapshot for one or many tickers (index-aware)."""
        if isinstance(tickers, str):
            tickers = [tickers]
        resolved = [_resolve_ticker(t) for t in tickers]
        data = self._get(
            _url_universal_snapshot(),
            {"ticker.any_of": ",".join(resolved)},
        )
        return data.get("results", []) or []


# ─── ASYNC CLIENT (for TripWire bot) ─────────────────────────────────────
class AsyncPolygonClient(_BasePolygonClient):
    """Asynchronous Polygon client built on ``httpx.AsyncClient``.

    Designed for use inside the TripWire bot's asyncio event loop. Create one
    client per application lifecycle (e.g. in ``_run()`` in ``bot/main.py``)
    and close it during shutdown. The client is safe to share across all
    coroutines in the same event loop.
    """

    def __init__(self, *args, transport: httpx.AsyncBaseTransport | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._client: httpx.AsyncClient | None = None
        self._transport = transport

    async def __aenter__(self) -> "AsyncPolygonClient":
        await self.start()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

    async def start(self) -> None:
        if self._client is None:
            client_kwargs: dict[str, Any] = {
                "base_url": self.base_url,
                "timeout": httpx.Timeout(self.timeout, connect=3.0),
            }
            if self._transport is not None:
                client_kwargs["transport"] = self._transport
            self._client = httpx.AsyncClient(**client_kwargs)

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _require_client(self) -> httpx.AsyncClient:
        if self._client is None:
            raise PolygonError("AsyncPolygonClient not started — call start() first")
        return self._client

    async def _get(self, path: str, params: dict[str, Any] | None = None, ticker: str | None = None) -> dict[str, Any]:
        client = self._require_client()
        full_params = self._params_with_auth(params)
        attempt = 0
        while True:
            try:
                resp = await client.get(path, params=full_params)
            except (httpx.TimeoutException, httpx.ConnectError) as e:
                if attempt < self.max_retries:
                    await asyncio.sleep(_backoff_seconds(attempt))
                    attempt += 1
                    continue
                if isinstance(e, httpx.ConnectError):
                    raise PolygonError(f"Connection error: {e}") from e
                raise PolygonError(f"Timeout: {e}") from e
            if _is_retryable_status(resp.status_code) and attempt < self.max_retries:
                await asyncio.sleep(_backoff_seconds(attempt, _retry_after_seconds(resp.headers)))
                attempt += 1
                continue
            _handle_status(resp.status_code, resp.text, ticker=ticker)
            return resp.json()

    # ─── public methods (same surface as SyncPolygonClient) ──────────
    async def get_daily_bars(self, ticker: str, days: int = 55) -> list[dict[str, Any]] | None:
        today = datetime.now().strftime("%Y-%m-%d")
        start = (datetime.now() - timedelta(days=days + 40)).strftime("%Y-%m-%d")
        data = await self._get(
            _url_daily_bars(ticker, start, today),
            {"adjusted": "true", "sort": "desc", "limit": str(days + 5)},
            ticker=ticker,
        )
        return _parse_daily_bars(data)

    async def get_options_snapshot(
        self,
        underlying: str,
        expiration_date: str | None = None,
        expiration_date_gte: str | None = None,
        expiration_date_lte: str | None = None,
        limit: int = 250,
        follow_pagination: bool = False,
        max_pages: int = DEFAULT_MAX_PAGES,
    ) -> list[dict[str, Any]]:
        """See :meth:`SyncPolygonClient.get_options_snapshot`. Set
        ``follow_pagination=True`` to walk ``next_url`` for the full chain."""
        params: dict[str, Any] = {"limit": str(limit)}
        if expiration_date:
            params["expiration_date"] = expiration_date
        if expiration_date_gte:
            params["expiration_date.gte"] = expiration_date_gte
        if expiration_date_lte:
            params["expiration_date.lte"] = expiration_date_lte
        data = await self._get(_url_options_snapshot(underlying), params, ticker=underlying)
        results = data.get("results", []) or []
        if not follow_pagination:
            return results
        pages = 1
        nxt = _next_url(data)
        while nxt and pages < max_pages:
            path, page_params = _next_request_target(nxt)
            data = await self._get(path, page_params, ticker=underlying)
            results.extend(data.get("results", []) or [])
            nxt = _next_url(data)
            pages += 1
        return results

    async def get_stock_snapshot(self, ticker: str) -> dict[str, Any] | None:
        try:
            data = await self._get(_url_stock_snapshot(ticker), ticker=ticker)
        except TickerNotFound:
            return None
        return data.get("ticker")

    async def get_universal_snapshot(self, tickers: list[str] | str) -> list[dict[str, Any]]:
        if isinstance(tickers, str):
            tickers = [tickers]
        resolved = [_resolve_ticker(t) for t in tickers]
        data = await self._get(
            _url_universal_snapshot(),
            {"ticker.any_of": ",".join(resolved)},
        )
        return data.get("results", []) or []


__all__ = [
    "BASE_URL",
    "INDEX_TICKERS",
    "PolygonError",
    "TickerNotFound",
    "PolygonRateLimited",
    "PolygonAuthError",
    "SyncPolygonClient",
    "AsyncPolygonClient",
]
