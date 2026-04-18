"""
data/social.py — Social sentiment layer.

News verification strategy (in priority order):
  1. CryptoPanic API  — symbol-specific, tagged news. Used when CRYPTOPANIC_API_KEY is set.
  2. RSS fallback     — CoinDesk + CryptoPanic RSS. Used when no API key or API fails.

Mention spike: stub — wire to Telegram Bot API or LunarCrush in production.

Refresh:
  - CryptoPanic: batch refresh via refresh_social_cache(session, watchlist), called
    from main.py every CP_REFRESH_SECONDS (default 300s = 5 min).
  - RSS: lazy refresh inside fetch_social(), every RSS_REFRESH_SECONDS (300s).

data_available semantics:
  - True  → we actively fetched news and can penalize for absence with no_verifiable_news
  - False → no data source responded; do NOT penalize the token
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Optional

import aiohttp
import requests

import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------

# Mention history: symbol → deque of (timestamp, count)
_mention_history: dict[str, deque] = defaultdict(lambda: deque(maxlen=200))

# CryptoPanic cache: base_symbol → list of (published_at_epoch, title)
_cp_cache: dict[str, list[tuple[float, str]]] = defaultdict(list)
_last_cp_refresh: float = 0.0
_cp_available: bool = False   # True after first successful API response

# RSS fallback cache
_rss_cache: dict[str, list[str]] = {}
_last_rss_fetch: float = 0.0

RSS_REFRESH_SECONDS = 300
RSS_FEEDS = [
    "https://cryptopanic.com/news/rss/",
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
]


# ---------------------------------------------------------------------------
# Public dataclass
# ---------------------------------------------------------------------------

_LISTING_KEYWORDS = [
    "listed on binance", "listed on coinbase", "listed on kraken",
    "listed on bybit", "listed on okx", "exchange listing",
    "now trading on", "officially listed", "new listing",
]


@dataclass
class SocialData:
    symbol: str
    mention_spike_pct: float = 0.0
    verified_news_found: bool = False
    telegram_signal_group_spike: bool = False
    exchange_listing: bool = False   # True if recent major-exchange listing detected in news
    data_available: bool = False


# ---------------------------------------------------------------------------
# Batch refresh (called from main.py loop, not per-symbol)
# ---------------------------------------------------------------------------

async def refresh_social_cache(
    session: aiohttp.ClientSession,
    watchlist: list[str],
) -> None:
    """
    Batch-refresh news data for all watchlist symbols.
    Called from main.py every CP_REFRESH_SECONDS seconds.
    Uses CryptoPanic API if key is configured, otherwise RSS.
    """
    global _last_cp_refresh

    now = time.time()
    if now - _last_cp_refresh < config.CP_REFRESH_SECONDS:
        return
    _last_cp_refresh = now

    if config.CRYPTOPANIC_API_KEY:
        await _refresh_cryptopanic(session, watchlist)
    else:
        await _maybe_refresh_rss(session)


# ---------------------------------------------------------------------------
# Per-symbol fetch (called from _analyze_inner on every analysis)
# ---------------------------------------------------------------------------

async def fetch_social(session: aiohttp.ClientSession, symbol: str) -> SocialData:
    """Return social data for a single symbol, reading from cache."""
    result = SocialData(symbol=symbol)
    base = _base(symbol)

    if config.CRYPTOPANIC_API_KEY and _cp_available:
        # Use CryptoPanic cache (populated by refresh_social_cache)
        cutoff = time.time() - config.CP_NEWS_MAX_AGE_HOURS * 3600
        recent = [title for ts, title in _cp_cache.get(base, []) if ts >= cutoff]
        result.verified_news_found = len(recent) > 0
        result.exchange_listing = _check_exchange_listing(recent)
        result.data_available = True
    else:
        # Fall back to RSS
        result.verified_news_found = _check_rss_news(base)
        all_headlines = _rss_cache.get("__all__", [])
        result.exchange_listing = _check_exchange_listing(
            [h for h in all_headlines if base in h]
        )
        result.data_available = len(all_headlines) > 0

    result.mention_spike_pct = _compute_mention_spike(symbol)
    return result


# ---------------------------------------------------------------------------
# CryptoPanic API
# ---------------------------------------------------------------------------

async def _refresh_cryptopanic(
    session: aiohttp.ClientSession,
    watchlist: list[str],
) -> None:
    """
    Fetch recent news from CryptoPanic API for all watchlist symbols in one request.
    Populates _cp_cache[base_symbol] = [(published_epoch, title), ...]
    """
    global _cp_available

    bases = [_base(s) for s in watchlist]
    # CryptoPanic accepts comma-separated currency codes (uppercase)
    currencies = ",".join(b.upper() for b in bases[:50])  # max 50 per request

    url = (
        f"https://cryptopanic.com/api/v1/posts/"
        f"?auth_token={config.CRYPTOPANIC_API_KEY}"
        f"&public=true&kind=news&currencies={currencies}"
    )

    data = await _get_json(session, url)
    if not data:
        logger.debug("CryptoPanic refresh failed — no data returned")
        return

    results = data.get("results", [])
    if not results and "detail" in data:
        logger.warning("CryptoPanic API error: %s", data.get("detail"))
        return

    # Clear stale entries older than CP_NEWS_MAX_AGE_HOURS * 2
    cutoff = time.time() - config.CP_NEWS_MAX_AGE_HOURS * 3600 * 2
    for base in list(_cp_cache.keys()):
        _cp_cache[base] = [(ts, t) for ts, t in _cp_cache[base] if ts >= cutoff]

    # Populate cache from API response
    new_count = 0
    for post in results:
        title = post.get("title", "")
        published_raw = post.get("published_at", "")
        try:
            from datetime import datetime, timezone
            published_epoch = datetime.fromisoformat(
                published_raw.replace("Z", "+00:00")
            ).timestamp()
        except Exception:
            published_epoch = time.time()

        for currency in post.get("currencies", []):
            code = currency.get("code", "").lower()
            if code:
                _cp_cache[code].append((published_epoch, title))
                new_count += 1

    _cp_available = True
    logger.info(
        "CryptoPanic refreshed: %d posts, %d symbol-mentions cached",
        len(results), new_count,
    )


# ---------------------------------------------------------------------------
# RSS fallback
# ---------------------------------------------------------------------------

async def _maybe_refresh_rss(session: aiohttp.ClientSession) -> None:
    global _last_rss_fetch
    if time.time() - _last_rss_fetch < RSS_REFRESH_SECONDS:
        return
    _last_rss_fetch = time.time()

    headlines: list[str] = []
    for url in RSS_FEEDS:
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=8)) as r:
                text = await r.text()
                headlines.extend(_parse_rss_titles(text))
        except Exception:
            # Try requests fallback
            try:
                resp = requests.get(url, timeout=8)
                if resp.status_code == 200:
                    headlines.extend(_parse_rss_titles(resp.text))
            except Exception:
                logger.debug("RSS fetch failed (both aiohttp and requests): %s", url)

    _rss_cache["__all__"] = [h.lower() for h in headlines]
    logger.debug("RSS refreshed: %d headlines", len(headlines))


def _parse_rss_titles(xml: str) -> list[str]:
    import re
    return re.findall(r"<title>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?</title>", xml, re.DOTALL)


def _check_exchange_listing(titles: list[str]) -> bool:
    """Return True if any title matches exchange-listing keywords."""
    for title in titles:
        t = title.lower()
        if any(kw in t for kw in _LISTING_KEYWORDS):
            return True
    return False


def _check_rss_news(base_coin: str) -> bool:
    headlines = _rss_cache.get("__all__", [])
    token = base_coin.lower()
    return any(token in h for h in headlines)


# ---------------------------------------------------------------------------
# Mention spike (stub)
# ---------------------------------------------------------------------------

def record_mention(symbol: str, count: int = 1) -> None:
    """Call this from any social listener to record a mention event."""
    _mention_history[symbol].append((time.time(), count))


def _compute_mention_spike(symbol: str) -> float:
    """Compare last 30 min vs prior 30 min mention counts."""
    now = time.time()
    recent_cutoff = now - 1800
    prior_cutoff  = now - 3600

    history = _mention_history[symbol]
    recent = sum(c for t, c in history if t >= recent_cutoff)
    prior  = sum(c for t, c in history if prior_cutoff <= t < recent_cutoff)

    if prior == 0:
        return 0.0
    return (recent - prior) / prior * 100.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _get_json(session: aiohttp.ClientSession, url: str):
    """GET JSON with aiohttp, falls back to requests."""
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as r:
            if r.status == 200:
                return await r.json()
            logger.debug("CryptoPanic HTTP %d", r.status)
    except Exception:
        pass
    try:
        resp = requests.get(url, timeout=10)
        if resp.status_code == 200:
            return resp.json()
    except Exception as e:
        logger.debug("CryptoPanic sync fallback failed: %s", e)
    return None


def _base(symbol: str) -> str:
    """BTCUSDT → btc, ETHBUSD → eth"""
    s = symbol.upper()
    for suffix in ("USDT", "BUSD", "USDC", "BTC", "ETH", "BNB"):
        if s.endswith(suffix):
            return s[: -len(suffix)].lower()
    return symbol.lower()
