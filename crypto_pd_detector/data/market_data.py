"""
data/market_data.py — CoinGecko integration for market cap and sector correlation.

Provides:
  - market_cap_usd per token   → enables large_market_cap (+15) and micro_cap (-20) signals
  - sector_also_moving per token → enables sector_correlation (+25) and
                                    consistent_buyer_profile (+10) signals

Refresh strategy:
  - Symbol map (symbol → CoinGecko ID): built once at startup from top-500 by market cap.
    Covers virtually all micro-caps on Binance.
  - Market cap + 24h change: refreshed every MARKET_DATA_REFRESH_SECONDS (default 3600s).
  - Sector correlation: recomputed on every market cap refresh using internal price
    correlation within the active watchlist — no extra API call required.

Rate limits:
  - CoinGecko free (no key): 30 req/min, adequate for hourly refresh.
  - With COINGECKO_API_KEY (demo key, free): same limit but more stable.
  - This module uses at most 2 requests per refresh cycle.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import aiohttp
import requests

import config

logger = logging.getLogger(__name__)

COINGECKO_BASE = "https://api.coingecko.com/api/v3"
_HEADERS = {"accept": "application/json"}


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

class MarketDataCache:
    """In-memory cache for market cap and sector correlation data."""

    def __init__(self) -> None:
        self._market_cap: dict[str, float] = {}       # base_symbol → USD market cap
        self._price_change_24h: dict[str, float] = {} # base_symbol → 24h price change %
        self._symbol_to_id: dict[str, str] = {}       # base_symbol → coingecko_id
        self._sector_moving: set[str] = set()         # base symbols where sector is moving
        self._last_refresh: float = 0.0
        self._map_built: bool = False
        # Contract address cache: base_symbol → (chain, address) or None
        self._contract_cache: dict[str, Optional[tuple[str, str]]] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_market_cap(self, binance_symbol: str) -> Optional[float]:
        """Return market cap in USD for a Binance symbol, or None if unknown."""
        return self._market_cap.get(_base(binance_symbol))

    async def get_contract_address(
        self,
        session: aiohttp.ClientSession,
        binance_symbol: str,
    ) -> Optional[tuple[str, str]]:
        """
        Return (chain, contract_address) for a Binance symbol, or None if unknown.
        Fetches from CoinGecko /coins/{id} on first call; cached permanently per run.
        Priority: ethereum > binance-smart-chain
        """
        base = _base(binance_symbol)
        if base in self._contract_cache:
            return self._contract_cache[base]

        cg_id = self._symbol_to_id.get(base)
        if not cg_id:
            self._contract_cache[base] = None
            return None

        url = (
            f"{COINGECKO_BASE}/coins/{cg_id}"
            f"?localization=false&tickers=false&market_data=false"
            f"&community_data=false&developer_data=false"
        )
        if config.COINGECKO_API_KEY:
            url += f"&x_cg_demo_api_key={config.COINGECKO_API_KEY}"

        data = await _get_json(session, url)
        if not data:
            self._contract_cache[base] = None
            return None

        platforms = data.get("platforms", {})
        if platforms.get("ethereum"):
            result: Optional[tuple[str, str]] = ("eth", platforms["ethereum"])
        elif platforms.get("binance-smart-chain"):
            result = ("bsc", platforms["binance-smart-chain"])
        else:
            result = None

        self._contract_cache[base] = result
        logger.debug("Contract address for %s: %s", binance_symbol, result)
        return result

    def is_sector_moving(self, binance_symbol: str) -> bool:
        """Return True if 3+ watchlist tokens in the same direction moved >X% in 24h."""
        return _base(binance_symbol) in self._sector_moving

    async def refresh(
        self,
        session: aiohttp.ClientSession,
        watchlist: list[str],
    ) -> None:
        """
        Refresh market data if cache TTL has expired.
        Safe to call on every analysis cycle — internally rate-limited.
        """
        now = time.time()
        if now - self._last_refresh < config.MARKET_DATA_REFRESH_SECONDS:
            return
        self._last_refresh = now

        # Step 1 — build symbol → CoinGecko ID map (once at startup)
        if not self._map_built:
            await self._build_symbol_map(session)

        # Step 2 — refresh market cap for current watchlist tokens
        ids = [
            self._symbol_to_id[_base(s)]
            for s in watchlist
            if _base(s) in self._symbol_to_id
        ]
        if ids:
            await self._fetch_market_data(session, ids)

        # Step 3 — recompute sector correlation from 24h price moves
        self._compute_sector_correlation(watchlist)

        logger.info(
            "MarketData refreshed: %d tokens with cap data, sector_moving=%d symbols",
            len(self._market_cap),
            len(self._sector_moving),
        )

    # ------------------------------------------------------------------
    # Internal: symbol map
    # ------------------------------------------------------------------

    async def _build_symbol_map(self, session: aiohttp.ClientSession) -> None:
        """
        Fetch top 500 coins by market cap from CoinGecko.
        Builds base_symbol → coingecko_id mapping.
        First occurrence = highest market cap for that symbol (e.g. btc → bitcoin,
        not bitcoin-cash or bitcoin-sv).
        Also pre-populates market cap and 24h change for those 500 coins.
        """
        url = (
            f"{COINGECKO_BASE}/coins/markets"
            f"?vs_currency=usd&order=market_cap_desc&per_page=500&page=1"
            f"&sparkline=false&price_change_percentage=24h"
        )
        if config.COINGECKO_API_KEY:
            url += f"&x_cg_demo_api_key={config.COINGECKO_API_KEY}"

        data = await _get_json(session, url)
        if not data:
            logger.warning("CoinGecko symbol map build failed — market cap signals disabled")
            return

        for coin in data:
            sym = coin.get("symbol", "").lower()
            cid = coin.get("id", "")
            if not sym or not cid:
                continue
            if sym not in self._symbol_to_id:
                self._symbol_to_id[sym] = cid

            # Pre-populate from this response (avoids a second call for top-500)
            mc = coin.get("market_cap")
            pc = coin.get("price_change_percentage_24h")
            if mc is not None:
                self._market_cap[sym] = float(mc)
            if pc is not None:
                self._price_change_24h[sym] = float(pc)

        self._map_built = True
        logger.info(
            "CoinGecko symbol map built: %d known symbols (top-500 by market cap)",
            len(self._symbol_to_id),
        )

    # ------------------------------------------------------------------
    # Internal: market data refresh
    # ------------------------------------------------------------------

    async def _fetch_market_data(
        self,
        session: aiohttp.ClientSession,
        ids: list[str],
    ) -> None:
        """
        Fetch current market cap and 24h price change for a list of CoinGecko IDs.
        Batches up to 250 IDs per request.
        """
        for i in range(0, len(ids), 250):
            chunk = ids[i : i + 250]
            ids_str = ",".join(chunk)
            url = (
                f"{COINGECKO_BASE}/coins/markets"
                f"?vs_currency=usd&ids={ids_str}&order=market_cap_desc"
                f"&sparkline=false&price_change_percentage=24h"
            )
            if config.COINGECKO_API_KEY:
                url += f"&x_cg_demo_api_key={config.COINGECKO_API_KEY}"

            data = await _get_json(session, url)
            if not data:
                continue

            for coin in data:
                sym = coin.get("symbol", "").lower()
                mc = coin.get("market_cap")
                pc = coin.get("price_change_percentage_24h")
                if sym:
                    if mc is not None:
                        self._market_cap[sym] = float(mc)
                    if pc is not None:
                        self._price_change_24h[sym] = float(pc)

    # ------------------------------------------------------------------
    # Internal: sector correlation
    # ------------------------------------------------------------------

    def _compute_sector_correlation(self, watchlist: list[str]) -> None:
        """
        Infer sector movement from price correlation within the active watchlist.

        Logic: if SECTOR_MIN_TOKENS_MOVING or more tokens in the watchlist have
        moved >= SECTOR_MOVE_PCT in the same direction over the last 24h, all
        of them are flagged as sector_moving.

        This requires no category data — it uses CoinGecko 24h price change.
        The intuition: a broad move across many small-caps simultaneously is
        more likely macro/sector rotation than individual P&D.
        """
        bases = [_base(s) for s in watchlist]
        changes = {b: self._price_change_24h.get(b, 0.0) for b in bases}

        rising  = [b for b, c in changes.items() if c >= config.SECTOR_MOVE_PCT]
        falling = [b for b, c in changes.items() if c <= -config.SECTOR_MOVE_PCT]

        self._sector_moving.clear()
        if len(rising) >= config.SECTOR_MIN_TOKENS_MOVING:
            self._sector_moving.update(rising)
            logger.debug(
                "Sector rising: %d tokens (>= +%.0f%% in 24h): %s",
                len(rising), config.SECTOR_MOVE_PCT, rising[:5],
            )
        if len(falling) >= config.SECTOR_MIN_TOKENS_MOVING:
            self._sector_moving.update(falling)
            logger.debug(
                "Sector falling: %d tokens (<= -%.0f%% in 24h): %s",
                len(falling), config.SECTOR_MOVE_PCT, falling[:5],
            )


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

market_cache = MarketDataCache()


# ---------------------------------------------------------------------------
# HTTP helper — aiohttp with requests fallback
# ---------------------------------------------------------------------------

async def _get_json(session: aiohttp.ClientSession, url: str):
    """GET JSON from CoinGecko. Falls back to requests if aiohttp fails."""
    try:
        async with session.get(
            url,
            headers=_HEADERS,
            timeout=aiohttp.ClientTimeout(total=15),
        ) as r:
            if r.status == 429:
                logger.warning("CoinGecko rate limit (429) — skipping this refresh cycle")
                return None
            if r.status != 200:
                logger.warning("CoinGecko HTTP %d — url: %s", r.status, url[:100])
                return None
            return await r.json()
    except Exception:
        pass

    # Sync fallback
    try:
        resp = requests.get(url, headers=_HEADERS, timeout=15)
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code == 429:
            logger.warning("CoinGecko rate limit (429, sync fallback)")
    except Exception as e:
        logger.debug("CoinGecko sync fallback failed: %s", e)

    return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _base(symbol: str) -> str:
    """
    Convert Binance trading symbol to lowercase base coin.
    BTCUSDT → btc, ETHBUSD → eth, HBARUSDT → hbar
    """
    s = symbol.upper()
    for suffix in ("USDT", "BUSD", "USDC", "BTC", "ETH", "BNB"):
        if s.endswith(suffix):
            return s[: -len(suffix)].lower()
    return symbol.lower()
