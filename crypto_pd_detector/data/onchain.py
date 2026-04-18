"""
data/onchain.py — On-chain wallet concentration via Ethplorer + BSCScan.

Provides:
  - top10_wallet_pct: fraction of supply held by top 10 wallets
    → enables single_wallet_dominance (-25) signal in momentum_classifier
    → enables onchain_score in pattern_scorer

Data sources (in priority order per chain):
  - ETH tokens: Ethplorer free API (no key required, 3 req/s, 10K req/day)
    GET https://api.ethplorer.io/getTopTokenHolders/{address}?apiKey=freekey&limit=10
  - BSC tokens: BSCScan API (requires BSCSCAN_API_KEY in .env)
    GET https://api.bscscan.com/api?module=token&action=tokenholderlist&...

Contract address must be provided by caller (fetched from CoinGecko via market_cache).

Cache TTL: 6 hours — on-chain holder distribution changes slowly.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional

import aiohttp
import requests

import config

logger = logging.getLogger(__name__)

# Cache: symbol → (fetched_at_epoch, OnchainData)
_cache: dict[str, tuple[float, "OnchainData"]] = {}
CACHE_TTL = 6 * 3600   # 6 hours

ETHPLORER_BASE = "https://api.ethplorer.io"
BSCSCAN_BASE   = "https://api.bscscan.com/api"


# ---------------------------------------------------------------------------
# Public dataclass
# ---------------------------------------------------------------------------

@dataclass
class OnchainData:
    symbol: str
    top10_wallet_pct: Optional[float] = None   # 0.0–1.0 fraction of supply
    dormant_wallets_moved: int = 0             # reserved for future (requires Nansen/Arkham)
    exchange_inflow_spike: bool = False        # reserved for future (requires Glassnode)
    data_available: bool = False


# ---------------------------------------------------------------------------
# Public fetch function
# ---------------------------------------------------------------------------

async def fetch_onchain(
    session: aiohttp.ClientSession,
    symbol: str,
    contract_info: Optional[tuple[str, str]] = None,
) -> OnchainData:
    """
    Fetch on-chain wallet concentration for a token.

    contract_info: (chain, address) tuple from market_cache.get_contract_address().
    Returns empty OnchainData if no contract or API unavailable.
    Results are cached for CACHE_TTL seconds.
    """
    result = OnchainData(symbol=symbol)

    if not contract_info:
        return result

    chain, address = contract_info
    if not address:
        return result

    # Check cache
    cached = _cache.get(symbol)
    if cached and (time.time() - cached[0]) < CACHE_TTL:
        return cached[1]

    try:
        if chain == "eth":
            holders = await _fetch_ethplorer_holders(session, address)
        elif chain == "bsc" and config.BSCSCAN_API_KEY:
            holders = await _fetch_bscscan_holders(session, address)
        else:
            holders = []

        if holders:
            result.top10_wallet_pct = min(1.0, sum(holders[:10]))
            result.data_available = True
            logger.debug(
                "On-chain %s [%s]: top-10 hold %.1f%%",
                symbol, chain, result.top10_wallet_pct * 100,
            )
    except Exception as e:
        logger.debug("On-chain fetch failed for %s: %s", symbol, e)

    _cache[symbol] = (time.time(), result)
    return result


# ---------------------------------------------------------------------------
# Ethplorer (ETH tokens — free, no key needed)
# ---------------------------------------------------------------------------

async def _fetch_ethplorer_holders(
    session: aiohttp.ClientSession,
    contract: str,
) -> list[float]:
    """
    Returns list of fractions (0.0–1.0) per top holder, sorted descending.
    Ethplorer returns `share` as percentage (0–100).
    """
    url = f"{ETHPLORER_BASE}/getTopTokenHolders/{contract}?apiKey=freekey&limit=10"
    data = await _get_json(session, url)
    if not data or "holders" not in data:
        return []
    return [float(h.get("share", 0)) / 100.0 for h in data["holders"]]


# ---------------------------------------------------------------------------
# BSCScan (BSC tokens — requires BSCSCAN_API_KEY)
# ---------------------------------------------------------------------------

async def _fetch_bscscan_holders(
    session: aiohttp.ClientSession,
    contract: str,
) -> list[float]:
    """
    BSCScan tokenholderlist does not return percentages — needs total supply
    to calculate fractions. Two API calls per token.
    """
    # Step 1: total supply
    supply_url = (
        f"{BSCSCAN_BASE}?module=stats&action=tokensupply"
        f"&contractaddress={contract}&apikey={config.BSCSCAN_API_KEY}"
    )
    supply_data = await _get_json(session, supply_url)
    if not supply_data or supply_data.get("status") != "1":
        return []
    try:
        total_supply = float(supply_data.get("result", 0))
    except (ValueError, TypeError):
        return []
    if total_supply <= 0:
        return []

    # Step 2: top 10 holders
    holders_url = (
        f"{BSCSCAN_BASE}?module=token&action=tokenholderlist"
        f"&contractaddress={contract}&page=1&offset=10"
        f"&apikey={config.BSCSCAN_API_KEY}"
    )
    holders_data = await _get_json(session, holders_url)
    if not holders_data or holders_data.get("status") != "1":
        return []

    fractions = []
    for h in holders_data.get("result", []):
        try:
            fractions.append(float(h.get("TokenHolderQuantity", 0)) / total_supply)
        except (ValueError, TypeError, ZeroDivisionError):
            continue
    return fractions


# ---------------------------------------------------------------------------
# HTTP helper
# ---------------------------------------------------------------------------

async def _get_json(session: aiohttp.ClientSession, url: str):
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as r:
            if r.status == 200:
                return await r.json(content_type=None)
            logger.debug("On-chain HTTP %d: %s", r.status, url[:80])
    except Exception:
        pass
    try:
        resp = requests.get(url, timeout=10)
        if resp.status_code == 200:
            return resp.json()
    except Exception as e:
        logger.debug("On-chain sync fallback failed: %s", e)
    return None
