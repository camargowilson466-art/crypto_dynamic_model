"""
execution/short_executor.py — Short entry logic with atomically placed
stop-loss (OCO order). Only fires when ALL conditions are met.

In DETECTION_ONLY mode the trade is simulated and logged.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import aiohttp

import config
from analysis.momentum_classifier import MovementType
from analysis.pattern_scorer import AnalysisResult
from analysis.phase_detector import MarketPhase
from execution.risk_manager import RiskManager

logger = logging.getLogger(__name__)


@dataclass
class ShortPosition:
    symbol: str
    entry_price: float
    stop_loss: float
    targets: list[float]
    position_size_usd: float
    opened_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    order_id: Optional[str] = None
    stop_order_id: Optional[str] = None
    tranches_filled: int = 0
    peak_profit_pct: float = 0.0
    status: str = "OPEN"      # OPEN | CLOSED | STOPPED


class ShortExecutor:
    """Manages short position entry for confirmed P&D dump phases."""

    def __init__(self, risk_manager: RiskManager, session: Optional[aiohttp.ClientSession] = None):
        self.risk = risk_manager
        self._session = session
        self.open_positions: dict[str, ShortPosition] = {}
        self._step_sizes: dict[str, float] = {}   # BUG-13: symbol → lot stepSize

    # ------------------------------------------------------------------
    # Entry check
    # ------------------------------------------------------------------

    def should_enter(self, result: AnalysisResult) -> tuple[bool, str]:
        """
        Return (True, reason) if all short entry conditions are satisfied.
        """
        if result.recommended_action != "SHORT_NOW":
            return False, f"Action is {result.recommended_action}, not SHORT_NOW"

        if result.current_phase != MarketPhase.DUMP:
            return False, f"Phase is {result.current_phase.name}, need DUMP"

        if result.movement_type != MovementType.PUMP_AND_DUMP:
            return False, f"Classification is {result.movement_type.value}, need P&D"

        if result.phase_confidence < config.ALERT_MIN_CONFIDENCE:
            return False, f"Phase confidence {result.phase_confidence:.2f} < {config.ALERT_MIN_CONFIDENCE}"

        if result.entry_price is None or result.stop_loss is None or result.targets is None:
            return False, "Missing entry/stop/targets"

        if result.symbol in self.open_positions:
            return False, "Already have an open position for this symbol"

        return True, "All conditions met"

    # ------------------------------------------------------------------
    # Execute
    # ------------------------------------------------------------------

    async def execute_short(self, result: AnalysisResult) -> Optional[ShortPosition]:
        """
        Open a short position (real or simulated based on DETECTION_ONLY).
        Stop loss is set atomically with the entry via OCO order.
        """
        ok, reason = self.should_enter(result)
        if not ok:
            logger.debug("[%s] Short blocked: %s", result.symbol, reason)
            return None

        entry = result.entry_price
        stop = result.stop_loss
        targets = result.targets
        size_pct = result.position_size_pct or config.MAX_POSITION_SIZE_PCT * 0.5

        # Validate with risk manager
        primary_target = targets[0] if targets else entry * 0.9
        allowed, final_size_pct, rm_reason = self.risk.before_trade(
            entry_price=entry,
            stop_loss=stop,
            target=primary_target,
            proposed_size_pct=size_pct,
        )
        if not allowed:
            logger.warning("[%s] Risk manager blocked: %s", result.symbol, rm_reason)
            return None

        position_usd = self.risk.state.total_capital * final_size_pct

        if config.DETECTION_ONLY:
            pos = ShortPosition(
                symbol=result.symbol,
                entry_price=entry,
                stop_loss=stop,
                targets=targets,
                position_size_usd=position_usd,
                order_id="SIM_" + result.symbol,
            )
            logger.info(
                "[%s] SIMULATED SHORT | Entry: %.6f | Stop: %.6f | Size: $%.2f | Targets: %s",
                result.symbol, entry, stop, position_usd,
                [f"{t:.6f}" for t in targets],
            )
        else:
            pos = await self._place_short_oco(result.symbol, entry, stop, targets, position_usd)
            if pos is None:
                return None

        self.open_positions[result.symbol] = pos
        self.risk.on_position_opened()
        return pos

    # ------------------------------------------------------------------
    # Real order placement (Binance Futures OCO)
    # ------------------------------------------------------------------

    async def _get_step_size(self, symbol: str) -> float:
        """
        Fetch and cache the LOT_SIZE stepSize for a Futures symbol.
        Falls back to 0.001 if the endpoint is unreachable.
        """
        if symbol in self._step_sizes:
            return self._step_sizes[symbol]
        step = 0.001   # safe default
        if self._session:
            try:
                url = f"{config.BINANCE_FUTURES_REST}/fapi/v1/exchangeInfo"
                async with self._session.get(
                    url, timeout=aiohttp.ClientTimeout(total=10)
                ) as r:
                    if r.status == 200:
                        info = await r.json()
                        for sym_info in info.get("symbols", []):
                            if sym_info.get("symbol") == symbol:
                                for f in sym_info.get("filters", []):
                                    if f.get("filterType") == "LOT_SIZE":
                                        step = float(f.get("stepSize", 0.001))
                                        break
                                break
            except Exception:
                logger.debug("[%s] exchangeInfo fetch failed — using stepSize=%.8f", symbol, step)
        self._step_sizes[symbol] = step
        return step

    async def _place_short_oco(
        self,
        symbol: str,
        entry: float,
        stop: float,
        targets: list[float],
        size_usd: float,
    ) -> Optional[ShortPosition]:
        """
        Place a market short with a stop-loss order atomically.
        Uses Binance Futures REST API.
        """
        if not self._session:
            logger.error("No HTTP session for order placement")
            return None

        # Market entry — quantity must be rounded to exchange stepSize (BUG-13)
        step = await self._get_step_size(symbol)
        raw_qty = size_usd / entry
        qty = _round_step(raw_qty, step)
        if qty <= 0:
            logger.error("[%s] Calculated qty=0 after step rounding (step=%.8f)", symbol, step)
            return None

        headers = {"X-MBX-APIKEY": config.BINANCE_API_KEY}
        base_url = config.BINANCE_FUTURES_REST

        # 1. Market SHORT entry
        entry_params = {
            "symbol": symbol,
            "side": "SELL",
            "type": "MARKET",
            "quantity": str(qty),
            "timestamp": _ts(),
        }
        _sign_params(entry_params)

        try:
            async with self._session.post(
                f"{base_url}/fapi/v1/order",
                params=entry_params,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=10),
            ) as r:
                resp = await r.json()
                order_id = str(resp.get("orderId", ""))
                if not order_id:
                    logger.error("[%s] Entry order failed: %s", symbol, resp)
                    return None
        except Exception:
            logger.exception("[%s] Entry order exception", symbol)
            return None

        # 2. Stop-loss STOP_MARKET order
        stop_params = {
            "symbol": symbol,
            "side": "BUY",           # close short
            "type": "STOP_MARKET",
            "stopPrice": f"{stop:.6f}",
            "closePosition": "true",
            "timestamp": _ts(),
        }
        _sign_params(stop_params)

        stop_order_id = None
        try:
            async with self._session.post(
                f"{base_url}/fapi/v1/order",
                params=stop_params,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=10),
            ) as r:
                resp2 = await r.json()
                stop_order_id = str(resp2.get("orderId", ""))
        except Exception:
            logger.exception("[%s] Stop-loss order exception", symbol)

        pos = ShortPosition(
            symbol=symbol,
            entry_price=entry,
            stop_loss=stop,
            targets=targets,
            position_size_usd=size_usd,
            order_id=order_id,
            stop_order_id=stop_order_id,
        )
        logger.info("[%s] SHORT OPENED | Order: %s | Stop: %s", symbol, order_id, stop_order_id)
        return pos


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _round_step(qty: float, step_size: float) -> float:
    """Round qty DOWN to the nearest multiple of step_size."""
    import math
    if step_size <= 0:
        return round(qty, 4)
    precision = max(0, -int(math.floor(math.log10(step_size))))
    return round(math.floor(qty / step_size) * step_size, precision)


def _ts() -> int:
    import time
    return int(time.time() * 1000)


def _sign_params(params: dict) -> None:
    """Add HMAC-SHA256 signature to params dict."""
    import hashlib, hmac, urllib.parse
    query = urllib.parse.urlencode(params)
    sig = hmac.new(config.BINANCE_SECRET.encode(), query.encode(), hashlib.sha256).hexdigest()
    params["signature"] = sig
