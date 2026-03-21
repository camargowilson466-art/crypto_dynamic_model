"""
execution/exit_manager.py — Scaled 25/25/25/25 exit strategy.

Manages tranche exits for open short positions.
After each tranche fills, the stop-loss is moved to lock profit.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import config
from execution.short_executor import ShortPosition
from execution.risk_manager import RiskManager

logger = logging.getLogger(__name__)


@dataclass
class TrancheState:
    index: int                  # 0-3
    target_pct: float           # negative = profit for short (e.g. -0.10 = -10%)
    size_fraction: float        # fraction of total position (0.25)
    filled: bool = False
    fill_price: Optional[float] = None
    fill_time: Optional[datetime] = None
    pnl_usd: float = 0.0


@dataclass
class ExitState:
    symbol: str
    position: ShortPosition
    tranches: list[TrancheState] = field(default_factory=list)
    current_stop: float = 0.0
    trailing_reference: float = 0.0
    closed: bool = False

    def all_filled(self) -> bool:
        return all(t.filled for t in self.tranches)

    def total_pnl(self) -> float:
        return sum(t.pnl_usd for t in self.tranches)

    def unrealized_pnl(self, current_price: float) -> float:
        """Mark-to-market PnL for unfilled tranches (positive = profit on short)."""
        if self.closed or current_price <= 0:
            return 0.0
        pos = self.position
        unfilled_fraction = sum(t.size_fraction for t in self.tranches if not t.filled)
        if unfilled_fraction <= 0 or pos.entry_price <= 0:
            return 0.0
        unfilled_usd = pos.position_size_usd * unfilled_fraction
        qty = unfilled_usd / pos.entry_price
        return (pos.entry_price - current_price) * qty


class ExitManager:
    """
    Tracks and executes the 25/25/25/25 exit strategy.
    Call on_price_update() on every tick.
    """

    def __init__(self, risk_manager: RiskManager):
        self.risk = risk_manager
        self._exits: dict[str, ExitState] = {}

    # ------------------------------------------------------------------
    # Register a new position
    # ------------------------------------------------------------------

    def register(self, pos: ShortPosition) -> ExitState:
        entry = pos.entry_price
        t1_pct = -config.SHORT_TARGET_1_PCT     # -0.10
        t2_pct = -config.SHORT_TARGET_2_PCT     # -0.25
        t3_pct = -config.SHORT_TARGET_3_PCT     # -0.40
        # Tranche 4 = trailing, no fixed target

        tranches = [
            TrancheState(0, t1_pct, config.TRANCHE_SIZE),
            TrancheState(1, t2_pct, config.TRANCHE_SIZE),
            TrancheState(2, t3_pct, config.TRANCHE_SIZE),
            TrancheState(3, 0.0,   config.TRANCHE_SIZE),  # trailing
        ]

        state = ExitState(
            symbol=pos.symbol,
            position=pos,
            tranches=tranches,
            current_stop=pos.stop_loss,
            trailing_reference=entry,
        )
        self._exits[pos.symbol] = state
        logger.info("[%s] Exit manager registered. Entry: %.6f", pos.symbol, entry)
        return state

    # ------------------------------------------------------------------
    # Price update handler
    # ------------------------------------------------------------------

    def on_price_update(self, symbol: str, current_price: float) -> list[str]:
        """
        Check if any tranches should be filled or stops adjusted.
        Returns list of action strings for logging/alerts.
        """
        state = self._exits.get(symbol)
        if state is None or state.closed:
            return []

        actions: list[str] = []
        entry = state.position.entry_price
        tranches = state.tranches

        # --- Stop hit check ---
        if current_price >= state.current_stop:
            self._close_remaining(state, current_price, reason="STOP")
            self.risk.on_position_closed(state.total_pnl())
            actions.append(f"[{symbol}] STOP HIT @ {current_price:.6f} | Total PnL: ${state.total_pnl():.2f}")
            return actions

        # --- Tranche fills ---
        for t in tranches:
            if t.filled:
                continue

            if t.index < 3:
                # Fixed target tranche
                target_price = entry * (1 + t.target_pct)   # below entry for short
                if current_price <= target_price:
                    self._fill_tranche(t, current_price, state)
                    actions.append(
                        f"[{symbol}] Tranche {t.index+1}/4 FILLED @ {current_price:.6f} "
                        f"({t.target_pct*100:.0f}%) | PnL tranche: ${t.pnl_usd:.2f}"
                    )
                    # Move stop after tranche 1
                    if t.index == 0:
                        state.current_stop = entry  # break-even
                        actions.append(f"[{symbol}] Stop moved to break-even @ {entry:.6f}")
                    elif t.index == 1:
                        state.current_stop = entry * (1 - config.SHORT_TARGET_1_PCT)  # lock T1 profit
                        actions.append(f"[{symbol}] Stop moved to -10% profit lock @ {state.current_stop:.6f}")
            else:
                # Trailing stop tranche (index 3)
                # Update trailing reference if price moves in our favor
                if current_price < state.trailing_reference:
                    state.trailing_reference = current_price

                trailing_stop = state.trailing_reference * (1 + config.SHORT_TRAILING_PCT)
                if current_price >= trailing_stop:
                    self._fill_tranche(t, current_price, state)
                    self._close_remaining(state, current_price, reason="TRAILING")
                    actions.append(
                        f"[{symbol}] Trailing stop hit @ {current_price:.6f} | "
                        f"PnL tranche: ${t.pnl_usd:.2f}"
                    )

        if state.all_filled():
            state.closed = True
            self.risk.on_position_closed(state.total_pnl())
            actions.append(f"[{symbol}] ALL TRANCHES FILLED | Total PnL: ${state.total_pnl():.2f}")

        return actions

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _fill_tranche(self, t: TrancheState, price: float, state: ExitState) -> None:
        t.filled = True
        t.fill_price = price
        t.fill_time = datetime.now(timezone.utc)
        pos = state.position
        tranche_size_usd = pos.position_size_usd * t.size_fraction
        qty = tranche_size_usd / pos.entry_price
        pnl = (pos.entry_price - price) * qty   # profit on short
        t.pnl_usd = pnl
        logger.info(
            "[%s] Tranche %d filled @ %.6f | PnL: $%.2f",
            pos.symbol, t.index + 1, price, pnl,
        )

    def _close_remaining(self, state: ExitState, price: float, reason: str) -> None:
        for t in state.tranches:
            if not t.filled:
                self._fill_tranche(t, price, state)
        state.closed = True
        logger.info("[%s] Position closed (%s) | Total PnL: $%.2f", state.symbol, reason, state.total_pnl())

    def get_state(self, symbol: str) -> Optional[ExitState]:
        return self._exits.get(symbol)
