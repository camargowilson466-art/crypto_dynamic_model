"""
execution/risk_manager.py — Kelly Criterion sizing + hard risk rules.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Optional

import config

logger = logging.getLogger(__name__)


@dataclass
class RiskState:
    total_capital: float
    daily_start_capital: float
    daily_pnl: float = 0.0
    trading_halted: bool = False
    halt_reason: str = ""
    open_positions: int = 0
    today: date = field(default_factory=lambda: datetime.now(timezone.utc).date())


class RiskManager:
    """
    Central risk controller.

    Call before_trade() before any entry; it returns False if the trade
    should be blocked. Call update_pnl() after each fill.
    """

    def __init__(self, total_capital: float):
        self.state = RiskState(
            total_capital=total_capital,
            daily_start_capital=total_capital,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def before_trade(
        self,
        entry_price: float,
        stop_loss: float,
        target: float,
        proposed_size_pct: float,
    ) -> tuple[bool, float, str]:
        """
        Validate trade against all risk rules.

        Returns:
            (allowed: bool, final_size_pct: float, reason: str)
        """
        self._reset_day_if_needed()

        if self.state.trading_halted:
            return False, 0.0, f"Trading halted: {self.state.halt_reason}"

        # Max concurrent positions
        if self.state.open_positions >= config.MAX_CONCURRENT_POSITIONS:
            return False, 0.0, f"Max concurrent positions ({config.MAX_CONCURRENT_POSITIONS}) reached"

        # Daily loss limit
        daily_loss_pct = self.state.daily_pnl / (self.state.daily_start_capital + 1e-9)
        if daily_loss_pct <= -config.DAILY_LOSS_LIMIT_PCT:
            self.state.trading_halted = True
            self.state.halt_reason = f"Daily loss limit hit ({daily_loss_pct*100:.2f}%)"
            return False, 0.0, self.state.halt_reason

        # Minimum R:R check
        risk = abs(entry_price - stop_loss) / (entry_price + 1e-9)
        reward = abs(entry_price - target) / (entry_price + 1e-9)
        rr = reward / (risk + 1e-9)
        if rr < config.MIN_RISK_REWARD:
            return False, 0.0, f"R:R {rr:.2f} below minimum {config.MIN_RISK_REWARD}"

        # Kelly position size cap
        capped_size = min(proposed_size_pct, config.MAX_POSITION_SIZE_PCT)

        return True, capped_size, "OK"

    def on_position_opened(self) -> None:
        self.state.open_positions += 1
        logger.info("Position opened. Open positions: %d", self.state.open_positions)

    def on_position_closed(self, pnl_usd: float) -> None:
        self.state.open_positions = max(0, self.state.open_positions - 1)
        self.state.daily_pnl += pnl_usd
        self.state.total_capital += pnl_usd
        logger.info("Position closed. PnL: $%.2f | Daily PnL: $%.2f | Capital: $%.2f",
                    pnl_usd, self.state.daily_pnl, self.state.total_capital)

    # ------------------------------------------------------------------
    # Kelly Criterion
    # ------------------------------------------------------------------

    @staticmethod
    def kelly_position_size(
        win_rate: float,
        avg_win: float,
        avg_loss: float,
        total_capital: float,
        max_fraction: float = config.MAX_POSITION_SIZE_PCT,
    ) -> float:
        """
        Half-Kelly position size in dollar terms.

        Args:
            win_rate: Historical win rate (e.g. 0.35)
            avg_win:  Average winning trade as fraction (e.g. 0.80)
            avg_loss: Average losing trade as fraction (e.g. 0.25)
        """
        if avg_loss <= 0 or win_rate <= 0:
            return 0.0
        b = avg_win / avg_loss
        q = 1.0 - win_rate
        kelly = (win_rate * b - q) / b
        if kelly <= 0:
            return 0.0
        safe_kelly = kelly * config.KELLY_SAFETY_FRACTION
        return min(safe_kelly, max_fraction) * total_capital

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _reset_day_if_needed(self) -> None:
        today = datetime.now(timezone.utc).date()
        if today != self.state.today:
            logger.info("New trading day. Resetting daily stats.")
            self.state.today = today
            self.state.daily_start_capital = self.state.total_capital
            self.state.daily_pnl = 0.0
            self.state.trading_halted = False
            self.state.halt_reason = ""
