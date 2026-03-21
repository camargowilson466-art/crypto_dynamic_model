"""
trade_logger.py — Registro CSV de todos los trades
===================================================
"""

import csv
import os
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from trading.paper_trader import Trade

CSV_PATH = "paper_trades.csv"

COLUMNS = [
    "timestamp_utc",  "event",          "symbol",        "direction",
    "signal_type",    "entry_price",    "exit_price",    "sl",
    "tp1",            "tp2",            "tp3",           "position_size",
    "qty",            "pnl_usdt",       "pnl_pct",       "fees_usdt",
    "rr_ratio",       "atr_entry",      "jens_score",    "entry_signal",
    "entry_score",    "streak",         "hold_hours",    "capital_after",
    "exit_reason",    "tp1_hit",        "tp2_hit",       "vol_regime",
    "category",       "market_phase",   "daily_loss_pct","drawdown_pct",
    "consecutive_losses",
    "leverage",
    "signal_price",     "max_price_seen",   "min_price_seen",   "quality_score",
]


class TradeLogger:

    def __init__(self, path: str = CSV_PATH):
        self.path = path
        if not os.path.exists(self.path):
            self._write_header()

    def log_open(self, trade: "Trade", capital: float, phase: str = "") -> None:
        self._write_row(trade, "OPEN", capital, phase)

    def log_close(
        self,
        trade         : "Trade",
        capital       : float,
        daily_loss_pct: float = 0.0,
        dd_pct        : float = 0.0,
        consec_loss   : int   = 0,
        phase         : str   = "",
    ) -> None:
        self._write_row(trade, "CLOSE", capital, phase,
                        daily_loss_pct, dd_pct, consec_loss)

    def _write_header(self) -> None:
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(COLUMNS)

    def _write_row(
        self,
        t             : "Trade",
        event         : str,
        capital       : float,
        phase         : str   = "",
        daily_loss_pct: float = 0.0,
        dd_pct        : float = 0.0,
        consec        : int   = 0,
    ) -> None:
        from datetime import datetime, timezone
        row = {
            "timestamp_utc"     : datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "event"             : event,
            "symbol"            : t.symbol,
            "direction"         : t.direction,
            "signal_type"       : t.signal_type,
            "entry_price"       : t.entry_price,
            "exit_price"        : t.exit_price or "",
            "sl"                : t.sl,
            "tp1"               : t.tp1,
            "tp2"               : t.tp2,
            "tp3"               : t.tp3,
            "position_size"     : t.position_size,
            "qty"               : t.qty,
            "pnl_usdt"          : t.pnl_usdt,
            "pnl_pct"           : t.pnl_pct,
            "fees_usdt"         : round(t.fees_usdt, 6),
            "rr_ratio"          : t.rr_ratio,
            "atr_entry"         : t.atr_entry,
            "jens_score"        : t.jens_score,
            "entry_signal"      : t.entry_signal,
            "entry_score"       : t.entry_score,
            "streak"            : t.streak,
            "hold_hours"        : round(t.hold_hours(), 2),
            "capital_after"     : capital,
            "exit_reason"       : t.exit_reason or "",
            "tp1_hit"           : t.tp1_hit,
            "tp2_hit"           : t.tp2_hit,
            "vol_regime"        : t.vol_regime,
            "category"          : t.category,
            "market_phase"      : phase,
            "daily_loss_pct"    : daily_loss_pct,
            "drawdown_pct"      : dd_pct,
            "consecutive_losses": consec,
            "leverage"          : getattr(t, "leverage", 1),
            "signal_price"      : getattr(t, "signal_price", ""),
            "max_price_seen"    : getattr(t, "max_price_seen", ""),
            "min_price_seen"    : getattr(t, "min_price_seen", ""),
            "quality_score"     : getattr(t, "quality_score", ""),
        }
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=COLUMNS).writerow(row)
