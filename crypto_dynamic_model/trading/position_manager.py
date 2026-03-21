"""
position_manager.py — Gestion de posiciones abiertas
=====================================================
Capa de abstraccion entre PaperTrader y LiveTrader.
Permite cambiar de paper a live sin modificar la logica principal.
"""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from trading.paper_trader import Trade, PaperTrader


class PositionManager:
    """
    Interfaz unificada para consultar posiciones abiertas.
    Soporta tanto paper trading como live trading (fase 2).
    """

    def __init__(self, trader: "PaperTrader"):
        self.trader = trader

    def get_open_positions(self) -> "list[Trade]":
        return list(self.trader.open.values())

    def get_position(self, symbol: str) -> "Trade | None":
        return self.trader.open.get(symbol)

    def has_position(self, symbol: str) -> bool:
        return symbol in self.trader.open

    def count_open(self) -> int:
        return len(self.trader.open)

    def total_unrealized_pnl(self) -> float:
        return sum(t.unrealized_pnl() for t in self.trader.open.values())

    def positions_summary(self) -> list:
        result = []
        for t in self.trader.open.values():
            upnl = t.unrealized_pnl()
            result.append({
                "symbol"   : t.symbol,
                "direction": t.direction,
                "entry"    : t.entry_price,
                "current"  : t.current_price,
                "pnl_usdt" : round(upnl, 4),
                "pnl_pct"  : round(upnl / t.position_size * 100, 2) if t.position_size else 0.0,
                "hold_h"   : round(t.hold_hours(), 2),
                "tp1_hit"  : t.tp1_hit,
                "tp2_hit"  : t.tp2_hit,
            })
        return result
