"""
trading/binance_calibrator.py
==============================
DEPRECADO — Alias de compatibilidad.
La lógica real está en trading/binance_backtester.py.

Mantener este archivo para no romper imports existentes en:
  - scanner/live_mode.py  (Thread 8 llama calibrar_desde_binance)
  - trading/kelly_optimizer.py
  - trading/leverage_optimizer.py
  - trading/stats_engine.py
"""

from trading.binance_backtester import (   # noqa: F401
    run_backtest,
    calibrar_desde_binance,
    _get_universe,
    _get_ohlcv as _descargar_klines,
    _get_taker_ratio as _descargar_taker_ratio,
)

__all__ = [
    "run_backtest",
    "calibrar_desde_binance",
    "_get_universe",
    "_descargar_klines",
    "_descargar_taker_ratio",
]
