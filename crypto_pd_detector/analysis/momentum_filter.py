"""
momentum_filter.py
──────────────────
Módulo liviano que porta la lógica del Bot A (altcoin_momentum_scanner)
al interior del detector, sin llamadas REST ni proceso separado.

Usa datos que el SymbolStore ya tiene en memoria:
  - df        → klines como pandas DataFrame (columnas: open, high, low, close, volume)
  - orderbook → dict con claves 'bids' y 'asks' (listas de [price, qty])

Función pública:
  run_momentum_filter(df, orderbook) → (passed: bool, score: float)

Requiere mínimo 40 velas (para gann_breakout).
Si hay menos datos, retorna (False, 0.0).
"""

import pandas as pd
import logging

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Parámetro de corte (mismo que Bot A: 3 de 4)
# ──────────────────────────────────────────────
SCORE_THRESHOLD = 0.75


# ──────────────────────────────────────────────
# Feature 1: ATR compression
# ──────────────────────────────────────────────
def _compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low   = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close  = (df["low"]  - df["close"].shift()).abs()
    tr  = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr = tr.rolling(period).mean()
    return atr


def _atr_compression(atr: pd.Series) -> int:
    """1 si la ATR actual está comprimida (< 70 % de su media histórica)."""
    atr_mean = atr.mean()
    return 1 if atr.iloc[-1] < atr_mean * 0.7 else 0


# ──────────────────────────────────────────────
# Feature 2: Gann breakout (slope acceleration)
# ──────────────────────────────────────────────
def _gann_breakout(price) -> int:
    """1 si la pendiente reciente acelera >50 % respecto a la anterior."""
    slope_now  = (price[-1]  - price[-20]) / 20
    slope_prev = (price[-20] - price[-40]) / 20
    return 1 if slope_now > slope_prev * 1.5 else 0


# ──────────────────────────────────────────────
# Feature 3: Volume cluster
# ──────────────────────────────────────────────
def _volume_cluster(df: pd.DataFrame) -> int:
    """1 si el volumen de la última vela supera 2× la media."""
    volume_mean = df["volume"].mean()
    last_volume = df["volume"].iloc[-1]
    return 1 if last_volume > volume_mean * 2 else 0


# ──────────────────────────────────────────────
# Feature 4: Liquidity imbalance
# ──────────────────────────────────────────────
def _liquidity_imbalance(bids: list, asks: list) -> int:
    """1 si la presión compradora supera 1.5× la vendedora."""
    bid_vol = sum(b[1] for b in bids)
    ask_vol = sum(a[1] for a in asks)
    if ask_vol == 0:
        return 0
    return 1 if (bid_vol / ask_vol) > 1.5 else 0


# ──────────────────────────────────────────────
# Función pública principal
# ──────────────────────────────────────────────
def run_momentum_filter(
    df: pd.DataFrame,
    orderbook: dict,
) -> tuple[bool, float]:
    """
    Evalúa las 4 señales de momentum sobre datos ya en memoria.

    Parámetros
    ----------
    df : pd.DataFrame
        Klines del símbolo. Columnas requeridas: open, high, low, close, volume.
        Mínimo 40 filas (requerido por gann_breakout).
    orderbook : dict
        {"bids": [[price, qty], ...], "asks": [[price, qty], ...]}
        Formato estándar ccxt.

    Retorna
    -------
    (passed, score)
        passed : bool  — True si score > SCORE_THRESHOLD (≥ 3 de 4 señales)
        score  : float — valor entre 0.0 y 1.0
    """
    # Guardia: datos insuficientes
    if df is None or len(df) < 40:
        return False, 0.0

    try:
        bids = orderbook.get("bids", [])
        asks = orderbook.get("asks", [])

        atr            = _compute_atr(df)
        atr_signal     = _atr_compression(atr)
        gann_signal    = _gann_breakout(df["close"].values)
        volume_signal  = _volume_cluster(df)
        liq_signal     = _liquidity_imbalance(bids, asks)

        score = 0.25 * (atr_signal + gann_signal + volume_signal + liq_signal)
        passed = score >= SCORE_THRESHOLD

        return passed, round(score, 2)

    except Exception as exc:
        logger.warning("[MOMENTUM_FILTER] Error en %s: %s", df.index[-1] if hasattr(df, 'index') else '?', exc)
        return False, 0.0
