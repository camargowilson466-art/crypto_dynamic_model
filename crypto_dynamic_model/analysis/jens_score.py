"""
jens_score.py — Score multi-indicador de confirmacion de entrada (0-100)
"""
import numpy as np
import pandas as pd

JENS_MIN_SCORE: float = 55.0


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def calculate_jens_score(df: pd.DataFrame, atr: float) -> dict:
    """
    Score de confirmacion de entrada basado en 5 componentes.

    Args:
        df:  DataFrame OHLCV con columnas open, high, low, close, volume
        atr: ATR actual del simbolo

    Returns:
        dict con: score, quality, confirmed, rr_ratio, components, summary
    """
    closes  = df["close"].values.astype(float)
    volumes = df["volume"].values.astype(float)
    n       = len(closes)
    s       = pd.Series(closes)
    price   = closes[-1]

    # ── 1. MA alignment (30%) ────────────────────────────────
    ma5  = float(_ema(s, 5).iloc[-1])
    ma18 = float(_ema(s, 18).iloc[-1])
    ma50 = float(_ema(s, min(50, n)).iloc[-1])
    if ma5 > ma18 > ma50 and price > ma5:
        ma_pts, ma_det = 100.0, "alcista fuerte"
    elif ma5 > ma18 and price > ma5:
        ma_pts, ma_det = 70.0, "alcista parcial"
    elif ma5 > ma18:
        ma_pts, ma_det = 45.0, "MA5>MA18"
    else:
        ma_pts, ma_det = 15.0, "bajista"

    # ── 2. ATR compression (25%) ─────────────────────────────
    if n >= 14 and atr > 0:
        highs  = df["high"].values.astype(float)
        lows   = df["low"].values.astype(float)
        ranges = highs - lows
        atr_mean = float(np.mean(ranges[-20:])) if n >= 20 else float(np.mean(ranges))
        if atr_mean > 1e-12:
            comp    = max((atr_mean - atr) / atr_mean, 0.0)
            atr_pts = float(min(comp * 200.0, 100.0))
            atr_det = f"comp={comp:.1%}"
        else:
            atr_pts, atr_det = 0.0, "sin datos"
    else:
        atr_pts, atr_det = 0.0, "ATR=0"

    # ── 3. Momentum 5-bar (25%) ──────────────────────────────
    if n >= 5 and closes[-5] > 0:
        ret5 = (closes[-1] - closes[-5]) / closes[-5] * 100.0
    else:
        ret5 = 0.0
    if ret5 >= 3.0:
        mom_pts, mom_det = 100.0, f"+{ret5:.1f}%"
    elif ret5 >= 1.0:
        mom_pts, mom_det = 70.0,  f"+{ret5:.1f}%"
    elif ret5 >= 0.0:
        mom_pts, mom_det = 40.0,  f"+{ret5:.1f}%"
    else:
        mom_pts = float(max(10.0 + ret5 * 3.0, 0.0))
        mom_det = f"{ret5:.1f}%"

    # ── 4. Volume trend (10%) ────────────────────────────────
    if n >= 10:
        vol_rec  = float(np.mean(volumes[-5:]))
        vol_prev = float(np.mean(volumes[-10:-5]))
        if vol_prev > 1e-12:
            vol_ratio = vol_rec / vol_prev
            if vol_ratio >= 1.5:
                vol_pts, vol_det = 100.0, f"x{vol_ratio:.1f}"
            elif vol_ratio >= 1.1:
                vol_pts, vol_det = 65.0,  f"x{vol_ratio:.1f}"
            elif vol_ratio >= 0.8:
                vol_pts, vol_det = 35.0,  "estable"
            else:
                vol_pts, vol_det = 10.0,  "decayendo"
        else:
            vol_pts, vol_det = 0.0, "sin datos"
    else:
        vol_pts, vol_det = 0.0, "pocas velas"

    # ── 5. Bollinger band position (10%) ─────────────────────
    if n >= 20:
        bb_s    = pd.Series(closes)
        bb_mean = float(bb_s.rolling(20).mean().iloc[-1])
        bb_std  = float(bb_s.rolling(20).std().iloc[-1])
        if bb_std > 1e-12:
            z_score = (price - bb_mean) / bb_std
            if 0.0 <= z_score <= 1.0:
                bb_pts, bb_det = 80.0, f"z={z_score:.2f}"
            elif -0.5 <= z_score < 0.0:
                bb_pts, bb_det = 50.0, f"z={z_score:.2f}"
            elif z_score > 1.0:
                bb_pts, bb_det = 30.0, f"sobrecompra z={z_score:.2f}"
            else:
                bb_pts, bb_det = 15.0, f"z={z_score:.2f}"
        else:
            bb_pts, bb_det = 50.0, "sin std"
    else:
        bb_pts, bb_det = 50.0, "pocas velas"

    # ── Score final ──────────────────────────────────────────
    # LIMPIEZA v3 — Pesos rebalanceados hacia señales predictivas (T−2)
    # ANTES: MA(30%) + momentum(25%) = 55% post-movimiento → bloqueaba T−2
    #        (Jens≈42 en T−2 vs Jens≈70 en T=0 → gate efectivo en T=0)
    # AHORA: ATR_comp(35%) domina como señal predictiva de acumulación T−2;
    #        MA y momentum reducidos — siguen aportando pero no bloquean T−2.
    score = float(min(max(
        0.20 * ma_pts  +   # reducido 30%→20%: MA alignment es señal post-movimiento
        0.35 * atr_pts +   # aumentado 25%→35%: compresión ATR = señal predictiva T−2
        0.15 * mom_pts +   # reducido 25%→15%: momentum explota en T=0, no en T−2
        0.15 * vol_pts +   # aumentado 10%→15%: vol silencioso acumulando = T−2
        0.15 * bb_pts,     # aumentado 10%→15%: precio en banda baja = acumulación
        0.0), 100.0))

    if   score >= 80: quality = "A+"
    elif score >= 65: quality = "A"
    elif score >= 50: quality = "B"
    else:             quality = "C"

    # ── R/R ratio ────────────────────────────────────────────
    if atr > 0 and price > 0:
        risk     = 1.0 * atr
        rr_ratio = (2.0 * atr) / risk if risk > 1e-12 else 2.0
    else:
        rr_ratio = 2.0

    components = {
        "ma_align":    ma_pts,
        "atr_comp":    atr_pts,
        "momentum":    mom_pts,
        "volume_trend": vol_pts,
        "bollinger":   bb_pts,
    }
    confirmed = score >= JENS_MIN_SCORE
    # LIMPIEZA v3 — labels actualizados con nuevos pesos
    summary = [
        f"MA align   : {ma_pts:.0f}%  ({ma_det})    [w=20%]",
        f"ATR comp   : {atr_pts:.0f}%  ({atr_det})   [w=35%]",
        f"Momentum   : {mom_pts:.0f}%  ({mom_det})    [w=15%]",
        f"Volumen    : {vol_pts:.0f}%  ({vol_det})  [w=15%]",
        f"Bollinger  : {bb_pts:.0f}%  ({bb_det})    [w=15%]",
        f"Score total: {score:.1f}  [{quality}]  "
        + ("CONFIRMED" if confirmed else "no confirmado"),
    ]
    return {
        "score":      score,
        "quality":    quality,
        "confirmed":  confirmed,
        "rr_ratio":   float(rr_ratio),
        "components": components,
        "summary":    summary,
    }
