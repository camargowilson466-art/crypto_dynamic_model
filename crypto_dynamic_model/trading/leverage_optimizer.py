"""
leverage_optimizer.py — Calculador de apalancamiento óptimo por trade
=====================================================================
Teoría:
  GARCH (Engle 1982)     : régimen de volatilidad determina el cap máximo de leverage
  Kelly Criterion (1956) : mayor edge (RR + Jens Score) permite mayor apalancamiento
  Risk Management        : SL distance * leverage <= MAX_MARGIN_LOSS_PCT
                           garantiza que el SL nunca provoque liquidación forzada

Lógica en 5 pasos:
  1. Cap por régimen de volatilidad (EXTREME=2x, HIGH=3x, NORMAL=5x, LOW=8x)
  2. Cap de seguridad por distancia del SL (evitar que el SL liquide el margen)
  3. Base por ATR% del token (mayor ATR% → menor base)
  4. Ajustes por edge: Jens Score y RR ratio (Kelly — mayor certeza → más leverage)
  5. Ajuste por dirección del momentum (ACELERANDO favorece, COLAPSANDO reduce)
"""

from __future__ import annotations
import csv
import logging
import os

log = logging.getLogger(__name__)

# [FIX2] Número mínimo de trades cerrados requeridos para aplicar leverage > 1x.
# Con menos trades, el win rate estimado no es estadísticamente confiable.
MIN_TRADES_FOR_LEVERAGE: int = 30

# Rutas donde puede estar el CSV de trades (busca en orden)
_CSV_CANDIDATES = [
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "paper_trades.csv"),
    os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                 "paper_trades.csv"),
]


def _leer_trades_historicos(n: int = 50) -> list[dict]:
    """Lee los últimos N trades cerrados del CSV de paper trading."""
    for csv_path in _CSV_CANDIDATES:
        if os.path.exists(csv_path):
            try:
                rows = []
                with open(csv_path, newline="", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        if row.get("event") == "CLOSE":
                            rows.append(row)
                return rows[-n:]
            except Exception:
                pass
    return []


def _calcular_edge_historico(signal_type: str = "") -> tuple[float, float, int]:
    """
    [FIX2] Calcula win_rate y edge para determinar leverage.
    Retorna (win_rate, edge, n_trades).
    edge = win_rate * rr_medio - (1 - win_rate) * 1.0

    Fuente primaria: calibration.json (Binance histórico — nunca corruptible).
    Fallback: paper_trades.csv si Binance no disponible.
    """
    # Fuente primaria: calibration.json (Binance)
    try:
        import json as _json
        import os as _os
        _calib_path = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "calibration.json")
        if _os.path.exists(_calib_path):
            with open(_calib_path, encoding="utf-8") as _f:
                _c = _json.load(_f)
            _wr  = _c.get("win_rate")
            _rr  = _c.get("rr_real")
            _n   = _c.get("n_trades_simulados", 0)
            if (isinstance(_wr, float) and isinstance(_rr, float)
                    and _n >= MIN_TRADES_FOR_LEVERAGE):
                _edge = _wr * _rr - (1 - _wr) * 1.0
                return float(_wr), float(_edge), int(_n)
    except Exception:
        pass

    # Fallback: paper_trades.csv
    trades = _leer_trades_historicos(n=50)
    if len(trades) < MIN_TRADES_FOR_LEVERAGE:
        return 0.0, -1.0, len(trades)

    wins = 0
    rr_sum = 0.0
    n = 0
    for t in trades:
        try:
            pnl = float(t.get("pnl_usdt", 0) or 0)
            pos = float(t.get("position_size", 1) or 1)
            rr  = float(t.get("rr_ratio", 1.5) or 1.5)
            if pnl > 0:
                wins += 1
                rr_sum += rr
            n += 1
        except (ValueError, TypeError):
            continue

    if n == 0:
        return 0.0, -1.0, 0

    win_rate = wins / n
    avg_rr   = (rr_sum / wins) if wins > 0 else 1.5
    edge     = win_rate * avg_rr - (1 - win_rate) * 1.0
    return win_rate, edge, n

# ── Caps máximos por régimen de volatilidad (Engle GARCH) ────────────────────
# Reducidos: el análisis de pérdidas reales mostró que 5-8x en LOW/NORMAL convierte
# gaps intraday del 3% en pérdidas del 15-25% del margen → destruye el profit factor.
# Con 3x max: gap 3% = -9% (manejable), gap 5% = -15% (aceptable como tail risk).
LEV_CAP_BY_REGIME: dict[str, int] = {
    "EXTREME": 1,   # ATR > percentil 80 — sin leverage en tokens caóticos
    "HIGH":    2,   # ATR > percentil 60 — muy conservador
    "NORMAL":  3,   # ATR > percentil 40 — volatilidad normal, máximo 3x
    "LOW":     3,   # ATR < percentil 40 — también limitado: squeeze → spike de vol
}

# Seguridad: SL * leverage nunca supera este % del margen depositado
# Con 10% máximo (bajado de 20%): si SL está a 3.5% con 3x → pérdida = 10.5%
MAX_MARGIN_LOSS_PCT: float = 10.0

# Tope absoluto — bajado de 10x a 3x
GLOBAL_MAX_LEV: int = 3

# Leverage base antes de ajustes por ATR%
_BASE_BY_ATR_PCT = [
    (8.0, 1),   # ATR > 8%  del precio → base 1x
    (5.0, 1),   # ATR > 5%             → base 1x
    (3.0, 2),   # ATR > 3%             → base 2x
    (1.0, 3),   # ATR > 1%             → base 3x
    (0.0, 3),   # ATR <= 1%            → base 3x (era 5x — principal fuente de pérdidas)
]


def calculate_optimal_leverage(
    vol_regime  : str,
    atr_pct     : float,
    sl_dist_pct : float,
    rr_ratio    : float,
    jens_score  : float,
    mom_dir     : str,
) -> int:
    """
    Retorna el apalancamiento óptimo (int) entre 1 y GLOBAL_MAX_LEV.

    Parámetros
    ----------
    vol_regime  : "EXTREME" | "HIGH" | "NORMAL" | "LOW"
    atr_pct     : ATR como % del precio de entrada (ej: 2.5 = ATR es el 2.5% del precio)
    sl_dist_pct : distancia del SL como % del precio (ej: 3.0 = SL a 3% del entry)
    rr_ratio    : TP1_dist / SL_dist (ej: 1.8)
    jens_score  : 0–100 — confianza en la señal
    mom_dir     : dirección del momentum del token

    Retorna
    -------
    leverage : int  (1–10)

    Ejemplos
    --------
    NORMAL, ATR 2%, SL 3%, RR 2.0x, Jens 65, ACELERANDO  → 5x
    EXTREME, ATR 7%, SL 5%, RR 1.6x, Jens 45, NEUTRAL    → 1x
    LOW, ATR 0.8%, SL 1.5%, RR 2.5x, Jens 72, ACELERANDO → 7x
    """
    # ── [FIX2] Guard de Kelly: sin edge histórico → sin leverage ─────────────
    win_rate, edge, n_hist = _calcular_edge_historico()
    if n_hist < MIN_TRADES_FOR_LEVERAGE:
        log.info(
            "[FIX2] %s kelly=N/A edge=N/A leverage=1x (solo %d trades, min=%d)",
            mom_dir, n_hist, MIN_TRADES_FOR_LEVERAGE,
        )
        return 1
    kelly_fraction = win_rate - (1 - win_rate) / max(rr_ratio, 0.01)
    if kelly_fraction <= 0 or edge <= 0:
        log.info(
            "[FIX2] kelly=%.3f edge=%.3f leverage=1x (expectancia negativa — sin apalancamiento)",
            kelly_fraction, edge,
        )
        return 1
    log.info(
        "[FIX2] kelly=%.3f edge=%.3f wr=%.1f%% n=%d → calculando leverage normal",
        kelly_fraction, edge, win_rate * 100, n_hist,
    )

    # ── Paso 1: Cap por régimen de volatilidad ────────────────────────────────
    cap = LEV_CAP_BY_REGIME.get(vol_regime, 5)

    # ── Paso 2: Cap de seguridad por SL ──────────────────────────────────────
    # SL a X% del precio con leverage N → pérdida = X% * N del margen
    # Queremos: X% * N <= MAX_MARGIN_LOSS_PCT → N <= MAX / X
    if sl_dist_pct > 0:
        sl_safety_cap = int(MAX_MARGIN_LOSS_PCT / sl_dist_pct)
        cap = min(cap, max(sl_safety_cap, 1))

    # ── Paso 3: Base según ATR% del token ─────────────────────────────────────
    base = 5  # default si nada coincide
    for threshold, lev_base in _BASE_BY_ATR_PCT:
        if atr_pct > threshold:
            base = lev_base
            break

    # ── Paso 4a: Ajuste por Jens Score (edge de la señal — Kelly) ─────────────
    if jens_score >= 75:
        base += 2
    elif jens_score >= 60:
        base += 1
    elif jens_score < 45:
        base -= 1

    # ── Paso 4b: Ajuste por RR ratio (expectativa matemática positiva) ────────
    if rr_ratio >= 3.0:
        base += 1
    elif rr_ratio < 1.5:
        base -= 1

    # ── Paso 5: Ajuste por momentum direction ─────────────────────────────────
    if mom_dir == "ACELERANDO":
        base += 1
    elif mom_dir == "BAJANDO":
        base -= 1
    elif mom_dir == "COLAPSANDO":
        base -= 2

    # ── Aplicar cap y floor ───────────────────────────────────────────────────
    result = max(1, min(base, cap, GLOBAL_MAX_LEV))

    log.debug(
        f"LeverageOptimizer: vol={vol_regime} atr={atr_pct:.1f}% sl={sl_dist_pct:.1f}% "
        f"rr={rr_ratio:.2f} jens={jens_score:.0f} mom={mom_dir} "
        f"→ cap={cap} base={base} result={result}x"
    )

    return result
