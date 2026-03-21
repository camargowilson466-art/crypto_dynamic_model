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
import logging

log = logging.getLogger(__name__)

# ── Caps máximos por régimen de volatilidad (Engle GARCH) ────────────────────
LEV_CAP_BY_REGIME: dict[str, int] = {
    "EXTREME": 2,   # ATR > percentil 80 — token muy volátil, min apalancamiento
    "HIGH":    3,   # ATR > percentil 60 — alta volatilidad, conservador
    "NORMAL":  5,   # ATR > percentil 40 — volatilidad normal, estándar
    "LOW":     8,   # ATR < percentil 40 — baja vol / squeeze, puede aprovechar más
}

# Seguridad: SL * leverage nunca supera este % del margen depositado
# Con 20% máximo: si SL está a 5% del precio con 4x leverage → pérdida = 20%
MAX_MARGIN_LOSS_PCT: float = 20.0

# Tope absoluto (Binance permite hasta 20x en altcoins — usamos 10x como límite conservador)
GLOBAL_MAX_LEV: int = 10

# Leverage base antes de ajustes por ATR%
_BASE_BY_ATR_PCT = [
    (8.0, 1),   # ATR > 8%  del precio → base 1x
    (5.0, 2),   # ATR > 5%             → base 2x
    (3.0, 3),   # ATR > 3%             → base 3x
    (1.0, 4),   # ATR > 1%             → base 4x
    (0.0, 5),   # ATR <= 1%            → base 5x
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
