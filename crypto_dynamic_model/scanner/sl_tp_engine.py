"""
scanner/sl_tp_engine.py
=======================
SL/TP dinamico basado en ODE Ornstein-Uhlenbeck.

ODE:  dx/dt = -lambda(t)*x + G*(t) + sigma*eta(t)
Solucion analitica:  E[x(t)] = (G*/lambda) * (1 - e^(-lambda*t))

lambda = 1 / (ATR_norm * TAU_REF)    tasa de reversion a la media
  lambda grande -> reversion rapida -> SL ajustado (ATR_norm pequeno)
  lambda pequeno -> reversion lenta -> SL amplio   (ATR_norm grande)

SL_norm = K_SL * sigma_norm * sqrt(1/lambda)    clip [SL_NORM_MIN, SL_NORM_MAX]
TP_norm = (G*_norm / lambda) * FACTOR_TP{1,2,3}

Distancias absolutas: precio_entrada * ATR_ref * norma
  ATR_ref es el ATR% de referencia del par (decimal: 0.005 = 0.5%)

Propiedades matematicas:
  - SL se adapta a la volatilidad relativa del par (sigma_norm)
  - TP sigue el equilibrio natural de la ODE (G*/lambda)
  - Comparable entre pares: PAXG (baja vol) -> SL mas estrecho que VVV
  - Si G_norm=0 -> fallback proporcional al SL con RR minimo garantizado

FIX SL/TP dinamico ODE — 2026-04-05
"""
from __future__ import annotations

import math


# ── Constantes del modelo OU ──────────────────────────────────────────────────

TAU_REF      = 10.0    # velas de referencia para lambda (calibrado empiricamente)
K_SL         = 2.0     # multiplicador SL — cobertura 2*sigma del proceso
F_TP1        = 0.6321  # 1 - 1/e: fraccion del primer tiempo de relajacion OU
F_TP2        = 1.130   # ~1.79 tiempos de relajacion
F_TP3        = 2.000   # segundo ciclo completo
SL_NORM_MIN  = 0.30    # SL minimo: 0.30 * ATR_ref (evitar SL trivial)
SL_NORM_MAX  = 3.00    # SL maximo: 3.00 * ATR_ref (cap de seguridad)
ATR_NORM_MIN = 0.10    # evitar lambda -> infinito cuando ATR_norm -> 0
MIN_RR       = 1.00    # RR minimo para declarar resultado valido


# ── Funcion principal ─────────────────────────────────────────────────────────

def compute_sl_tp_dinamico(
    precio_entrada : float,
    direction      : str,    # 'LONG' | 'SHORT'
    sigma_norm     : float,  # sigma_actual / mediana(sigma_hist)  [NormalizadorUniversal]
    ATR_norm       : float,  # atr_pct_actual / mediana(atr_pct_hist) [NormalizadorUniversal]
    G_norm         : float,  # G* normalizado (energia interna del par)
    ATR_ref        : float,  # ATR% de referencia del par (decimal: 0.005 = 0.5%)
    precio_actual  : float = None,  # precio actual — solo para validacion, no afecta calculo
) -> dict:
    """
    Calcula SL y TP dinamicos usando la solucion analitica de la ODE OU.

    Modelo:
      lambda = 1 / (ATR_norm * TAU_REF)
      SL_norm = K_SL * sigma_norm * sqrt(TAU_REF * ATR_norm)
      TP{1,2,3}_norm = (G_norm / lambda) * F_TP{1,2,3}
      distancia_absoluta = precio_entrada * ATR_ref * norma

    Retorna dict con:
      sl, tp1, tp2, tp3  : precios absolutos
      rr_ratio           : TP3/SL (RR real)
      sl_pct, tp3_pct    : distancias en % del precio de entrada
      sl_norm, tp_norm3  : normas adimensionales (debug/log)
      lambda_val, ou_eq  : parametros OU (debug)
      valido             : True si rr_ratio >= MIN_RR y sl > 0
      modo               : 'dinamico' o 'invalido:<motivo>'
    """
    if precio_entrada <= 0.0:
        return _resultado_invalido(precio_entrada, direction, "precio_entrada<=0")

    if ATR_ref <= 0.0:
        return _resultado_invalido(precio_entrada, direction, "ATR_ref<=0")

    # ── lambda: tasa de reversion a la media ──────────────────────────────
    atr_norm_safe = max(ATR_norm, ATR_NORM_MIN)
    lambda_val    = 1.0 / (atr_norm_safe * TAU_REF)

    # ── SL normalizado: cobertura 2*sigma del proceso estocastico ─────────
    # SL_norm = K_SL * sigma_norm * sqrt(1/lambda)
    #         = K_SL * sigma_norm * sqrt(ATR_norm_safe * TAU_REF)
    sl_norm = K_SL * sigma_norm * math.sqrt(1.0 / lambda_val)
    sl_norm = max(SL_NORM_MIN, min(SL_NORM_MAX, sl_norm))

    # ── TP normalizado: equilibrio OU = G*_norm/lambda * factor ───────────
    g_eff = max(G_norm, 0.0)

    if g_eff > 1e-9:
        ou_eq    = g_eff / lambda_val           # equilibrio analitico del OU
        tp_norm1 = ou_eq * F_TP1
        tp_norm2 = ou_eq * F_TP2
        tp_norm3 = ou_eq * F_TP3
    else:
        # G_norm=0: sin energia medida — fallback proporcional al SL
        # Garantiza RR>=1.5 para que el trade sea aceptable
        ou_eq    = 0.0
        tp_norm1 = sl_norm * F_TP1              # 0.63 * SL_norm
        tp_norm2 = sl_norm * 1.0                # 1.00 * SL_norm  (RR=1.0)
        tp_norm3 = sl_norm * 1.5                # 1.50 * SL_norm  (RR=1.5)

    # ── Distancias absolutas en precio ────────────────────────────────────
    # atr_abs = precio * ATR_ref  (ATR en USDT al nivel del precio de entrada)
    atr_abs  = precio_entrada * ATR_ref
    sl_dist  = atr_abs * sl_norm
    tp1_dist = atr_abs * tp_norm1
    tp2_dist = atr_abs * tp_norm2
    tp3_dist = atr_abs * tp_norm3

    # ── Precios absolutos ──────────────────────────────────────────────────
    if direction == "LONG":
        sl  = precio_entrada - sl_dist
        tp1 = precio_entrada + tp1_dist
        tp2 = precio_entrada + tp2_dist
        tp3 = precio_entrada + tp3_dist
        # Garantizar orden tp1 < tp2 < tp3
        tp2 = max(tp2, tp1 * 1.001)
        tp3 = max(tp3, tp2 * 1.001)
    elif direction == "SHORT":
        sl  = precio_entrada + sl_dist
        tp1 = precio_entrada - tp1_dist
        tp2 = precio_entrada - tp2_dist
        tp3 = precio_entrada - tp3_dist
        # Garantizar orden tp1 > tp2 > tp3
        tp2 = min(tp2, tp1 * 0.999)
        tp3 = min(tp3, tp2 * 0.999)
    else:
        return _resultado_invalido(precio_entrada, direction,
                                   f"direction_invalido:{direction!r}")

    # ── Metricas finales ───────────────────────────────────────────────────
    sl_dist_real  = abs(precio_entrada - sl)
    tp3_dist_real = abs(tp3 - precio_entrada)
    rr            = tp3_dist_real / sl_dist_real if sl_dist_real > 1e-12 else 0.0

    sl_pct  = sl_dist_real  / precio_entrada * 100.0
    tp3_pct = tp3_dist_real / precio_entrada * 100.0

    valido = (rr >= MIN_RR) and (sl_dist_real > 0.0)

    return {
        "sl":         round(sl,          8),
        "tp1":        round(tp1,         8),
        "tp2":        round(tp2,         8),
        "tp3":        round(tp3,         8),
        "rr_ratio":   round(rr,          3),
        "sl_pct":     round(sl_pct,      4),
        "tp3_pct":    round(tp3_pct,     4),
        "sl_norm":    round(sl_norm,     4),
        "tp_norm3":   round(tp_norm3,    4),
        "lambda_val": round(lambda_val,  4),
        "ou_eq":      round(ou_eq,       4),
        "valido":     valido,
        "modo":       "dinamico",
    }


# ── Fallback ──────────────────────────────────────────────────────────────────

def _resultado_invalido(precio: float, direction: str, motivo: str) -> dict:
    """Retorna resultado nulo cuando los parametros de entrada son invalidos."""
    return {
        "sl":         0.0,
        "tp1":        0.0,
        "tp2":        0.0,
        "tp3":        0.0,
        "rr_ratio":   0.0,
        "sl_pct":     0.0,
        "tp3_pct":    0.0,
        "sl_norm":    0.0,
        "tp_norm3":   0.0,
        "lambda_val": 0.0,
        "ou_eq":      0.0,
        "valido":     False,
        "modo":       f"invalido:{motivo}",
    }
