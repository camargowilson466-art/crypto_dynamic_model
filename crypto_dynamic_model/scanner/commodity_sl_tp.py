"""
scanner/commodity_sl_tp.py
===========================
SL y TP para commodities tokenizados desde la solucion analitica
del oscilador armonico amortiguado en espacio COMPLETAMENTE normalizado.

Flujo de calculo:
  1. Todas las variables entran en espacio normalizado (adimensionales)
  2. Se resuelve la ODE en espacio normalizado
  3. Solo al final se convierte a precio absoluto

Ecuacion:
  d2x/dt2 + 2*gamma*dx/dt + omega0^2*x = F_norm * delta(t)

Solucion analitica:
  x(t) = (v0_norm/omega_d) * exp(-gamma*t) * sin(omega_d*t)

Tiempo al maximo:
  t* = (1/omega_d) * arctan(omega_d/gamma)

Amplitud maxima normalizada (TP1):
  x_max = (v0_norm/omega_d) * exp(-gamma*t*) * sin(omega_d*t*)

Factor de amortiguamiento entre oscilaciones:
  f_decay = exp(-gamma*pi/omega_d)

Conversion a precio absoluto (SOLO al final):
  dist_precio = x_norm * ATR_ref_pct/100 * precio_entrada

Propiedades clave:
  - Con mismo shock normalizado: RR identico para PAXG y XAG
  - SL% en precio proporcional a ATR_ref_pct del par
  - Verificable: P(t*) analitico = P(t*) numerico

FIX commodity sl_tp normalizado -- 2026-04-05
"""
from __future__ import annotations

import math
from typing import Dict


# ── Constantes del modelo ─────────────────────────────────────────────────────

K_SL        = 2.0   # cobertura 97.7% ruido gaussiano (2*sigma)
SL_MIN_NORM = 0.20  # SL minimo en espacio normalizado
SL_MAX_NORM = 4.00  # SL maximo en espacio normalizado
RR_MIN      = 1.30  # RR minimo garantizado (se ajusta x_sl si necesario)


# ── Funcion principal ─────────────────────────────────────────────────────────

def calcular_sl_tp_commodity(
    precio_entrada : float,
    direction      : str,     # 'LONG' | 'SHORT'
    # Parametros del oscilador (calibrados por calibrar_commodity)
    gamma          : float,   # tasa de amortiguamiento (adimensional)
    omega0         : float,   # frecuencia natural (adimensional)
    # Variables normalizadas (del NormalizadorUniversal o detector)
    vol_rel_norm   : float,   # vol_actual / mediana_hist  ~1 normal
    sigma_norm     : float,   # sigma_actual / sigma_hist  ~1 normal
    # Referencia del par para conversion final (unica variable dimensional)
    ATR_ref_pct    : float,   # ATR% de referencia (decimal: 0.08 = 0.08%)
) -> Dict:
    """
    Calcula SL y TP en espacio normalizado y convierte a precio
    absoluto solo al final.

    TODAS las variables intermedias son adimensionales.
    La conversion a precio ocurre en el ultimo paso.

    Parametros:
        precio_entrada : Precio de entrada en USDT
        direction      : 'LONG' o 'SHORT'
        gamma          : Amortiguamiento calibrado del par
        omega0         : Frecuencia natural calibrada del par
        vol_rel_norm   : Volumen normalizado (adim.)
        sigma_norm     : Sigma normalizado (adim.)
        ATR_ref_pct    : ATR% de referencia del par en porcentaje

    Retorna dict con precios absolutos (sl, tp1, tp2, tp3),
    distancias en % (sl_pct, tp1_pct, ...), variables normalizadas
    (x_sl_norm, x_tp1_norm, ...) y parametros del oscilador.
    """
    if precio_entrada <= 0.0 or ATR_ref_pct <= 0.0:
        return _resultado_invalido(precio_entrada, direction,
                                   "precio_entrada<=0 o ATR_ref<=0")

    # ── Frecuencia amortiguada (adimensional) ──────────────────────────
    omega_d_sq = omega0 ** 2 - gamma ** 2
    omega_d    = math.sqrt(max(omega_d_sq, 1e-8))

    # ── Fuerza normalizada del shock (adimensional) ────────────────────
    # F_norm = vol_rel_norm * sigma_norm
    # Ambas son adimensionales -> F_norm tambien
    F_norm = vol_rel_norm * sigma_norm

    # ── Velocidad inicial normalizada ──────────────────────────────────
    # v0_norm = F_norm / (2*gamma)
    v0_norm = F_norm / (2.0 * max(gamma, 1e-6))

    # ── Tiempo al maximo (en unidades de velas) ────────────────────────
    # t* = (1/omega_d) * arctan(omega_d/gamma)
    t_star = (1.0 / omega_d) * math.atan(omega_d / max(gamma, 1e-6))

    # ── Amplitud maxima normalizada (TP1) ──────────────────────────────
    # x_max = (v0_norm/omega_d) * exp(-gamma*t*) * sin(omega_d*t*)
    x_max = (v0_norm / omega_d) * math.exp(-gamma * t_star) * math.sin(omega_d * t_star)
    x_max = max(x_max, 0.0)

    # ── Factor de amortiguamiento entre oscilaciones ───────────────────
    # f_decay = exp(-gamma*pi/omega_d)
    f_decay = math.exp(-gamma * math.pi / omega_d)

    # ── TPs en espacio normalizado (adimensionales) ────────────────────
    x_tp1 = x_max
    x_tp2 = x_max * f_decay
    x_tp3 = x_max * f_decay ** 2

    # ── SL en espacio normalizado ──────────────────────────────────────
    # x_sl = K_SL * sigma_norm * sqrt(1/omega0)
    # sigma_norm es adimensional -> x_sl tambien
    x_sl = K_SL * sigma_norm * math.sqrt(1.0 / max(omega0, 1e-6))
    x_sl = max(SL_MIN_NORM, min(SL_MAX_NORM, x_sl))

    # Garantizar RR minimo ajustando x_sl hacia abajo si necesario
    if x_tp1 > 0 and x_sl > 0:
        rr_calc = x_tp1 / x_sl
        if rr_calc < RR_MIN:
            x_sl = x_tp1 / RR_MIN

    # ── Conversion a precio absoluto (SOLO AQUI) ───────────────────────
    # dist_precio = x_norm * (ATR_ref_pct/100) * precio_entrada
    ATR_ref_dec = ATR_ref_pct / 100.0

    sl_dist  = x_sl  * ATR_ref_dec * precio_entrada
    tp1_dist = x_tp1 * ATR_ref_dec * precio_entrada
    tp2_dist = x_tp2 * ATR_ref_dec * precio_entrada
    tp3_dist = x_tp3 * ATR_ref_dec * precio_entrada

    # ── Aplicar direccion ──────────────────────────────────────────────
    if direction == "LONG":
        sl_precio  = precio_entrada - sl_dist
        tp1_precio = precio_entrada + tp1_dist
        tp2_precio = precio_entrada + tp2_dist
        tp3_precio = precio_entrada + tp3_dist
    elif direction == "SHORT":
        sl_precio  = precio_entrada + sl_dist
        tp1_precio = precio_entrada - tp1_dist
        tp2_precio = precio_entrada - tp2_dist
        tp3_precio = precio_entrada - tp3_dist
    else:
        return _resultado_invalido(precio_entrada, direction,
                                   f"direction_invalido:{direction!r}")

    # RR usando las normas (identico entre pares con mismo shock)
    rr = x_tp1 / max(x_sl, 1e-10)

    return {
        # ── Precios absolutos (lo que usa el bot) ──────────────────────
        "sl":             round(sl_precio,  4),
        "tp1":            round(tp1_precio, 4),
        "tp2":            round(tp2_precio, 4),
        "tp3":            round(tp3_precio, 4),
        # ── Distancias en % (sl_pct = x_sl_norm * ATR_ref_pct) ────────
        "sl_pct":         round(x_sl  * ATR_ref_pct, 4),
        "tp1_pct":        round(x_tp1 * ATR_ref_pct, 4),
        "tp2_pct":        round(x_tp2 * ATR_ref_pct, 4),
        "tp3_pct":        round(x_tp3 * ATR_ref_pct, 4),
        # ── Variables normalizadas (adimensionales, para debug/test) ───
        "x_sl_norm":      round(x_sl,     6),
        "x_tp1_norm":     round(x_tp1,    6),
        "x_tp2_norm":     round(x_tp2,    6),
        "x_tp3_norm":     round(x_tp3,    6),
        "v0_norm":        round(v0_norm,   6),
        "F_norm":         round(F_norm,    4),
        # ── Parametros del oscilador ───────────────────────────────────
        "t_star_velas":   round(t_star,   2),
        "f_decay":        round(f_decay,  4),
        "omega_d":        round(omega_d,  6),
        "gamma":          round(gamma,    6),
        "omega0":         round(omega0,   6),
        "rr":             round(rr,       3),
        "modo":           "COMMODITY_NORM_OSCILLATOR",
    }


# ── Fallback ──────────────────────────────────────────────────────────────────

def _resultado_invalido(precio: float, direction: str, motivo: str) -> Dict:
    """Retorna resultado nulo cuando los parametros son invalidos."""
    return {
        "sl":         0.0, "tp1":       0.0,
        "tp2":        0.0, "tp3":       0.0,
        "sl_pct":     0.0, "tp1_pct":   0.0,
        "tp2_pct":    0.0, "tp3_pct":   0.0,
        "x_sl_norm":  0.0, "x_tp1_norm":0.0,
        "x_tp2_norm": 0.0, "x_tp3_norm":0.0,
        "v0_norm":    0.0, "F_norm":    0.0,
        "t_star_velas": 0.0, "f_decay": 0.0,
        "omega_d":    0.0, "gamma":     0.0,
        "omega0":     0.0, "rr":        0.0,
        "modo":       f"invalido:{motivo}",
    }
