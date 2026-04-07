"""
scanner/heston_calibrator.py
=============================
Calibra los parametros del sistema Heston normalizado para commodities.

Sistema de ecuaciones:
  dx_norm = mu * x_norm * dt + sqrt(v_norm) * dW1
  dv_norm = kappa * (1 - v_norm) * dt + xi * sqrt(v_norm) * dW2

donde:
  x_norm = (P - P_eq) / (P_eq * ATR_ref)  desviacion normalizada del precio
  v_norm = v / v_ref                        varianza normalizada (~1.0 en equilibrio)
  kappa  = tasa de reversion de v_norm a 1.0
  xi     = volatilidad de la volatilidad normalizada (vol of vol)
  rho    = correlacion entre dW1 y dW2 (efecto palanca, tipicamente < 0)
  mu     = drift del precio normalizado (~0 en equilibrio)

Todas las variables son adimensionales (espacio normalizado).

FIX Heston normalizado -- 2026-04-05
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict


# ── Constantes ────────────────────────────────────────────────────────────────

VENTANA_V    = 20    # velas para calcular varianza actual
V_REF_W      = 500   # velas para referencia de varianza (mediana)
EQ_W         = 96    # velas para precio de equilibrio (media movil)
KAPPA_DEF    = 0.08  # default si pocos pumps calibrables
RHO_DEF_COM  = -0.30 # default negativo para commodities (efecto palanca)


# ── Variables de estado normalizadas ─────────────────────────────────────────

def _calcular_v_norm(
    df      : pd.DataFrame,
    ventana : int = VENTANA_V,
    v_ref_w : int = V_REF_W,
) -> pd.Series:
    """
    Calcula v_norm = varianza_actual / varianza_referencia.

    v_norm ~= 1.0 en condiciones normales.
    v_norm >> 1.0 durante shocks de volatilidad (la señal de entrada).

    La varianza se mide como la varianza de retornos * 10000
    para escalar a unidades utiles (BPS^2).
    """
    retornos = df['close'].pct_change()
    v_actual = retornos.rolling(ventana).var() * 10_000
    v_ref    = v_actual.rolling(v_ref_w, min_periods=100).median()
    v_norm   = v_actual / (v_ref + 1e-10)
    return v_norm.fillna(1.0)


def _calcular_x_norm(
    df      : pd.DataFrame,
    ATR_ref : float,
    eq_w    : int = EQ_W,
) -> pd.Series:
    """
    Calcula x_norm = (P - P_eq) / (P_eq * ATR_ref).

    P_eq = precio de equilibrio (media movil de eq_w velas).
    x_norm es adimensional: +1.0 = precio 1 ATR_ref por encima del equilibrio.
    """
    P_eq   = df['close'].rolling(eq_w, min_periods=20).mean()
    x_norm = (df['close'] - P_eq) / (P_eq * ATR_ref / 100.0 + 1e-10)
    return x_norm.fillna(0.0)


# ── Calibracion de parametros ─────────────────────────────────────────────────

def calibrar_kappa(
    v_norm  : pd.Series,
    pumps   : pd.DataFrame,
    n_post  : int = 48,
) -> float:
    """
    Calibra kappa (tasa de reversion de v_norm) desde el historial de pumps.

    Metodo: en cada pump (v_norm >> 1), medir cuantas velas tarda
    v_norm en caer a 1 + (v0-1)/e (nivel 1/e del decay).

    kappa = 1 / tau_decay  (en unidades de velas de 15min)

    Usa la mediana de los tau_decay observados (robusta a outliers).
    """
    if pumps.empty:
        return KAPPA_DEF

    kappas = []

    for _, pump in pumps.iterrows():
        pos = int(pump['pos'])
        if pos + n_post >= len(v_norm):
            continue

        v0 = float(v_norm.iloc[pos])
        if v0 < 2.0:
            continue  # no es spike real de varianza

        # Nivel objetivo: 1 + (v0-1)/e  (primer tiempo de relajacion)
        target = 1.0 + (v0 - 1.0) / np.e

        for k in range(1, n_post):
            if pos + k >= len(v_norm):
                break
            if float(v_norm.iloc[pos + k]) <= target:
                kappas.append(1.0 / max(k, 1))
                break

    return float(np.median(kappas)) if kappas else KAPPA_DEF


def calibrar_xi(v_norm: pd.Series) -> float:
    """
    Calibra xi (vol of vol normalizada) desde la serie v_norm.

    De la ecuacion SDE:
      dv_norm = kappa*(1-v_norm)*dt + xi*sqrt(v_norm)*dW2

    Despejando xi:
      xi*dW2 ~= (dv_norm - drift) / sqrt(v_norm)
      xi ~= std(dv_norm / sqrt(v_norm))

    Nota: ignoramos el drift (pequeno en alta frecuencia).
    """
    delta_v   = v_norm.diff().dropna()
    sqrt_v    = np.sqrt(v_norm.shift(1).dropna() + 1e-10)
    idx       = delta_v.index.intersection(sqrt_v.index)
    xi_series = (delta_v.loc[idx] / sqrt_v.loc[idx]).dropna()
    xi        = float(xi_series.std())
    return float(np.clip(xi, 0.05, 3.0))


def calibrar_rho(
    x_norm : pd.Series,
    v_norm : pd.Series,
) -> float:
    """
    Calibra rho (correlacion precio-volatilidad) desde los datos historicos.

    rho < 0: efecto palanca
      cuando el precio cae, la volatilidad sube
      comun en commodities y activos con correlacion negativa

    rho > 0: retroalimentacion positiva
      cuando el precio sube, la volatilidad tambien
      comun en criptos en fase de pump

    Se calcula como la correlacion entre los retornos de x_norm
    y los cambios de v_norm.
    """
    dx = x_norm.diff().dropna()
    dv = v_norm.diff().dropna()

    idx = dx.index.intersection(dv.index)
    if len(idx) < 50:
        return RHO_DEF_COM

    rho = float(dx.loc[idx].corr(dv.loc[idx]))
    if np.isnan(rho):
        return RHO_DEF_COM
    return float(np.clip(rho, -0.95, 0.95))


def calibrar_mu(
    x_norm : pd.Series,
    v_norm : pd.Series,
) -> float:
    """
    Calibra mu (drift del precio normalizado).

    En commodities mean-reverting, mu ~ 0.
    Se calibra como la mediana de dx_norm / (|x_norm| + epsilon)
    para evitar division por cero cerca del equilibrio.
    """
    dx  = x_norm.diff().dropna()
    x   = x_norm.shift(1).dropna()
    idx = dx.index.intersection(x.index)

    if len(idx) < 50:
        return 0.0

    mu_series = (dx.loc[idx] / (x.loc[idx].abs() + 0.1)).dropna()
    mu        = float(mu_series.median())
    return float(np.clip(mu, -0.5, 0.5))


# ── Funcion principal ─────────────────────────────────────────────────────────

def calibrar_heston_normalizado(
    symbol      : str,
    df          : pd.DataFrame,
    pumps       : pd.DataFrame,
    ATR_ref_pct : float,
    verbose     : bool = True,
) -> Dict:
    """
    Calibra todos los parametros del sistema Heston normalizado
    desde el historial del commodity.

    Retorna dict con kappa, xi, rho, mu y estadisticas de v_norm.
    """
    v_norm = _calcular_v_norm(df)
    x_norm = _calcular_x_norm(df, ATR_ref_pct)

    kappa = calibrar_kappa(v_norm, pumps)
    xi    = calibrar_xi(v_norm)
    rho   = calibrar_rho(x_norm, v_norm)
    mu    = calibrar_mu(x_norm, v_norm)

    # Estadisticas de v_norm (para diagnostico)
    v_p50 = float(v_norm.quantile(0.50))
    v_p90 = float(v_norm.quantile(0.90))
    v_p99 = float(v_norm.quantile(0.99))
    v_max = float(v_norm.max())

    # Umbral de señal: v_norm > v_p90 * 3
    # Coherente con vol_rel_norm > 3.0 del detector commodity
    umbral_senal = round(v_p90 * 3.0, 2)

    if verbose:
        tau = 1.0 / kappa
        print(f"\n{symbol} -- Heston normalizado:")
        print(f"  kappa (rev. vol):  {kappa:.4f}  "
              f"(tau_decay = {tau:.1f} velas = {tau*0.25:.1f}h)")
        print(f"  xi (vol of vol):   {xi:.4f}")
        print(f"  rho (precio-vol):  {rho:.4f}  "
              f"({'palanca negativa OK' if rho < 0 else 'positiva'})")
        print(f"  mu (drift):        {mu:.4f}")
        print(f"  v_norm p50:        {v_p50:.3f}  "
              f"p90={v_p90:.3f}  p99={v_p99:.3f}  max={v_max:.1f}")
        print(f"  Umbral señal:      v_norm > {umbral_senal:.1f}  "
              f"(3× p90 -- calibrado forense lift=19×)")
        cond_feller = 2.0 * kappa >= xi ** 2
        print(f"  Condicion Feller:  {'OK' if cond_feller else 'VIOLADA (usar reflexion)'}")

    return {
        "symbol":        symbol,
        "kappa":         round(kappa, 6),
        "xi":            round(xi,    6),
        "rho":           round(rho,   6),
        "mu":            round(mu,    6),
        "v_p90":         round(v_p90, 4),
        "v_p99":         round(v_p99, 4),
        "v_max":         round(v_max, 2),
        "tau_decay_v":   round(1.0 / kappa, 1),
        "ATR_ref_pct":   ATR_ref_pct,
        "umbral_senal":  umbral_senal,
        "feller_ok":     bool(2.0 * kappa >= xi ** 2),
        "espacio":       "NORMALIZADO_HESTON",
        "modelo":        "HESTON_SDE",
    }
