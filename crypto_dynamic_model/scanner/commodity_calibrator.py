"""
scanner/commodity_calibrator.py
================================
Calibra gamma y omega0 en espacio normalizado para commodities
tokenizados (PAXG, XAG, etc.).

TODAS las variables estan normalizadas por el historial del propio
par antes de calibrar. Esto garantiza que los parametros son
adimensionales y comparables entre commodities.

Modelo: oscilador armonico amortiguado con forzamiento impulsivo.
  d2x/dt2 + 2*gamma*dx/dt + omega0^2*x = F_norm * delta(t)

Calibracion desde datos historicos:
  gamma  = mediana de tiempos de decay post-pump
  omega0 = 2*pi / T_ciclo_mediano entre pumps
  Garantia: omega0 > gamma (regimen subamortiguado)

FIX commodity calibrator normalizado -- 2026-04-05
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict


# ── Constantes ────────────────────────────────────────────────────────────────

VENTANA_REF   = 500   # velas para calcular referencias medianas
MIN_PUMPS     = 3     # minimo de pumps para calibrar con confianza
GAMMA_DEFAULT = 0.15  # default conservador si pocos pumps
T_CICLO_DEF   = 96.0  # default 24h en velas de 15min
OMEGA0_SAFETY = 1.30  # factor para garantizar subamortiguamiento


# ── Normalizacion interna ─────────────────────────────────────────────────────

def _normalizar_serie(serie: pd.Series, ventana: int = VENTANA_REF) -> pd.Series:
    """
    Normaliza una serie por su mediana historica deslizante.
    Resultado adimensional ~1.0 en condiciones normales.
    """
    ref = serie.rolling(ventana, min_periods=50).median()
    return serie / (ref + 1e-10)


# ── Deteccion de pumps ────────────────────────────────────────────────────────

def detectar_pumps_commodity(
    df          : pd.DataFrame,
    umbral_norm : float = 3.0,  # sigma normalizadas
    n_velas     : int   = 16,   # ventana 4h en 15min
) -> pd.DataFrame:
    """
    Detecta pumps en espacio normalizado.

    Un pump es:
      retorno_norm >= umbral_norm  (movimiento anomalo)
      vol_rel_norm >= 2.0          (volumen anomalo)

    La normalizacion garantiza que el mismo umbral funciona
    para PAXG (volatilidad 0.18%) y XAG (distinta escala).
    """
    ret_n    = df['close'].pct_change(n_velas) * 100
    ret_norm = _normalizar_serie(ret_n.abs(), ventana=VENTANA_REF)
    vol_rel  = df['volume'] / (
        df['volume'].rolling(96).median() + 1e-10)

    pumps = []
    for i in range(VENTANA_REF, len(df)):
        if ret_norm.iloc[i] >= umbral_norm and vol_rel.iloc[i] >= 2.0:
            pumps.append({
                'pos':         i,
                'idx':         df.index[i],
                'ret_pct':     ret_n.iloc[i],
                'ret_norm':    ret_norm.iloc[i],
                'vol_rel':     vol_rel.iloc[i],
                'direction':   'UP' if ret_n.iloc[i] > 0 else 'DOWN',
                'precio_pre':  df['close'].iloc[i - n_velas],
                'precio_pump': df['close'].iloc[i],
            })

    return pd.DataFrame(pumps) if pumps else pd.DataFrame()


# ── Calibracion de gamma ──────────────────────────────────────────────────────

def calibrar_gamma_normalizado(
    df     : pd.DataFrame,
    pumps  : pd.DataFrame,
    n_post : int = 32,
) -> float:
    """
    Calibra gamma (amortiguamiento) en espacio normalizado.

    Metodo: despues de cada pump, normalizar la trayectoria
    de retorno al equilibrio y ajustar la envolvente e^(-gamma*t).

    gamma = 1 / t_decay
    donde t_decay es el numero de velas hasta que la amplitud
    normalizada cae a 1/e (~37%) del maximo.

    Retorna la mediana de gammas (robusta a outliers).
    """
    if pumps.empty:
        return GAMMA_DEFAULT

    # ATR de referencia del par (mediana de 500 velas)
    ATR_ref = float(
        ((df['high'] - df['low']) / df['close'])
        .rolling(VENTANA_REF).median().median() * 100
    )
    if ATR_ref < 1e-6:
        ATR_ref = 0.2  # fallback

    gammas = []

    for _, pump in pumps.iterrows():
        pos = int(pump['pos'])
        if pos + n_post >= len(df):
            continue

        precio_eq  = pump['precio_pre']
        amplitud   = abs(pump['precio_pump'] - precio_eq)
        if amplitud < 1e-6:
            continue

        # Trayectoria en espacio normalizado:
        # x(t) = |P(t) - P_eq| / (P_eq * ATR_ref)
        ref_norm = precio_eq * ATR_ref / 100.0
        if ref_norm < 1e-10:
            continue

        x_tray = []
        for k in range(n_post):
            if pos + k >= len(df):
                break
            P = df['close'].iloc[pos + k]
            x_tray.append(abs(P - precio_eq) / ref_norm)

        if len(x_tray) < 4:
            continue

        x_arr = np.array(x_tray)
        x_max = x_arr[0]
        if x_max < 1e-6:
            continue

        # Tiempo hasta que la amplitud cae a 1/e del maximo
        for t, x in enumerate(x_arr[1:], start=1):
            if x < x_max / np.e:
                gammas.append(1.0 / max(t, 1))
                break

    return float(np.median(gammas)) if gammas else GAMMA_DEFAULT


# ── Calibracion de omega0 ─────────────────────────────────────────────────────

def calibrar_omega0_normalizado(
    pumps : pd.DataFrame,
    gamma : float,
) -> float:
    """
    Calibra omega0 (frecuencia natural) en espacio normalizado.

    omega0 = 2*pi / T_ciclo_mediano
    donde T_ciclo es el periodo entre pumps consecutivos en velas.

    Garantiza: omega0 > gamma * OMEGA0_SAFETY (subamortiguado)
    """
    if len(pumps) < 2:
        omega0 = 2 * np.pi / T_CICLO_DEF
    else:
        tiempos = []
        for i in range(1, len(pumps)):
            dt = pumps['pos'].iloc[i] - pumps['pos'].iloc[i - 1]
            if 4 <= dt <= 672:  # 1h a 7 dias
                tiempos.append(dt)

        T = float(np.median(tiempos)) if tiempos else T_CICLO_DEF
        omega0 = 2 * np.pi / T

    # Garantizar regimen subamortiguado
    return max(omega0, gamma * OMEGA0_SAFETY)


# ── Funcion principal ─────────────────────────────────────────────────────────

def calibrar_commodity(
    symbol      : str,
    df          : pd.DataFrame,
    umbral_norm : float = 3.0,
    verbose     : bool  = True,
) -> Dict:
    """
    Calibra todos los parametros del oscilador para un commodity
    desde su historial en espacio completamente normalizado.

    Retorna dict con gamma, omega0, omega_d, ATR_ref_pct,
    sigma_ref_pct, T_ciclo_velas, tau_decay_velas, n_pumps.
    """
    pumps = detectar_pumps_commodity(df, umbral_norm)
    if pumps.empty or len(pumps) < MIN_PUMPS:
        pumps = detectar_pumps_commodity(df, 2.0)

    gamma   = calibrar_gamma_normalizado(df, pumps)
    omega0  = calibrar_omega0_normalizado(pumps, gamma)
    omega_d = float(np.sqrt(max(omega0**2 - gamma**2, 1e-8)))

    # Referencias del par (para conversion a precio final)
    ATR_ref   = float(
        ((df['high'] - df['low']) / df['close'])
        .rolling(VENTANA_REF).median().median() * 100
    )
    sigma_ref = float(
        df['close'].pct_change().rolling(VENTANA_REF).std().median() * 100
    )

    n_up   = int((pumps['direction'] == 'UP').sum())   if not pumps.empty else 0
    n_down = int((pumps['direction'] == 'DOWN').sum()) if not pumps.empty else 0

    if verbose:
        tau   = 1.0 / gamma
        T_cic = 2 * np.pi / omega0
        print(f"\n{symbol} calibrado (espacio normalizado):")
        print(f"  gamma:      {gamma:.4f}  "
              f"(tau_decay = {tau:.1f} velas = {tau*0.25:.1f}h)")
        print(f"  omega0:     {omega0:.4f}  "
              f"(T_ciclo = {T_cic:.1f} velas = {T_cic*0.25:.1f}h)")
        print(f"  omega_d:    {omega_d:.4f}")
        print(f"  ATR_ref:    {ATR_ref:.4f}%")
        print(f"  sigma_ref:  {sigma_ref:.4f}%")
        print(f"  Regimen:    "
              f"{'subamortiguado OK' if omega0 > gamma else 'SOBREAMORTIGUADO'}")
        print(f"  Pumps:      {len(pumps)}  "
              f"(up={n_up}  down={n_down})")

    return {
        "symbol":          symbol,
        "gamma":           round(gamma,   6),
        "omega0":          round(omega0,  6),
        "omega_d":         round(omega_d, 6),
        "ATR_ref_pct":     round(ATR_ref,   4),
        "sigma_ref_pct":   round(sigma_ref, 4),
        "T_ciclo_velas":   round(2 * np.pi / omega0, 1),
        "tau_decay_velas": round(1.0 / gamma, 1),
        "n_pumps":         len(pumps),
        "ratio_down_up":   round(n_down / max(n_up, 1), 2),
        "espacio":         "NORMALIZADO",
    }
