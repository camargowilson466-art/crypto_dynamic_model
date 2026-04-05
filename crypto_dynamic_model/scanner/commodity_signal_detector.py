"""
scanner/commodity_signal_detector.py
=====================================
Detecta senales de entrada para commodities tokenizados (PAXG, XAG).

Todas las variables de entrada son normalizadas (adimensionales).
Los umbrales son los mismos para cualquier commodity sin calibracion.

Senal validada por analisis forense PAXG (2026-04-05):
  vol_rel_norm > 3.0 + sigma_norm > 1.0
  -> P(pump) = 46.4%, lift = 19x vs base 2.4%

El 64% de los grandes pumps de PAXG son DOWN:
  -> SHORT es la direccion principal para commodities

FIX commodity signal normalizado -- 2026-04-05
"""
from __future__ import annotations

from typing import Dict, Optional


# ── Umbrales de señal (adimensionales) ───────────────────────────────────────
# Mismos para cualquier commodity: no necesitan calibracion por par.
# Validados por analisis forense de PAXG con 16.851 velas historicas.

UMBRAL_VOL_REL  = 3.0   # vol_rel_norm minimo para activar senal
UMBRAL_SIGMA    = 1.0   # sigma_norm minimo (percentil 90 historico)
UMBRAL_ATR      = 1.5   # ATR_norm minimo (expansion de rango)


# ── Funcion principal ─────────────────────────────────────────────────────────

def detectar_senal_commodity(
    vol_rel_norm   : float,   # vol_actual / mediana_hist  ~1 normal
    sigma_norm     : float,   # sigma_actual / sigma_p90_hist
    ATR_norm       : float,   # ATR_actual / ATR_hist  ~1 normal
    retorno_actual : float,   # retorno % de la vela actual (con signo)
    # Variable de estado Heston (opcional -- para SL/TP Heston)
    v_norm_actual  : float = 1.0,  # varianza normalizada actual (v_norm del Heston)
    # Umbrales sobreescribibles desde calibration.json
    umbral_vol     : float = UMBRAL_VOL_REL,
    umbral_sigma   : float = UMBRAL_SIGMA,
    umbral_atr     : float = UMBRAL_ATR,
) -> Dict:
    """
    Detecta senal de breakout para commodities en espacio normalizado.

    Los umbrales son adimensionales -> funcionan para PAXG, XAG,
    petroleo o cualquier commodity futuro sin recalibracion.

    Direccion: sigue el retorno actual de la vela
      retorno > 0 -> LONG   (commodity subiendo)
      retorno < 0 -> SHORT  (commodity cayendo — 64% pumps PAXG son DOWN)

    Retorna dict con:
      senal        : bool   — True si hay senal de breakout
      direction    : str    — 'LONG' o 'SHORT' (None si no hay senal)
      vol_rel_norm : float  — volumen normalizado actual
      sigma_norm   : float  — sigma normalizado actual
      ATR_norm     : float  — ATR normalizado actual
      v_norm_actual: float  — varianza normalizada actual (para Heston SL/TP)
      F_norm       : float  — fuerza del shock (adimensional)
      confianza    : float  — [0, 1] proporcional a la fuerza
      tipo         : str    — 'COMMODITY_BREAKOUT_NORM'
    """
    senal_vol   = vol_rel_norm >= umbral_vol
    senal_sigma = sigma_norm   >= umbral_sigma
    senal_atr   = ATR_norm     >= umbral_atr

    # Condicion minima: vol spike + sigma spike (validado forense)
    tiene_senal = senal_vol and senal_sigma

    if not tiene_senal:
        return {
            "senal":         False,
            "direction":     None,
            "vol_rel_norm":  round(vol_rel_norm,   3),
            "sigma_norm":    round(sigma_norm,     3),
            "ATR_norm":      round(ATR_norm,       3),
            "v_norm_actual": round(v_norm_actual,  4),
            "F_norm":        0.0,
            "confianza":     0.0,
            "tipo":          None,
        }

    # Direccion: sigue el movimiento actual del commodity
    direction = "LONG" if retorno_actual > 0 else "SHORT"

    # F_norm: fuerza adimensional del shock
    # = vol_rel_norm * sigma_norm (mismo que usa commodity_sl_tp.py)
    F_norm    = vol_rel_norm * sigma_norm

    # Confianza: escala con la fuerza del shock
    # F_norm=6 (vol=3x, sigma=2x) -> confianza=1.0
    confianza = min(F_norm / 6.0, 1.0)

    # Bonus si tambien hay ATR anomalo (senal mas solida)
    if senal_atr:
        confianza = min(confianza * 1.20, 1.0)

    return {
        "senal":         True,
        "direction":     direction,
        "vol_rel_norm":  round(vol_rel_norm,  3),
        "sigma_norm":    round(sigma_norm,    3),
        "ATR_norm":      round(ATR_norm,      3),
        "v_norm_actual": round(v_norm_actual, 4),
        "F_norm":        round(F_norm,        4),
        "confianza":     round(confianza,     3),
        "tipo":          "COMMODITY_BREAKOUT_NORM",
    }


# ── Funcion de conveniencia para integracion con momentum_scanner ─────────────

def evaluar_commodity(
    vol_actual    : float,
    vol_ref       : float,   # mediana historica del volumen
    sigma_actual  : float,   # std retornos recientes (en %)
    sigma_p90     : float,   # percentil 90 historico de sigma
    ATR_actual    : float,   # ATR% actual
    ATR_ref       : float,   # ATR% de referencia historico
    retorno       : float,   # retorno % de la vela actual
    v_norm_actual : float = 1.0,  # varianza normalizada Heston (opcional)
    umbral_vol    : float = UMBRAL_VOL_REL,
    umbral_sigma  : float = UMBRAL_SIGMA,
    umbral_atr    : float = UMBRAL_ATR,
) -> Dict:
    """
    Wrapper que calcula las normas y llama a detectar_senal_commodity.

    Util cuando se tienen los valores absolutos en vez de las normas.
    v_norm_actual: si se pasa, se propaga al resultado para uso en Heston SL/TP.
    """
    vol_rel_norm = vol_actual  / max(vol_ref,   1e-10)
    sigma_norm   = sigma_actual / max(sigma_p90, 1e-10)
    ATR_norm     = ATR_actual  / max(ATR_ref,   1e-10)

    return detectar_senal_commodity(
        vol_rel_norm   = vol_rel_norm,
        sigma_norm     = sigma_norm,
        ATR_norm       = ATR_norm,
        retorno_actual = retorno,
        v_norm_actual  = v_norm_actual,
        umbral_vol     = umbral_vol,
        umbral_sigma   = umbral_sigma,
        umbral_atr     = umbral_atr,
    )
