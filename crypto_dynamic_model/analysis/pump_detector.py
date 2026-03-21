"""
pump_detector.py  (v2 -- aceleracion d2Z/dt2 + senal EARLY ACCUMULATION)
================================================================
Detector cuantitativo de acumulacion de energia del mercado
y posibles expansiones de momentum (pumps).

Modelo de deteccion:
  Z(t)      = A(t) / eta              <- energia del mercado
  dZ/dt     = np.gradient(Z)          <- velocidad de acumulacion
  d2Z/dt2   = np.gradient(dZ/dt)      <- aceleracion de acumulacion

  Condicion 0 - Early Energy Buildup  (NUEVA):
      d2Z/dt2 > media(d2Z/dt2, win) + sigma_early * std(d2Z/dt2, win)
      Detecta aceleracion de energia ANTES de que dZ/dt supere su umbral.

  Condicion 1 - Energy Buildup:
      dZ/dt   > media(dZ/dt, win) + sigma_mult * std(dZ/dt, win)

  Condicion 2 - ATR Compression:
      ATR(t)  < media(ATR, win)   (volatilidad comprimida)

  Condicion 3 - Momentum Expansion:
      momentum(t) > 0             (impulso positivo)

Jerarquia de seniales (la mas fuerte gana):
  HIGH PROBABILITY PUMP -- condiciones 1+2+3 activas
  MOMENTUM EXPANSION    -- condiciones 1+3 activas
  ENERGY BUILDUP        -- solo condicion 1 activa
  EARLY ACCUMULATION    -- condiciones 0+2 activas (antes del pump)
  EARLY ENERGY BUILDUP  -- solo condicion 0 activa
  NEUTRAL               -- ninguna condicion activa

Score 0-100:
  0.30 * EnergyScore        (condicion 1)
  0.25 * EarlyEnergyScore   (condicion 0)
  0.25 * MomentumScore      (condicion 3)
  0.20 * ATRComprScore      (condicion 2)
  + freq_bonus  (max 20 pts por seniales recientes)
================================================================
"""

from dataclasses import dataclass

import numpy  as np
import pandas as pd


# ----------------------------------------------------------------
#  DATACLASS DE RESULTADOS
# ----------------------------------------------------------------

@dataclass
class PumpSignal:
    """Resultado completo del detector para la serie temporal."""

    # Series principales
    Z:                  np.ndarray    # Z(t) = A(t)/eta
    dZdt:               np.ndarray    # Primera derivada de Z (bruta)
    dZdt_smooth:        np.ndarray    # dZ/dt suavizado (EMA-3)
    d2Zdt2:             np.ndarray    # Segunda derivada (bruta)
    d2Zdt2_smooth:      np.ndarray    # d2Z/dt2 suavizado (EMA-3)

    # Umbrales
    threshold_upper:    np.ndarray    # media + sigma_mult  * std  (Energy Buildup)
    threshold_mean:     np.ndarray    # media movil de dZ/dt
    threshold_d2_upper: np.ndarray    # media + sigma_early * std  (Early Buildup)
    threshold_d2_mean:  np.ndarray    # media movil de d2Z/dt2
    atr_mean:           np.ndarray    # media movil de ATR

    # Indicadores booleanos por vela
    early_energy_buildup: np.ndarray  # d2Z/dt2 > umbral_early
    energy_buildup:       np.ndarray  # dZ/dt > umbral
    atr_compression:      np.ndarray  # ATR < media(ATR)
    momentum_positive:    np.ndarray  # momentum > 0

    # Seniales combinadas
    pump_early:    np.ndarray         # early_buildup & atr_compression
    pump_strong:   np.ndarray         # 3 condiciones clasicas activas
    pump_moderate: np.ndarray         # energy_buildup & momentum
    signal_labels: np.ndarray         # etiqueta de texto por vela

    # Metricas de resumen (estado actual)
    n_early_recent:    int   = 0
    n_strong_recent:   int   = 0
    n_moderate_recent: int   = 0
    recent_window:     int   = 10
    current_signal:    str   = "NEUTRAL"
    score:             float = 0.0


# ----------------------------------------------------------------
#  FUNCION PRINCIPAL
# ----------------------------------------------------------------

def detect_pump(
    Z:                np.ndarray,
    atr:              np.ndarray,
    momentum:         np.ndarray,
    window_energy:    int   = 20,
    window_atr:       int   = 20,
    sigma_mult:       float = 2.0,
    sigma_mult_early: float = 1.0,
    recent_n:         int   = 10,
) -> PumpSignal:
    """
    Detecta acumulacion de energia, aceleracion temprana y seniales de pump.

    Parametros:
        Z                -- serie de energia Z(t) = A(t)/eta
        atr              -- serie ATR-14
        momentum         -- serie momentum pct_change(P)
        window_energy    -- ventana movil para umbrales de dZ/dt y d2Z/dt2
        window_atr       -- ventana movil para la media de ATR
        sigma_mult       -- multiplicador std para Energy Buildup (condicion 1)
        sigma_mult_early -- multiplicador std para Early Buildup  (condicion 0)
        recent_n         -- velas recientes para contar seniales activas

    Retorna PumpSignal con todas las series y metricas calculadas.
    """
    n   = min(len(Z), len(atr), len(momentum))
    Z   = np.asarray(Z[:n],        dtype=float)
    atr = np.asarray(atr[:n],      dtype=float)
    mom = np.asarray(momentum[:n], dtype=float)

    # ── 1. Primera derivada dZ/dt + suavizado EMA-3 ─────────────
    dZdt        = np.gradient(Z)
    dZdt_smooth = (
        pd.Series(dZdt)
        .ewm(span=3, adjust=False)
        .mean()
        .values
    )

    # ── 2. Segunda derivada d2Z/dt2 + suavizado EMA-3 ───────────
    #   Aplicada sobre dZdt_smooth para reducir ruido
    d2Zdt2        = np.gradient(dZdt_smooth)
    d2Zdt2_smooth = (
        pd.Series(d2Zdt2)
        .ewm(span=3, adjust=False)
        .mean()
        .values
    )

    # ── 3. Umbral Energy Buildup  (media + sigma_mult * std) ────
    s_dz    = pd.Series(dZdt_smooth)
    mean_dz = (
        s_dz.rolling(window_energy, min_periods=3)
        .mean().fillna(0.0).values
    )
    std_dz  = (
        s_dz.rolling(window_energy, min_periods=3)
        .std().fillna(0.0).values
    )
    threshold_upper = mean_dz + sigma_mult * std_dz
    energy_buildup  = dZdt_smooth > threshold_upper

    # ── 4. Umbral Early Buildup (media + sigma_mult_early * std) ─
    s_d2    = pd.Series(d2Zdt2_smooth)
    mean_d2 = (
        s_d2.rolling(window_energy, min_periods=3)
        .mean().fillna(0.0).values
    )
    std_d2  = (
        s_d2.rolling(window_energy, min_periods=3)
        .std().fillna(0.0).values
    )
    threshold_d2_upper = mean_d2 + sigma_mult_early * std_d2
    early_energy_buildup = d2Zdt2_smooth > threshold_d2_upper

    # ── 5. Compresion de ATR ─────────────────────────────────────
    atr_mean = (
        pd.Series(atr)
        .rolling(window_atr, min_periods=3)
        .mean()
        .fillna(float(np.nanmean(atr)))
        .values
    )
    atr_compression = atr < atr_mean

    # ── 6. Momentum positivo ─────────────────────────────────────
    momentum_positive = mom > 0.0

    # ── 7. Seniales combinadas ───────────────────────────────────
    pump_early    = early_energy_buildup & atr_compression
    pump_strong   = energy_buildup & atr_compression & momentum_positive
    pump_moderate = energy_buildup & momentum_positive

    # ── 8. Etiquetas (jerarquia ascendente: la mas fuerte gana) ──
    labels = np.full(n, "NEUTRAL", dtype=object)
    labels[early_energy_buildup]  = "EARLY ENERGY BUILDUP"
    labels[pump_early]            = "EARLY ACCUMULATION"
    labels[energy_buildup]        = "ENERGY BUILDUP"
    labels[pump_moderate]         = "MOMENTUM EXPANSION"
    labels[pump_strong]           = "HIGH PROBABILITY PUMP"

    # ── 9. Metricas de resumen ───────────────────────────────────
    r          = min(recent_n, n)
    n_early    = int(pump_early[-r:].sum())
    n_strong   = int(pump_strong[-r:].sum())
    n_moderate = int(pump_moderate[-r:].sum())
    current    = str(labels[-1])

    # Score 0-100
    #   Energy 30 + EarlyEnergy 25 + Momentum 25 + ATR 20 = 100 base
    cond_score = (
        float(energy_buildup[-1])       * 30.0 +
        float(early_energy_buildup[-1]) * 25.0 +
        float(momentum_positive[-1])    * 25.0 +
        float(atr_compression[-1])      * 20.0
    )
    freq_bonus = min(n_strong * 5.0 + n_moderate * 2.0 + n_early * 1.5, 20.0)
    score      = min(cond_score + freq_bonus, 100.0)

    return PumpSignal(
        Z                    = Z,
        dZdt                 = dZdt,
        dZdt_smooth          = dZdt_smooth,
        d2Zdt2               = d2Zdt2,
        d2Zdt2_smooth        = d2Zdt2_smooth,
        threshold_upper      = threshold_upper,
        threshold_mean       = mean_dz,
        threshold_d2_upper   = threshold_d2_upper,
        threshold_d2_mean    = mean_d2,
        atr_mean             = atr_mean,
        early_energy_buildup = early_energy_buildup,
        energy_buildup       = energy_buildup,
        atr_compression      = atr_compression,
        momentum_positive    = momentum_positive,
        pump_early           = pump_early,
        pump_strong          = pump_strong,
        pump_moderate        = pump_moderate,
        signal_labels        = labels,
        n_early_recent       = n_early,
        n_strong_recent      = n_strong,
        n_moderate_recent    = n_moderate,
        recent_window        = recent_n,
        current_signal       = current,
        score                = score,
    )


# ----------------------------------------------------------------
#  CLASIFICACION DE ENERGIA Z  (punto 4)
# ----------------------------------------------------------------

def classify_z(z_value: float) -> str:
    """
    Clasifica el nivel de energia del mercado Z = A(t) / eta.

      Z <  100        -> BAJA
      100 <= Z < 200  -> NORMAL
      200 <= Z < 300  -> ALTA
      Z >= 300        -> MUY ALTA
    """
    if z_value < 100:
        return "BAJA"
    elif z_value < 200:
        return "NORMAL"
    elif z_value < 300:
        return "ALTA"
    return "MUY ALTA"


# ----------------------------------------------------------------
#  REPORTE DE TEXTO  (solo ASCII para compatibilidad con Windows)
# ----------------------------------------------------------------

def format_pump_report(
    ps:         PumpSignal,
    symbol:     str,
    price_last: float,
    atr_last:   float,
    mom_last:   float,
) -> str:
    """
    Genera el bloque de texto del reporte del detector de pump v2.
    Usa unicamente caracteres ASCII para compatibilidad con
    terminales Windows (cp1252 / UTF-8).
    """
    sep  = "  " + "=" * 56
    sep2 = "  " + "-" * 56

    if ps.score >= 70:
        semaforo = "***  ALERTA ALTA   ***"
    elif ps.score >= 40:
        semaforo = "~~   ALERTA MEDIA   ~~"
    else:
        semaforo = "     SIN SENIAL      "

    eeb = bool(ps.early_energy_buildup[-1])
    eb  = bool(ps.energy_buildup[-1])
    ac  = bool(ps.atr_compression[-1])
    mp  = bool(ps.momentum_positive[-1])

    def _flag(b: bool) -> str:
        return "ACTIVA  " if b else "inactiva"

    z_class = classify_z(float(ps.Z[-1]))

    lines = [
        "",
        sep,
        f"  PUMP DETECTOR v2 -- {symbol}",
        sep,
        f"  {semaforo}",
        f"  Score probabilidad pump : {ps.score:>5.1f} / 100",
        f"  Senial actual           : {ps.current_signal}",
        f"  Energia Z = A/eta       : {ps.Z[-1]:>14.6f}  [{z_class}]",
        sep2,
        f"  [0] Aceleracion energia : {_flag(eeb)}   <- EARLY DETECTION",
        f"      d2Z/dt2 smooth      : {ps.d2Zdt2_smooth[-1]:>+12.6f}",
        f"      Umbral (m+1*sigma)  : {ps.threshold_d2_upper[-1]:>+12.6f}",
        sep2,
        f"  [1] Acumulacion energia : {_flag(eb)}",
        f"      dZ/dt smooth        : {ps.dZdt_smooth[-1]:>+12.6f}",
        f"      Umbral (m+2*sigma)  : {ps.threshold_upper[-1]:>+12.6f}",
        sep2,
        f"  [2] Compresion ATR      : {_flag(ac)}",
        f"      ATR actual          : {atr_last:>12.4f}",
        f"      ATR media movil     : {ps.atr_mean[-1]:>12.4f}",
        sep2,
        f"  [3] Momentum positivo   : {_flag(mp)}",
        f"      Momentum actual     : {mom_last:>+12.6f}  "
        f"({'>' if mp else '<='} 0)",
        sep2,
        f"  Seniales en ultimas {ps.recent_window} velas:",
        f"    HIGH PROBABILITY PUMP : {ps.n_strong_recent:>3}",
        f"    MOMENTUM EXPANSION    : {ps.n_moderate_recent:>3}",
        f"    EARLY ACCUMULATION    : {ps.n_early_recent:>3}",
        sep2,
    ]

    if ps.score >= 70:
        lines += [
            "  RESULTADO: POSIBLE EXPANSION DE MOMENTUM",
            "  -> Las 3 condiciones de pump estan activas.",
            "  -> Mercado acumulando energia con volatilidad comprimida.",
        ]
    elif ps.score >= 40:
        if eeb and ac and not eb:
            lines += [
                "  RESULTADO: ACUMULACION TEMPRANA DETECTADA",
                "  -> La aceleracion de energia (d2Z/dt2) supera el umbral.",
                "  -> ATR comprimido: volatilidad reducida antes del movimiento.",
                "  -> El momentum aun no ha aparecido -- monitorizar.",
            ]
        else:
            lines += [
                "  RESULTADO: MERCADO EN PREPARACION",
                "  -> Condiciones parciales activas.",
                "  -> Monitorizar proximas velas para confirmacion.",
            ]
    else:
        lines += [
            "  RESULTADO: SIN SENIAL DE PUMP",
            "  -> Mercado en estado neutral o de distribucion.",
        ]

    lines.append(sep)
    return "\n".join(lines)
