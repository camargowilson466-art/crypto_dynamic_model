"""
jenkins_parabolic.py — Fuerza Parabólica (Jenkins Geometry)
============================================================
Extraído de: 8.7_GH_fuerza_parabolica.py (JensBot V25)

Detecta movimientos parabólicos usando:
  1. Fuerza volumétrica  → vol_actual / vol_promedio_6_velas
  2. Score parabólico    → fuerza × (rango / precio)
  3. VPVR POC            → nivel estructural con más volumen
  4. Ángulo Jenkins      → geometría de la parabólica (escala dinámica)
  5. Leverage dinámico   → basado en volatilidad real del par

Diferencia vs VolumeScore del scanner principal:
  - Scanner usa rolling MA (vol_last / vol_mean[window=20])
  - Jenkins usa ventana fija: vol_actual / avg(últimas 6 velas)
  - Son complementarios — Jenkins es más reactivo a spikes cortos

Costo:
  - calculate_jenkins_metrics() → 0 requests extra (usa df ya descargado)
  - get_vpvr_poc_4h()           → 1 request extra (solo para top candidatos)

Si este módulo no está disponible o falla → el bot continúa sin él.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


# ── Constantes (extraídas del Jenkins V25) ────────────────────────────────

JENKINS_FUERZA_MIN      = 1.10   # ratio mínimo para considerar fuerza real
JENKINS_FUERZA_FUERTE   = 2.50   # fuerza alta → señal PARABÓLICA
JENKINS_FUERZA_EXTREMA  = 5.00   # fuerza extrema → posible spike/pump
JENKINS_VPVR_BINS       = 50     # bins para el perfil de volumen (VPVR)
JENKINS_VPVR_LIMIT      = 150    # velas 4h para calcular POC
JENKINS_SCORE_MIN       = 0.0001 # score mínimo para que is_parabolic=True
JENKINS_RANGO_MIN_PCT   = 0.10   # rango mínimo de 0.10% (filtro dust)
JENKINS_ANGLE_RUPTURA   = 5      # velas antes de evaluar ruptura de ángulo


@dataclass
class JenkinsResult:
    """Resultado del análisis parabólico Jenkins para un símbolo."""

    symbol          : str

    # Fuerza volumétrica (MÉTRICA 1)
    fuerza_v        : float   # ratio vol_actual / vol_promedio_6_velas
    fuerza_label    : str     # NORMAL / ACTIVA / FUERTE / EXTREMA

    # Score parabólico (MÉTRICA 2)
    score_jenkins   : float   # fuerza_v × (rango / precio)
    rango           : float   # high - low de la vela anterior completa
    rango_pct       : float   # rango como % del precio

    # Dirección (MÉTRICA 6 del Jenkins)
    direccion       : str     # LONG / SHORT

    # VPVR POC (MÉTRICA 5)
    poc_4h          : float   # Point of Control (precio con más volumen)
    poc_distance_pct: float   # % de distancia del precio actual al POC

    # Niveles de trading (basados en POC + rango, igual que Jenkins V25)
    sl_jenkins      : float   # SL estructural: min(poc×0.99, precio−rango)
    tp_jenkins      : float   # TP expansión: precio ± rango×3

    # Leverage dinámico (MÉTRICA 4)
    lev_max         : int     # leverage máximo del par
    lev_sug         : int     # leverage sugerido por volatilidad

    # Ángulo Jenkins (MÉTRICA 3 — escala dinámica)
    escala          : float   # cuánto debe moverse por vela para seguir parabólica

    # Señal final
    is_parabolic    : bool    # True si cumple todos los criterios mínimos
    signal          : str     # "PARABÓLICA 🚀" / "FUERZA ⚡" / ""


# ══════════════════════════════════════════════════════════════════════════════
# FUNCIÓN PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

def calculate_jenkins_metrics(
    df      : pd.DataFrame,
    symbol  : str,
    lev_max : int = 20,
) -> Optional[JenkinsResult]:
    """
    Calcula todas las métricas del Jenkins V25 sobre un DataFrame OHLCV.
    Usa los datos ya descargados — 0 requests adicionales.

    Args:
        df      — DataFrame con columnas: open, high, low, close, volume
        symbol  — nombre del símbolo (ej: "BTC/USDT:USDT")
        lev_max — leverage máximo disponible en el par

    Returns:
        JenkinsResult, o None si los datos son insuficientes.
    """
    if df is None or len(df) < 8:
        return None

    try:
        closes  = df["close"].values.astype(float)
        highs   = df["high"].values.astype(float)
        lows    = df["low"].values.astype(float)
        volumes = df["volume"].values.astype(float)
    except (KeyError, ValueError):
        return None

    # ── MÉTRICA 1: Fuerza volumétrica ────────────────────────────────────
    # Igual que Jenkins V25:
    #   vol_actual = ohlcv[-1][5]
    #   vol_prom   = sum(x[5] for x in ohlcv[-7:-1]) / 6
    vol_actual = float(volumes[-1])
    prev_vols  = volumes[-7:-1]
    vol_prom   = float(np.mean(prev_vols)) if len(prev_vols) >= 1 else vol_actual
    fuerza_v   = vol_actual / vol_prom if vol_prom > 0 else 0.0

    # ── MÉTRICA 2: Rango y score parabólico ──────────────────────────────
    # Igual que Jenkins V25:
    #   rango = ohlcv[-2][2] - ohlcv[-2][3]   (vela anterior completa)
    #   score = fuerza_v * (rango / precio)
    precio = float(closes[-1])
    rango  = float(highs[-2] - lows[-2])

    if precio <= 0 or rango <= 0:
        return None

    rango_pct     = rango / precio * 100
    score_jenkins = fuerza_v * (rango / precio)   # mismo cálculo que Jenkins V25

    # ── MÉTRICA 6: Dirección ─────────────────────────────────────────────
    # Jenkins: cierre_actual vs cierre_hace_3_velas
    ref_idx   = -4 if len(closes) >= 4 else 0
    direccion = "LONG" if closes[-1] > closes[ref_idx] else "SHORT"

    # ── MÉTRICA 3: Escala dinámica (ángulo Jenkins) ──────────────────────
    # escala = (rango / 12) × (1 + fuerza_v / 25)
    escala = (rango / 12) * (1 + fuerza_v / 25)

    # ── MÉTRICA 4: Leverage dinámico ─────────────────────────────────────
    # dist_stop = (rango / precio) × 100
    # lev_sug   = min(lev_max, max(2, int(3 / (dist_stop / 100))))
    dist_stop = rango_pct
    if dist_stop > 0:
        lev_calc = int(3.0 / (dist_stop / 100))
        lev_sug  = min(lev_max, max(2, lev_calc))
    else:
        lev_sug = 3

    # ── MÉTRICA 5: VPVR POC (usando datos 1h ya disponibles) ─────────────
    # Versión ligera con los datos ya descargados.
    # Para POC real en 4h → usar get_vpvr_poc_4h() con 1 request extra.
    poc = _calculate_poc(closes.tolist(), volumes.tolist(), bins=JENKINS_VPVR_BINS)
    poc_distance_pct = abs(precio - poc) / precio * 100 if precio > 0 else 0.0

    # ── Niveles basados en VPVR + rango ──────────────────────────────────
    # Igual que Jenkins V25 (SL usa el POC como soporte estructural)
    if direccion == "LONG":
        sl_jenkins = min(poc * 0.99, precio - rango)
        tp_jenkins = precio + rango * 3
    else:
        sl_jenkins = max(poc * 1.01, precio + rango)
        tp_jenkins = precio - rango * 3

    # ── Clasificación de fuerza ───────────────────────────────────────────
    if fuerza_v >= JENKINS_FUERZA_EXTREMA:
        fuerza_label = "EXTREMA 💥"
    elif fuerza_v >= JENKINS_FUERZA_FUERTE:
        fuerza_label = "FUERTE 🚀"
    elif fuerza_v >= JENKINS_FUERZA_MIN:
        fuerza_label = "ACTIVA ⚡"
    else:
        fuerza_label = "NORMAL"

    # ── Señal final ───────────────────────────────────────────────────────
    is_parabolic = (
        fuerza_v      >= JENKINS_FUERZA_MIN
        and rango_pct >= JENKINS_RANGO_MIN_PCT
        and score_jenkins >= JENKINS_SCORE_MIN
    )

    if fuerza_v >= JENKINS_FUERZA_FUERTE:
        signal = "PARABÓLICA 🚀"
    elif fuerza_v >= JENKINS_FUERZA_MIN:
        signal = "FUERZA ⚡"
    else:
        signal = ""

    return JenkinsResult(
        symbol           = symbol,
        fuerza_v         = round(fuerza_v,         3),
        fuerza_label     = fuerza_label,
        score_jenkins    = round(score_jenkins,     6),
        rango            = round(rango,             8),
        rango_pct        = round(rango_pct,         3),
        direccion        = direccion,
        poc_4h           = round(poc,               8),
        poc_distance_pct = round(poc_distance_pct,  2),
        sl_jenkins       = round(sl_jenkins,        8),
        tp_jenkins       = round(tp_jenkins,        8),
        lev_max          = lev_max,
        lev_sug          = lev_sug,
        escala           = round(escala,            8),
        is_parabolic     = is_parabolic,
        signal           = signal,
    )


# ── POC (Point of Control) ────────────────────────────────────────────────────

def _calculate_poc(closes: list, volumes: list, bins: int = 50) -> float:
    """
    VPVR POC — copiado exactamente del Jenkins V25.

    Divide el rango de precios en N bins y acumula el volumen de cada uno.
    El bin con más volumen acumulado es el Point of Control (soporte estructural).
    """
    if not closes or not volumes or len(closes) < 2:
        return float(closes[-1]) if closes else 0.0

    min_p = float(min(closes))
    max_p = float(max(closes))
    if max_p <= min_p:
        return float(closes[-1])

    ancho  = (max_p - min_p) / bins
    perfil = {}

    for i in range(bins):
        inf     = min_p + i * ancho
        sup     = inf + ancho
        vol_bin = sum(
            v for p, v in zip(closes, volumes)
            if inf <= p < sup
        )
        perfil[i] = {"precio": (inf + sup) / 2, "vol": vol_bin}

    poc_idx = max(perfil, key=lambda x: perfil[x]["vol"])
    return float(perfil[poc_idx]["precio"])


def get_vpvr_poc_4h(exchange, symbol: str) -> Optional[float]:
    """
    Calcula el POC real usando velas 4h — 1 request extra.
    Solo llamar para los top candidatos del scanner.

    Returns:
        Precio del POC, o None si falla.
    """
    try:
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe="4h", limit=JENKINS_VPVR_LIMIT)
        if not ohlcv or len(ohlcv) < 10:
            return None
        closes  = [float(x[4]) for x in ohlcv]
        volumes = [float(x[5]) for x in ohlcv]
        return _calculate_poc(closes, volumes, bins=JENKINS_VPVR_BINS)
    except Exception:
        return None


# ── Escaneo Jenkins autónomo (replica Jenkins V25) ───────────────────────────

def run_jenkins_scan(
    exchange,
    top_n       : int = 30,
    scan_n      : int = 180,
    workers     : int = 8,
) -> list[JenkinsResult]:
    """
    Replica el escaneo del Jenkins V25:
      1. Top scan_n pares por quoteVolume
      2. Descarga 10 velas 1h para cada uno (paralelo)
      3. Filtra fuerza_v >= JENKINS_FUERZA_MIN
      4. Retorna top top_n por score_jenkins

    Corre en paralelo con ThreadPoolExecutor — puede lanzarse
    como Future mientras el scanner principal trabaja.

    Returns:
        Lista de JenkinsResult ordenada por score_jenkins DESC.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    if not _JENKINS_AVAILABLE_SELF:
        return []

    try:
        tickers = exchange.fetch_tickers()
    except Exception:
        return []

    # Filtrar y ordenar por volumen (igual que Jenkins V25)
    pares = sorted(
        [s for s in tickers if ":USDT" in s or s.endswith("/USDT")],
        key=lambda x: float(tickers[x].get("quoteVolume") or 0),
        reverse=True,
    )[:scan_n]

    results: list[JenkinsResult] = []

    def _fetch_one(sym: str) -> Optional[JenkinsResult]:
        try:
            ohlcv = exchange.fetch_ohlcv(sym, timeframe="15m", limit=40)
            if not ohlcv or len(ohlcv) < 8:
                return None
            df = pd.DataFrame(
                ohlcv,
                columns=["ts", "open", "high", "low", "close", "volume"],
            )
            df[["open", "high", "low", "close", "volume"]] = (
                df[["open", "high", "low", "close", "volume"]].astype(float)
            )
            r = calculate_jenkins_metrics(df, sym)
            return r if (r and r.fuerza_v >= JENKINS_FUERZA_MIN) else None
        except Exception:
            return None

    # FIX JENKINS FREEZE: NO usar `with ThreadPoolExecutor` — su __exit__ llama
    # shutdown(wait=True) que bloquea hasta que TODOS los workers terminen.
    # Si fetch_ohlcv está colgado en un worker, T6 se congela indefinidamente.
    # Solución: gestión manual con shutdown(wait=False, cancel_futures=True).
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = {pool.submit(_fetch_one, s): s for s in pares}
        try:
            for fut in as_completed(futures, timeout=25):
                try:
                    r = fut.result()
                except Exception:
                    r = None
                if r is not None:
                    results.append(r)
        except TimeoutError:
            pass  # scan parcial — mejor que congelarse
    finally:
        # cancel_futures=True cancela los pendientes (Python >= 3.9)
        # wait=False no espera a workers ya en ejecución — T6 sigue libre
        pool.shutdown(wait=False, cancel_futures=True)

    results.sort(key=lambda x: x.score_jenkins, reverse=True)
    return results[:top_n]


# ── Helpers visuales ─────────────────────────────────────────────────────────

def classify_fuerza(fuerza_v: float) -> tuple[str, str]:
    """Devuelve (símbolo_visual, color_rich) para la fuerza volumétrica."""
    if fuerza_v >= JENKINS_FUERZA_EXTREMA:
        return "💥", "bright_red"
    elif fuerza_v >= JENKINS_FUERZA_FUERTE:
        return "🚀", "bright_green"
    elif fuerza_v >= JENKINS_FUERZA_MIN:
        return "⚡", "yellow"
    else:
        return "→", "dim"


def fmt_fuerza(fuerza_v: float) -> str:
    """String corto para la columna Fza de la tabla live."""
    if fuerza_v >= JENKINS_FUERZA_MIN:
        return f"{fuerza_v:.1f}x"
    return "─"


# ── Monitor de ángulo Jenkins (no bloqueante) ────────────────────────────────

def monitor_jenkins_angle(
    exchange,
    result      : JenkinsResult,
    max_checks  : int = 20,
    interval_s  : int = 60,
    stop_event  = None,
) -> dict:
    """
    Monitorea el ángulo parabólico Jenkins (versión del while del Jenkins V25).
    No bloquea indefinidamente: itera max_checks veces con interval_s entre cada una.

    Retorna dict con:
      status   : "VOLANDO" / "RUPTURA" / "SL_MOVIL"
      precio   : float
      sl_movil : float
      cont     : int
    """
    sl_movil    = result.sl_jenkins
    max_alcance = result.sl_jenkins
    precio      = result.sl_jenkins
    escala      = result.escala

    for cont in range(1, max_checks + 1):
        if stop_event and stop_event.is_set():
            break
        try:
            precio = float(exchange.fetch_ticker(result.symbol)["last"])
        except Exception:
            break

        if result.direccion == "SHORT":
            angulo  = result.sl_jenkins - escala * cont
            ruptura = precio > angulo
            if precio < max_alcance:
                max_alcance = precio
                sl_movil    = max_alcance + result.rango * 0.8
            if precio > sl_movil:
                return {"status": "SL_MOVIL", "precio": precio,
                        "sl_movil": sl_movil, "cont": cont}
        else:
            angulo  = result.sl_jenkins + escala * cont
            ruptura = precio < angulo
            if precio > max_alcance:
                max_alcance = precio
                sl_movil    = max_alcance - result.rango * 0.8
            if precio < sl_movil:
                return {"status": "SL_MOVIL", "precio": precio,
                        "sl_movil": sl_movil, "cont": cont}

        if ruptura and cont > JENKINS_ANGLE_RUPTURA:
            return {"status": "RUPTURA", "precio": precio,
                    "angulo": angulo, "cont": cont}

        time.sleep(interval_s)

    return {"status": "VOLANDO", "precio": precio,
            "sl_movil": sl_movil, "cont": max_checks}


# ══════════════════════════════════════════════════════════════════════════════
# PTC NEW — Notificacion al BasketManager cuando Jenkins confirma parabólica
# ══════════════════════════════════════════════════════════════════════════════

def on_jenkins_confirm(symbol: str, jens_score: float, basket_manager) -> None:
    """
    Llamar desde el thread de Jenkins cada vez que confirma una parabólica fuerte.
    Solo contribuye al pending si el basket está LIBRE —
    nunca modifica baskets en curso.

    Args:
        symbol:         Simbolo del token (ej: "BTC/USDT:USDT")
        jens_score:     Score Jenkins calculado (>= 40 para emitir señal)
        basket_manager: Instancia de BasketManager (inyectada desde el thread)
    """
    if jens_score < 40:
        return

    try:
        from trading.paper_trader import Signal
        from trading.ptc_constants import LEVERAGE_MAX_POOL_A

        signal = Signal(
            symbol=symbol,
            signal_type="PARABÓLICA INMINENTE",
            score=jens_score,
            source="jenkins",
        )

        # Solo contribuir al pending si el basket esta LIBRE
        # Si hay basket ACTIVO, ignorar — nunca modificar baskets en curso
        from trading.paper_trader import BasketState
        if basket_manager.state == BasketState.LIBRE:
            basket_manager.update_pending_signals([signal])
    except Exception:
        pass  # nunca crashear el thread de Jenkins por este hook


# Bandera interna — indica que el módulo se importó correctamente
_JENKINS_AVAILABLE_SELF = True
