"""
sampler_v2.py — Muestreo Estratificado v2 con quality_score como label
========================================================================

Diferencias vs sampler.py (v1):
  - Label: quality_score (float 0–1) en lugar de LONG/SHORT/NEUTRAL
    quality_score = (1-mae_norm)*0.35 + mfe_captured*0.40 + rr_norm*0.25
    Captura calidad de entrada + eficiencia de salida + RR real.

  - Features: 37 (26 originales + 11 del stats engine)
    Nuevas: RSI, MACD cross, BB width, ATR pct, vol OBV trend,
            buy_pressure, candle_efficiency, gap_pct, vol_rank,
            momentum_quality, vol_zscore

  - Horizons optimizados por timeframe:
    15m: 12 velas = 3h   (vs 4 velas = 1h — demasiado ruido)
    1h:  6 velas  = 6h   (vs 4 velas = 4h — más señal)
    1d:  4 velas  = 4d   (sin cambio)

  - Directorio de salida: training/data/samples_v2/

IMPORTANTE: Para re-entrenar el modelo con estos datos, usar train_ai_v2.py
(a crear) que acepte label de regresión en lugar de clasificación multiclase.
"""

from __future__ import annotations

import os
import sys
import math
import json
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy  as np
import pandas as pd
from pathlib   import Path
from datetime  import datetime, timezone
from typing    import Dict, List, Optional

log = logging.getLogger(__name__)
logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt= "%H:%M:%S",
)


# ══════════════════════════════════════════════════════════════
# CONSTANTES
# ══════════════════════════════════════════════════════════════

Z     = 2.576
P     = 0.50
E     = 0.05
N_POP = 600

VELAS_1D  = 413
VELAS_1H  = 647
VELAS_15M = 659

ESTRATOS = ["bull", "bear", "volatile", "flat"]

TIMEFRAMES: Dict[str, int] = {
    "1d" : VELAS_1D,
    "1h" : VELAS_1H,
    "15m": VELAS_15M,
}

# Horizons optimizados (velas adelante para calcular label)
HORIZONS: Dict[str, int] = {
    "1d" : 4,    # 4 días   — sin cambio (contexto macro)
    "1h" : 6,    # 6 horas  — más señal que 4h
    "15m": 12,   # 3 horas  — reduce ruido vs 1h anterior
}

# Umbrales de movimiento para determinar MFE/MAE (% del precio)
THRESHOLD: Dict[str, float] = {
    "1d" : 0.020,   # 2%
    "1h" : 0.015,   # 1.5%
    "15m": 0.012,   # 1.2%
}

_HERE      = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR_V2 = Path(_HERE) / "data" / "samples_v2"

# 26 features originales + 11 nuevas = 37 total
FEATURE_NAMES_V2 = [
    # ── 26 originales ──────────────────────────────────────────
    "ret_1", "ret_3", "ret_5", "ret_10",
    "spike_height", "dist_to_max", "pos_in_range",
    "vol_spike", "vol_decay", "vol_trend",
    "ma_diff", "accel_norm",
    "wick_ratio", "body_ratio", "candle_dir",
    "upper_wick_pct", "lower_wick_pct",
    "distribution_score", "accumulation_score", "markup_score",
    "vol_x_dist", "spike_x_nodecay", "ret1_x_vol",
    "madiff_x_voltrd", "vol_spike_bin", "dist_to_max_bin",
    # ── 11 nuevas del stats engine ─────────────────────────────
    "rsi_14",           # RSI 14 — momentum oscilador
    "macd_cross",       # MACD cross: +1 bullish, -1 bearish, 0 neutral
    "bb_width",         # Bollinger Band width normalizado (ATR proxy de compresión)
    "atr_pct",          # ATR como % del precio — mide volatilidad real
    "vol_obv_trend",    # OBV slope normalizado — presión compradora acumulada
    "buy_pressure",     # (close - low) / (high - low) — posición en el rango
    "candle_efficiency",# |close - open| / (high - low) — eficiencia del cuerpo
    "gap_pct",          # Gap vs cierre anterior
    "vol_rank",         # Rango percentil del volumen actual en ventana de 20
    "momentum_quality", # (ret_1 * vol_trend) — momentum con confirmación de volumen
    "vol_zscore",       # Z-score del volumen vs ventana de 20
]

assert len(FEATURE_NAMES_V2) == 37, f"Expected 37 features, got {len(FEATURE_NAMES_V2)}"


# ══════════════════════════════════════════════════════════════
# EXTRACCIÓN DE FEATURES V2
# ══════════════════════════════════════════════════════════════

def _safe(x: float) -> float:
    if not np.isfinite(x):
        return 0.0
    return float(x)


def extract_features_v2(df: pd.DataFrame) -> np.ndarray:
    """
    Extrae 37 features de las últimas velas del DataFrame.
    Retorna array float32 de tamaño 37.
    """
    if len(df) < 20:
        return np.zeros(37, dtype=np.float32)

    close  = df["close"].values.astype(float)
    high   = df["high"].values.astype(float)
    low    = df["low"].values.astype(float)
    volume = df["volume"].values.astype(float)
    opens  = df["open"].values.astype(float)
    eps    = 1e-10
    n      = len(close)

    # ── GRUPO 1: 26 features originales ──────────────────────
    # Retornos
    ret_1  = _safe((close[-1] - close[-2])  / (close[-2]  + eps))
    ret_3  = _safe((close[-1] - close[-4])  / (close[-4]  + eps)) if n >= 4  else 0.0
    ret_5  = _safe((close[-1] - close[-6])  / (close[-6]  + eps)) if n >= 6  else 0.0
    ret_10 = _safe((close[-1] - close[-11]) / (close[-11] + eps)) if n >= 11 else 0.0

    # Spike y posición en rango
    c_max  = np.max(close[-10:]) + eps
    spike_height  = _safe((close[-1] - np.mean(close[-10:-1])) / (np.std(close[-10:-1]) + eps))
    dist_to_max   = _safe((c_max - close[-1]) / c_max)
    pos_in_range  = _safe((close[-1] - np.min(close[-10:])) / (c_max - np.min(close[-10:]) + eps))

    # Volumen
    v_mean = np.mean(volume[-10:]) + eps
    vol_spike = _safe(volume[-1] / v_mean)
    vol_decay = _safe(np.polyfit(range(5), volume[-5:], 1)[0] / v_mean if n >= 5 else 0.0)
    vol_trend = _safe(np.polyfit(range(10), volume[-10:], 1)[0] / v_mean if n >= 10 else 0.0)

    # MA diff y aceleración
    ma20   = np.mean(close[-20:]) + eps
    ma_diff = _safe((close[-1] - ma20) / ma20)
    if n >= 4:
        accel = ((close[-1] - close[-2]) - (close[-2] - close[-3])) / (close[-2] + eps)
        accel_norm = _safe(accel)
    else:
        accel_norm = 0.0

    # Estructura de vela
    candle_range = high[-1] - low[-1] + eps
    body         = abs(close[-1] - opens[-1])
    wick_ratio       = _safe(body / candle_range)
    body_ratio       = _safe(body / candle_range)
    candle_dir       = float(close[-1] > opens[-1])
    upper_wick_pct   = _safe((high[-1] - max(close[-1], opens[-1])) / candle_range)
    lower_wick_pct   = _safe((min(close[-1], opens[-1]) - low[-1]) / candle_range)

    # Wyckoff heurístico
    distribution_score = _safe(
        float(ret_5 > 0.03 and vol_spike > 1.5 and dist_to_max < 0.02)
    )
    accumulation_score = _safe(
        float(ret_5 < -0.02 and vol_spike > 1.3 and pos_in_range < 0.20)
    )
    markup_score = _safe(
        float(vol_trend > 0.1 and ret_1 > 0 and ma_diff > 0)
    )

    # Interacciones
    vol_x_dist       = _safe(vol_spike * dist_to_max)
    spike_x_nodecay  = _safe(spike_height * float(vol_decay >= 0))
    ret1_x_vol       = _safe(ret_1 * vol_spike)
    madiff_x_voltrd  = _safe(ma_diff * vol_trend)
    vol_spike_bin    = float(vol_spike > 2.0)
    dist_to_max_bin  = float(dist_to_max < 0.01)

    feats_orig = [
        ret_1, ret_3, ret_5, ret_10,
        spike_height, dist_to_max, pos_in_range,
        vol_spike, vol_decay, vol_trend,
        ma_diff, accel_norm,
        wick_ratio, body_ratio, candle_dir,
        upper_wick_pct, lower_wick_pct,
        distribution_score, accumulation_score, markup_score,
        vol_x_dist, spike_x_nodecay, ret1_x_vol,
        madiff_x_voltrd, vol_spike_bin, dist_to_max_bin,
    ]

    # ── GRUPO 2: 11 nuevas features ──────────────────────────

    # RSI 14
    if n >= 15:
        deltas = np.diff(close[-15:])
        gains  = np.where(deltas > 0, deltas, 0.0)
        losses = np.where(deltas < 0, -deltas, 0.0)
        avg_g  = np.mean(gains)  + eps
        avg_l  = np.mean(losses) + eps
        rs     = avg_g / avg_l
        rsi_14 = _safe(1.0 - 1.0 / (1.0 + rs))  # normalizado 0–1
    else:
        rsi_14 = 0.5

    # MACD cross (12-26 EMA cross signal)
    if n >= 26:
        def _ema(arr: np.ndarray, span: int) -> float:
            k = 2 / (span + 1)
            v = float(arr[0])
            for x in arr[1:]:
                v = x * k + v * (1 - k)
            return v
        ema12 = _ema(close[-26:], 12)
        ema26 = _ema(close[-26:], 26)
        macd  = ema12 - ema26
        # Previous MACD
        ema12p = _ema(close[-27:-1], 12) if n >= 27 else ema12
        ema26p = _ema(close[-27:-1], 26) if n >= 27 else ema26
        macd_p = ema12p - ema26p
        if macd > 0 and macd_p <= 0:
            macd_cross = 1.0
        elif macd < 0 and macd_p >= 0:
            macd_cross = -1.0
        else:
            macd_cross = _safe(macd / (abs(ema26) + eps))
    else:
        macd_cross = 0.0

    # Bollinger Band width normalizado
    if n >= 20:
        std20 = np.std(close[-20:]) + eps
        bb_width = _safe(std20 * 4 / (ma20 + eps))  # upper-lower / mid
    else:
        bb_width = 0.0

    # ATR como % del precio
    if n >= 2:
        tr_vals = np.maximum(
            high[-14:] - low[-14:],
            np.maximum(
                abs(high[-14:] - close[-15:-1]),
                abs(low[-14:]  - close[-15:-1]),
            )
        ) if n >= 15 else high[-1:] - low[-1:]
        atr_pct = _safe(np.mean(tr_vals) / (close[-1] + eps))
    else:
        atr_pct = 0.0

    # OBV slope (On-Balance Volume trend)
    if n >= 10:
        obv = np.zeros(10)
        for i in range(1, 10):
            if close[-(10-i)] > close[-(11-i)]:
                obv[i] = obv[i-1] + volume[-(10-i)]
            elif close[-(10-i)] < close[-(11-i)]:
                obv[i] = obv[i-1] - volume[-(10-i)]
            else:
                obv[i] = obv[i-1]
        obv_norm = np.std(obv) + eps
        vol_obv_trend = _safe(np.polyfit(range(10), obv, 1)[0] / obv_norm)
    else:
        vol_obv_trend = 0.0

    # Buy pressure (posición del cierre en el rango high-low)
    buy_pressure = _safe((close[-1] - low[-1]) / (high[-1] - low[-1] + eps))

    # Candle efficiency
    candle_efficiency = _safe(abs(close[-1] - opens[-1]) / (high[-1] - low[-1] + eps))

    # Gap pct vs cierre anterior
    gap_pct = _safe((opens[-1] - close[-2]) / (close[-2] + eps)) if n >= 2 else 0.0

    # Volume rank (percentil del volumen actual en ventana de 20)
    if n >= 20:
        vol_rank = _safe(float(np.sum(volume[-20:] <= volume[-1])) / 20.0)
    else:
        vol_rank = 0.5

    # Momentum quality (ret_1 × vol_trend — momentum con volumen)
    momentum_quality = _safe(ret_1 * vol_trend)

    # Volume Z-score vs ventana 20
    if n >= 20:
        v_std = np.std(volume[-20:]) + eps
        vol_zscore = _safe((volume[-1] - np.mean(volume[-20:])) / v_std)
    else:
        vol_zscore = 0.0

    feats_new = [
        rsi_14, macd_cross, bb_width, atr_pct, vol_obv_trend,
        buy_pressure, candle_efficiency, gap_pct, vol_rank,
        momentum_quality, vol_zscore,
    ]

    result = np.array(feats_orig + feats_new, dtype=np.float32)
    return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)


# ══════════════════════════════════════════════════════════════
# QUALITY SCORE COMO LABEL
# ══════════════════════════════════════════════════════════════

def compute_quality_label(
    df       : pd.DataFrame,
    idx      : int,
    horizon  : int,
    threshold: float,
) -> float:
    """
    Calcula quality_score para la vela `idx` mirando `horizon` velas adelante.

    quality_score = (1 - mae_norm)*0.35 + mfe_captured*0.40 + rr_norm*0.25

    Usa la dirección que maximiza la oportunidad (LONG si hay MFE > threshold).
    Si no hay movimiento significativo, retorna 0.0 (calidad cero = señal neutra).
    """
    if idx + horizon >= len(df):
        return float("nan")

    entry = df["close"].iloc[idx]
    if entry <= 0:
        return float("nan")

    future_h = df["high"].iloc[idx:idx + horizon].values
    future_l = df["low"].iloc[idx:idx + horizon].values
    future_c = df["close"].iloc[idx + horizon]

    mfe_long  = (np.max(future_h) - entry) / entry
    mae_long  = (entry - np.min(future_l)) / entry
    mfe_short = (entry - np.min(future_l)) / entry
    mae_short = (np.max(future_h) - entry) / entry

    # Elegir dirección con mayor MFE
    if mfe_long >= mfe_short:
        direction = "LONG"
        mfe       = mfe_long
        mae       = mae_long
        pnl_pct   = (future_c - entry) / entry * 100
    else:
        direction = "SHORT"
        mfe       = mfe_short
        mae       = mae_short
        pnl_pct   = (entry - future_c) / entry * 100

    # Si no hay movimiento significativo → neutral, calidad ~0.35 (solo por MAE bajo)
    if mfe < threshold:
        return 0.35

    # Normalizar MAE vs SL estimado (1.5× threshold como SL conservador)
    sl_dist  = threshold * 1.5
    mae_norm = min(mae / sl_dist, 1.0) if sl_dist > 0 else 0.0

    # MFE capturado vs TP objetivo (3× threshold)
    tp_dist      = threshold * 3.0
    mfe_captured = min(mfe / tp_dist, 1.0) if tp_dist > 0 else 0.0

    # RR real normalizado (3:1 = 1.0)
    rr_real = pnl_pct / (sl_dist * 100) if sl_dist > 0 else 0.0
    rr_norm = max(0.0, min(rr_real / 3.0, 1.0))

    score = (1 - mae_norm) * 0.35 + mfe_captured * 0.40 + rr_norm * 0.25
    return float(np.clip(score, 0.0, 1.0))


def build_dataset_from_df(
    df       : pd.DataFrame,
    timeframe: str,
) -> Optional[pd.DataFrame]:
    """
    Construye dataset de features + quality_score para un DataFrame OHLCV.
    Retorna DataFrame con columnas FEATURE_NAMES_V2 + 'quality_score' + 'timeframe'.
    """
    horizon   = HORIZONS[timeframe]
    threshold = THRESHOLD[timeframe]

    if len(df) < horizon + 30:
        return None

    rows = []
    for idx in range(20, len(df) - horizon):
        qs = compute_quality_label(df, idx, horizon, threshold)
        if np.isnan(qs):
            continue
        feats = extract_features_v2(df.iloc[:idx + 1])
        row   = list(feats) + [qs, timeframe]
        rows.append(row)

    if not rows:
        return None

    cols = FEATURE_NAMES_V2 + ["quality_score", "timeframe"]
    return pd.DataFrame(rows, columns=cols)


# ══════════════════════════════════════════════════════════════
# REUTILIZAR LÓGICA DEL SAMPLER V1
# ══════════════════════════════════════════════════════════════

def _import_v1_helpers():
    """Importa funciones del sampler v1 para reutilizar la lógica de muestreo."""
    try:
        from training.sampler import (
            sample_size,
            get_all_futures_symbols,
            get_alpha_symbols,
            fetch_ohlcv,
            compute_correlation_matrix,
            select_diverse_tokens,
            find_strata,
            validate_stratum,
        )
        return (sample_size, get_all_futures_symbols, get_alpha_symbols,
                fetch_ohlcv, compute_correlation_matrix, select_diverse_tokens,
                find_strata, validate_stratum)
    except ImportError as e:
        log.error(f"No se pudo importar sampler.py: {e}")
        raise


# ══════════════════════════════════════════════════════════════
# PROCESO PRINCIPAL
# ══════════════════════════════════════════════════════════════

def run_sampler_v2(exchange) -> Dict:
    """
    Proceso completo de muestreo v2.

    Igual que sampler.py en pasos 1–6 (token selection y estratificación).
    Paso 7: construye dataset con features_v2 + quality_score label.
    Guarda parquet en data/samples_v2/ con esquema unificado.
    """
    (sample_size, get_all_futures_symbols, get_alpha_symbols,
     fetch_ohlcv, compute_correlation_matrix, select_diverse_tokens,
     find_strata, validate_stratum) = _import_v1_helpers()

    SAMPLE_DIR_V2.mkdir(parents=True, exist_ok=True)

    # ── PASO 1: Población total ──────────────────────────────
    log.info("PASO 1 — Obteniendo población total...")
    futures_symbols = get_all_futures_symbols(exchange)
    futures_set     = set(futures_symbols)
    alpha_symbols   = get_alpha_symbols(exchange, futures_set)
    all_symbols     = list(futures_set | set(alpha_symbols))
    N_total         = len(all_symbols)
    log.info(f"Población total: {N_total} tokens")

    # ── PASO 2: Fórmula estadística ──────────────────────────
    n_tokens = sample_size(N_total)
    log.info(f"Tokens necesarios (fórmula): {n_tokens}")

    # ── PASO 3: Correlaciones ────────────────────────────────
    log.info(f"PASO 3 — Calculando correlaciones ({len(all_symbols)} tokens)...")
    returns: Dict[str, pd.Series] = {}
    for i, sym in enumerate(all_symbols):
        df = fetch_ohlcv(exchange, sym, "15m", 500)
        if df is not None and len(df) >= 100:
            returns[sym] = df["close"].pct_change().dropna()
        if (i + 1) % 50 == 0:
            log.info(f"  Correlaciones: {i+1}/{len(all_symbols)} — datos: {len(returns)}")

    if len(returns) < 2:
        log.error("No hay suficientes tokens con datos")
        return {}

    corr_matrix = compute_correlation_matrix(returns)
    global_corr = corr_matrix.abs().mean().mean()
    log.info(f"  Correlación promedio global: {global_corr:.3f}")

    # ── PASO 4: Seleccionar tokens diversos ──────────────────
    n_select = min(n_tokens, len(returns))
    log.info(f"PASO 4 — Seleccionando {n_select} tokens diversos...")
    selected_tokens = select_diverse_tokens(corr_matrix, n_select)

    avg_corr_final = 0.0
    if len(selected_tokens) > 1:
        sub = corr_matrix.loc[selected_tokens, selected_tokens].abs().values.copy()
        np.fill_diagonal(sub, 0)
        avg_corr_final = float(sub.mean())

    # ── PASO 5–6: Descargar estratos + construir dataset ─────
    log.info("PASO 5 — Descargando estratos y construyendo dataset v2...")

    stats = {
        "tokens_ok"   : 0,
        "tokens_fail" : 0,
        "total_rows"  : 0,
        "by_tf"       : {tf: 0 for tf in TIMEFRAMES},
    }

    for i, sym in enumerate(selected_tokens):
        sym_clean = sym.replace("/", "_").replace(":", "_")
        sym_ok    = False

        for tf, n_velas in TIMEFRAMES.items():
            n_download = min(n_velas * 8, 1500)
            df_full    = fetch_ohlcv(exchange, sym, tf, n_download)

            if df_full is None or len(df_full) < n_velas:
                continue

            strata = find_strata(df_full, n_velas)
            for estrato, df_strat in strata.items():
                if not validate_stratum(df_strat, min_rows=50):
                    continue

                dataset_df = build_dataset_from_df(df_strat, tf)
                if dataset_df is None or len(dataset_df) < 10:
                    continue

                # Guardar parquet
                out_path = SAMPLE_DIR_V2 / f"{sym_clean}_{tf}_{estrato}.parquet"
                dataset_df.to_parquet(out_path, index=False)
                stats["total_rows"]   += len(dataset_df)
                stats["by_tf"][tf]    += 1
                sym_ok = True

        if sym_ok:
            stats["tokens_ok"] += 1
        else:
            stats["tokens_fail"] += 1

        if (i + 1) % 20 == 0:
            log.info(
                f"  Progreso: {i+1}/{len(selected_tokens)}  "
                f"OK:{stats['tokens_ok']}  Filas:{stats['total_rows']:,}"
            )

    # ── PASO 7: Metadata ─────────────────────────────────────
    metadata = {
        "version"          : "v2",
        "fecha"            : datetime.now(timezone.utc).isoformat(),
        "n_poblacion"      : N_total,
        "n_tokens_formula" : n_tokens,
        "n_tokens_ok"      : stats["tokens_ok"],
        "n_tokens_fail"    : stats["tokens_fail"],
        "total_rows"       : stats["total_rows"],
        "by_tf"            : stats["by_tf"],
        "tokens"           : selected_tokens,
        "correlacion_final": round(avg_corr_final, 4),
        "horizons"         : HORIZONS,
        "thresholds"       : THRESHOLD,
        "n_features"       : len(FEATURE_NAMES_V2),
        "feature_names"    : FEATURE_NAMES_V2,
        "label"            : "quality_score",
        "label_type"       : "regression",
    }

    meta_path = SAMPLE_DIR_V2 / "metadata_v2.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    log.info("═" * 50)
    log.info(f"SAMPLER V2 COMPLETADO")
    log.info(f"  Tokens OK      : {stats['tokens_ok']}")
    log.info(f"  Total filas    : {stats['total_rows']:,}")
    log.info(f"  Por timeframe  : {stats['by_tf']}")
    log.info(f"  Correlación    : {avg_corr_final:.3f}")
    log.info(f"  Features       : {len(FEATURE_NAMES_V2)}")
    log.info(f"  Label          : quality_score (regresión)")
    log.info(f"  Directorio     : {SAMPLE_DIR_V2}")
    log.info("═" * 50)

    return metadata


# ══════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print()
    print("╔══════════════════════════════════════════╗")
    print("║   SAMPLER V2 — quality_score label      ║")
    print("║   37 features  |  horizon optimizado    ║")
    print("╚══════════════════════════════════════════╝")
    print()
    print(f"  Horizons: 15m={HORIZONS['15m']}v  1h={HORIZONS['1h']}v  1d={HORIZONS['1d']}v")
    print(f"  Features: {len(FEATURE_NAMES_V2)} (26 originales + 11 nuevas)")
    print(f"  Label: quality_score (float 0–1)")
    print(f"  Salida: {SAMPLE_DIR_V2}")
    print()

    from data.binance_connector import connect
    exchange = connect()

    meta = run_sampler_v2(exchange)
    if meta:
        print(f"\n  OK — {meta['n_tokens_ok']} tokens, {meta['total_rows']:,} filas")
    else:
        print("\n  ERROR — revisar logs")
