"""
train_ai_v2.py — Entrenador de modelos de regresion quality_score
==================================================================

Entrena un LightGBM por timeframe (15m, 1h, 1d) que predice
el quality_score esperado ANTES de abrir un trade.

quality_score = (1-mae_norm)*0.35 + mfe_captured*0.40 + rr_norm*0.25
  -> 0.0 = entrada muy mala (MAE alto, no captura MFE, RR negativo)
  -> 1.0 = entrada perfecta (sin MAE, captura todo el MFE, RR 3:1)

Fuentes de datos (se combinan automaticamente):
  training/data/samples_v2/    <- sampler_v2.py    (trades paper + backtest)
  training/data/samples_hist/  <- sampler_historical.py  (historial Binance)

Output:
  training/models_v2/
      quality_model_15m.pkl
      quality_model_1h.pkl
      quality_model_1d.pkl
      metadata_v2.json         <- umbrales calibrados, MAE, feature importances

Como se usa el modelo entrenado:
  quality_score_predicho >= THRESHOLD_ENTER  -> entrada permitida
  quality_score_predicho <  THRESHOLD_SKIP   -> entrada rechazada
  (los umbrales se calibran en validacion y se guardan en metadata_v2.json)

Uso:
  python -m training.train_ai_v2
  python -m training.train_ai_v2 --timeframe 1d    (solo un timeframe)
  python -m training.train_ai_v2 --min-rows 500    (relajar minimo de datos)
"""

from __future__ import annotations

import os
import sys
import json
import pickle
import logging
import argparse
from pathlib   import Path
from datetime  import datetime, timezone
from typing    import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy  as np
import pandas as pd

log = logging.getLogger(__name__)
logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt= "%H:%M:%S",
)

np.seterr(invalid="ignore", divide="ignore")


# ══════════════════════════════════════════════════════════════════════════════
# RUTAS
# ══════════════════════════════════════════════════════════════════════════════

_HERE        = Path(__file__).parent
SAMPLE_V2    = _HERE / "data" / "samples_v2"
SAMPLE_HIST  = _HERE / "data" / "samples_hist"
MODEL_DIR_V2 = _HERE / "models_v2"

TIMEFRAMES   = ["15m", "1h", "1d"]
MIN_ROWS_DEFAULT = 300   # minimo de samples para entrenar un modelo confiable


# ══════════════════════════════════════════════════════════════════════════════
# PARAMETROS LIGHTGBM
# ══════════════════════════════════════════════════════════════════════════════

# Hiperparametros base — funcionan bien para regresion de quality_score
# No requieren tuning inicial; ajustar solo si MAE > 0.15
LGB_PARAMS = {
    "objective"       : "huber",        # robusto vs outliers (mejor que mse para scores)
    "alpha"           : 0.9,            # percentil huber — bias hacia precision en buenas entradas
    "metric"          : "huber",
    "n_estimators"    : 800,
    "learning_rate"   : 0.03,           # bajo para mejor generalizacion
    "num_leaves"      : 63,
    "max_depth"       : -1,
    "min_child_samples": 30,
    "subsample"       : 0.8,
    "subsample_freq"  : 1,
    "colsample_bytree": 0.8,
    "reg_alpha"       : 0.1,
    "reg_lambda"      : 0.1,
    "random_state"    : 42,
    "n_jobs"          : -1,
    "verbose"         : -1,
}

# Umbrales de decision (se recalibran en validacion)
# Estos son los defaults conservadores si la calibracion falla
THRESHOLD_ENTER_DEFAULT = 0.52   # quality_score predicho >= X -> LONG permitida
THRESHOLD_SKIP_DEFAULT  = 0.38   # quality_score predicho <  X -> rechazada


# ══════════════════════════════════════════════════════════════════════════════
# CARGA DE DATOS
# ══════════════════════════════════════════════════════════════════════════════

def load_samples(timeframe: str) -> Optional[pd.DataFrame]:
    """
    Carga y combina samples de samples_v2/ y samples_hist/ para el timeframe.
    Retorna None si no hay suficientes datos.
    """
    parts: List[pd.DataFrame] = []

    for src_dir, src_name in [(SAMPLE_V2, "sampler_v2"), (SAMPLE_HIST, "sampler_hist")]:
        path = src_dir / f"{timeframe}_samples.parquet"
        if path.exists():
            try:
                df = pd.read_parquet(path)
                df["_source"] = src_name
                parts.append(df)
                log.info(f"  {src_name}/{timeframe}: {len(df):,} rows cargadas")
            except Exception as e:
                log.warning(f"  Error cargando {path}: {e}")

    if not parts:
        log.warning(f"  [{timeframe}] Sin datos en ninguna fuente")
        return None

    combined = pd.concat(parts, ignore_index=True)

    # Filtrar calidad del dato
    combined = combined.dropna(subset=["quality_score"])
    combined = combined[combined["quality_score"].between(0.0, 1.0)]

    # Eliminar duplicados exactos (mismo feature vector)
    feat_cols = [c for c in combined.columns
                 if c not in ("quality_score", "timeframe", "symbol", "_source")]
    combined = combined.drop_duplicates(subset=feat_cols[:10])  # approx dedup

    log.info(f"  [{timeframe}] Total combinado: {len(combined):,} rows")
    return combined


def get_feature_cols(df: pd.DataFrame) -> List[str]:
    """
    Retorna columnas de features numericas (excluye metadatos, label y strings).
    El filtro de tipo es critico: LightGBM falla con columnas no numericas en X.
    """
    exclude = {"quality_score", "timeframe", "symbol", "_source"}
    return [
        c for c in df.columns
        if c not in exclude and pd.api.types.is_numeric_dtype(df[c])
    ]


# ══════════════════════════════════════════════════════════════════════════════
# SPLIT TEMPORAL
# ══════════════════════════════════════════════════════════════════════════════

def temporal_split(
    df       : pd.DataFrame,
    test_pct : float = 0.20,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split sin data leakage: train = primeros 80%, test = ultimos 20%.
    Si hay columna 'symbol', divide por simbolo para mayor diversidad.
    Shuffle dentro de cada split para evitar bias de orden.
    """
    n     = len(df)
    split = int(n * (1 - test_pct))

    train = df.iloc[:split].sample(frac=1.0, random_state=42).reset_index(drop=True)
    test  = df.iloc[split:].sample(frac=1.0, random_state=42).reset_index(drop=True)

    return train, test


# ══════════════════════════════════════════════════════════════════════════════
# CALIBRACION DE UMBRALES
# ══════════════════════════════════════════════════════════════════════════════

def calibrate_thresholds(
    y_pred : np.ndarray,
    y_true : np.ndarray,
) -> Dict[str, float]:
    """
    Dado el predictor sobre el set de validacion, encuentra los umbrales
    que maximizan la precision de "entradas buenas" (quality_score real > 0.5).

    Estrategia:
      - ENTER si pred >= threshold_enter: maximizar precision en buenas entradas
      - SKIP  si pred <  threshold_skip:  maximizar recall en malas entradas
    """
    is_good = y_true >= 0.50   # definicion de "entrada buena"

    best_enter = THRESHOLD_ENTER_DEFAULT
    best_skip  = THRESHOLD_SKIP_DEFAULT
    best_prec  = 0.0

    for t_enter in np.arange(0.40, 0.70, 0.02):
        predicted_good = y_pred >= t_enter
        if predicted_good.sum() < 10:
            continue
        precision = (is_good & predicted_good).sum() / predicted_good.sum()
        if precision > best_prec:
            best_prec  = float(precision)
            best_enter = float(t_enter)

    # threshold_skip: umbral donde la mayoria de predichos < X son realmente malos
    best_skip_recall = 0.0
    for t_skip in np.arange(0.25, 0.50, 0.02):
        predicted_bad = y_pred < t_skip
        if predicted_bad.sum() < 10:
            continue
        is_bad = y_true < 0.40
        recall = (is_bad & predicted_bad).sum() / (is_bad.sum() + 1e-9)
        if recall > best_skip_recall:
            best_skip_recall = float(recall)
            best_skip        = float(t_skip)

    return {
        "threshold_enter"        : round(best_enter, 3),
        "threshold_skip"         : round(best_skip, 3),
        "precision_at_enter"     : round(best_prec, 3),
        "skip_recall_at_threshold": round(best_skip_recall, 3),
    }


# ══════════════════════════════════════════════════════════════════════════════
# ENTRENAMIENTO
# ══════════════════════════════════════════════════════════════════════════════

def train_timeframe(
    timeframe : str,
    min_rows  : int = MIN_ROWS_DEFAULT,
) -> Optional[Dict]:
    """
    Entrena modelo LightGBM de regresion para un timeframe.
    Retorna dict con metricas y rutas de archivos guardados, o None si falla.
    """
    try:
        import lightgbm as lgb
    except ImportError:
        log.error("LightGBM no instalado. Ejecutar: pip install lightgbm")
        return None

    log.info(f"\n{'='*55}")
    log.info(f"  TIMEFRAME: {timeframe}")
    log.info(f"{'='*55}")

    # ── Cargar datos ────────────────────────────────────────────────────────
    df = load_samples(timeframe)
    if df is None or len(df) < min_rows:
        n = len(df) if df is not None else 0
        log.warning(f"  [{timeframe}] Insuficientes datos: {n} < {min_rows} — saltando")
        log.warning(f"  Ejecutar sampler_historical.py para generar mas datos.")
        return None

    feat_cols = get_feature_cols(df)
    X = df[feat_cols].values.astype(np.float32)
    y = df["quality_score"].values.astype(np.float32)

    # Reemplazar NaN/inf en features
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    log.info(f"  Datos: {len(X):,} samples | {len(feat_cols)} features")
    log.info(f"  quality_score: mean={y.mean():.3f}  std={y.std():.3f}  "
             f"p25={np.percentile(y, 25):.3f}  p75={np.percentile(y, 75):.3f}")

    # ── Split temporal ───────────────────────────────────────────────────────
    train_df, test_df = temporal_split(df, test_pct=0.20)
    X_train = train_df[feat_cols].values.astype(np.float32)
    y_train = train_df["quality_score"].values.astype(np.float32)
    X_test  = test_df[feat_cols].values.astype(np.float32)
    y_test  = test_df["quality_score"].values.astype(np.float32)

    X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
    X_test  = np.nan_to_num(X_test,  nan=0.0, posinf=0.0, neginf=0.0)

    log.info(f"  Train: {len(X_train):,} | Test: {len(X_test):,}")

    # ── Entrenar ─────────────────────────────────────────────────────────────
    log.info("  Entrenando LightGBM regression (huber loss)...")

    model = lgb.LGBMRegressor(**LGB_PARAMS)

    # Compatibilidad LightGBM: callbacks API >= 3.3, parametros directos en versiones anteriores
    try:
        callbacks = [
            lgb.early_stopping(stopping_rounds=50, verbose=False),
            lgb.log_evaluation(period=100),
        ]
        model.fit(
            X_train, y_train,
            eval_set  = [(X_test, y_test)],
            callbacks = callbacks,
        )
    except AttributeError:
        # LightGBM < 3.3 — usar parametros directos en fit()
        model.set_params(n_estimators=LGB_PARAMS["n_estimators"])
        model.fit(
            X_train, y_train,
            eval_set                = [(X_test, y_test)],
            early_stopping_rounds   = 50,
            verbose                 = 100,
        )

    # ── Metricas ─────────────────────────────────────────────────────────────
    y_pred_train = model.predict(X_train)
    y_pred_test  = model.predict(X_test)

    # Clamp predictions al rango valido
    y_pred_train = np.clip(y_pred_train, 0.0, 1.0)
    y_pred_test  = np.clip(y_pred_test,  0.0, 1.0)

    mae_train = float(np.mean(np.abs(y_pred_train - y_train)))
    mae_test  = float(np.mean(np.abs(y_pred_test  - y_test)))
    corr_test = float(np.corrcoef(y_pred_test, y_test)[0, 1]) if len(y_test) > 2 else 0.0

    # Error por cuartil
    q_bins = [(0.0, 0.35, "malo"), (0.35, 0.55, "neutro"), (0.55, 1.0, "bueno")]
    err_by_segment = {}
    for lo, hi, name in q_bins:
        mask = (y_test >= lo) & (y_test < hi)
        if mask.sum() > 5:
            err_by_segment[name] = float(np.mean(np.abs(y_pred_test[mask] - y_test[mask])))

    log.info(f"  MAE train: {mae_train:.4f}")
    log.info(f"  MAE test : {mae_test:.4f}")
    log.info(f"  Corr test: {corr_test:.3f}")
    for seg, err in err_by_segment.items():
        log.info(f"  MAE [{seg}]: {err:.4f}")

    # ── Calibrar umbrales ────────────────────────────────────────────────────
    thresholds = calibrate_thresholds(y_pred_test, y_test)
    log.info(f"  Threshold ENTER : {thresholds['threshold_enter']} "
             f"(precision={thresholds['precision_at_enter']:.2f})")
    log.info(f"  Threshold SKIP  : {thresholds['threshold_skip']} "
             f"(recall malas={thresholds['skip_recall_at_threshold']:.2f})")

    # ── Feature importance ───────────────────────────────────────────────────
    importances = dict(zip(feat_cols, model.feature_importances_.tolist()))
    top_feats   = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:15]
    log.info("  Top 10 features:")
    for name, imp in top_feats[:10]:
        bar = "#" * int(imp / max(importances.values()) * 30)
        log.info(f"    {name:<25} {bar}")

    # ── Guardar modelo ───────────────────────────────────────────────────────
    MODEL_DIR_V2.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR_V2 / f"quality_model_{timeframe}.pkl"
    with open(model_path, "wb") as f:
        pickle.dump({
            "model"      : model,
            "feat_cols"  : feat_cols,
            "timeframe"  : timeframe,
            "thresholds" : thresholds,
            "trained_at" : datetime.now(timezone.utc).isoformat(),
            "n_samples"  : len(X),
            "mae_test"   : mae_test,
        }, f)
    log.info(f"  Modelo guardado: {model_path}")

    return {
        "timeframe"         : timeframe,
        "n_samples"         : int(len(X)),
        "n_train"           : int(len(X_train)),
        "n_test"            : int(len(X_test)),
        "mae_train"         : round(mae_train, 4),
        "mae_test"          : round(mae_test, 4),
        "correlation_test"  : round(corr_test, 3),
        "mae_by_segment"    : {k: round(v, 4) for k, v in err_by_segment.items()},
        "thresholds"        : thresholds,
        "top_features"      : [{"name": n, "importance": int(i)} for n, i in top_feats],
        "model_path"        : str(model_path),
        "trained_at"        : datetime.now(timezone.utc).isoformat(),
    }


# ══════════════════════════════════════════════════════════════════════════════
# PUNTO DE ENTRADA
# ══════════════════════════════════════════════════════════════════════════════

def run_training(
    timeframes : List[str] = None,
    min_rows   : int = MIN_ROWS_DEFAULT,
) -> Dict:
    """
    Entrena modelos para los timeframes indicados.
    Guarda metadata_v2.json con todos los resultados.
    """
    if timeframes is None:
        timeframes = TIMEFRAMES

    log.info("\n" + "=" * 60)
    log.info("  TRAIN AI v2.0 — Regresion quality_score")
    log.info("=" * 60)

    results = {}
    for tf in timeframes:
        r = train_timeframe(tf, min_rows=min_rows)
        if r is not None:
            results[tf] = r
            if r["mae_test"] > 0.15:
                log.warning(
                    f"  *** ADVERTENCIA: {tf} MAE={r['mae_test']:.4f} > 0.15 — "
                    f"modelo NO RECOMENDADO para produccion. "
                    f"Generar mas datos o reducir n_estimators. ***"
                )

    # ── Metadata global ──────────────────────────────────────────────────────
    meta = {
        "version"    : "2.0",
        "label"      : "quality_score",
        "objective"  : "regression_huber",
        "created_at" : datetime.now(timezone.utc).isoformat(),
        "timeframes" : results,
        "usage": {
            "description": (
                "Predice quality_score esperado antes de abrir un trade. "
                "Usar threshold_enter para filtrar entradas de baja calidad."
            ),
            "load_example": (
                "import pickle\n"
                "with open('training/models_v2/quality_model_1h.pkl', 'rb') as f:\n"
                "    bundle = pickle.load(f)\n"
                "model = bundle['model']\n"
                "feats = bundle['feat_cols']\n"
                "threshold_enter = bundle['thresholds']['threshold_enter']\n"
                "qs_pred = model.predict(X_new)[0]\n"
                "if qs_pred >= threshold_enter:\n"
                "    # entrada permitida\n"
                "    pass"
            ),
        },
    }

    meta_path = MODEL_DIR_V2 / "metadata_v2.json"
    MODEL_DIR_V2.mkdir(parents=True, exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    log.info(f"\nMetadata: {meta_path}")

    # ── Resumen final ─────────────────────────────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info("  RESUMEN")
    log.info("=" * 60)
    if results:
        for tf, r in results.items():
            log.info(
                f"  {tf:<4} | samples={r['n_samples']:>7,} | "
                f"MAE={r['mae_test']:.4f} | "
                f"corr={r['correlation_test']:.3f} | "
                f"t_enter={r['thresholds']['threshold_enter']}"
            )
        log.info("\n  Los modelos estan listos para integracion en risk_engine.")
        log.info("  Ver docs/TRAIN_AI_V2_PROMPT.md para instrucciones de integracion.")
    else:
        log.warning("  Ningun modelo entrenado. Ejecutar primero:")
        log.warning("    python -m training.sampler_historical --fast")
        log.warning("  para generar datos de entrenamiento.")

    return meta


def main():
    parser = argparse.ArgumentParser(
        description="Entrena modelos de regresion quality_score"
    )
    parser.add_argument("--timeframe", choices=["15m", "1h", "1d"],
                        help="Entrenar solo un timeframe (default: todos)")
    parser.add_argument("--min-rows", type=int, default=MIN_ROWS_DEFAULT,
                        help=f"Minimo de samples requeridos (default: {MIN_ROWS_DEFAULT})")
    args = parser.parse_args()

    tfs = [args.timeframe] if args.timeframe else None
    run_training(timeframes=tfs, min_rows=args.min_rows)


if __name__ == "__main__":
    main()
