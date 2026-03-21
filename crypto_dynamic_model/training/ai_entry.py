"""
ai_entry.py — Modelo LightGBM Multi-timeframe
===============================================

TEORIA APLICADA:
  Wyckoff: detecta fase del mercado
    (Acumulacion, Markup, Distribucion, Markdown)

  Reflexividad de Soros: detecta cuando
    el bucle positivo se agota
    (volumen cae mientras precio sube -> reversion)

  Teoria del Momentum: distingue
    spike artificial vs breakout genuino

ARQUITECTURA:
  3 timeframes de entrada:
    1d  -> contexto macro (fase del ciclo)
    1h  -> contexto de sesion
    15m -> senal exacta de entrada

  1 modelo LightGBM por timeframe
  + voto ponderado que combina los 3

OUTPUT:
  direction  : LONG / SHORT / NEUTRAL
  confidence : 0.0 -> 1.0
  phase      : ACCUMULATION / MARKUP / DISTRIBUTION / MARKDOWN
  reason     : texto explicando la decision
"""

import os
import sys
import json
import logging
import pickle
import glob
from pathlib import Path

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE.parent))

# UTF-8 en consola Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy  as np
import pandas as pd
import lightgbm as lgb
from sklearn.preprocessing   import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics         import classification_report
from sklearn.utils.class_weight import compute_sample_weight

log = logging.getLogger(__name__)
logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt= "%H:%M:%S",
)

# ── Directorios ───────────────────────────────────────────────
SAMPLE_DIR = _HERE / "data" / "samples"
MODEL_DIR  = _HERE / "data" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ── Parametros del modelo ─────────────────────────────────────
LGBM_PARAMS = {
    "objective"        : "multiclass",
    "num_class"        : 3,
    "n_estimators"     : 500,
    "learning_rate"    : 0.05,
    "max_depth"        : 6,
    "num_leaves"       : 31,
    "min_child_samples": 20,
    "feature_fraction" : 0.8,
    "bagging_fraction" : 0.8,
    "bagging_freq"     : 5,
    "n_jobs"           : -1,
    "verbose"          : -1,
    "random_state"     : 42,
}

# ── Labels ────────────────────────────────────────────────────
LABEL_MAP     = {-1: 0, 0: 1, 1: 2}
LABEL_NAMES   = {0: "SHORT", 1: "NEUTRAL", 2: "LONG"}

# ── Confianza minima para intervenir ─────────────────────────
MIN_CONFIDENCE = 0.62

# ── Nombres de features (para interpretabilidad) ─────────────
FEATURE_NAMES = [
    "ret_1", "ret_3", "ret_5", "ret_10",
    "spike_height", "dist_to_max", "pos_in_range",
    "vol_spike", "vol_decay", "vol_trend",
    "ma_diff", "accel_norm",
    "wick_ratio", "body_ratio", "candle_dir",
    "upper_wick_pct", "lower_wick_pct",
    "distribution_score", "accumulation_score", "markup_score",
    "vol_x_dist", "spike_x_nodecay", "ret1_x_vol",
    "madiff_x_voltrd", "vol_spike_bin", "dist_to_max_bin",
]


# ══════════════════════════════════════════════════════════════
# FEATURES DE WYCKOFF + MOMENTUM
# ══════════════════════════════════════════════════════════════

def extract_features(df: pd.DataFrame) -> np.ndarray:
    """
    Extrae 26 features de las ultimas velas disponibles.

    GRUPO 1 — Precio (Wyckoff): fase macro del ciclo
    GRUPO 2 — Volumen (Reflexividad): bucle agotado o no
    GRUPO 3 — Momentum: spike artificial vs breakout
    GRUPO 4 — Estructura de velas: mechas, cuerpo, direccion
    GRUPO 5 — Wyckoff heuristico: scores de fase
    """
    if len(df) < 20:
        return np.zeros(len(FEATURE_NAMES), dtype=np.float32)

    close  = df["close"].values.astype(float)
    high   = df["high"].values.astype(float)
    low    = df["low"].values.astype(float)
    volume = df["volume"].values.astype(float)
    opens  = df["open"].values.astype(float)
    eps    = 1e-10

    # ── GRUPO 1: Precio / Wyckoff ──────────────────────────

    ret_1  = (close[-1] - close[-2]) / (close[-2] + eps)
    ret_3  = (close[-1] - close[-4]) / (close[-4] + eps) \
             if len(close) >= 4 else ret_1
    ret_5  = (close[-1] - close[-6]) / (close[-6] + eps) \
             if len(close) >= 6 else ret_1
    ret_10 = (close[-1] - close[-11]) / (close[-11] + eps) \
             if len(close) >= 11 else ret_5

    # Altura del spike (maximo reciente vs precio de partida)
    spike_height = (max(high[-20:]) - close[-20]) / (close[-20] + eps)

    # Distancia del precio actual al maximo reciente
    # Si es grande -> ya bajo del pico (Distribucion/Markdown)
    dist_to_max  = (max(high[-20:]) - close[-1]) / (close[-1] + eps)

    # Posicion en el rango de las ultimas 20 velas (0=fondo, 1=techo)
    rng          = max(high[-20:]) - min(low[-20:])
    pos_in_range = (close[-1] - min(low[-20:])) / (rng + eps)

    # ── GRUPO 2: Volumen / Reflexividad ───────────────────

    # Spike de volumen: vol actual vs media historica
    vol_mean  = np.mean(volume[:-3]) + eps
    vol_spike = volume[-1] / vol_mean

    # Decaimiento: vol actual vs maximo reciente
    # vol_decay bajo = volumen colapsando -> bucle agotado
    vol_decay = volume[-1] / (max(volume[-5:]) + eps)

    # Tendencia de volumen: reciente vs anterior
    vol_recent = np.mean(volume[-5:])
    vol_prev   = np.mean(volume[-10:-5]) + eps
    vol_trend  = vol_recent / vol_prev

    # ── GRUPO 3: Momentum ─────────────────────────────────

    # Cruce de medias moviles (MA5 vs MA18)
    ma5    = np.mean(close[-5:])
    ma18   = np.mean(close[-18:]) if len(close) >= 18 else np.mean(close)
    ma_diff = (ma5 - ma18) / (ma18 + eps)

    # Aceleracion del momentum (segunda derivada del precio)
    if len(close) >= 4:
        accel_norm = ((close[-1] - close[-2]) - (close[-2] - close[-3])) \
                     / (close[-1] + eps)
    else:
        accel_norm = 0.0

    # ── GRUPO 4: Estructura de velas ──────────────────────

    body_size    = abs(close[-1] - opens[-1]) + eps
    upper_wick   = high[-1] - max(close[-1], opens[-1])
    lower_wick   = min(close[-1], opens[-1]) - low[-1]
    candle_range = high[-1] - low[-1] + eps

    wick_ratio  = upper_wick / body_size
    body_ratio  = body_size / candle_range
    candle_dir  = 1.0 if close[-1] > opens[-1] else -1.0
    uw_pct      = upper_wick / candle_range
    lw_pct      = lower_wick / candle_range

    # ── GRUPO 5: Wyckoff Score Heuristico ─────────────────

    # Score de distribucion (relevante para SHORT):
    # spike alto + volumen cayendo + precio en la cima
    distribution_score = (
        spike_height * 0.4
        + (1.0 - vol_decay) * 0.3
        + pos_in_range * 0.3
    )

    # Score de acumulacion (relevante para LONG):
    # precio bajo + volumen creciendo + sin spike previo
    accumulation_score = (
        (1.0 - pos_in_range) * 0.4
        + vol_trend * 0.3
        + (1.0 - min(spike_height, 1.0)) * 0.3
    )

    # Score de markup (continuacion LONG):
    # retorno positivo + ma bullish + volumen subiendo
    markup_score = (
        max(ret_5, 0.0) * 0.4
        + max(ma_diff, 0.0) * 0.3
        + vol_trend * 0.3
    )

    # ── VECTOR FINAL ──────────────────────────────────────
    features = np.array([
        # Grupo 1
        ret_1, ret_3, ret_5, ret_10,
        spike_height, dist_to_max, pos_in_range,
        # Grupo 2
        vol_spike, vol_decay, vol_trend,
        # Grupo 3
        ma_diff, accel_norm,
        # Grupo 4
        wick_ratio, body_ratio, candle_dir, uw_pct, lw_pct,
        # Grupo 5
        distribution_score, accumulation_score, markup_score,
        # Interacciones
        vol_spike * dist_to_max,
        spike_height * (1.0 - vol_decay),
        ret_1 * vol_spike,
        ma_diff * vol_trend,
        # Binarias
        float(vol_spike > 3.0),
        float(dist_to_max > 0.05),
    ], dtype=np.float32)

    return np.nan_to_num(features, nan=0.0, posinf=1.0, neginf=-1.0)


def generate_label(
    df       : pd.DataFrame,
    idx      : int,
    horizon  : int   = 4,
    threshold: float = 0.008,
) -> int:
    """
    Genera label mirando 'horizon' velas hacia adelante.

    LONG    (+1): precio sube >= threshold
    SHORT   (-1): precio baja >= threshold
    NEUTRAL ( 0): movimiento menor al umbral

    threshold=0.008 = 0.8% — umbral realista para 15m
    """
    if idx + horizon >= len(df):
        return 0
    price_now   = df["close"].iloc[idx]
    price_after = df["close"].iloc[idx + horizon]
    if price_now <= 0:
        return 0
    change = (price_after - price_now) / price_now
    if change >=  threshold:
        return  1
    if change <= -threshold:
        return -1
    return 0


# ══════════════════════════════════════════════════════════════
# CARGA DEL DATASET
# ══════════════════════════════════════════════════════════════

def load_dataset(
    timeframe : str,
    horizon   : int   = 4,
    threshold : float = 0.008,
) -> tuple:
    """
    Carga los archivos parquet del sampler para un timeframe,
    genera features y labels para cada vela disponible.
    """
    pattern = str(SAMPLE_DIR / f"*_{timeframe}_*.parquet")
    files   = glob.glob(pattern)

    if not files:
        raise FileNotFoundError(
            f"No hay archivos para timeframe {timeframe} en "
            f"{SAMPLE_DIR}. Correr sampler.py primero."
        )

    log.info(f"  Cargando {len(files)} archivos — timeframe {timeframe}...")

    X_all, y_all = [], []
    counts = {"long": 0, "short": 0, "neutral": 0}

    for fpath in files:
        try:
            df = pd.read_parquet(fpath)
            if len(df) < 25:
                continue
            for i in range(20, len(df) - horizon - 1):
                feats = extract_features(df.iloc[: i + 1])
                label = generate_label(df, i, horizon, threshold)
                X_all.append(feats)
                y_all.append(LABEL_MAP[label])
                if label ==  1: counts["long"]    += 1
                elif label == -1: counts["short"]  += 1
                else:             counts["neutral"] += 1
        except Exception as ex:
            log.debug(f"    Error en {fpath}: {ex}")
            continue

    X = np.array(X_all, dtype=np.float32)
    y = np.array(y_all, dtype=np.int32)

    log.info(f"  {timeframe}: {len(X):,} muestras  "
             f"LONG:{counts['long']:,}  "
             f"SHORT:{counts['short']:,}  "
             f"NEUTRAL:{counts['neutral']:,}")
    return X, y


# ══════════════════════════════════════════════════════════════
# ENTRENAMIENTO
# ══════════════════════════════════════════════════════════════

def train_model(
    X         : np.ndarray,
    y         : np.ndarray,
    timeframe : str,
) -> tuple:
    """
    Entrena un LightGBMClassifier para un timeframe.
    Retorna (model, scaler, metrics_dict).
    """
    log.info(f"  Entrenando LightGBM — {timeframe}  "
             f"({len(X):,} muestras)...")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size    = 0.30,
        random_state = 42,
        stratify     = y,
    )

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    weights = compute_sample_weight("balanced", y_train)

    model = lgb.LGBMClassifier(**LGBM_PARAMS)
    model.fit(
        X_train, y_train,
        sample_weight = weights,
        eval_set      = [(X_test, y_test)],
        callbacks     = [
            lgb.early_stopping(50, verbose=False),
            lgb.log_evaluation(100),
        ],
        feature_name  = FEATURE_NAMES,
    )

    y_pred = model.predict(X_test)
    report = classification_report(
        y_test, y_pred,
        target_names = ["SHORT", "NEUTRAL", "LONG"],
        output_dict  = True,
    )

    metrics = {
        "precision_long"  : report["LONG"]["precision"],
        "precision_short" : report["SHORT"]["precision"],
        "recall_long"     : report["LONG"]["recall"],
        "recall_short"    : report["SHORT"]["recall"],
        "f1_long"         : report["LONG"]["f1-score"],
        "f1_short"        : report["SHORT"]["f1-score"],
        "f1_macro"        : report["macro avg"]["f1-score"],
        "accuracy"        : report["accuracy"],
        "n_train"         : int(len(X_train)),
        "n_test"          : int(len(X_test)),
        "best_iteration"  : int(model.best_iteration_)
                            if hasattr(model, "best_iteration_") else 500,
    }

    log.info(
        f"  {timeframe} -> "
        f"Precision LONG:{metrics['precision_long']:.1%}  "
        f"SHORT:{metrics['precision_short']:.1%}  "
        f"F1:{metrics['f1_macro']:.1%}  "
        f"iter:{metrics['best_iteration']}"
    )
    return model, scaler, metrics


# ══════════════════════════════════════════════════════════════
# MODELO PRINCIPAL — CandlePatternAI
# ══════════════════════════════════════════════════════════════

class CandlePatternAI:
    """
    Modelo de IA Multi-timeframe para filtrar entradas del bot.

    Combina 3 modelos LightGBM independientes:
      model_1d  -> contexto macro (Wyckoff macro)
      model_1h  -> contexto de sesion
      model_15m -> senal exacta de entrada

    Decision final: voto ponderado por timeframe
      15m: 50%  (senial exacta)
      1h:  30%  (confirmacion)
      1d:  20%  (contexto)
    """

    TF_WEIGHTS = {"1d": 0.20, "1h": 0.30, "15m": 0.50}

    def __init__(self):
        self.models  : dict = {}
        self.scalers : dict = {}
        self.metrics : dict = {}
        self.trained : bool = False

    # ── ENTRENAMIENTO ────────────────────────────────────────

    def train(self, horizon: int = 4, threshold: float = 0.008):
        """
        Entrena los 3 modelos con el dataset generado por sampler.py.
        """
        log.info("=" * 55)
        log.info("ENTRENANDO CandlePatternAI (3 timeframes)")
        log.info("=" * 55)

        all_metrics = {}

        for tf in ["1d", "1h", "15m"]:
            try:
                X, y = load_dataset(tf, horizon, threshold)
                if len(X) < 100:
                    log.warning(f"  {tf}: muy pocas muestras ({len(X)}) — omitido")
                    continue
                model, scaler, metrics = train_model(X, y, tf)
                self.models[tf]  = model
                self.scalers[tf] = scaler
                self.metrics[tf] = metrics
                all_metrics[tf]  = metrics
            except FileNotFoundError as e:
                log.warning(f"  {tf}: {e}")
                continue
            except Exception as e:
                log.error(f"  {tf}: error inesperado — {e}")
                continue

        if not self.models:
            raise RuntimeError(
                "Ningun modelo pudo entrenarse. "
                "Verificar que sampler.py termino correctamente."
            )

        self.trained = True
        self._print_report(all_metrics)

    def _print_report(self, metrics: dict):
        print()
        print("╔" + "═" * 57 + "╗")
        print("║   REPORTE DE ENTRENAMIENTO                          ║")
        print("╠" + "═" * 57 + "╣")
        for tf, m in metrics.items():
            print(
                f"║  {tf:>3}  "
                f"LONG:{m['precision_long']:.1%}  "
                f"SHORT:{m['precision_short']:.1%}  "
                f"F1:{m['f1_macro']:.1%}  "
                f"N:{m['n_train']:>7,}  ║"
            )
        print("╚" + "═" * 57 + "╝")
        print()

        # Advertencia si precision es baja
        for tf, m in metrics.items():
            if m["precision_long"] < 0.55 or m["precision_short"] < 0.55:
                log.warning(
                    f"  ATENCION: {tf} tiene precision < 55% — "
                    "revisar calidad del dataset del sampler"
                )

    # ── PREDICCION ───────────────────────────────────────────

    def predict(
        self,
        df_1d  : "pd.DataFrame | None",
        df_1h  : "pd.DataFrame | None",
        df_15m : "pd.DataFrame | None",
    ) -> dict:
        """
        Predice direccion combinando los 3 timeframes.

        Returns:
            direction  : LONG / SHORT / NEUTRAL
            confidence : 0.0 -> 1.0
            phase      : Wyckoff phase detectada
            reason     : explicacion de la decision
            tf_votes   : votos por timeframe
            scores     : probabilidades normalizadas
        """
        if not self.trained:
            return {
                "direction" : "NEUTRAL",
                "confidence": 0.0,
                "phase"     : "UNKNOWN",
                "reason"    : "modelo no entrenado",
                "tf_votes"  : {},
                "scores"    : {},
            }

        dfs = {"1d": df_1d, "1h": df_1h, "15m": df_15m}
        tf_votes  : dict = {}
        tf_probas : dict = {}

        for tf, df in dfs.items():
            if tf not in self.models:
                continue
            if df is None or len(df) < 20:
                continue
            feats   = extract_features(df)
            X_sc    = self.scalers[tf].transform(feats.reshape(1, -1))
            proba   = self.models[tf].predict_proba(X_sc)[0]
            pred    = int(np.argmax(proba))
            tf_votes[tf]  = LABEL_NAMES[pred]
            tf_probas[tf] = proba

        if not tf_votes:
            return {
                "direction" : "NEUTRAL",
                "confidence": 0.0,
                "phase"     : "UNKNOWN",
                "reason"    : "sin datos suficientes",
                "tf_votes"  : {},
                "scores"    : {},
            }

        # Voto ponderado por timeframe
        scores = {"SHORT": 0.0, "NEUTRAL": 0.0, "LONG": 0.0}
        for tf, proba in tf_probas.items():
            w = self.TF_WEIGHTS.get(tf, 0.33)
            scores["SHORT"]   += proba[0] * w
            scores["NEUTRAL"] += proba[1] * w
            scores["LONG"]    += proba[2] * w

        # Normalizar a suma 1.0
        total = sum(scores.values())
        if total > 0:
            scores = {k: v / total for k, v in scores.items()}

        direction  = max(scores, key=scores.get)
        confidence = scores[direction]
        phase      = self._detect_wyckoff_phase(df_15m)
        reason     = self._build_reason(direction, confidence, tf_votes, phase)

        return {
            "direction" : direction,
            "confidence": round(confidence, 4),
            "phase"     : phase,
            "reason"    : reason,
            "tf_votes"  : tf_votes,
            "scores"    : {k: round(v, 4) for k, v in scores.items()},
        }

    def _detect_wyckoff_phase(self, df: "pd.DataFrame | None") -> str:
        """
        Detecta la fase de Wyckoff actual (15m)
        basado en precio, volumen y momentum.
        """
        if df is None or len(df) < 20:
            return "UNKNOWN"

        close  = df["close"].values.astype(float)
        volume = df["volume"].values.astype(float)
        eps    = 1e-10

        ret_5     = (close[-1] - close[-6]) / (close[-6] + eps) \
                    if len(close) >= 6 else 0.0
        rng       = max(close[-20:]) - min(close[-20:])
        pos       = (close[-1] - min(close[-20:])) / (rng + eps)
        vol_decay = volume[-1] / (max(volume[-5:]) + eps)
        vol_avg   = np.mean(volume[-10:])

        if ret_5 > 0.02 and vol_decay > 0.7:
            return "MARKUP"
        if pos > 0.75 and vol_decay < 0.5:
            return "DISTRIBUTION"
        if ret_5 < -0.02 and volume[-1] > vol_avg:
            return "MARKDOWN"
        if pos < 0.35 and abs(ret_5) < 0.01:
            return "ACCUMULATION"
        return "TRANSITION"

    def _build_reason(
        self,
        direction  : str,
        confidence : float,
        tf_votes   : dict,
        phase      : str,
    ) -> str:
        votes_str = " | ".join(f"{tf}:{v}" for tf, v in tf_votes.items())
        return (
            f"{direction}:{confidence:.0%} "
            f"fase:{phase} "
            f"votos:[{votes_str}]"
        )

    # ── FILTRO DE ENTRADA ────────────────────────────────────

    def should_enter(
        self,
        df_1d        : "pd.DataFrame | None",
        df_1h        : "pd.DataFrame | None",
        df_15m       : "pd.DataFrame | None",
        bot_direction: str,
        min_conf     : float = MIN_CONFIDENCE,
    ) -> tuple:
        """
        Decide si aprobar o bloquear la entrada del bot.

        Logica:
          - IA confirma + confianza >= min_conf  -> True
          - IA contradice + confianza >= min_conf -> False (bloquea)
          - IA sin confianza suficiente           -> True (no interviene)

        Returns: (approved: bool, reason: str)
        """
        result = self.predict(df_1d, df_1h, df_15m)
        ai_dir = result["direction"]
        conf   = result["confidence"]
        reason = result["reason"]

        if ai_dir == bot_direction and conf >= min_conf:
            return True,  f"AI_CONFIRM: {reason}"

        if ai_dir != "NEUTRAL" and ai_dir != bot_direction and conf >= min_conf:
            return False, f"AI_BLOCK: {reason}"

        return True, f"AI_PASS: conf={conf:.0%} < {min_conf:.0%}"

    # ── GUARDAR / CARGAR ────────────────────────────────────

    def save(self, path: str = None):
        """Guarda el modelo entrenado en disco."""
        if path is None:
            path = str(MODEL_DIR / "candle_ai.pkl")
        data = {
            "models"    : self.models,
            "scalers"   : self.scalers,
            "metrics"   : self.metrics,
            "trained"   : self.trained,
            "tf_weights": self.TF_WEIGHTS,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)
        log.info(f"Modelo guardado en: {path}")

    def load(self, path: str = None) -> bool:
        """Carga el modelo desde disco. Retorna True si exitoso."""
        if path is None:
            path = str(MODEL_DIR / "candle_ai.pkl")
        if not os.path.exists(path):
            log.warning(f"Modelo no encontrado: {path}")
            return False
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.models   = data["models"]
        self.scalers  = data["scalers"]
        self.metrics  = data["metrics"]
        self.trained  = data["trained"]
        log.info(f"Modelo cargado desde: {path}")
        return True


# ══════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    ai    = CandlePatternAI()
    files = glob.glob(str(SAMPLE_DIR / "*.parquet"))

    if not files:
        print("ERROR: No hay datos del sampler.")
        print("Correr primero: python training/sampler.py")
        sys.exit(1)

    print(f"Dataset encontrado: {len(files)} archivos")
    print("Iniciando entrenamiento...")
    ai.train()
    ai.save()
    print("Modelo guardado")
    print("Siguiente paso: python training/train_ai.py")
