"""
hmm_trainer.py — Entrenamiento del modelo HMM de régimen de mercado
====================================================================
Script standalone.  Ejecutar desde la raíz del proyecto:

    python training/hmm_trainer.py [--days 730] [--timeframe 4h]

Flujo:
  1. Descarga BTC/USDT:USDT + ETH/USDT:USDT a 4 h desde Binance Futuros
     (2 años ≈ 4 380 candles por símbolo usando ccxt con paginación)
  2. Construye features: [log_return, volatility_5, volume_ratio]
  3. Entrena GaussianHMM(n_components=4, covariance_type='full', n_iter=200)
     sobre la serie concatenada de BTC + ETH
  4. Auto-etiqueta los estados por propiedades (retorno, volatilidad)
     -> BULL_TREND | BEAR_TREND | RANGING | VOLATILE
  5. Evalúa distribución de estados, retorno medio, volatilidad media
  6. Guarda modelo en training/data/models/hmm_regime_model.pkl

Dependencias:
    pip install hmmlearn ccxt numpy
"""

import argparse
import os
import pickle
import sys
import time
from typing import List, Dict, Tuple

import numpy as np

# ─── Paths ────────────────────────────────────────────────────────────────────
_HERE       = os.path.dirname(os.path.abspath(__file__))
_DATA_DIR   = os.path.join(_HERE, "data", "models")
_OUTPUT_PKL = os.path.join(_DATA_DIR, "hmm_regime_model.pkl")

# ─── Config ───────────────────────────────────────────────────────────────────
SYMBOLS    = ["BTC/USDT:USDT", "ETH/USDT:USDT"]
TIMEFRAME  = "4h"
N_STATES   = 4
N_ITER     = 200
LIMIT_PER_REQUEST = 1000   # máximo candles por petición ccxt

# ─── Descarga de datos ────────────────────────────────────────────────────────

def fetch_ohlcv(symbol: str, timeframe: str, days: int) -> List[dict]:
    """
    Descarga datos OHLCV de Binance Futuros con paginación.
    Retorna lista de dicts {open, high, low, close, volume, ts}.
    """
    try:
        import ccxt
    except ImportError:
        print("ERROR: Instala ccxt:  pip install ccxt")
        sys.exit(1)

    exchange = ccxt.binance({
        "enableRateLimit": True,
        "options": {"defaultType": "future"},
    })

    ms_per_candle  = _timeframe_to_ms(timeframe)
    since          = exchange.milliseconds() - days * 24 * 3600 * 1000
    all_candles    = []
    retries        = 0

    print(f"  Descargando {symbol} {timeframe} ({days} días)...")

    while True:
        try:
            batch = exchange.fetch_ohlcv(
                symbol,
                timeframe=timeframe,
                since=since,
                limit=LIMIT_PER_REQUEST,
            )
        except Exception as e:
            retries += 1
            if retries > 5:
                print(f"  ERROR tras 5 reintentos: {e}")
                break
            time.sleep(2 ** retries)
            continue

        if not batch:
            break

        all_candles.extend(batch)
        last_ts = batch[-1][0]

        # Si el último candle está cerca del presente, terminamos
        if len(batch) < LIMIT_PER_REQUEST or last_ts >= exchange.milliseconds() - ms_per_candle:
            break

        since   = last_ts + ms_per_candle
        retries = 0
        time.sleep(exchange.rateLimit / 1000)

    # Deduplicar y ordenar
    seen = {}
    for c in all_candles:
        seen[c[0]] = c
    sorted_candles = sorted(seen.values(), key=lambda x: x[0])

    result = [
        {"ts": c[0], "open": c[1], "high": c[2], "low": c[3],
         "close": c[4], "volume": c[5]}
        for c in sorted_candles
    ]
    print(f"    -> {len(result)} candles")
    return result


def _timeframe_to_ms(tf: str) -> int:
    units = {"m": 60_000, "h": 3_600_000, "d": 86_400_000, "w": 604_800_000}
    for suffix, mult in units.items():
        if tf.endswith(suffix):
            return int(tf[:-1]) * mult
    return 3_600_000   # default 1h


# ─── Feature engineering ──────────────────────────────────────────────────────

def build_features(candles: List[dict]) -> np.ndarray:
    """
    3 features por candle:
      0: log_return   = log(close_t / close_{t-1})
      1: volatility_5 = std. desv. de los últimos 5 log_returns
      2: volume_ratio = volume_t / mean(volume_{t-19:t})  (ventana 20)
    """
    closes  = np.array([c["close"]  for c in candles], dtype=float)
    volumes = np.array([c["volume"] for c in candles], dtype=float)

    log_ret = np.diff(np.log(closes + 1e-12))   # N-1 valores
    N       = len(log_ret)

    # volatility_5: std de ventana 5
    vol5 = np.zeros(N)
    for i in range(N):
        window = log_ret[max(0, i-4):i+1]
        vol5[i] = window.std()

    # volume_ratio: vol normalizado por media móvil de 20
    vols_shifted = volumes[1:]   # alinear con log_ret (drop primer candle)
    vol20 = np.zeros(N)
    for i in range(N):
        window = vols_shifted[max(0, i-19):i+1]
        avg    = window.mean()
        vol20[i] = vols_shifted[i] / avg if avg > 0 else 1.0

    return np.column_stack([log_ret, vol5, vol20])


# ─── Entrenamiento HMM ────────────────────────────────────────────────────────

def train_hmm(X: np.ndarray, n_states: int = N_STATES) -> object:
    """
    Entrena GaussianHMM y retorna el modelo.
    """
    try:
        from hmmlearn.hmm import GaussianHMM
    except ImportError:
        print("ERROR: Instala hmmlearn:  pip install hmmlearn")
        sys.exit(1)

    model = GaussianHMM(
        n_components    = n_states,
        covariance_type = "full",
        n_iter          = N_ITER,
        random_state    = 42,
        verbose         = False,
    )
    model.fit(X)
    return model


# ─── Auto-etiquetado de estados ───────────────────────────────────────────────

def auto_label_states(
    model  : object,
    X      : np.ndarray,
    n_states: int = N_STATES,
) -> List[str]:
    """
    Asigna nombre de régimen a cada estado HMM basado en las
    propiedades de los segmentos que predice:

      - Estado con mayor volatilidad media -> VOLATILE
      - Estado con mayor retorno medio     -> BULL_TREND
      - Estado con menor retorno medio     -> BEAR_TREND
      - Estado restante                    -> RANGING

    Retorna lista de N_STATES strings en orden de índice de estado.
    """
    states = model.predict(X)

    mean_ret = np.zeros(n_states)
    mean_vol = np.zeros(n_states)

    for s in range(n_states):
        mask = states == s
        if mask.sum() == 0:
            continue
        mean_ret[s] = X[mask, 0].mean()   # log_return
        mean_vol[s] = X[mask, 1].mean()   # volatility_5

    labels = [None] * n_states

    # Más volátil
    volatile_idx = int(np.argmax(mean_vol))
    labels[volatile_idx] = "VOLATILE"

    remaining = [i for i in range(n_states) if labels[i] is None]

    # Mayor retorno entre los restantes -> BULL
    bull_idx = remaining[int(np.argmax(mean_ret[remaining]))]
    labels[bull_idx] = "BULL_TREND"
    remaining.remove(bull_idx)

    # Menor retorno entre los restantes -> BEAR
    bear_idx = remaining[int(np.argmin(mean_ret[remaining]))]
    labels[bear_idx] = "BEAR_TREND"
    remaining.remove(bear_idx)

    # El que queda -> RANGING
    for idx in remaining:
        labels[idx] = "RANGING"

    return labels


# ─── Evaluación ───────────────────────────────────────────────────────────────

def evaluate(model: object, X: np.ndarray, labels: List[str]) -> None:
    states  = model.predict(X)
    n_total = len(states)

    print("\n=== Evaluación del modelo HMM ===")
    print(f"  Total candles entrenados: {n_total}")
    print(f"  Log-likelihood:           {model.score(X):.2f}\n")

    for s, label in enumerate(labels):
        mask   = states == s
        count  = mask.sum()
        pct    = count / n_total * 100
        ret    = X[mask, 0].mean() * 100 if count else 0
        vol    = X[mask, 1].mean() * 100 if count else 0
        vr     = X[mask, 2].mean()       if count else 0
        print(
            f"  Estado {s} [{label:12s}]: "
            f"{count:5d} candles ({pct:5.1f} %)  "
            f"ret={ret:+.4f}%  vol={vol:.4f}%  vol_ratio={vr:.2f}"
        )

    print()


# ─── Guardar modelo ───────────────────────────────────────────────────────────

def save_model(model: object, labels: List[str]) -> None:
    os.makedirs(_DATA_DIR, exist_ok=True)
    pkg = {
        "model":        model,
        "state_labels": labels,
        "version":      "1.0",
        "symbols":      SYMBOLS,
        "timeframe":    TIMEFRAME,
    }
    with open(_OUTPUT_PKL, "wb") as f:
        pickle.dump(pkg, f, protocol=4)
    print(f"  Modelo guardado en: {_OUTPUT_PKL}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main(days: int = 730, timeframe: str = TIMEFRAME) -> None:
    print(f"\n=== HMM Regime Trainer ===")
    print(f"  Símbolos:   {SYMBOLS}")
    print(f"  Timeframe:  {timeframe}")
    print(f"  Días:       {days}")
    print(f"  Estados:    {N_STATES}")
    print()

    all_features: List[np.ndarray] = []

    for symbol in SYMBOLS:
        candles  = fetch_ohlcv(symbol, timeframe, days)
        if len(candles) < 100:
            print(f"  WARN: Pocos datos para {symbol} ({len(candles)}), omitiendo.")
            continue
        features = build_features(candles)
        all_features.append(features)
        print(f"    Features shape: {features.shape}")

    if not all_features:
        print("ERROR: Sin datos para entrenar.")
        sys.exit(1)

    X_full = np.vstack(all_features)
    print(f"\n  Dataset total: {X_full.shape[0]} candles x {X_full.shape[1]} features")

    # Normalizar features (z-score)
    X_mean = X_full.mean(axis=0)
    X_std  = X_full.std(axis=0) + 1e-12
    X_norm = (X_full - X_mean) / X_std

    print("\n  Entrenando GaussianHMM...")
    t0    = time.time()
    model = train_hmm(X_norm, N_STATES)
    print(f"  Entrenamiento completado en {time.time() - t0:.1f} s")

    labels = auto_label_states(model, X_norm, N_STATES)
    print(f"  Etiquetas auto-asignadas: {labels}")

    evaluate(model, X_norm, labels)
    save_model(model, labels)
    print("=== Listo ===\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrena modelo HMM de régimen de mercado")
    parser.add_argument("--days",      type=int, default=730,  help="Días de historia (default 730)")
    parser.add_argument("--timeframe", type=str, default="4h", help="Timeframe (default 4h)")
    args = parser.parse_args()
    main(days=args.days, timeframe=args.timeframe)
