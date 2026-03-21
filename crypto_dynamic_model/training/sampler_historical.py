"""
sampler_historical.py — Generador de training data desde historial de Binance
==============================================================================

NO necesita paper_trades.csv ni trades reales.
Descarga OHLCV historico de Binance y genera miles de samples
reutilizando exactamente la misma logica de features y quality_score
que sampler_v2.py.

Como funciona:
  1. Descarga N simbolos × M dias × 3 timeframes (15m, 1h, 1d) de Binance
  2. Por cada DataFrame, desliza una ventana de 20+ velas
  3. En cada posicion extrae 37 features (mismas que sampler_v2)
  4. Calcula quality_score mirando `horizon` velas adelante
  5. Guarda como parquet en training/data/samples_hist/

Output compatible con train_ai_v2.py:
  training/data/samples_hist/
      15m_samples.parquet       ~ 50,000-200,000 rows
      1h_samples.parquet        ~ 20,000-80,000 rows
      1d_samples.parquet        ~ 5,000-20,000 rows
      metadata_hist.json

Uso:
  python -m training.sampler_historical [--symbols 80] [--days 365] [--workers 6]
  python -m training.sampler_historical --fast   (40 simbolos, 180 dias)
"""

from __future__ import annotations

import os
import sys
import json
import time
import logging
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime  import datetime, timezone, timedelta
from pathlib   import Path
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

# ── Silenciar numpy divide-by-zero (normal en datos flat) ─────────────────────
np.seterr(invalid="ignore", divide="ignore")

# ══════════════════════════════════════════════════════════════════════════════
# CONSTANTES
# ══════════════════════════════════════════════════════════════════════════════

_HERE        = Path(__file__).parent
SAMPLE_DIR_H = _HERE / "data" / "samples_hist"

# Timeframes y sus horizontes (heredados de sampler_v2)
TIMEFRAMES: Dict[str, Dict] = {
    "15m": {"horizon": 12, "threshold": 0.012, "limit_per_call": 1000},
    "1h" : {"horizon":  6, "threshold": 0.015, "limit_per_call":  720},
    "1d" : {"horizon":  4, "threshold": 0.020, "limit_per_call":  365},
}

# Simbolos por defecto si no se puede obtener la lista dinamicamente
_FALLBACK_SYMBOLS = [
    "BTC/USDT:USDT", "ETH/USDT:USDT", "BNB/USDT:USDT", "SOL/USDT:USDT",
    "XRP/USDT:USDT", "DOGE/USDT:USDT", "ADA/USDT:USDT", "AVAX/USDT:USDT",
    "LINK/USDT:USDT", "DOT/USDT:USDT", "MATIC/USDT:USDT", "UNI/USDT:USDT",
    "LTC/USDT:USDT", "BCH/USDT:USDT", "ATOM/USDT:USDT", "FIL/USDT:USDT",
    "NEAR/USDT:USDT", "APT/USDT:USDT", "OP/USDT:USDT",  "ARB/USDT:USDT",
    "INJ/USDT:USDT", "SUI/USDT:USDT",  "TIA/USDT:USDT", "SEI/USDT:USDT",
    "WLD/USDT:USDT", "PEPE/USDT:USDT", "SHIB/USDT:USDT","FLOKI/USDT:USDT",
    "JTO/USDT:USDT", "JUP/USDT:USDT",  "PYTH/USDT:USDT","W/USDT:USDT",
    "ENA/USDT:USDT", "ETHFI/USDT:USDT","RENDER/USDT:USDT","FET/USDT:USDT",
    "AAVE/USDT:USDT","MKR/USDT:USDT",  "SNX/USDT:USDT", "CRV/USDT:USDT",
]


# ══════════════════════════════════════════════════════════════════════════════
# OBTENCION DE SIMBOLOS
# ══════════════════════════════════════════════════════════════════════════════

def get_top_symbols(exchange, n: int = 80) -> List[str]:
    """
    Retorna los N simbolos de futuros USDT con mayor volumen 24h.
    Fallback a lista estatica si el exchange falla.
    """
    try:
        tickers  = exchange.fetch_tickers()
        futures  = [
            (sym, float(t.get("quoteVolume") or 0))
            for sym, t in tickers.items()
            if sym.endswith("/USDT:USDT") and float(t.get("quoteVolume") or 0) > 5_000_000
        ]
        futures.sort(key=lambda x: x[1], reverse=True)
        symbols = [sym for sym, _ in futures[:n]]
        log.info(f"  {len(symbols)} simbolos seleccionados por volumen 24h")
        return symbols
    except Exception as e:
        log.warning(f"  Error obteniendo tickers: {e} — usando lista estatica")
        return _FALLBACK_SYMBOLS[:n]


# ══════════════════════════════════════════════════════════════════════════════
# DESCARGA DE OHLCV HISTORICO
# ══════════════════════════════════════════════════════════════════════════════

def fetch_ohlcv_history(
    exchange,
    symbol   : str,
    timeframe: str,
    days     : int = 365,
) -> Optional[pd.DataFrame]:
    """
    Descarga hasta `days` dias de OHLCV del simbolo con paginacion y retry.

    Retorna DataFrame con columnas: open, high, low, close, volume
    Indice: DatetimeIndex UTC (necesario para ordenamiento; iloc funciona igual)
    """
    cfg         = TIMEFRAMES[timeframe]
    limit       = cfg["limit_per_call"]
    ms_per_bar  = {"15m": 900_000, "1h": 3_600_000, "1d": 86_400_000}[timeframe]
    since_ms    = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp() * 1000)

    all_bars: List = []
    since    = since_ms
    MAX_RETRIES = 3

    while True:
        # Retry con backoff exponencial para rate limit (HTTP 429)
        bars = None
        for attempt in range(MAX_RETRIES):
            try:
                bars = exchange.fetch_ohlcv(symbol, timeframe=timeframe,
                                             since=since, limit=limit)
                break
            except Exception as e:
                err = str(e).lower()
                if "429" in err or "rate" in err or "too many" in err or "ddos" in err:
                    wait = 2.0 ** attempt
                    log.debug(f"  Rate limit {symbol} {timeframe} — esperando {wait:.0f}s")
                    time.sleep(wait)
                elif attempt == MAX_RETRIES - 1:
                    # Fallo definitivo
                    if not all_bars:
                        return None
                    bars = []
                    break
                else:
                    time.sleep(0.5)

        if not bars:
            break

        all_bars.extend(bars)

        last_ts = bars[-1][0]
        since   = last_ts + ms_per_bar

        # Si la ultima barra ya llego al presente, parar
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        if since >= now_ms - ms_per_bar * 2:
            break

        # Pausa corta entre paginas para no saturar el API
        time.sleep(0.25)

    if not all_bars:
        return None

    df = pd.DataFrame(all_bars, columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    df = df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    df.set_index("ts", inplace=True)

    # Limpiar ceros y nulos
    df = df.replace(0, float("nan")).dropna(subset=["close", "volume"])
    df = df[df["close"] > 0]

    return df if len(df) >= 50 else None


# ══════════════════════════════════════════════════════════════════════════════
# CONSTRUCCION DEL DATASET (delega en sampler_v2)
# ══════════════════════════════════════════════════════════════════════════════

def _import_sampler_v2():
    """Importa funciones de sampler_v2 para reutilizar identicamente."""
    try:
        from training.sampler_v2 import (
            build_dataset_from_df,
            extract_features_v2,
            compute_quality_label,
            FEATURE_NAMES_V2,
        )
        return build_dataset_from_df, extract_features_v2, compute_quality_label, FEATURE_NAMES_V2
    except ImportError:
        # Fallback: importar desde path relativo si no esta en sys.path
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "sampler_v2",
            Path(__file__).parent / "sampler_v2.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return (mod.build_dataset_from_df, mod.extract_features_v2,
                mod.compute_quality_label, mod.FEATURE_NAMES_V2)


# ══════════════════════════════════════════════════════════════════════════════
# PROCESO POR SIMBOLO
# ══════════════════════════════════════════════════════════════════════════════

def process_symbol(
    exchange,
    symbol     : str,
    days       : int,
    stride     : int = 3,
) -> Dict[str, Optional[pd.DataFrame]]:
    """
    Descarga OHLCV historico del simbolo en los 3 timeframes
    y construye el dataset de features + quality_score para cada uno.

    stride: cada cuantas posiciones extraer features (reduce volumen de datos).
      stride=1 = todas las velas (maximo detalle, mayor RAM/disco)
      stride=3 = cada 3 velas (default, buen balance densidad/memoria)
      stride=5 = cada 5 velas (modo conservador de memoria)

    Retorna dict {timeframe: DataFrame | None}
    """
    result: Dict[str, Optional[pd.DataFrame]] = {}

    for tf in TIMEFRAMES:
        try:
            df = fetch_ohlcv_history(exchange, symbol, tf, days=days)
            if df is None or len(df) < 50:
                result[tf] = None
                continue

            # Construir dataset con stride para controlar volumen de datos
            ds = _build_with_stride(df, tf, stride=stride)
            if ds is not None and len(ds) > 0:
                ds["symbol"] = symbol
                result[tf] = ds
            else:
                result[tf] = None

        except Exception as e:
            log.debug(f"  {symbol} {tf}: {e}")
            result[tf] = None

    return result


def _build_with_stride(
    df      : pd.DataFrame,
    tf      : str,
    stride  : int = 3,
) -> Optional[pd.DataFrame]:
    """
    Llama build_dataset_from_df pero con stride — extrae features cada N velas
    en lugar de todas las posiciones. Reduce el volumen de datos sin perder
    diversidad de patrones.

    Para 365 dias de 15m (35,040 velas):
      stride=1 → ~35,000 rows por simbolo
      stride=3 → ~11,700 rows por simbolo  ← default
      stride=5 → ~7,000  rows por simbolo
    """
    from training.sampler_v2 import (
        extract_features_v2, compute_quality_label,
        FEATURE_NAMES_V2, HORIZONS, THRESHOLD,
    )

    horizon   = HORIZONS[tf]
    threshold = THRESHOLD[tf]

    if len(df) < horizon + 30:
        return None

    rows = []
    for idx in range(20, len(df) - horizon, stride):  # <-- stride aqui
        qs = compute_quality_label(df, idx, horizon, threshold)
        if np.isnan(qs):
            continue
        feats = extract_features_v2(df.iloc[:idx + 1])
        rows.append(list(feats) + [qs, tf])

    if not rows:
        return None

    cols = FEATURE_NAMES_V2 + ["quality_score", "timeframe"]
    return pd.DataFrame(rows, columns=cols)


# ══════════════════════════════════════════════════════════════════════════════
# PROCESO PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

def run_historical_sampler(
    exchange,
    n_symbols : int = 80,
    days      : int = 365,
    workers   : int = 4,
) -> Dict:
    """
    Proceso completo:
      1. Obtiene top N simbolos por volumen
      2. Descarga OHLCV historico en paralelo (3 timeframes × N simbolos)
      3. Construye dataset de features + quality_score
      4. Guarda parquets en training/data/samples_hist/
      5. Retorna estadisticas del proceso

    workers: hilos paralelos para descarga (max 6 para no exceder rate limit)
    """
    # Validar que sampler_v2 es importable antes de empezar
    try:
        _import_sampler_v2()
    except Exception as e:
        log.error(f"No se puede importar sampler_v2: {e}")
        raise

    SAMPLE_DIR_H.mkdir(parents=True, exist_ok=True)

    # Directorio temporal para parquets por simbolo (evita acumular en RAM)
    tmp_dir = SAMPLE_DIR_H / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 60)
    log.info("  SAMPLER HISTORICO v1.0")
    log.info(f"  Simbolos: {n_symbols} | Dias: {days} | Hilos: {workers}")
    log.info("=" * 60)

    # ── PASO 1: Obtener simbolos ─────────────────────────────────────────────
    log.info("PASO 1 — Obteniendo simbolos por volumen...")
    symbols = get_top_symbols(exchange, n=n_symbols)

    # ── PASO 2: Descargar y procesar en paralelo ─────────────────────────────
    log.info(f"PASO 2 — Procesando {len(symbols)} simbolos ({days} dias x 3 timeframes)...")
    log.info(f"  Estimado: ~{len(symbols) * days / 365 * 3:.0f} llamadas a Binance API")
    log.info(f"  Memoria: cada simbolo se escribe a disco inmediatamente (no acumula en RAM)")

    stats  = {
        "symbols_ok"  : 0,
        "symbols_fail": 0,
        "rows_by_tf"  : {tf: 0 for tf in TIMEFRAMES},
        "started_at"  : datetime.now(timezone.utc).isoformat(),
    }
    lock   = threading.Lock()
    done   = [0]

    def _work(sym: str):
        """Procesa un simbolo y escribe los resultados a disco inmediatamente."""
        res = process_symbol(exchange, sym, days)
        sym_clean = sym.replace("/", "_").replace(":", "_")

        with lock:
            done[0] += 1
            any_ok = False
            for tf, df_sym in res.items():
                if df_sym is not None and len(df_sym) > 0:
                    # Escribir a archivo temporal por simbolo — libera RAM inmediatamente
                    tmp_path = tmp_dir / f"{tf}_{sym_clean}.parquet"
                    try:
                        df_sym.to_parquet(tmp_path, index=False, compression="snappy")
                        stats["rows_by_tf"][tf] += len(df_sym)
                        any_ok = True
                    except Exception as e:
                        log.debug(f"  Error escribiendo {tmp_path}: {e}")
            if any_ok:
                stats["symbols_ok"] += 1
            else:
                stats["symbols_fail"] += 1
            if done[0] % 10 == 0 or done[0] == len(symbols):
                total = sum(stats["rows_by_tf"].values())
                log.info(
                    f"  [{done[0]:>3}/{len(symbols)}] "
                    f"ok={stats['symbols_ok']} "
                    f"fail={stats['symbols_fail']} "
                    f"rows={total:,}"
                )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_work, s): s for s in symbols}
        for f in as_completed(futs):
            try:
                f.result()
            except Exception as e:
                sym = futs[f]
                log.debug(f"  Error en {sym}: {e}")

    if stats["symbols_ok"] == 0:
        log.error("Ningun simbolo procesado correctamente. Verifica la conexion al exchange.")
        return stats

    # ── PASO 3: Consolidar desde archivos temporales y guardar ────────────────
    log.info("PASO 3 — Consolidando archivos temporales y guardando parquets finales...")

    saved = {}
    for tf in TIMEFRAMES:
        # Leer archivos temporales desde disco (no acumulados en RAM)
        tmp_files = sorted(tmp_dir.glob(f"{tf}_*.parquet"))
        if not tmp_files:
            log.warning(f"  {tf}: sin datos — saltando")
            continue

        log.info(f"  {tf}: leyendo {len(tmp_files)} archivos temporales...")
        parts = []
        for p in tmp_files:
            try:
                parts.append(pd.read_parquet(p))
            except Exception as e:
                log.debug(f"  Error leyendo {p}: {e}")

        if not parts:
            continue

        combined = pd.concat(parts, ignore_index=True)
        del parts   # liberar RAM inmediatamente

        combined = combined.dropna(subset=["quality_score"])
        combined = combined[combined["quality_score"].between(0.0, 1.0)]

        # Asegurar que symbol existe (compatibilidad con sampler_v2)
        if "symbol" not in combined.columns:
            combined["symbol"] = "unknown"

        # Shuffle para eliminar sesgo temporal al entrenar
        combined = combined.sample(frac=1.0, random_state=42).reset_index(drop=True)

        path = SAMPLE_DIR_H / f"{tf}_samples.parquet"
        combined.to_parquet(path, index=False, compression="snappy")

        stats["rows_by_tf"][tf] = len(combined)
        saved[tf] = str(path)
        log.info(f"  {tf}: {len(combined):,} samples → {path.name}")

        # Distribucion de quality_score
        qs = combined["quality_score"]
        log.info(
            f"       quality_score: "
            f"p25={qs.quantile(0.25):.3f}  "
            f"med={qs.median():.3f}  "
            f"p75={qs.quantile(0.75):.3f}  "
            f"mean={qs.mean():.3f}"
        )
        del combined   # liberar RAM

    # Limpiar archivos temporales
    import shutil
    try:
        shutil.rmtree(tmp_dir)
        log.info(f"  Archivos temporales eliminados.")
    except Exception:
        pass

    # ── PASO 4: Metadata ──────────────────────────────────────────────────────
    stats["finished_at"] = datetime.now(timezone.utc).isoformat()
    stats["total_rows"]  = sum(stats["rows_by_tf"].values())
    stats["saved_files"] = saved
    stats["n_symbols"]   = len(symbols)
    stats["days"]        = days

    meta_path = SAMPLE_DIR_H / "metadata_hist.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    log.info("=" * 60)
    log.info(f"  TOTAL: {stats['total_rows']:,} samples en {len(saved)} timeframes")
    log.info(f"  Metadata: {meta_path}")
    log.info("=" * 60)

    return stats


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Genera training data desde historial de Binance"
    )
    parser.add_argument("--symbols", type=int, default=80,
                        help="Numero de simbolos a procesar (default: 80)")
    parser.add_argument("--days",    type=int, default=365,
                        help="Dias de historial a descargar (default: 365)")
    parser.add_argument("--workers", type=int, default=4,
                        help="Hilos paralelos (default: 4, max recomendado: 6)")
    parser.add_argument("--fast",    action="store_true",
                        help="Modo rapido: 40 simbolos, 180 dias, 4 hilos")
    args = parser.parse_args()

    if args.fast:
        args.symbols = 40
        args.days    = 180
        args.workers = 4
        log.info("Modo --fast activado: 40 simbolos, 180 dias")

    # Conectar al exchange
    try:
        from data.binance_connector import connect
        exchange = connect()
        log.info("Exchange conectado.")
    except Exception as e:
        log.error(f"No se pudo conectar al exchange: {e}")
        sys.exit(1)

    run_historical_sampler(
        exchange  = exchange,
        n_symbols = args.symbols,
        days      = args.days,
        workers   = min(args.workers, 6),  # cap en 6 para no exceder rate limit
    )


if __name__ == "__main__":
    main()
