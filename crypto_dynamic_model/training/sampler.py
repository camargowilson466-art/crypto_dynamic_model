"""
sampler.py — Muestreo Estratificado para IA
============================================

TEORIA ESTADISTICA:
  Formula de poblacion finita:
  n = Z^2 * p * (1-p) * N / (e^2 * (N-1) + Z^2 * p * (1-p))

  Parametros:
    Z = 2.576  (99% confianza)
    p = 0.50   (maximo conservador)
    e = 0.05   (5% error)

RESULTADO:
  ~315 tokens de ~600 posibles
  Elegidos por maxima diversidad (minima correlacion entre si)

  Por cada token:
    3 timeframes x 4 estratos
    1d:  413 velas x 4 = 1,652
    1h:  647 velas x 4 = 2,588
    15m: 659 velas x 4 = 2,636
    Total: ~6,876 velas por token

  Dataset final:
    315 x 6,876 = ~2,166,540 velas
"""

import os
import sys
import math
import json
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# UTF-8 en consola Windows (igual que downloader.py)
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
# CONSTANTES ESTADISTICAS
# ══════════════════════════════════════════════════════════════

Z     = 2.576   # 99% confianza
P     = 0.50    # proporcion conservadora
E     = 0.05    # 5% margen de error
N_POP = 600     # poblacion total estimada

# Velas por estrato por timeframe
VELAS_1D  = 413   # ~14 meses de contexto macro
VELAS_1H  = 647   # ~27 dias de contexto sesion
VELAS_15M = 659   # ~7 dias de entrada exacta

# 4 estratos del mercado
ESTRATOS = ["bull", "bear", "volatile", "flat"]

# Timeframes y velas por estrato
TIMEFRAMES: Dict[str, int] = {
    "1d" : VELAS_1D,
    "1h" : VELAS_1H,
    "15m": VELAS_15M,
}

# Directorio de salida
_HERE      = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR = Path(_HERE) / "data" / "samples"


# ══════════════════════════════════════════════════════════════
# FORMULA ESTADISTICA
# ══════════════════════════════════════════════════════════════

def sample_size(
    N: int,
    z: float = Z,
    p: float = P,
    e: float = E,
) -> int:
    """
    Tamano de muestra para poblacion finita.

    n = Z^2 * p * (1-p) * N
        ─────────────────────────────────────────────
        e^2 * (N-1) + Z^2 * p * (1-p)
    """
    z2  = z ** 2
    pq  = p * (1 - p)
    num = z2 * pq * N
    den = (e ** 2) * (N - 1) + z2 * pq
    return min(math.ceil(num / den), N)


def print_formula(N: int) -> int:
    """Imprime el calculo de la formula y retorna n."""
    n = sample_size(N)
    print(f"""
╔══════════════════════════════════════════╗
║   FORMULA ESTADISTICA DE MUESTREO       ║
╠══════════════════════════════════════════╣
║  Poblacion total (N)   : {N:>6} tokens  ║
║  Confianza             :    99%          ║
║  Z                     :  2.576          ║
║  p                     :   0.50          ║
║  Error (e)             :   5.0%          ║
╠══════════════════════════════════════════╣
║  MUESTRA NECESARIA (n) : {n:>6} tokens  ║
╚══════════════════════════════════════════╝
""")
    return n


# ══════════════════════════════════════════════════════════════
# OBTENER TODOS LOS TOKENS DE BINANCE
# ══════════════════════════════════════════════════════════════

def get_all_futures_symbols(exchange) -> List[str]:
    """Obtiene todos los pares USDT perpetuos de Binance Futures."""
    markets = exchange.load_markets()
    symbols = [
        s for s, m in markets.items()
        if ":USDT" in s
        and m.get("type") == "swap"
        and m.get("active", True)
        and m.get("quote") == "USDT"
    ]
    log.info(f"Futures disponibles: {len(symbols)} tokens")
    return sorted(symbols)


def get_alpha_symbols(exchange, futures_set: set) -> List[str]:
    """
    Retorna tokens Alpha conocidos que ya esten activos en futuros.
    Filtra contra el conjunto real de mercados para evitar errores.
    """
    alpha_candidates = [
        "UAI/USDT:USDT",
        "TRADOOR/USDT:USDT",
        "ARIA/USDT:USDT",
        "HOOK/USDT:USDT",
        "VANRY/USDT:USDT",
        "NIGHT/USDT:USDT",
        "KITE/USDT:USDT",
        "MON/USDT:USDT",
        "SAHARA/USDT:USDT",
    ]
    confirmed = [s for s in alpha_candidates if s in futures_set]
    log.info(f"Alpha tokens confirmados en futuros: {len(confirmed)}")
    return confirmed


# ══════════════════════════════════════════════════════════════
# DESCARGA DE DATOS
# ══════════════════════════════════════════════════════════════

def fetch_ohlcv(
    exchange,
    symbol    : str,
    timeframe : str,
    n_candles : int,
) -> Optional[pd.DataFrame]:
    """
    Descarga n_candles velas de un simbolo.
    Retorna DataFrame OHLCV o None si falla.
    """
    try:
        raw = exchange.fetch_ohlcv(
            symbol,
            timeframe = timeframe,
            limit     = n_candles,
        )
        if not raw or len(raw) < 50:
            return None

        df = pd.DataFrame(
            raw,
            columns=["timestamp", "open", "high", "low", "close", "volume"],
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df = df.set_index("timestamp").astype(float).dropna()
        return df

    except Exception as ex:
        log.debug(f"  fetch_ohlcv error {symbol} {timeframe}: {ex}")
        return None


# ══════════════════════════════════════════════════════════════
# CORRELACION Y DIVERSIDAD
# ══════════════════════════════════════════════════════════════

def compute_correlation_matrix(
    returns: Dict[str, pd.Series],
) -> pd.DataFrame:
    """
    Matriz de correlacion de retornos entre tokens.
    Alinea por timestamp — llena NaN con 0 antes del calculo.
    """
    df = pd.DataFrame(returns).fillna(0)
    return df.corr()


def select_diverse_tokens(
    corr_matrix : pd.DataFrame,
    n_select    : int,
) -> List[str]:
    """
    Selecciona n_select tokens con maxima diversidad usando
    el algoritmo Greedy Minimum Correlation:

    1. Empezar con el token de menor correlacion promedio global
    2. En cada iteracion agregar el candidato que tenga
       menor correlacion promedio con los ya elegidos
    3. Repetir hasta alcanzar n_select
    """
    tokens   = list(corr_matrix.columns)
    selected : List[str] = []

    # Primer token: menor correlacion promedio con todos
    avg_corr = corr_matrix.abs().mean()
    first    = avg_corr.idxmin()
    selected.append(first)
    log.info(f"Token inicial: {first} (corr promedio: {avg_corr[first]:.3f})")

    while len(selected) < n_select:
        remaining = [t for t in tokens if t not in selected]
        if not remaining:
            break

        # Menor correlacion promedio con el conjunto ya elegido
        best_token = min(
            remaining,
            key=lambda c: corr_matrix.loc[c, selected].abs().mean(),
        )
        selected.append(best_token)

        if len(selected) % 50 == 0:
            log.info(f"  Seleccionados: {len(selected)}/{n_select}")

    return selected


# ══════════════════════════════════════════════════════════════
# MUESTREO ESTRATIFICADO POR FASES DEL MERCADO
# ══════════════════════════════════════════════════════════════

def find_strata(
    df      : pd.DataFrame,
    n_velas : int,
) -> Dict[str, pd.DataFrame]:
    """
    Encuentra las 4 mejores ventanas del historial
    correspondientes a cada fase del mercado.

    BULL     : ventana con mayor retorno acumulado
    BEAR     : ventana con menor retorno acumulado
    VOLATILE : ventana con mayor ATR promedio
    FLAT     : ventana con menor ATR promedio
    """
    if len(df) < n_velas * 2:
        # Datos insuficientes — dividir en 4 trozos iguales
        chunk = max(1, len(df) // 4)
        return {
            "bull"    : df.iloc[0          : chunk    ],
            "bear"    : df.iloc[chunk      : chunk * 2],
            "volatile": df.iloc[chunk * 2  : chunk * 3],
            "flat"    : df.iloc[chunk * 3  :           ],
        }

    returns      = df["close"].pct_change(n_velas)
    atr          = df["high"] - df["low"]
    atr_rolling  = atr.rolling(n_velas).mean()

    idx_bull     = returns.idxmax()
    idx_bear     = returns.idxmin()
    idx_volatile = atr_rolling.idxmax()
    idx_flat     = atr_rolling.idxmin()

    def _extract(idx) -> pd.DataFrame:
        pos   = df.index.get_loc(idx)
        start = max(0, pos - n_velas)
        return df.iloc[start : pos].copy()

    return {
        "bull"    : _extract(idx_bull),
        "bear"    : _extract(idx_bear),
        "volatile": _extract(idx_volatile),
        "flat"    : _extract(idx_flat),
    }


def validate_stratum(df: pd.DataFrame, min_rows: int = 50) -> bool:
    """
    Verifica que una muestra de estrato sea de calidad suficiente.

    Criterios:
      - Suficientes filas
      - Menos del 5% de NaN
      - Rango de precio > 1% (no es stablecoin/congelado)
      - Volumen con variacion (no es volumen fake/constante)
    """
    if len(df) < min_rows:
        return False
    if df.isnull().mean().mean() > 0.05:
        return False
    price_range_pct = (df["close"].max() - df["close"].min()) / df["close"].mean()
    if price_range_pct < 0.01:
        return False
    if df["volume"].std() == 0:
        return False
    return True


# ══════════════════════════════════════════════════════════════
# PROCESO PRINCIPAL
# ══════════════════════════════════════════════════════════════

def run_sampler(exchange) -> Dict:
    """
    Proceso completo de muestreo estratificado.

    PASO 1: Obtener poblacion total de Binance Futures + Alpha
    PASO 2: Aplicar formula estadistica → n tokens necesarios
    PASO 3: Descargar retornos en 15m para calcular correlaciones
    PASO 4: Seleccionar n tokens con minima correlacion mutua
    PASO 5: Descargar 3 timeframes x 4 estratos por token
    PASO 6: Validar calidad de cada muestra
    PASO 7: Guardar dataset + metadata.json
    """
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    # ── PASO 1: Poblacion total ───────────────────────────────
    log.info("PASO 1 — Obteniendo poblacion total...")
    futures_symbols  = get_all_futures_symbols(exchange)
    futures_set      = set(futures_symbols)
    alpha_symbols    = get_alpha_symbols(exchange, futures_set)
    all_symbols      = list(futures_set | set(alpha_symbols))
    N_total          = len(all_symbols)
    log.info(f"Poblacion total: {N_total} tokens")

    # ── PASO 2: Formula estadistica ──────────────────────────
    log.info("PASO 2 — Calculando tamano de muestra...")
    n_tokens = print_formula(N_total)
    log.info(f"Tokens necesarios: {n_tokens}")

    # ── PASO 3: Correlaciones en 15m ─────────────────────────
    log.info(f"PASO 3 — Calculando correlaciones "
             f"({len(all_symbols)} tokens, ~500 velas 15m)...")
    returns: Dict[str, pd.Series] = {}

    for i, sym in enumerate(all_symbols):
        df = fetch_ohlcv(exchange, sym, "15m", 500)
        if df is not None and len(df) >= 100:
            returns[sym] = df["close"].pct_change().dropna()
        if (i + 1) % 50 == 0:
            log.info(f"  Correlaciones: {i+1}/{len(all_symbols)} "
                     f"con datos: {len(returns)}")

    log.info(f"  Tokens con datos: {len(returns)}")

    if len(returns) < 2:
        log.error("No hay suficientes tokens con datos para calcular correlacion")
        return {}

    corr_matrix   = compute_correlation_matrix(returns)
    global_corr   = corr_matrix.abs().mean().mean()
    log.info(f"  Correlacion promedio global: {global_corr:.3f}")

    # ── PASO 4: Seleccionar tokens diversos ──────────────────
    n_select = min(n_tokens, len(returns))
    log.info(f"PASO 4 — Seleccionando {n_select} tokens con minima correlacion...")
    selected_tokens = select_diverse_tokens(corr_matrix, n_select)
    log.info(f"  Tokens seleccionados: {len(selected_tokens)}")

    # Correlacion final entre elegidos
    avg_corr_final = 0.0
    if len(selected_tokens) > 1:
        sub_vals = corr_matrix.loc[selected_tokens, selected_tokens].abs().values.copy()
        np.fill_diagonal(sub_vals, 0)
        avg_corr_final = float(sub_vals.mean())
        log.info(f"  Correlacion promedio entre elegidos: {avg_corr_final:.3f}")

    # ── PASO 5 + 6: Descargar estratos y validar ─────────────
    log.info("PASO 5 — Descargando 3 timeframes x 4 estratos por token...")

    dataset: Dict[str, Dict] = {}
    stats = {
        "tokens_ok"    : 0,
        "tokens_fail"  : 0,
        "total_velas"  : 0,
        "strata_counts": {e: 0 for e in ESTRATOS},
    }

    for i, sym in enumerate(selected_tokens):
        sym_data : Dict[str, Dict] = {}

        for tf, n_velas in TIMEFRAMES.items():
            # Descargar suficientes velas para cubrir los 4 estratos
            # ccxt devuelve max ~1500 velas por request — limitamos la peticion
            n_download = min(n_velas * 8, 1500)
            df_full    = fetch_ohlcv(exchange, sym, tf, n_download)

            # Minimo: al menos n_velas para extraer 1 estrato
            # (no exigir *2 — muchos tokens son recientes y no tienen tanto historial)
            if df_full is None or len(df_full) < n_velas:
                log.debug(f"  SKIP {sym} {tf}: solo {len(df_full) if df_full is not None else 0} velas")
                continue

            strata = find_strata(df_full, n_velas)
            sym_data[tf] = {}
            for estrato, df_strat in strata.items():
                if validate_stratum(df_strat, min_rows=50):
                    sym_data[tf][estrato] = df_strat
                    stats["strata_counts"][estrato] += 1
                    stats["total_velas"] += len(df_strat)

        # Token ok si tiene datos en al menos un timeframe
        if sym_data:
            dataset[sym] = sym_data
            stats["tokens_ok"] += 1
        else:
            stats["tokens_fail"] += 1
            log.debug(f"  FAIL: {sym}")

        if (i + 1) % 20 == 0:
            log.info(f"  Progreso: {i+1}/{len(selected_tokens)}  "
                     f"OK:{stats['tokens_ok']}  "
                     f"Fail:{stats['tokens_fail']}")

    # ── PASO 7: Guardar dataset ──────────────────────────────
    log.info("PASO 6 — Guardando dataset en disco...")

    saved_files = 0
    for sym, tf_data in dataset.items():
        sym_clean = sym.replace("/", "_").replace(":", "_")
        for tf, strata in tf_data.items():
            for estrato, df in strata.items():
                path = SAMPLE_DIR / f"{sym_clean}_{tf}_{estrato}.parquet"
                df.to_parquet(path)
                saved_files += 1

    log.info(f"  Archivos guardados: {saved_files}")

    # Guardar metadata
    metadata = {
        "fecha"            : datetime.now(timezone.utc).isoformat(),
        "n_poblacion"      : N_total,
        "n_tokens_formula" : n_tokens,
        "n_tokens_ok"      : stats["tokens_ok"],
        "n_tokens_fail"    : stats["tokens_fail"],
        "tokens"           : selected_tokens,
        "timeframes"       : TIMEFRAMES,
        "estratos"         : ESTRATOS,
        "total_velas"      : stats["total_velas"],
        "strata_counts"    : stats["strata_counts"],
        "correlacion_global": round(global_corr, 4),
        "correlacion_final" : round(avg_corr_final, 4),
    }

    meta_path = SAMPLE_DIR / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    log.info(f"  Metadata guardada en {meta_path}")

    # ── REPORTE FINAL ────────────────────────────────────────
    print(f"""
╔══════════════════════════════════════════╗
║   MUESTREO COMPLETADO                   ║
╠══════════════════════════════════════════╣
║  Poblacion total    : {N_total:>6} tokens  ║
║  Muestra estadistica: {n_tokens:>6} tokens  ║
║  Tokens descargados : {stats['tokens_ok']:>6} tokens  ║
║  Tokens fallidos    : {stats['tokens_fail']:>6} tokens  ║
║  Total velas        : {stats['total_velas']:>9,}    ║
╠══════════════════════════════════════════╣
║  ESTRATOS:                              ║
║    Bull     : {stats['strata_counts']['bull']:>6} muestras         ║
║    Bear     : {stats['strata_counts']['bear']:>6} muestras         ║
║    Volatile : {stats['strata_counts']['volatile']:>6} muestras         ║
║    Flat     : {stats['strata_counts']['flat']:>6} muestras         ║
╠══════════════════════════════════════════╣
║  Correlacion entre tokens: {avg_corr_final:.3f}        ║
║  Archivos parquet  : {saved_files:>6}               ║
║  Guardado en: training/data/samples/    ║
╚══════════════════════════════════════════╝
""")

    return dataset


# ══════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    from data.binance_connector import connect
    exchange = connect()
    run_sampler(exchange)
