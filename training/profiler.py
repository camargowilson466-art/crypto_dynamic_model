"""
training/profiler.py — Clasificador de personalidad de tokens
Importa del bot principal sin duplicar código.

Perfiles:
  PARABÓLICA_GENUINA  — tendencias sostenidas con curvatura positiva alta
  SPIKE_RÁPIDO        — pumps breves de alta volatilidad, reversión rápida
  SHORT_SQUEEZE       — squeeze + expansión con volumen explosivo
  PUMP_AND_DUMP       — pump artificial seguido de dump veloz
  TRENDING_TÉCNICO    — tendencia sostenida, bajo ruido, volumen estable
  CHOPPY              — sin dirección clara, volatilidad baja-media

Uso:
  python training/profiler.py --symbol VANRY
  python training/profiler.py --symbol MBOX --symbol BTC
  python training/profiler.py --show
  python training/profiler.py --all
"""

import os
import sys
import json
import glob
import argparse
import gzip
import csv
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

# ── path setup ────────────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)                         # .../crypto_dynamic_model/ (outer)
BOT_DIR = os.path.join(_ROOT, "crypto_dynamic_model")  # .../crypto_dynamic_model/crypto_dynamic_model/
if BOT_DIR not in sys.path:
    sys.path.insert(0, BOT_DIR)

# ── imports del bot principal ─────────────────────────────────────────────────
from analysis.parabola_detector import detect_parabola
from analysis.jens_score import calculate_jens_score
from scanner.momentum_scanner import get_momentum_direction

# ── constantes ────────────────────────────────────────────────────────────────
PROFILER_CANDLES = 720          # candles en disco (30 días × 48 velas 15m)
MIN_CANDLES_FOR_PROFILE = 200   # mínimo para clasificar

DATA_DIR = os.path.join(_HERE, "data")
PROFILES_FILE = os.path.join(DATA_DIR, "symbol_profiles.json")
BOT_DATA_DIR = os.path.join(BOT_DIR, "data", "history")

# ── definición de perfiles ────────────────────────────────────────────────────
PROFILE_PARAMS = {
    "PARABÓLICA_GENUINA": {
        "sl_mult":   1.8,
        "tp1_mult":  1.5,
        "tp2_mult":  2.5,
        "tp3_mult":  4.0,
        "min_jens":  45,
        "description": "Tendencias sostenidas con curvatura positiva alta",
    },
    "SPIKE_RÁPIDO": {
        "sl_mult":   1.2,
        "tp1_mult":  0.8,
        "tp2_mult":  1.4,
        "tp3_mult":  2.0,
        "min_jens":  35,
        "description": "Pumps breves de alta volatilidad, reversión rápida",
    },
    "SHORT_SQUEEZE": {
        "sl_mult":   1.5,
        "tp1_mult":  1.2,
        "tp2_mult":  2.0,
        "tp3_mult":  3.5,
        "min_jens":  40,
        "description": "Squeeze + expansión con volumen explosivo",
    },
    "PUMP_AND_DUMP": {
        "sl_mult":   1.0,
        "tp1_mult":  0.6,
        "tp2_mult":  1.0,
        "tp3_mult":  1.5,
        "min_jens":  50,
        "description": "Pump artificial seguido de dump veloz — alta precaución",
    },
    "TRENDING_TÉCNICO": {
        "sl_mult":   2.0,
        "tp1_mult":  1.8,
        "tp2_mult":  3.0,
        "tp3_mult":  5.0,
        "min_jens":  42,
        "description": "Tendencia sostenida, bajo ruido, volumen estable",
    },
    "CHOPPY": {
        "sl_mult":   1.3,
        "tp1_mult":  1.0,
        "tp2_mult":  1.6,
        "tp3_mult":  2.2,
        "min_jens":  48,
        "description": "Sin dirección clara, volatilidad baja-media — filtrar más",
    },
}

DEFAULT_PROFILE = "TRENDING_TÉCNICO"

# ── helpers de disco ──────────────────────────────────────────────────────────

def _find_data_file(symbol: str) -> Optional[str]:
    """Busca el archivo .csv.gz de un símbolo en el directorio de datos del bot."""
    clean = symbol.upper().split("/")[0].split(":")[0].strip()
    pattern = os.path.join(BOT_DATA_DIR, f"{clean}_USDT_*v_15m.csv.gz")
    matches = glob.glob(pattern)
    return matches[0] if matches else None


def _load_candles(filepath: str) -> list[dict]:
    """Carga candles desde un .csv.gz. Retorna lista de dicts."""
    candles = []
    with gzip.open(filepath, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            candles.append({
                "timestamp": int(row["timestamp"]),
                "open":   float(row["open"]),
                "high":   float(row["high"]),
                "low":    float(row["low"]),
                "close":  float(row["close"]),
                "volume": float(row["volume"]),
            })
    return candles


def _candles_to_df(candles: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(candles).set_index("timestamp")


def _atr14(df: pd.DataFrame) -> float:
    """ATR de 14 períodos."""
    h = df["high"].values.astype(float)
    l = df["low"].values.astype(float)
    c = df["close"].values.astype(float)
    tr_list = []
    for i in range(1, len(c)):
        tr_list.append(max(h[i] - l[i], abs(h[i] - c[i-1]), abs(l[i] - c[i-1])))
    if not tr_list:
        return 0.0
    period = min(14, len(tr_list))
    return float(np.mean(tr_list[-period:]))


def _load_manifest() -> dict:
    manifest_path = os.path.join(BOT_DATA_DIR, "manifest.json")  # data/history/manifest.json
    if not os.path.exists(manifest_path):
        return {}
    with open(manifest_path, encoding="utf-8") as f:
        return json.load(f)


def _load_profiles() -> dict:
    if not os.path.exists(PROFILES_FILE):
        return {}
    with open(PROFILES_FILE, encoding="utf-8") as f:
        return json.load(f)


def _save_profiles(profiles: dict) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(PROFILES_FILE, "w", encoding="utf-8") as f:
        json.dump(profiles, f, ensure_ascii=False, indent=2)

# ── estadísticas sobre candles ────────────────────────────────────────────────

def _compute_stats(candles: list[dict]) -> dict:
    """
    Calcula métricas de personalidad a partir de candles crudos.

    Métricas:
      - curvature        : coeficiente cuadrático detect_parabola (>0.15=parab_up)
      - jens_score       : calculate_jens_score['score'] (0-100)
      - mom_direction    : get_momentum_direction()[0] (ACELERANDO/SUBIENDO/etc)
      - avg_return       : retorno medio por vela (%)
      - std_return       : desviación estándar de retornos (%)
      - max_drawdown     : máxima caída desde el peak (%)
      - vol_spike_ratio  : vol_max / vol_median
      - pump_events      : nº de velas con retorno > 3%
      - dump_events      : nº de velas con retorno < -3%
      - pump_dump_pairs  : pump seguido de dump en ≤3 velas
      - trend_strength   : |mean_return| / std_return  (Sharpe-like)
    """
    closes  = np.array([c["close"]  for c in candles], dtype=float)
    volumes = np.array([c["volume"] for c in candles], dtype=float)

    # Retornos por vela
    returns = []
    for i in range(1, len(closes)):
        if closes[i - 1] > 0:
            returns.append(float((closes[i] - closes[i - 1]) / closes[i - 1] * 100))

    n = len(returns)
    avg_ret = float(np.mean(returns)) if n else 0.0
    std_ret = float(np.std(returns))  if n else 0.0

    # Drawdown
    peak = float(closes[0])
    max_dd = 0.0
    for c in closes:
        if c > peak:
            peak = c
        dd = (peak - c) / peak * 100 if peak > 0 else 0.0
        if dd > max_dd:
            max_dd = dd

    # Volumen spike
    vol_median = float(np.median(volumes)) if len(volumes) else 1.0
    vol_max    = float(np.max(volumes))    if len(volumes) else 0.0
    vol_spike  = vol_max / vol_median if vol_median > 0 else 1.0

    # Pump/dump events
    pump_events = sum(1 for r in returns if r >  3.0)
    dump_events = sum(1 for r in returns if r < -3.0)

    # Pump-and-dump pairs (pump seguido de dump en ≤3 velas)
    pd_pairs = 0
    for i, r in enumerate(returns):
        if r > 3.0:
            window = returns[i + 1: i + 4]
            if any(w < -3.0 for w in window):
                pd_pairs += 1

    # Trend strength (Sharpe-like)
    trend_strength = abs(avg_ret) / std_ret if std_ret > 0 else 0.0

    # ── scores del bot principal ──────────────────────────────────────────────

    # detect_parabola: curvatura cuadrática (>0.15 = parabólica alcista)
    curvature: float = detect_parabola(closes, window=30)

    # calculate_jens_score: necesita DataFrame + ATR
    df = _candles_to_df(candles)
    atr = _atr14(df)
    try:
        jens_result = calculate_jens_score(df, atr)
        jens_score = float(jens_result["score"])
    except Exception:
        jens_score = 0.0

    # get_momentum_direction: retorna (direction, acceleration, symbol)
    try:
        mom_direction, mom_accel, _ = get_momentum_direction(closes)
    except Exception:
        mom_direction = "NEUTRAL"
        mom_accel = 0.0

    return {
        "curvature":      round(curvature, 4),
        "jens_score":     round(jens_score, 2),
        "mom_direction":  mom_direction,
        "mom_accel":      round(float(mom_accel), 4),
        "avg_return":     round(avg_ret, 4),
        "std_return":     round(std_ret, 4),
        "max_drawdown":   round(max_dd, 2),
        "vol_spike_ratio":round(vol_spike, 2),
        "pump_events":    pump_events,
        "dump_events":    dump_events,
        "pump_dump_pairs":pd_pairs,
        "trend_strength": round(trend_strength, 3),
        "atr":            round(atr, 8),
        "candles_used":   len(candles),
    }


# ── clasificador ──────────────────────────────────────────────────────────────

def classify_token(stats: dict) -> str:
    """
    Reglas de clasificación basadas en las métricas calculadas.
    Devuelve el nombre del perfil.
    """
    curv    = stats["curvature"]       # >0.15 = parab_up, <-0.15 = parab_down
    j       = stats["jens_score"]
    std     = stats["std_return"]
    ts      = stats["trend_strength"]
    vs      = stats["vol_spike_ratio"]
    pd_pairs= stats["pump_dump_pairs"]
    pump    = stats["pump_events"]
    dd      = stats["max_drawdown"]
    mom     = stats["mom_direction"]

    # PUMP_AND_DUMP: muchos pares pump+dump, volumen spike extremo
    if pd_pairs >= 3 and vs >= 8.0:
        return "PUMP_AND_DUMP"

    # SPIKE_RÁPIDO: alta volatilidad, curvatura baja-media, muchos pumps individuales
    if std > 2.5 and curv < 0.15 and pump >= 5 and ts < 0.15:
        return "SPIKE_RÁPIDO"

    # SHORT_SQUEEZE: vol spike alto, pocos pd_pairs, curvatura positiva
    if vs >= 6.0 and pd_pairs <= 1 and curv >= 0.10:
        return "SHORT_SQUEEZE"

    # PARABÓLICA_GENUINA: curvatura alta, jens alto, tendencia fuerte
    if curv >= 0.15 and j >= 50 and ts >= 0.2:
        return "PARABÓLICA_GENUINA"

    # TRENDING_TÉCNICO: trend strength alto, baja volatilidad, bajo drawdown
    if ts >= 0.18 and std < 2.0 and dd < 25.0:
        return "TRENDING_TÉCNICO"

    # CHOPPY: resto
    return "CHOPPY"


# ── función principal de clasificación ───────────────────────────────────────

def profile_symbol(symbol: str, verbose: bool = True) -> Optional[dict]:
    """
    Clasifica un símbolo y guarda el resultado en symbol_profiles.json.
    Retorna el dict de resultado o None si no hay datos.
    """
    filepath = _find_data_file(symbol)
    if not filepath:
        if verbose:
            print(f"[WARN] No se encontraron datos para {symbol}")
            print(f"       Buscado en: {BOT_DATA_DIR}")
        return None

    candles = _load_candles(filepath)
    if len(candles) < MIN_CANDLES_FOR_PROFILE:
        if verbose:
            print(f"[WARN] {symbol}: solo {len(candles)} candles (mínimo {MIN_CANDLES_FOR_PROFILE})")
        return None

    stats   = _compute_stats(candles)
    profile = classify_token(stats)
    params  = PROFILE_PARAMS[profile]

    result = {
        "symbol":     symbol.upper(),
        "profile":    profile,
        "stats":      stats,
        "params":     params,
        "classified": datetime.now(timezone.utc).isoformat(),
    }

    # Guardar
    profiles = _load_profiles()
    clean = symbol.upper().replace("USDT", "").replace("/", "").strip()
    profiles[clean] = result
    _save_profiles(profiles)

    if verbose:
        _print_profile(result)

    return result


def _print_profile(result: dict) -> None:
    s = result["stats"]
    p = result["params"]
    symbol  = result["symbol"]
    profile = result["profile"]

    print(f"\n{'='*60}")
    print(f"  {symbol}  ->  {profile}")
    print(f"  {p['description']}")
    print(f"{'='*60}")
    print(f"  Curvatura     : {s['curvature']:+.4f}  (>0.15=parab, <-0.15=colapso)")
    print(f"  Jenkins score : {s['jens_score']:.1f}")
    print(f"  Mom direction : {s['mom_direction']}  (accel={s['mom_accel']:+.4f})")
    print(f"  Avg return/c  : {s['avg_return']:+.4f}%")
    print(f"  Std return    : {s['std_return']:.4f}%")
    print(f"  Max drawdown  : {s['max_drawdown']:.1f}%")
    print(f"  Vol spike     : {s['vol_spike_ratio']:.1f}x")
    print(f"  Pump events   : {s['pump_events']}")
    print(f"  Dump events   : {s['dump_events']}")
    print(f"  P&D pairs     : {s['pump_dump_pairs']}")
    print(f"  Trend strength: {s['trend_strength']:.3f}")
    print(f"  ATR           : {s['atr']}")
    print(f"  Candles       : {s['candles_used']}")
    print(f"  --------------------------------------------------")
    print(f"  sl_mult       : {p['sl_mult']}")
    print(f"  tp1_mult      : {p['tp1_mult']}")
    print(f"  tp2_mult      : {p['tp2_mult']}")
    print(f"  tp3_mult      : {p['tp3_mult']}")
    print(f"  min_jens      : {p['min_jens']}")
    print(f"{'='*60}\n")


# ── --show / --all ────────────────────────────────────────────────────────────

def show_all_profiles() -> None:
    profiles = _load_profiles()
    if not profiles:
        print("No hay perfiles guardados.")
        print("Ejecuta: python training/profiler.py --symbol SYMBOL")
        return

    from collections import Counter
    counts = Counter(v["profile"] for v in profiles.values())

    print(f"\n{'='*70}")
    print(f"  PERFILES GUARDADOS ({len(profiles)} tokens)")
    print(f"{'='*70}")

    by_profile: dict[str, list] = {}
    for sym, data in sorted(profiles.items()):
        pr = data["profile"]
        by_profile.setdefault(pr, []).append((sym, data))

    for profile, items in sorted(by_profile.items()):
        print(f"\n  [{profile}]  ({len(items)} tokens)")
        print(f"  {PROFILE_PARAMS[profile]['description']}")
        for sym, data in sorted(items):
            s = data["stats"]
            print(f"    {sym:<12}  jens={s['jens_score']:>5.1f}  "
                  f"curv={s['curvature']:+.3f}  "
                  f"vol_spike={s['vol_spike_ratio']:>5.1f}x  "
                  f"P&D_pairs={s['pump_dump_pairs']}")

    print(f"\n{'='*70}")
    print("  Distribucion:")
    for pr, n in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"    {pr:<22}  {n}")
    print(f"{'='*70}\n")


def profile_all_symbols(verbose: bool = False) -> None:
    manifest = _load_manifest()
    symbols_in_manifest = list(manifest.get("symbols", {}).keys())

    if not symbols_in_manifest:
        # Fallback: buscar archivos directamente
        files = glob.glob(os.path.join(BOT_DATA_DIR, "*_USDT_*v_15m.csv.gz"))
        symbols_in_manifest = []
        for f in files:
            base = os.path.basename(f)
            sym = base.split("_USDT_")[0]
            symbols_in_manifest.append(sym)

    print(f"\nClasificando {len(symbols_in_manifest)} tokens...")
    ok = 0
    for sym in sorted(symbols_in_manifest):
        result = profile_symbol(sym, verbose=verbose)
        if result:
            ok += 1
            if not verbose:
                print(f"  {sym:<12} -> {result['profile']}")

    print(f"\nListo: {ok}/{len(symbols_in_manifest)} tokens clasificados")
    print(f"Guardado en: {PROFILES_FILE}")


# ── API pública para risk_engine ──────────────────────────────────────────────

def get_profile(symbol: str) -> str:
    """Retorna el perfil de un símbolo. DEFAULT si no está clasificado."""
    profiles = _load_profiles()
    clean = symbol.upper().replace("USDT", "").replace("/", "").strip()
    entry = profiles.get(clean)
    if entry:
        return entry["profile"]
    return DEFAULT_PROFILE


def get_profile_params(symbol: str) -> dict:
    """Retorna los parámetros del perfil de un símbolo."""
    profile = get_profile(symbol)
    return PROFILE_PARAMS[profile]


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Token personality classifier -- usa datos del bot principal"
    )
    parser.add_argument("--symbol", action="append", metavar="SYM",
                        help="Clasificar un simbolo (puede repetirse)")
    parser.add_argument("--all",  action="store_true",
                        help="Clasificar todos los tokens del manifest")
    parser.add_argument("--show", action="store_true",
                        help="Mostrar todos los perfiles guardados")
    parser.add_argument("--verbose", action="store_true",
                        help="Mostrar detalle al usar --all")
    args = parser.parse_args()

    if args.show:
        show_all_profiles()
        return

    if args.all:
        profile_all_symbols(verbose=args.verbose)
        return

    if args.symbol:
        for sym in args.symbol:
            profile_symbol(sym.upper(), verbose=True)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
