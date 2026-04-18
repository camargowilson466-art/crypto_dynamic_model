"""
pipeline_b_optimizer.py — Optimizacion de parametros Pipeline B por sector
===========================================================================
Grid search sobre los parametros clave del sistema Pipeline B usando datos
historicos de Binance. Encuentra los valores optimos globales y por sector,
luego parchea risk_engine.py con los resultados.

Parametros optimizados:
  - min_var1h   : umbral de momentum en la ultima hora [0.3, 0.5, 0.8, 1.0, 1.5]
  - min_score   : actividad relativa minima           [20, 25, 30, 35, 40]
  - max_var24h  : pump maximo permitido en el dia     [5, 8, 10, 12]
  - max_hold    : horas maximas en posicion           [6, 8, 10, 12]

Metrica de optimizacion:
  score_opt = expectancy * profit_factor * log10(N + 1)
  (equilibra rentabilidad, consistencia y significancia estadistica)

Uso:
    python training/pipeline_b_optimizer.py [--days 90] [--dry-run]

  --dry-run : muestra resultados pero no modifica risk_engine.py
"""

import argparse
import os
import pickle
import re
import sys
import time
import statistics
from collections import defaultdict
from itertools import product
from typing import Dict, List, Optional, Tuple
import math

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

# ── Paths ─────────────────────────────────────────────────────────────────────
_CACHE_DIR  = os.path.join(_HERE, "data", "pipeline_b_cache")
_CACHE_FILE = os.path.join(_CACHE_DIR, "candles_90d.pkl")
_ENGINE_PATH = os.path.join(_ROOT, "trading", "risk_engine.py")

# ── Grid de busqueda ──────────────────────────────────────────────────────────
GRID = {
    "min_var1h" : [0.3, 0.5, 0.8, 1.0, 1.5],
    "min_score" : [20, 25, 30, 35, 40],
    "max_var24h": [5.0, 8.0, 10.0, 12.0],
    "max_hold"  : [6, 8, 10, 12],
}

# Constantes fijas del trade (SL/TP no se optimizan — ya validados)
PB_SL_MULT  = 2.0
PB_TP1_MULT = 2.0
PB_TP2_MULT = 4.0
PB_TP3_MULT = 6.0
PB_TP1_PCT  = 0.40
PB_TP2_PCT  = 0.35
PB_TP3_PCT  = 0.25
ROUND_TRIP_FEE = 0.00140  # FIX fees reales 2026-04-04 (taker 0.04%×2 + slippage 0.03%×2)
ATR_PERIOD  = 14
MAX_ACT_AGE_H   = 4.0
MIN_SECTOR_LEVEL = 0.65
MAX_TOKENS_PER_ACT = 3

# Sector detector thresholds (calibrados)
VOL_ANOMALY_MULT       = 3.5
VOL_ANOMALY_MIN_TOKENS = 2
COHERENCE_MULT         = 1.5
COHERENCE_MIN_TOKENS   = 3
LEADER_VAR1H_MIN       = 4.0
LEADER_SCORE_MIN       = 25.0
MONITORED_SECTORS      = {"AI", "DEFI", "GAMING", "DEPIN", "RWA", "L1", "L2"}

# Criterios minimos por combinacion (para ser considerada valida)
MIN_N           = 15
MIN_WIN_RATE    = 0.44
MIN_EXPECTANCY  = 0.20
MIN_PF          = 1.10

# Criterios minimos para activar un sector en produccion
SECTOR_MIN_N    = 10
SECTOR_MIN_EXP  = 0.15


# ── Descarga y cache de candles ───────────────────────────────────────────────

def _timeframe_to_ms(tf: str) -> int:
    units = {"m": 60_000, "h": 3_600_000, "d": 86_400_000}
    for s, m in units.items():
        if tf.endswith(s):
            return int(tf[:-1]) * m
    return 3_600_000


def fetch_or_load_candles(days: int = 90) -> Dict[str, List[List]]:
    """Carga candles desde cache o descarga de Binance si no existe."""
    os.makedirs(_CACHE_DIR, exist_ok=True)
    cache_file = os.path.join(_CACHE_DIR, f"candles_{days}d.pkl")

    if os.path.exists(cache_file):
        age_h = (time.time() - os.path.getmtime(cache_file)) / 3600
        if age_h < 6:
            print(f"  Cargando candles desde cache ({age_h:.1f}h de antiguedad)...")
            with open(cache_file, "rb") as f:
                return pickle.load(f)
        else:
            print(f"  Cache de {age_h:.1f}h — re-descargando...")

    try:
        import ccxt
    except ImportError:
        print("ERROR: pip install ccxt")
        sys.exit(1)

    exchange = ccxt.binance({
        "enableRateLimit": True,
        "options": {"defaultType": "future"},
    })

    from data.sector_map_loader import get_pipeline_members, get_sector_members
    all_b = set(get_pipeline_members("B"))
    all_needed = sorted({
        m for sec in MONITORED_SECTORS
        for m in get_sector_members(sec)
        if m in all_b
    })

    try:
        markets = exchange.load_markets()
    except Exception:
        markets = {}

    sym_map = {}
    for base in all_needed:
        for cand in [f"{base}/USDT:USDT", f"{base}/USDT"]:
            if cand in markets:
                sym_map[base] = cand
                break

    candles_by_base: Dict[str, List[List]] = {}
    ms_pc = _timeframe_to_ms("1h")

    print(f"  Descargando {len(sym_map)} tokens...")
    for i, (base, sym) in enumerate(sym_map.items(), 1):
        since   = exchange.milliseconds() - days * 24 * 3600 * 1000
        all_c: List = []
        retries = 0
        while True:
            try:
                batch = exchange.fetch_ohlcv(sym, timeframe="1h",
                                              since=since, limit=1000)
            except Exception:
                retries += 1
                if retries > 3:
                    break
                time.sleep(2 ** retries)
                continue
            if not batch:
                break
            all_c.extend(batch)
            last = batch[-1][0]
            if len(batch) < 1000 or last >= exchange.milliseconds() - ms_pc:
                break
            since = last + ms_pc
            retries = 0
            time.sleep(0.25)

        if all_c:
            seen = {}
            for c in all_c:
                seen[c[0]] = c
            candles_by_base[base] = sorted(seen.values(), key=lambda x: x[0])
            if i % 20 == 0:
                print(f"    [{i}/{len(sym_map)}] {base}: {len(candles_by_base[base])} candles")

    print(f"  Descargados: {len(candles_by_base)} tokens")
    with open(cache_file, "wb") as f:
        pickle.dump(candles_by_base, f)
    print(f"  Cache guardado en {cache_file}")
    return candles_by_base


# ── ATR ───────────────────────────────────────────────────────────────────────

def compute_atr(cmap: Dict[int, List], ts: int) -> float:
    trs = []
    prev_c = None
    for i in range(ATR_PERIOD, -1, -1):
        c = cmap.get(ts - i * 3_600_000)
        if c is None:
            prev_c = None
            continue
        h, l, cl = c[2], c[3], c[4]
        tr = max(h - l, abs(h - prev_c[4]), abs(l - prev_c[4])) if prev_c else h - l
        trs.append(tr)
        prev_c = c
    if not trs or not cmap.get(ts) or cmap[ts][4] == 0:
        return 0.02
    return sum(trs[-ATR_PERIOD:]) / min(len(trs), ATR_PERIOD) / cmap[ts][4]


# ── Simulacion de trade ───────────────────────────────────────────────────────

def simulate_trade(cmap: Dict[int, List], ts: int, max_hold: int) -> Tuple[str, float]:
    c0 = cmap.get(ts)
    if not c0 or c0[4] == 0:
        return "NODATA", 0.0
    entry    = c0[4]
    atr      = entry * compute_atr(cmap, ts)
    sl       = entry - PB_SL_MULT * atr
    tp1      = entry + PB_TP1_MULT * atr
    tp2      = entry + PB_TP2_MULT * atr
    tp3      = entry + PB_TP3_MULT * atr
    remaining = 1.0
    realized  = 0.0
    tp1_hit = tp2_hit = False
    result = "MAXHOLD"

    for h in range(1, max_hold + 1):
        c = cmap.get(ts + h * 3_600_000)
        if not c:
            continue
        hi, lo = c[2], c[3]
        sl_hit = lo <= sl
        if not tp1_hit and hi >= tp1:
            realized += (tp1 - entry) / entry * PB_TP1_PCT
            remaining -= PB_TP1_PCT
            tp1_hit = True
        if tp1_hit and not tp2_hit and hi >= tp2:
            realized += (tp2 - entry) / entry * PB_TP2_PCT
            remaining -= PB_TP2_PCT
            tp2_hit = True
        if tp1_hit and tp2_hit and hi >= tp3:
            realized += (tp3 - entry) / entry * PB_TP3_PCT
            remaining = 0.0
            result = "TP3"
            break
        if sl_hit and remaining > 0:
            realized += (sl - entry) / entry * remaining
            remaining = 0.0
            result = "SL"
            break

    if remaining > 0:
        c_ex = cmap.get(ts + max_hold * 3_600_000)
        ep   = c_ex[4] if c_ex else entry
        realized += (ep - entry) / entry * remaining
        result = "TP2" if tp2_hit else ("TP1" if tp1_hit else "MAXHOLD")

    return result, realized * 100 - ROUND_TRIP_FEE * 100


# ── Triggers sectoriales ──────────────────────────────────────────────────────

def _trig_vol_anomaly(tokens: set, rows: List[dict]) -> Optional[dict]:
    anom = [r["_base"] for r in rows
            if r["_base"] in tokens and
            (r["score"] / 20.0) * (1 + abs(r["var_1h"]) / 5.0) >= VOL_ANOMALY_MULT]
    return {"level": 0.70} if len(anom) >= VOL_ANOMALY_MIN_TOKENS else None


def _trig_coherence(tokens: set, rows: List[dict], hist: dict, sector: str) -> Optional[dict]:
    vars_1h = [r["var_1h"] for r in rows if r["_base"] in tokens]
    if len(vars_1h) < COHERENCE_MIN_TOKENS:
        return None
    std_cur = statistics.stdev(vars_1h) if len(vars_1h) > 1 else 0.0
    key = f"{sector}_std"
    lst = hist.setdefault(key, [])
    lst.append(std_cur)
    if len(lst) > 72:
        hist[key] = lst[-72:]
    if len(lst) < 6:
        return None
    ha = statistics.mean(lst[:-1])
    if ha <= 0:
        return None
    ratio = ha / (std_cur + 0.01)
    mv    = statistics.mean(vars_1h)
    return {"level": 0.60} if ratio >= COHERENCE_MULT and mv >= 0.5 else None


def _trig_leader(tokens: set, rows: List[dict]) -> Optional[dict]:
    sr = [(r["_base"], r) for r in rows if r["_base"] in tokens]
    if not sr:
        return None
    _, lr = max(sr, key=lambda x: x[1]["vol_24h"])
    return {"level": 0.50} if lr["var_1h"] >= LEADER_VAR1H_MIN and lr["score"] >= LEADER_SCORE_MIN else None


def _combine_level(fired: List[dict]) -> float:
    if not fired:
        return 0.0
    return min(1.0, max(f["level"] for f in fired) + 0.10 * (len(fired) - 1))


# ── Construccion de snapshot por timestamp ────────────────────────────────────

def build_row(base: str, cmap: Dict[int, List], ts: int) -> Optional[dict]:
    c = cmap.get(ts)
    if not c or c[4] == 0:
        return None
    close  = c[4]
    cp     = cmap.get(ts - 3_600_000)
    var_1h = (close - cp[4]) / cp[4] * 100 if cp and cp[4] else 0.0
    v24    = sum(cmap[ts - i * 3_600_000][5]
                 for i in range(24) if ts - i * 3_600_000 in cmap)
    v2     = c[5] + (cmap.get(ts - 3_600_000, [0]*6)[5] if ts - 3_600_000 in cmap else 0)
    v2ago  = sum(cmap.get(ts - i * 3_600_000, [0]*6)[5] for i in range(2, 4)
                 if ts - i * 3_600_000 in cmap)
    c24    = cmap.get(ts - 24 * 3_600_000)
    var_24h = (close - c24[4]) / c24[4] * 100 if c24 and c24[4] else 0.0
    score  = (v2 / 2.0) / (v24 / 24.0) * 20.0 if v24 > 0 else 0.0
    vol_dec = v2 < v2ago * 0.8 if v2 > 0 and v2ago > 0 else False
    return {
        "_base": base, "var_1h": var_1h, "var_24h": var_24h,
        "vol_24h": v24, "vol_2h": v2, "vol_decaying": vol_dec, "score": score,
    }


# ── Generacion de eventos de activacion ───────────────────────────────────────

def build_activation_events(
    candles_by_base : Dict[str, List[List]],
    sector_tokens   : Dict[str, set],
) -> List[dict]:
    """
    Detecta todos los eventos de activacion sectorial en el historico.
    Retorna lista de {ts, sector, level, rows} — independiente de los filtros
    de entrada para poder re-usar en el grid search sin re-ejecutar deteccion.
    """
    candle_maps = {b: {c[0]: c for c in clist} for b, clist in candles_by_base.items()}

    from collections import Counter
    ts_counter: Counter = Counter()
    for cm in candle_maps.values():
        for ts in cm:
            ts_counter[ts] += 1
    common_ts = sorted(ts for ts, n in ts_counter.items() if n >= 3)

    history: dict = {}
    sect_act_ts: Dict[str, int] = {}
    events = []

    for ts in common_ts:
        rows = [r for b, cm in candle_maps.items()
                if (r := build_row(b, cm, ts)) is not None]
        if not rows:
            continue

        for sector, tokens in sector_tokens.items():
            fired = []
            t1 = _trig_vol_anomaly(tokens, rows)
            t2 = _trig_coherence(tokens, rows, history, sector)
            t3 = _trig_leader(tokens, rows)
            for t in [t1, t2, t3]:
                if t:
                    fired.append(t)
            if not fired:
                continue
            level = _combine_level(fired)
            if level < MIN_SECTOR_LEVEL:
                continue
            # Solo nueva activacion
            prev = sect_act_ts.get(sector, 0)
            if prev and (ts - prev) / 3_600_000 < MAX_ACT_AGE_H:
                continue
            sect_act_ts[sector] = ts
            # Snapshot de tokens del sector en este timestamp
            sect_rows = [r for r in rows if r["_base"] in tokens]
            events.append({
                "ts"    : ts,
                "sector": sector,
                "level" : level,
                "rows"  : sect_rows,
            })

    return events, candle_maps


# ── Simulacion con parametros dados ───────────────────────────────────────────

def simulate_params(
    events      : List[dict],
    candle_maps : Dict[str, Dict[int, List]],
    min_var1h   : float,
    min_score   : float,
    max_var24h  : float,
    max_hold    : int,
) -> Dict[str, list]:
    """Simula todos los trades con los parametros dados. Retorna pnl por sector."""
    pnl_by_sector: Dict[str, list] = defaultdict(list)

    for ev in events:
        eligible = [
            r for r in ev["rows"]
            if r["var_1h"]   >= min_var1h
            and r["score"]   >= min_score
            and r["var_24h"] <= max_var24h
            and not r["vol_decaying"]
            and r["var_24h"] >= -8.0
        ]
        if not eligible:
            continue
        eligible.sort(key=lambda r: r["score"], reverse=True)
        for row in eligible[:MAX_TOKENS_PER_ACT]:
            base = row["_base"]
            cmap = candle_maps.get(base, {})
            result, pnl = simulate_trade(cmap, ev["ts"], max_hold)
            if result != "NODATA":
                pnl_by_sector[ev["sector"]].append(pnl)

    return pnl_by_sector


def score_metric(pnls: List[float]) -> Tuple[float, float, float, float, float]:
    """Calcula (opt_score, wr, exp, pf, n) para una lista de P&L."""
    n = len(pnls)
    if n < MIN_N:
        return -999.0, 0.0, -999.0, 0.0, n
    wins   = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    wr  = len(wins) / n
    avg_w = sum(wins)  / len(wins)  if wins   else 0.0
    avg_l = sum(losses)/ len(losses) if losses else 0.0
    exp = wr * avg_w + (1 - wr) * avg_l
    pf  = (sum(wins) / abs(sum(losses))
           if losses and sum(losses) != 0 else 999.0)
    # Metrica de optimizacion: equilibra rentabilidad, consistencia y N
    opt = exp * pf * math.log10(n + 1)
    return opt, wr, exp, pf, n


# ── Parche de risk_engine.py ──────────────────────────────────────────────────

def patch_risk_engine(
    params       : dict,
    active_sectors : List[str],
    dry_run      : bool,
) -> None:
    """
    Actualiza las constantes PIPELINE_B_* y PIPELINE_B_DISABLED_SECTORS
    en risk_engine.py con los valores optimos encontrados.
    """
    if not os.path.exists(_ENGINE_PATH):
        print(f"  ERROR: no encontrado {_ENGINE_PATH}")
        return

    with open(_ENGINE_PATH, encoding="utf-8") as f:
        src = f.read()

    replacements = {
        r"^(PIPELINE_B_MAX_VAR24H\s*=\s*)[\d.]+":
            f"PIPELINE_B_MAX_VAR24H      = {params['max_var24h']}",
        r"^(PIPELINE_B_MIN_VAR1H\s*=\s*)[\d.]+":
            f"PIPELINE_B_MIN_VAR1H       = {params['min_var1h']}",
        r"^(PIPELINE_B_MIN_SCORE\s*=\s*)[\d.]+":
            f"PIPELINE_B_MIN_SCORE       = {params['min_score']}",
    }

    new_src = src
    for pattern, replacement in replacements.items():
        new_src = re.sub(pattern, replacement, new_src, flags=re.MULTILINE)

    # PIPELINE_B_DISABLED_SECTORS — sectores con expectancy insuficiente
    disabled = sorted(set(MONITORED_SECTORS) - set(active_sectors))
    disabled_str = "{" + ", ".join(f'"{s}"' for s in disabled) + "}"

    # Insertar o actualizar la constante PIPELINE_B_DISABLED_SECTORS
    pattern_disabled = r"^PIPELINE_B_DISABLED_SECTORS.*$"
    new_line = (
        f'PIPELINE_B_DISABLED_SECTORS = frozenset({disabled_str})  '
        f'# sectores desactivados por backtest insuficiente'
    )
    if re.search(pattern_disabled, new_src, re.MULTILINE):
        new_src = re.sub(pattern_disabled, new_line, new_src, flags=re.MULTILINE)
    else:
        # Insertar justo despues del bloque de constantes Pipeline B
        new_src = new_src.replace(
            "PIPELINE_B_MIN_JENS",
            new_line + "\n" + "PIPELINE_B_MIN_JENS",
            1,
        )

    if dry_run:
        print("  [DRY-RUN] Cambios que se aplicarian a risk_engine.py:")
        for pattern, repl in replacements.items():
            print(f"    {repl.strip()}")
        print(f"    {new_line.strip()}")
        return

    with open(_ENGINE_PATH, "w", encoding="utf-8") as f:
        f.write(new_src)
    print("  risk_engine.py actualizado con parametros optimizados.")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days",    type=int, default=90)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    # ── 1. Cargar tokens ──────────────────────────────────────────
    print("\n[1/5] Cargando sector_map.json...")
    from data.sector_map_loader import get_pipeline_members, get_sector_members
    all_b = set(get_pipeline_members("B"))
    sector_tokens = {
        sec: {m for m in get_sector_members(sec) if m in all_b}
        for sec in MONITORED_SECTORS
    }
    sector_tokens = {s: t for s, t in sector_tokens.items() if len(t) >= 2}
    print(f"  Sectores activos: {sorted(sector_tokens.keys())}")

    # ── 2. Cargar/descargar candles ───────────────────────────────
    print(f"\n[2/5] Cargando datos historicos ({args.days} dias)...")
    candles_by_base = fetch_or_load_candles(args.days)
    # Filtrar solo tokens en sectores monitoreados
    all_needed = {b for t in sector_tokens.values() for b in t}
    candles_by_base = {b: c for b, c in candles_by_base.items() if b in all_needed}
    print(f"  Tokens disponibles: {len(candles_by_base)}")

    # ── 3. Pre-computar activaciones ─────────────────────────────
    print("\n[3/5] Pre-computando activaciones sectoriales...")
    events, candle_maps = build_activation_events(candles_by_base, sector_tokens)
    print(f"  Activaciones detectadas: {len(events)}")
    by_sector = defaultdict(int)
    for ev in events:
        by_sector[ev["sector"]] += 1
    for sec, n in sorted(by_sector.items()):
        print(f"    {sec}: {n} activaciones")

    # ── 4. Grid search ────────────────────────────────────────────
    keys   = list(GRID.keys())
    values = list(GRID.values())
    combos = list(product(*values))
    total  = len(combos)
    print(f"\n[4/5] Grid search: {total} combinaciones...")

    best_global = {"score": -999.0, "params": None, "wr": 0, "exp": 0, "pf": 0, "n": 0}
    best_by_sector: Dict[str, dict] = {
        sec: {"score": -999.0, "params": None, "wr": 0, "exp": 0, "pf": 0, "n": 0}
        for sec in sector_tokens
    }

    for i, combo in enumerate(combos):
        p = dict(zip(keys, combo))

        pnl_by_sector = simulate_params(
            events, candle_maps,
            min_var1h=p["min_var1h"],
            min_score=p["min_score"],
            max_var24h=p["max_var24h"],
            max_hold=p["max_hold"],
        )

        # Score global (todos los sectores juntos)
        all_pnls = [pnl for pnls in pnl_by_sector.values() for pnl in pnls]
        g_score, g_wr, g_exp, g_pf, g_n = score_metric(all_pnls)
        if (g_score > best_global["score"]
                and g_wr >= MIN_WIN_RATE
                and g_exp >= MIN_EXPECTANCY
                and g_pf >= MIN_PF):
            best_global = {"score": g_score, "params": p,
                           "wr": g_wr, "exp": g_exp, "pf": g_pf, "n": g_n}

        # Score por sector
        for sec, pnls in pnl_by_sector.items():
            s_score, s_wr, s_exp, s_pf, s_n = score_metric(pnls)
            if s_score > best_by_sector[sec]["score"]:
                best_by_sector[sec] = {"score": s_score, "params": p,
                                       "wr": s_wr, "exp": s_exp, "pf": s_pf, "n": s_n}

        if (i + 1) % 40 == 0:
            print(f"  {i+1}/{total}  mejor_global: exp={best_global['exp']:+.3f}% "
                  f"pf={best_global['pf']:.2f} n={best_global['n']}", flush=True)

    # ── 5. Resultados ─────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("  RESULTADOS DE OPTIMIZACION")
    print("=" * 72)

    if best_global["params"]:
        p = best_global["params"]
        print(f"\n  OPTIMO GLOBAL:")
        print(f"    min_var1h  = {p['min_var1h']}")
        print(f"    min_score  = {p['min_score']}")
        print(f"    max_var24h = {p['max_var24h']}")
        print(f"    max_hold   = {p['max_hold']}h")
        print(f"    WR={best_global['wr']*100:.1f}%  "
              f"Exp={best_global['exp']:+.3f}%  "
              f"PF={best_global['pf']:.2f}x  "
              f"N={best_global['n']}")
    else:
        print("\n  No se encontro combinacion global valida.")
        print("  Usando parametros actuales como fallback.")
        best_global["params"] = {
            "min_var1h": 0.5, "min_score": 30.0,
            "max_var24h": 8.0, "max_hold": 8,
        }

    print(f"\n  POR SECTOR (optimo individual):")
    print(f"  {'Sector':<10} {'Estado':<10} {'WR':>7} {'Exp':>8} {'PF':>6} {'N':>5}  "
          f"{'var1h':>6} {'score':>6} {'v24h':>5} {'hold':>5}")
    print("  " + "-" * 72)

    active_sectors = []
    for sec in sorted(best_by_sector.keys()):
        bs = best_by_sector[sec]
        if bs["params"] is None or bs["n"] < SECTOR_MIN_N or bs["exp"] < SECTOR_MIN_EXP:
            status = "INACTIVO"
        else:
            status = "ACTIVO"
            active_sectors.append(sec)
        p = bs["params"] or {}
        print(f"  {sec:<10} {status:<10} "
              f"{bs['wr']*100:>6.1f}%  {bs['exp']:>+7.3f}%  "
              f"{bs['pf']:>5.2f}x  {bs['n']:>4}  "
              f"  {p.get('min_var1h','?'):>5}  {p.get('min_score','?'):>5}  "
              f"{p.get('max_var24h','?'):>4}  {p.get('max_hold','?'):>4}h")

    print(f"\n  Sectores ACTIVOS   : {sorted(active_sectors)}")
    print(f"  Sectores INACTIVOS : {sorted(set(MONITORED_SECTORS) - set(active_sectors))}")

    # Verificar que hay al menos un sector activo
    if not active_sectors:
        print("\n  WARN: ningun sector paso los criterios minimos.")
        print("  Pipeline B permanece con parametros actuales.")
        return

    # ── Aplicar cambios ───────────────────────────────────────────
    print("\n" + "=" * 72)
    print("  APLICANDO CAMBIOS A risk_engine.py")
    print("-" * 72)
    patch_risk_engine(
        params=best_global["params"],
        active_sectors=active_sectors,
        dry_run=args.dry_run,
    )

    # Verificar que PIPELINE_B_DISABLED_SECTORS se usa en el check 10c
    with open(_ENGINE_PATH, encoding="utf-8") as f:
        engine_src = f.read()

    if "PIPELINE_B_DISABLED_SECTORS" not in engine_src or \
       "_sector in PIPELINE_B_DISABLED_SECTORS" not in engine_src:
        print("\n  NOTA: Agrega este check al inicio del bloque Pipeline B en risk_engine.py:")
        print("    if _sector.upper() in PIPELINE_B_DISABLED_SECTORS:")
        print("        return self._reject(f'Pipeline B [{_sector}]: sector desactivado por backtest')")
        _needs_disable_check = True
    else:
        _needs_disable_check = False

    if not args.dry_run and _needs_disable_check:
        _inject_disable_check(engine_src)

    print()


def _inject_disable_check(engine_src: str) -> None:
    """Inyecta el check de sector desactivado en el bloque Pipeline B."""
    old = (
        '        if is_pipeline_b:\n'
        '            _sector_activation = _get_sect_act(_sector)\n'
        '            if _sector_activation is None or not _is_sect_active(_sector, min_level=0.65):'
    )
    new = (
        '        if is_pipeline_b:\n'
        '            # Sector desactivado por backtest (expectancy insuficiente)\n'
        '            if _sector.upper() in PIPELINE_B_DISABLED_SECTORS:\n'
        '                return self._reject(\n'
        '                    f"Pipeline B [{_sector}]: sector desactivado — "\n'
        '                    f"expectancy insuficiente en backtest historico"\n'
        '                )\n'
        '            _sector_activation = _get_sect_act(_sector)\n'
        '            if _sector_activation is None or not _is_sect_active(_sector, min_level=0.65):'
    )
    new_src = engine_src.replace(old, new, 1)
    if new_src != engine_src:
        with open(_ENGINE_PATH, "w", encoding="utf-8") as f:
            f.write(new_src)
        print("  Check de sector desactivado inyectado en risk_engine.py.")


if __name__ == "__main__":
    main()
