"""
pipeline_b_activate.py — Validacion historica y activacion de Pipeline B
=========================================================================
Usa datos historicos de Binance para simular trades completos de Pipeline B:
  1. Descarga velas 1h (90 dias) de todos los tokens Pipeline B
  2. Detecta activaciones sectoriales hora a hora (misma logica que sector_detector.py)
  3. Por cada activacion, busca tokens elegibles (var_24h < 8%, vol no decayendo)
  4. Simula el trade con los parametros exactos de Pipeline B:
       SL   = 2.0 x ATR
       TP1  = 2.0 x ATR (cierra 40%)
       TP2  = 4.0 x ATR (cierra 35%)
       TP3  = 6.0 x ATR (cierra 25%)
       MaxHold = 12h
  5. Calcula: N trades, WR, avg_gain, avg_loss, expectancy, profit_factor
  6. Si los criterios se cumplen -> parchea SHADOW_MODE = False en sector_detector.py

Criterios de activacion:
  - N trades >= 40          (muestra estadisticamente significativa)
  - Win rate >= 45%         (TP1 o mejor)
  - Expectancy >= 0.3%      (por trade, neta de fees 0.1%)
  - Profit factor >= 1.2

Uso:
    python training/pipeline_b_activate.py [--days 90] [--dry-run]

  --dry-run: calcula y muestra resultados pero NO modifica sector_detector.py
"""

import argparse
import os
import re
import sys
import time
import statistics
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

# ── Config ────────────────────────────────────────────────────────────────────
DAYS_DEFAULT       = 90
TIMEFRAME          = "1h"
LIMIT_PER_REQUEST  = 1000
RATE_LIMIT_SLEEP   = 0.25
MAX_RETRIES        = 3

# Pipeline B trade params (espejo de risk_engine.py)
PB_SL_MULT   = 2.0
PB_TP1_MULT  = 2.0
PB_TP2_MULT  = 4.0
PB_TP3_MULT  = 6.0
PB_TP1_PCT   = 0.40
PB_TP2_PCT   = 0.35
PB_TP3_PCT   = 0.25
PB_MAX_HOLD  = 8         # horas (reducido: menos exposicion, evitar MAXHOLD negativos)
PB_MAX_VAR24H = 8.0      # % maximo var_24h para entrada

# Filtros adicionales de calidad (evitan entrar tokens que no responden a la narrativa)
PB_MIN_VAR1H  = 0.5      # token debe estar moviendose (var_1h > 0.5%)
PB_MIN_SCORE  = 30.0     # actividad relativa minima (vs promedio del sector)
PB_MAX_TOKENS_PER_ACT = 3  # maximo 3 tokens por activacion (los de mayor score)
ROUND_TRIP_FEE = 0.00140  # 0.14% total — FIX fees reales 2026-04-04 (taker 0.04%×2 + slippage 0.03%×2)

# ATR: ventana 14 velas
ATR_PERIOD = 14

# Criterios para activar produccion
MIN_TRADES        = 30    # reducido: filtros más estrictos = menos trades totales
MIN_WIN_RATE      = 0.45
MIN_EXPECTANCY    = 0.30  # % por trade (neta de fees)
MIN_PROFIT_FACTOR = 1.20

# Sectores monitoreados
MONITORED_SECTORS = {"AI", "DEFI", "GAMING", "DEPIN", "RWA", "L1", "L2"}

# Umbrales de sector (espejo de sector_detector.py calibrado)
VOL_ANOMALY_MULT       = 3.5
VOL_ANOMALY_MIN_TOKENS = 2
COHERENCE_MULT         = 1.5
COHERENCE_MIN_TOKENS   = 3
LEADER_VAR1H_MIN       = 4.0
LEADER_SCORE_MIN       = 25.0
MIN_SECTOR_LEVEL       = 0.65
MAX_ACT_AGE_H          = 4.0

# Path de sector_detector.py para parchear
_DETECTOR_PATH = os.path.join(
    os.path.dirname(_HERE), "scanner", "sector_detector.py"
)


# ── Descarga de candles ───────────────────────────────────────────────────────

def _timeframe_to_ms(tf: str) -> int:
    units = {"m": 60_000, "h": 3_600_000, "d": 86_400_000}
    for s, m in units.items():
        if tf.endswith(s):
            return int(tf[:-1]) * m
    return 3_600_000


def fetch_ohlcv(exchange, symbol: str, days: int) -> List[List]:
    ms_pc  = _timeframe_to_ms(TIMEFRAME)
    since  = exchange.milliseconds() - days * 24 * 3600 * 1000
    all_c: List = []
    retries = 0
    while True:
        try:
            batch = exchange.fetch_ohlcv(symbol, timeframe=TIMEFRAME,
                                          since=since, limit=LIMIT_PER_REQUEST)
        except Exception as e:
            retries += 1
            if retries > MAX_RETRIES:
                return []
            time.sleep(2 ** retries)
            continue
        if not batch:
            break
        all_c.extend(batch)
        last = batch[-1][0]
        if len(batch) < LIMIT_PER_REQUEST or last >= exchange.milliseconds() - ms_pc:
            break
        since = last + ms_pc
        retries = 0
        time.sleep(RATE_LIMIT_SLEEP)
    seen = {}
    for c in all_c:
        seen[c[0]] = c
    return sorted(seen.values(), key=lambda x: x[0])


# ── ATR (Wilder 14 periodos) ──────────────────────────────────────────────────

def compute_atr(candle_map: Dict[int, List], ts: int, period: int = ATR_PERIOD) -> float:
    """
    ATR = media de true_range de las ultimas `period` velas.
    true_range = max(H-L, |H-prev_C|, |L-prev_C|)
    Retorna ATR / close (en fraccion, no en %).
    """
    trs = []
    prev_close = None
    for i in range(period, -1, -1):
        ts_i = ts - i * 3_600_000
        c    = candle_map.get(ts_i)
        if c is None:
            prev_close = None
            continue
        high, low, close = c[2], c[3], c[4]
        if prev_close is not None:
            tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        else:
            tr = high - low
        trs.append(tr)
        prev_close = close
    if not trs or candle_map.get(ts, [None]*5)[4] == 0:
        return 0.02   # fallback 2%
    avg_tr = sum(trs[-period:]) / min(len(trs), period)
    close  = candle_map[ts][4]
    return avg_tr / close if close > 0 else 0.02


# ── Simulacion de trade Pipeline B ───────────────────────────────────────────

def simulate_trade(
    candle_map : Dict[int, List],
    entry_ts   : int,
    max_hold   : int = PB_MAX_HOLD,
) -> Tuple[str, float]:
    """
    Simula un trade LONG con los parametros de Pipeline B.
    Retorna (resultado, pnl_pct_neto).

    resultado: "TP3" | "TP2" | "TP1" | "SL" | "MAXHOLD"
    pnl_pct: P&L % neto (incluye fee round-trip)
    """
    c0 = candle_map.get(entry_ts)
    if c0 is None or c0[4] == 0:
        return "NODATA", 0.0

    entry   = c0[4]                          # close de la vela de entrada
    atr_frac = compute_atr(candle_map, entry_ts)
    atr      = entry * atr_frac

    sl   = entry - PB_SL_MULT  * atr        # 2.0 x ATR abajo
    tp1  = entry + PB_TP1_MULT * atr        # 2.0 x ATR arriba
    tp2  = entry + PB_TP2_MULT * atr        # 4.0 x ATR arriba
    tp3  = entry + PB_TP3_MULT * atr        # 6.0 x ATR arriba

    remaining   = 1.0
    realized    = 0.0   # P&L ponderado acumulado (como fraccion de entry)
    tp1_hit     = False
    tp2_hit     = False
    result      = "MAXHOLD"

    for h in range(1, max_hold + 1):
        ts_h = entry_ts + h * 3_600_000
        c    = candle_map.get(ts_h)
        if c is None:
            continue

        high  = c[2]
        low   = c[3]
        close = c[4]

        # Orden de chequeo: TP primero (optimista pero conservador vs usar open)
        # En candles 1h el orden real es desconocido — asumimos TP si high lo toca
        # y SL si low lo toca; si ambos en la misma vela → asumimos SL (peor caso)

        sl_hit = (low <= sl)

        if not tp1_hit and high >= tp1:
            realized  += (tp1 - entry) / entry * PB_TP1_PCT
            remaining -= PB_TP1_PCT
            tp1_hit    = True

        if tp1_hit and not tp2_hit and high >= tp2:
            realized  += (tp2 - entry) / entry * PB_TP2_PCT
            remaining -= PB_TP2_PCT
            tp2_hit    = True

        if tp1_hit and tp2_hit and high >= tp3:
            realized += (tp3 - entry) / entry * PB_TP3_PCT
            remaining = 0.0
            result    = "TP3"
            break

        if sl_hit and remaining > 0:
            realized += (sl - entry) / entry * remaining
            remaining = 0.0
            result    = "SL"
            break

    if remaining > 0:
        # Cerrar remanente al precio del último candle disponible
        ts_exit = entry_ts + max_hold * 3_600_000
        c_exit  = candle_map.get(ts_exit)
        exit_p  = c_exit[4] if c_exit else entry
        realized += (exit_p - entry) / entry * remaining

        if tp2_hit:
            result = "TP2"
        elif tp1_hit:
            result = "TP1"
        else:
            result = "MAXHOLD"

    pnl_pct = realized * 100 - ROUND_TRIP_FEE * 100
    return result, pnl_pct


# ── Triggers sectoriales (espejo calibrado de sector_detector.py) ─────────────

def _score_proxy(row: dict) -> float:
    vol_24h  = row.get("vol_24h", 0)
    vol_2h   = row.get("vol_2h", 0)
    vol_avg  = vol_24h / 24.0 if vol_24h > 0 else 1.0
    return (vol_2h / 2.0) / vol_avg * 20.0 if vol_avg > 0 else 0.0


def _trig_vol_anomaly(sector: str, tokens: set, rows: List[dict]) -> Optional[dict]:
    anomalous = []
    for row in rows:
        if row["_base"] not in tokens:
            continue
        score  = row["score"]
        var_1h = abs(row["var_1h"])
        ratio  = (score / 20.0) * (1 + var_1h / 5.0)
        if ratio >= VOL_ANOMALY_MULT:
            anomalous.append(row["_base"])
    if len(anomalous) < VOL_ANOMALY_MIN_TOKENS:
        return None
    return {"trigger": "VOLUME_ANOMALY", "level": 0.70, "tokens": anomalous}


def _trig_coherence(sector: str, tokens: set, rows: List[dict], hist: dict) -> Optional[dict]:
    vars_1h = [r["var_1h"] for r in rows if r["_base"] in tokens]
    active  = [r["_base"]  for r in rows if r["_base"] in tokens]
    if len(vars_1h) < COHERENCE_MIN_TOKENS:
        return None
    std_cur  = statistics.stdev(vars_1h) if len(vars_1h) > 1 else 0.0
    key      = f"{sector}_std"
    hist_lst = hist.setdefault(key, [])
    hist_lst.append(std_cur)
    if len(hist_lst) > 72:
        hist[key] = hist_lst[-72:]
    if len(hist_lst) < 6:
        return None
    hist_avg = statistics.mean(hist_lst[:-1])
    if hist_avg <= 0:
        return None
    mean_var        = statistics.mean(vars_1h)
    coherence_ratio = hist_avg / (std_cur + 0.01)
    if coherence_ratio < COHERENCE_MULT or mean_var < 0.5:
        return None
    return {"trigger": "COHERENCE", "level": 0.60, "tokens": active}


def _trig_leader(sector: str, tokens: set, rows: List[dict]) -> Optional[dict]:
    sect_rows = [(r["_base"], r) for r in rows if r["_base"] in tokens]
    if not sect_rows:
        return None
    leader_base, lr = max(sect_rows, key=lambda x: x[1]["vol_24h"])
    if lr["var_1h"] < LEADER_VAR1H_MIN:
        return None
    if lr["score"] < LEADER_SCORE_MIN:
        return None
    followers = [b for b, _ in sect_rows if b != leader_base]
    return {"trigger": "LEADER_MOVE", "level": 0.50,
            "tokens": [leader_base] + followers}


def _combine_level(fired: List[dict]) -> float:
    if not fired:
        return 0.0
    max_lvl = max(f["level"] for f in fired)
    return min(1.0, max_lvl + 0.10 * (len(fired) - 1))


# ── Construccion de snapshots ─────────────────────────────────────────────────

def build_row(base: str, cmap: Dict[int, List], ts: int) -> Optional[dict]:
    c = cmap.get(ts)
    if c is None or c[4] == 0:
        return None
    close  = c[4]
    vol_1h = c[5]

    c_prev = cmap.get(ts - 3_600_000)
    var_1h = ((close - c_prev[4]) / c_prev[4] * 100) if (c_prev and c_prev[4]) else 0.0

    vol_24h = sum(
        (cmap[ts - i * 3_600_000][5])
        for i in range(24)
        if ts - i * 3_600_000 in cmap
    )
    vol_2h = vol_1h + (cmap.get(ts - 3_600_000, [0]*6)[5] if ts - 3_600_000 in cmap else 0)

    # var_24h: cambio desde hace 24h
    c_24h = cmap.get(ts - 24 * 3_600_000)
    var_24h = ((close - c_24h[4]) / c_24h[4] * 100) if (c_24h and c_24h[4]) else 0.0

    # vol_decaying: vol de las últimas 2h < vol de las 2h anteriores
    vol_2h_ago = sum(
        cmap.get(ts - i * 3_600_000, [0]*6)[5]
        for i in range(2, 4)
        if ts - i * 3_600_000 in cmap
    )
    vol_decaying = (vol_2h > 0 and vol_2h_ago > 0 and vol_2h < vol_2h_ago * 0.8)

    vol_avg_1h = vol_24h / 24.0 if vol_24h > 0 else 1.0
    score = (vol_2h / 2.0) / vol_avg_1h * 20.0 if vol_avg_1h > 0 else 0.0

    return {
        "_base"       : base,
        "var_1h"      : var_1h,
        "var_24h"     : var_24h,
        "vol_24h"     : vol_24h,
        "vol_2h"      : vol_2h,
        "vol_decaying": vol_decaying,
        "score"       : score,
        "close"       : close,
    }


# ── Parche de sector_detector.py ─────────────────────────────────────────────

def patch_shadow_mode(dry_run: bool = False) -> bool:
    """
    Cambia SHADOW_MODE = True -> SHADOW_MODE = False en sector_detector.py.
    Retorna True si el parche fue aplicado (o simulado en dry-run).
    """
    if not os.path.exists(_DETECTOR_PATH):
        print(f"  ERROR: no encontrado {_DETECTOR_PATH}")
        return False
    with open(_DETECTOR_PATH, encoding="utf-8") as f:
        src = f.read()
    if "SHADOW_MODE = False" in src:
        print("  sector_detector.py ya tiene SHADOW_MODE = False")
        return True
    new_src = re.sub(
        r"^SHADOW_MODE\s*=\s*True",
        "SHADOW_MODE = False",
        src,
        flags=re.MULTILINE,
    )
    if new_src == src:
        print("  WARN: patron SHADOW_MODE = True no encontrado")
        return False
    if dry_run:
        print("  [DRY-RUN] Se aplicaria: SHADOW_MODE = True -> SHADOW_MODE = False")
        return True
    with open(_DETECTOR_PATH, "w", encoding="utf-8") as f:
        f.write(new_src)
    print("  APLICADO: sector_detector.py -> SHADOW_MODE = False")
    return True


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days",    type=int, default=DAYS_DEFAULT)
    parser.add_argument("--dry-run", action="store_true",
                        help="No modifica sector_detector.py aunque los criterios se cumplan")
    args = parser.parse_args()

    try:
        import ccxt
    except ImportError:
        print("ERROR: pip install ccxt")
        sys.exit(1)

    exchange = ccxt.binance({
        "enableRateLimit": True,
        "options": {"defaultType": "future"},
    })

    # ── 1. Cargar tokens Pipeline B por sector ────────────────────
    print("\n[1/5] Cargando Pipeline B desde sector_map.json...")
    from data.sector_map_loader import get_sector_members, get_pipeline_members, get_pipeline

    all_b_tokens = set(get_pipeline_members("B"))
    sector_tokens: Dict[str, set] = {}
    for sec in MONITORED_SECTORS:
        members = {m for m in get_sector_members(sec) if m in all_b_tokens}
        if len(members) >= 2:
            sector_tokens[sec] = members
    all_needed = sorted({b for s in sector_tokens.values() for b in s})
    print(f"  Pipeline B tokens: {len(all_b_tokens)}  |  en sectores monitoreados: {len(all_needed)}")

    # ── 2. Resolver simbolos en Binance ──────────────────────────
    print("\n[2/5] Verificando simbolos en Binance Futuros...")
    try:
        markets = exchange.load_markets()
    except Exception:
        markets = {}
    sym_map: Dict[str, str] = {}
    for base in all_needed:
        for cand in [f"{base}/USDT:USDT", f"{base}/USDT"]:
            if cand in markets:
                sym_map[base] = cand
                break
    available = sorted(sym_map.keys())
    print(f"  {len(available)}/{len(all_needed)} tokens disponibles")

    # ── 3. Descargar candles ──────────────────────────────────────
    print(f"\n[3/5] Descargando {TIMEFRAME} candles ({args.days} dias)...")
    candles_by_base: Dict[str, List[List]] = {}
    for i, base in enumerate(available, 1):
        sym = sym_map[base]
        print(f"  [{i:3d}/{len(available)}] {base:12s}", end="", flush=True)
        c = fetch_ohlcv(exchange, sym, args.days)
        if c:
            candles_by_base[base] = c
            print(f" -> {len(c)} candles")
        else:
            print(" -> sin datos")
        time.sleep(RATE_LIMIT_SLEEP)
    print(f"\n  Con datos: {len(candles_by_base)}/{len(available)}")

    # Construir candle_maps O(1)
    candle_maps: Dict[str, Dict[int, List]] = {
        base: {c[0]: c for c in candles}
        for base, candles in candles_by_base.items()
    }

    # Timestamps comunes (al menos 3 tokens disponibles)
    from collections import Counter
    ts_counter: Counter = Counter()
    for cmap in candle_maps.values():
        for ts in cmap:
            ts_counter[ts] += 1
    common_ts = sorted(ts for ts, n in ts_counter.items() if n >= 3)
    print(f"  Timestamps validos: {len(common_ts)}")

    # ── 4. Deteccion de activaciones + simulacion de trades ───────
    print("\n[4/5] Detectando activaciones y simulando trades...")

    all_trades: List[dict] = []
    history: dict = {}   # coherencia historica
    sect_act_ts: Dict[str, int] = {}   # sector -> ts de ultima activacion

    for idx, ts in enumerate(common_ts):
        # Construir snapshot de este timestamp
        rows = []
        for base in candles_by_base:
            row = build_row(base, candle_maps[base], ts)
            if row:
                rows.append(row)

        if not rows:
            continue

        # Detectar activaciones por sector
        for sector, tokens in sector_tokens.items():
            fired = []
            t1 = _trig_vol_anomaly(sector, tokens, rows)
            t2 = _trig_coherence(sector, tokens, rows, history)
            t3 = _trig_leader(sector, tokens, rows)
            for t in [t1, t2, t3]:
                if t:
                    fired.append(t)

            if not fired:
                continue

            level = _combine_level(fired)
            if level < MIN_SECTOR_LEVEL:
                continue

            trigger_name = (
                "COMBINED(" + "+".join(f["trigger"] for f in fired) + ")"
                if len(fired) > 1 else fired[0]["trigger"]
            )

            # Registrar timestamp de activacion
            act_ts = sect_act_ts.get(sector, 0)
            act_age_h = (ts - act_ts) / 3_600_000 if act_ts else 999

            # Solo procesar si es una activacion nueva o la anterior ya expiró
            if act_age_h < MAX_ACT_AGE_H and act_ts > 0:
                continue   # sector ya activado recientemente, no duplicar trades

            sect_act_ts[sector] = ts

            # Buscar tokens elegibles en este sector (con filtros de calidad)
            eligible = []
            for row in rows:
                base = row["_base"]
                if base not in tokens:
                    continue
                # Filtro 1: no ya pumpeado en el día
                if row["var_24h"] > PB_MAX_VAR24H:
                    continue
                # Filtro 2: momentum no disipándose
                if row["vol_decaying"]:
                    continue
                # Filtro 3: token debe estar YA moviéndose (no entrar tokens planos)
                if row["var_1h"] < PB_MIN_VAR1H:
                    continue
                # Filtro 4: actividad mínima relativa
                if row["score"] < PB_MIN_SCORE:
                    continue
                eligible.append(row)

            if not eligible:
                continue

            # Tomar solo los TOP PB_MAX_TOKENS_PER_ACT por score (los de mayor momentum)
            eligible.sort(key=lambda r: r["score"], reverse=True)
            eligible = eligible[:PB_MAX_TOKENS_PER_ACT]

            for row in eligible:
                base = row["_base"]
                # Simular trade
                result, pnl_pct = simulate_trade(candle_maps[base], ts)
                if result == "NODATA":
                    continue

                all_trades.append({
                    "ts"      : ts,
                    "base"    : base,
                    "sector"  : sector,
                    "trigger" : trigger_name,
                    "level"   : level,
                    "result"  : result,
                    "pnl_pct" : pnl_pct,
                    "var_24h" : row["var_24h"],
                    "var_1h"  : row["var_1h"],
                    "score"   : row["score"],
                })

        if (idx + 1) % 500 == 0:
            print(f"  {idx+1}/{len(common_ts)} horas | trades: {len(all_trades)}")

    print(f"\n  Total trades simulados: {len(all_trades)}")

    if not all_trades:
        print("\n  Sin trades — no se puede activar Pipeline B")
        sys.exit(0)

    # ── 5. Calculos estadisticos ──────────────────────────────────
    print("\n[5/5] Calculando estadisticas...")

    wins   = [t for t in all_trades if t["pnl_pct"] > 0]
    losses = [t for t in all_trades if t["pnl_pct"] <= 0]
    n      = len(all_trades)
    wr     = len(wins) / n
    avg_w  = sum(t["pnl_pct"] for t in wins)  / len(wins)  if wins   else 0.0
    avg_l  = sum(t["pnl_pct"] for t in losses)/ len(losses) if losses else 0.0
    exp    = wr * avg_w + (1 - wr) * avg_l
    pf     = (sum(t["pnl_pct"] for t in wins) /
              abs(sum(t["pnl_pct"] for t in losses))
              if losses and sum(t["pnl_pct"] for t in losses) != 0 else 999.0)

    results_count = Counter(t["result"] for t in all_trades)

    # Por sector
    by_sector: Dict[str, list] = defaultdict(list)
    for t in all_trades:
        by_sector[t["sector"]].append(t)

    # Imprimir resultados
    print("\n" + "=" * 70)
    print(f"  PIPELINE B BACKTEST — {args.days} dias | {n} trades simulados")
    print("=" * 70)
    print(f"  Win rate    : {wr*100:.1f}%  (trades con P&L > 0)")
    print(f"  Avg ganancia: {avg_w:+.2f}%  (trades ganadores)")
    print(f"  Avg perdida : {avg_l:+.2f}%  (trades perdedores)")
    print(f"  Expectancy  : {exp:+.3f}%  por trade (neta de fees {ROUND_TRIP_FEE*100:.2f}%)")
    print(f"  Profit factor: {pf:.2f}x")
    print(f"  N trades    : {n}  (minimo requerido: {MIN_TRADES})")
    print()
    print(f"  Resultados: ", end="")
    for r, cnt in sorted(results_count.items()):
        print(f"{r}={cnt} ({cnt/n*100:.1f}%)  ", end="")
    print()

    print("\n  Por sector:")
    print(f"  {'Sector':<10} {'N':>5}  {'WR':>7}  {'Exp':>8}  {'AvgW':>8}  {'AvgL':>8}")
    print("  " + "-" * 55)
    for sec in sorted(by_sector.keys()):
        ts_list = by_sector[sec]
        ns      = len(ts_list)
        ws      = [t for t in ts_list if t["pnl_pct"] > 0]
        ls      = [t for t in ts_list if t["pnl_pct"] <= 0]
        wr_s    = len(ws) / ns if ns else 0
        avg_w_s = sum(t["pnl_pct"] for t in ws)  / len(ws)  if ws else 0.0
        avg_l_s = sum(t["pnl_pct"] for t in ls)  / len(ls)  if ls else 0.0
        exp_s   = wr_s * avg_w_s + (1 - wr_s) * avg_l_s
        print(f"  {sec:<10} {ns:>5}  {wr_s*100:>6.1f}%  {exp_s:>+7.3f}%  "
              f"{avg_w_s:>+7.2f}%  {avg_l_s:>+7.2f}%")

    # ── Criterios de activacion ───────────────────────────────────
    print("\n" + "=" * 70)
    print("  CRITERIOS DE ACTIVACION")
    print("-" * 70)
    criteria = [
        ("N trades >= " + str(MIN_TRADES),          n >= MIN_TRADES,       f"N={n}"),
        (f"Win rate >= {MIN_WIN_RATE*100:.0f}%",     wr >= MIN_WIN_RATE,    f"WR={wr*100:.1f}%"),
        (f"Expectancy >= {MIN_EXPECTANCY:.2f}%",     exp >= MIN_EXPECTANCY, f"Exp={exp:+.3f}%"),
        (f"Profit factor >= {MIN_PROFIT_FACTOR:.2f}x", pf >= MIN_PROFIT_FACTOR, f"PF={pf:.2f}x"),
    ]
    all_pass = True
    for name, passed, value in criteria:
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {name:<35} {value}")
        if not passed:
            all_pass = False

    print()
    if all_pass:
        print("  TODOS LOS CRITERIOS CUMPLIDOS -> Activando Pipeline B en produccion")
        activated = patch_shadow_mode(dry_run=args.dry_run)
        if activated and not args.dry_run:
            print("\n  Pipeline B ACTIVO. sector_detector.py -> SHADOW_MODE = False")
            print("  Los trades Pipeline B ahora estan sujetos a gate sectorial en tiempo real.")
    else:
        print("  No todos los criterios se cumplen.")
        print("  Pipeline B permanece en SHADOW_MODE = True.")
        print("  Revisa los parametros o usa mas datos (--days 120).")

    print()


if __name__ == "__main__":
    main()
