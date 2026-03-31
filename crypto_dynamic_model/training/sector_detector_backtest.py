"""
sector_detector_backtest.py — Backtest histórico del detector sectorial
=======================================================================
Valida los 3 triggers del sector_detector.py usando datos históricos de
Binance en lugar de esperar 2 semanas en shadow mode.

Flujo:
  1. Lee sector_map.json -> extrae todos los tokens de los sectores monitoreados
  2. Descarga velas 1h de Binance Futuros para cada token (últimos N días)
  3. Hora a hora, reconstruye un ranking_snap con:
       - var_1h  = (close[t] - close[t-1]) / close[t-1] x 100
       - vol_24h = suma de volúmenes de las últimas 24 horas
       - vol_2h  = suma de volúmenes de las últimas 2 horas
       - score   = vol_2h / (vol_24h/24) x 20  (proxy normalizado)
  4. Ejecuta _run_detection_cycle() en cada hora
  5. Para cada activación, mide el retorno máximo del sector en +4h / +8h / +12h
  6. Imprime tabla de resultados por sector + trigger

Uso:
    python training/sector_detector_backtest.py [--days 90] [--min-tokens 3]

Dependencias:
    pip install ccxt
"""

import argparse
import os
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

# ─── Paths ────────────────────────────────────────────────────────────────────
_HERE       = os.path.dirname(os.path.abspath(__file__))
_ROOT       = os.path.dirname(_HERE)   # crypto_dynamic_model/
sys.path.insert(0, _ROOT)

# ─── Config ───────────────────────────────────────────────────────────────────
DAYS_DEFAULT       = 90
TIMEFRAME          = "1h"
LIMIT_PER_REQUEST  = 1000
RATE_LIMIT_SLEEP   = 0.25    # segundos entre requests (evitar 429)
MAX_RETRIES        = 3

# Horizontes de retorno a medir tras cada activación
FORWARD_WINDOWS    = [4, 8, 12]   # horas

# Sectores a analizar
MONITORED_SECTORS  = {"AI", "DEFI", "GAMING", "DEPIN", "RWA", "L1", "L2"}

# Umbrales (mismos que sector_detector.py)
VOL_ANOMALY_MULT       = 2.5
VOL_ANOMALY_MIN_TOKENS = 2
COHERENCE_MULT         = 1.5
COHERENCE_MIN_TOKENS   = 3
LEADER_VAR1H_MIN       = 3.0
LEADER_SCORE_MIN       = 25.0
LEVEL_VOLUME_ANOMALY   = 0.70
LEVEL_COHERENCE        = 0.60
LEVEL_LEADER_MOVE      = 0.50


# ─── Descarga de datos ────────────────────────────────────────────────────────

def _timeframe_to_ms(tf: str) -> int:
    units = {"m": 60_000, "h": 3_600_000, "d": 86_400_000}
    for suffix, mult in units.items():
        if tf.endswith(suffix):
            return int(tf[:-1]) * mult
    return 3_600_000


def fetch_ohlcv(exchange, symbol: str, days: int) -> List[List]:
    """
    Descarga velas 1h con paginación. Retorna lista de [ts, o, h, l, c, v].
    Devuelve [] si el símbolo no existe en Binance Futuros.
    """
    ms_per_candle = _timeframe_to_ms(TIMEFRAME)
    since         = exchange.milliseconds() - days * 24 * 3600 * 1000
    all_candles: List = []
    retries       = 0

    while True:
        try:
            batch = exchange.fetch_ohlcv(
                symbol,
                timeframe=TIMEFRAME,
                since=since,
                limit=LIMIT_PER_REQUEST,
            )
        except Exception as e:
            retries += 1
            if retries > MAX_RETRIES:
                return []
            time.sleep(2 ** retries)
            continue

        if not batch:
            break

        all_candles.extend(batch)
        last_ts = batch[-1][0]

        if len(batch) < LIMIT_PER_REQUEST or last_ts >= exchange.milliseconds() - ms_per_candle:
            break

        since   = last_ts + ms_per_candle
        retries = 0
        time.sleep(RATE_LIMIT_SLEEP)

    # Deduplicar y ordenar
    seen = {}
    for c in all_candles:
        seen[c[0]] = c
    return sorted(seen.values(), key=lambda x: x[0])


# ─── Carga de sector map ──────────────────────────────────────────────────────

def load_sector_tokens() -> Dict[str, List[str]]:
    """Retorna {sector: [base_symbols]} para los sectores monitoreados."""
    from data.sector_map_loader import get_sector_members
    result = {}
    for sector in MONITORED_SECTORS:
        members = get_sector_members(sector)
        if members:
            result[sector] = members
    return result


def resolve_symbols(exchange, base_symbols: List[str]) -> Dict[str, str]:
    """
    Mapea base_symbol -> símbolo de Binance Futuros (e.g., BTC -> BTC/USDT:USDT).
    Solo incluye los que existen en el exchange.
    """
    try:
        markets = exchange.load_markets()
    except Exception:
        markets = {}

    mapping = {}
    for base in base_symbols:
        # Intentar primero futuros perpetuos USDT
        for candidate in [f"{base}/USDT:USDT", f"{base}/USDT"]:
            if candidate in markets:
                mapping[base] = candidate
                break
    return mapping


# ─── Construcción del ranking_snap ────────────────────────────────────────────

def build_snapshots(
    candles_by_base: Dict[str, List[List]],
    min_tokens: int = 2,
) -> Tuple[List[int], Dict[str, List[dict]]]:
    """
    A partir de las velas descargadas, construye una serie temporal de
    ranking_snaps: para cada timestamp donde hay datos suficientes,
    genera el dict de cada token con var_1h, vol_24h, vol_2h, score.

    Retorna:
      - timestamps: lista ordenada de ts en ms comunes a >= min_tokens símbolos
      - snap_by_ts: {ts_ms: [ranking_row, ...]}
    """
    # Convertir cada serie en dict ts -> candle para acceso O(1)
    candle_maps: Dict[str, Dict[int, List]] = {}
    for base, candles in candles_by_base.items():
        candle_maps[base] = {c[0]: c for c in candles}

    # Encontrar timestamps comunes donde la mayoría de tokens tienen datos
    ts_sets = [set(cm.keys()) for cm in candle_maps.values()]
    if not ts_sets:
        return [], {}

    # Timestamps donde al menos min_tokens símbolos tienen datos
    from collections import Counter
    ts_counter: Counter = Counter()
    for ts_set in ts_sets:
        for ts in ts_set:
            ts_counter[ts] += 1

    common_ts = sorted(ts for ts, count in ts_counter.items() if count >= min_tokens)

    snap_by_ts: Dict[int, List[dict]] = {}

    for ts in common_ts:
        rows = []
        for base, cmap in candle_maps.items():
            c = cmap.get(ts)
            if c is None:
                continue

            close   = c[4]
            vol_1h  = c[5]   # volumen de esta vela (1h)

            # var_1h: necesitamos la vela anterior
            ts_1h_ago = ts - 3_600_000
            c_prev    = cmap.get(ts_1h_ago)
            if c_prev is None or c_prev[4] == 0:
                var_1h = 0.0
            else:
                var_1h = (close - c_prev[4]) / c_prev[4] * 100.0

            # vol_24h: suma de últimas 24 velas incluyendo la actual
            vol_24h = 0.0
            for h in range(24):
                ts_h = ts - h * 3_600_000
                ch   = cmap.get(ts_h)
                if ch:
                    vol_24h += ch[5]

            # vol_2h: suma de las últimas 2 velas
            vol_2h = vol_1h
            c_1h_ago = cmap.get(ts - 3_600_000)
            if c_1h_ago:
                vol_2h += c_1h_ago[5]

            # score: vol_2h / (vol_24h/24) x 20 — proxy normalizado
            # Simula la "actividad reciente" relativa a la media diaria
            vol_avg_1h = vol_24h / 24.0 if vol_24h > 0 else 1.0
            score      = (vol_2h / 2.0) / vol_avg_1h * 20.0 if vol_avg_1h > 0 else 0.0

            rows.append({
                "symbol"  : f"{base}/USDT:USDT",
                "var_1h"  : var_1h,
                "vol_24h" : vol_24h,
                "vol_2h"  : vol_2h,
                "score"   : score,
                "close"   : close,
                "_base"   : base,
                "_ts"     : ts,
            })

        if rows:
            snap_by_ts[ts] = rows

    return common_ts, snap_by_ts


# ─── Triggers (versión backtest, misma lógica que sector_detector.py) ─────────

def _trigger_volume_anomaly(
    sector        : str,
    sector_tokens : set,
    rows          : List[dict],
) -> Optional[dict]:
    anomalous = []
    ratios    = []

    for row in rows:
        base = row["_base"]
        if base not in sector_tokens:
            continue

        score  = row["score"]
        var_1h = abs(row["var_1h"])

        vol_proxy_ratio = (score / 20.0) * (1 + var_1h / 5.0)
        ratios.append((base, vol_proxy_ratio))

        if vol_proxy_ratio >= VOL_ANOMALY_MULT:
            anomalous.append(base)

    if len(anomalous) < VOL_ANOMALY_MIN_TOKENS:
        return None

    return {
        "trigger"       : "VOLUME_ANOMALY",
        "level"         : LEVEL_VOLUME_ANOMALY,
        "active_tokens" : anomalous,
        "detail"        : f"{len(anomalous)} tokens vol_ratio>{VOL_ANOMALY_MULT}x",
    }


def _trigger_coherence(
    sector        : str,
    sector_tokens : set,
    rows          : List[dict],
    history       : dict,
) -> Optional[dict]:
    import statistics

    vars_1h = []
    active  = []

    for row in rows:
        base = row["_base"]
        if base not in sector_tokens:
            continue
        vars_1h.append(row["var_1h"])
        active.append(base)

    if len(vars_1h) < COHERENCE_MIN_TOKENS:
        return None

    current_std = statistics.stdev(vars_1h) if len(vars_1h) > 1 else 0.0
    hist_key    = f"{sector}_std"
    hist_stds   = history.setdefault(hist_key, [])

    hist_stds.append(current_std)
    if len(hist_stds) > 72:
        history[hist_key] = hist_stds[-72:]

    if len(hist_stds) < 6:
        return None

    hist_avg = statistics.mean(hist_stds[:-1])
    if hist_avg <= 0:
        return None

    mean_var        = statistics.mean(vars_1h)
    coherence_ratio = hist_avg / (current_std + 0.01)

    if coherence_ratio < COHERENCE_MULT or mean_var < 0.5:
        return None

    return {
        "trigger"       : "COHERENCE",
        "level"         : LEVEL_COHERENCE,
        "active_tokens" : active,
        "detail"        : (
            f"std={current_std:.2f}% hist={hist_avg:.2f}% "
            f"ratio={coherence_ratio:.2f}x mean_var={mean_var:.2f}%"
        ),
    }


def _trigger_leader_move(
    sector        : str,
    sector_tokens : set,
    rows          : List[dict],
) -> Optional[dict]:
    sector_rows = [
        (row["_base"], row)
        for row in rows
        if row["_base"] in sector_tokens
    ]
    if not sector_rows:
        return None

    leader_base, leader_row = max(
        sector_rows,
        key=lambda x: x[1]["vol_24h"],
    )

    var_1h = leader_row["var_1h"]
    score  = leader_row["score"]

    if var_1h < LEADER_VAR1H_MIN:
        return None
    if score < LEADER_SCORE_MIN:
        return None

    followers = [b for b, _ in sector_rows if b != leader_base]

    return {
        "trigger"       : "LEADER_MOVE",
        "level"         : LEVEL_LEADER_MOVE,
        "active_tokens" : [leader_base] + followers,
        "detail"        : (
            f"Líder {leader_base}: var_1h={var_1h:.2f}% score={score:.1f}"
        ),
    }


def _combine(results: List[dict], sector: str, ts: int) -> Optional[dict]:
    if not results:
        return None
    if len(results) == 1:
        r = results[0]
        r["sector"] = sector
        r["ts"]     = ts
        return r

    max_level    = max(r["level"] for r in results)
    combined_lvl = min(1.0, max_level + 0.10 * (len(results) - 1))
    all_tokens   = []
    seen         = set()
    for r in results:
        for t in r["active_tokens"]:
            if t not in seen:
                all_tokens.append(t)
                seen.add(t)

    return {
        "trigger"       : "COMBINED(" + "+".join(r["trigger"] for r in results) + ")",
        "level"         : combined_lvl,
        "active_tokens" : all_tokens,
        "detail"        : " | ".join(r["detail"] for r in results),
        "sector"        : sector,
        "ts"            : ts,
    }


# ─── Cálculo de retornos forward ──────────────────────────────────────────────

def compute_forward_returns(
    activation      : dict,
    candles_by_base : Dict[str, List[List]],
    candle_maps     : Dict[str, Dict[int, List]],
    windows         : List[int] = FORWARD_WINDOWS,
) -> Dict[int, float]:
    """
    Para cada horizonte en `windows` (horas), calcula el retorno máximo
    promedio del sector tras la activación.

    Retorno de un token a +Nh = (max_close_en_N_velas - close_activacion) / close_activacion
    Retorno del sector = promedio de todos los tokens con datos disponibles.
    """
    ts_act  = activation["ts"]
    tokens  = activation["active_tokens"]
    results = {}

    for window in windows:
        sector_returns = []
        for base in tokens:
            cmap = candle_maps.get(base, {})
            c0   = cmap.get(ts_act)
            if c0 is None or c0[4] == 0:
                continue

            close0   = c0[4]
            max_high = close0

            for h in range(1, window + 1):
                ts_h = ts_act + h * 3_600_000
                ch   = cmap.get(ts_h)
                if ch:
                    max_high = max(max_high, ch[2])   # high de la vela

            fwd_return = (max_high - close0) / close0 * 100.0
            sector_returns.append(fwd_return)

        results[window] = (
            sum(sector_returns) / len(sector_returns)
            if sector_returns else 0.0
        )

    return results


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Backtest del sector detector")
    parser.add_argument("--days",       type=int, default=DAYS_DEFAULT,
                        help="Días de historia a descargar (default: 90)")
    parser.add_argument("--min-tokens", type=int, default=2,
                        help="Mínimo tokens por sector para incluir snapshot (default: 2)")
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

    # ── 1. Cargar mapa de sectores ────────────────────────────────
    print("\n[1/5] Cargando sector_map.json...")
    sector_tokens = load_sector_tokens()
    all_bases     = sorted({b for tokens in sector_tokens.values() for b in tokens})
    print(f"  Sectores: {len(sector_tokens)}  |  Tokens únicos: {len(all_bases)}")

    # ── 2. Resolver símbolos en Binance Futuros ───────────────────
    print("\n[2/5] Verificando símbolos en Binance Futuros...")
    sym_map = resolve_symbols(exchange, all_bases)
    print(f"  {len(sym_map)}/{len(all_bases)} tokens encontrados en Binance Futuros")

    # Filtrar sector_tokens para quedarnos solo con los que existen
    sector_tokens_filtered: Dict[str, set] = {}
    for sector, members in sector_tokens.items():
        available = [m for m in members if m in sym_map]
        if len(available) >= args.min_tokens:
            sector_tokens_filtered[sector] = set(available)
    print(f"  Sectores con >={args.min_tokens} tokens disponibles: {len(sector_tokens_filtered)}")

    # ── 3. Descargar candles ──────────────────────────────────────
    print(f"\n[3/5] Descargando {TIMEFRAME} candles ({args.days} días)...")
    bases_needed = sorted({b for tokens in sector_tokens_filtered.values() for b in tokens})
    candles_by_base: Dict[str, List[List]] = {}

    for i, base in enumerate(bases_needed, 1):
        symbol = sym_map[base]
        print(f"  [{i:3d}/{len(bases_needed)}] {base:12s} ({symbol})", end="", flush=True)
        candles = fetch_ohlcv(exchange, symbol, args.days)
        if candles:
            candles_by_base[base] = candles
            print(f" -> {len(candles)} candles")
        else:
            print(" -> sin datos (omitido)")
        time.sleep(RATE_LIMIT_SLEEP)

    print(f"\n  Tokens con datos: {len(candles_by_base)}/{len(bases_needed)}")

    # ── 4. Construir snapshots y correr detección ─────────────────
    print("\n[4/5] Construyendo snapshots y corriendo detección...")

    common_ts, snap_by_ts = build_snapshots(candles_by_base, min_tokens=args.min_tokens)
    print(f"  Timestamps válidos: {len(common_ts)}")

    # Precomputar candle_maps para retornos forward
    candle_maps: Dict[str, Dict[int, List]] = {
        base: {c[0]: c for c in candles}
        for base, candles in candles_by_base.items()
    }

    activations: List[dict] = []
    history: dict = {}   # estado de coherencia (Trigger 2)

    for idx, ts in enumerate(common_ts):
        rows = snap_by_ts.get(ts, [])
        if not rows:
            continue

        for sector, tokens in sector_tokens_filtered.items():
            present = [r for r in rows if r["_base"] in tokens]
            if len(present) < 2:
                continue

            fired = []

            t1 = _trigger_volume_anomaly(sector, tokens, rows)
            if t1:
                fired.append(t1)

            t2 = _trigger_coherence(sector, tokens, rows, history)
            if t2:
                fired.append(t2)

            t3 = _trigger_leader_move(sector, tokens, rows)
            if t3:
                fired.append(t3)

            if not fired:
                continue

            activation = _combine(fired, sector, ts)
            if activation:
                activations.append(activation)

        if (idx + 1) % 500 == 0:
            print(f"  Procesado: {idx+1}/{len(common_ts)} horas  "
                  f"({(idx+1)/len(common_ts)*100:.1f}%)  "
                  f"Activaciones: {len(activations)}")

    print(f"\n  Total activaciones detectadas: {len(activations)}")

    # ── 5. Medir retornos forward ─────────────────────────────────
    print("\n[5/5] Calculando retornos forward...")

    # Agrupar por sector + trigger para estadísticas
    # stats[sector][trigger] = {"count": N, "fwd_4h": [], "fwd_8h": [], "fwd_12h": []}
    from collections import defaultdict
    stats: Dict[str, Dict[str, dict]] = defaultdict(lambda: defaultdict(
        lambda: {"count": 0, **{f"fwd_{w}h": [] for w in FORWARD_WINDOWS}}
    ))

    for act in activations:
        fwd = compute_forward_returns(act, candles_by_base, candle_maps)
        sector  = act["sector"]
        trigger = act["trigger"]

        stats[sector][trigger]["count"] += 1
        for w in FORWARD_WINDOWS:
            stats[sector][trigger][f"fwd_{w}h"].append(fwd.get(w, 0.0))

    # ── Imprimir resultados ───────────────────────────────────────
    print("\n" + "=" * 80)
    print(f"  SECTOR DETECTOR BACKTEST — {args.days} días  |  "
          f"{len(common_ts)} snapshots  |  {len(activations)} activaciones")
    print("=" * 80)

    col_w = 30

    header = (
        f"{'Sector/Trigger':<{col_w}} "
        f"{'N':>5}  "
        + "  ".join(f"{'fwd+'+str(w)+'h avg':>12}" for w in FORWARD_WINDOWS)
        + "  "
        + "  ".join(f"{'fwd+'+str(w)+'h >1%':>10}" for w in FORWARD_WINDOWS)
    )
    print(header)
    print("-" * len(header))

    for sector in sorted(stats.keys()):
        trigger_stats = stats[sector]
        for trigger in sorted(trigger_stats.keys()):
            s     = trigger_stats[trigger]
            n     = s["count"]
            label = f"{sector} / {trigger}"

            avgs   = []
            hit_rt = []   # % de activaciones con retorno > 1%
            for w in FORWARD_WINDOWS:
                vals = s[f"fwd_{w}h"]
                avg  = sum(vals) / len(vals) if vals else 0.0
                hit  = sum(1 for v in vals if v > 1.0) / len(vals) * 100 if vals else 0.0
                avgs.append(avg)
                hit_rt.append(hit)

            row = (
                f"{label:<{col_w}} "
                f"{n:>5}  "
                + "  ".join(f"{a:>+11.2f}%" for a in avgs)
                + "  "
                + "  ".join(f"{h:>9.1f}%" for h in hit_rt)
            )
            print(row)

        print()

    # ── Resumen global ────────────────────────────────────────────
    print("=" * 80)
    print("  RESUMEN GLOBAL POR TRIGGER TYPE")
    print("-" * 80)

    global_by_trigger: Dict[str, dict] = defaultdict(
        lambda: {"count": 0, **{f"fwd_{w}h": [] for w in FORWARD_WINDOWS}}
    )
    for act in activations:
        trigger_base = act["trigger"].split("(")[0]   # COMBINED -> COMBINED, resto igual
        global_by_trigger[trigger_base]["count"] += 1
        fwd = compute_forward_returns(act, candles_by_base, candle_maps)
        for w in FORWARD_WINDOWS:
            global_by_trigger[trigger_base][f"fwd_{w}h"].append(fwd.get(w, 0.0))

    for trigger in sorted(global_by_trigger.keys()):
        s   = global_by_trigger[trigger]
        n   = s["count"]
        row_parts = [f"{trigger:<25} N={n:>5}"]
        for w in FORWARD_WINDOWS:
            vals = s[f"fwd_{w}h"]
            avg  = sum(vals) / len(vals) if vals else 0.0
            hit  = sum(1 for v in vals if v > 1.0) / len(vals) * 100 if vals else 0.0
            row_parts.append(f"+{w}h: avg={avg:+.2f}% hit={hit:.1f}%")
        print("  " + "  |  ".join(row_parts))

    # ── Conclusiones automáticas ──────────────────────────────────
    print("\n" + "=" * 80)
    print("  CONCLUSIONES")
    print("-" * 80)

    for trigger in sorted(global_by_trigger.keys()):
        s    = global_by_trigger[trigger]
        vals = s["fwd_8h"]
        if not vals:
            continue
        avg  = sum(vals) / len(vals)
        hit  = sum(1 for v in vals if v > 1.0) / len(vals) * 100
        n    = s["count"]

        if avg >= 2.0 and hit >= 50:
            verdict = "VALIDADO OK — predictivo (activar cuando hay suficiente capital)"
        elif avg >= 1.0 and hit >= 40:
            verdict = "MARGINAL ~ — señal débil, usar solo con otro trigger confirmado"
        else:
            verdict = "RUIDOSO X — no predictivo, ajustar umbral o desactivar"

        print(f"  {trigger:<25} -> {verdict}")
        print(f"    avg_fwd_8h={avg:+.2f}%  hit_rate_1pct_8h={hit:.1f}%  N={n}")

    print()


if __name__ == "__main__":
    main()
