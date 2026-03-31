"""
tp1_optimizer.py -- Optimizacion de TP1_ATR_MULT y TP1_CLOSE_PCT
=================================================================
Grid search sobre la estructura de TP1 usando datos historicos ya
cacheados por pipeline_b_optimizer.py (candles_90d.pkl).

Parametros optimizados:
  - tp1_mult  : distancia TP1 en multiples de ATR  [1.3, 1.5, 1.8, 2.0, 2.3]
  - tp1_pct   : porcentaje cerrado en TP1           [0.15, 0.20, 0.25, 0.30]

TP2/TP3 fijos (valores Pipeline B):
  - TP2_MULT = 4.0, TP3_MULT = 6.0
  - TP2_PCT = 0.35, TP3_PCT = el restante

Metrica: expectancy * profit_factor * log10(N+1)

Uso:
    cd crypto_dynamic_model
    python training/tp1_optimizer.py [--dry-run] [--days 90]
"""

import argparse
import math
import os
import re
import sys
from itertools import product
from typing import Dict, List, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

_ENGINE_PATH = os.path.join(_ROOT, "trading", "risk_engine.py")

# Reutilizar cache y funciones del optimizer existente
from training.pipeline_b_optimizer import (
    fetch_or_load_candles,
    build_activation_events,
    score_metric,
    compute_atr,
    MONITORED_SECTORS,
    MIN_N,
    ROUND_TRIP_FEE,
)

# Parametros de entrada fijos (ya optimizados)
MIN_VAR1H          = 0.3
MIN_SCORE          = 30.0
MAX_VAR24H         = 8.0
MAX_TOKENS_PER_ACT = 3
MAX_HOLD           = 10     # optimal del run anterior

# Parametros TP2/TP3 fijos (Pipeline B)
PB_SL_MULT  = 2.0
PB_TP2_MULT = 4.0
PB_TP3_MULT = 6.0
PB_TP2_PCT  = 0.35   # fraccion del qty original

# Grid de busqueda TP1
GRID_TP1_MULT = [1.3, 1.5, 1.8, 2.0, 2.3]
GRID_TP1_PCT  = [0.15, 0.20, 0.25, 0.30]


# ── Simulacion con TP1 variable ───────────────────────────────────────────────

def simulate_trade_tp1(
    cmap     : Dict[int, List],
    ts       : int,
    tp1_mult : float,
    tp1_pct  : float,
) -> Tuple[str, float]:
    """Simula un trade Pipeline B con tp1_mult y tp1_pct variables."""
    c0 = cmap.get(ts)
    if not c0 or c0[4] == 0:
        return "NODATA", 0.0

    entry = c0[4]
    atr   = entry * compute_atr(cmap, ts)
    if atr <= 0:
        return "NODATA", 0.0

    sl  = entry - PB_SL_MULT  * atr
    tp1 = entry + tp1_mult    * atr
    tp2 = entry + PB_TP2_MULT * atr
    tp3 = entry + PB_TP3_MULT * atr
    # Garantizar orden tp1 < tp2 < tp3
    tp2 = max(tp2, tp1 * 1.001)
    tp3 = max(tp3, tp2 * 1.001)

    remaining = 1.0
    realized  = 0.0
    tp1_hit = tp2_hit = False
    result = "MAXHOLD"

    for h in range(1, MAX_HOLD + 1):
        c = cmap.get(ts + h * 3_600_000)
        if not c:
            continue
        hi, lo = c[2], c[3]

        # SL (prioritario)
        sl_hit = lo <= sl
        if sl_hit and remaining > 0:
            # Si SL y TP1 en el mismo candle, asumir SL gana (peor caso)
            if not tp1_hit:
                realized += (sl - entry) / entry * remaining
                remaining = 0.0
                result = "SL"
                break

        # TP1
        if not tp1_hit and hi >= tp1:
            realized  += (tp1 - entry) / entry * tp1_pct
            remaining -= tp1_pct
            tp1_hit    = True

        # TP2
        if tp1_hit and not tp2_hit and hi >= tp2:
            realized  += (tp2 - entry) / entry * PB_TP2_PCT
            remaining -= PB_TP2_PCT
            tp2_hit    = True

        # TP3 — cierra todo
        if tp1_hit and tp2_hit and hi >= tp3:
            realized  += (tp3 - entry) / entry * remaining
            remaining  = 0.0
            result = "TP3"
            break

        # SL post-TP1
        if sl_hit and remaining > 0:
            realized += (sl - entry) / entry * remaining
            remaining = 0.0
            result = "SL"
            break

    if remaining > 0:
        c_ex = cmap.get(ts + MAX_HOLD * 3_600_000)
        ep   = c_ex[4] if c_ex else entry
        realized += (ep - entry) / entry * remaining
        result = "TP2" if tp2_hit else ("TP1" if tp1_hit else "MAXHOLD")

    return result, realized * 100 - ROUND_TRIP_FEE * 100


def simulate_all(
    events      : List[dict],
    candle_maps : Dict[str, Dict],
    tp1_mult    : float,
    tp1_pct     : float,
) -> List[float]:
    pnls = []
    for ev in events:
        eligible = [
            r for r in ev["rows"]
            if r["var_1h"]   >= MIN_VAR1H
            and r["score"]   >= MIN_SCORE
            and r["var_24h"] <= MAX_VAR24H
            and not r["vol_decaying"]
            and r["var_24h"] >= -8.0
        ]
        if not eligible:
            continue
        eligible.sort(key=lambda r: r["score"], reverse=True)
        for row in eligible[:MAX_TOKENS_PER_ACT]:
            base = row["_base"]
            cmap = candle_maps.get(base, {})
            result, pnl = simulate_trade_tp1(cmap, ev["ts"], tp1_mult, tp1_pct)
            if result != "NODATA":
                pnls.append(pnl)
    return pnls


# ── Parche risk_engine.py ─────────────────────────────────────────────────────

def patch_risk_engine(tp1_mult: float, tp1_pct: float, dry_run: bool) -> None:
    if not os.path.exists(_ENGINE_PATH):
        print(f"  ERROR: {_ENGINE_PATH} no encontrado")
        return

    with open(_ENGINE_PATH, encoding="utf-8") as f:
        src = f.read()

    new_src = src

    # TP1_ATR_MULT (global)
    new_src = re.sub(
        r"^TP1_ATR_MULT\s*=\s*[\d.]+.*$",
        f"TP1_ATR_MULT            = {tp1_mult}"
        f"      # optimizado por tp1_optimizer.py",
        new_src, flags=re.MULTILINE,
    )
    # PIPELINE_B_TP1_MULT
    new_src = re.sub(
        r"^PIPELINE_B_TP1_MULT\s*=\s*[\d.]+.*$",
        f"PIPELINE_B_TP1_MULT        = {tp1_mult}"
        f"     # optimizado por tp1_optimizer.py",
        new_src, flags=re.MULTILINE,
    )
    # TP1_CLOSE_PCT
    new_src = re.sub(
        r"^TP1_CLOSE_PCT\s*=\s*[\d.]+.*$",
        f"TP1_CLOSE_PCT           = {tp1_pct}"
        f"     # optimizado por tp1_optimizer.py",
        new_src, flags=re.MULTILINE,
    )

    if dry_run:
        print("  [DRY-RUN] Cambios que se aplicarian:")
        print(f"    TP1_ATR_MULT          = {tp1_mult}")
        print(f"    PIPELINE_B_TP1_MULT   = {tp1_mult}")
        print(f"    TP1_CLOSE_PCT         = {tp1_pct}")
        return

    with open(_ENGINE_PATH, "w", encoding="utf-8") as f:
        f.write(new_src)
    print("  risk_engine.py actualizado.")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--days", type=int, default=90)
    args = parser.parse_args()

    print("=" * 62)
    print("  TP1 Optimizer -- Grid Search TP1_MULT x TP1_PCT")
    print("=" * 62)

    # 1. Cargar datos (reutiliza cache de pipeline_b_optimizer)
    print("\n[1] Cargando candles...")
    candles = fetch_or_load_candles(args.days)
    print(f"  Tokens cargados: {len(candles)}")

    # 2. Sector map y activaciones
    print("[2] Construyendo eventos de activacion...")
    try:
        from data.sector_map_loader import get_sector_members
        sector_tokens = {s: set(get_sector_members(s)) for s in MONITORED_SECTORS}
    except Exception as e:
        print(f"  ERROR cargando sector_map: {e}")
        sys.exit(1)

    events, candle_maps = build_activation_events(candles, sector_tokens)
    print(f"  Activaciones encontradas: {len(events)}")

    # 3. Grid search
    combos = list(product(GRID_TP1_MULT, GRID_TP1_PCT))
    print(f"\n[3] Grid search: {len(combos)} combinaciones "
          f"(TP2={PB_TP2_MULT}x / TP3={PB_TP3_MULT}x / max_hold={MAX_HOLD}h fijos)\n")
    header = f"  {'tp1_mult':>8} {'tp1_pct':>8} | {'N':>5} {'WR%':>6} {'Exp%':>7} {'PF':>5} {'Score':>8}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    results = []
    for tp1_mult, tp1_pct in combos:
        pnls = simulate_all(events, candle_maps, tp1_mult, tp1_pct)
        opt, wr, exp, pf, n = score_metric(pnls)
        results.append((opt, tp1_mult, tp1_pct, wr, exp, pf, n))
        valid = opt > -900
        flag  = "  <<" if valid else ""
        print(f"  {tp1_mult:>8.1f} {tp1_pct:>8.2f} | "
              f"{n:>5} {wr*100:>6.1f} {exp:>7.3f} {pf:>5.2f} {opt:>8.4f}{flag}")

    # 4. Mejor combinacion
    valid_results = [(s, m, p, wr, e, pf, n) for s, m, p, wr, e, pf, n in results if s > -900]
    if not valid_results:
        print("\n  AVISO: ninguna combinacion supero el minimo de trades. "
              "Usa --days con un valor mayor.")
        sys.exit(0)

    valid_results.sort(reverse=True, key=lambda x: x[0])
    opt_score, best_mult, best_pct, wr, exp, pf, n = valid_results[0]

    print(f"\n[4] OPTIMO GLOBAL:")
    print(f"  TP1_ATR_MULT  = {best_mult}")
    print(f"  TP1_CLOSE_PCT = {best_pct}")
    print(f"  N={n}  WR={wr*100:.1f}%  Exp={exp:.3f}%  PF={pf:.2f}x  Score={opt_score:.4f}")

    # 5. Aplicar
    print(f"\n[5] Aplicando a risk_engine.py (dry_run={args.dry_run})...")
    patch_risk_engine(best_mult, best_pct, args.dry_run)

    print("\nDone.")


if __name__ == "__main__":
    main()
