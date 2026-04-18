"""
grid_search_skew.py
===================
Grid search definitivo del threshold de skew para el sistema hibrido PAXG.

Mide desde cero con datos reales. No depende de analisis anteriores.
Prueba ambas definiciones (skew_up, skew_down) y todos los thresholds.

FIX grid search skew definitivo — 2026-04-07
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import pandas as pd
from data.market_store import get_store


def simular_resultado(
    highs, lows, closes, idx,
    sistema, v_norm_val,
    k=0.4, ATR_ref_dec=0.001423,
    timeout=5, pullback_min=0.001, pullback_max=0.015,
    sl_k=2.5, tp_rr=1.5,
):
    N = len(closes)
    if idx + 40 >= N:
        return None

    precio_senal = closes[idx]

    if sistema == "breakout":
        stop_dist = k * (max(v_norm_val, 0.01) ** 0.5) * ATR_ref_dec
        precio_entry = precio_senal * (1 + stop_dist)

        delay = 0
        for lag in range(1, timeout + 1):
            t = idx + lag
            if t >= N:
                break
            if highs[t] >= precio_entry:
                delay = lag
                break
        if delay == 0:
            return {"activado": False}

    elif sistema == "pullback":
        delay = 0
        precio_entry = 0
        for lag in range(1, 3):
            t = idx + lag
            if t >= N:
                break
            ret = closes[t] / precio_senal - 1
            if -pullback_max <= ret <= -pullback_min:
                delay = lag
                precio_entry = closes[t]
                break
        if delay == 0:
            return {"activado": False}
    else:
        return None

    sqrt_v = max(v_norm_val, 0.01) ** 0.5
    sl_dist = sl_k * sqrt_v * ATR_ref_dec
    tp_dist = sl_dist * tp_rr

    sl_p = precio_entry * (1 - sl_dist)
    tp_p = precio_entry * (1 + tp_dist)

    ganador = None
    for lag in range(1, 33):
        t = idx + delay + lag
        if t >= N:
            break
        if lows[t] <= sl_p:
            ganador = False
            break
        if highs[t] >= tp_p:
            ganador = True
            break

    if ganador is None:
        t_end = min(idx + delay + 32, N - 1)
        ganador = closes[t_end] > precio_entry

    pnl_r = tp_rr if ganador else -1.0

    return {
        "activado": True,
        "ganador": ganador,
        "pnl_r": pnl_r,
        "delay": delay,
        "precio_entry": precio_entry,
    }


def calc_enorm(trades):
    if len(trades) < 5:
        return None, None, None
    wr = np.mean([t["ganador"] for t in trades])
    wins = [t["pnl_r"] for t in trades if t["pnl_r"] > 0]
    loss = [abs(t["pnl_r"]) for t in trades if t["pnl_r"] <= 0]
    if not wins or not loss:
        return wr, 0, 0
    rr = np.mean(wins) / np.mean(loss)
    num = wr * rr - (1 - wr)
    den = wr * rr + (1 - wr)
    return wr, rr, num / max(den, 1e-10)


def main():
    store = get_store()
    df = store.get_klines("PAXGUSDT", "15m", dias=2200)
    if df is None or len(df) < 1000:
        print("ERROR: Sin datos")
        return

    N = len(df)
    dias = N * 15 / 60 / 24
    print(f"PAXG: {N:,} velas ({dias:.1f} dias)\n")

    with open(Path(_ROOT) / "calibration.json", encoding="utf-8") as f:
        cal = json.load(f)
    hcfg = cal["heston_oscillator"]["PAXGUSDT"]
    ATR_REF = hcfg["ATR_ref_pct"]
    ATR_REF_DEC = ATR_REF / 100
    BLOCKED_H = set(hcfg.get("blocked_hours_utc", [8, 13, 14]))
    V_MAX = hcfg.get("v_norm_max", 6.0)

    retornos = df["close"].pct_change()
    v_actual = retornos.rolling(20).var() * 10_000
    v_ref = v_actual.rolling(500, min_periods=100).median()
    v_norm = (v_actual / (v_ref + 1e-10)).fillna(1.0)
    vol_ref = df["volume"].rolling(96).median()
    vol_norm = (df["volume"] / (vol_ref + 1e-10)).fillna(1.0)
    sigma_act = retornos.rolling(20).std()
    sigma_ref = retornos.rolling(500, min_periods=100).std()
    sigma_norm = (sigma_act / (sigma_ref + 1e-10)).fillna(1.0)
    utc_hour = df.index.hour

    highs = df["high"].values.astype(np.float64)
    lows = df["low"].values.astype(np.float64)
    closes = df["close"].values.astype(np.float64)

    # ── Detectar senales Heston LONG ──────────────────────────────────────
    senales = []
    last_s = -20
    for i in range(500, N - 40):
        if i - last_s < 16:
            continue
        if utc_hour[i] in BLOCKED_H:
            continue
        vn = float(v_norm.iloc[i])
        voln = float(vol_norm.iloc[i])
        sn = float(sigma_norm.iloc[i])
        ret = float(retornos.iloc[i])
        if voln < 3.0 or sn < 1.0 or vn < 2.0 or vn > V_MAX or ret <= 0:
            continue
        last_s = i

        rango = highs[i] - lows[i]
        if rango <= 0:
            continue
        skew_up = (closes[i] - lows[i]) / rango
        skew_down = (highs[i] - closes[i]) / rango

        senales.append({
            "idx": i, "v_norm": vn,
            "skew_up": round(skew_up, 4),
            "skew_down": round(skew_down, 4),
        })

    df_s = pd.DataFrame(senales)
    print(f"Senales Heston LONG: {len(df_s)}")

    print(f"\nDistribucion skew_up (close-low)/(high-low):")
    for p in [5, 10, 25, 50, 75, 90, 95]:
        print(f"  p{p:>2}: {df_s['skew_up'].quantile(p/100):.3f}")

    print(f"\nDistribucion skew_down (high-close)/(high-low):")
    for p in [5, 10, 25, 50, 75, 90, 95]:
        print(f"  p{p:>2}: {df_s['skew_down'].quantile(p/100):.3f}")

    # ====================================================================
    # GRID SEARCH: threshold × definicion
    # ====================================================================
    print(f"\n{'='*85}")
    print("  GRID SEARCH: skew_col x threshold")
    print(f"  Path B = breakout (skew >= threshold)")
    print(f"  Path A = pullback (skew <  threshold)")
    print(f"{'='*85}")
    print(f"\n  {'skew_col':<10} {'thresh':>6}  "
          f"{'N_B':>5} {'WR_B':>6} {'E_B':>8}  "
          f"{'N_A':>5} {'WR_A':>6} {'E_A':>8}  "
          f"{'N_tot':>5} {'E_tot':>8}")
    print("  " + "-" * 78)

    best_e_total = -999
    best_cfg = {}
    all_results = []

    thresholds = [0.20, 0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]

    for skew_col in ["skew_up", "skew_down"]:
        for th in thresholds:
            mask_B = df_s[skew_col] >= th
            mask_A = ~mask_B
            s_B = df_s[mask_B]
            s_A = df_s[mask_A]

            trades_B = []
            for _, row in s_B.iterrows():
                r = simular_resultado(
                    highs, lows, closes, int(row["idx"]),
                    "breakout", row["v_norm"],
                    ATR_ref_dec=ATR_REF_DEC,
                )
                if r and r.get("activado"):
                    trades_B.append(r)

            trades_A = []
            for _, row in s_A.iterrows():
                r = simular_resultado(
                    highs, lows, closes, int(row["idx"]),
                    "pullback", row["v_norm"],
                    ATR_ref_dec=ATR_REF_DEC,
                )
                if r and r.get("activado"):
                    trades_A.append(r)

            wr_B, rr_B, e_B = calc_enorm(trades_B)
            wr_A, rr_A, e_A = calc_enorm(trades_A)

            todos = trades_B + trades_A
            wr_T, rr_T, e_T = calc_enorm(todos)

            n_B = len(trades_B)
            n_A = len(trades_A)
            n_T = n_B + n_A

            def fmt_e(e):
                return f"{e:+.4f}" if e is not None else "   N/A"

            marker = ""
            if e_T is not None and e_T > best_e_total and n_B >= 10 and n_T >= 20:
                best_e_total = e_T
                best_cfg = {
                    "skew_col": skew_col, "threshold": th,
                    "n_B": n_B, "n_A": n_A,
                    "e_B": e_B, "e_A": e_A, "e_total": e_T,
                    "wr_B": wr_B, "wr_A": wr_A,
                }
                marker = " <-"

            all_results.append({
                "skew_col": skew_col, "th": th,
                "n_B": n_B, "n_A": n_A,
                "e_B": e_B, "e_A": e_A, "e_T": e_T,
            })

            print(f"  {skew_col:<10} {th:>6.2f}  "
                  f"{n_B:>5} {(wr_B or 0)*100:>5.1f}% {fmt_e(e_B):>8}  "
                  f"{n_A:>5} {(wr_A or 0)*100:>5.1f}% {fmt_e(e_A):>8}  "
                  f"{n_T:>5} {fmt_e(e_T):>8}{marker}")

        print()

    # ====================================================================
    # BASELINE: todo como breakout (sin split)
    # ====================================================================
    print(f"  {'ALL_BRK':<10} {'---':>6}  ", end="")
    trades_all_B = []
    for _, row in df_s.iterrows():
        r = simular_resultado(
            highs, lows, closes, int(row["idx"]),
            "breakout", row["v_norm"], ATR_ref_dec=ATR_REF_DEC,
        )
        if r and r.get("activado"):
            trades_all_B.append(r)
    wr_ab, rr_ab, e_ab = calc_enorm(trades_all_B)
    n_ab = len(trades_all_B)
    print(f"{n_ab:>5} {(wr_ab or 0)*100:>5.1f}% {e_ab:+.4f}" if e_ab is not None else "N/A")
    print()

    print(f"  {'ALL_PB':<10} {'---':>6}  ", end="")
    trades_all_A = []
    for _, row in df_s.iterrows():
        r = simular_resultado(
            highs, lows, closes, int(row["idx"]),
            "pullback", row["v_norm"], ATR_ref_dec=ATR_REF_DEC,
        )
        if r and r.get("activado"):
            trades_all_A.append(r)
    wr_aa, rr_aa, e_aa = calc_enorm(trades_all_A)
    n_aa = len(trades_all_A)
    print(f"{n_aa:>5} {(wr_aa or 0)*100:>5.1f}% {e_aa:+.4f}" if e_aa is not None else "N/A")

    # ====================================================================
    # ACTIVATION_DELAY analysis
    # ====================================================================
    print(f"\n{'='*85}")
    print(f"  ACTIVATION_DELAY (threshold={best_cfg.get('threshold', '?')}, "
          f"col={best_cfg.get('skew_col', '?')})")
    print(f"{'='*85}")

    th = best_cfg.get("threshold", 0.6)
    col = best_cfg.get("skew_col", "skew_up")
    mask_best_B = df_s[col] >= th

    print(f"\n  {'max_delay':>10} {'N':>6} {'WR%':>7} {'E_norm':>9}")
    print("  " + "-" * 36)

    for md in [1, 2, 3, 4, 5]:
        trades_d = []
        for _, row in df_s[mask_best_B].iterrows():
            r = simular_resultado(
                highs, lows, closes, int(row["idx"]),
                "breakout", row["v_norm"],
                ATR_ref_dec=ATR_REF_DEC, timeout=md,
            )
            if r and r.get("activado"):
                trades_d.append(r)
        wr_d, rr_d, e_d = calc_enorm(trades_d)
        e_str = f"{e_d:+.5f}" if e_d is not None else "   N/A"
        print(f"  {'<= '+str(md)+' velas':>10} {len(trades_d):>6} "
              f"{(wr_d or 0)*100:>6.1f}% {e_str:>9}")

    # ====================================================================
    # COMPARACION FINAL
    # ====================================================================
    print(f"\n{'='*85}")
    print("  COMPARACION FINAL")
    print(f"{'='*85}")

    e_A_best = best_cfg.get("e_A", 0) or 0
    e_B_best = best_cfg.get("e_B", 0) or 0
    e_T_best = best_cfg.get("e_total", 0) or 0
    n_A_best = best_cfg.get("n_A", 0)
    n_B_best = best_cfg.get("n_B", 0)

    print(f"\n  Threshold optimo: {col} >= {th}")
    print(f"  Formula skew: {'(close-low)/(high-low)' if col == 'skew_up' else '(high-close)/(high-low)'}")
    print()
    print(f"  {'Sistema':<25} {'N':>5} {'E_norm':>9}")
    print("  " + "-" * 42)
    print(f"  {'Path A (pullback)':<25} {n_A_best:>5} {e_A_best:>+9.5f}")
    print(f"  {'Path B (breakout)':<25} {n_B_best:>5} {e_B_best:>+9.5f}")
    print(f"  {'Combinado A+B':<25} {n_A_best + n_B_best:>5} {e_T_best:>+9.5f}")
    print(f"  {'All breakout (no split)':<25} {n_ab:>5} {(e_ab or 0):>+9.5f}")
    print(f"  {'All pullback (no split)':<25} {n_aa:>5} {(e_aa or 0):>+9.5f}")

    # ── Veredicto ─────────────────────────────────────────────────────────
    print(f"\n  Veredicto:")

    # Comparar el hibrido optimo contra los baselines puros
    best_baseline = max(e_ab or -999, e_aa or -999)
    best_baseline_name = "all_breakout" if (e_ab or -999) >= (e_aa or -999) else "all_pullback"

    if e_T_best > best_baseline + 0.02:
        print(f"  -> HIBRIDO MEJOR que {best_baseline_name} por {e_T_best - best_baseline:+.5f}")
        print(f"  -> Implementar: {col} >= {th}")
        print(f"  -> Path B (breakout) con risk_factor=0.5")
        print(f"  -> Path A (pullback) con risk_factor=1.0")
    elif e_T_best > best_baseline - 0.02:
        print(f"  -> HIBRIDO NEUTRAL vs {best_baseline_name} (delta={e_T_best - best_baseline:+.5f})")
        if e_ab is not None and e_ab > (e_aa or -999):
            print(f"  -> Usar ALL BREAKOUT (mas simple, E={e_ab:+.5f})")
        else:
            print(f"  -> Usar ALL PULLBACK (E={e_aa:+.5f})")
    else:
        print(f"  -> HIBRIDO PEOR que {best_baseline_name} por {e_T_best - best_baseline:+.5f}")
        print(f"  -> DESACTIVAR Path B")
        if e_ab is not None and e_ab > (e_aa or -999):
            print(f"  -> Usar solo breakout para todas las senales (E={e_ab:+.5f})")
        else:
            print(f"  -> Usar solo pullback para todas las senales (E={e_aa:+.5f})")

    # ── Que threshold usar en el codigo actual? ───────────────────────────
    print(f"\n  Para el codigo actual (historical_mode.py):")
    print(f"    skew_shock = (close - low) / (high - low)  [skew_up]")
    if col == "skew_up":
        print(f"    threshold = {th}  (skew_up >= {th} -> breakout)")
    else:
        # skew_down >= th equivale a skew_up <= 1-th
        equiv = round(1 - th, 2)
        print(f"    threshold = {equiv}  (skew_up <= {equiv} -> breakout)")
        print(f"    NOTA: el codigo usa skew_up, invertir la condicion")

    # ── JSON output ───────────────────────────────────────────────────────
    print(f"\n  Parametros para calibration.json:")
    result_json = {
        "skew_col": col,
        "skew_min": th,
        "skew_formula": "(close-low)/(high-low)" if col == "skew_up" else "(high-close)/(high-low)",
        "e_total": round(e_T_best, 5),
        "e_B": round(e_B_best, 5),
        "e_A": round(e_A_best, 5),
        "n_B": n_B_best,
        "n_A": n_A_best,
        "baseline_all_breakout": round(e_ab, 5) if e_ab else None,
        "baseline_all_pullback": round(e_aa, 5) if e_aa else None,
    }
    print(json.dumps(result_json, indent=2))


if __name__ == "__main__":
    main()
