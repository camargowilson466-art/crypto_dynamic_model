"""
validar_stop_dinamico.py
========================
Validación de robustez del stop dinámico optimizado.

Tests:
  1. Walk-forward: train 50% / test 50%
  2. Estabilidad temporal: split en 3 ventanas
  3. Bootstrap de E_norm (intervalo de confianza)
  4. Comparación: parametros óptimos vs relajados (N más grande)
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


def simular_stop(
    highs, lows, closes, idx, k, ATR_ref_dec, timeout,
    v_norm_val, vel_max, skew_min, sl_k, tp_rr, horizonte=32,
):
    N = len(closes)
    if idx + timeout + horizonte >= N:
        return None

    precio = closes[idx]
    sqrt_v = np.sqrt(max(v_norm_val, 0.01))
    stop_d = k * sqrt_v * ATR_ref_dec
    p_stop = precio * (1 + stop_d)

    rango = highs[idx] - lows[idx]
    if rango > 1e-10:
        skew = ((highs[idx] - closes[idx]) - (closes[idx] - lows[idx])) / rango
    else:
        skew = 0.0
    if skew < skew_min:
        return None

    vr = 0
    for lag in range(1, timeout + 1):
        t = idx + lag
        if t >= N:
            break
        if highs[t] >= p_stop:
            vr = lag
            break
    if vr == 0 or vr > vel_max:
        return None

    sl_d = sl_k * sqrt_v * ATR_ref_dec
    tp_d = sl_d * tp_rr
    sl_p = p_stop * (1 - sl_d)
    tp_p = p_stop * (1 + tp_d)

    ganador = None
    for lag in range(1, horizonte + 1):
        t = idx + vr + lag
        if t >= N:
            break
        if lows[t] <= sl_p:
            ganador = False
            break
        if highs[t] >= tp_p:
            ganador = True
            break

    if ganador is None:
        t_end = min(idx + vr + horizonte, N - 1)
        pnl = (closes[t_end] - p_stop) / p_stop
        ganador = pnl > 0
    else:
        pnl = tp_d if ganador else -sl_d

    return {"ganador": ganador, "pnl_norm": pnl, "idx": idx}


def metrics(trades):
    if len(trades) < 3:
        return {"n": len(trades), "wr": 0, "rr": 0, "enorm": -1, "pnl": 0}
    df = pd.DataFrame(trades)
    wr = float(df["ganador"].mean())
    w = df.loc[df["ganador"], "pnl_norm"]
    l = df.loc[~df["ganador"], "pnl_norm"].abs()
    avg_w = float(w.mean()) if len(w) > 0 else 0
    avg_l = float(l.mean()) if len(l) > 0 else 0.001
    rr = avg_w / avg_l if avg_l > 0 else 0
    num = wr * rr - (1 - wr)
    den = wr * rr + (1 - wr)
    return {
        "n": len(df), "wr": round(wr, 4), "rr": round(rr, 3),
        "enorm": round(num / max(den, 1e-10), 5),
        "pnl": round(float(df["pnl_norm"].sum()) * 100, 2),
    }


def main():
    store = get_store()
    df = store.get_klines("PAXGUSDT", "15m", dias=2200)
    if df is None or len(df) < 1000:
        print("ERROR: Sin datos")
        return

    N = len(df)
    print(f"PAXG: {N:,} velas ({N*15/60/24:.1f} dias)\n")

    with open(Path(_ROOT) / "calibration.json", encoding="utf-8") as f:
        cal = json.load(f)

    hcfg = cal["heston_oscillator"]["PAXGUSDT"]
    ATR_REF_DEC = hcfg["ATR_ref_pct"] / 100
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

    # Detectar señales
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
        senales.append({"idx": i, "v_norm": vn})

    print(f"Senales Heston LONG: {len(senales)}\n")

    # Params optimizados
    OPT = {"k": 0.4, "vel": 1, "skew": 0.4, "sl_k": 2.5, "tp_rr": 1.2, "timeout": 5}
    # Params relajados (más trades)
    RELAX = {"k": 0.4, "vel": 1, "skew": 0.3, "sl_k": 2.5, "tp_rr": 1.2, "timeout": 5}
    # Params más relajados
    LOOSE = {"k": 0.3, "vel": 2, "skew": 0.0, "sl_k": 2.5, "tp_rr": 1.2, "timeout": 5}

    configs = [
        ("OPTIMO (k=0.4,v1,sk0.4,SL2.5,TP1.2)", OPT),
        ("RELAX  (k=0.4,v1,sk0.3,SL2.5,TP1.2)", RELAX),
        ("LOOSE  (k=0.3,v2,sk0.0,SL2.5,TP1.2)", LOOSE),
        ("BASELINE reactivo (SL1.5,TP1.55x)", None),  # baseline
    ]

    def run_config(cfg, signal_list):
        if cfg is None:
            # Baseline reactivo
            trades = []
            for s in signal_list:
                i = s["idx"]
                if i + 40 >= N:
                    continue
                e = closes[i]
                vn = s["v_norm"]
                sq = np.sqrt(max(vn, 0.01))
                sl_d = 1.5 * sq * ATR_REF_DEC
                tp_d = sl_d * 1.55
                sl_p = e * (1 - sl_d)
                tp_p = e * (1 + tp_d)
                gan = None
                for lag in range(1, 33):
                    t = i + lag
                    if t >= N:
                        break
                    if lows[t] <= sl_p:
                        gan = False
                        break
                    if highs[t] >= tp_p:
                        gan = True
                        break
                if gan is None:
                    t_end = min(i + 32, N - 1)
                    pnl = (closes[t_end] - e) / e
                    gan = pnl > 0
                else:
                    pnl = tp_d if gan else -sl_d
                trades.append({"ganador": gan, "pnl_norm": pnl, "idx": i})
            return trades

        trades = []
        for s in signal_list:
            r = simular_stop(
                highs, lows, closes, s["idx"],
                k=cfg["k"], ATR_ref_dec=ATR_REF_DEC,
                timeout=cfg["timeout"], v_norm_val=s["v_norm"],
                vel_max=cfg["vel"], skew_min=cfg["skew"],
                sl_k=cfg["sl_k"], tp_rr=cfg["tp_rr"],
            )
            if r:
                trades.append(r)
        return trades

    # ====================================================================
    # TEST 1: Walk-forward (mitad train / mitad test)
    # ====================================================================
    print("=" * 72)
    print("  TEST 1 — WALK-FORWARD (train primera mitad / test segunda mitad)")
    print("=" * 72)

    mid = len(senales) // 2
    train_s = senales[:mid]
    test_s = senales[mid:]
    print(f"\n  Train: senales 0-{mid-1} ({len(train_s)})")
    print(f"  Test:  senales {mid}-{len(senales)-1} ({len(test_s)})")

    print(f"\n  {'Config':<45} {'Split':>6} {'N':>5} {'WR%':>6} {'RR':>6} {'E_norm':>9}")
    print("  " + "-" * 82)

    for name, cfg in configs:
        for split_name, split_data in [("TRAIN", train_s), ("TEST", test_s), ("FULL", senales)]:
            trades = run_config(cfg, split_data)
            m = metrics(trades)
            print(f"  {name:<45} {split_name:>6} {m['n']:>5} "
                  f"{m['wr']*100:>5.1f}% {m['rr']:>5.3f}x {m['enorm']:>+8.5f}")
        print()

    # ====================================================================
    # TEST 2: Estabilidad temporal (3 ventanas)
    # ====================================================================
    print("=" * 72)
    print("  TEST 2 — ESTABILIDAD TEMPORAL (3 ventanas)")
    print("=" * 72)

    third = len(senales) // 3
    windows = [
        ("W1 (old)", senales[:third]),
        ("W2 (mid)", senales[third:2*third]),
        ("W3 (new)", senales[2*third:]),
    ]

    print(f"\n  {'Config':<45} {'Window':>8} {'N':>5} {'WR%':>6} {'E_norm':>9}")
    print("  " + "-" * 78)

    for name, cfg in configs:
        for wname, wdata in windows:
            trades = run_config(cfg, wdata)
            m = metrics(trades)
            print(f"  {name:<45} {wname:>8} {m['n']:>5} "
                  f"{m['wr']*100:>5.1f}% {m['enorm']:>+8.5f}")
        print()

    # ====================================================================
    # TEST 3: Bootstrap intervalo de confianza (10,000 resamples)
    # ====================================================================
    print("=" * 72)
    print("  TEST 3 — BOOTSTRAP E_norm (10,000 resamples)")
    print("=" * 72)

    for name, cfg in configs:
        trades = run_config(cfg, senales)
        if len(trades) < 5:
            print(f"\n  {name}: N={len(trades)} — sin datos para bootstrap")
            continue

        pnls = np.array([t["pnl_norm"] for t in trades])
        gans = np.array([t["ganador"] for t in trades])

        rng = np.random.default_rng(42)
        n_boot = 10_000
        enorms = np.zeros(n_boot)

        for b in range(n_boot):
            idx = rng.choice(len(pnls), size=len(pnls), replace=True)
            wr_b = gans[idx].mean()
            w_b = pnls[idx][gans[idx]].mean() if gans[idx].any() else 0
            l_b = np.abs(pnls[idx][~gans[idx]]).mean() if (~gans[idx]).any() else 0.001
            rr_b = w_b / l_b if l_b > 0 else 0
            num = wr_b * rr_b - (1 - wr_b)
            den = wr_b * rr_b + (1 - wr_b)
            enorms[b] = num / max(den, 1e-10)

        p5 = np.percentile(enorms, 5)
        p50 = np.percentile(enorms, 50)
        p95 = np.percentile(enorms, 95)
        prob_pos = (enorms > 0).mean()

        print(f"\n  {name}:")
        print(f"    N={len(trades)}  E_norm point={metrics(trades)['enorm']:+.5f}")
        print(f"    Bootstrap CI90: [{p5:+.5f}, {p95:+.5f}]")
        print(f"    Mediana: {p50:+.5f}")
        print(f"    P(E_norm > 0): {prob_pos*100:.1f}%")

    # ====================================================================
    # TEST 4: Sensibilidad a skew_min (curva N vs E_norm)
    # ====================================================================
    print(f"\n{'='*72}")
    print("  TEST 4 — TRADE-OFF N vs E_norm (relajando skew)")
    print("=" * 72)
    print(f"\n  {'skew':>6} {'N':>5} {'WR%':>6} {'RR':>6} {'E_norm':>9} {'PnL%':>9} {'CI5%':>9} {'CI95%':>9}")
    print("  " + "-" * 68)

    for skew_v in [-1.0, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        cfg_test = {"k": 0.4, "vel": 1, "skew": skew_v, "sl_k": 2.5, "tp_rr": 1.2, "timeout": 5}
        trades = run_config(cfg_test, senales)
        m = metrics(trades)
        if m["n"] < 5:
            continue

        # Quick bootstrap
        pnls = np.array([t["pnl_norm"] for t in trades])
        gans = np.array([t["ganador"] for t in trades])
        rng = np.random.default_rng(42)
        enorms_b = []
        for _ in range(2000):
            idx = rng.choice(len(pnls), size=len(pnls), replace=True)
            wr_b = gans[idx].mean()
            w_b = pnls[idx][gans[idx]].mean() if gans[idx].any() else 0
            l_b = np.abs(pnls[idx][~gans[idx]]).mean() if (~gans[idx]).any() else 0.001
            rr_b = w_b / l_b if l_b > 0 else 0
            num = wr_b * rr_b - (1 - wr_b)
            den = wr_b * rr_b + (1 - wr_b)
            enorms_b.append(num / max(den, 1e-10))
        enorms_b = np.array(enorms_b)

        skew_str = "off" if skew_v < -0.5 else f"{skew_v:.1f}"
        print(f"  {skew_str:>6} {m['n']:>5} {m['wr']*100:>5.1f}% {m['rr']:>5.3f}x "
              f"{m['enorm']:>+8.5f} {m['pnl']:>+8.2f}% "
              f"{np.percentile(enorms_b, 5):>+8.5f} {np.percentile(enorms_b, 95):>+8.5f}")

    # ====================================================================
    # CONCLUSION
    # ====================================================================
    print(f"\n{'='*72}")
    print("  CONCLUSION")
    print("=" * 72)

    # Get final metrics for reporting
    trades_opt = run_config(OPT, senales)
    trades_relax = run_config(RELAX, senales)
    trades_loose = run_config(LOOSE, senales)
    trades_base = run_config(None, senales)

    m_o = metrics(trades_opt)
    m_r = metrics(trades_relax)
    m_l = metrics(trades_loose)
    m_b = metrics(trades_base)

    print(f"""
  Resumen:
    Baseline reactivo:    N={m_b['n']:>5}  E_norm={m_b['enorm']:+.5f}
    Stop optimo (sk=0.4): N={m_o['n']:>5}  E_norm={m_o['enorm']:+.5f}
    Stop relax (sk=0.3):  N={m_r['n']:>5}  E_norm={m_r['enorm']:+.5f}
    Stop loose (sk=0.0):  N={m_l['n']:>5}  E_norm={m_l['enorm']:+.5f}
""")


if __name__ == "__main__":
    main()
