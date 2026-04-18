"""
feature_engineering_ab.py
=========================
Encuentra las variables que separan Class A (ganadores) de Class B (perdedores).
Binning + thresholds simples. Sin ML complejo.

FIX feature engineering A vs B — 2026-04-07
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


def calc_enorm(sub):
    if len(sub) < 5:
        return None, None, None
    wr = float(sub["ganador"].mean())
    w = sub.loc[sub["ganador"], "pnl_r"]
    l = sub.loc[~sub["ganador"], "pnl_r"].abs()
    if len(w) == 0 or len(l) == 0:
        return wr, 0, 0
    rr = float(w.mean() / l.mean())
    num = wr * rr - (1 - wr)
    den = wr * rr + (1 - wr)
    return wr, rr, num / max(den, 1e-10)


def main():
    store = get_store()
    df = store.get_klines("PAXGUSDT", "15m", dias=2200)
    if df is None or len(df) < 1000:
        print("ERROR: Sin datos"); return

    N = len(df)
    print(f"PAXG: {N:,} velas ({N*15/60/24:.1f} dias)\n")

    with open(Path(_ROOT) / "calibration.json", encoding="utf-8") as f:
        cal = json.load(f)
    hcfg = cal["heston_oscillator"]["PAXGUSDT"]
    ATR_REF = hcfg["ATR_ref_pct"]
    ATR_REF_DEC = ATR_REF / 100
    BLOCKED_H = set(hcfg.get("blocked_hours_utc", [8, 13, 14]))
    V_MAX = hcfg.get("v_norm_max", 6.0)
    KAPPA = hcfg["kappa"]

    # ── Variables normalizadas ────────────────────────────────────────────
    retornos = df["close"].pct_change()
    v_actual = retornos.rolling(20).var() * 10_000
    v_ref = v_actual.rolling(500, min_periods=100).median()
    v_norm = (v_actual / (v_ref + 1e-10)).fillna(1.0)

    vol_ref = df["volume"].rolling(96).median()
    vol_norm_s = (df["volume"] / (vol_ref + 1e-10)).fillna(1.0)

    sigma_act = retornos.rolling(20).std()
    sigma_ref = retornos.rolling(500, min_periods=100).std()
    sigma_norm = (sigma_act / (sigma_ref + 1e-10)).fillna(1.0)

    ATR_actual = ((df["high"] - df["low"]) / df["close"]) * 100
    utc_hour = df.index.hour

    highs = df["high"].values.astype(np.float64)
    lows = df["low"].values.astype(np.float64)
    closes = df["close"].values.astype(np.float64)
    volumes = df["volume"].values.astype(np.float64)

    # ── Detectar senales + simular pullback ───────────────────────────────
    PULL_MIN = 0.001
    PULL_MAX = 0.015

    trades: list[dict] = []
    last_s = -20

    for i in range(500, N - 40):
        if i - last_s < 16:
            continue
        if utc_hour[i] in BLOCKED_H:
            continue
        vn = float(v_norm.iloc[i])
        voln = float(vol_norm_s.iloc[i])
        sn = float(sigma_norm.iloc[i])
        ret = float(retornos.iloc[i])
        if voln < 3.0 or sn < 1.0 or vn < 2.0 or vn > V_MAX or ret <= 0:
            continue
        last_s = i

        close_i = closes[i]
        high_i = highs[i]
        low_i = lows[i]
        rango_i = high_i - low_i
        if rango_i <= 0:
            continue

        # Pullback entry
        delay = 0
        precio_entry = 0.0
        for lag in range(1, 3):
            t = i + lag
            if t >= N:
                break
            ret_lag = closes[t] / close_i - 1
            if -PULL_MAX <= ret_lag <= -PULL_MIN:
                delay = lag
                precio_entry = closes[t]
                break
        if delay == 0:
            continue

        # ── FEATURES ──────────────────────────────────────────────────

        # F1: shock_speed = rango vela shock / ATR_ref
        shock_speed = (rango_i / close_i * 100) / max(ATR_REF, 1e-10)

        # F2: vol_pre = ATR promedio 20v previas / ATR_ref
        atr_pre_20 = float(ATR_actual.iloc[i - 20:i].mean())
        vol_pre = atr_pre_20 / max(ATR_REF, 1e-10)

        # F3: compression = ATR_pre / ATR_shock (>1 = venia comprimido)
        atr_shock = float(ATR_actual.iloc[i])
        compression = atr_pre_20 / max(atr_shock, 1e-10)

        # F4: z_score = (close - media_96) / std_96
        if i >= 96:
            media_96 = float(np.mean(closes[i - 96:i]))
            std_96 = float(np.std(closes[i - 96:i]))
            z_score = (close_i - media_96) / max(std_96, 1e-10)
        else:
            z_score = 0.0

        # F5: shock_duration = cuantas velas subio consecutivamente antes del shock
        shock_dur = 1
        for k in range(1, 8):
            t = i - k
            if t < 0:
                break
            if closes[t] < closes[t + 1]:
                shock_dur = k + 1
            else:
                break

        # F6: vol_spike = vol vela shock / vol vela anterior
        vol_prev = volumes[i - 1] if i > 0 else volumes[i]
        vol_spike = volumes[i] / max(vol_prev, 1e-10)

        # F7: body_ratio = |close - open| / rango (firmeza de la vela)
        open_i = float(df["open"].iloc[i])
        body_ratio = abs(close_i - open_i) / max(rango_i, 1e-10)

        # F8: upper_wick = (high - max(open,close)) / rango
        upper_wick = (high_i - max(open_i, close_i)) / max(rango_i, 1e-10)

        # F9: lower_wick = (min(open,close) - low) / rango
        lower_wick = (min(open_i, close_i) - low_i) / max(rango_i, 1e-10)

        # F10: ret_pre4 = retorno acumulado 4 velas antes del shock
        if i >= 4:
            ret_pre4 = (closes[i] / closes[i - 4] - 1) * 100
        else:
            ret_pre4 = 0.0

        # F11: vol_ratio_3v = volumen promedio 3v previas / vol_ref
        if i >= 3:
            vol_avg_3 = float(np.mean(volumes[i - 3:i]))
            vol_ratio_3v = vol_avg_3 / max(float(vol_ref.iloc[i]), 1e-10)
        else:
            vol_ratio_3v = 1.0

        # F12: hora UTC
        hora_utc = utc_hour[i]

        # ── SIMULAR RESULTADO ─────────────────────────────────────────
        sqrt_v = max(vn, 0.01) ** 0.5
        sl_dist = 2.5 * sqrt_v * ATR_REF_DEC
        tp_dist = sl_dist * 1.5
        sl_p = precio_entry * (1 - sl_dist)
        tp_p = precio_entry * (1 + tp_dist)

        ganador = None
        for lag in range(1, 33):
            t = i + delay + lag
            if t >= N:
                break
            if lows[t] <= sl_p:
                ganador = False
                break
            if highs[t] >= tp_p:
                ganador = True
                break
        if ganador is None:
            t_end = min(i + delay + 32, N - 1)
            ganador = closes[t_end] > precio_entry

        pnl_r = 1.5 if ganador else -1.0

        trades.append({
            "idx": i, "ganador": ganador, "pnl_r": pnl_r,
            "v_norm": round(vn, 4), "vol_rel": round(voln, 4),
            "sigma_norm": round(sn, 4), "activation_delay": delay,
            "shock_speed": round(shock_speed, 4),
            "vol_pre": round(vol_pre, 4),
            "compression": round(compression, 4),
            "z_score": round(z_score, 4),
            "shock_duration": shock_dur,
            "vol_spike": round(vol_spike, 4),
            "body_ratio": round(body_ratio, 4),
            "upper_wick": round(upper_wick, 4),
            "lower_wick": round(lower_wick, 4),
            "ret_pre4": round(ret_pre4, 4),
            "vol_ratio_3v": round(vol_ratio_3v, 4),
            "hora_utc": hora_utc,
        })

    dt = pd.DataFrame(trades)
    wr_base, rr_base, e_base = calc_enorm(dt)
    print(f"Trades: {len(dt)}")
    print(f"WR: {wr_base*100:.1f}%  RR: {rr_base:.3f}x  E_norm: {e_base:+.5f}")

    # ====================================================================
    # PASO 2 — ACTIVATION DELAY
    # ====================================================================
    print(f"\n{'='*70}")
    print("  PASO 2 — ACTIVATION_DELAY")
    print(f"{'='*70}\n")
    print(f"  {'delay':>6} {'N':>5} {'Win':>5} {'Loss':>5} {'WR%':>6} {'E_norm':>9}")
    print("  " + "-" * 42)
    for d in [1, 2]:
        sub = dt[dt["activation_delay"] == d]
        if len(sub) < 5:
            continue
        wr, rr, e = calc_enorm(sub)
        n_w = int(sub["ganador"].sum())
        n_l = len(sub) - n_w
        print(f"  {d:>6} {len(sub):>5} {n_w:>5} {n_l:>5} {wr*100:>5.1f}% {e:>+9.5f}")

    # ====================================================================
    # PASO 3 — BINNING DE TODOS LOS FEATURES
    # ====================================================================
    print(f"\n{'='*70}")
    print("  PASO 3 — BINNING (terciles) POR FEATURE")
    print(f"{'='*70}")

    features = [
        "shock_speed", "vol_pre", "compression", "z_score",
        "shock_duration", "v_norm", "vol_rel", "sigma_norm",
        "vol_spike", "body_ratio", "upper_wick", "lower_wick",
        "ret_pre4", "vol_ratio_3v",
    ]

    bin_results = []
    spreads = {}

    for feat in features:
        col = dt[feat].dropna()
        q33 = float(col.quantile(0.33))
        q66 = float(col.quantile(0.66))
        enorms_feat = []

        print(f"\n  {feat} (p33={q33:.4f}  p66={q66:.4f}):")
        print(f"    {'bucket':>8} {'N':>5} {'WR%':>6} {'RR':>6} {'E_norm':>9}")

        for label, mask in [
            ("low", dt[feat] <= q33),
            ("mid", (dt[feat] > q33) & (dt[feat] <= q66)),
            ("high", dt[feat] > q66),
        ]:
            sub = dt[mask]
            if len(sub) < 5:
                continue
            wr, rr, e = calc_enorm(sub)
            if e is None:
                continue
            enorms_feat.append(e)
            bin_results.append({
                "feature": feat, "bucket": label,
                "n": len(sub), "wr": wr, "rr": rr, "enorm": e,
            })
            print(f"    {label:>8} {len(sub):>5} {wr*100:>5.1f}% {rr:>5.2f}x {e:>+9.5f}")

        if len(enorms_feat) >= 2:
            spreads[feat] = max(enorms_feat) - min(enorms_feat)

    # ── Top features by spread ────────────────────────────────────────────
    sorted_spreads = sorted(spreads.items(), key=lambda x: -x[1])
    print(f"\n  Top features por spread E_norm (high-low):")
    for feat, sp in sorted_spreads[:8]:
        print(f"    {feat:<20} spread={sp:.5f}")

    # ====================================================================
    # PASO 3.5 — HORA UTC BINNING
    # ====================================================================
    print(f"\n{'='*70}")
    print("  PASO 3.5 — HORA UTC")
    print(f"{'='*70}\n")

    # Agrupar por bloques de 4h
    dt["hora_bloque"] = (dt["hora_utc"] // 4) * 4
    print(f"  {'Horas':>10} {'N':>5} {'WR%':>6} {'E_norm':>9}")
    print("  " + "-" * 36)
    for bloque in sorted(dt["hora_bloque"].unique()):
        sub = dt[dt["hora_bloque"] == bloque]
        if len(sub) < 5:
            continue
        wr, rr, e = calc_enorm(sub)
        if e is None:
            continue
        print(f"  {int(bloque):>2}-{int(bloque)+3:>2} UTC {len(sub):>5} {wr*100:>5.1f}% {e:>+9.5f}")

    # ====================================================================
    # PASO 4 — INTERSECCIONES TOP 2 FEATURES
    # ====================================================================
    print(f"\n{'='*70}")
    print("  PASO 4 — INTERSECCIONES TOP 2 FEATURES")
    print(f"{'='*70}")

    top2 = [s[0] for s in sorted_spreads[:2]]
    print(f"\n  Top 2: {top2[0]}, {top2[1]}")

    f1, f2 = top2[0], top2[1]
    q33_1, q66_1 = float(dt[f1].quantile(0.33)), float(dt[f1].quantile(0.66))
    q33_2, q66_2 = float(dt[f2].quantile(0.33)), float(dt[f2].quantile(0.66))

    print(f"\n  {f1} \\ {f2:>14}  {'low':>10} {'mid':>10} {'high':>10}")
    print("  " + "-" * 50)

    for b1, m1 in [("low", dt[f1] <= q33_1),
                    ("mid", (dt[f1] > q33_1) & (dt[f1] <= q66_1)),
                    ("high", dt[f1] > q66_1)]:
        row = f"  {b1:>5}  "
        for b2, m2 in [("low", dt[f2] <= q33_2),
                        ("mid", (dt[f2] > q33_2) & (dt[f2] <= q66_2)),
                        ("high", dt[f2] > q66_2)]:
            sub = dt[m1 & m2]
            if len(sub) < 5:
                row += f"  {'N<5':>8}"
                continue
            wr, rr, e = calc_enorm(sub)
            if e is None:
                row += f"  {'N/A':>8}"
            else:
                row += f"  {e:>+8.5f}"
        print(row)

    # ====================================================================
    # PASO 5 — BUSQUEDA DEL FILTRO OPTIMO
    # ====================================================================
    print(f"\n{'='*70}")
    print("  PASO 5 — FILTRO OPTIMO (1-2 condiciones, N>=100)")
    print(f"{'='*70}\n")

    filtros: list[dict] = []

    # Filtros de 1 condicion
    for feat in features:
        col = dt[feat]
        for pct in [0.20, 0.33, 0.50, 0.66, 0.80]:
            th = float(col.quantile(pct))
            for op, mask in [(">=", col >= th), ("<=", col <= th)]:
                sub = dt[mask]
                if len(sub) < 100:
                    continue
                wr, rr, e = calc_enorm(sub)
                if e is None:
                    continue
                filtros.append({
                    "filtro": f"{feat} {op} {th:.4f}",
                    "n": len(sub), "wr": wr, "rr": rr, "enorm": e,
                    "tipo": "1cond",
                })

    # Filtros de 2 condiciones (top 4 features)
    top4 = [s[0] for s in sorted_spreads[:4]]
    for i_f, f1 in enumerate(top4):
        for f2 in top4[i_f + 1:]:
            c1, c2 = dt[f1], dt[f2]
            for p1 in [0.33, 0.50, 0.66]:
                for p2 in [0.33, 0.50, 0.66]:
                    th1, th2 = float(c1.quantile(p1)), float(c2.quantile(p2))
                    for op1, m1 in [(">=", c1 >= th1), ("<=", c1 <= th1)]:
                        for op2, m2 in [(">=", c2 >= th2), ("<=", c2 <= th2)]:
                            sub = dt[m1 & m2]
                            if len(sub) < 100:
                                continue
                            wr, rr, e = calc_enorm(sub)
                            if e is None:
                                continue
                            filtros.append({
                                "filtro": f"{f1}{op1}{th1:.3f} & {f2}{op2}{th2:.3f}",
                                "n": len(sub), "wr": wr, "rr": rr, "enorm": e,
                                "tipo": "2cond",
                            })

    df_f = pd.DataFrame(filtros).sort_values("enorm", ascending=False).drop_duplicates("filtro")

    print(f"  {'Filtro':<55} {'N':>5} {'WR%':>6} {'RR':>6} {'E_norm':>9}")
    print("  " + "-" * 86)
    for _, r in df_f.head(20).iterrows():
        print(f"  {r['filtro']:<55} {r['n']:>5} {r['wr']*100:>5.1f}% "
              f"{r['rr']:>5.2f}x {r['enorm']:>+9.5f}")

    # ====================================================================
    # PASO 6 — COMPARACION FINAL
    # ====================================================================
    print(f"\n{'='*70}")
    print("  PASO 6 — COMPARACION FINAL")
    print(f"{'='*70}")

    best = df_f.iloc[0]
    delta = best["enorm"] - e_base

    print(f"\n  Baseline (sin filtro):")
    print(f"    N={len(dt)}  WR={wr_base*100:.1f}%  E_norm={e_base:+.5f}")
    print(f"\n  Mejor filtro:")
    print(f"    {best['filtro']}")
    print(f"    N={best['n']}  WR={best['wr']*100:.1f}%  E_norm={best['enorm']:+.5f}")
    print(f"    Delta E_norm: {delta:+.5f}")
    print(f"    Trades rechazados: {len(dt) - best['n']} ({(len(dt) - best['n'])/len(dt)*100:.1f}%)")

    if delta >= 0.02:
        print(f"\n  IMPLEMENTAR: delta={delta:+.5f} >= +0.02")
    else:
        print(f"\n  NO IMPLEMENTAR: delta={delta:+.5f} < +0.02")
        print(f"  El filtro no mejora suficiente sobre el baseline")

    # Show top 5 with N >= 200 for robustness
    big_n = df_f[df_f["n"] >= 200].head(5)
    if len(big_n) > 0:
        print(f"\n  Top 5 filtros con N >= 200 (robusto):")
        for _, r in big_n.iterrows():
            print(f"    {r['filtro']:<55} N={r['n']:>5} E={r['enorm']:>+.5f}")


if __name__ == "__main__":
    main()
