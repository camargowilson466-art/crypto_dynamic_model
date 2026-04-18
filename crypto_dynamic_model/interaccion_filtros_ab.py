"""
interaccion_filtros_ab.py
=========================
Responde:
  1. delay==2 anade edge incremental sobre sigma>=1.33 & dur<=2?
  2. Dentro de los 234 trades filtrados, que perdidas son evitables?

FIX interaccion filtros A vs B — 2026-04-07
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


def calc_enorm_full(sub, label=""):
    """Metricas completas con walk-forward y bootstrap."""
    n = len(sub)
    if n < 10:
        return None

    wr = float(sub["ganador"].mean())
    w = sub.loc[sub["ganador"], "pnl_r"]
    l = sub.loc[~sub["ganador"], "pnl_r"].abs()
    if len(w) == 0 or len(l) == 0:
        return None
    rr = float(w.mean() / l.mean())
    num = wr * rr - (1 - wr)
    den = wr * rr + (1 - wr)
    enorm = num / max(den, 1e-10)

    # Walk-forward 3 ventanas (cronologico por idx)
    s = sub.sort_values("idx")
    t1 = n // 3
    t2 = 2 * n // 3
    ws = []
    for sl in [s.iloc[:t1], s.iloc[t1:t2], s.iloc[t2:]]:
        if len(sl) < 5:
            ws.append(None); continue
        wr_w = float(sl["ganador"].mean())
        ww = sl.loc[sl["ganador"], "pnl_r"]
        lw = sl.loc[~sl["ganador"], "pnl_r"].abs()
        if len(ww) == 0 or len(lw) == 0:
            ws.append(None); continue
        rr_w = float(ww.mean() / lw.mean())
        n_w = wr_w * rr_w - (1 - wr_w)
        d_w = wr_w * rr_w + (1 - wr_w)
        ws.append(round(n_w / max(d_w, 1e-10), 5))

    # Walk-forward train/test
    mid = n // 2
    s_tr, s_te = s.iloc[:mid], s.iloc[mid:]
    e_tr = e_te = None
    for part, tag in [(s_tr, "tr"), (s_te, "te")]:
        if len(part) < 5:
            continue
        wr_p = float(part["ganador"].mean())
        wp = part.loc[part["ganador"], "pnl_r"]
        lp = part.loc[~part["ganador"], "pnl_r"].abs()
        if len(wp) == 0 or len(lp) == 0:
            continue
        rr_p = float(wp.mean() / lp.mean())
        n_p = wr_p * rr_p - (1 - wr_p)
        d_p = wr_p * rr_p + (1 - wr_p)
        val = round(n_p / max(d_p, 1e-10), 5)
        if tag == "tr":
            e_tr = val
        else:
            e_te = val

    # Bootstrap CI90
    rng = np.random.default_rng(42)
    gans = sub["ganador"].values.astype(float)
    pnls = sub["pnl_r"].values
    boots = []
    for _ in range(5000):
        idx = rng.choice(n, size=n, replace=True)
        wr_b = gans[idx].mean()
        p_b = pnls[idx]
        w_b = p_b[p_b > 0]
        l_b = np.abs(p_b[p_b < 0])
        if len(w_b) == 0 or len(l_b) == 0:
            continue
        rr_b = w_b.mean() / l_b.mean()
        n_b = wr_b * rr_b - (1 - wr_b)
        d_b = wr_b * rr_b + (1 - wr_b)
        boots.append(n_b / max(d_b, 1e-10))
    boots = np.array(boots)
    ci_lo = float(np.percentile(boots, 5)) if len(boots) > 0 else -1
    ci_hi = float(np.percentile(boots, 95)) if len(boots) > 0 else -1

    return {
        "label": label, "n": n,
        "wr": round(wr, 4), "rr": round(rr, 3), "enorm": round(enorm, 5),
        "W1": ws[0], "W2": ws[1], "W3": ws[2],
        "train": e_tr, "test": e_te,
        "ci_lo": round(ci_lo, 5), "ci_hi": round(ci_hi, 5),
    }


def main():
    store = get_store()
    df = store.get_klines("PAXGUSDT", "15m", dias=2200)
    if df is None or len(df) < 1000:
        print("ERROR"); return

    N = len(df)
    print(f"PAXG: {N:,} velas ({N*15/60/24:.1f} dias)\n")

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

    # ── Generar dataset ───────────────────────────────────────────────────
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
        ci = closes[i]
        hi = highs[i]
        li = lows[i]
        ri = hi - li
        if ri <= 0:
            continue

        delay = 0
        pe = 0.0
        for lag in range(1, 3):
            t = i + lag
            if t >= N:
                break
            rl = closes[t] / ci - 1
            if -0.015 <= rl <= -0.001:
                delay = lag
                pe = closes[t]
                break
        if delay == 0:
            continue

        # Features
        atr_pre_20 = float(ATR_actual.iloc[i - 20:i].mean())
        atr_shock = float(ATR_actual.iloc[i])
        shock_speed = (ri / ci * 100) / max(ATR_REF, 1e-10)
        vol_pre = atr_pre_20 / max(ATR_REF, 1e-10)
        compression = atr_pre_20 / max(atr_shock, 1e-10)

        if i >= 96:
            media_96 = float(np.mean(closes[i - 96:i]))
            std_96 = float(np.std(closes[i - 96:i]))
            z_score = (ci - media_96) / max(std_96, 1e-10)
        else:
            z_score = 0.0

        shock_dur = 1
        for k in range(1, 8):
            t2 = i - k
            if t2 < 0:
                break
            if closes[t2] < closes[t2 + 1]:
                shock_dur = k + 1
            else:
                break

        vol_prev = volumes[i - 1] if i > 0 else volumes[i]
        vol_spike = volumes[i] / max(vol_prev, 1e-10)

        oi = float(df["open"].iloc[i])
        body_ratio = abs(ci - oi) / max(ri, 1e-10)
        upper_wick = (hi - max(oi, ci)) / max(ri, 1e-10)
        lower_wick = (min(oi, ci) - li) / max(ri, 1e-10)

        if i >= 4:
            ret_pre4 = (closes[i] / closes[i - 4] - 1) * 100
        else:
            ret_pre4 = 0.0

        if i >= 3:
            vol_avg_3 = float(np.mean(volumes[i - 3:i]))
            vol_ratio_3v = vol_avg_3 / max(float(vol_ref.iloc[i]), 1e-10)
        else:
            vol_ratio_3v = 1.0

        hora = utc_hour[i]

        # Sim
        sqrt_v = max(vn, 0.01) ** 0.5
        sl_d = 2.5 * sqrt_v * ATR_REF_DEC
        tp_d = sl_d * 1.5
        sl_p = pe * (1 - sl_d)
        tp_p = pe * (1 + tp_d)

        gan = None
        for lag in range(1, 33):
            t = i + delay + lag
            if t >= N:
                break
            if lows[t] <= sl_p:
                gan = False
                break
            if highs[t] >= tp_p:
                gan = True
                break
        if gan is None:
            gan = closes[min(i + delay + 32, N - 1)] > pe

        trades.append({
            "idx": i, "ganador": gan, "pnl_r": 1.5 if gan else -1.0,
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
            "hora_utc": hora,
        })

    dt = pd.DataFrame(trades)
    print(f"Trades: {len(dt)}  WR: {dt['ganador'].mean()*100:.1f}%\n")

    # ====================================================================
    # PASO 1 — COMPARACION FILTROS
    # ====================================================================
    print("=" * 110)
    print("  PASO 1 — COMPARACION DE FILTROS")
    print("=" * 110)

    mask_base = pd.Series(True, index=dt.index)
    mask_A = (dt["sigma_norm"] >= 1.33) & (dt["shock_duration"] <= 2)
    mask_delay2 = dt["activation_delay"] == 2
    mask_C = mask_A & mask_delay2

    configs = [
        (mask_base, "Baseline"),
        (mask_A, "A: sigma>=1.33 & dur<=2"),
        (mask_delay2, "delay==2 solo"),
        (mask_C, "C: A + delay==2"),
        # Variantes para ver si sigma o dur son redundantes con delay
        ((dt["sigma_norm"] >= 1.33) & mask_delay2, "sigma>=1.33 & delay==2"),
        ((dt["shock_duration"] <= 2) & mask_delay2, "dur<=2 & delay==2"),
    ]

    resultados = []
    def fmt_e(e):
        return f"{e:>+8.5f}" if e is not None else "     N/A"

    print(f"\n  {'Filtro':<35} {'N':>5} {'WR%':>6} {'E_norm':>9} "
          f"{'W1':>9} {'W2':>9} {'W3':>9} {'Train':>9} {'Test':>9} "
          f"{'CI5%':>9} {'CI95%':>9}")
    print("  " + "-" * 110)

    for mask, label in configs:
        sub = dt[mask]
        m = calc_enorm_full(sub, label)
        if m is None:
            print(f"  {label:<35} {len(sub):>5} N/A")
            continue
        resultados.append(m)
        print(f"  {m['label']:<35} {m['n']:>5} {m['wr']*100:>5.1f}% {fmt_e(m['enorm'])} "
              f"{fmt_e(m['W1'])} {fmt_e(m['W2'])} {fmt_e(m['W3'])} "
              f"{fmt_e(m['train'])} {fmt_e(m['test'])} "
              f"{fmt_e(m['ci_lo'])} {fmt_e(m['ci_hi'])}")

    # ====================================================================
    # PASO 2 — DELAY DENTRO DEL FILTRO A
    # ====================================================================
    print(f"\n{'='*110}")
    print("  PASO 2 — DELAY DENTRO DEL FILTRO A")
    print("=" * 110)

    sub_A = dt[mask_A]
    print(f"\n  Filtro A: N={len(sub_A)}\n")
    print(f"  {'Delay':>6} {'N':>5} {'Win':>5} {'Loss':>5} {'WR%':>6} {'E_norm':>9} {'CI5%':>9} {'CI95%':>9}")
    print("  " + "-" * 62)

    for d in [1, 2]:
        sub_d = sub_A[sub_A["activation_delay"] == d]
        m = calc_enorm_full(sub_d, f"delay={d}")
        if m:
            n_w = int(sub_d["ganador"].sum())
            n_l = len(sub_d) - n_w
            print(f"  {d:>6} {m['n']:>5} {n_w:>5} {n_l:>5} {m['wr']*100:>5.1f}% "
                  f"{fmt_e(m['enorm'])} {fmt_e(m['ci_lo'])} {fmt_e(m['ci_hi'])}")

    m_d1 = calc_enorm_full(sub_A[sub_A["activation_delay"] == 1])
    m_d2 = calc_enorm_full(sub_A[sub_A["activation_delay"] == 2])
    if m_d1 and m_d2:
        delta = m_d2["enorm"] - m_d1["enorm"]
        print(f"\n  Delta E_norm (delay=2 vs delay=1 dentro de A): {delta:+.5f}")
        if delta > 0.05:
            print(f"  -> delay==2 ANADE edge real dentro de A")
        elif delta > 0.02:
            print(f"  -> delay==2 anade edge marginal")
        else:
            print(f"  -> delay==2 NO anade edge significativo dentro de A")

    # ====================================================================
    # PASO 3 — PERDIDAS RESIDUALES EN FILTRO A
    # ====================================================================
    print(f"\n{'='*110}")
    print("  PASO 3 — PERDIDAS RESIDUALES EN FILTRO A")
    print("=" * 110)

    ganadores_A = sub_A[sub_A["ganador"]]
    perdedores_A = sub_A[~sub_A["ganador"]]
    print(f"\n  Filtro A: {len(sub_A)} trades")
    print(f"    Ganadores:  {len(ganadores_A)} ({len(ganadores_A)/len(sub_A)*100:.1f}%)")
    print(f"    Perdedores: {len(perdedores_A)} ({len(perdedores_A)/len(sub_A)*100:.1f}%)")

    features_check = [
        "v_norm", "vol_rel", "sigma_norm", "activation_delay",
        "shock_speed", "vol_pre", "compression", "z_score",
        "shock_duration", "vol_spike", "body_ratio", "upper_wick",
        "lower_wick", "ret_pre4", "vol_ratio_3v", "hora_utc",
    ]

    print(f"\n  {'Feature':<20} {'Gan (med)':>10} {'Perd (med)':>11} {'Separ':>8} {'Gan (p25)':>10} {'Perd (p75)':>11}")
    print("  " + "-" * 72)

    separaciones = {}
    for feat in features_check:
        if feat not in sub_A.columns:
            continue
        mg = float(ganadores_A[feat].median())
        mp = float(perdedores_A[feat].median())
        sg = float(sub_A[feat].std())
        sep = abs(mg - mp) / max(sg, 1e-10)
        separaciones[feat] = sep
        gp25 = float(ganadores_A[feat].quantile(0.25))
        pp75 = float(perdedores_A[feat].quantile(0.75))
        print(f"  {feat:<20} {mg:>10.4f} {mp:>11.4f} {sep:>8.4f} {gp25:>10.4f} {pp75:>11.4f}")

    top3 = sorted(separaciones, key=separaciones.get, reverse=True)[:3]
    print(f"\n  Top 3 features separadores: {top3}")

    # ====================================================================
    # PASO 4 — FILTRO ADICIONAL SOBRE PERDEDORES
    # ====================================================================
    print(f"\n{'='*110}")
    print("  PASO 4 — FILTRO ADICIONAL SOBRE FILTRO A")
    print("=" * 110)

    m_A = calc_enorm_full(sub_A, "Filtro A")
    e_A = m_A["enorm"] if m_A else 0

    print(f"\n  Filtro A base: N={len(sub_A)}  E_norm={e_A:+.5f}")
    print(f"  Umbral para anadir filtro: E > {e_A + 0.03:+.5f} con N >= 100\n")

    # Probar filtro adicional con cada top feature
    extras: list[dict] = []

    for feat in top3 + ["activation_delay", "hora_utc"]:
        col = sub_A[feat]
        # Probar varios thresholds
        for pct in [0.20, 0.33, 0.50, 0.66, 0.80]:
            th = float(col.quantile(pct))
            for op_label, mask_extra in [
                (f">={th:.3f}", col >= th),
                (f"<={th:.3f}", col <= th),
            ]:
                sub_e = sub_A[mask_extra]
                if len(sub_e) < 100:
                    continue
                m = calc_enorm_full(sub_e, f"A + {feat}{op_label}")
                if m is None:
                    continue
                extras.append(m)

    # Hora UTC por bloques
    for h_start, h_end in [(16, 23), (12, 23), (0, 11), (4, 19)]:
        mask_h = (sub_A["hora_utc"] >= h_start) & (sub_A["hora_utc"] <= h_end)
        sub_h = sub_A[mask_h]
        if len(sub_h) < 100:
            continue
        m = calc_enorm_full(sub_h, f"A + hora {h_start}-{h_end} UTC")
        if m:
            extras.append(m)

    # Sort and print
    extras_sorted = sorted(extras, key=lambda x: -x["enorm"])

    print(f"  {'Filtro adicional':<45} {'N':>5} {'WR%':>6} {'E_norm':>9} {'Train':>9} {'Test':>9} {'CI5%':>9}")
    print("  " + "-" * 92)

    for m in extras_sorted[:15]:
        print(f"  {m['label']:<45} {m['n']:>5} {m['wr']*100:>5.1f}% "
              f"{fmt_e(m['enorm'])} {fmt_e(m['train'])} {fmt_e(m['test'])} {fmt_e(m['ci_lo'])}")

    # ====================================================================
    # PASO 5 — RESUMEN FINAL
    # ====================================================================
    print(f"\n{'='*110}")
    print("  PASO 5 — RESUMEN FINAL Y DECISION")
    print("=" * 110)

    print(f"\n  {'Sistema':<45} {'N':>5} {'E_norm':>9} {'CI90':>22} {'W1/W2/W3':>28} {'Estable':>8}")
    print("  " + "-" * 116)

    for m in resultados:
        ci = f"[{m['ci_lo']:+.4f}, {m['ci_hi']:+.4f}]"
        ws = [m["W1"], m["W2"], m["W3"]]
        ws_str = "/".join(f"{w:+.3f}" if w is not None else "N/A" for w in ws)
        ws_valid = [w for w in ws if w is not None]
        estable = "OK" if ws_valid and min(ws_valid) > 0 else "WARN" if ws_valid else "?"
        print(f"  {m['label']:<45} {m['n']:>5} {fmt_e(m['enorm'])} {ci:>22} {ws_str:>28} {estable:>8}")

    # Decision
    print(f"\n  DECISION:\n")

    m_A_res = next((m for m in resultados if "A:" in m["label"]), None)
    m_C_res = next((m for m in resultados if "C:" in m["label"]), None)

    if m_A_res and m_C_res:
        delta_AC = m_C_res["enorm"] - m_A_res["enorm"]
        n_C_ok = m_C_res["n"] >= 150

        print(f"  Filtro A: N={m_A_res['n']}  E_norm={m_A_res['enorm']:+.5f}")
        print(f"  Filtro C: N={m_C_res['n']}  E_norm={m_C_res['enorm']:+.5f}")
        print(f"  Delta C-A: {delta_AC:+.5f}")
        print(f"  N_C >= 150: {n_C_ok}")

        if delta_AC > 0.03 and n_C_ok:
            print(f"\n  -> IMPLEMENTAR FILTRO C: sigma>=1.33 & dur<=2 & delay==2")
            print(f"     E_norm: {m_A_res['enorm']:+.5f} -> {m_C_res['enorm']:+.5f} (delta={delta_AC:+.5f})")
        elif delta_AC > 0.03 and not n_C_ok:
            print(f"\n  -> delay==2 mejora pero N={m_C_res['n']} < 150")
            print(f"     Mantener FILTRO A como principal")
            print(f"     delay==2 como filtro high-conviction opcional")
        else:
            print(f"\n  -> delay==2 NO anade edge incremental suficiente (delta={delta_AC:+.5f} < +0.03)")
            print(f"     MANTENER FILTRO A: sigma>=1.33 & dur<=2")

    # Mejor filtro adicional?
    if extras_sorted:
        best_extra = extras_sorted[0]
        delta_extra = best_extra["enorm"] - e_A
        if delta_extra > 0.03 and best_extra["n"] >= 100:
            print(f"\n  FILTRO ADICIONAL RECOMENDADO:")
            print(f"    {best_extra['label']}")
            print(f"    N={best_extra['n']}  E_norm={best_extra['enorm']:+.5f} (delta={delta_extra:+.5f})")
        else:
            print(f"\n  Sin filtro adicional rentable (mejor delta={delta_extra:+.5f}, N={best_extra['n']})")


if __name__ == "__main__":
    main()
