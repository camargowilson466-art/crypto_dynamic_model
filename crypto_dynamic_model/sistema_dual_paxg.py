"""
sistema_dual_paxg.py
====================
Valida el sistema dual base+premium para PAXG.

  Base    (Filtro A): risk = 1.0x
  Premium (Score>=3): risk = 2.0x  (premium C= base siempre)

FIX sistema dual base+premium — 2026-04-07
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


def ce(sub):
    if len(sub) < 5:
        return None, None, None
    wr = float(sub["ganador"].mean())
    w = sub.loc[sub["ganador"], "pnl_r"]
    l = sub.loc[~sub["ganador"], "pnl_r"].abs()
    if len(w) == 0 or len(l) == 0:
        return wr, 0.0, 0.0
    rr = float(w.mean() / l.mean())
    num = wr * rr - (1 - wr)
    den = wr * rr + (1 - wr)
    return wr, rr, num / max(den, 1e-10)


def simular_equity(df_sub, risk_base=0.01, risk_premium=0.02, capital_ini=1000.0):
    capital = capital_ini
    equity = [capital]
    peak = capital
    drawdowns = []
    pnls_r = []

    for _, row in df_sub.sort_values("idx").iterrows():
        tier = row.get("tier", "base")
        risk = risk_premium if tier == "premium" else risk_base
        pnl_dollar = capital * risk * row["pnl_r"]
        capital += pnl_dollar
        pnls_r.append(row["pnl_r"] * risk)
        equity.append(capital)
        if capital > peak:
            peak = capital
        dd = (peak - capital) / peak if peak > 0 else 0
        drawdowns.append(dd)

    pnl_total = capital - capital_ini
    pnl_pct = pnl_total / capital_ini * 100
    max_dd = max(drawdowns) if drawdowns else 0
    max_dd_pct = max_dd * 100
    pnls_arr = np.array(pnls_r)
    sharpe = (pnls_arr.mean() / max(pnls_arr.std(), 1e-10) * np.sqrt(len(pnls_arr))) if len(pnls_arr) > 1 else 0
    vol = pnls_arr.std() * 100 if len(pnls_arr) > 1 else 0
    calmar = pnl_pct / max(max_dd_pct, 0.001)

    return {
        "equity": equity,
        "pnl_dollar": round(pnl_total, 4),
        "pnl_pct": round(pnl_pct, 4),
        "max_dd_pct": round(max_dd_pct, 4),
        "sharpe": round(sharpe, 4),
        "vol_per_trade": round(vol, 5),
        "n_trades": len(df_sub),
        "calmar": round(calmar, 4),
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
        if i - last_s < 16: continue
        if utc_hour[i] in BLOCKED_H: continue
        vn = float(v_norm.iloc[i])
        voln = float(vol_norm_s.iloc[i])
        sn = float(sigma_norm.iloc[i])
        ret = float(retornos.iloc[i])
        if voln < 3.0 or sn < 1.0 or vn < 2.0 or vn > V_MAX or ret <= 0: continue
        last_s = i
        ci, hi, li = closes[i], highs[i], lows[i]
        ri = hi - li
        if ri <= 0: continue

        delay = 0; pe = 0.0
        for lag in range(1, 3):
            t = i + lag
            if t >= N: break
            rl = closes[t] / ci - 1
            if -0.015 <= rl <= -0.001:
                delay = lag; pe = closes[t]; break
        if delay == 0: continue

        oi = float(df["open"].iloc[i])
        upper_wick = (hi - max(oi, ci)) / ri
        shock_dur = 1
        for k in range(1, 8):
            t2 = i - k
            if t2 < 0: break
            if closes[t2] < closes[t2 + 1]: shock_dur = k + 1
            else: break
        hora = utc_hour[i]

        # Score
        score = 0
        if sn >= 1.33 and shock_dur <= 2: score += 1
        if hora >= 16: score += 1
        if delay == 2: score += 1
        if upper_wick <= 0.10: score += 1

        sqrt_v = max(vn, 0.01) ** 0.5
        sl_d = 2.5 * sqrt_v * ATR_REF_DEC; tp_d = sl_d * 1.5
        sl_p = pe * (1 - sl_d); tp_p = pe * (1 + tp_d)
        gan = None
        for lag in range(1, 33):
            t = i + delay + lag
            if t >= N: break
            if lows[t] <= sl_p: gan = False; break
            if highs[t] >= tp_p: gan = True; break
        if gan is None: gan = closes[min(i + delay + 32, N - 1)] > pe

        trades.append({
            "idx": i, "ganador": gan, "pnl_r": 1.5 if gan else -1.0,
            "sigma_norm": round(sn, 4), "shock_duration": shock_dur,
            "upper_wick": round(upper_wick, 4), "hora_utc": hora,
            "activation_delay": delay, "score": score,
        })

    dt = pd.DataFrame(trades)
    print(f"Trades: {len(dt)}  WR: {dt['ganador'].mean()*100:.1f}%\n")

    # ── Mascaras ──────────────────────────────────────────────────────────
    filtro_A = (dt["sigma_norm"] >= 1.33) & (dt["shock_duration"] <= 2)
    premium_raw = dt["score"] >= 3

    # ====================================================================
    # PASO 1 — TEST DE LEAKAGE
    # ====================================================================
    print("=" * 80)
    print("  PASO 1 — TEST DE LEAKAGE (OBLIGATORIO)")
    print("=" * 80)

    total_premium = int(premium_raw.sum())
    premium_dentro_A = int((premium_raw & filtro_A).sum())
    premium_fuera_A = int((premium_raw & ~filtro_A).sum())
    ratio_contenido = premium_dentro_A / max(total_premium, 1)

    print(f"\n  Filtro A (base):          {int(filtro_A.sum()):>6} trades")
    print(f"  Score >= 3 (premium raw): {total_premium:>6} trades")
    print(f"  Premium dentro de A:      {premium_dentro_A:>6} trades")
    print(f"  Premium FUERA de A:       {premium_fuera_A:>6} trades")
    print(f"  Ratio contenido:          {ratio_contenido:.4f}")

    if ratio_contenido >= 0.95:
        print(f"\n  SIN LEAKAGE — sistema jerarquico limpio")
    elif ratio_contenido >= 0.80:
        print(f"\n  CONTAMINACION PARCIAL — restringir premium a A")
    else:
        print(f"\n  LEAKAGE GRAVE — sistema dual invalido como esta definido")

    # Siempre forzar premium C= filtro_A
    premium = premium_raw & filtro_A
    base_only = filtro_A & ~premium

    print(f"\n  Sistema dual forzado (premium C= A):")
    print(f"    Base (A - premium):   {int(base_only.sum()):>6} trades")
    print(f"    Premium (S>=3 & A):   {int(premium.sum()):>6} trades")
    print(f"    Total A:              {int(filtro_A.sum()):>6} trades")
    print(f"    Suma OK:              {base_only.sum() + premium.sum() == filtro_A.sum()}")

    # Verificar E_norm por tier
    sub_base = dt[base_only]
    sub_prem = dt[premium]
    sub_A = dt[filtro_A]

    _, _, e_base_only = ce(sub_base)
    _, _, e_prem = ce(sub_prem)
    _, _, e_A = ce(sub_A)

    print(f"\n  E_norm por tier:")
    print(f"    Base only:  N={len(sub_base):>4}  E={e_base_only:+.5f}" if e_base_only is not None else f"    Base only:  N={len(sub_base):>4}  N/A")
    print(f"    Premium:    N={len(sub_prem):>4}  E={e_prem:+.5f}" if e_prem is not None else f"    Premium:    N={len(sub_prem):>4}  N/A")
    print(f"    Full A:     N={len(sub_A):>4}  E={e_A:+.5f}" if e_A is not None else f"    Full A:     N={len(sub_A):>4}  N/A")

    if e_prem is not None and e_base_only is not None:
        print(f"    Premium vs base delta: {e_prem - e_base_only:+.5f}")

    # ====================================================================
    # PASO 2 — SIMULACION DE EQUITY
    # ====================================================================
    print(f"\n{'='*80}")
    print("  PASO 2 — SIMULACION DE EQUITY")
    print("=" * 80)

    # Preparar datasets con tier
    df_baseline = dt.copy()
    df_baseline["tier"] = "base"

    df_A_flat = dt[filtro_A].copy()
    df_A_flat["tier"] = "base"

    df_dual = dt[filtro_A].copy()
    df_dual["tier"] = np.where(premium[filtro_A].values, "premium", "base")

    configs = [
        (df_baseline, 0.01, 0.01, "Baseline (sin filtro, 1.0x)"),
        (df_A_flat,   0.01, 0.01, "Filtro A plano (1.0x)"),
        (df_dual,     0.01, 0.015, "Dual: base=1.0x premium=1.5x"),
        (df_dual,     0.01, 0.02,  "Dual: base=1.0x premium=2.0x"),
        (df_dual,     0.01, 0.025, "Dual: base=1.0x premium=2.5x"),
        (df_dual,     0.01, 0.03,  "Dual: base=1.0x premium=3.0x"),
    ]

    print(f"\n  {'Sistema':<42} {'N':>5} {'PnL%':>8} {'MaxDD%':>8} {'Sharpe':>8} {'Calmar':>8} {'Vol/tr':>8}")
    print("  " + "-" * 82)

    resultados = []
    for df_s, rb, rp, label in configs:
        m = simular_equity(df_s, rb, rp)
        m["label"] = label
        m["risk_base"] = rb
        m["risk_premium"] = rp
        resultados.append(m)
        print(f"  {label:<42} {m['n_trades']:>5} {m['pnl_pct']:>+8.4f} "
              f"{m['max_dd_pct']:>8.4f} {m['sharpe']:>8.4f} {m['calmar']:>8.4f} {m['vol_per_trade']:>8.5f}")

    # ====================================================================
    # PASO 3 — WALK-FORWARD
    # ====================================================================
    print(f"\n{'='*80}")
    print("  PASO 3 — WALK-FORWARD (70/30 cronologico)")
    print("=" * 80)

    for df_s, rb, rp, label in [
        (df_A_flat, 0.01, 0.01, "Filtro A plano"),
        (df_dual, 0.01, 0.02, "Dual 2.0x"),
        (df_dual, 0.01, 0.015, "Dual 1.5x"),
    ]:
        s = df_s.sort_values("idx")
        n_tr = int(len(s) * 0.7)
        train, test = s.iloc[:n_tr], s.iloc[n_tr:]
        m_tr = simular_equity(train, rb, rp)
        m_te = simular_equity(test, rb, rp)

        deg_sharpe = m_te["sharpe"] - m_tr["sharpe"]
        deg_calmar = m_te["calmar"] - m_tr["calmar"]

        print(f"\n  {label}:")
        print(f"    Train ({len(train):>3}): PnL={m_tr['pnl_pct']:>+8.4f}%  "
              f"MaxDD={m_tr['max_dd_pct']:>6.4f}%  Sharpe={m_tr['sharpe']:>7.4f}  Calmar={m_tr['calmar']:>7.4f}")
        print(f"    Test  ({len(test):>3}): PnL={m_te['pnl_pct']:>+8.4f}%  "
              f"MaxDD={m_te['max_dd_pct']:>6.4f}%  Sharpe={m_te['sharpe']:>7.4f}  Calmar={m_te['calmar']:>7.4f}")
        print(f"    Degradacion Sharpe: {deg_sharpe:+.4f}  "
              f"Calmar: {deg_calmar:+.4f}  "
              f"{'OK' if deg_sharpe > -1.0 else 'ALERTA'}")

    # ====================================================================
    # PASO 4 — ANALISIS DE DRAWDOWN PREMIUM
    # ====================================================================
    print(f"\n{'='*80}")
    print("  PASO 4 — IMPACTO DEL PREMIUM SOBRE DRAWDOWN")
    print("=" * 80)

    m_flat = simular_equity(df_A_flat, 0.01, 0.01)

    print(f"\n  {'Metrica':<20} {'A plano':>10} ", end="")
    for _, _, rp, label in configs[2:]:
        print(f" {label.split('=')[-1].strip(')'):>8}", end="")
    print()
    print("  " + "-" * (32 + 9 * len(configs[2:])))

    for metric, key in [("PnL%", "pnl_pct"), ("MaxDD%", "max_dd_pct"),
                         ("Sharpe", "sharpe"), ("Calmar", "calmar")]:
        row = f"  {metric:<20} {m_flat[key]:>10.4f} "
        for r in resultados[2:]:
            row += f" {r[key]:>8.4f}"
        print(row)

    # Delta vs plano
    print(f"\n  Deltas vs Filtro A plano:")
    for r in resultados[2:]:
        dd_add = r["max_dd_pct"] - m_flat["max_dd_pct"]
        pnl_add = r["pnl_pct"] - m_flat["pnl_pct"]
        calmar_add = r["calmar"] - m_flat["calmar"]
        ratio_rr = pnl_add / max(dd_add, 0.0001) if dd_add > 0 else float('inf')
        print(f"    {r['label']:<42}")
        print(f"      PnL add: {pnl_add:+.4f}%  DD add: {dd_add:+.4f}%  "
              f"Calmar delta: {calmar_add:+.4f}  Retorno/DD: {ratio_rr:.2f}x")

    # ====================================================================
    # PASO 5 — ESTABILIDAD TEMPORAL (3 ventanas)
    # ====================================================================
    print(f"\n{'='*80}")
    print("  PASO 5 — ESTABILIDAD TEMPORAL (3 ventanas)")
    print("=" * 80)

    for df_s, rb, rp, label in [
        (df_A_flat, 0.01, 0.01, "A plano"),
        (df_dual, 0.01, 0.02, "Dual 2.0x"),
    ]:
        s = df_s.sort_values("idx")
        n3 = len(s) // 3
        windows = [("W1", s.iloc[:n3]), ("W2", s.iloc[n3:2*n3]), ("W3", s.iloc[2*n3:])]
        print(f"\n  {label}:")
        print(f"    {'Window':>8} {'N':>5} {'PnL%':>8} {'MaxDD%':>8} {'Sharpe':>8} {'Calmar':>8}")
        print("    " + "-" * 45)
        for wname, wsub in windows:
            m = simular_equity(wsub, rb, rp)
            print(f"    {wname:>8} {m['n_trades']:>5} {m['pnl_pct']:>+8.4f} "
                  f"{m['max_dd_pct']:>8.4f} {m['sharpe']:>8.4f} {m['calmar']:>8.4f}")

    # ====================================================================
    # PASO 6 — DECISION FINAL
    # ====================================================================
    print(f"\n{'='*80}")
    print("  PASO 6 — DECISION FINAL")
    print("=" * 80)

    # Criterio: Calmar del dual vs plano
    m_A_plano = resultados[1]
    m_dual_2x = resultados[3]  # 2.0x

    print(f"\n  Filtro A plano:   Calmar={m_A_plano['calmar']:>8.4f}  "
          f"Sharpe={m_A_plano['sharpe']:>8.4f}  MaxDD={m_A_plano['max_dd_pct']:>6.4f}%")
    print(f"  Dual 2.0x:        Calmar={m_dual_2x['calmar']:>8.4f}  "
          f"Sharpe={m_dual_2x['sharpe']:>8.4f}  MaxDD={m_dual_2x['max_dd_pct']:>6.4f}%")

    calmar_delta = m_dual_2x["calmar"] - m_A_plano["calmar"]
    sharpe_delta = m_dual_2x["sharpe"] - m_A_plano["sharpe"]
    dd_ratio = m_dual_2x["max_dd_pct"] / max(m_A_plano["max_dd_pct"], 0.001)

    print(f"\n  Calmar delta: {calmar_delta:+.4f}")
    print(f"  Sharpe delta: {sharpe_delta:+.4f}")
    print(f"  DD ratio: {dd_ratio:.4f}x")

    # Encontrar la mejor configuracion dual por Calmar
    best_dual = max(resultados[2:], key=lambda x: x["calmar"])

    print(f"\n  Mejor configuracion dual (por Calmar): {best_dual['label']}")
    print(f"    Calmar={best_dual['calmar']:.4f}  Sharpe={best_dual['sharpe']:.4f}  "
          f"MaxDD={best_dual['max_dd_pct']:.4f}%  PnL={best_dual['pnl_pct']:+.4f}%")

    if best_dual["calmar"] > m_A_plano["calmar"] * 1.05:
        print(f"\n  -> IMPLEMENTAR sistema dual: {best_dual['label']}")
        print(f"     Calmar mejora {(best_dual['calmar'] / m_A_plano['calmar'] - 1)*100:.1f}% sobre plano")
        if dd_ratio > 2.0:
            print(f"     ALERTA: MaxDD del dual es {dd_ratio:.1f}x el plano — considerar reducir risk premium")
    elif best_dual["calmar"] > m_A_plano["calmar"]:
        print(f"\n  -> MEJORA MARGINAL ({(best_dual['calmar'] / max(m_A_plano['calmar'], 0.001) - 1)*100:.1f}%)")
        print(f"     Implementar con cautela o mantener plano")
    else:
        print(f"\n  -> MANTENER FILTRO A PLANO")
        print(f"     El sistema dual no mejora el Calmar")

    # ── Parametros para calibration.json ──────────────────────────────────
    print(f"\n  Parametros para calibration.json:")
    result = {
        "version": "1.0",
        "fecha": "2026-04-07",
        "leakage_ratio": round(ratio_contenido, 4),
        "leakage_ok": ratio_contenido >= 0.95,
        "base": {
            "filtro": "sigma_norm>=1.33 & shock_dur<=2",
            "risk_factor": 1.0,
            "n": int(filtro_A.sum()),
            "e_norm": round(e_A, 5) if e_A else None,
        },
        "premium": {
            "filtro": "score>=3 AND filtro_A",
            "risk_factor": best_dual["risk_premium"] / 0.01,
            "n": int(premium.sum()),
            "e_norm": round(e_prem, 5) if e_prem else None,
        },
        "simulacion": {
            "filtro_A_calmar": m_A_plano["calmar"],
            "dual_calmar": best_dual["calmar"],
            "filtro_A_sharpe": m_A_plano["sharpe"],
            "dual_sharpe": best_dual["sharpe"],
            "mejor_config": best_dual["label"],
        },
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
