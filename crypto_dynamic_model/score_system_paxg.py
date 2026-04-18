"""
score_system_paxg.py
====================
Construye y valida el sistema de score para PAXG.

  score = componentes aditivos (0-4)
  risk  = base_risk * (1 + peso * (score - 1))

FIX score system PAXG — 2026-04-07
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


def bootstrap_ci(sub, n_boot=5000, seed=42, pnl_col="pnl_r"):
    rng = np.random.default_rng(seed)
    vals = sub[pnl_col].values
    gans = sub["ganador"].values.astype(float)
    boots = []
    for _ in range(n_boot):
        idx = rng.choice(len(vals), size=len(vals), replace=True)
        wr_b = gans[idx].mean()
        w_b = vals[idx][vals[idx] > 0]
        l_b = np.abs(vals[idx][vals[idx] < 0])
        if len(w_b) == 0 or len(l_b) == 0:
            continue
        rr_b = w_b.mean() / l_b.mean()
        n_b = wr_b * rr_b - (1 - wr_b)
        d_b = wr_b * rr_b + (1 - wr_b)
        boots.append(n_b / max(d_b, 1e-10))
    boots = np.array(boots)
    if len(boots) < 100:
        return -1, -1
    return float(np.percentile(boots, 5)), float(np.percentile(boots, 95))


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

    # ── Generar dataset completo ──────────────────────────────────────────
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
        if i >= 4: ret_pre4 = (closes[i] / closes[i-4] - 1) * 100
        else: ret_pre4 = 0.0
        hora = utc_hour[i]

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
            "v_norm": round(vn, 4), "vol_rel": round(voln, 4),
            "sigma_norm": round(sn, 4), "activation_delay": delay,
            "shock_duration": shock_dur, "upper_wick": round(upper_wick, 4),
            "ret_pre4": round(ret_pre4, 4), "hora_utc": hora,
        })

    dt = pd.DataFrame(trades)
    print(f"Trades: {len(dt)}  WR: {dt['ganador'].mean()*100:.1f}%")

    mask_A = (dt["sigma_norm"] >= 1.33) & (dt["shock_duration"] <= 2)
    sub_A = dt[mask_A].copy()
    print(f"Filtro A: N={len(sub_A)}  WR={sub_A['ganador'].mean()*100:.1f}%\n")

    # ====================================================================
    # PASO 1 — MONOTONIA DE UPPER_WICK
    # ====================================================================
    print("=" * 80)
    print("  PASO 1 — MONOTONIA DE UPPER_WICK")
    print("  upper_wick = (high - max(open,close)) / (high - low)")
    print("  0 = cierre en maximo, 1 = cierre en minimo")
    print("=" * 80)

    # Quintiles dentro de Filtro A
    uw = sub_A["upper_wick"]
    pcts = [0, 0.20, 0.40, 0.60, 0.80, 1.0]
    edges = [float(uw.quantile(p)) for p in pcts]

    print(f"\n  Percentiles UW: " + "  ".join(f"p{int(p*100)}={e:.3f}" for p, e in zip(pcts, edges)))
    print(f"\n  {'Bucket':>10} {'Rango':>18} {'N':>5} {'WR%':>6} {'E_norm':>9}")
    print("  " + "-" * 52)

    enorms_uw = []
    for j in range(len(edges) - 1):
        lo, hi_e = edges[j], edges[j + 1]
        if j == 0:
            mask = uw <= hi_e
        elif j == len(edges) - 2:
            mask = uw > lo
        else:
            mask = (uw > lo) & (uw <= hi_e)
        sub = sub_A[mask]
        wr, rr, e = ce(sub)
        enorms_uw.append(e)
        rng_str = f"({lo:.3f}, {hi_e:.3f}]"
        e_str = f"{e:+.5f}" if e is not None else "    N/A"
        print(f"  {'p'+str(int(pcts[j]*100))+'-'+str(int(pcts[j+1]*100)):>10} "
              f"{rng_str:>18} {len(sub):>5} {(wr or 0)*100:>5.1f}% {e_str:>9}")

    valid_uw = [e for e in enorms_uw if e is not None]
    if len(valid_uw) >= 3:
        mono_dec = all(valid_uw[i] >= valid_uw[i+1] for i in range(len(valid_uw)-1))
        spread = max(valid_uw) - min(valid_uw)
        print(f"\n  Monotonia decreciente (wick sube -> E baja): {'SI' if mono_dec else 'NO'}")
        print(f"  Spread: {spread:.5f}")

    # Tambien probar con 10 bins para ver si hay un cliff
    print(f"\n  --- Deciles (10 bins) ---")
    decile_edges = [float(uw.quantile(p/10)) for p in range(11)]
    print(f"  {'Decil':>6} {'Rango':>18} {'N':>5} {'WR%':>6} {'E_norm':>9}")
    print("  " + "-" * 48)
    for j in range(10):
        lo, hi_e = decile_edges[j], decile_edges[j+1]
        if j == 0:
            mask = uw <= hi_e
        elif j == 9:
            mask = uw > lo
        else:
            mask = (uw > lo) & (uw <= hi_e)
        sub = sub_A[mask]
        wr, rr, e = ce(sub)
        e_str = f"{e:+.5f}" if e is not None else "    N/A"
        print(f"  {'D'+str(j+1):>6} ({lo:.3f},{hi_e:.3f}] {len(sub):>5} {(wr or 0)*100:>5.1f}% {e_str}")

    # ====================================================================
    # PASO 2 — CONSTRUIR EL SCORE
    # ====================================================================
    print(f"\n{'='*80}")
    print("  PASO 2 — SCORE ADITIVO (0-4)")
    print("=" * 80)

    # Probar multiples umbrales de UW
    print(f"\n  --- Upper wick threshold scan ---")
    print(f"  {'UW_max':>7} {'N (UW<=th)':>11} {'WR%':>6} {'E_norm':>9}")
    print("  " + "-" * 38)
    for uw_th in [0.10, 0.15, 0.18, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]:
        sub_uw = sub_A[sub_A["upper_wick"] <= uw_th]
        if len(sub_uw) < 10: continue
        wr, rr, e = ce(sub_uw)
        e_str = f"{e:+.5f}" if e is not None else "    N/A"
        print(f"  {uw_th:>7.2f} {len(sub_uw):>11} {(wr or 0)*100:>5.1f}% {e_str}")

    # Determinar UW threshold adaptativo
    best_uw_e = -999
    best_uw_th = 0.20
    for uw_th in np.arange(0.05, 0.55, 0.05):
        sub_uw = sub_A[sub_A["upper_wick"] <= uw_th]
        if len(sub_uw) < 20: continue
        _, _, e = ce(sub_uw)
        if e is not None and e > best_uw_e:
            best_uw_e = e
            best_uw_th = round(uw_th, 2)

    print(f"\n  Mejor UW threshold: <= {best_uw_th} (E={best_uw_e:+.5f})")

    # Build score
    UW_MAX = best_uw_th

    def calc_score(row):
        s = 0
        if row["sigma_norm"] >= 1.33 and row["shock_duration"] <= 2:
            s += 1  # Componente base (filtro A)
        if row["hora_utc"] >= 16:
            s += 1  # Sesion NY+Asia
        if row["activation_delay"] == 2:
            s += 1  # Pullback confirmado
        if row["upper_wick"] <= UW_MAX:
            s += 1  # Presion compradora
        return s

    dt["score"] = dt.apply(calc_score, axis=1)

    print(f"\n  Distribucion score (todos los trades, N={len(dt)}):")
    for s in range(5):
        n_s = (dt["score"] == s).sum()
        print(f"    score={s}: {n_s} ({n_s/len(dt)*100:.1f}%)")

    df_scored = dt[dt["score"] >= 1].copy()
    print(f"\n  Trades con score >= 1: {len(df_scored)}")

    print(f"\n  {'Score':>6} {'N':>5} {'WR%':>6} {'E_norm':>9} {'CI5%':>9} {'CI95%':>9}")
    print("  " + "-" * 50)

    enorms_score = {}
    for s in sorted(df_scored["score"].unique()):
        sub = df_scored[df_scored["score"] == s]
        wr, rr, e = ce(sub)
        ci5, ci95 = bootstrap_ci(sub, n_boot=3000)
        enorms_score[s] = e
        e_str = f"{e:+.5f}" if e is not None else "    N/A"
        print(f"  {s:>6} {len(sub):>5} {(wr or 0)*100:>5.1f}% {e_str} "
              f"{ci5:>+9.5f} {ci95:>+9.5f}")

    # Monotonia check
    valid_sc = [(k, v) for k, v in sorted(enorms_score.items()) if v is not None]
    if len(valid_sc) >= 2:
        vals = [v for _, v in valid_sc]
        mono = all(vals[i] <= vals[i+1] for i in range(len(vals)-1))
        print(f"\n  Monotonia (score sube -> E sube): {'SI' if mono else 'NO'}")
        print(f"  Spread score 1 vs max: {max(vals) - vals[0]:+.5f}")

    # Acumulado >= score
    print(f"\n  {'Score>=':>8} {'N':>5} {'WR%':>6} {'E_norm':>9}")
    print("  " + "-" * 34)
    for s_min in [1, 2, 3, 4]:
        sub = df_scored[df_scored["score"] >= s_min]
        if len(sub) < 5: continue
        wr, rr, e = ce(sub)
        e_str = f"{e:+.5f}" if e is not None else "    N/A"
        print(f"  {'>= '+str(s_min):>8} {len(sub):>5} {(wr or 0)*100:>5.1f}% {e_str}")

    # ====================================================================
    # PASO 3 — CALIBRAR EL PESO
    # ====================================================================
    print(f"\n{'='*80}")
    print("  PASO 3 — CALIBRACION DEL PESO")
    print("  risk = base * (1 + peso * (score - 1))")
    print("=" * 80)

    # Walk-forward: 60% train / 40% test (cronologico)
    df_scored_sorted = df_scored.sort_values("idx")
    n_sc = len(df_scored_sorted)
    n_train = int(n_sc * 0.6)
    train = df_scored_sorted.iloc[:n_train]
    test = df_scored_sorted.iloc[n_train:]

    print(f"\n  Train: {len(train)} trades  |  Test: {len(test)} trades\n")

    def sim_pnl(sub, peso):
        pnl = 0.0
        for _, row in sub.iterrows():
            s = row["score"]
            risk = 1.0 + peso * max(s - 1, 0)
            pnl += row["pnl_r"] * risk
        return pnl

    def sim_pnl_enorm(sub, peso):
        """E_norm con ponderacion."""
        pnls = []
        for _, row in sub.iterrows():
            s = row["score"]
            risk = 1.0 + peso * max(s - 1, 0)
            pnls.append(row["pnl_r"] * risk)
        pnls = np.array(pnls)
        if len(pnls) < 5: return None
        w = pnls[pnls > 0]; l_abs = np.abs(pnls[pnls < 0])
        if len(w) == 0 or len(l_abs) == 0: return None
        wr = (pnls > 0).mean()
        rr = w.mean() / l_abs.mean()
        num = wr * rr - (1 - wr)
        den = wr * rr + (1 - wr)
        return num / max(den, 1e-10)

    print(f"  {'Peso':>6} {'PnL_train':>10} {'PnL_test':>10} {'E_train':>9} {'E_test':>9} {'PnL_total':>10}")
    print("  " + "-" * 58)

    best_peso = 0.0
    best_test_e = -999

    for peso in [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
        pnl_tr = sim_pnl(train, peso)
        pnl_te = sim_pnl(test, peso)
        e_tr = sim_pnl_enorm(train, peso)
        e_te = sim_pnl_enorm(test, peso)

        marker = ""
        if e_te is not None and e_te > best_test_e:
            best_test_e = e_te
            best_peso = peso
            marker = " <-"

        e_tr_s = f"{e_tr:+.5f}" if e_tr is not None else "    N/A"
        e_te_s = f"{e_te:+.5f}" if e_te is not None else "    N/A"
        print(f"  {peso:>6.2f} {pnl_tr:>+10.3f} {pnl_te:>+10.3f} {e_tr_s} {e_te_s} {pnl_tr+pnl_te:>+10.3f}{marker}")

    print(f"\n  Mejor peso (por E_test): {best_peso}")

    # ====================================================================
    # PASO 4 — COMPARACION FINAL
    # ====================================================================
    print(f"\n{'='*80}")
    print("  PASO 4 — COMPARACION FINAL")
    print("=" * 80)

    configs = [
        ("Baseline (sin filtro)", dt, 0.0, False),
        ("Filtro A (sigma>=1.33 & dur<=2)", sub_A, 0.0, False),
        (f"Score>=1 ponderado peso={best_peso}", df_scored, best_peso, True),
        ("Score >= 2 (sin ponderar)", df_scored[df_scored["score"] >= 2], 0.0, False),
        ("Score >= 3 (sin ponderar)", df_scored[df_scored["score"] >= 3], 0.0, False),
    ]

    print(f"\n  {'Sistema':<42} {'N':>5} {'WR%':>6} {'E_norm':>9} {'CI90':>22} {'Train':>9} {'Test':>9}")
    print("  " + "-" * 100)

    for label, sub, peso, pond in configs:
        if len(sub) < 10:
            print(f"  {label:<42} {len(sub):>5} N/A")
            continue

        if pond:
            # Weighted pnl
            pnls_w = []
            for _, row in sub.iterrows():
                s = row["score"]
                risk = 1.0 + peso * max(s - 1, 0)
                pnls_w.append(row["pnl_r"] * risk)
            sub = sub.copy()
            sub["pnl_w"] = pnls_w
            w_arr = np.array(pnls_w)
            wins_w = w_arr[w_arr > 0]; losses_w = np.abs(w_arr[w_arr < 0])
            wr = (w_arr > 0).mean()
            rr = wins_w.mean() / losses_w.mean() if len(losses_w) > 0 else 0
            num = wr*rr-(1-wr); den = wr*rr+(1-wr)
            e = num / max(den, 1e-10)
            # Bootstrap on weighted pnl
            ci5, ci95 = bootstrap_ci(sub.assign(ganador=w_arr > 0, pnl_r=w_arr), n_boot=3000)
        else:
            wr, rr, e = ce(sub)
            ci5, ci95 = bootstrap_ci(sub)

        # Walk-forward
        s_sorted = sub.sort_values("idx")
        mid = len(s_sorted) // 2
        s_tr, s_te = s_sorted.iloc[:mid], s_sorted.iloc[mid:]
        if pond:
            e_tr = sim_pnl_enorm(s_tr, peso)
            e_te = sim_pnl_enorm(s_te, peso)
        else:
            _, _, e_tr = ce(s_tr)
            _, _, e_te = ce(s_te)

        ci_str = f"[{ci5:+.4f}, {ci95:+.4f}]"
        e_str = f"{e:+.5f}" if e is not None else "    N/A"
        etr_s = f"{e_tr:+.5f}" if e_tr is not None else "    N/A"
        ete_s = f"{e_te:+.5f}" if e_te is not None else "    N/A"
        print(f"  {label:<42} {len(sub):>5} {(wr or 0)*100:>5.1f}% {e_str} {ci_str:>22} {etr_s} {ete_s}")

    # ====================================================================
    # PASO 5 — DECISION
    # ====================================================================
    print(f"\n{'='*80}")
    print("  PASO 5 — DECISION")
    print("=" * 80)

    e_A_base = ce(sub_A)[2]
    e_pond = sim_pnl_enorm(df_scored, best_peso)
    delta = (e_pond or 0) - (e_A_base or 0)

    print(f"\n  Filtro A plano:      E_norm = {e_A_base:+.5f}" if e_A_base else "  Filtro A: N/A")
    print(f"  Ponderado (peso={best_peso}): E_norm = {e_pond:+.5f}" if e_pond else "  Ponderado: N/A")
    print(f"  Delta:               {delta:+.5f}")

    if delta > 0.02:
        print(f"\n  -> IMPLEMENTAR ponderacion con peso={best_peso}")
        print(f"     Score aditivo (0-4), risk scaling por score")
    elif delta > 0.00:
        print(f"\n  -> MEJORA MARGINAL ({delta:+.5f})")
        print(f"     Implementar con precaucion o mantener filtro A plano")
    else:
        print(f"\n  -> PONDERACION NO MEJORA ({delta:+.5f})")
        print(f"     Mantener Filtro A con position sizing uniforme")

    # Score >= 2 como alternativa de filtro mas estricto?
    sub_s2 = df_scored[df_scored["score"] >= 2]
    if len(sub_s2) >= 50:
        _, _, e_s2 = ce(sub_s2)
        delta_s2 = (e_s2 or 0) - (e_A_base or 0)
        if e_s2 and delta_s2 > 0.03 and len(sub_s2) >= 100:
            print(f"\n  ALTERNATIVA: Score >= 2 como filtro estricto")
            print(f"    N={len(sub_s2)}  E_norm={e_s2:+.5f}  delta={delta_s2:+.5f}")

    # ── JSON output ───────────────────────────────────────────────────────
    print(f"\n  Parametros para calibration.json:")
    result = {
        "version": "1.0",
        "fecha": "2026-04-07",
        "UW_threshold": UW_MAX,
        "componentes": {
            "1_base": "sigma_norm>=1.33 & shock_duration<=2",
            "2_sesion": "hora_utc>=16",
            "3_delay": "activation_delay==2",
            "4_wick": f"upper_wick<={UW_MAX}",
        },
        "peso_optimo": best_peso,
        "e_filtroA": round(e_A_base, 5) if e_A_base else None,
        "e_ponderado": round(e_pond, 5) if e_pond else None,
        "delta": round(delta, 5),
        "n_filtroA": len(sub_A),
        "n_scored": len(df_scored),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
