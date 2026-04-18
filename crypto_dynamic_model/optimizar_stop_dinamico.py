"""
optimizar_stop_dinamico.py
==========================
Grid search del stop-limit dinámico: entry = close + k * sqrt(v_norm) * ATR_ref * precio

Busca la combinación óptima de (k, vel_max, skew_min) que maximice E_norm
sobre las señales Heston reales de PAXGUSDT.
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


# ══════════════════════════════════════════════════════════════════════════════
# Simulador de stop dinámico
# ══════════════════════════════════════════════════════════════════════════════

def simular_stop_dinamico(
    highs         : np.ndarray,
    lows          : np.ndarray,
    closes        : np.ndarray,
    senal_idx     : int,
    k             : float,
    ATR_ref_dec   : float,    # ATR_ref_pct / 100
    timeout       : int,
    v_norm_val    : float,
    vel_max_velas : int   = 2,
    skew_min      : float = 0.0,
    sl_k          : float = 2.0,   # factor SL
    tp_rr         : float = 2.5,   # TP = sl_dist * tp_rr
    horizonte     : int   = 32,
) -> dict:
    """
    Simula una entrada con stop-limit dinámico en espacio normalizado.

    stop_dist_norm = k * sqrt(v_norm)
    stop_dist_precio = stop_dist_norm * ATR_ref_dec * precio_señal
    """
    N = len(closes)
    if senal_idx + timeout + horizonte >= N:
        return {"activado": False}

    precio_senal = closes[senal_idx]

    # Stop dinámico normalizado
    sqrt_v       = np.sqrt(max(v_norm_val, 0.01))
    stop_dist_n  = k * sqrt_v                         # adimensional
    stop_dist    = stop_dist_n * ATR_ref_dec           # fracción de precio
    precio_stop  = precio_senal * (1.0 + stop_dist)

    # Asimetría del shock en la vela de señal
    rango = highs[senal_idx] - lows[senal_idx]
    if rango > 1e-10:
        up_move   = highs[senal_idx] - closes[senal_idx]
        down_move = closes[senal_idx] - lows[senal_idx]
        skew = (up_move - down_move) / rango
    else:
        skew = 0.0

    if skew < skew_min:
        return {"activado": False, "razon": "skew"}

    # Buscar ruptura dentro del timeout
    vela_ruptura = 0
    for lag in range(1, timeout + 1):
        t = senal_idx + lag
        if t >= N:
            break
        if highs[t] >= precio_stop:
            vela_ruptura = lag
            break

    if vela_ruptura == 0:
        return {"activado": False, "razon": "timeout"}

    if vela_ruptura > vel_max_velas:
        return {"activado": False, "razon": "lento"}

    # ── Trade activado — calcular SL/TP ──────────────────────────────────
    sl_dist_n   = sl_k * sqrt_v                        # adimensional
    sl_dist     = sl_dist_n * ATR_ref_dec
    sl_precio   = precio_stop * (1.0 - sl_dist)

    tp_dist_n   = sl_dist_n * tp_rr
    tp_dist     = tp_dist_n * ATR_ref_dec
    tp_precio   = precio_stop * (1.0 + tp_dist)

    # Simular vela a vela (SL antes que TP si ambos se tocan)
    ganador = None
    t_exit  = 0
    for lag in range(1, horizonte + 1):
        t = senal_idx + vela_ruptura + lag
        if t >= N:
            break
        if lows[t] <= sl_precio:
            ganador = False
            t_exit = lag
            break
        if highs[t] >= tp_precio:
            ganador = True
            t_exit = lag
            break

    if ganador is None:
        # Cierre al final del horizonte
        t_end = min(senal_idx + vela_ruptura + horizonte, N - 1)
        pnl_abs = (closes[t_end] - precio_stop) / precio_stop
        ganador = pnl_abs > 0
        pnl_norm = pnl_abs
    else:
        pnl_norm = tp_dist if ganador else -sl_dist

    return {
        "activado":      True,
        "ganador":       ganador,
        "pnl_norm":      pnl_norm,
        "vela_ruptura":  vela_ruptura,
        "skew":          round(skew, 4),
        "stop_dist_pct": round(stop_dist * 100, 5),
        "sl_dist_pct":   round(sl_dist * 100, 5),
        "tp_dist_pct":   round(tp_dist * 100, 5),
        "v_norm":        round(v_norm_val, 3),
        "precio_entrada": round(precio_stop, 4),
        "t_exit":        t_exit,
    }


def calc_metrics(trades: list[dict]) -> dict:
    """Calcula WR, RR, E_norm desde lista de trades."""
    if len(trades) < 5:
        return {"n": len(trades), "wr": 0, "rr": 0, "enorm": -1, "pnl": 0}

    df_t = pd.DataFrame(trades)
    n    = len(df_t)
    wr   = float(df_t["ganador"].mean())

    wins   = df_t.loc[df_t["ganador"], "pnl_norm"]
    losses = df_t.loc[~df_t["ganador"], "pnl_norm"].abs()

    avg_w = float(wins.mean()) if len(wins) > 0 else 0
    avg_l = float(losses.mean()) if len(losses) > 0 else 0.001
    rr    = avg_w / avg_l if avg_l > 0 else 0

    # E_norm = (WR * RR - (1 - WR)) / (WR * RR + (1 - WR))
    num = wr * rr - (1 - wr)
    den = wr * rr + (1 - wr)
    enorm = num / max(den, 1e-10)

    pnl = float(df_t["pnl_norm"].sum()) * 100  # en %

    return {"n": n, "wr": round(wr, 4), "rr": round(rr, 3),
            "enorm": round(enorm, 5), "pnl": round(pnl, 2)}


# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    store = get_store()
    df = store.get_klines("PAXGUSDT", "15m", dias=2200)

    if df is None or len(df) < 1000:
        print("ERROR: Sin datos suficientes")
        return

    N    = len(df)
    dias = N * 15 / 60 / 24
    print(f"PAXG: {N:,} velas ({dias:.1f} dias)\n")

    # ── Cargar calibración real ───────────────────────────────────────────
    cal_path = Path(_ROOT) / "calibration.json"
    with open(cal_path, encoding="utf-8") as f:
        cal = json.load(f)

    hcfg       = cal["heston_oscillator"]["PAXGUSDT"]
    KAPPA      = hcfg["kappa"]             # 0.0476
    XI         = hcfg["xi"]                # 0.480871
    RHO        = hcfg["rho"]               # -0.189559
    ATR_REF    = hcfg["ATR_ref_pct"]       # 0.1423
    V_MAX      = hcfg.get("v_norm_max", 6.0)
    BLOCKED_H  = set(hcfg.get("blocked_hours_utc", [8, 13, 14]))

    ATR_REF_DEC = ATR_REF / 100.0

    TAU_DECAY     = 1.0 / KAPPA
    TIMEOUT_VELAS = max(4, int(0.25 * TAU_DECAY))

    print(f"Heston: kappa={KAPPA}, xi={XI}, ATR_ref={ATR_REF}%")
    print(f"tau_decay={TAU_DECAY:.1f}v, timeout={TIMEOUT_VELAS}v")
    print(f"Blocked hours: {sorted(BLOCKED_H)}")

    # ── Variables normalizadas ────────────────────────────────────────────
    retornos = df["close"].pct_change()
    v_actual = retornos.rolling(20).var() * 10_000
    v_ref    = v_actual.rolling(500, min_periods=100).median()
    v_norm   = (v_actual / (v_ref + 1e-10)).fillna(1.0)

    vol_ref  = df["volume"].rolling(96).median()
    vol_norm = (df["volume"] / (vol_ref + 1e-10)).fillna(1.0)

    sigma_act = retornos.rolling(20).std()
    sigma_ref = retornos.rolling(500, min_periods=100).std()
    sigma_norm = (sigma_act / (sigma_ref + 1e-10)).fillna(1.0)

    utc_hour = df.index.hour

    # ── Convertir a arrays numpy para velocidad ──────────────────────────
    highs  = df["high"].values.astype(np.float64)
    lows   = df["low"].values.astype(np.float64)
    closes = df["close"].values.astype(np.float64)

    # ── Detectar señales Heston (LONG only, filtered) ────────────────────
    VOL_MIN = 3.0
    SIG_MIN = 1.0
    V_MIN   = 2.0

    senales: list[dict] = []
    last_s = -20

    for i in range(500, N - 40):
        if i - last_s < 16:
            continue
        if utc_hour[i] in BLOCKED_H:
            continue

        vn   = float(v_norm.iloc[i])
        voln = float(vol_norm.iloc[i])
        sn   = float(sigma_norm.iloc[i])
        ret  = float(retornos.iloc[i])

        if voln < VOL_MIN or sn < SIG_MIN:
            continue
        if vn < V_MIN or vn > V_MAX:
            continue
        if ret <= 0:
            continue

        last_s = i
        senales.append({"idx": i, "v_norm": vn, "vol_norm": voln,
                         "sigma_norm": sn, "hour": utc_hour[i]})

    print(f"\nSenales Heston LONG: {len(senales)}")
    print(f"Frecuencia: 1 cada {N / max(len(senales), 1) * 15 / 60 / 24:.1f} dias")

    if len(senales) < 30:
        print("Demasiado pocas senales. Abortando.")
        return

    # ====================================================================
    # PASO 1 — BASELINE: Sistema actual (entrada al close)
    # ====================================================================
    print(f"\n{'='*70}")
    print("  PASO 1 — BASELINE (entrada reactiva al close)")
    print(f"{'='*70}")

    # SL/TP del sistema actual
    SL_FACT = 1.5   # sl_dist = SL_FACT * sqrt(v_norm) * ATR_ref_dec
    TP_RR   = 1.55  # tp = sl * TP_RR

    trades_baseline: list[dict] = []
    for s in senales:
        i  = s["idx"]
        vn = s["v_norm"]
        if i + 40 >= N:
            continue

        entrada = closes[i]
        sqrt_v  = np.sqrt(max(vn, 0.01))
        sl_dist = SL_FACT * sqrt_v * ATR_REF_DEC
        tp_dist = sl_dist * TP_RR

        sl_p = entrada * (1 - sl_dist)
        tp_p = entrada * (1 + tp_dist)

        ganador = None
        for lag in range(1, 33):
            t = i + lag
            if t >= N:
                break
            if lows[t] <= sl_p:
                ganador = False
                break
            if highs[t] >= tp_p:
                ganador = True
                break

        if ganador is None:
            t_end = min(i + 32, N - 1)
            pnl = (closes[t_end] - entrada) / entrada
            ganador = pnl > 0
            pnl_n = pnl
        else:
            pnl_n = tp_dist if ganador else -sl_dist

        trades_baseline.append({"ganador": ganador, "pnl_norm": pnl_n})

    m_base = calc_metrics(trades_baseline)
    print(f"\n  Baseline: N={m_base['n']}  WR={m_base['wr']*100:.1f}%  "
          f"RR={m_base['rr']:.3f}x  E_norm={m_base['enorm']:+.5f}  "
          f"PnL={m_base['pnl']:+.2f}%")

    # ====================================================================
    # PASO 2 — GRID SEARCH: k (factor del stop dinámico)
    # ====================================================================
    print(f"\n{'='*70}")
    print("  PASO 2 — GRID SEARCH k (stop_dist = k * sqrt(v_norm) * ATR_ref)")
    print(f"{'='*70}")
    print(f"\n  {'k':>6} {'N':>6} {'WR%':>7} {'RR':>7} "
          f"{'E_norm':>9} {'Stop%med':>9} {'PnL%':>9}")
    print("  " + "-" * 60)

    k_values = [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0]
    best_k_enorm = -999
    best_k = 0.5

    for k in k_values:
        trades = []
        for s in senales:
            res = simular_stop_dinamico(
                highs, lows, closes, s["idx"],
                k=k, ATR_ref_dec=ATR_REF_DEC,
                timeout=TIMEOUT_VELAS, v_norm_val=s["v_norm"],
                vel_max_velas=99,  # sin filtro vel para aislar efecto de k
                skew_min=-1.0,     # sin filtro skew
                sl_k=SL_FACT, tp_rr=TP_RR,
            )
            if res.get("activado"):
                trades.append(res)

        m = calc_metrics(trades)
        if m["n"] < 10:
            continue

        stop_med = np.median([t["stop_dist_pct"] for t in trades])
        marker = " <-" if m["enorm"] > best_k_enorm else ""
        if m["enorm"] > best_k_enorm:
            best_k_enorm = m["enorm"]
            best_k = k

        print(f"  {k:>6.2f} {m['n']:>6} {m['wr']*100:>6.1f}% {m['rr']:>6.3f}x "
              f"{m['enorm']:>+8.5f} {stop_med:>8.4f}% {m['pnl']:>+8.2f}%{marker}")

    print(f"\n  Mejor k = {best_k}  E_norm = {best_k_enorm:+.5f}")

    # ====================================================================
    # PASO 3 — GRID SEARCH: vel_max (velocidad de ruptura)
    # ====================================================================
    print(f"\n{'='*70}")
    print(f"  PASO 3 — GRID SEARCH vel_max (k={best_k})")
    print(f"{'='*70}")
    print(f"\n  {'vel':>6} {'N':>6} {'WR%':>7} {'RR':>7} "
          f"{'E_norm':>9} {'PnL%':>9}")
    print("  " + "-" * 50)

    best_vel = 99
    best_vel_enorm = -999

    for vel in [1, 2, 3, 4, 5, 99]:
        trades = []
        for s in senales:
            res = simular_stop_dinamico(
                highs, lows, closes, s["idx"],
                k=best_k, ATR_ref_dec=ATR_REF_DEC,
                timeout=TIMEOUT_VELAS, v_norm_val=s["v_norm"],
                vel_max_velas=vel, skew_min=-1.0,
                sl_k=SL_FACT, tp_rr=TP_RR,
            )
            if res.get("activado"):
                trades.append(res)

        m = calc_metrics(trades)
        if m["n"] < 10:
            continue

        marker = " <-" if m["enorm"] > best_vel_enorm else ""
        if m["enorm"] > best_vel_enorm:
            best_vel_enorm = m["enorm"]
            best_vel = vel

        vel_str = "all" if vel == 99 else str(vel)
        print(f"  {vel_str:>6} {m['n']:>6} {m['wr']*100:>6.1f}% {m['rr']:>6.3f}x "
              f"{m['enorm']:>+8.5f} {m['pnl']:>+8.2f}%{marker}")

    print(f"\n  Mejor vel_max = {best_vel}  E_norm = {best_vel_enorm:+.5f}")

    # ====================================================================
    # PASO 4 — GRID SEARCH: skew_min (asimetría)
    # ====================================================================
    print(f"\n{'='*70}")
    print(f"  PASO 4 — GRID SEARCH skew_min (k={best_k}, vel={best_vel})")
    print(f"{'='*70}")
    print(f"\n  {'skew':>8} {'N':>6} {'WR%':>7} {'RR':>7} "
          f"{'E_norm':>9} {'PnL%':>9}")
    print("  " + "-" * 52)

    best_skew = -1.0
    best_skew_enorm = -999

    for skew_val in [-1.0, 0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]:
        trades = []
        for s in senales:
            res = simular_stop_dinamico(
                highs, lows, closes, s["idx"],
                k=best_k, ATR_ref_dec=ATR_REF_DEC,
                timeout=TIMEOUT_VELAS, v_norm_val=s["v_norm"],
                vel_max_velas=best_vel, skew_min=skew_val,
                sl_k=SL_FACT, tp_rr=TP_RR,
            )
            if res.get("activado"):
                trades.append(res)

        m = calc_metrics(trades)
        if m["n"] < 10:
            continue

        skew_str = "off" if skew_val < -0.5 else f"{skew_val:.2f}"
        marker = " <-" if m["enorm"] > best_skew_enorm else ""
        if m["enorm"] > best_skew_enorm:
            best_skew_enorm = m["enorm"]
            best_skew = skew_val

        print(f"  {skew_str:>8} {m['n']:>6} {m['wr']*100:>6.1f}% {m['rr']:>6.3f}x "
              f"{m['enorm']:>+8.5f} {m['pnl']:>+8.2f}%{marker}")

    print(f"\n  Mejor skew_min = {best_skew}  E_norm = {best_skew_enorm:+.5f}")

    # ====================================================================
    # PASO 5 — GRID SEARCH: SL factor y TP RR
    # ====================================================================
    print(f"\n{'='*70}")
    print(f"  PASO 5 — GRID SEARCH SL/TP (k={best_k}, vel={best_vel}, skew={best_skew})")
    print(f"{'='*70}")
    print(f"\n  {'SL_k':>6} {'TP_rr':>6} {'N':>6} {'WR%':>7} {'RR':>7} "
          f"{'E_norm':>9} {'PnL%':>9}")
    print("  " + "-" * 58)

    best_sl_k = SL_FACT
    best_tp_rr = TP_RR
    best_sltp_enorm = -999

    for sl_k in [0.8, 1.0, 1.2, 1.5, 2.0, 2.5]:
        for tp_rr in [1.2, 1.5, 1.8, 2.0, 2.5, 3.0]:
            trades = []
            for s in senales:
                res = simular_stop_dinamico(
                    highs, lows, closes, s["idx"],
                    k=best_k, ATR_ref_dec=ATR_REF_DEC,
                    timeout=TIMEOUT_VELAS, v_norm_val=s["v_norm"],
                    vel_max_velas=best_vel, skew_min=best_skew,
                    sl_k=sl_k, tp_rr=tp_rr,
                )
                if res.get("activado"):
                    trades.append(res)

            m = calc_metrics(trades)
            if m["n"] < 20:
                continue

            if m["enorm"] > best_sltp_enorm:
                best_sltp_enorm = m["enorm"]
                best_sl_k = sl_k
                best_tp_rr = tp_rr
                print(f"  {sl_k:>6.1f} {tp_rr:>6.1f} {m['n']:>6} "
                      f"{m['wr']*100:>6.1f}% {m['rr']:>6.3f}x "
                      f"{m['enorm']:>+8.5f} {m['pnl']:>+8.2f}% <-")

    print(f"\n  Mejor SL_k={best_sl_k}, TP_rr={best_tp_rr}  E_norm={best_sltp_enorm:+.5f}")

    # ====================================================================
    # PASO 6 — INTERACCIÓN COMPLETA (top combinaciones)
    # ====================================================================
    print(f"\n{'='*70}")
    print("  PASO 6 — INTERACCION COMPLETA (k x vel x skew x SL x TP)")
    print(f"{'='*70}")

    # Buscar en vecindad del óptimo encontrado
    k_range    = [max(0.1, best_k - 0.2), best_k, best_k + 0.2]
    vel_range  = [max(1, best_vel - 1), best_vel, best_vel + 1] if best_vel < 99 else [1, 2, 3, 99]
    skew_range = [max(-1.0, best_skew - 0.1), best_skew, min(0.5, best_skew + 0.1)]
    sl_range   = [max(0.5, best_sl_k - 0.3), best_sl_k, best_sl_k + 0.3]
    tp_range   = [max(1.0, best_tp_rr - 0.3), best_tp_rr, best_tp_rr + 0.3]

    # Eliminar duplicados
    k_range    = sorted(set(round(x, 2) for x in k_range))
    vel_range  = sorted(set(int(x) for x in vel_range))
    skew_range = sorted(set(round(x, 2) for x in skew_range))
    sl_range   = sorted(set(round(x, 2) for x in sl_range))
    tp_range   = sorted(set(round(x, 2) for x in tp_range))

    combos = len(k_range) * len(vel_range) * len(skew_range) * len(sl_range) * len(tp_range)
    print(f"\n  Buscando en {combos} combinaciones (vecindad del optimo)...")

    best_final = {"enorm": -999}
    top_results: list[dict] = []

    for k in k_range:
        for vel in vel_range:
            for skew_v in skew_range:
                for sl_k in sl_range:
                    for tp_rr in tp_range:
                        trades = []
                        for s in senales:
                            res = simular_stop_dinamico(
                                highs, lows, closes, s["idx"],
                                k=k, ATR_ref_dec=ATR_REF_DEC,
                                timeout=TIMEOUT_VELAS, v_norm_val=s["v_norm"],
                                vel_max_velas=vel, skew_min=skew_v,
                                sl_k=sl_k, tp_rr=tp_rr,
                            )
                            if res.get("activado"):
                                trades.append(res)

                        m = calc_metrics(trades)
                        if m["n"] < 20:
                            continue

                        entry = {
                            "k": k, "vel": vel, "skew": skew_v,
                            "sl_k": sl_k, "tp_rr": tp_rr, **m,
                        }
                        top_results.append(entry)

                        if m["enorm"] > best_final.get("enorm", -999):
                            best_final = entry

    # Sort by E_norm and show top 10
    top_results.sort(key=lambda x: -x["enorm"])
    print(f"\n  Top 10 combinaciones:")
    print(f"  {'k':>5} {'vel':>4} {'skew':>6} {'SLk':>5} {'TPrr':>5} "
          f"{'N':>5} {'WR%':>6} {'RR':>6} {'E_norm':>9} {'PnL%':>9}")
    print("  " + "-" * 68)

    for r in top_results[:10]:
        print(f"  {r['k']:>5.2f} {r['vel']:>4} {r['skew']:>6.2f} "
              f"{r['sl_k']:>5.1f} {r['tp_rr']:>5.1f} "
              f"{r['n']:>5} {r['wr']*100:>5.1f}% {r['rr']:>5.3f}x "
              f"{r['enorm']:>+8.5f} {r['pnl']:>+8.2f}%")

    # ====================================================================
    # PASO 7 — TIMEOUT GRID
    # ====================================================================
    print(f"\n{'='*70}")
    print("  PASO 7 — GRID SEARCH TIMEOUT")
    print(f"{'='*70}")
    print(f"\n  {'timeout':>8} {'N':>6} {'WR%':>7} {'RR':>7} "
          f"{'E_norm':>9} {'PnL%':>9}")
    print("  " + "-" * 52)

    best_to = TIMEOUT_VELAS
    best_to_enorm = -999

    for to in [2, 3, 4, 5, 6, 8, 10, 12]:
        trades = []
        for s in senales:
            res = simular_stop_dinamico(
                highs, lows, closes, s["idx"],
                k=best_final["k"], ATR_ref_dec=ATR_REF_DEC,
                timeout=to, v_norm_val=s["v_norm"],
                vel_max_velas=best_final["vel"],
                skew_min=best_final["skew"],
                sl_k=best_final["sl_k"], tp_rr=best_final["tp_rr"],
            )
            if res.get("activado"):
                trades.append(res)

        m = calc_metrics(trades)
        if m["n"] < 10:
            continue

        marker = " <-" if m["enorm"] > best_to_enorm else ""
        if m["enorm"] > best_to_enorm:
            best_to_enorm = m["enorm"]
            best_to = to

        print(f"  {to:>8} {m['n']:>6} {m['wr']*100:>6.1f}% {m['rr']:>6.3f}x "
              f"{m['enorm']:>+8.5f} {m['pnl']:>+8.2f}%{marker}")

    print(f"\n  Mejor timeout = {best_to}  E_norm = {best_to_enorm:+.5f}")

    # ====================================================================
    # RESUMEN FINAL
    # ====================================================================
    print(f"\n{'='*70}")
    print("  RESUMEN FINAL")
    print(f"{'='*70}")

    # Correr el sistema final optimizado
    trades_final: list[dict] = []
    for s in senales:
        res = simular_stop_dinamico(
            highs, lows, closes, s["idx"],
            k=best_final["k"], ATR_ref_dec=ATR_REF_DEC,
            timeout=best_to, v_norm_val=s["v_norm"],
            vel_max_velas=best_final["vel"],
            skew_min=best_final["skew"],
            sl_k=best_final["sl_k"], tp_rr=best_final["tp_rr"],
        )
        if res.get("activado"):
            trades_final.append(res)

    m_final = calc_metrics(trades_final)

    print(f"\n  Baseline (reactivo):")
    print(f"    N={m_base['n']}  WR={m_base['wr']*100:.1f}%  "
          f"RR={m_base['rr']:.3f}x  E_norm={m_base['enorm']:+.5f}")

    print(f"\n  Optimizado (stop dinamico):")
    print(f"    N={m_final['n']}  WR={m_final['wr']*100:.1f}%  "
          f"RR={m_final['rr']:.3f}x  E_norm={m_final['enorm']:+.5f}")
    print(f"    PnL acumulado: {m_final['pnl']:+.2f}%")

    delta_e = m_final["enorm"] - m_base["enorm"]
    print(f"\n  Delta E_norm: {delta_e:+.5f}")

    print(f"\n  Parametros optimos:")
    print(f"    k (stop factor):   {best_final['k']}")
    print(f"    vel_max (velas):   {best_final['vel']}")
    print(f"    skew_min:          {best_final['skew']}")
    print(f"    SL_k:              {best_final['sl_k']}")
    print(f"    TP_rr:             {best_final['tp_rr']}")
    print(f"    timeout:           {best_to}")
    print(f"    formula:           entry = close * (1 + {best_final['k']} * sqrt(v_norm) * ATR_ref/100)")

    # Ejemplo numerico
    v_ejemplo = 3.5  # v_norm tipico
    stop_ej = best_final["k"] * np.sqrt(v_ejemplo) * ATR_REF_DEC * 100
    print(f"\n  Ejemplo (v_norm=3.5, precio=$3000):")
    print(f"    stop_dist = {best_final['k']} * sqrt(3.5) * {ATR_REF}/100")
    print(f"    stop_dist = {stop_ej:.4f}% = ${3000 * stop_ej / 100:.2f}")
    print(f"    entrada   = $3000 + ${3000 * stop_ej / 100:.2f} = ${3000 * (1 + stop_ej/100):.2f}")

    # ── Viabilidad ────────────────────────────────────────────────────────
    print(f"\n  {'='*50}")
    if m_final["enorm"] >= 0.05:
        print(f"  VIABLE: E_norm={m_final['enorm']:+.5f} >= +0.05")
        print(f"  Implementar en pipeline commodity como modo de entrada.")
    elif m_final["enorm"] > m_base["enorm"] and m_final["enorm"] > 0:
        print(f"  MEJORA MARGINAL: E_norm={m_final['enorm']:+.5f} > baseline {m_base['enorm']:+.5f}")
        print(f"  Implementar con cautela. Necesita validacion en paper trading.")
    else:
        print(f"  NO VIABLE: E_norm={m_final['enorm']:+.5f}")
        print(f"  El stop dinamico no mejora el baseline.")
    print(f"  {'='*50}")

    # ── Guardar parametros ────────────────────────────────────────────────
    result_params = {
        "k":           best_final["k"],
        "vel_max":     best_final["vel"],
        "skew_min":    best_final["skew"],
        "sl_k":        best_final["sl_k"],
        "tp_rr":       best_final["tp_rr"],
        "timeout":     best_to,
        "tau_decay":   round(TAU_DECAY, 1),
        "formula":     f"entry = close * (1 + k * sqrt(v_norm) * {ATR_REF}/100)",
        "n_trades":    m_final["n"],
        "wr":          m_final["wr"],
        "rr":          m_final["rr"],
        "enorm":       m_final["enorm"],
        "pnl_pct":     m_final["pnl"],
        "baseline_enorm": m_base["enorm"],
        "espacio":     "NORMALIZADO",
    }

    print(f"\n  Parametros para calibration.json:")
    print(json.dumps({"stop_limit_dinamico_paxg": result_params}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
