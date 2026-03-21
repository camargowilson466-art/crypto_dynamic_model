"""
diagnostico_rechazos.py
=======================
Diagnostica POR QUE el bot rechaza los tokens objetivo.
NO modifica ningun parametro — solo observa y reporta.

Tokens bajo analisis:
  NAORIS, MBOX, REZ, DEGO — parabolicas reales recientes
  VANRY  — referencia (el unico que tuvo 1 trade con WR 100%)
  ANIME, POLYX — aparecieron en extremos

Para cada token y para CADA vela del historial de 90 dias:
  1. Calcula TODAS las senales (Jens, Jenkins, Parabola, MomDir)
  2. Llama a evaluate_entry() del RiskEngine
  3. Registra el motivo exacto de rechazo
  4. Al final muestra el patron de rechazos
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from collections import Counter
from datetime import datetime, timezone

from data.binance_connector   import connect
from scanner.momentum_scanner import (
    _fetch_ohlcv,
    _compute_metrics,
    compute_scanner_score,
    score_to_signal,
)
from analysis.jens_score      import calculate_jens_score
from analysis.parabola_detector import detect_parabola
from trading.risk_engine import (
    RiskEngine,
    MIN_JENS_SCORE,
    MIN_STREAK,
    MIN_RR_RATIO,
    SL_ATR_MULT_NORMAL,
    TP1_ATR_MULT,
    TP2_ATR_MULT,
    TP3_ATR_MULT,
    MIN_VOLUME_24H,
)

# Parabola threshold — igual que backtester.py
PARABOLA_UP_SOFT = 0.05

# Jenkins con fallback
_JENKINS_OK = False
try:
    from analysis.jenkins_parabolic import (
        calculate_jenkins_metrics,
        JENKINS_FUERZA_MIN,
    )
    _JENKINS_OK = True
except ImportError:
    JENKINS_FUERZA_MIN = 1.10
    def calculate_jenkins_metrics(df, symbol, lev_max=20):
        return None


# ── Tokens a diagnosticar ────────────────────────────────────────────────────
TOKENS = {
    "NAORIS": "NAORIS/USDT:USDT",
    "MBOX"  : "MBOX/USDT:USDT",
    "REZ"   : "REZ/USDT:USDT",
    "DEGO"  : "DEGO/USDT:USDT",
    "VANRY" : "VANRY/USDT:USDT",   # referencia — tuvo 1 trade exitoso
    "ANIME" : "ANIME/USDT:USDT",
    "POLYX" : "POLYX/USDT:USDT",
}

LOOKBACK   = 30     # velas de contexto
CANDLES    = 2160   # 90 dias x 24h
STREAK_SIM = 2      # streak simulado (como si hubiera aparecido antes)


# ── Diagnosticar un simbolo ──────────────────────────────────────────────────

def diagnosticar_symbol(
    exchange,
    name  : str,
    symbol: str,
    risk  : RiskEngine,
) -> dict:
    """
    Analiza cada vela del historial y registra el motivo
    exacto por el que el bot rechaza la entrada.
    """
    df = _fetch_ohlcv(exchange, symbol, limit=CANDLES)
    if df is None or len(df) < LOOKBACK + 10:
        return {"name": name, "symbol": symbol,
                "error": "Sin datos", "n_candles": 0}

    closes  = df["close"].values.astype(float)
    highs   = df["high"].values.astype(float)
    lows    = df["low"].values.astype(float)

    reject_reasons   = Counter()
    jens_at_reject   = []
    fuerza_at_reject = []
    curv_at_reject   = []
    big_moves        = []
    approved_list    = []

    for i in range(LOOKBACK + 5, len(closes) - 5):

        w_df    = df.iloc[i - LOOKBACK : i + 1].copy()
        precio  = float(closes[i])
        if precio <= 0:
            continue

        # ── 1. Metricas del scanner (dZdt, ATR, MA) ──────────────────────
        vol_24h_est = precio * float(df["volume"].iloc[i]) * 24
        try:
            metrics = _compute_metrics(w_df, oi=0.0, vol_24h=vol_24h_est)
        except Exception:
            continue

        atr_now = float(metrics["atr_last"])
        if atr_now <= 0:
            continue

        # ── 2. Score cuantitativo ─────────────────────────────────────────
        try:
            score, _comp = compute_scanner_score(
                dZdt_last = metrics["dZdt_last"],
                dZdt_mean = metrics["dZdt_mean"],
                dZdt_std  = metrics["dZdt_std"],
                atr_last  = metrics["atr_last"],
                atr_mean  = metrics["atr_mean"],
                mom_last  = metrics["mom"],
                vol_last  = metrics["vol_last"],
                vol_mean  = metrics["vol_mean"],
                ma_score  = metrics["ma_score"],
                symbol    = symbol,
            )
        except Exception:
            continue

        signal   = score_to_signal(score)
        mom_dir  = str(metrics.get("mom_dir", "NEUTRAL"))
        curv     = float(metrics.get("curv", 0.0))
        if curv == 0.0:
            try:
                curv = float(detect_parabola(closes[max(0, i-30) : i+1]))
            except Exception:
                pass

        # ── 3. Jens Score ─────────────────────────────────────────────────
        try:
            jens_d   = calculate_jens_score(w_df, atr=atr_now)
            jens_val = float(jens_d.get("score", 0.0))
        except Exception:
            jens_d, jens_val = {"score": 0.0}, 0.0

        # ── 4. Jenkins fuerza volumetrica ─────────────────────────────────
        fuerza_v = 0.0
        if _JENKINS_OK:
            try:
                jr = calculate_jenkins_metrics(w_df, symbol)
                if jr is not None:
                    fuerza_v = float(jr.fuerza_v)
            except Exception:
                pass

        # ── 5. Metricas de precio ─────────────────────────────────────────
        ref24   = closes[max(0, i - 24)]
        var_24h = ((precio - ref24) / ref24 * 100) if ref24 > 0 else 0.0

        # buy ratio desde OHLC
        h, l = float(highs[i]), float(lows[i])
        rng  = h - l
        buy_ratio = float(np.clip((closes[i] - l) / rng, 0, 1)) if rng > 1e-12 else 0.5

        # ── 6. Detectar movimientos fuertes en las proximas velas ─────────
        future = closes[i+1 : min(i+13, len(closes))]
        if len(future) >= 3:
            max_move = (max(future) - precio) / precio * 100
            if max_move >= 8.0:
                big_moves.append({
                    "candle_idx": i,
                    "move_pct"  : round(max_move, 1),
                    "jens"      : round(jens_val, 1),
                    "fuerza"    : round(fuerza_v, 2),
                    "curv"      : round(curv, 4),
                    "score"     : round(score, 1),
                    "mom_dir"   : mom_dir,
                    "var_24h"   : round(var_24h, 1),
                    "signal"    : signal,
                })

        # ── 7. Evaluar entrada con RiskEngine ─────────────────────────────
        scanner_row = {
            "symbol"       : symbol,
            "price"        : precio,
            "signal"       : signal,
            "score"        : score,
            "var_24h"      : var_24h,
            "mom_dir"      : mom_dir,
            "buy_ratio"    : buy_ratio,
            "streak"       : STREAK_SIM,
            "vol_24h"      : vol_24h_est,
            "atr_last"     : atr_now,
            "atr_mean"     : float(metrics["atr_mean"]),
            "is_parab_up"  : curv > PARABOLA_UP_SOFT,
            "is_parab_down": curv < -PARABOLA_UP_SOFT,
            "parab_label"  : ("PARAB_DOWN" if curv < -PARABOLA_UP_SOFT else
                              "PARAB_UP"   if curv >  PARABOLA_UP_SOFT else
                              "NEUTRAL"),
            "jens_score"   : jens_val,
            "funding_rate" : 0.0,
        }
        result = risk.evaluate_entry(scanner_row, jens_d, df=None)

        if result["approved"]:
            approved_list.append({
                "candle_idx": i,
                "jens"      : round(jens_val, 1),
                "fuerza"    : round(fuerza_v, 2),
                "score"     : round(score, 1),
                "signal"    : signal,
                "mom_dir"   : mom_dir,
                "var_24h"   : round(var_24h, 1),
            })
        else:
            reason = result.get("reason", "DESCONOCIDO")
            reject_reasons[reason] += 1
            jens_at_reject.append(jens_val)
            fuerza_at_reject.append(fuerza_v)
            curv_at_reject.append(curv)

    return {
        "name"           : name,
        "symbol"         : symbol,
        "n_candles"      : len(closes),
        "reject_reasons" : reject_reasons,
        "n_approved"     : len(approved_list),
        "n_big_moves"    : len(big_moves),
        "approved"       : approved_list[:5],
        "big_moves"      : sorted(big_moves,
                               key=lambda x: x["move_pct"],
                               reverse=True)[:10],
        "avg_jens_reject": round(np.mean(jens_at_reject), 1)
                           if jens_at_reject else 0.0,
        "avg_fuerza_rej" : round(np.mean(fuerza_at_reject), 3)
                           if fuerza_at_reject else 0.0,
        "max_fuerza_rej" : round(max(fuerza_at_reject), 3)
                           if fuerza_at_reject else 0.0,
        "avg_curv_rej"   : round(np.mean(curv_at_reject), 4)
                           if curv_at_reject else 0.0,
    }


# ── Reporte ──────────────────────────────────────────────────────────────────

def imprimir_reporte(results: list) -> None:
    SEP  = "=" * 72
    SEP2 = "-" * 72

    print(f"\n\n+{SEP}")
    print(f"  DIAGNOSTICO DE RECHAZOS — Por que 0 trades?")
    print(f"  Tokens: NAORIS / MBOX / REZ / DEGO / VANRY (referencia)")
    print(f"+{SEP}")

    for r in results:
        name = r["name"]
        ref  = " <-- REFERENCIA" if name == "VANRY" else ""
        print(f"\n  >>> {name} ({r['symbol']}){ref}")
        print(f"  {SEP2}")

        if "error" in r:
            print(f"  ERROR: {r['error']}")
            continue

        print(f"  Velas analizadas  : {r['n_candles']}")
        print(f"  Trades aprobados  : {r['n_approved']}")
        print(f"  Mov. fuertes(+8%) : {r['n_big_moves']}")

        # Top razones de rechazo
        total_rej = sum(r["reject_reasons"].values())
        print(f"\n  TOP RAZONES DE RECHAZO ({total_rej} evaluaciones):")
        for reason, count in r["reject_reasons"].most_common(8):
            pct = count / total_rej * 100 if total_rej > 0 else 0
            bar = "#" * int(pct / 3)
            print(f"    {count:>5}x ({pct:>4.0f}%)  {bar}")
            print(f"           -> {reason}")

        # Metricas promedio en el momento del rechazo
        print(f"\n  METRICAS PROMEDIO EN EL MOMENTO DEL RECHAZO:")
        print(f"    Jens Score promedio : {r['avg_jens_reject']:.1f}  "
              f"(minimo requerido: {MIN_JENS_SCORE})")
        print(f"    Jenkins fuerza prom : {r['avg_fuerza_rej']:.3f}x  "
              f"(maximo en 90 dias: {r['max_fuerza_rej']:.3f}x)")
        print(f"    Curvatura promedio  : {r['avg_curv_rej']:.4f}  "
              f"(umbral: {PARABOLA_UP_SOFT})")

        # Movimientos grandes que el bot NO capturo
        if r["big_moves"]:
            print(f"\n  MOVIMIENTOS +8% QUE EL BOT NO CAPTURO:")
            print(f"    {'Mov%':>6}  {'Jens':>5}  {'Fuerza':>7}  "
                  f"{'Curv':>7}  {'Score':>6}  {'MomDir':<12}  Signal")
            for m in r["big_moves"][:5]:
                print(f"    {m['move_pct']:>+5.1f}%  "
                      f"{m['jens']:>5.1f}  "
                      f"{m['fuerza']:>6.2f}x  "
                      f"{m['curv']:>+7.4f}  "
                      f"{m['score']:>6.1f}  "
                      f"{m['mom_dir']:<12}  "
                      f"{m['signal']}")

        # Si hubo aprobados — ver que los hizo pasar
        if r["approved"]:
            print(f"\n  TRADES APROBADOS (referencia para comparar):")
            for a in r["approved"][:3]:
                print(f"    Jens:{a['jens']:.0f}  "
                      f"Fuerza:{a['fuerza']:.1f}x  "
                      f"Score:{a['score']:.0f}  "
                      f"MomDir:{a['mom_dir']}  "
                      f"var24h:{a['var_24h']:+.1f}%  "
                      f"Signal:{a['signal']}")

    # ── Resumen cruzado ──────────────────────────────────────────────────────
    print(f"\n+{SEP}")
    print(f"  RESUMEN — QUE FILTRO BLOQUEA A NAORIS/MBOX/REZ/DEGO?")
    print(f"  {SEP2}")

    target_names = {"NAORIS", "MBOX", "REZ", "DEGO"}
    all_reasons: Counter = Counter()
    for r in results:
        if r["name"] in target_names:
            all_reasons.update(r.get("reject_reasons", {}))

    total = sum(all_reasons.values())
    print(f"\n  RAZONES COMBINADAS ({total} evaluaciones en 4 tokens objetivo):")
    for reason, count in all_reasons.most_common(8):
        pct = count / total * 100 if total > 0 else 0
        bar = "#" * int(pct / 2)
        print(f"    {pct:>4.0f}%  {bar}")
        print(f"           {reason}")

    # Diagnostico automatico
    print(f"\n  DIAGNOSTICO AUTOMATICO:")
    top_reason = all_reasons.most_common(1)
    if top_reason:
        r_top, _ = top_reason[0]
        r_lower  = r_top.lower()

        if "jens" in r_lower:
            print(f"  -> PROBLEMA: Jens Score demasiado bajo en estos tokens")
            print(f"     CAUSA   : MIN_JENS_SCORE={MIN_JENS_SCORE} es muy alto")
            print(f"     NAORIS/MBOX/REZ/DEGO tienen Jens < {MIN_JENS_SCORE}")
            print(f"     SIGUIENTE: Revisar si bajar MIN_JENS_SCORE a 40")
            print(f"                ayudaria sin generar demasiadas falsas")

        elif "streak" in r_lower:
            print(f"  -> PROBLEMA: Streak insuficiente")
            print(f"     CAUSA   : MIN_STREAK={MIN_STREAK} requiere {MIN_STREAK} scans seguidos")
            print(f"     NAORIS/MBOX hacen spikes en UN SOLO scan (no acumulan streak)")
            print(f"     SIGUIENTE: Permitir streak=1 si Jenkins fuerza > 2.0x")

        elif "vol" in r_lower:
            print(f"  -> PROBLEMA: Volumen insuficiente")
            print(f"     CAUSA   : MIN_VOLUME_24H=${MIN_VOLUME_24H/1e6:.1f}M filtra estos tokens")
            print(f"     SIGUIENTE: Verificar volumen real de estos tokens en Binance Futuros")

        elif "rr" in r_lower or "ratio" in r_lower:
            print(f"  -> PROBLEMA: Risk/Reward insuficiente")
            print(f"     CAUSA   : MIN_RR_RATIO={MIN_RR_RATIO} no se cumple")
            print(f"     SL muy ajustado ({SL_ATR_MULT_NORMAL}x ATR) en tokens volatiles")
            print(f"     SIGUIENTE: Ampliar SL a 2.5x ATR mejoraria el RR")

        elif "momdir" in r_lower or "mom" in r_lower:
            print(f"  -> PROBLEMA: MomDir no es alcista al momento de la senal")
            print(f"     CAUSA   : El filtro exige MomDir ACELERANDO/SUBIENDO para LONG")
            print(f"     Los short squeezes tienen MomDir neutral ANTES del pump")
            print(f"     SIGUIENTE: Permitir LONG si is_squeeze=True aunque MomDir sea neutral")

        elif "senal" in r_lower or "operable" in r_lower:
            print(f"  -> PROBLEMA: La senal generada no es operable (NORMAL/ACCUMULATION)")
            print(f"     CAUSA   : El score no supera los umbrales para HIGH PROB PUMP")
            print(f"               o MOMENTUM BUILD en estos tokens")
            print(f"     SIGUIENTE: Revisar si los umbrales de score son demasiado altos")

        else:
            print(f"  -> RAZON MAS COMUN: {r_top}")
            print(f"     Revisar este filtro en trading/risk_engine.py")

    # Comparacion con VANRY
    vanry = next((r for r in results if r["name"] == "VANRY"), None)
    if vanry and vanry.get("n_approved", 0) > 0:
        print(f"\n  COMPARACION CON VANRY (la referencia que SI funciono):")
        a = vanry["approved"][0]
        print(f"    VANRY fue aprobado con:")
        print(f"      Jens    : {a['jens']:.0f}  (minimo: {MIN_JENS_SCORE})")
        print(f"      Fuerza  : {a['fuerza']:.1f}x")
        print(f"      Score   : {a['score']:.0f}")
        print(f"      MomDir  : {a['mom_dir']}")
        print(f"      var24h  : {a['var_24h']:+.1f}%")
        print(f"      Signal  : {a['signal']}")
        print(f"    -> Esos son los valores minimos que funcionaron")

    # Parametros actuales para referencia
    print(f"\n  PARAMETROS ACTUALES (referencia — NO cambiar todavia):")
    print(f"    MIN_JENS_SCORE       = {MIN_JENS_SCORE}")
    print(f"    MIN_STREAK           = {MIN_STREAK}")
    print(f"    MIN_RR_RATIO         = {MIN_RR_RATIO}")
    print(f"    SL_ATR_MULT_NORMAL   = {SL_ATR_MULT_NORMAL}")
    print(f"    TP1/TP2/TP3          = {TP1_ATR_MULT}/{TP2_ATR_MULT}/{TP3_ATR_MULT} ATR")
    print(f"    MIN_VOLUME_24H       = ${MIN_VOLUME_24H/1e6:.1f}M")

    print(f"\n  PROXIMO PASO:")
    print(f"    NO cambiar parametros todavia.")
    print(f"    Leer este reporte, entender la causa raiz,")
    print(f"    y discutir los cambios antes de implementarlos.")
    print(f"+{SEP}\n")


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n  DIAGNOSTICO DE RECHAZOS — Bot Crypto Dynamic Model")
    print(f"  Tokens: {', '.join(TOKENS.keys())}")
    print(f"  Periodo: 90 dias ({CANDLES} velas de 1h)")
    print(f"  Modo: SOLO OBSERVAR — sin cambiar parametros")
    print(f"  {'-'*50}\n")

    exchange = connect()
    risk     = RiskEngine(capital=2000.0)

    results = []
    for name, symbol in TOKENS.items():
        print(f"  Analizando {name}...", end=" ", flush=True)
        result = diagnosticar_symbol(exchange, name, symbol, risk)
        results.append(result)

        if "error" not in result:
            n_rej = sum(result["reject_reasons"].values())
            top   = result["reject_reasons"].most_common(1)
            top_r = (top[0][0][:50] if top else "ninguna")
            print(f"{result['n_candles']}v  "
                  f"{result['n_approved']} aprobados  "
                  f"{result['n_big_moves']} mov.fuertes  "
                  f"razon#1: {top_r}")
        else:
            print(f"ERROR: {result['error']}")

    imprimir_reporte(results)
