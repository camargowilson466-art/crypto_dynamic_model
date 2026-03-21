"""
Diagnostica por qué el paper trader no abre trades.
NO modifica nada — solo observa y reporta.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── Leer parámetros actuales ──────────────────────────────
print("\n  DIAGNÓSTICO PAPER TRADER")
print("  " + "═"*55)

from trading.risk_engine import (
    RiskEngine,
    MIN_JENS_SCORE, MIN_STREAK, MIN_RR_RATIO,
    SL_ATR_MULT_NORMAL, SL_ATR_MULT_EXTREME,
    TP1_ATR_MULT, TP2_ATR_MULT, TP3_ATR_MULT,
    TRAILING_ATR_MULT,
    MIN_VOLUME_24H,
    MAX_VAR24H_LONG,
    MIN_BS_RATIO_LONG,
    JENKINS_DIRECT_ENTRY_FUERZA,
    JENKINS_DIRECT_ENTRY_SCORE,
)

print(f"\n  PARÁMETROS ACTUALES:")
print(f"  {'─'*55}")
print(f"  MIN_JENS_SCORE           = {MIN_JENS_SCORE}")
print(f"  MIN_STREAK               = {MIN_STREAK}")
print(f"  MIN_RR_RATIO             = {MIN_RR_RATIO}")
print(f"  MIN_VOLUME_24H           = ${MIN_VOLUME_24H/1e6:.0f}M")
print(f"  MAX_VAR24H_LONG          = {MAX_VAR24H_LONG}%")
print(f"  MIN_BS_RATIO_LONG        = {MIN_BS_RATIO_LONG:.0%}")
print(f"  SL_ATR_MULT_NORMAL       = {SL_ATR_MULT_NORMAL}")
print(f"  TP1/TP2/TP3 ATR MULT     = {TP1_ATR_MULT}/{TP2_ATR_MULT}/{TP3_ATR_MULT}")
print(f"  JENKINS_DIRECT_FUERZA    = {JENKINS_DIRECT_ENTRY_FUERZA}")
print(f"  JENKINS_DIRECT_SCORE     = {JENKINS_DIRECT_ENTRY_SCORE}")


# ── Simular señales típicas del scanner ──────────────────
re = RiskEngine(capital=1000.0)

test_cases = [
    {
        "nombre"       : "STX — HIGH PROB PUMP 🚀 Score:65 Fza:4.9x",
        "symbol"       : "STX/USDT:USDT",
        "price"        : 0.2635,
        "signal"       : "HIGH PROB PUMP",
        "score"        : 65.0,
        "var_24h"      : 3.0,
        "mom_dir"      : "ACELERANDO",
        "buy_ratio"    : 0.64,
        "streak"       : 2,
        "vol_24h"      : 5_000_000,
        "atr_last"     : 0.005,
        "atr_mean"     : 0.004,
        "jens_score"   : 45.0,
        "fuerza_v"     : 4.9,
        "vol_decaying" : False,
        "is_parab_up"  : True,
        "is_parab_down": False,
    },
    {
        "nombre"       : "WCT — HIGH PROB PUMP 🚀 Score:58 Fza:22x",
        "symbol"       : "WCT/USDT:USDT",
        "price"        : 0.0627,
        "signal"       : "HIGH PROB PUMP",
        "score"        : 58.8,
        "var_24h"      : 2.1,
        "mom_dir"      : "ACELERANDO",
        "buy_ratio"    : 0.62,
        "streak"       : 2,
        "vol_24h"      : 8_000_000,
        "atr_last"     : 0.001,
        "atr_mean"     : 0.0008,
        "jens_score"   : 50.0,
        "fuerza_v"     : 22.3,
        "vol_decaying" : False,
        "is_parab_up"  : True,
        "is_parab_down": False,
    },
    {
        "nombre"       : "LINEA — HIGH PROB PUMP 🚀 Score:59 Fza:3.1x",
        "symbol"       : "LINEA/USDT:USDT",
        "price"        : 0.003532,
        "signal"       : "HIGH PROB PUMP",
        "score"        : 59.8,
        "var_24h"      : 1.5,
        "mom_dir"      : "SUBIENDO",
        "buy_ratio"    : 0.58,
        "streak"       : 2,
        "vol_24h"      : 4_000_000,
        "atr_last"     : 0.00008,
        "atr_mean"     : 0.00006,
        "jens_score"   : 42.0,
        "fuerza_v"     : 3.1,
        "vol_decaying" : False,
        "is_parab_up"  : True,
        "is_parab_down": False,
    },
    {
        "nombre"       : "ATOM — HIGH PROB PUMP Score:60 Fza:1.9x",
        "symbol"       : "ATOM/USDT:USDT",
        "price"        : 1.961,
        "signal"       : "HIGH PROB PUMP",
        "score"        : 60.6,
        "var_24h"      : -2.8,
        "mom_dir"      : "SUBIENDO",
        "buy_ratio"    : 0.54,
        "streak"       : 2,
        "vol_24h"      : 12_000_000,
        "atr_last"     : 0.04,
        "atr_mean"     : 0.03,
        "jens_score"   : 48.0,
        "fuerza_v"     : 1.9,
        "vol_decaying" : False,
        "is_parab_up"  : False,
        "is_parab_down": False,
    },
    {
        "nombre"       : "DEGO — Jenkins NORMAL Fza:4.8x (puerta Jenkins)",
        "symbol"       : "DEGO/USDT:USDT",
        "price"        : 1.01,
        "signal"       : "NORMAL",
        "score"        : 28.0,
        "var_24h"      : -5.0,
        "mom_dir"      : "SUBIENDO",
        "buy_ratio"    : 0.55,
        "streak"       : 1,
        "vol_24h"      : 3_000_000,
        "atr_last"     : 0.02,
        "atr_mean"     : 0.015,
        "jens_score"   : 9.0,
        "fuerza_v"     : 4.8,
        "vol_decaying" : False,
        "is_parab_up"  : False,
        "is_parab_down": False,
    },
    {
        "nombre"       : "WCT — Jenkins NORMAL Fza:22x (puerta Jenkins)",
        "symbol"       : "WCT/USDT:USDT",
        "price"        : 0.0627,
        "signal"       : "NORMAL",
        "score"        : 28.0,
        "var_24h"      : 2.1,
        "mom_dir"      : "ACELERANDO",
        "buy_ratio"    : 0.62,
        "streak"       : 1,
        "vol_24h"      : 8_000_000,
        "atr_last"     : 0.001,
        "atr_mean"     : 0.0008,
        "jens_score"   : 9.0,
        "fuerza_v"     : 22.3,
        "vol_decaying" : False,
        "is_parab_up"  : True,
        "is_parab_down": False,
    },
]

print(f"\n  SIMULACIÓN — señales exactas del live mode:")
print(f"  {'─'*55}")

n_aprobados = 0
razones     = {}

for case in test_cases:
    nombre = case.pop("nombre")
    jens_d = {"score": case["jens_score"]}

    result = re.evaluate_entry(case, jens_d, df=None)

    status = "✅ APROBADO" if result["approved"] else "❌ RECHAZADO"
    print(f"\n  {nombre}")
    print(f"  → {status}")

    if result["approved"]:
        n_aprobados += 1
        rr  = result.get("rr_ratio", 0)
        sl  = result.get("sl", 0)
        tp1 = result.get("tp1", 0)
        is_jd = result.get("is_jenkins_direct", False)
        print(f"     RR={rr:.2f}x  SL={sl:.6f}  TP1={tp1:.6f}"
              f"{'  [Jenkins Direct]' if is_jd else ''}")
    else:
        reason = result.get("reason", "DESCONOCIDO")
        print(f"     Razón: {reason}")
        razones[reason] = razones.get(reason, 0) + 1


# ── Diagnóstico automático ────────────────────────────────
print(f"\n  {'═'*55}")
print(f"  DIAGNÓSTICO AUTOMÁTICO")
print(f"  {'─'*55}")
print(f"  Aprobados : {n_aprobados}/{len(test_cases)}")

if n_aprobados == 0:
    print(f"\n  ❌ NINGUNA SEÑAL APROBADA — el paper trader")
    print(f"     nunca podrá abrir trades con estos parámetros")
    print(f"\n  TOP RAZONES DE BLOQUEO:")
    for r, n in sorted(razones.items(), key=lambda x: -x[1]):
        print(f"    {n}x → {r}")
    print(f"\n  SOLUCIÓN RECOMENDADA:")
    razones_str = " ".join(razones.keys()).lower()
    if "jens" in razones_str:
        print(f"    MIN_JENS_SCORE: {MIN_JENS_SCORE} → bajar a 35")
    if "streak" in razones_str:
        print(f"    MIN_STREAK: {MIN_STREAK} → bajar a 1")
    if "rr" in razones_str or "ratio" in razones_str:
        print(f"    MIN_RR_RATIO: {MIN_RR_RATIO} → bajar a 1.5")
    if "vol" in razones_str:
        print(f"    MIN_VOLUME_24H → bajar a $1M")
    if "senal" in razones_str or "signal" in razones_str or "operable" in razones_str:
        print(f"    Señal 'NORMAL' no es operable — solo HIGH PROB PUMP/REVERSAL")
        print(f"    La puerta Jenkins (fuerza_v >= {JENKINS_DIRECT_ENTRY_FUERZA}) debe activarse")

elif n_aprobados < len(test_cases):
    print(f"\n  ⚠️  PARCIAL — solo {n_aprobados} de {len(test_cases)} aprobados")
    if razones:
        print(f"\n  RAZONES DE BLOQUEO RESTANTES:")
        for r, n in sorted(razones.items(), key=lambda x: -x[1]):
            print(f"    {n}x → {r}")
else:
    print(f"\n  ✅ TODAS LAS SEÑALES APROBADAS")
    print(f"     El problema NO está en evaluate_entry()")


# ── Verificar conexión live mode → paper trader ───────────
print(f"\n  {'─'*55}")
print(f"  VERIFICANDO CONEXIÓN LIVE MODE → PAPER TRADER:")

try:
    import inspect
    from scanner import live_mode
    src = inspect.getsource(live_mode)

    checks = {
        "process_signal() llamado desde live_mode"      : "process_signal" in src,
        "update_all() llamado desde price_updater_thread": "update_all" in src,
        "paper_trader pasado a top20_rescan_thread"     : (
            "top20_rescan_thread" in src and
            "paper_trader" in src[src.find("top20_rescan_thread"):src.find("top20_rescan_thread")+500]
        ),
        "build_paper_trading_panel() en display"        : "build_paper_trading_panel" in src,
    }

    for check, ok in checks.items():
        print(f"  {'✅' if ok else '❌'}  {check}")

    # Contar cuántas veces se llama process_signal
    count_ps = src.count("process_signal")
    print(f"\n  process_signal aparece {count_ps} veces en live_mode.py")
    if count_ps == 0:
        print(f"  ❌ PROBLEMA CRÍTICO: process_signal NUNCA se llama")
        print(f"     El paper trader existe pero el live mode no lo alimenta")
        print(f"     → Las señales del scanner nunca llegan al PaperTrader")

    count_ua = src.count("update_all")
    print(f"  update_all aparece {count_ua} veces en live_mode.py")
    if count_ua == 0:
        print(f"  ❌ PROBLEMA CRÍTICO: update_all NUNCA se llama")
        print(f"     Los precios no se actualizan → SL/TP nunca se ejecutan")

except Exception as e:
    print(f"  No se pudo verificar live_mode: {e}")


# ── Verificar métodos del paper_trader ────────────────────
print(f"\n  {'─'*55}")
print(f"  VERIFICANDO PAPER TRADER:")

try:
    from trading.paper_trader import PaperTrader
    re2 = RiskEngine(capital=1000.0)
    pt  = PaperTrader(risk_engine=re2)

    methods = {
        "process_signal(scanner_row, jens, df)" : hasattr(pt, "process_signal"),
        "update_all(live_prices)"               : hasattr(pt, "update_all"),
        "get_performance()"                     : hasattr(pt, "get_performance"),
        "pt.open  (dict posiciones abiertas)"   : hasattr(pt, "open"),
        "pt.closed (list trades cerrados)"      : hasattr(pt, "closed"),
        "pt.rejected (list señales rechazadas)" : hasattr(pt, "rejected"),
    }
    for m, ok in methods.items():
        print(f"  {'✅' if ok else '❌'}  {m}")

except Exception as e:
    print(f"  Error importando PaperTrader: {e}")


print(f"\n  {'═'*55}")
print(f"  FIN DEL DIAGNÓSTICO")
print(f"  {'═'*55}\n")
