"""
trainer.py — Motor de Backtesting por Perfil
=============================================
FILOSOFIA:
  El profiler clasifico cada token en un perfil.
  El trainer pregunta:
  "Los parametros asignados a ese perfil son los optimos?"
  "VANRY realmente funciona mejor con SL=3.0 que con SL=2.0?"

  Corre el backtesting del bot principal sobre cada perfil
  con diferentes combinaciones de parametros y encuentra
  cual combinacion genera la mejor expectativa.

USO:
  python training/trainer.py                    # validar params actuales
  python training/trainer.py --perfil SPIKE_RAPIDO
  python training/trainer.py --symbol VANRY
  python training/trainer.py --optimize         # busca params optimos
  python training/trainer.py --show             # ver resultados guardados

SALIDA:
  training/data/training_results.json   <- resultados por perfil
  training/data/symbol_profiles.json    <- perfiles con params validados
"""

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, asdict
from datetime    import datetime, timezone
from typing      import Optional

# ── path setup ────────────────────────────────────────────────────────────────
_HERE   = os.path.dirname(os.path.abspath(__file__))
_ROOT   = os.path.dirname(_HERE)
BOT_DIR = os.path.join(_ROOT, "crypto_dynamic_model")

if BOT_DIR not in sys.path:
    sys.path.insert(0, BOT_DIR)
if _HERE not in sys.path:
    sys.path.insert(1, _HERE)

import numpy  as np
import pandas as pd

# ── imports del bot principal — 0 duplicacion ─────────────────────────────────
import trading.risk_engine   as _re_module
import trading.backtest_full as _bf_module

from trading.backtest_full import CandleByCandle, BF_CAPITAL
from profiler import (
    _load_profiles,
    _save_profiles,
    _find_data_file,
    _load_candles,
    _candles_to_df,
    PROFILE_PARAMS,
    PROFILES_FILE,
)


# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURACION
# ══════════════════════════════════════════════════════════════════════════════

RESULTS_FILE = os.path.join(_HERE, "data", "training_results.json")

# Combinaciones de parametros a probar por perfil
# hold en horas — se convierte a candles (×4 para 15m) al ejecutar
PARAM_GRID = {
    "PARABÓLICA_GENUINA": {
        "sl_mult" : [2.0, 2.5, 3.0, 3.5],
        "tp1_mult": [2.5, 3.0, 3.5],
        "tp3_mult": [8.0, 10.0, 12.0],
        "max_hold_h": [12, 18, 24],
    },
    "SPIKE_RÁPIDO": {
        "sl_mult" : [1.0, 1.5, 2.0],
        "tp1_mult": [1.5, 2.0, 2.5],
        "tp3_mult": [3.0, 4.5, 6.0],
        "max_hold_h": [2, 4, 6],
    },
    "SHORT_SQUEEZE": {
        "sl_mult" : [1.0, 1.2, 1.5],
        "tp1_mult": [1.5, 1.8, 2.0],
        "tp3_mult": [4.0, 5.0, 6.0],
        "max_hold_h": [3, 6, 8],
    },
    "PUMP_AND_DUMP": {
        "sl_mult" : [0.8, 1.0, 1.2],
        "tp1_mult": [2.5, 3.0, 3.5],
        "tp3_mult": [6.0, 8.0, 10.0],
        "max_hold_h": [2, 3, 4],
    },
    "TRENDING_TÉCNICO": {
        "sl_mult" : [1.5, 2.0, 2.5],
        "tp1_mult": [1.8, 2.0, 2.5],
        "tp3_mult": [5.0, 6.0, 8.0],
        "max_hold_h": [24, 36, 48],
    },
    "CHOPPY": {
        "sl_mult" : [1.5, 2.0],
        "tp1_mult": [2.0, 2.5],
        "tp3_mult": [5.0, 7.0],
        "max_hold_h": [8, 12],
    },
}

# Criterios minimos para considerar un conjunto de parametros valido
MIN_TRADES_FOR_STATS = 10    # minimo trades para estadistica
MIN_WIN_RATE         = 0.40  # WR minimo aceptable
MIN_PROFIT_FACTOR    = 1.1   # PF minimo

# 15m candles por hora
CANDLES_PER_HOUR = 4


# ══════════════════════════════════════════════════════════════════════════════
# METRICAS
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class TrainingResult:
    perfil          : str
    symbols         : str   # lista separada por coma
    sl_mult         : float
    tp1_mult        : float
    tp2_mult        : float
    tp3_mult        : float
    max_hold_h      : int
    n_trades        : int
    win_rate        : float
    profit_factor   : float
    expectativa     : float
    avg_win_pct     : float
    avg_loss_pct    : float
    max_drawdown_pct: float
    recovery_factor : float
    aprueba         : bool
    mejor_combo     : bool = False


def calcular_metricas(trades: list) -> dict:
    """
    Calcula las metricas sobre una lista de FullBacktestTrade.

    LA METRICA QUE NO MIENTE: Expectativa
    Expectativa = (WR * ganancia_media) - ((1-WR) * perdida_media)

    Un sistema con WR 90% puede ser perdedor.
    Un sistema con WR 52% puede ser rentable.
    La expectativa dice la verdad.
    """
    aprobados = [t for t in trades
                 if getattr(t, "approved", False)
                 and getattr(t, "result_class", "") != "REJECTED"]

    if len(aprobados) < MIN_TRADES_FOR_STATS:
        return {
            "n_trades": len(aprobados),
            "aprueba":  False,
            "razon":    f"Insuficientes trades: {len(aprobados)}/{MIN_TRADES_FOR_STATS}",
        }

    pnls    = [t.pnl_usdt for t in aprobados]
    wins    = [p for p in pnls if p > 0]
    losses  = [p for p in pnls if p <= 0]

    n       = len(aprobados)
    wr      = len(wins) / n
    avg_win = float(np.mean(wins))          if wins   else 0.0
    avg_los = float(abs(np.mean(losses)))   if losses else 0.0

    # Expectativa — la metrica central
    expectativa = (wr * avg_win) - ((1 - wr) * avg_los)

    # Profit Factor
    sum_wins = sum(wins)
    sum_loss = abs(sum(losses)) if losses else 0.0
    pf       = sum_wins / sum_loss if sum_loss > 0 else 99.0

    # Max Drawdown
    cumulative = np.cumsum(pnls)
    peak       = np.maximum.accumulate(cumulative)
    drawdown   = peak - cumulative
    max_dd     = float(max(drawdown)) if len(drawdown) else 0.0
    max_dd_pct = max_dd / BF_CAPITAL * 100 if BF_CAPITAL > 0 else 0.0

    # Recovery Factor
    total_pnl = sum(pnls)
    rf        = total_pnl / max_dd if max_dd > 0 else 0.0

    aprueba = (
        wr  >= MIN_WIN_RATE
        and pf  >= MIN_PROFIT_FACTOR
        and n   >= MIN_TRADES_FOR_STATS
    )

    return {
        "n_trades"        : n,
        "win_rate"        : round(wr, 3),
        "profit_factor"   : round(pf, 2),
        "expectativa"     : round(expectativa, 2),
        "avg_win_pct"     : round(avg_win / BF_CAPITAL * 100, 2),
        "avg_loss_pct"    : round(avg_los / BF_CAPITAL * 100, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "recovery_factor" : round(rf, 2),
        "aprueba"         : aprueba,
    }


# ══════════════════════════════════════════════════════════════════════════════
# CARGA DE DATOS
# ══════════════════════════════════════════════════════════════════════════════

def _load_symbol_df(clean_sym: str) -> Optional[pd.DataFrame]:
    """
    Carga el DataFrame de un token desde disco.
    clean_sym es el nombre sin USDT, ej: 'VANRY', 'BTC', 'MBOX'.
    """
    filepath = _find_data_file(clean_sym)
    if not filepath:
        return None
    candles = _load_candles(filepath)
    if len(candles) < 50:
        return None
    return _candles_to_df(candles).reset_index()


# ══════════════════════════════════════════════════════════════════════════════
# MOTOR DE BACKTEST CON OVERRIDE TEMPORAL
# ══════════════════════════════════════════════════════════════════════════════

def run_backtest_with_params(
    df        : pd.DataFrame,
    symbol    : str,
    sl_mult   : float,
    tp1_mult  : float,
    tp3_mult  : float,
    max_hold_h: int,
) -> list:
    """
    Corre el simulador vela a vela del bot con parametros especificos.
    Hace override temporal de las constantes del modulo risk_engine
    y backtest_full — siempre restaura en el bloque finally.
    """
    # tp2 = punto medio entre tp1 y tp3
    tp2_mult      = (tp1_mult + tp3_mult) / 2
    max_hold_candles = max_hold_h * CANDLES_PER_HOUR

    # Guardar valores originales
    orig = {
        "SL_ATR_MULT_EXTREME":  _re_module.SL_ATR_MULT_EXTREME,
        "SL_ATR_MULT_HIGH":     _re_module.SL_ATR_MULT_HIGH,
        "SL_ATR_MULT_NORMAL":   _re_module.SL_ATR_MULT_NORMAL,
        "SL_ATR_MULT_LOW":      _re_module.SL_ATR_MULT_LOW,
        "TP1_ATR_MULT":         _re_module.TP1_ATR_MULT,
        "TP2_ATR_MULT":         _re_module.TP2_ATR_MULT,
        "TP3_ATR_MULT":         _re_module.TP3_ATR_MULT,
        "BF_MAX_HOLD_CANDLES":  _bf_module.BF_MAX_HOLD_CANDLES,
    }

    try:
        # Aplicar override
        _re_module.SL_ATR_MULT_EXTREME  = sl_mult * 1.5
        _re_module.SL_ATR_MULT_HIGH     = sl_mult * 1.2
        _re_module.SL_ATR_MULT_NORMAL   = sl_mult
        _re_module.SL_ATR_MULT_LOW      = sl_mult * 0.8
        _re_module.TP1_ATR_MULT         = tp1_mult
        _re_module.TP2_ATR_MULT         = tp2_mult
        _re_module.TP3_ATR_MULT         = tp3_mult
        _bf_module.BF_MAX_HOLD_CANDLES  = max_hold_candles

        sim    = CandleByCandle(capital=BF_CAPITAL)
        trades = sim.run_symbol(df, symbol)
        return trades

    finally:
        # Restaurar siempre
        for k, v in orig.items():
            if hasattr(_re_module, k):
                setattr(_re_module, k, v)
        _bf_module.BF_MAX_HOLD_CANDLES = orig["BF_MAX_HOLD_CANDLES"]


# ══════════════════════════════════════════════════════════════════════════════
# ENTRENADOR POR PERFIL
# ══════════════════════════════════════════════════════════════════════════════

def train_profile(
    perfil   : str,
    symbols  : list[str],
    optimize : bool = False,
) -> dict:
    """
    Entrena un perfil completo.
    symbols: lista de nombres limpios (sin USDT), ej: ['VANRY', 'MBOX']
    """
    SEP = "-" * 65

    print(f"\n  {'='*65}")
    print(f"  ENTRENANDO PERFIL: {perfil}")
    print(f"  Tokens: {len(symbols)}  |  Optimize: {'SI' if optimize else 'NO'}")
    print(f"  {'='*65}")

    params = PROFILE_PARAMS.get(perfil, {})
    grid   = PARAM_GRID.get(perfil, {})

    if not optimize:
        combos = [(
            params["sl_mult"],
            params["tp1_mult"],
            params["tp3_mult"],
            params.get("max_hold_h", 24),
        )]
    else:
        combos = [
            (sl, tp1, tp3, hold)
            for sl   in grid.get("sl_mult",    [params["sl_mult"]])
            for tp1  in grid.get("tp1_mult",   [params["tp1_mult"]])
            for tp3  in grid.get("tp3_mult",   [params["tp3_mult"]])
            for hold in grid.get("max_hold_h", [params.get("max_hold_h", 24)])
            if tp1 < tp3
        ]
        print(f"  Combinaciones a probar: {len(combos)}")

    # Cargar datos de todos los tokens del perfil
    dfs: dict[str, pd.DataFrame] = {}
    print(f"\n  Cargando datos...")
    for sym in symbols:
        df = _load_symbol_df(sym)
        if df is not None:
            dfs[sym] = df
            print(f"    OK  {sym:<12} {len(df)} velas")
        else:
            print(f"    --  {sym:<12} sin datos en disco")

    if not dfs:
        print(f"  Sin datos para el perfil {perfil}")
        print(f"  Ejecuta: python training/profiler.py --all")
        return {}

    # Probar cada combinacion
    best_result  : Optional[TrainingResult] = None
    best_exp     = -999.0
    all_results  : list[TrainingResult] = []

    print(f"\n  Probando {len(combos)} combo(s) sobre {len(dfs)} tokens...\n")
    print(f"  {'SL':>5} {'TP1':>5} {'TP3':>5} {'Hold':>5}"
          f" {'N':>6} {'WR':>7} {'PF':>6} {'Exp':>8}  Estado")
    print(f"  {SEP}")

    for sl, tp1, tp3, hold in combos:
        tp2 = (tp1 + tp3) / 2
        all_trades = []
        for sym, df in dfs.items():
            # symbol en formato que CandleByCandle espera
            sym_full = f"{sym}/USDT:USDT"
            try:
                trades = run_backtest_with_params(df, sym_full, sl, tp1, tp3, hold)
                all_trades.extend(trades)
            except Exception as e:
                print(f"  WARN {sym}: {e}")
                continue

        m       = calcular_metricas(all_trades)
        n       = m.get("n_trades", 0)
        wr      = m.get("win_rate", 0.0)
        pf      = m.get("profit_factor", 0.0)
        exp     = m.get("expectativa", -999.0)
        aprueba = m.get("aprueba", False)

        if n < MIN_TRADES_FOR_STATS:
            estado = f"pocos ({n})"
        elif aprueba:
            estado = "APRUEBA"
        else:
            estado = "no aprueba"

        print(f"  {sl:>5.1f} {tp1:>5.1f} {tp3:>5.1f} {hold:>4}h"
              f" {n:>6} {wr*100:>6.1f}% {pf:>6.2f}"
              f" ${exp:>7.2f}  {estado}")

        r = TrainingResult(
            perfil=perfil,
            symbols=",".join(dfs.keys()),
            sl_mult=sl, tp1_mult=tp1, tp2_mult=round(tp2, 2), tp3_mult=tp3,
            max_hold_h=hold, n_trades=n, win_rate=wr,
            profit_factor=pf, expectativa=exp,
            avg_win_pct=m.get("avg_win_pct", 0.0),
            avg_loss_pct=m.get("avg_loss_pct", 0.0),
            max_drawdown_pct=m.get("max_drawdown_pct", 0.0),
            recovery_factor=m.get("recovery_factor", 0.0),
            aprueba=aprueba,
        )
        all_results.append(r)

        if exp > best_exp and n >= MIN_TRADES_FOR_STATS:
            best_exp    = exp
            best_result = r

    if best_result:
        best_result.mejor_combo = True

    # Mostrar ganador
    print(f"\n  {SEP}")
    if best_result:
        print(f"  MEJOR COMBO para {perfil}:")
        print(f"    SL={best_result.sl_mult}x  TP1={best_result.tp1_mult}x"
              f"  TP2={best_result.tp2_mult}x  TP3={best_result.tp3_mult}x"
              f"  Hold={best_result.max_hold_h}h")
        print(f"    WR={best_result.win_rate*100:.1f}%"
              f"  PF={best_result.profit_factor:.2f}"
              f"  Expectativa=${best_result.expectativa:.2f}"
              f"  Trades={best_result.n_trades}")

        cur_sl  = params.get("sl_mult", "?")
        cur_tp1 = params.get("tp1_mult", "?")
        cur_tp3 = params.get("tp3_mult", "?")
        if (best_result.sl_mult  != cur_sl
                or best_result.tp1_mult != cur_tp1
                or best_result.tp3_mult != cur_tp3):
            print(f"\n  SUGERENCIA DE CAMBIO:")
            print(f"    Actual  : SL={cur_sl}x  TP1={cur_tp1}x  TP3={cur_tp3}x")
            print(f"    Optimo  : SL={best_result.sl_mult}x"
                  f"  TP1={best_result.tp1_mult}x  TP3={best_result.tp3_mult}x")
    else:
        print(f"  Sin combo valida para {perfil}")
        print(f"  Necesitas mas datos o ajustar PARAM_GRID")

    return {
        "perfil"    : perfil,
        "n_tokens"  : len(dfs),
        "n_combos"  : len(combos),
        "mejor"     : asdict(best_result) if best_result else None,
        "todos"     : [asdict(r) for r in all_results],
        "timestamp" : datetime.now(timezone.utc).isoformat(),
    }


# ══════════════════════════════════════════════════════════════════════════════
# COMANDOS CLI
# ══════════════════════════════════════════════════════════════════════════════

def cmd_train(args) -> None:
    profiles = _load_profiles()

    if not profiles:
        print("\n  Sin perfiles guardados.")
        print("  Primero ejecuta: python training/profiler.py --all")
        return

    # Agrupar tokens limpios por perfil
    by_perfil: dict[str, list[str]] = {}
    for clean_sym, data in profiles.items():
        perf = data.get("profile", "CHOPPY")
        by_perfil.setdefault(perf, []).append(clean_sym)

    # Filtro --perfil
    if args.perfil:
        target = args.perfil.upper()
        by_perfil = {k: v for k, v in by_perfil.items()
                     if k.upper().replace(" ", "_") == target.replace(" ", "_")
                     or k.upper() == target}
        if not by_perfil:
            print(f"  Perfil '{args.perfil}' no encontrado")
            print(f"  Disponibles: {sorted(by_perfil.keys())}")
            return

    # Filtro --symbol
    if args.symbol:
        clean = args.symbol.upper().replace("USDT", "").replace("/", "").strip()
        perf  = profiles.get(clean, {}).get("profile", "CHOPPY")
        by_perfil = {perf: [clean]}

    all_results: dict = {}
    t0 = time.time()

    for perfil, symbols in by_perfil.items():
        result = train_profile(perfil, symbols, optimize=args.optimize)
        if not result:
            continue
        all_results[perfil] = result

        # Si --optimize, actualizar los params en symbol_profiles.json
        if args.optimize and result.get("mejor"):
            mejor = result["mejor"]
            for clean_sym in symbols:
                if clean_sym in profiles:
                    profiles[clean_sym]["params"]["sl_mult"]    = mejor["sl_mult"]
                    profiles[clean_sym]["params"]["tp1_mult"]   = mejor["tp1_mult"]
                    profiles[clean_sym]["params"]["tp2_mult"]   = mejor["tp2_mult"]
                    profiles[clean_sym]["params"]["tp3_mult"]   = mejor["tp3_mult"]
                    profiles[clean_sym]["params"]["max_hold_h"] = mejor["max_hold_h"]

    # Guardar resultados
    os.makedirs(os.path.dirname(RESULTS_FILE), exist_ok=True)
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    if args.optimize and all_results:
        _save_profiles(profiles)
        print(f"\n  Perfiles actualizados con parametros optimos")
        print(f"  -> {PROFILES_FILE}")

    elapsed = time.time() - t0
    print(f"\n  {'='*65}")
    print(f"  ENTRENAMIENTO COMPLETO")
    print(f"  Tiempo: {elapsed/60:.1f} min")
    print(f"  Perfiles entrenados: {len(all_results)}")
    print(f"  Resultados: {RESULTS_FILE}")
    print(f"  {'='*65}\n")

    cmd_show(args)


def cmd_show(_) -> None:
    if not os.path.exists(RESULTS_FILE):
        print("\n  Sin resultados de entrenamiento.")
        print("  Ejecuta: python training/trainer.py")
        return

    with open(RESULTS_FILE, encoding="utf-8") as f:
        results = json.load(f)

    SEP = "=" * 65
    print(f"\n  {SEP}")
    print(f"  RESULTADOS DE ENTRENAMIENTO  ({len(results)} perfiles)")
    print(f"  {SEP}")

    for perfil, data in results.items():
        mejor = data.get("mejor")
        print(f"\n  Perfil : {perfil}")
        print(f"  Tokens : {data.get('n_tokens', 0)}"
              f"  |  Combos: {data.get('n_combos', 0)}")
        if mejor:
            estado = "APRUEBA" if mejor.get("aprueba") else "no aprueba"
            print(f"  Mejor  : {estado}")
            print(f"    SL={mejor['sl_mult']}x  TP1={mejor['tp1_mult']}x"
                  f"  TP2={mejor['tp2_mult']}x  TP3={mejor['tp3_mult']}x"
                  f"  Hold={mejor['max_hold_h']}h")
            print(f"    WR={mejor['win_rate']*100:.1f}%"
                  f"  PF={mejor['profit_factor']:.2f}"
                  f"  Exp=${mejor['expectativa']:.2f}"
                  f"  Trades={mejor['n_trades']}")
        else:
            print(f"  Mejor  : sin resultado valido")

    print(f"\n  {SEP}\n")


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Trainer -- Backtesting por Perfil de Token"
    )
    parser.add_argument("--perfil",   type=str, default=None,
                        help="Perfil especifico (ej: SPIKE_RAPIDO)")
    parser.add_argument("--symbol",   type=str, default=None,
                        help="Token especifico (ej: VANRY)")
    parser.add_argument("--optimize", action="store_true",
                        help="Probar todas las combinaciones del grid")
    parser.add_argument("--show",     action="store_true",
                        help="Mostrar resultados guardados")
    args = parser.parse_args()

    if args.show:
        cmd_show(args)
    else:
        cmd_train(args)


if __name__ == "__main__":
    main()
