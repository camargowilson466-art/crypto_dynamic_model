"""
run_backtest_full.py
====================
1. Actualiza MarketStore con 100 pares / 180 dias (descarga unica).
2. Corre el backtester completo (lee del store — rapido).
3. Imprime resumen de calibration.json.

Ejecutar desde el directorio del proyecto:
    python run_backtest_full.py
"""

import sys, time, json, os
sys.path.insert(0, ".")

# ── PASO 1: Actualizar MarketStore ─────────────────────────────────────────────
print("=" * 60)
print("PASO 1: Actualizar MarketStore")
print("100 pares x 180 dias — primera vez: 30-60 min")
print("Actualizaciones siguientes: < 1 min")
print("=" * 60)

import data.market_store as _ms
_ms.MAX_DIAS = 180   # restaurar al valor real (el test lo habia puesto a 7)

from data.market_store import get_store
store = get_store()

status = store.status()
print(f"\nEstado actual del store:")
print(f"  Pares universo: {status['pares_universo']}")
print(f"  Archivos 15m:   {status['archivos_15m']}")
print(f"  Archivos 1h:    {status['archivos_1h']}")
print(f"  Disco:          {status['tamanio_mb']} MB")

t0 = time.time()
resumen = store.update_all(top_n=100, verbose=True)
t_store = time.time() - t0

print(f"\nStore listo: {resumen['pares_ok']} pares, "
      f"{resumen['velas_nuevas']} velas nuevas, "
      f"{t_store/60:.1f} min")

status2 = store.status()
print(f"  Archivos 15m:   {status2['archivos_15m']}")
print(f"  Archivos 1h:    {status2['archivos_1h']}")
print(f"  Disco:          {status2['tamanio_mb']} MB")

if status2["archivos_15m"] < 50:
    print("\nERROR: el store tiene menos de 50 archivos 15m.")
    print("Verificar conexion a internet y volver a intentar.")
    sys.exit(1)

# ── PASO 2: Correr backtester completo ────────────────────────────────────────
print("\n" + "=" * 60)
print("PASO 2: Backtester completo (lee del store)")
print("100 pares x 120d walk-forward — estimado: 2-5 min")
print("=" * 60)

from trading.binance_backtester import run_backtest

t1 = time.time()
result = run_backtest(
    top_n        = 100,
    dias_total   = 120,
    dias_train   = 90,
    dias_val     = 30,
    paso         = 30,
    hmm_enabled  = True,
    forzar       = True,
)
t_bt = time.time() - t1

print(f"\nTiempo backtester: {t_bt/60:.1f} minutos")
print(f"\n{'='*60}")
print(f"RESULTADO:")
print(f"  ok:               {result.get('ok')}")
print(f"  win_rate:         {result.get('win_rate', 0):.1%}")
print(f"  rr_real:          {result.get('rr_real', 0):.2f}x")
print(f"  expectancy:       ${result.get('expectancy', 0):.4f}/trade")
print(f"  n_trades:         {result.get('n_trades', 0)}")
print(f"  ciclos_aprobados: {result.get('ciclos_aprobados', 0)}/{result.get('ciclos_totales', 0)}")
print(f"  hmm_entrenado:    {result.get('hmm_entrenado', False)}")
print(f"  overfitting:      {result.get('overfitting_detectado', False)}")
if result.get("error"):
    print(f"  error:            {result.get('error')}")

# ── PASO 3: Verificar calibration.json ───────────────────────────────────────
print("\n" + "=" * 60)
print("PASO 3: calibration.json")
print("=" * 60)

try:
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.json"), encoding="utf-8") as f:
        c = json.load(f)

    print(f"\nActualizado:    {c.get('actualizado_en', '?')}")
    print(f"Fuente:         {c.get('fuente', '?')}")
    print(f"Trades simul:   {c.get('n_trades_simulados', 0)}")
    print(f"Win rate:       {c.get('win_rate', 0):.1%}")
    print(f"RR real:        {c.get('rr_real', 0):.2f}x")
    print(f"Expectancy:     ${c.get('expectancy', 0):.4f}/trade")
    print(f"Kelly fraction: {c.get('kelly_fraction', 0):.3f}")

    print("\n--- Pesos score ---")
    pesos = c.get("pesos_score", {})
    for k, v in sorted(pesos.items(), key=lambda x: -x[1]):
        bar = "#" * int(v * 40)
        print(f"  {k:3}: {bar} {v:.4f}")

    print("\n--- Kelly por senal ---")
    kelly = c.get("kelly_por_senal", c.get("kelly_por_señal", {}))
    if kelly:
        for senal, data in sorted(kelly.items(), key=lambda x: -x[1].get("f", 0)):
            print(f"  {senal:20}: f={data['f']:.3f}  "
                  f"WR={data['WR']:.1%}  "
                  f"RR={data['RR']:.2f}x  "
                  f"n={data['n']}")
    else:
        print("  vacio — pocos trades por tipo de senal")

    print("\n--- Markov top 5 pares (mayor WW) ---")
    markov = c.get("markov", {})
    if markov:
        top5 = sorted(markov.items(), key=lambda x: -x[1].get("WW", 0))[:5]
        for sym, m in top5:
            print(f"  {sym:15}: WW={m['WW']:.1%}  LL={m['LL']:.1%}  n={m['n']}")
    else:
        print("  vacio — pocos trades por par")

    print("\n--- Mejores horas UTC ---")
    print(f"  Mejores: {c.get('mejores_horas_utc', [])}")
    print(f"  Peores:  {c.get('peores_horas_utc', [])}")

    print("\n--- Walk-Forward ---")
    wf = c.get("walk_forward", {})
    print(f"  Ciclos:             {wf.get('ciclos_totales', wf.get('ciclos', '?'))}")
    print(f"  Aprobados:          {wf.get('ciclos_aprobados', '?')}")
    print(f"  Rechazados overfitting: {wf.get('overfit_rechazados', '?')}")

except FileNotFoundError:
    print("calibration.json no encontrado — el backtester no actualizó (todos los ciclos rechazados)")
except Exception as e:
    print(f"Error leyendo calibration.json: {e}")

print(f"\n{'='*60}")
print(f"TIEMPO TOTAL: {(time.time()-t0)/60:.1f} minutos")
print(f"{'='*60}")
