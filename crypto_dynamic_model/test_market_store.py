"""
test_market_store.py
====================
Verificacion rapida del MarketStore con 5 pares y 7 dias.

Ejecutar desde el directorio del proyecto:
    python test_market_store.py
"""

import time

# Test con ventana pequeña para no tardar
import data.market_store as _ms
_ms.MAX_DIAS = 7   # solo 7 dias para el test

from data.market_store import get_store

store = get_store()

# ── TEST 1: Estado inicial ─────────────────────────────────────────────────────
print("=== TEST 1: Estado inicial ===")
print(store.status())

# ── TEST 2: Primera actualización (5 pares) ───────────────────────────────────
print("\n=== TEST 2: Primera actualizacion (5 pares) ===")
t0 = time.time()
resumen = store.update_all(top_n=5, verbose=True)
elapsed = time.time() - t0
print(f"Tiempo: {elapsed:.1f}s")
print(f"Resumen: {resumen}")

# ── TEST 3: Segunda actualización (debe ser muy rápida) ───────────────────────
print("\n=== TEST 3: Segunda actualizacion (debe ser < 5s) ===")
t0 = time.time()
resumen2 = store.update_all(top_n=5, verbose=True)
elapsed2 = time.time() - t0
print(f"Tiempo: {elapsed2:.1f}s")
if elapsed2 < 5:
    print("RAPIDO OK")
else:
    print(f"LENTO: {elapsed2:.1f}s (esperado < 5s)")

# ── TEST 4: Leer datos ────────────────────────────────────────────────────────
print("\n=== TEST 4: Leer datos ===")
pares = store.get_universe()
print(f"Pares en universo: {len(pares)}")

if pares:
    sym = pares[0]
    df_15m = store.get_klines(sym, "15m", dias=7)
    df_1h  = store.get_klines(sym, "1h",  dias=7)
    if df_15m is not None:
        print(f"Klines {sym} 15m: {len(df_15m)} velas "
              f"(desde {df_15m.index[0].strftime('%Y-%m-%d')})")
        print(f"  Columnas: {list(df_15m.columns)}")
        print(f"  Ultimo cierre: {df_15m['close'].iloc[-1]:.4f}")
    else:
        print(f"Klines {sym} 15m: Sin datos")

    if df_1h is not None:
        print(f"Klines {sym} 1h: {len(df_1h)} velas")
    else:
        print(f"Klines {sym} 1h: Sin datos")

    df_taker = store.get_taker(sym)
    print(f"Taker {sym}: {'OK ' + str(len(df_taker)) + ' filas' if df_taker is not None else 'Sin datos'}")

    df_funding = store.get_funding(sym)
    print(f"Funding {sym}: {'OK ' + str(len(df_funding)) + ' filas' if df_funding is not None else 'Sin datos'}")

    df_oi = store.get_oi(sym)
    print(f"OI {sym}: {'OK ' + str(len(df_oi)) + ' filas' if df_oi is not None else 'Sin datos'}")

# ── TEST 5: Verificar formato para el backtester ──────────────────────────────
print("\n=== TEST 5: Formato backtester ===")
if pares:
    sym = pares[0]
    df = store.get_klines(sym, "15m", dias=7)
    if df is not None:
        import numpy as np
        reset = df.reset_index()
        ts_ms = reset["ts"].apply(lambda t: int(t.timestamp() * 1000)).values
        data  = reset[["open", "high", "low", "close", "volume"]].values
        klines = [[int(ts_ms[i])] + list(data[i]) for i in range(len(ts_ms))]
        print(f"Klines como lista: {len(klines)} velas")
        print(f"  Primer elemento: ts={klines[0][0]}, open={klines[0][1]:.4f}")
        print(f"  Ultimo elemento: ts={klines[-1][0]}, close={klines[-1][4]:.4f}")
        print("  Tipo ts: int OK" if isinstance(klines[0][0], int) else "  ERROR: ts no es int")
        print("  Tipo close: float OK" if isinstance(klines[-1][4], float) else "  ERROR: close no es float")

# ── TEST 6: Estado final ──────────────────────────────────────────────────────
print("\n=== TEST 6: Estado final ===")
print(store.status())

print("\n=== TODOS LOS TESTS COMPLETADOS ===")
