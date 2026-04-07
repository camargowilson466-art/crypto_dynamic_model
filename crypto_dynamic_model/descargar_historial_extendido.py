"""
descargar_historial_extendido.py
================================
Descarga historial completo de PAXGUSDT desde Binance SPOT API
y lo guarda en el MarketStore para backtesting extendido.

Binance Futures PAXGUSDT solo existe desde 2025-03-27 (~375 dias).
Binance SPOT    PAXGUSDT existe desde 2020-08-28 (~2047 dias).

Para validar el edge con N>=200 trades necesitamos el historial SPOT.

Uso:
    python descargar_historial_extendido.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

# Path setup
_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pandas as pd
from data.market_store import get_store, KLINES_DIR, EXTENDED_DIAS


def main() -> None:
    store = get_store()

    print("=" * 60)
    print("  DESCARGA DE HISTORIAL EXTENDIDO — BINANCE SPOT")
    print("=" * 60)

    # ── Estado actual ─────────────────────────────────────────
    print("\n[1/3] Estado actual del MarketStore:\n")
    for sym in ["PAXGUSDT"]:
        path = KLINES_DIR / f"{sym}_15m.parquet"
        if path.exists():
            df = pd.read_parquet(path)
            dias = len(df) * 15 / 60 / 24
            print(f"  {sym}: {len(df):,} velas ({dias:.1f} dias)")
            print(f"    Desde: {df.index[0]}")
            print(f"    Hasta: {df.index[-1]}")
        else:
            print(f"  {sym}: SIN DATOS")
    print()

    # ── Descargar SPOT extendido ──────────────────────────────
    print("[2/3] Descargando PAXGUSDT desde Binance SPOT...\n")
    t0 = time.time()

    df_ext = store.download_spot_extended(
        symbol    = "PAXGUSDT",
        interval  = "15m",
        desde_str = "2020-08-01T00:00:00Z",
        verbose   = True,
    )

    elapsed = time.time() - t0
    print(f"\n  Descarga completada en {elapsed:.1f}s")

    if df_ext.empty:
        print("  ERROR: No se pudo descargar historial SPOT")
        return

    # ── Tambien descargar 1h para HMM ────────────────────────
    print("\n  Descargando tambien timeframe 1h...")
    store.download_spot_extended(
        symbol    = "PAXGUSDT",
        interval  = "1h",
        desde_str = "2020-08-01T00:00:00Z",
        verbose   = True,
    )

    # ── Verificacion final ────────────────────────────────────
    print("\n[3/3] Verificacion final:\n")
    for tf in ["15m", "1h"]:
        path = KLINES_DIR / f"PAXGUSDT_{tf}.parquet"
        if path.exists():
            df = pd.read_parquet(path)
            dias = len(df) * (15 if tf == "15m" else 60) / 60 / 24
            print(f"  PAXGUSDT {tf}: {len(df):,} velas ({dias:.1f} dias)")
            print(f"    Desde: {df.index[0]}")
            print(f"    Hasta: {df.index[-1]}")
            size_mb = path.stat().st_size / 1_048_576
            print(f"    Archivo: {size_mb:.1f} MB")
        else:
            print(f"  PAXGUSDT {tf}: FALLO")

    # ── Estimacion de trades ──────────────────────────────────
    path_15m = KLINES_DIR / "PAXGUSDT_15m.parquet"
    if path_15m.exists():
        df = pd.read_parquet(path_15m)
        dias_total = len(df) * 15 / 60 / 24
        # Ratio del backtest calibrado: 34 trades en 180 dias = 1 trade / 5.3 dias
        trades_est = int(dias_total / 5.3)
        print(f"\n  Estimacion de trades (ratio 1/5.3d):")
        print(f"    Dias totales: {dias_total:.0f}")
        print(f"    Trades estimados: ~{trades_est}")
        print(f"    N>=200: {'SI' if trades_est >= 200 else 'NO'}")

        if trades_est >= 200:
            print(f"\n  Para correr el backtest extendido:")
            print(f"    python run_single_pair.py --symbols PAXGUSDT --dias {int(dias_total) - 60}")
        else:
            print(f"\n  NOTA: N<200 con solo PAXG.")
            print(f"  Considerar combinar PAXG + XAG para validacion conjunta.")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
