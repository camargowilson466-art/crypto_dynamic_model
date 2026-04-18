"""
descargar_btc_2022.py — Descarga BTC/USDT 1d 2022 desde Binance API publica.

Endpoint: https://api.binance.com/api/v3/klines
Sin autenticacion, sin rate limit relevante para 1 request.
Rango: 2022-01-01 00:00 UTC a 2022-12-31 23:59 UTC
Intervalo: 1d  (~365 velas, 1 request)

Guarda en: data/historical_backtest/BTC_USDT_1d_2022.csv
Formato compatible con pd.read_csv indice=timestamp UTC.
"""
from __future__ import annotations
import os
import sys
import json
from datetime import datetime, timezone
from pathlib import Path

import requests
import pandas as pd

# ── Parametros ────────────────────────────────────────────────
SYMBOL   = "BTCUSDT"
INTERVAL = "1d"
START    = datetime(2022, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
END      = datetime(2022, 12, 31, 23, 59, 59, tzinfo=timezone.utc)
LIMIT    = 1000  # max per request; necesitamos 365, sobra

HERE       = Path(__file__).parent
DEST_DIR   = HERE / "data" / "historical_backtest"
DEST_FILE  = DEST_DIR / "BTC_USDT_1d_2022.csv"
MANIFEST   = DEST_DIR / "manifest_historical.json"

URL = "https://api.binance.com/api/v3/klines"


def ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def descargar():
    print("=" * 70)
    print(f"Descarga BTC/USDT 1d — Binance API publica")
    print("=" * 70)
    print(f"Symbol    : {SYMBOL}")
    print(f"Interval  : {INTERVAL}")
    print(f"Rango     : {START.date()} -> {END.date()}")
    print(f"Destino   : {DEST_FILE}")
    print()

    params = {
        "symbol": SYMBOL,
        "interval": INTERVAL,
        "startTime": ms(START),
        "endTime": ms(END),
        "limit": LIMIT,
    }

    print(f"GET {URL}")
    print(f"  startTime = {ms(START)}  ({START.isoformat()})")
    print(f"  endTime   = {ms(END)}  ({END.isoformat()})")
    print()

    resp = requests.get(URL, params=params, timeout=30)
    if resp.status_code != 200:
        print(f"  ERROR HTTP {resp.status_code}: {resp.text[:300]}")
        sys.exit(1)

    raw = resp.json()
    print(f"  HTTP 200 OK  -->  {len(raw)} klines recibidas")

    if len(raw) == 0:
        print("  ERROR: respuesta vacia")
        sys.exit(1)

    # Binance klines format:
    # [open_time, open, high, low, close, volume, close_time,
    #  quote_vol, n_trades, taker_buy_base, taker_buy_quote, ignore]
    rows = []
    for k in raw:
        rows.append({
            "timestamp": pd.to_datetime(int(k[0]), unit="ms", utc=True),
            "open"     : float(k[1]),
            "high"     : float(k[2]),
            "low"      : float(k[3]),
            "close"    : float(k[4]),
            "volume"   : float(k[5]),
            "close_time": pd.to_datetime(int(k[6]), unit="ms", utc=True),
            "quote_volume": float(k[7]),
            "n_trades" : int(k[8]),
        })

    df = pd.DataFrame(rows)
    df = df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)

    # ── Validacion ──
    print()
    print("VALIDACION:")
    n = len(df)
    print(f"  n_velas            : {n}")
    print(f"  primera fecha      : {df['timestamp'].iloc[0]}")
    print(f"  ultima fecha       : {df['timestamp'].iloc[-1]}")
    esperadas = (END.date() - START.date()).days + 1  # 365 dias
    print(f"  esperadas (dias)   : {esperadas}")
    if n != esperadas:
        print(f"  AVISO: n={n} != esperadas={esperadas}")
    else:
        print(f"  OK: coincide con 365 dias")

    # Chequear continuidad
    gaps = df['timestamp'].diff().dropna()
    gaps_anomalos = gaps[gaps != pd.Timedelta(days=1)]
    if len(gaps_anomalos) > 0:
        print(f"  AVISO: {len(gaps_anomalos)} gaps no-diarios detectados:")
        for i, g in gaps_anomalos.items():
            print(f"    idx {i}: gap={g}")
    else:
        print(f"  OK: continuidad diaria sin gaps")

    # Stats basicas
    print()
    print("STATS:")
    print(f"  precio open   (primera): {df['open'].iloc[0]:>12,.2f}")
    print(f"  precio close  (primera): {df['close'].iloc[0]:>12,.2f}")
    print(f"  precio close  (ultima) : {df['close'].iloc[-1]:>12,.2f}")
    print(f"  cambio anual          : {100*(df['close'].iloc[-1]/df['open'].iloc[0]-1):>12,.2f}%")
    print(f"  precio max            : {df['high'].max():>12,.2f}  "
          f"fecha: {df.loc[df['high'].idxmax(),'timestamp'].date()}")
    print(f"  precio min            : {df['low'].min():>12,.2f}  "
          f"fecha: {df.loc[df['low'].idxmin(),'timestamp'].date()}")
    print(f"  volumen total BTC     : {df['volume'].sum():>12,.0f}")
    print(f"  volumen total USDT    : {df['quote_volume'].sum():>12,.0f}")

    # ── Guardar ──
    DEST_DIR.mkdir(parents=True, exist_ok=True)

    # CSV principal con las columnas estandar que usa el resto del bot
    df_save = df[['timestamp', 'open', 'high', 'low', 'close', 'volume']].copy()
    df_save.to_csv(DEST_FILE, index=False)

    # CSV extendido (por si luego se necesita quote_volume, n_trades)
    ext_file = DEST_DIR / "BTC_USDT_1d_2022_extended.csv"
    df.to_csv(ext_file, index=False)

    # Manifest
    manifest = {
        "symbol": "BTC/USDT",
        "interval": INTERVAL,
        "start_date": str(START.date()),
        "end_date": str(END.date()),
        "n_candles": n,
        "source": "https://api.binance.com/api/v3/klines",
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "file": str(DEST_FILE.relative_to(HERE)),
        "extended_file": str(ext_file.relative_to(HERE)),
        "price_first_open": float(df['open'].iloc[0]),
        "price_last_close": float(df['close'].iloc[-1]),
        "year_change_pct": float(100 * (df['close'].iloc[-1] / df['open'].iloc[0] - 1)),
        "high_max": float(df['high'].max()),
        "low_min": float(df['low'].min()),
    }
    with open(MANIFEST, "w") as f:
        json.dump(manifest, f, indent=2, default=str)

    print()
    print("GUARDADO:")
    print(f"  {DEST_FILE}  ({DEST_FILE.stat().st_size/1024:.1f} KB)")
    print(f"  {ext_file}  ({ext_file.stat().st_size/1024:.1f} KB)")
    print(f"  {MANIFEST}")

    return df


if __name__ == "__main__":
    descargar()
