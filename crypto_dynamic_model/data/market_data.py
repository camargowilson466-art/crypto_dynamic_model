"""
market_data.py
================================================================
Descarga datos OHLCV de Binance con paginacion automatica.
Soporta hasta 5000+ velas haciendo multiples requests de 1000.
"""

import time as _time
import pandas as pd


def get_ohlcv(exchange, symbol: str,
              timeframe: str = "1h",
              limit:     int = 5000) -> pd.DataFrame:
    """
    Descarga hasta `limit` velas OHLCV paginando automaticamente.

    Binance permite maximo 1000 velas por request; esta funcion
    concatena los batches necesarios para cubrir el historial pedido.

    Retorna DataFrame con columnas:
        timestamp, open, high, low, close, volume
    """
    max_per_req = 1000
    tf_ms       = exchange.parse_timeframe(timeframe) * 1000
    candles_map: dict[int, list] = {}

    # Punto de inicio: lo suficientemente atras para cubrir `limit` velas
    now_ms = exchange.milliseconds()
    since  = now_ms - (limit + 50) * tf_ms

    while len(candles_map) < limit:
        remaining = limit - len(candles_map)
        batch_lim = min(max_per_req, remaining + 5)

        try:
            batch = exchange.fetch_ohlcv(
                symbol,
                timeframe = timeframe,
                since     = int(since),
                limit     = batch_lim,
            )
        except Exception:
            break

        if not batch:
            break

        for candle in batch:
            candles_map[candle[0]] = candle

        # Avanzar 'since' al tick siguiente al ultimo recibido
        since = batch[-1][0] + tf_ms

        # Si el batch fue mas corto de lo pedido, ya no hay mas datos
        if len(batch) < batch_lim:
            break

        # Respetar rate limit
        _time.sleep(max(exchange.rateLimit, 200) / 1000)

    if not candles_map:
        return pd.DataFrame(
            columns=["timestamp", "open", "high", "low", "close", "volume"]
        )

    # Ordenar por timestamp y recortar al limite pedido
    sorted_candles = sorted(candles_map.values(), key=lambda x: x[0])[-limit:]

    df = pd.DataFrame(sorted_candles, columns=[
        "timestamp", "open", "high", "low", "close", "volume"
    ])
    return df
