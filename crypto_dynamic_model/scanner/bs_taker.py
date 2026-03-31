"""
bs_taker.py — Buy/Sell ratio basado en taker volume real (Mejora C1)
=====================================================================
Reemplaza el orderbook-based buy_ratio por el taker long/short ratio
de Binance Futures, que mide exclusivamente el volumen de órdenes
taker (quienes pagan el spread agresivamente).

Ventaja sobre el orderbook:
  - El OB muestra intención (bids vs asks pasivos)
  - El taker ratio muestra ejecución real (quién compró/vendió agresivamente)
  - Más difícil de manipular (requiere capital real ejecutado, no solo limit orders)

Endpoint usado: GET /futures/data/takerlongshortRatio
Documentación: https://binance-docs.github.io/apidocs/futures/en/#taker-buy-sell-volume
"""

import logging
import time
from functools import lru_cache
from typing import Optional

import requests

log = logging.getLogger(__name__)

_TAKER_URL  = "https://fapi.binance.com/futures/data/takerlongshortRatio"
_TIMEOUT_S  = 3.0    # timeout HTTP ajustado — este endpoint es rápido
_CACHE_TTL  = 25     # segundos de caché (ciclo price_updater = 5s, rescan = 60s)

# Cache simple en memoria: {(symbol, period, limit): (ts, value)}
_cache: dict = {}


def _symbol_to_fapi(symbol: str) -> str:
    """Convierte 'BTC/USDT:USDT' o 'BTC/USDT' → 'BTCUSDT' para la API de Binance."""
    return (
        symbol
        .replace("/USDT:USDT", "USDT")
        .replace("/USDT",      "USDT")
        .replace("/", "")
        .upper()
    )


def get_bs_ratio_taker(
    symbol:   str,
    period:   str = "5m",
    ventanas: int = 3,
) -> tuple[float, dict]:
    """
    Retorna bs_ratio basado en taker buy/sell volume real.
    Promedia las últimas N ventanas para suavizar ruido puntual.

    Args:
        symbol:   Símbolo en cualquier formato (BTC/USDT:USDT, BTCUSDT, etc.)
        period:   Periodo del bucket ('5m', '15m', '1h')
        ventanas: Cuántos buckets promediar

    Returns:
        (bs_ratio: float, meta: dict)
        bs_ratio = buy_vol / (buy_vol + sell_vol), en [0.0, 1.0]
        0.50 si el endpoint falla (neutro — no sesga la decisión)
    """
    fapi_sym = _symbol_to_fapi(symbol)
    cache_key = (fapi_sym, period, ventanas)

    # Caché para evitar N llamadas repetidas en el mismo ciclo de 5s
    cached = _cache.get(cache_key)
    if cached is not None:
        ts, data = cached
        if time.time() - ts < _CACHE_TTL:
            return data

    try:
        resp = requests.get(
            _TAKER_URL,
            params={"symbol": fapi_sym, "period": period, "limit": ventanas},
            timeout=_TIMEOUT_S,
        )
        resp.raise_for_status()
        data_raw = resp.json()

        if not data_raw or not isinstance(data_raw, list):
            raise ValueError(f"Respuesta vacía para {fapi_sym}")

        total_buy  = sum(float(d["buyVol"])  for d in data_raw)
        total_sell = sum(float(d["sellVol"]) for d in data_raw)
        total      = total_buy + total_sell

        if total < 1e-9:
            log.warning("[BS_TAKER] %s volumen total=0 → fallback 0.50", fapi_sym)
            result = (0.50, {"fuente": "fallback_volumen_cero"})
        else:
            bs_ratio = round(total_buy / total, 4)
            meta = {
                "buy_vol":  round(total_buy,  2),
                "sell_vol": round(total_sell, 2),
                "periodo":  period,
                "ventanas": ventanas,
                "fuente":   "taker_volume",
                "symbol":   fapi_sym,
            }
            log.debug(
                "[BS_TAKER] %s | ratio=%.3f buy=%.0f sell=%.0f (%s×%s)",
                fapi_sym, bs_ratio, total_buy, total_sell, ventanas, period,
            )
            result = (bs_ratio, meta)

    except requests.exceptions.Timeout:
        log.warning("[BS_TAKER] Timeout para %s → fallback 0.50", fapi_sym)
        result = (0.50, {"fuente": "fallback_timeout", "symbol": fapi_sym})
    except Exception as e:
        log.warning("[BS_TAKER] Error para %s: %s → fallback 0.50", fapi_sym, e)
        result = (0.50, {"fuente": "fallback_error", "error": str(e), "symbol": fapi_sym})

    _cache[cache_key] = (time.time(), result)
    return result


def get_bs_ratio_combinado(symbol: str) -> float:
    """
    Combina 5m (peso 65%) y 15m (peso 35%) para mayor estabilidad.
    El 5m capta presión reciente; el 15m filtra el ruido puntual.

    Returns:
        float en [0.0, 1.0]
    """
    ratio_5m,  meta_5m  = get_bs_ratio_taker(symbol, period="5m",  ventanas=3)
    ratio_15m, meta_15m = get_bs_ratio_taker(symbol, period="15m", ventanas=2)

    combinado = round(ratio_5m * 0.65 + ratio_15m * 0.35, 4)

    fuente_5m  = meta_5m.get("fuente",  "?")
    fuente_15m = meta_15m.get("fuente", "?")
    log.debug(
        "[BS_TAKER] %s combinado=%.3f (5m=%.3f×0.65 + 15m=%.3f×0.35) fuentes=%s/%s",
        symbol, combinado, ratio_5m, ratio_15m, fuente_5m, fuente_15m,
    )

    return combinado


def limpiar_cache() -> None:
    """Elimina entradas de caché expiradas. Llamar periódicamente si se desea."""
    ahora = time.time()
    expiradas = [k for k, (ts, _) in _cache.items() if ahora - ts >= _CACHE_TTL]
    for k in expiradas:
        del _cache[k]
