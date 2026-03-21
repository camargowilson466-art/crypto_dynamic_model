"""
scanner_bridge.py — Integra el scanner del Bot A como fuente de watchlist.

Corre el scanner síncrono de Bot A en un thread executor para no bloquear
el event loop del P&D Detector. Los símbolos con score > SCORE_THRESHOLD
se pasan a fetcher.update_watchlist() automáticamente.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import os

logger = logging.getLogger(__name__)

# Agregar la ruta del Bot A al path para importar sus módulos
_BOT_A_PATH = r"C:\Users\camar\Documents\Bots\Antes del Momentum\altcoin_momentum_scanner"


def _run_scanner_sync() -> list[str]:
    import importlib.util

    def load(relative_path):
        full_path = os.path.join(_BOT_A_PATH, relative_path)
        spec = importlib.util.spec_from_file_location(relative_path, full_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    try:
        exchange_connector = load("data/exchange_connector.py")
        ohlcv_loader       = load("data/ohlcv_loader.py")
        orderbook_loader   = load("data/orderbook_loader.py")
        atr_mod            = load("features/atr.py")
        gann_mod           = load("features/gann.py")
        volume_mod         = load("features/volume_profile.py")
        liquidity_mod      = load("features/liquidity.py")
        compression_mod    = load("signals/compression.py")
        scoring_mod        = load("scoring/momentum_score.py")
        settings           = load("config/settings.py")
    except Exception as e:
        logger.error("[BRIDGE] Import error from Bot A: %s", e)
        return []

    try:
        exchange = exchange_connector.connect_exchange()
        markets = exchange.load_markets()
    except Exception as e:
        logger.error("[BRIDGE] Exchange connection failed: %s", e)
        return []

    symbols = [s for s in markets if "/USDT" in s and ":" not in s]
    logger.info("[BRIDGE] Scanner starting — %d USDT symbols to evaluate", len(symbols))

    results = []

    for symbol in symbols:
        try:
            df = ohlcv_loader.load_ohlcv(exchange, symbol, settings.TIMEFRAME, settings.LOOKBACK)

            if df is None or len(df) < 40:
                continue

            atr = atr_mod.compute_atr(df)
            atr_signal      = compression_mod.atr_compression(atr)
            gann_signal     = gann_mod.gann_breakout(df["close"].values)
            volume_signal   = volume_mod.volume_cluster(df)
            bids, asks      = orderbook_loader.load_orderbook(exchange, symbol)
            liquidity_signal = liquidity_mod.liquidity_imbalance(bids, asks)

            score = scoring_mod.momentum_score(
                atr_signal, gann_signal, volume_signal, liquidity_signal
            )

            if score > settings.SCORE_THRESHOLD:
                clean = symbol.replace("/", "")
                results.append((clean, score))
                logger.debug("[BRIDGE] %s → score=%.2f ✓", clean, score)

        except Exception as e:
            logger.debug("[BRIDGE] %s skipped: %s", symbol, e)
            continue

    results.sort(key=lambda x: x[1], reverse=True)
    symbols_out = [s for s, _ in results]
    logger.info("[BRIDGE] Scanner done — %d symbols passed threshold", len(symbols_out))
    return symbols_out


async def run_scanner_bridge(fetcher) -> None:
    """
    Corre el scanner de Bot A en un thread y pasa los resultados
    al fetcher del P&D Detector via update_watchlist().
    """
    logger.info("[BRIDGE] Running Bot A scanner in thread executor...")
    try:
        symbols = await asyncio.get_running_loop().run_in_executor(None, _run_scanner_sync)

        if symbols:
            await fetcher.update_watchlist(symbols)
            logger.info("[BRIDGE] Watchlist updated with %d symbols from Bot A", len(symbols))
        else:
            logger.warning("[BRIDGE] Scanner returned 0 symbols — watchlist unchanged")

    except Exception as e:
        logger.exception("[BRIDGE] Unexpected error: %s", e)


async def scanner_bridge_loop(fetcher, interval_minutes: int = 30) -> None:
    """
    Loop que refresca la watchlist desde Bot A cada interval_minutes.
    Se corre como tarea paralela en el Orchestrator.
    """
    while True:
        await run_scanner_bridge(fetcher)
        logger.info("[BRIDGE] Next refresh in %d minutes", interval_minutes)
        await asyncio.sleep(interval_minutes * 60)
