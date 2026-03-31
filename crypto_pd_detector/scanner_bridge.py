"""
scanner_bridge.py — Integra el scanner del Bot A (crypto_dynamic_model) como
fuente de watchlist para el P&D Detector.

Corre el scanner síncrono de Bot A en un thread executor para no bloquear
el event loop del P&D Detector. Los símbolos con score > umbral se pasan a
fetcher.update_watchlist() automáticamente.

El path a Bot A se resuelve de forma RELATIVA al directorio de este archivo:
  scanner_bridge.py está en:  crypto_pd_detector/
  Bot A (crypto_dynamic_model) está en: ../crypto_dynamic_model/

No se hardcodea ninguna ruta absoluta.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys

logger = logging.getLogger(__name__)

# ── Auto-detección de la ruta de Bot A (relativa a este archivo) ──────────────
_THIS_DIR   = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT  = os.path.normpath(os.path.join(_THIS_DIR, ".."))
_BOT1_ROOT  = os.path.normpath(os.path.join(_REPO_ROOT, "crypto_dynamic_model"))

# Umbral mínimo de score del scanner de Bot A para incluir en la watchlist
_SCORE_MIN = 45


def _run_scanner_sync() -> list[str]:
    """
    Corre el scanner de Bot A (momentum_scanner.run_scanner) de forma síncrona.
    Retorna lista de símbolos limpios (ej: ["BTCUSDT", "ETHUSDT", ...]).
    Retorna [] ante cualquier error (graceful fallback).
    """
    # Asegurar que Bot A está en sys.path para importar sus módulos
    for _p in [_BOT1_ROOT, os.path.join(_BOT1_ROOT, "crypto_dynamic_model")]:
        if _p not in sys.path:
            sys.path.insert(0, _p)

    # ── Importar módulos de Bot A ─────────────────────────────────────────────
    try:
        from crypto_dynamic_model.data.binance_connector import connect as _connect
        from crypto_dynamic_model.scanner.momentum_scanner import run_scanner as _run_scanner
    except ImportError:
        # Fallback: intento de importación directa si el paquete ya está en path
        try:
            from data.binance_connector import connect as _connect          # type: ignore
            from scanner.momentum_scanner import run_scanner as _run_scanner  # type: ignore
        except ImportError as e:
            logger.error(
                "[BRIDGE] No se pudo importar Bot A desde %s — %s",
                _BOT1_ROOT, e,
            )
            return []

    # ── Conectar al exchange ──────────────────────────────────────────────────
    try:
        exchange = _connect()
        logger.info("[BRIDGE] Exchange conectado OK")
    except Exception as e:
        logger.error("[BRIDGE] Fallo al conectar exchange: %s", e)
        return []

    # ── Ejecutar scanner de Bot A ─────────────────────────────────────────────
    try:
        results, _reversal = _run_scanner(exchange)
    except Exception as e:
        logger.error("[BRIDGE] run_scanner falló: %s", e)
        return []

    # ── Convertir resultados al formato de watchlist ──────────────────────────
    symbols_out: list[str] = []
    for r in results:
        score = r.get("score", 0)
        if score < _SCORE_MIN:
            continue
        sym = r.get("symbol", "")
        if not sym:
            continue
        # Normalizar: "BTC/USDT:USDT" → "BTCUSDT", "BTC/USDT" → "BTCUSDT"
        clean = sym.split(":")[0].replace("/", "")
        if clean and clean not in symbols_out:
            symbols_out.append(clean)
            logger.debug("[BRIDGE] %s → score=%.1f ✓", clean, score)

    logger.info(
        "[BRIDGE] Scanner Bot A completado — %d/%d símbolos pasaron umbral (score≥%d)",
        len(symbols_out), len(results), _SCORE_MIN,
    )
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
