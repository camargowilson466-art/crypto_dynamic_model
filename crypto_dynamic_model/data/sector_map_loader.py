"""
sector_map_loader.py — Carga y consulta del mapa de sectores
=============================================================
Interfaz O(1) para clasificar tokens por pipeline y sector.

Uso:
    from data.sector_map_loader import get_pipeline, get_sector, get_token_info

    get_pipeline("BTC")        → "A_LARGE"
    get_pipeline("DEGO")       → "B"
    get_pipeline("1000PEPE")   → "C"
    get_pipeline("UNKNOWN_X")  → "UNKNOWN"

    get_sector("FET")          → "AI"
    get_sector("XAG")          → "COMMODITY"

    get_sector_members("AI")   → ["FET", "AGIX", "OCEAN", ...]
    get_pipeline_members("B")  → ["SOL", "APT", "NEAR", ...]
"""

import json
import os
from typing import Optional

_MAP_PATH = os.path.join(os.path.dirname(__file__), "sector_map.json")

# Cache en módulo — se carga una sola vez
_TOKEN_MAP: dict = {}        # base_symbol → {pipeline, sector}
_SECTOR_INDEX: dict = {}     # sector → [base_symbols]
_PIPELINE_INDEX: dict = {}   # pipeline → [base_symbols]
_loaded = False


def _load() -> None:
    global _TOKEN_MAP, _SECTOR_INDEX, _PIPELINE_INDEX, _loaded
    if _loaded:
        return
    try:
        with open(_MAP_PATH, encoding="utf-8") as f:
            data = json.load(f)
        _TOKEN_MAP = data.get("tokens", {})

        # Construir índices inversos
        for sym, info in _TOKEN_MAP.items():
            pip = info.get("pipeline", "UNKNOWN")
            sec = info.get("sector",   "UNKNOWN")
            _SECTOR_INDEX.setdefault(sec, []).append(sym)
            _PIPELINE_INDEX.setdefault(pip, []).append(sym)

        _loaded = True
    except Exception:
        _loaded = True   # evitar reintentos continuos si el archivo falla


def _normalize(symbol: str) -> str:
    """Extrae el base symbol limpio: 'BTC/USDT:USDT' → 'BTC'."""
    return symbol.upper().split("/")[0].split(":")[0].strip()


def get_pipeline(symbol: str) -> str:
    """
    Retorna el pipeline del token: A_LARGE | A_MID | A_COMMODITY | B | C | UNKNOWN.
    UNKNOWN = token no clasificado → usar reglas generales del bot.
    """
    _load()
    return _TOKEN_MAP.get(_normalize(symbol), {}).get("pipeline", "UNKNOWN")


def get_sector(symbol: str) -> str:
    """
    Retorna el sector del token: AI | DEFI | GAMING | DEPIN | RWA | L1 | L2 |
    MEME | COMMODITY | LARGE_CAP | UNKNOWN.
    """
    _load()
    return _TOKEN_MAP.get(_normalize(symbol), {}).get("sector", "UNKNOWN")


def get_token_info(symbol: str) -> dict:
    """
    Retorna dict completo del token: {pipeline, sector}.
    {} si no clasificado.
    """
    _load()
    return dict(_TOKEN_MAP.get(_normalize(symbol), {}))


def get_sector_members(sector: str) -> list:
    """Retorna lista de base symbols clasificados en el sector dado."""
    _load()
    return list(_SECTOR_INDEX.get(sector.upper(), []))


def get_pipeline_members(pipeline: str) -> list:
    """Retorna lista de base symbols clasificados en el pipeline dado."""
    _load()
    return list(_PIPELINE_INDEX.get(pipeline.upper(), []))


def is_classified(symbol: str) -> bool:
    """True si el token tiene clasificación explícita en el mapa."""
    _load()
    return _normalize(symbol) in _TOKEN_MAP
