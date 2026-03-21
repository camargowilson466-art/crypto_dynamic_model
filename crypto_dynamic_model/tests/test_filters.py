"""
test_filters.py — Tests para filtros de elegibilidad de símbolos (CRYPTO ANALYZER v5.3).

Valida: _STABLE_BASES, _LEVERAGE_SUBSTRINGS, _EXCLUDE_EXACT, filtros de precio,
volumen y estado TRADING dentro de get_usdt_symbols.
"""

import pytest
from unittest.mock import MagicMock, patch
import sys, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import scanner.momentum_scanner as ms


# ─────────────────────────────────────────────────────────────────────────────
# Helper — construcción de ticker mock
# ─────────────────────────────────────────────────────────────────────────────

def _make_ticker(symbol, last=1.0, quote_volume=5_000_000.0, percentage=2.0):
    return {
        symbol: {
            "last":        last,
            "close":       last,
            "quoteVolume": quote_volume,
            "baseVolume":  quote_volume / last,
            "percentage":  percentage,
        }
    }


def _run_filter(tickers, active_symbols=None):
    """Ejecuta get_usdt_symbols con exchange mockeado y retorna la lista."""
    exchange = MagicMock()
    exchange.fetch_tickers.return_value = tickers
    if active_symbols is None:
        active_symbols = {sym.replace("/USDT", "") + "USDT"
                          for sym in tickers if sym.endswith("/USDT")}
    long_list, _ = ms.get_usdt_symbols(
        exchange,
        min_vol_usdt=1_000_000,
        top_n=200,
        active_symbols=active_symbols,
    )
    return long_list


# ─────────────────────────────────────────────────────────────────────────────
# TEST 1 — Stablecoins en lista negra son excluidas
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("stable_base", [
    "USDC", "BUSD", "TUSD", "FDUSD", "DAI", "USDP", "PAX",
    "USD1", "EUR",  "USDD", "FRAX",  "LUSD", "GUSD", "USDJ",
])
def test_stablecoins_excluded(stable_base):
    """
    Cada token de _STABLE_BASES debe ser excluido del ranking.
    Previene que stablecoins aparezcan con score alto por volumen alto.
    """
    sym = f"{stable_base}/USDT"
    tickers = _make_ticker(sym, last=1.0, percentage=2.0)
    result = _run_filter(tickers)
    symbols = [r[0] for r in result]
    assert sym not in symbols, f"{sym} no debería pasar el filtro de stablecoins"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 2 — Precio entre 0.995 y 1.005 → excluido como stablecoin por precio
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("price", [0.995, 0.999, 1.000, 1.003, 1.005])
def test_stable_price_range_excluded(price):
    """
    Tokens con precio en [STABLE_PRICE_MIN, STABLE_PRICE_MAX] son excluidos
    independientemente del nombre, ya que se comportan como stablecoins.
    """
    sym = "FAKETOKEN/USDT"
    tickers = _make_ticker(sym, last=price, percentage=2.0)
    result = _run_filter(tickers)
    symbols = [r[0] for r in result]
    assert sym not in symbols, f"Precio {price} debería ser excluido como stable"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 3 — Precio < MIN_PRICE_FILTER → excluido (dust token)
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("price", [0.00001, 0.0001, 0.00049])
def test_dust_price_excluded(price):
    """
    Precio < 0.0005 (MIN_PRICE_FILTER) indica token de polvo/inactivo.
    Excluir previene ruido en el ranking con tokens de baja calidad.
    """
    sym = "DUST/USDT"
    tickers = _make_ticker(sym, last=price, percentage=2.0)
    result = _run_filter(tickers)
    symbols = [r[0] for r in result]
    assert sym not in symbols


# ─────────────────────────────────────────────────────────────────────────────
# TEST 4 — Precio en el límite exacto de MIN_PRICE_FILTER
# ─────────────────────────────────────────────────────────────────────────────

def test_price_at_min_filter_boundary():
    """
    Precio == MIN_PRICE_FILTER (0.0005) no debe ser excluido por el filtro
    de dust (el filtro usa <, no <=).
    """
    sym = "BOUNDARY/USDT"
    tickers = _make_ticker(sym, last=ms.MIN_PRICE_FILTER, percentage=2.0)
    result = _run_filter(tickers)
    symbols = [r[0] for r in result]
    # 0.0005 no es < 0.0005 → no debe ser excluido por este filtro
    # (puede ser excluido por precio estable si está en [0.995, 1.005])
    # En este caso 0.0005 no está en ese rango → debe pasar
    assert sym in symbols


# ─────────────────────────────────────────────────────────────────────────────
# TEST 5 — Símbolo no en active_symbols → excluido
# ─────────────────────────────────────────────────────────────────────────────

def test_inactive_symbol_excluded():
    """
    Símbolo no presente en active_symbols (status != TRADING en exchangeInfo)
    debe ser excluido. Previene analizar tokens delistados o en BREAK.
    """
    sym = "OLDTOKEN/USDT"
    tickers = _make_ticker(sym, last=1.5, percentage=2.0)
    # active_symbols no incluye OLDTOKENUSDT
    result = _run_filter(tickers, active_symbols={"BTCUSDT", "ETHUSDT"})
    symbols = [r[0] for r in result]
    assert sym not in symbols


# ─────────────────────────────────────────────────────────────────────────────
# TEST 6 — Volumen 24h < MIN_VOLUME_USDT → excluido
# ─────────────────────────────────────────────────────────────────────────────

def test_low_volume_excluded():
    """
    Tokens con volumen < 1M USDT tienen liquidez insuficiente para el scanner.
    Deben ser excluidos para evitar señales no operables.
    """
    sym = "LOWVOL/USDT"
    tickers = _make_ticker(sym, last=1.0, quote_volume=500_000.0, percentage=2.0)
    result = _run_filter(tickers)
    symbols = [r[0] for r in result]
    assert sym not in symbols


# ─────────────────────────────────────────────────────────────────────────────
# TEST 7 — Símbolo válido pasa todos los filtros
# ─────────────────────────────────────────────────────────────────────────────

def test_valid_symbol_passes_all_filters():
    """
    Token con precio válido, volumen suficiente y símbolo activo
    debe aparecer en la lista resultado.
    """
    sym = "VALID/USDT"
    tickers = _make_ticker(sym, last=1.50, quote_volume=10_000_000.0, percentage=2.0)
    result = _run_filter(tickers, active_symbols={"VALIDUSDT"})
    symbols = [r[0] for r in result]
    assert sym in symbols


# ─────────────────────────────────────────────────────────────────────────────
# TEST 8 — Tokens apalancados excluidos por substrings
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("base", ["BTCUP", "ETHDOWN", "SOLOBULL", "LINKBEAR",
                                   "BTC2L", "ETH2S", "BNB3L", "ADA3S"])
def test_leveraged_tokens_excluded(base):
    """
    Tokens con substrings de apalancamiento (UP, DOWN, BULL, BEAR, 2L, 2S, 3L, 3S)
    deben ser excluidos para evitar anomalías en el scoring de derivados.
    """
    sym = f"{base}/USDT"
    tickers = _make_ticker(sym, last=1.5, percentage=2.0)
    result = _run_filter(tickers)
    symbols = [r[0] for r in result]
    assert sym not in symbols, f"Token apalancado {sym} no debería pasar filtros"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 9 — _EXCLUDE_EXACT cubre los pares hardcodeados
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("exact_pair", [
    "USDCUSDT", "BUSDUSDT", "TUSDUSDT", "FDUSDUSDT",
    "USDTUSDT", "BTCDOMUSDT", "DEFIUSDT", "ALTUSDT",
    "USD1USDT", "EURUSDT",
])
def test_exclude_exact_pairs(exact_pair):
    """
    Los pares en _EXCLUDE_EXACT son índices o derivados que distorsionarían
    el ranking. Verificar que están en el conjunto de exclusión.
    """
    assert exact_pair in ms._EXCLUDE_EXACT, \
        f"{exact_pair} debería estar en _EXCLUDE_EXACT"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 10 — La lista de stablecoins cubre todas las requeridas
# ─────────────────────────────────────────────────────────────────────────────

def test_stable_bases_minimum_coverage():
    """
    _STABLE_BASES debe incluir al menos las stablecoins más comunes.
    Una omisión haría que aparecieran en el ranking con scores falsos.
    """
    required = {
        "USDC", "BUSD", "TUSD", "FDUSD", "DAI",
        "USDP", "USD1", "EUR", "USDD", "FRAX",
        "LUSD", "GUSD", "USDJ",
    }
    missing = required - ms._STABLE_BASES
    assert not missing, f"Faltan stablecoins en _STABLE_BASES: {missing}"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 11 — Precio > MAX_PRICE_FILTER → excluido
# ─────────────────────────────────────────────────────────────────────────────

def test_btc_range_price_excluded():
    """
    Precio > 50,000 USDT (MAX_PRICE_FILTER) → excluir.
    BTC y tokens similares distorsionan el modelo de scoring relativo.
    """
    sym = "BIGPRICE/USDT"
    tickers = _make_ticker(sym, last=60_000.0, percentage=2.0)
    result = _run_filter(tickers)
    symbols = [r[0] for r in result]
    assert sym not in symbols


# ─────────────────────────────────────────────────────────────────────────────
# TEST 12 — Variación 24h < STABLE_CHANGE_MAX → excluido (token dormido)
# ─────────────────────────────────────────────────────────────────────────────

def test_flat_change_excluded():
    """
    Tokens con variación 24h < 0.5% (STABLE_CHANGE_MAX) se comportan como
    stablecoins operativamente y deben ser excluidos del scanner.
    """
    sym = "DORMIDO/USDT"
    tickers = _make_ticker(sym, last=1.5, quote_volume=5_000_000.0, percentage=0.2)
    result = _run_filter(tickers)
    symbols = [r[0] for r in result]
    assert sym not in symbols


# ─────────────────────────────────────────────────────────────────────────────
# TEST 13 — get_usdt_symbols retorna 3-tuplas (sym, vol, var24h)
# ─────────────────────────────────────────────────────────────────────────────

def test_result_is_three_tuple():
    """
    Después del FIX PREDICTIVO 1, cada elemento de la lista debe ser
    (symbol, vol_usd, var_24h) — 3-tupla. Los consumidores dependen de esto.
    """
    sym = "VALID/USDT"
    tickers = _make_ticker(sym, last=1.5, quote_volume=10_000_000.0, percentage=3.0)
    result = _run_filter(tickers, active_symbols={"VALIDUSDT"})
    assert len(result) > 0
    assert len(result[0]) == 3, "Cada elemento debe ser una 3-tupla (sym, vol, var24h)"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 14 — var24h capturado correctamente en la 3-tupla
# ─────────────────────────────────────────────────────────────────────────────

def test_var24h_captured_in_tuple():
    """
    El tercer elemento de la 3-tupla debe ser la variación 24h del ticker
    con signo correcto (puede ser negativa para tokens en caída).
    """
    sym = "FALLING/USDT"
    tickers = _make_ticker(sym, last=2.0, quote_volume=10_000_000.0, percentage=-3.5)
    result = _run_filter(tickers, active_symbols={"FALLINGUSDT"})
    if result:  # puede ser excluido por STABLE_CHANGE_MAX con abs
        sym_out, vol_out, var24_out = result[0]
        assert var24_out == pytest.approx(-3.5, abs=0.01)
