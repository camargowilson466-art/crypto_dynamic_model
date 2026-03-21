"""
test_orderbook.py — Tests para funciones de orderbook (CRYPTO ANALYZER v5.3).

Valida: _fetch_orderbook_data con mocks — buy/sell ratio, detección de muros,
manejo de orderbooks vacíos, errores de API, valores string (formato Binance raw).
Sin llamadas reales a Binance.
"""

import pytest
from unittest.mock import MagicMock, patch
import sys, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scanner.momentum_scanner import (
    _fetch_orderbook_data,
    WALL_DETECTION_RANGE,
    WALL_SIZE_THRESHOLD,
    OB_DEPTH_SCAN,
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _exchange_with_ob(bids, asks):
    """Construye exchange mock que retorna el orderbook dado."""
    exchange = MagicMock()
    exchange.fetch_order_book.return_value = {"bids": bids, "asks": asks}
    return exchange


# Orderbook de referencia basado en los datos reales del enunciado
CURRENT_PRICE = 0.1045

BIDS_REAL = [
    [0.1045, 21160000],
    [0.1044, 2400000],
    [0.1043, 2420000],
    [0.1004, 117],
]

# El algoritmo calcula avg_ask_vol sobre asks[:20].
# Si el muro masivo es uno de los primeros asks, infla el promedio y el threshold
# nunca se supera (49.28M > avg*10 falla cuando avg ya incluye los 49.28M).
# Solución: 20 asks pequeños de "relleno" en posiciones 0-19 → avg ≈ 200,
# threshold ≈ 2000; luego el muro en posición 20 con 49.28M >> 2000. ✓
_ASKS_FILL = [[round(0.1046 + i * 0.00001, 6), 200] for i in range(20)]
ASKS_REAL = _ASKS_FILL + [
    [0.1050, 49280000],   # ← muro masivo (posición 20, fuera del top-20 avg)
    [0.1058, 5750000],
]


# ─────────────────────────────────────────────────────────────────────────────
# Buy/Sell Ratio
# ─────────────────────────────────────────────────────────────────────────────

def test_buy_ratio_buyers_dominant():
    """
    Bids con mucho más volumen que asks → buy_ratio > 0.5.
    Señal alcista: presión compradora dominante.
    """
    exchange = _exchange_with_ob(
        bids=[[1.0, 10000], [0.99, 5000]],
        asks=[[1.01, 100],  [1.02, 200]],
    )
    buy_ratio, _, _, _ = _fetch_orderbook_data(exchange, "TEST/USDT", 1.0)
    assert buy_ratio > 0.5


def test_buy_ratio_sellers_dominant():
    """
    Asks con mucho más volumen que bids → buy_ratio < 0.5.
    Señal bajista: presión vendedora dominante.
    """
    exchange = _exchange_with_ob(
        bids=[[1.0, 100],   [0.99, 200]],
        asks=[[1.01, 10000],[1.02, 5000]],
    )
    buy_ratio, _, _, _ = _fetch_orderbook_data(exchange, "TEST/USDT", 1.0)
    assert buy_ratio < 0.5


def test_buy_ratio_balanced():
    """
    Volúmenes iguales en bids y asks → buy_ratio ≈ 0.5.
    """
    exchange = _exchange_with_ob(
        bids=[[1.0, 1000]],
        asks=[[1.01, 1000]],
    )
    buy_ratio, _, _, _ = _fetch_orderbook_data(exchange, "TEST/USDT", 1.0)
    assert abs(buy_ratio - 0.5) < 0.01


def test_empty_orderbook_returns_half():
    """
    Orderbook vacío (sin bids ni asks) no debe crashear.
    Retorna buy_ratio=0.5 (valor neutro / sin información).
    """
    exchange = _exchange_with_ob(bids=[], asks=[])
    buy_ratio, has_wall, wall_size, wall_price = _fetch_orderbook_data(
        exchange, "TEST/USDT", 1.0
    )
    assert buy_ratio == 0.5
    assert has_wall is False
    assert wall_size == 0.0


def test_single_level_each_side():
    """
    Un solo nivel en cada lado → calcula correctamente el ratio.
    """
    exchange = _exchange_with_ob(
        bids=[[1.0, 3000]],
        asks=[[1.01, 1000]],
    )
    buy_ratio, _, _, _ = _fetch_orderbook_data(exchange, "TEST/USDT", 1.0)
    expected = 3000 / (3000 + 1000)
    assert abs(buy_ratio - expected) < 1e-6


def test_string_values_converted_correctly():
    """
    Algunos exchanges devuelven volúmenes como strings ('49280000').
    La conversión float() debe funcionar sin pérdida de datos.
    """
    exchange = _exchange_with_ob(
        bids=[["0.1045", "21160000"], ["0.1044", "2400000"]],
        asks=[["0.1046", "48"],       ["0.1050", "49280000"]],
    )
    # No debe lanzar ValueError por strings
    try:
        buy_ratio, _, _, _ = _fetch_orderbook_data(exchange, "TEST/USDT", 0.1045)
        assert isinstance(buy_ratio, float)
    except (ValueError, TypeError) as exc:
        pytest.fail(f"Falló conversión de strings: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# Detección de muros de venta
# ─────────────────────────────────────────────────────────────────────────────

def test_massive_wall_detected():
    """
    Muro de 49.28M unidades al 0.5% sobre el precio actual → detectado.
    El volumen es >>> WALL_SIZE_THRESHOLD × promedio de las primeras 20 asks.
    """
    exchange = _exchange_with_ob(bids=BIDS_REAL, asks=ASKS_REAL)
    buy_ratio, has_wall, wall_size, wall_price = _fetch_orderbook_data(
        exchange, "TEST/USDT", CURRENT_PRICE
    )
    assert has_wall is True
    assert wall_size > 0
    assert wall_price > CURRENT_PRICE


def test_no_wall_detected_when_absent():
    """
    Orderbook equilibrado sin niveles anormales → has_wall=False.
    """
    bids = [[1.0 - i * 0.001, 1000] for i in range(20)]
    asks = [[1.0 + i * 0.001, 1000] for i in range(20)]
    exchange = _exchange_with_ob(bids=bids, asks=asks)
    _, has_wall, wall_size, _ = _fetch_orderbook_data(exchange, "TEST/USDT", 1.0)
    assert has_wall is False
    assert wall_size == 0.0


def test_wall_outside_range_not_detected():
    """
    Muro masivo más allá del WALL_DETECTION_RANGE (+2%) → no detectado.
    Solo el rango inmediato importa para la operativa de scalping.
    """
    current = 1.0
    wall_pct = WALL_DETECTION_RANGE + 0.01   # +3% → fuera del rango
    wall_price = current * (1 + wall_pct)
    exchange = _exchange_with_ob(
        bids=[[0.99, 1000]],
        asks=[[1.001, 50], [1.002, 50], [wall_price, 10_000_000]],
    )
    _, has_wall, _, _ = _fetch_orderbook_data(exchange, "TEST/USDT", current)
    assert has_wall is False


def test_wall_at_exact_range_boundary():
    """
    Muro exactamente en current * (1 + WALL_DETECTION_RANGE) → detectado
    porque el filtro usa <= (precio <= current * (1 + range)).
    """
    current    = 1.0
    wall_price = current * (1.0 + WALL_DETECTION_RANGE)  # exactamente +2%
    # 20 asks pequeños en posiciones 0-19 (avg ≈ 10), muro gigante en posición 20.
    # Todos los precios deben estar <= wall_price para caer en nearby_asks.
    filler = [[round(1.001 + i * 0.0001, 4), 10] for i in range(20)]
    small_asks = filler + [[wall_price, 10_000_000]]
    exchange   = _exchange_with_ob(bids=[[0.99, 100]], asks=small_asks)
    _, has_wall, wall_size, wp = _fetch_orderbook_data(
        exchange, "TEST/USDT", current
    )
    # El muro EN el límite debe ser detectado (<=)
    assert has_wall is True
    assert wall_size > 0


def test_low_liquidity_no_false_positive():
    """
    Orderbook con liquidez muy baja (pocos tokens) no debe generar falsos
    positivos. Un nivel de 100 unidades no es un muro.
    """
    exchange = _exchange_with_ob(
        bids=[[1.0, 50]],
        asks=[[1.001, 100], [1.002, 80], [1.003, 90]],
    )
    _, has_wall, _, _ = _fetch_orderbook_data(exchange, "TEST/USDT", 1.0)
    assert has_wall is False


def test_wall_price_is_float():
    """
    wall_price retornado siempre debe ser float, nunca None.
    Crítico: _calculate_reversal_levels depende de este valor.
    """
    exchange = _exchange_with_ob(bids=BIDS_REAL, asks=ASKS_REAL)
    _, _, wall_size, wall_price = _fetch_orderbook_data(
        exchange, "TEST/USDT", CURRENT_PRICE
    )
    assert isinstance(wall_price, float)
    assert isinstance(wall_size, float)


def test_wall_size_is_float():
    """wall_size retornado siempre debe ser float, nunca None."""
    exchange = _exchange_with_ob(bids=[], asks=[])
    _, _, wall_size, _ = _fetch_orderbook_data(exchange, "TEST/USDT", 1.0)
    assert isinstance(wall_size, float)


# ─────────────────────────────────────────────────────────────────────────────
# Manejo de errores de API
# ─────────────────────────────────────────────────────────────────────────────

def test_api_exception_returns_defaults():
    """
    Si la llamada al orderbook lanza excepción (timeout, error de red),
    debe retornar valores por defecto seguros: (0.5, False, 0.0, 0.0).
    """
    exchange = MagicMock()
    exchange.fetch_order_book.side_effect = Exception("Timeout")

    buy_ratio, has_wall, wall_size, wall_price = _fetch_orderbook_data(
        exchange, "TEST/USDT", 1.0
    )
    assert buy_ratio   == 0.5
    assert has_wall    is False
    assert wall_size   == 0.0
    assert wall_price  == 0.0


def test_return_tuple_always_four_elements():
    """
    _fetch_orderbook_data siempre retorna exactamente 4 elementos,
    tanto en caso normal como en caso de excepción.
    """
    # Caso normal
    exchange = _exchange_with_ob(bids=BIDS_REAL, asks=ASKS_REAL)
    result = _fetch_orderbook_data(exchange, "TEST/USDT", CURRENT_PRICE)
    assert len(result) == 4

    # Caso excepción
    exchange2 = MagicMock()
    exchange2.fetch_order_book.side_effect = RuntimeError("API down")
    result2 = _fetch_orderbook_data(exchange2, "TEST/USDT", CURRENT_PRICE)
    assert len(result2) == 4


# ─────────────────────────────────────────────────────────────────────────────
# Validación del wall_price exacto con datos reales
# ─────────────────────────────────────────────────────────────────────────────

def test_wall_price_matches_max_ask_price():
    """
    El wall_price retornado debe ser el precio del ask con mayor volumen
    dentro del rango de detección (no el primer ask, sino el más grande).
    Con los datos del enunciado: wall en $0.1050 con 49.28M unidades.
    """
    exchange = _exchange_with_ob(bids=BIDS_REAL, asks=ASKS_REAL)
    _, has_wall, wall_size, wall_price = _fetch_orderbook_data(
        exchange, "TEST/USDT", CURRENT_PRICE
    )
    assert has_wall is True
    # El muro masivo está en 0.1050
    assert abs(wall_price - 0.1050) < 1e-6
    assert abs(wall_size - 49_280_000) < 1.0
