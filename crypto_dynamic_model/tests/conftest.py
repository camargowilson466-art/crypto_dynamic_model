"""
conftest.py — Fixtures globales para la suite de tests de CRYPTO ANALYZER v5.3.

Todas las fixtures son stateless e independientes entre sí.
No se realizan llamadas reales a Binance en ningún test.
"""

import sys
import os
import pytest
from unittest.mock import MagicMock

# ── Agregar el directorio raíz al path para que los imports funcionen ──────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# ── Orderbook mock que replica el formato real de Binance / ccxt ───────────────
MOCK_ORDERBOOK = {
    "bids": [
        ["0.1045", "21160000"],
        ["0.1044", "2400000"],
        ["0.1043", "2420000"],
        ["0.1004", "117"],
    ],
    "asks": [
        ["0.1046", "48"],
        ["0.1047", "142"],
        ["0.1050", "49280000"],   # ← muro masivo (×~49000 el promedio)
        ["0.1058", "5750000"],
    ],
}

# Versión nativa ccxt (listas de floats, no strings)
MOCK_ORDERBOOK_CCXT = {
    "bids": [
        [0.1045, 21160000],
        [0.1044, 2400000],
        [0.1043, 2420000],
        [0.1004, 117],
    ],
    "asks": [
        [0.1046, 48],
        [0.1047, 142],
        [0.1050, 49280000],
        [0.1058, 5750000],
    ],
}


@pytest.fixture
def mock_exchange():
    """
    Cliente ccxt mockeado para todos los tests.
    Simula fetch_order_book y fetch_ohlcv sin llamadas reales.
    """
    client = MagicMock()
    client.fetch_order_book.return_value = MOCK_ORDERBOOK_CCXT
    return client


@pytest.fixture
def sample_closes_bullish():
    """Serie de precios claramente alcista — sube 0.5 por vela durante 30 velas."""
    return [float(100 + i * 0.5) for i in range(30)]


@pytest.fixture
def sample_closes_bearish():
    """Serie de precios claramente bajista — baja 0.5 por vela durante 30 velas."""
    return [float(100 - i * 0.5) for i in range(30)]


@pytest.fixture
def sample_closes_flat():
    """Serie de precios planos — 30 velas al mismo precio."""
    return [100.0] * 30


@pytest.fixture
def sample_volumes_decaying():
    """Volúmenes con agotamiento claro: pump en el centro, caída al final."""
    return [1000.0, 1200.0, 1100.0,   # compare_window (pump) → media 1100
            1000.0, 1200.0, 1100.0,   # más historial
            600.0,  700.0,  650.0]    # pump_window (reciente) → media 650


@pytest.fixture
def sample_volumes_sustained():
    """Volúmenes sostenidos — sin señal de agotamiento."""
    return [1000.0, 1100.0, 1050.0,
            1000.0, 1100.0, 1050.0,
            1100.0, 1200.0, 1150.0]


@pytest.fixture
def tmp_csv(tmp_path):
    """Ruta de archivo CSV temporal — no contamina archivos de producción."""
    return tmp_path / "scan_history.csv"


@pytest.fixture
def paper_trader_isolated(tmp_path):
    """
    PaperTrader con CSV y estado de riesgo aislados en tmp_path.
    Usar en todos los tests que crean un PaperTrader para evitar
    que los resultados de test contaminen paper_trades.csv de producción
    y afecten el consecutive_loss del bot en vivo.
    """
    from trading.risk_engine  import RiskEngine
    from trading.paper_trader import PaperTrader
    csv_file = str(tmp_path / "paper_trades_test.csv")
    pt = PaperTrader(RiskEngine(capital=1000.0), csv_path=csv_file)
    # Anular persistencia de estado — los tests no deben leer/escribir data/
    pt._save_open_trades  = lambda: None
    pt._save_risk_state   = lambda: None
    pt._load_open_trades  = lambda: None
    pt._load_risk_state   = lambda: None
    return pt


@pytest.fixture
def base_result():
    """
    Resultado base de analyze_symbol con valores neutros.
    Útil como punto de partida para tests que solo modifican una condición.
    """
    return {
        "symbol":             "TEST/USDT",
        "price":              1.0,
        "score":              50.0,
        "signal":             "MOMENTUM BUILD",
        "signal_notes":       [],
        "components": {
            "energy":   50.0,
            "momentum": 50.0,
            "atr_comp": 50.0,
            "volume":   50.0,
            "ma_align": 50.0,
        },
        "no_accum_penalized": False,
        "high_mom_no_atr":    False,
        "var24h_penalized":   False,
        "buy_ratio":          0.50,
        "has_wall":           False,
        "wall_size":          0.0,
        "wall_price":         0.0,
        "mom_dir":            "LATERAL",
        "mom_dir_sym":        "→",
        "acceleration":       0.0,
        "vol_decaying":       False,
        "pump_start_price":   0.95,
        "oi":                 0.0,
        "Z_last":             1.0,
        "dZdt_last":          0.0,
        "atr_last":           0.01,
        "atr_mean":           0.01,
        "mom":                0.0,
        "vol_last":           1_000_000.0,
        "vol_mean":           1_000_000.0,
        "vol_24h":            24_000_000.0,
        "var_1h":             0.0,
        "var_24h":            1.0,
        "price_arr":          [1.0] * 20,
        "Z_series":           [1.0] * 20,
        "dZdt_smooth":        [0.0] * 20,
    }
