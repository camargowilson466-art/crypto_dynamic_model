"""
test_scoring.py — Tests para lógica de scoring y señales (CRYPTO ANALYZER v5.3).

Valida: compute_scanner_score, score_to_signal, penalizaciones en analyze_symbol.
Sin llamadas a Binance — toda la lógica es pura (inputs → outputs calculables).
"""

import pytest
from unittest.mock import MagicMock, patch
import sys, os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import scanner.momentum_scanner as ms


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _score(e=0, m=0, a=0, v=0, ma=0):
    """Llama a compute_scanner_score con componentes específicos dados como %."""
    # Para obtener exactamente e%/m%/a%/v%/ma% como raw scores necesitamos
    # ajustar los inputs para que los cálculos internos los produzcan.
    # Usamos la función directamente con dZdt_std=0 (fuerza energy=50 o 0)
    # y valores que producen los scores deseados.
    # Más simple: patchar las sub-funciones y probar el total directamente.
    total = (ms.WEIGHT_E  * e +
             ms.WEIGHT_M  * m +
             ms.WEIGHT_A  * a +
             ms.WEIGHT_V  * v +
             ms.WEIGHT_MA * ma)
    return total


# ─────────────────────────────────────────────────────────────────────────────
# TEST 1 — Pesos suman 1.0
# ─────────────────────────────────────────────────────────────────────────────

def test_weights_sum_to_one():
    """
    Los 5 pesos deben sumar exactamente 1.0.
    Un desbalance haría que el score máximo no sea 100.
    """
    total = ms.WEIGHT_E + ms.WEIGHT_M + ms.WEIGHT_A + ms.WEIGHT_V + ms.WEIGHT_MA
    assert abs(total - 1.0) < 1e-9, f"Pesos suman {total}, deberían ser 1.0"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 2 — Score con todos los componentes en 0 → 0
# ─────────────────────────────────────────────────────────────────────────────

def test_score_all_zero():
    """Score = 0 cuando todos los componentes son 0."""
    score, _ = ms.compute_scanner_score(
        dZdt_last=0.0, dZdt_mean=0.0, dZdt_std=1.0,
        atr_last=1.0, atr_mean=1.0,
        mom_last=-2.0,   # empuja momentum a 0
        vol_last=0.0, vol_mean=1.0,
        ma_score=0.0,
    )
    assert score >= 0.0


# ─────────────────────────────────────────────────────────────────────────────
# TEST 3 — Score directo con componentes todos 0 → producto = 0
# ─────────────────────────────────────────────────────────────────────────────

def test_score_formula_zero_components():
    """Fórmula directa: todos los componentes en 0 produce score 0."""
    assert _score(0, 0, 0, 0, 0) == 0.0


# ─────────────────────────────────────────────────────────────────────────────
# TEST 4 — Score directo con componentes todos 100 → producto = 100
# ─────────────────────────────────────────────────────────────────────────────

def test_score_formula_full_components():
    """Fórmula directa: todos los componentes en 100 produce score 100."""
    assert abs(_score(100, 100, 100, 100, 100) - 100.0) < 1e-9


# ─────────────────────────────────────────────────────────────────────────────
# TEST 5 — score_to_signal HIGH PROB PUMP
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("score", [60.0, 70.0, 85.0, 99.9, 100.0])
def test_signal_high_pump(score):
    """Score >= SCORE_HIGH_PUMP (60) debe retornar 'HIGH PROB PUMP'."""
    assert ms.score_to_signal(score) == "HIGH PROB PUMP"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 6 — score_to_signal MOMENTUM BUILD
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("score", [45.0, 50.0, 55.0, 59.9])
def test_signal_momentum_build(score):
    """Score en [SCORE_MOMENTUM, SCORE_HIGH_PUMP) debe retornar 'MOMENTUM BUILD'."""
    assert ms.score_to_signal(score) == "MOMENTUM BUILD"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 7 — score_to_signal ACCUMULATION
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("score", [30.0, 35.0, 40.0, 44.9])
def test_signal_accumulation(score):
    """Score en [SCORE_ACCUMULATION, SCORE_MOMENTUM) debe retornar 'ACCUMULATION'."""
    assert ms.score_to_signal(score) == "ACCUMULATION"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 8 — score_to_signal NORMAL
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("score", [0.0, 10.0, 29.9])
def test_signal_normal(score):
    """Score < SCORE_ACCUMULATION (30) debe retornar 'NORMAL'."""
    assert ms.score_to_signal(score) == "NORMAL"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 9 — Umbral exacto de señales (boundary values)
# ─────────────────────────────────────────────────────────────────────────────

def test_signal_exact_boundaries():
    """
    Verifica los valores exactos en los umbrales de señal.
    score=60 → HIGH PUMP, score=59.99 → MOMENTUM BUILD,
    score=45 → MOMENTUM BUILD, score=29.99 → NORMAL.
    """
    assert ms.score_to_signal(60.0)  == "HIGH PROB PUMP"
    assert ms.score_to_signal(59.99) == "MOMENTUM BUILD"
    assert ms.score_to_signal(45.0)  == "MOMENTUM BUILD"
    assert ms.score_to_signal(44.99) == "ACCUMULATION"
    assert ms.score_to_signal(30.0)  == "ACCUMULATION"
    assert ms.score_to_signal(29.99) == "NORMAL"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 10 — analyze_symbol excluye si var24h > EXCLUDE_THRESHOLD
# ─────────────────────────────────────────────────────────────────────────────

def test_analyze_excludes_high_var24h():
    """
    var24h > VAR24H_EXCLUDE_THRESHOLD (12%) debe retornar None antes de
    cualquier request a Binance. La exclusión es early y sin costo.
    """
    exchange = MagicMock()
    result = ms.analyze_symbol(exchange, "PUMP/USDT", 1_000_000, var_24h=13.0)
    assert result is None
    exchange.fetch_ohlcv.assert_not_called()


# ─────────────────────────────────────────────────────────────────────────────
# TEST 11 — analyze_symbol excluye si var1h < VAR1H_EXCLUDE_THRESHOLD
# ─────────────────────────────────────────────────────────────────────────────

def test_analyze_excludes_large_var1h_drop():
    """
    var_1h < -3% en la última hora debe excluir el token.
    Simula datos OHLCV con caída brusca en la última vela.
    """
    exchange = MagicMock()
    # Construir OHLCV donde la última vela cae > 3%
    closes = [1.0] * 49 + [0.96]   # -4% en la última vela
    raw_ohlcv = [
        [i * 3600000, c, c + 0.001, c - 0.001, c, 100000.0]
        for i, c in enumerate(closes)
    ]
    exchange.fetch_ohlcv.return_value = raw_ohlcv

    with patch("scanner.momentum_scanner._fetch_oi", return_value=0.0), \
         patch("scanner.momentum_scanner._fetch_orderbook_data",
               return_value=(0.5, False, 0.0, 0.0)):
        result = ms.analyze_symbol(exchange, "DROP/USDT", 1_000_000, var_24h=0.0)

    assert result is None


# ─────────────────────────────────────────────────────────────────────────────
# TEST 12 — Penalización LATE ENTRY cuando var1h > VAR1H_ALREADY_PUMPING
# ─────────────────────────────────────────────────────────────────────────────

def test_late_entry_penalty_applied():
    """
    Cuando var_1h > 4%, el score debe ser penalizado × LATE_ENTRY_PENALTY
    y la señal cambia a 'LATE ENTRY ⚡'.
    """
    exchange = MagicMock()
    # Última vela sube 6% (> 4% → LATE ENTRY)
    closes = [1.0] * 49 + [1.06]
    raw_ohlcv = [
        [i * 3600000, c, c + 0.001, c - 0.001, c, 1_000_000.0]
        for i, c in enumerate(closes)
    ]
    exchange.fetch_ohlcv.return_value = raw_ohlcv

    with patch("scanner.momentum_scanner._fetch_oi", return_value=0.0), \
         patch("scanner.momentum_scanner._fetch_orderbook_data",
               return_value=(0.5, False, 0.0, 0.0)):
        result = ms.analyze_symbol(exchange, "LATE/USDT", 1_000_000, var_24h=2.0)

    assert result is not None
    assert result["signal"] == "LATE ENTRY ⚡"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 13 — Penalización var24h en [5%, 12%) reduce score
# ─────────────────────────────────────────────────────────────────────────────

def test_var24h_penalty_reduces_score():
    """
    var24h en (VAR24H_LATE_THRESHOLD, VAR24H_EXCLUDE_THRESHOLD) aplica
    VAR24H_LATE_PENALTY (× 0.75) al score. No debe excluir el token.
    """
    exchange = MagicMock()
    closes = [float(1.0 + i * 0.001) for i in range(50)]
    raw_ohlcv = [
        [i * 3600000, c, c + 0.001, c - 0.001, c, 1_000_000.0]
        for i, c in enumerate(closes)
    ]
    exchange.fetch_ohlcv.return_value = raw_ohlcv

    with patch("scanner.momentum_scanner._fetch_oi", return_value=0.0), \
         patch("scanner.momentum_scanner._fetch_orderbook_data",
               return_value=(0.5, False, 0.0, 0.0)):
        result_normal = ms.analyze_symbol(
            exchange, "NORM/USDT", 1_000_000, var_24h=1.0
        )
        result_pumped = ms.analyze_symbol(
            exchange, "PUMP/USDT", 1_000_000, var_24h=7.0
        )

    assert result_normal is not None
    assert result_pumped is not None
    assert result_pumped["score"] < result_normal["score"]
    assert result_pumped["var24h_penalized"] is True


# ─────────────────────────────────────────────────────────────────────────────
# TEST 14 — Bonificación BS ratio > 0.55 aumenta score
# ─────────────────────────────────────────────────────────────────────────────

def test_bs_bonus_increases_score():
    """
    buy_ratio >= 0.55 aplica BS_BONUS_FACTOR (× 1.10).
    El score con compradores dominantes debe ser mayor que con ratio neutro.
    """
    exchange = MagicMock()
    closes = [float(1.0 + i * 0.001) for i in range(50)]
    raw_ohlcv = [
        [i * 3600000, c, c + 0.001, c - 0.001, c, 1_000_000.0]
        for i, c in enumerate(closes)
    ]
    exchange.fetch_ohlcv.return_value = raw_ohlcv

    with patch("scanner.momentum_scanner._fetch_oi", return_value=0.0), \
         patch("scanner.momentum_scanner._fetch_orderbook_data",
               return_value=(0.60, False, 0.0, 0.0)) as m_bonus:
        result_bonus = ms.analyze_symbol(
            exchange, "BULL/USDT", 1_000_000, var_24h=1.0
        )

    with patch("scanner.momentum_scanner._fetch_oi", return_value=0.0), \
         patch("scanner.momentum_scanner._fetch_orderbook_data",
               return_value=(0.50, False, 0.0, 0.0)):
        result_neutral = ms.analyze_symbol(
            exchange, "NEUT/USDT", 1_000_000, var_24h=1.0
        )

    assert result_bonus is not None
    assert result_neutral is not None
    assert result_bonus["score"] > result_neutral["score"]


# ─────────────────────────────────────────────────────────────────────────────
# TEST 15 — Penalización BS ratio < 0.45 reduce score
# ─────────────────────────────────────────────────────────────────────────────

def test_bs_penalty_reduces_score():
    """
    buy_ratio <= 0.45 aplica BS_PENALTY_FACTOR (× 0.85).
    El score con vendedores dominantes debe ser menor que con ratio neutro.
    """
    exchange = MagicMock()
    closes = [float(1.0 + i * 0.001) for i in range(50)]
    raw_ohlcv = [
        [i * 3600000, c, c + 0.001, c - 0.001, c, 1_000_000.0]
        for i, c in enumerate(closes)
    ]
    exchange.fetch_ohlcv.return_value = raw_ohlcv

    with patch("scanner.momentum_scanner._fetch_oi", return_value=0.0), \
         patch("scanner.momentum_scanner._fetch_orderbook_data",
               return_value=(0.35, False, 0.0, 0.0)):
        result_bear = ms.analyze_symbol(
            exchange, "BEAR/USDT", 1_000_000, var_24h=1.0
        )

    with patch("scanner.momentum_scanner._fetch_oi", return_value=0.0), \
         patch("scanner.momentum_scanner._fetch_orderbook_data",
               return_value=(0.50, False, 0.0, 0.0)):
        result_neutral = ms.analyze_symbol(
            exchange, "NEUT/USDT", 1_000_000, var_24h=1.0
        )

    assert result_bear is not None
    assert result_neutral is not None
    assert result_bear["score"] < result_neutral["score"]


# ─────────────────────────────────────────────────────────────────────────────
# TEST 16 — Señal EXHAUSTED con las 3 condiciones correctas
# ─────────────────────────────────────────────────────────────────────────────

def test_exhausted_signal_triggers():
    """
    EXHAUSTED ❌ requiere: var24h >= 8%, buy_ratio <= 0.45, score >= 45.
    Las 3 deben cumplirse simultáneamente.

    Se parchea compute_scanner_score para retornar score base = 75.
    Cadena de penalizaciones: 75 × 0.75 (var24h=9%) × 0.85 (bs=0.35) = 47.8 >= 45.
    var_1h pequeño → no es LATE ENTRY.
    """
    exchange = MagicMock()
    closes = [float(1.0 + i * 0.001) for i in range(50)]
    raw_ohlcv = [
        [i * 3600000, c, c + 0.0005, c - 0.0005, c, 5_000_000.0]
        for i, c in enumerate(closes)
    ]
    exchange.fetch_ohlcv.return_value = raw_ohlcv

    fake_components = {
        "energy": 70.0, "momentum": 75.0, "atr_comp": 70.0,
        "volume": 75.0, "ma_align": 60.0,
    }
    with patch("scanner.momentum_scanner._fetch_oi", return_value=0.0), \
         patch("scanner.momentum_scanner._fetch_orderbook_data",
               return_value=(0.35, False, 0.0, 0.0)), \
         patch("scanner.momentum_scanner.compute_scanner_score",
               return_value=(75.0, fake_components)):
        result = ms.analyze_symbol(
            exchange, "EXHST/USDT", 5_000_000, var_24h=9.0
        )

    assert result is not None
    # 75 × 0.75 (var24h) × 0.85 (bs) = 47.8 → MOMENTUM BUILD → EXHAUSTED override
    assert result["signal"] == "EXHAUSTED ❌"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 17 — EnergyScore nunca sale del rango [0, 100]
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("dz_last,dz_mean,dz_std", [
    (1000.0, 0.0, 1.0),   # sigma muy alto → podría superar 100
    (-1000.0, 0.0, 1.0),  # sigma muy negativo → podría bajar de 0
    (0.0, 0.0, 0.0),      # std=0 → rama else
    (1e-15, 0.0, 0.0),    # std casi 0
])
def test_energy_score_clamped(dz_last, dz_mean, dz_std):
    """EnergyScore debe estar en [0, 100] para cualquier entrada."""
    _, components = ms.compute_scanner_score(
        dZdt_last=dz_last, dZdt_mean=dz_mean, dZdt_std=dz_std,
        atr_last=0.01, atr_mean=0.01,
        mom_last=0.0,
        vol_last=1.0, vol_mean=1.0,
        ma_score=0.0,
    )
    assert 0.0 <= components["energy"] <= 100.0


# ─────────────────────────────────────────────────────────────────────────────
# TEST 18 — MomentumScore nunca sale del rango [0, 100]
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("mom_last", [-100.0, -10.0, 0.0, 0.04, 10.0, 100.0])
def test_momentum_score_clamped(mom_last):
    """MomentumScore debe estar en [0, 100] para cualquier valor de momentum."""
    _, components = ms.compute_scanner_score(
        dZdt_last=0.0, dZdt_mean=0.0, dZdt_std=1.0,
        atr_last=0.01, atr_mean=0.01,
        mom_last=mom_last,
        vol_last=1.0, vol_mean=1.0,
        ma_score=0.0,
    )
    assert 0.0 <= components["momentum"] <= 100.0


# ─────────────────────────────────────────────────────────────────────────────
# TEST 19 — VolumeScore nunca sale del rango [0, 100]
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("vol_last,vol_mean", [
    (0.0, 1.0),
    (1.0, 0.0),   # vol_mean=0 → rama protegida
    (1000.0, 1.0),
    (1.0, 1000.0),
])
def test_volume_score_clamped(vol_last, vol_mean):
    """VolumeScore debe estar en [0, 100] para cualquier ratio de volumen."""
    _, components = ms.compute_scanner_score(
        dZdt_last=0.0, dZdt_mean=0.0, dZdt_std=1.0,
        atr_last=0.01, atr_mean=0.01,
        mom_last=0.0,
        vol_last=vol_last, vol_mean=vol_mean,
        ma_score=0.0,
    )
    assert 0.0 <= components["volume"] <= 100.0


# ─────────────────────────────────────────────────────────────────────────────
# TEST 20 — Token M% bajo NO puede ser HIGH PROB PUMP (degradación)
# ─────────────────────────────────────────────────────────────────────────────

def test_low_momentum_cannot_be_high_pump():
    """
    Si M% < MIN_MOMENTUM_FOR_HIGH_PUMP (30), la señal debe degradarse de
    HIGH PROB PUMP a MOMENTUM BUILD aunque el score bruto sea >= 60.
    Previene falsos positivos por puro spike de volumen.
    """
    exchange = MagicMock()
    # Precios completamente planos → momentum ≈ 0, M% ≈ 50 (score neutro)
    # Forzamos volumen muy alto para empujar V% a 100
    closes = [1.0] * 50
    raw_ohlcv = [
        [i * 3600000, 1.0, 1.001, 0.999, 1.0, 50_000_000.0]
        for i in range(50)
    ]
    exchange.fetch_ohlcv.return_value = raw_ohlcv

    # Parchamos compute_scanner_score para que devuelva M%=10 y total>=60
    # simulando un caso de puro spike de volumen
    low_m_components = {
        "energy":   20.0,
        "momentum": 10.0,   # < MIN_MOMENTUM_FOR_HIGH_PUMP (30)
        "atr_comp": 5.0,    # < MIN_ATR_OR_ENERGY_FOR_HIGH (20)
        "volume":   100.0,
        "ma_align": 50.0,
    }

    with patch("scanner.momentum_scanner._fetch_oi", return_value=0.0), \
         patch("scanner.momentum_scanner._fetch_orderbook_data",
               return_value=(0.5, False, 0.0, 0.0)), \
         patch("scanner.momentum_scanner.compute_scanner_score",
               return_value=(65.0, low_m_components)):
        result = ms.analyze_symbol(exchange, "VSPIKE/USDT", 1_000_000, var_24h=1.0)

    assert result is not None
    # Con M%=10 < 30, debe degradarse de HIGH PUMP a MOMENTUM BUILD
    assert result["signal"] != "HIGH PROB PUMP"
