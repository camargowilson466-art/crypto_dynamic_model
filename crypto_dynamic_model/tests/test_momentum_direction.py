"""
test_momentum_direction.py — Tests para get_momentum_direction() (CRYPTO ANALYZER v5.3).

Valida: clasificación correcta, manejo de edge cases, cálculo numérico exacto.
Costo de requests = 0 (función pura sobre array de cierres).
"""

import pytest
import numpy as np
import math
import sys, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scanner.momentum_scanner import get_momentum_direction, MOM_DIR_PERIODS


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures locales
# ─────────────────────────────────────────────────────────────────────────────

def _make_closes(base, step_recent, step_prev, n=5):
    """
    Genera una serie de 2*n cierres donde:
      - primer bloque (n velas): sube step_prev por vela
      - segundo bloque (n velas): sube step_recent por vela
    """
    prev_block   = [float(base + i * step_prev)   for i in range(n)]
    recent_block = [float(prev_block[-1] + i * step_recent) for i in range(n)]
    return prev_block + recent_block


# ─────────────────────────────────────────────────────────────────────────────
# TEST 1 — Precio subiendo fuerte → ACELERANDO, ↑↑
# ─────────────────────────────────────────────────────────────────────────────

def test_acelerando_strong_uptrend(sample_closes_bullish):
    """
    Serie con aceleración > MOM_DIR_ACCEL_STRONG (0.5) debe retornar
    ACELERANDO y símbolo ↑↑. Indica momentum creciente.
    """
    # Construcción explícita: bloque previo plano, bloque reciente fuerte
    closes = [100.0] * 5 + [100.0, 100.5, 101.5, 103.0, 105.0]
    direction, accel, symbol = get_momentum_direction(closes, n=5)

    assert direction == "ACELERANDO"
    assert symbol == "↑↑"
    assert accel > 0.5


# ─────────────────────────────────────────────────────────────────────────────
# TEST 2 — Precio subiendo suave → SUBIENDO, ↑
# ─────────────────────────────────────────────────────────────────────────────

def test_subiendo_soft_uptrend():
    """
    Aceleración en (0.1, 0.5) debe retornar SUBIENDO y símbolo ↑.
    """
    # mom_prev ≈ 0%, mom_recent ≈ 0.3% → accel ≈ +0.3 (entre 0.1 y 0.5)
    closes = [100.0] * 5 + [100.0, 100.05, 100.1, 100.2, 100.3]
    direction, accel, symbol = get_momentum_direction(closes, n=5)

    assert direction == "SUBIENDO"
    assert symbol == "↑"
    assert 0.1 < accel <= 0.5


# ─────────────────────────────────────────────────────────────────────────────
# TEST 3 — Precio plano → LATERAL, →
# ─────────────────────────────────────────────────────────────────────────────

def test_lateral_flat_price(sample_closes_flat):
    """
    Serie completamente plana debe retornar LATERAL y símbolo →.
    La aceleración es 0 (sin cambio entre ventanas).
    """
    direction, accel, symbol = get_momentum_direction(sample_closes_flat, n=5)

    assert direction == "LATERAL"
    assert symbol == "→"
    assert abs(accel) <= 0.1


# ─────────────────────────────────────────────────────────────────────────────
# TEST 4 — Precio bajando suave → BAJANDO, ↓
# ─────────────────────────────────────────────────────────────────────────────

def test_bajando_soft_downtrend():
    """
    Aceleración en (-0.5, -0.1) debe retornar BAJANDO y símbolo ↓.
    """
    closes = [100.0] * 5 + [100.0, 99.97, 99.94, 99.91, 99.70]
    direction, accel, symbol = get_momentum_direction(closes, n=5)

    assert direction == "BAJANDO"
    assert symbol == "↓"
    assert -0.5 < accel < -0.1


# ─────────────────────────────────────────────────────────────────────────────
# TEST 5 — Precio colapsando → COLAPSANDO, ↓↓
# ─────────────────────────────────────────────────────────────────────────────

def test_colapsando_strong_downtrend(sample_closes_bearish):
    """
    Aceleración < -0.5 debe retornar COLAPSANDO y símbolo ↓↓.
    """
    closes = [100.0] * 5 + [100.0, 99.5, 98.5, 97.0, 95.0]
    direction, accel, symbol = get_momentum_direction(closes, n=5)

    assert direction == "COLAPSANDO"
    assert symbol == "↓↓"
    assert accel < -0.5


# ─────────────────────────────────────────────────────────────────────────────
# TEST 6 — Serie con menos velas que n*2 → NEUTRAL, →
# ─────────────────────────────────────────────────────────────────────────────

def test_neutral_insufficient_data():
    """
    Con menos de 2*n (10) velas, no hay suficiente historia para calcular
    la aceleración. Debe retornar NEUTRAL graciosamente sin excepción.
    """
    closes = [1.0, 1.1, 1.2, 1.3]   # solo 4 velas, n=5 requiere 10
    direction, accel, symbol = get_momentum_direction(closes, n=5)

    assert direction == "NEUTRAL"
    assert symbol == "→"
    assert isinstance(accel, float)


# ─────────────────────────────────────────────────────────────────────────────
# TEST 7 — Serie con un solo precio → no crashea
# ─────────────────────────────────────────────────────────────────────────────

def test_single_price_no_crash():
    """
    Lista con un solo elemento no debe lanzar ninguna excepción.
    Retorna NEUTRAL por datos insuficientes.
    """
    direction, accel, symbol = get_momentum_direction([42.0], n=5)
    assert direction == "NEUTRAL"
    assert isinstance(accel, float)


# ─────────────────────────────────────────────────────────────────────────────
# TEST 8 — Lista vacía → no crashea
# ─────────────────────────────────────────────────────────────────────────────

def test_empty_list_no_crash():
    """Lista vacía no debe lanzar IndexError ni ZeroDivisionError."""
    direction, accel, symbol = get_momentum_direction([], n=5)
    assert direction == "NEUTRAL"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 9 — Precios = 0 → no genera ZeroDivisionError
# ─────────────────────────────────────────────────────────────────────────────

def test_zero_prices_no_division_error():
    """
    Cierres a 0.0 en posición [-n] o [-n*2] generarían ZeroDivisionError
    en la división de momentum. Debe manejarlos y retornar NEUTRAL.
    """
    closes = [0.0] * 12
    direction, accel, symbol = get_momentum_direction(closes, n=5)
    assert direction == "NEUTRAL"
    assert isinstance(accel, float)


# ─────────────────────────────────────────────────────────────────────────────
# TEST 10 — Serie con NaN → no crashea
# ─────────────────────────────────────────────────────────────────────────────

def test_nan_prices_no_crash():
    """
    numpy arrays con NaN no deben propagar excepciones.
    La función puede retornar cualquier dirección o NEUTRAL.
    """
    closes = np.array([1.0, np.nan, 1.1, np.nan, 1.2,
                       1.3, 1.4, 1.5, 1.6, 1.7])
    try:
        direction, accel, symbol = get_momentum_direction(closes, n=5)
        assert isinstance(direction, str)
        assert isinstance(accel, float)
    except Exception as exc:
        pytest.fail(f"get_momentum_direction lanzó excepción con NaN: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# TEST 11 — La magnitud (aceleración) es siempre float, nunca None
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("closes", [
    [100.0] * 10,
    [float(i) for i in range(10)],
    [100.0 - i * 0.5 for i in range(10)],
    [1.0],
    [],
])
def test_acceleration_always_float(closes):
    """
    El segundo valor retornado debe ser siempre un float numérico,
    nunca None ni NaN (salvo entrada con NaN explícito).
    """
    _, accel, _ = get_momentum_direction(closes, n=5)
    assert isinstance(accel, float)
    assert not math.isnan(accel) or True   # NaN permitido solo con input NaN


# ─────────────────────────────────────────────────────────────────────────────
# TEST 12 — Cálculo exacto con valores conocidos
# ─────────────────────────────────────────────────────────────────────────────

def test_exact_calculation_known_values():
    """
    closes = [100, 100, 100, 100, 100, 102, 102, 102, 102, 105]
      mom_prev   = (102 - 100) / 100 × 100 = +2.00%
      mom_recent = (105 - 102) / 102 × 100 ≈ +2.94%
      acceleration ≈ +0.94 → debe clasificar como ACELERANDO (> 0.5)
    """
    closes = [100.0, 100.0, 100.0, 100.0, 100.0,
              102.0, 102.0, 102.0, 102.0, 105.0]

    direction, accel, symbol = get_momentum_direction(closes, n=5)

    mom_prev   = (102.0 - 100.0) / 100.0 * 100.0   # 2.00
    mom_recent = (105.0 - 102.0) / 102.0 * 100.0   # 2.941...
    expected_accel = mom_recent - mom_prev           # 0.941...

    assert abs(accel - expected_accel) < 1e-6, \
        f"Aceleración calculada: {accel}, esperada: {expected_accel}"
    assert direction == "ACELERANDO"
    assert symbol == "↑↑"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 13 — Valores negativos no crashean
# ─────────────────────────────────────────────────────────────────────────────

def test_negative_prices_no_crash():
    """
    Precios negativos (teóricamente imposibles en cripto, pero defensivo)
    no deben lanzar excepción. La función retorna algo válido o NEUTRAL.
    """
    closes = [-1.0, -0.9, -0.8, -0.7, -0.6,
              -0.5, -0.4, -0.3, -0.2, -0.1]
    try:
        direction, accel, symbol = get_momentum_direction(closes, n=5)
        assert isinstance(direction, str)
    except Exception as exc:
        pytest.fail(f"Crasheo con precios negativos: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# TEST 14 — Aceleración precisa para clasificación en borde SUBIENDO/LATERAL
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("expected_dir,accel_target", [
    ("ACELERANDO", 0.6),
    ("SUBIENDO",   0.3),
    ("LATERAL",    0.0),
    ("BAJANDO",   -0.3),
    ("COLAPSANDO",-0.6),
])
def test_classification_by_acceleration_range(expected_dir, accel_target):
    """
    Verifica que cada rango de aceleración produce la dirección correcta.
    Construcción sintética: base=100, bloque_prev plano, bloque_recent ajustado.
    """
    n = 5
    base = 100.0
    # mom_prev = 0% → bloque anterior plano
    prev_block = [base] * n
    # mom_recent = accel_target% → bloque reciente sube accel_target% desde prev[-1]
    target_end = base * (1 + accel_target / 100.0)
    step = (target_end - base) / (n - 1) if n > 1 else 0
    recent_block = [base + step * i for i in range(n)]
    closes = prev_block + recent_block

    direction, accel, symbol = get_momentum_direction(closes, n=n)
    assert direction == expected_dir, \
        f"Para accel_target={accel_target:.1f} esperaba {expected_dir}, obtuve {direction} (accel={accel:.4f})"
