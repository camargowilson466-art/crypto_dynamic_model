"""
test_volume_decay.py — Tests para _is_volume_decaying() (CRYPTO ANALYZER v5.3).

Valida: detección de agotamiento de volumen post-pump, edge cases,
cálculo exacto con valores conocidos.
Costo de requests = 0 (función pura sobre array de volúmenes).
"""

import pytest
import numpy as np
import sys, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scanner.momentum_scanner import _is_volume_decaying, REVERSAL_VOL_DECAY


def _vol_decay(volumes) -> bool:
    """Desempaqueta el retorno (bool, float) de _is_volume_decaying."""
    result = _is_volume_decaying(volumes)
    if isinstance(result, tuple):
        return result[0]
    return result


# ─────────────────────────────────────────────────────────────────────────────
# TEST 1 — Volumen reciente claramente menor → True
# ─────────────────────────────────────────────────────────────────────────────

def test_volume_clearly_decaying(sample_volumes_decaying):
    """
    vol_pump=[1000,1200,1100] (media=1100), vol_recent=[600,700,650] (media=650).
    650 < 1100 * 0.75 = 825 → True (agotamiento confirmado).
    """
    assert _vol_decay(sample_volumes_decaying) is True


# ─────────────────────────────────────────────────────────────────────────────
# TEST 2 — Volumen reciente mayor → False
# ─────────────────────────────────────────────────────────────────────────────

def test_volume_sustained_returns_false(sample_volumes_sustained):
    """
    vol_recent >= vol_pump → False. El volumen no está cayendo,
    no hay señal de agotamiento.
    """
    assert _vol_decay(sample_volumes_sustained) is False


# ─────────────────────────────────────────────────────────────────────────────
# TEST 3 — Volumen reciente exactamente en el umbral → False
# ─────────────────────────────────────────────────────────────────────────────

def test_volume_at_exact_threshold():
    """
    vol_recent = vol_pump * REVERSAL_VOL_DECAY (exactamente 75%).
    El test usa < (estricto), no <=, por lo que en el límite es False.
    """
    vol_pump   = [1000.0, 1000.0, 1000.0,
                  1000.0, 1000.0, 1000.0]   # media = 1000
    # vol_recent media = 1000 * 0.75 = 750 (exactamente el umbral)
    vol_recent = [750.0, 750.0, 750.0]
    volumes = vol_pump + vol_recent

    # 750 < 750 es False → no hay decaimiento (limite estricto)
    assert _vol_decay(volumes) is False


def test_volume_just_below_threshold():
    """
    vol_recent = vol_pump * REVERSAL_VOL_DECAY - epsilon → True.
    Un epsilon por debajo del umbral confirma el agotamiento.
    """
    vol_pump   = [1000.0] * 6   # media = 1000
    vol_recent = [749.9, 749.9, 749.9]   # media = 749.9 < 750
    volumes = vol_pump + vol_recent

    assert _vol_decay(volumes) is True


# ─────────────────────────────────────────────────────────────────────────────
# TEST 4 — Lista con menos velas que pump_window + compare_window → False
# ─────────────────────────────────────────────────────────────────────────────

def test_insufficient_data_returns_false():
    """
    Con menos de 9 velas (3 + 6) no hay suficiente historial para comparar.
    Debe retornar False sin crash (comportamiento degradado gracioso).
    """
    assert _vol_decay([1000.0, 900.0, 800.0]) is False
    assert _vol_decay([1000.0] * 8) is False   # justo debajo del mínimo


# ─────────────────────────────────────────────────────────────────────────────
# TEST 5 — Lista vacía → False sin crash
# ─────────────────────────────────────────────────────────────────────────────

def test_empty_list_returns_false():
    """Lista vacía no debe lanzar IndexError. Retorna False."""
    assert _vol_decay([]) is False


# ─────────────────────────────────────────────────────────────────────────────
# TEST 6 — Lista con un solo elemento → False sin crash
# ─────────────────────────────────────────────────────────────────────────────

def test_single_element_returns_false():
    """Un solo volumen no permite ninguna comparación. Retorna False."""
    assert _vol_decay([5000.0]) is False


# ─────────────────────────────────────────────────────────────────────────────
# TEST 7 — Todos los volúmenes iguales → False
# ─────────────────────────────────────────────────────────────────────────────

def test_constant_volume_returns_false():
    """
    Volúmenes perfectamente constantes → vol_recent / vol_pump = 1.0.
    1.0 no es < 0.75 → False (no hay agotamiento).
    """
    assert _vol_decay([1000.0] * 9) is False


# ─────────────────────────────────────────────────────────────────────────────
# TEST 8 — Valores float e int mezclados → no crashea
# ─────────────────────────────────────────────────────────────────────────────

def test_mixed_int_float_no_crash():
    """
    Arrays con int y float mezclados deben procesarse sin TypeError.
    numpy y python manejan esto automáticamente.
    """
    volumes = [1000, 1200, 1100, 1000, 1100, 1050, 600, 700.0, 650]
    try:
        is_d = _vol_decay(volumes)
        assert isinstance(is_d, bool)
    except (TypeError, ValueError) as exc:
        pytest.fail(f"Crasheo con int/float mezclados: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# TEST 9 — Cálculo exacto con valores del enunciado
# ─────────────────────────────────────────────────────────────────────────────

def test_exact_calculation_known_values():
    """
    vol_pump_window   = [1000, 1200, 1100] → media = 1100
    vol_recent_window = [600,  700,  650]  → media = 650
    650 < 1100 * 0.75 = 825 → True
    """
    volumes = [
        1000.0, 1200.0, 1100.0,   # compare_window [-9:-3]
        1000.0, 1200.0, 1100.0,   # relleno
        600.0,  700.0,  650.0,    # pump_window [-3:]
    ]
    result = _vol_decay(volumes)
    assert result is True

    # Verificar los valores intermedios manualmente
    pump_w    = 3
    compare_w = 6
    vol_arr   = np.array(volumes)
    vol_recent_calc = float(np.mean(vol_arr[-pump_w:]))
    vol_pump_calc   = float(np.mean(vol_arr[-pump_w - compare_w:-pump_w]))

    assert abs(vol_recent_calc - 650.0)  < 0.01
    assert abs(vol_pump_calc   - 1100.0) < 0.01
    assert vol_recent_calc < vol_pump_calc * REVERSAL_VOL_DECAY


# ─────────────────────────────────────────────────────────────────────────────
# TEST 10 — vol_pump = 0 no genera ZeroDivisionError
# ─────────────────────────────────────────────────────────────────────────────

def test_zero_pump_volume_no_crash():
    """
    Si el volumen del pump fue 0 (token sin actividad), no debe dividir por 0.
    Retorna False.
    """
    volumes = [0.0] * 6 + [100.0, 200.0, 150.0]
    try:
        result = _vol_decay(volumes)
        assert result is False
    except ZeroDivisionError as exc:
        pytest.fail(f"ZeroDivisionError con vol_pump=0: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# TEST 11 — numpy array como input → funciona igual que lista
# ─────────────────────────────────────────────────────────────────────────────

def test_numpy_array_input():
    """
    La función debe aceptar tanto listas como numpy arrays sin diferencia.
    _compute_metrics pasa arrays numpy directamente.
    """
    volumes_list  = [1000.0] * 6 + [600.0, 700.0, 650.0]
    volumes_array = np.array(volumes_list)

    assert _vol_decay(volumes_list)  is True
    assert _vol_decay(volumes_array) is True


# ─────────────────────────────────────────────────────────────────────────────
# TEST 12 — Parametrized: varios escenarios de decaimiento
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("vol_pump_vals,vol_recent_vals,expected", [
    ([2000, 2000, 2000, 2000, 2000, 2000], [1000, 1000, 1000], True),   # -50%
    ([1000, 1000, 1000, 1000, 1000, 1000], [800, 800, 800],   False),   # -20% (no suficiente)
    ([1000, 1000, 1000, 1000, 1000, 1000], [740, 740, 740],   True),    # -26%
    ([500, 600, 550, 500, 600, 550],       [400, 420, 410],   True),    # -26%
    ([100, 100, 100, 100, 100, 100],       [90, 90, 90],       False),  # -10%
])
def test_decay_parametrized(vol_pump_vals, vol_recent_vals, expected):
    """Tests parametrizados con múltiples escenarios de decaimiento."""
    volumes = vol_pump_vals + vol_recent_vals
    assert _vol_decay(volumes) is expected
