"""
test_reversal_detector.py — Tests para el detector de reversiones (CRYPTO ANALYZER v5.3).

Valida: _check_reversal_candidate (5 condiciones), _calculate_reversal_levels (Fibonacci),
y el cuadro de reversión completo con mocks de print.
"""

import pytest
import sys, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scanner.momentum_scanner import (
    _check_reversal_candidate,
    _calculate_reversal_levels,
    _print_reversal_box,
    REVERSAL_VAR24H_MIN,
    REVERSAL_ACCEL_MAX,
    REVERSAL_BS_MAX,
    REVERSAL_MIN_CONDITIONS,
    REVERSAL_WATCH_CONDITIONS,
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_candidate(var24=10.0, accel=-0.5, bs=0.30, vol_decay=True, wall=True):
    """Construye un dict de resultado con las 5 condiciones de reversión."""
    return {
        "symbol":          "REVTEST/USDT",
        "price":           0.0946,
        "score":           50.0,
        "signal":          "MOMENTUM BUILD",
        "signal_notes":    [],
        "var_24h":         var24,
        "acceleration":    accel,
        "buy_ratio":       bs,
        "vol_decaying":    vol_decay,
        "has_wall":        wall,
        "wall_price":      0.0958,
        "wall_size":       49_280_000.0,
        "mom_dir_sym":     "↓↓",
        "pump_start_price": 0.0700,
        "components":      {"energy": 50, "momentum": 50,
                            "atr_comp": 50, "volume": 50, "ma_align": 50},
    }


# ─────────────────────────────────────────────────────────────────────────────
# _check_reversal_candidate — 5 condiciones
# ─────────────────────────────────────────────────────────────────────────────

def test_all_five_conditions_met():
    """5/5 condiciones → (True, False, 5, [T,T,T,T,T])."""
    r = _make_candidate()
    is_high, is_watch, n, flags = _check_reversal_candidate(r)

    assert is_high is True
    assert n == 5
    assert all(flags)


def test_exactly_four_conditions():
    """4/5 condiciones → (False, True, 4) — WATCHLIST pero no ALTA PROB."""
    r = _make_candidate(wall=False)   # cond5 falla
    is_high, is_watch, n, flags = _check_reversal_candidate(r)

    assert is_high is False
    assert is_watch is True
    assert n == 4
    assert flags[4] is False


def test_exactly_three_conditions():
    """3/5 condiciones → (False, False, 3) — ni ALTA PROB ni WATCHLIST."""
    r = _make_candidate(wall=False, vol_decay=False)
    is_high, is_watch, n, flags = _check_reversal_candidate(r)

    assert is_high is False
    assert is_watch is False
    assert n == 3


def test_zero_conditions():
    """Ninguna condición cumplida → (False, False, 0, [F,F,F,F,F])."""
    r = _make_candidate(var24=1.0, accel=0.5, bs=0.70,
                        vol_decay=False, wall=False)
    is_high, is_watch, n, flags = _check_reversal_candidate(r)

    assert is_high is False
    assert n == 0
    assert not any(flags)


# ─────────────────────────────────────────────────────────────────────────────
# Boundary values en los umbrales
# ─────────────────────────────────────────────────────────────────────────────

def test_var24h_exact_boundary():
    """
    var24h = exactamente REVERSAL_VAR24H_MIN (8.0) usa >, no >=.
    → cond1 = False (no estrictamente mayor).
    """
    r = _make_candidate(var24=REVERSAL_VAR24H_MIN)
    _, _, _, flags = _check_reversal_candidate(r)
    assert flags[0] is False   # 8.0 > 8.0 es False


def test_var24h_just_above_boundary():
    """var24h = 8.0001 → cond1 = True."""
    r = _make_candidate(var24=REVERSAL_VAR24H_MIN + 0.0001)
    _, _, _, flags = _check_reversal_candidate(r)
    assert flags[0] is True


def test_buy_ratio_exact_boundary():
    """
    buy_ratio = exactamente REVERSAL_BS_MAX (0.42) usa <, no <=.
    → cond3 = False (no estrictamente menor).
    """
    r = _make_candidate(bs=REVERSAL_BS_MAX)
    _, _, _, flags = _check_reversal_candidate(r)
    assert flags[2] is False   # 0.42 < 0.42 es False


def test_buy_ratio_just_below_boundary():
    """buy_ratio = 0.4199 → cond3 = True."""
    r = _make_candidate(bs=REVERSAL_BS_MAX - 0.0001)
    _, _, _, flags = _check_reversal_candidate(r)
    assert flags[2] is True


def test_vol_decaying_false_blocks_signal():
    """
    vol_decaying=False bloquea la señal aunque las otras 4 condiciones sean True.
    """
    r = _make_candidate(vol_decay=False)
    is_high, is_watch, n, flags = _check_reversal_candidate(r)

    assert flags[3] is False
    assert is_high is False       # falta cond4 → solo 4 → watchlist
    assert n == 4


def test_wall_false_blocks_high_prob():
    """
    wall_detected=False impide ALTA PROB aunque las otras 4 estén OK.
    """
    r = _make_candidate(wall=False)
    is_high, is_watch, n, flags = _check_reversal_candidate(r)

    assert flags[4] is False
    assert is_high is False


# ─────────────────────────────────────────────────────────────────────────────
# _calculate_reversal_levels
# ─────────────────────────────────────────────────────────────────────────────

def test_stop_loss_above_entry():
    """stop_loss siempre debe ser mayor que entry_high (precio actual)."""
    levels = _calculate_reversal_levels(
        current_price=0.0946, pump_start_price=0.0700, wall_price=0.0958
    )
    assert levels["stop_loss"] > levels["entry_high"]


def test_target1_below_current():
    """target_1 (38.2%) siempre debe ser menor que el precio actual."""
    levels = _calculate_reversal_levels(
        current_price=0.0946, pump_start_price=0.0700, wall_price=0.0958
    )
    assert levels["target_1"] < levels["entry_high"]


def test_target2_below_target1():
    """target_2 (61.8%) siempre debe ser menor que target_1 (38.2%)."""
    levels = _calculate_reversal_levels(
        current_price=0.0946, pump_start_price=0.0700, wall_price=0.0958
    )
    assert levels["target_2"] < levels["target_1"]


def test_entry_low_below_entry_high():
    """entry_low siempre debe ser <= entry_high."""
    levels = _calculate_reversal_levels(
        current_price=1.50, pump_start_price=1.20, wall_price=1.55
    )
    assert levels["entry_low"] <= levels["entry_high"]


def test_exact_fibonacci_values():
    """
    Con current=0.0946, pump_start=0.0700, wall=0.0958:
      pump_range = 0.0246
      stop_loss  = 0.0958 * 1.005 ≈ 0.096279
      target_1   = 0.0946 - 0.0246 * 0.382 ≈ 0.08520
      target_2   = 0.0946 - 0.0246 * 0.618 ≈ 0.07940
    """
    current    = 0.0946
    pump_start = 0.0700
    wall       = 0.0958
    levels = _calculate_reversal_levels(current, pump_start, wall)

    pump_range = current - pump_start
    expected_sl = wall * 1.005
    expected_t1 = current - pump_range * 0.382
    expected_t2 = current - pump_range * 0.618

    assert abs(levels["stop_loss"] - expected_sl) < 1e-8
    assert abs(levels["target_1"]  - expected_t1) < 1e-8
    assert abs(levels["target_2"]  - expected_t2) < 1e-8


def test_pump_start_equal_current_no_crash():
    """
    pump_start = current_price → pump_range = 0, niveles colapsan sin excepción.
    """
    try:
        levels = _calculate_reversal_levels(
            current_price=1.0, pump_start_price=1.0, wall_price=1.02
        )
        # Con pump_range=0, target_1 y target_2 coinciden con current
        assert abs(levels["target_1"] - 1.0) < 1e-9
        assert abs(levels["target_2"] - 1.0) < 1e-9
    except Exception as exc:
        pytest.fail(f"Crasheo con pump_start = current: {exc}")


def test_pump_start_above_current_no_crash():
    """pump_start > current (pump invertido) no debe lanzar excepción."""
    try:
        levels = _calculate_reversal_levels(
            current_price=0.50, pump_start_price=0.70, wall_price=0.55
        )
        assert isinstance(levels["target_1"], float)
        assert isinstance(levels["target_2"], float)
    except Exception as exc:
        pytest.fail(f"Crasheo con pump_start > current: {exc}")


def test_high_precision_small_prices():
    """
    Precios con muchos decimales (ej: micro-caps a 0.0000085) no deben
    perder precisión por truncamiento de float.
    """
    current    = 0.0000085
    pump_start = 0.0000060
    wall       = 0.0000090

    levels = _calculate_reversal_levels(current, pump_start, wall)
    pump_range = current - pump_start
    expected_t1 = current - pump_range * 0.382

    assert abs(levels["target_1"] - expected_t1) < 1e-15


def test_stop_loss_uses_wall_when_wall_above_price():
    """
    Si wall_price > current_price, stop_loss = wall_price * 1.005.
    Si wall_price <= current_price, stop_loss = current * 1.005 * 1.005.
    """
    # wall > current → SL basado en wall
    levels_with_wall = _calculate_reversal_levels(
        current_price=1.0, pump_start_price=0.8, wall_price=1.05
    )
    assert abs(levels_with_wall["stop_loss"] - 1.05 * 1.005) < 1e-9

    # wall <= current → SL basado en current * 1.005
    levels_no_wall = _calculate_reversal_levels(
        current_price=1.0, pump_start_price=0.8, wall_price=0.0
    )
    assert abs(levels_no_wall["stop_loss"] - 1.0 * 1.005 * 1.005) < 1e-9


# ─────────────────────────────────────────────────────────────────────────────
# _print_reversal_box — sin candidatos no imprime nada
# ─────────────────────────────────────────────────────────────────────────────

def test_reversal_box_empty_when_no_candidates(capsys):
    """
    Si ningún resultado tiene >= 4 condiciones, el cuadro no se imprime.
    Evita output vacío que confundiría al usuario.
    """
    no_candidates = [
        _make_candidate(var24=1.0, accel=0.5, bs=0.70,
                        vol_decay=False, wall=False)
    ]
    _print_reversal_box(no_candidates)
    captured = capsys.readouterr()
    assert "REVERSION" not in captured.out.upper()


def test_reversal_box_prints_when_candidate(capsys):
    """
    Con un candidato válido (5/5), el cuadro sí se imprime con el símbolo.
    """
    candidates = [_make_candidate()]
    _print_reversal_box(candidates)
    captured = capsys.readouterr()
    assert "REVERSION" in captured.out.upper() or "REVERSIÓN" in captured.out
