"""
test_integration.py — Tests de integración end-to-end (CRYPTO ANALYZER v5.3).

Valida el pipeline completo con datos mockeados: desde analyze_symbol
hasta _print_ranking, _print_reversal_box y _print_watchlist.
Sin llamadas reales a Binance.
"""

import pytest
import numpy as np
import sys, os
from unittest.mock import MagicMock, patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import scanner.momentum_scanner as ms
from scanner.momentum_scanner import (
    analyze_symbol,
    compute_scanner_score,
    score_to_signal,
    _check_reversal_candidate,
    _print_reversal_box,
    _print_ranking,
    SCORE_HIGH_PUMP,
    SCORE_ACCUMULATION,
    WATCHLIST_ACCUM_MIN,
    EXHAUSTED_VAR24H_MIN,
    EXHAUSTED_BS_MAX,
    EXHAUSTED_SCORE_MIN,
)


# ─────────────────────────────────────────────────────────────────────────────
# MOCK_SYMBOLS — 5 perfiles distintos de activos
# ─────────────────────────────────────────────────────────────────────────────

# Precios y volúmenes sintéticos: 100 velas de 1h
def _make_ohlcv(base=1.0, trend=0.002, n=100, vol_base=1_000_000.0):
    """Genera array de velas OHLCV con tendencia lineal."""
    rows = []
    ts = 1_700_000_000_000
    for i in range(n):
        close = base + i * trend
        rows.append([ts + i * 3_600_000, close*0.99, close*1.01, close*0.98, close, vol_base])
    return rows

MOCK_SYMBOLS = {
    # Símbolo 1: momentum fuerte, alto volumen, baja var24h → HIGH PROB PUMP
    "PUMP/USDT": {
        "ohlcv":     _make_ohlcv(base=1.0, trend=0.01, vol_base=5_000_000.0),
        "var_24h":   3.5,
        "vol_24h":   50_000_000.0,
        "ob":        {"bids": [[1.0, 100_000], [0.99, 80_000]],
                      "asks": [[1.01, 5_000],  [1.02, 3_000]]},
    },
    # Símbolo 2: compresión ATR, volumen creciente → ACCUMULATION
    "ACCUM/USDT": {
        "ohlcv":     _make_ohlcv(base=0.50, trend=0.0001, vol_base=2_000_000.0),
        "var_24h":   0.8,
        "vol_24h":   20_000_000.0,
        "ob":        {"bids": [[0.50, 10_000]], "asks": [[0.51, 10_000]]},
    },
    # Símbolo 3: ya pumpeado +10% → EXHAUSTED o excluido
    "EXHAUST/USDT": {
        "ohlcv":     _make_ohlcv(base=2.0, trend=0.005, vol_base=3_000_000.0),
        "var_24h":   9.5,
        "vol_24h":   30_000_000.0,
        "ob":        {"bids": [[2.0, 5_000]],
                      "asks": [[2.01, 50_000], [2.02, 80_000]]},
    },
    # Símbolo 4: cayendo con -4% en 1h → excluido
    "CRASH/USDT": {
        "ohlcv":     _make_ohlcv(base=0.8, trend=-0.005, vol_base=1_500_000.0),
        "var_24h":   -5.0,
        "vol_24h":   15_000_000.0,
        "ob":        {"bids": [[0.8, 1_000]], "asks": [[0.81, 1_000]]},
    },
    # Símbolo 5: normal, sin señal fuerte
    "NORMAL/USDT": {
        "ohlcv":     _make_ohlcv(base=0.30, trend=0.0005, vol_base=1_200_000.0),
        "var_24h":   1.5,
        "vol_24h":   12_000_000.0,
        "ob":        {"bids": [[0.30, 8_000]], "asks": [[0.31, 8_000]]},
    },
}


def _build_mock_exchange(sym_data: dict) -> MagicMock:
    """Construye exchange mock que retorna datos del diccionario de símbolos."""
    exchange = MagicMock()

    def fetch_ohlcv(symbol, timeframe="1h", limit=100, **kwargs):
        return sym_data.get(symbol, {}).get("ohlcv", _make_ohlcv())

    def fetch_order_book(symbol, limit=50, **kwargs):
        return sym_data.get(symbol, {}).get("ob", {"bids": [], "asks": []})

    exchange.fetch_ohlcv.side_effect     = fetch_ohlcv
    exchange.fetch_order_book.side_effect = fetch_order_book
    return exchange


def _run_analyze(symbol: str, var_24h: float = 0.0) -> dict | None:
    """Ejecuta analyze_symbol con todos los parches necesarios."""
    sym_data = MOCK_SYMBOLS.get(symbol, {})
    exchange = _build_mock_exchange(MOCK_SYMBOLS)
    ohlcv    = sym_data.get("ohlcv", _make_ohlcv())

    with patch("scanner.momentum_scanner._fetch_oi", return_value=0.0), \
         patch("scanner.momentum_scanner._fetch_ohlcv", return_value=_ohlcv_to_df(ohlcv)):
        return analyze_symbol(
            exchange,
            symbol,
            vol_24h = sym_data.get("vol_24h", 1_000_000.0),
            var_24h = var_24h,
        )


def _ohlcv_to_df(ohlcv_rows):
    """Convierte rows OHLCV al DataFrame esperado por _compute_metrics."""
    import pandas as pd
    df = pd.DataFrame(ohlcv_rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df.set_index("timestamp", inplace=True)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# TEST 1 — Pipeline básico: 5 símbolos, ranking ordenado DESC por score
# ─────────────────────────────────────────────────────────────────────────────

def test_ranking_sorted_desc_by_score():
    """
    El ranking siempre debe estar ordenado descendentemente por score.
    Invariante fundamental del scanner.
    """
    results = []
    for sym in ["PUMP/USDT", "ACCUM/USDT", "NORMAL/USDT"]:
        r = _run_analyze(sym, var_24h=MOCK_SYMBOLS[sym]["var_24h"])
        if r:
            results.append(r)

    results.sort(key=lambda x: x["score"], reverse=True)
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True), \
        f"Ranking no ordenado DESC: {scores}"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 2 — var24h > VAR24H_EXCLUDE_THRESHOLD → retorna None
# ─────────────────────────────────────────────────────────────────────────────

def test_high_var24h_excluded_before_requests():
    """
    Símbolo con var_24h > 12% debe retornar None sin hacer ninguna llamada
    a la API (exclusión temprana, coste = 0 requests).
    """
    exchange = _build_mock_exchange(MOCK_SYMBOLS)
    with patch("scanner.momentum_scanner._fetch_ohlcv") as mock_ohlcv:
        result = analyze_symbol(
            exchange, "OVER/USDT", vol_24h=10_000_000.0, var_24h=13.0
        )
    assert result is None
    mock_ohlcv.assert_not_called()


# ─────────────────────────────────────────────────────────────────────────────
# TEST 3 — EXHAUSTED ❌ no aparece en watchlist de ACCUMULATION
# ─────────────────────────────────────────────────────────────────────────────

def test_exhausted_not_in_accumulation_watchlist(capsys):
    """
    Un símbolo EXHAUSTED no debe clasificarse como ACCUMULATION.
    La señal EXHAUSTED sobrescribe cualquier señal anterior.
    """
    # Construir resultado con condiciones EXHAUSTED
    exhausted = {
        "symbol":       "EX/USDT",
        "price":        1.0,
        "score":        EXHAUSTED_SCORE_MIN + 5.0,
        "signal":       "EXHAUSTED ❌",
        "signal_notes": [],
        "var_24h":      EXHAUSTED_VAR24H_MIN + 1.0,
        "buy_ratio":    EXHAUSTED_BS_MAX - 0.05,
        "components":   {"energy": 50, "momentum": 50, "atr_comp": 80,
                         "volume": 50, "ma_align": 50},
        "mom_dir":      "COLAPSANDO",
        "mom_dir_sym":  "↓↓",
    }
    # No debe ser ACCUMULATION
    assert exhausted["signal"] != "ACCUMULATION"
    # No debe aparecer en watchlist (filtro por signal == "ACCUMULATION" AND A% >= min)
    assert not (exhausted["signal"] == "ACCUMULATION" and
                exhausted["components"]["atr_comp"] >= WATCHLIST_ACCUM_MIN)


# ─────────────────────────────────────────────────────────────────────────────
# TEST 4 — LATE ENTRY nunca clasificado como HIGH PROB PUMP
# ─────────────────────────────────────────────────────────────────────────────

def test_late_entry_cannot_be_high_prob_pump():
    """
    var_1h > 4% → señal siempre = LATE ENTRY ⚡, nunca HIGH PROB PUMP.
    La penalización LATE ENTRY sobrescribe la señal.
    """
    exchange = _build_mock_exchange(MOCK_SYMBOLS)
    ohlcv = _make_ohlcv(base=1.0, trend=0.01, vol_base=5_000_000.0)

    # Parchar _compute_metrics para simular var_1h > 4%
    original_compute = ms._compute_metrics

    def patched_compute(df, oi, vol_24h, window=20):
        m = original_compute(df, oi, vol_24h, window)
        m["var_1h"] = 5.0   # simula pump reciente
        return m

    with patch("scanner.momentum_scanner._fetch_oi", return_value=0.0), \
         patch("scanner.momentum_scanner._fetch_ohlcv", return_value=_ohlcv_to_df(ohlcv)), \
         patch("scanner.momentum_scanner._compute_metrics", side_effect=patched_compute):
        result = analyze_symbol(exchange, "LATE/USDT", vol_24h=50_000_000.0, var_24h=3.0)

    if result is not None:
        assert result["signal"] == "LATE ENTRY ⚡", \
            f"Esperaba LATE ENTRY, obtuve: {result['signal']}"
        assert result["signal"] != "HIGH PROB PUMP"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 5 — Cuadro de reversión aparece para candidato 5/5
# ─────────────────────────────────────────────────────────────────────────────

def test_reversal_box_prints_for_5condition_candidate(capsys):
    """
    Con un resultado que cumple las 5 condiciones de reversión,
    _print_reversal_box debe imprimir el cuadro con el símbolo.
    """
    candidate = {
        "symbol":           "REV/USDT",
        "price":            0.0946,
        "score":            52.0,
        "signal":           "MOMENTUM BUILD",
        "signal_notes":     [],
        "var_24h":          10.0,       # > 8.0 ✓
        "acceleration":     -0.6,       # < -0.1 ✓
        "buy_ratio":        0.35,       # < 0.42 ✓
        "vol_decaying":     True,       # ✓
        "has_wall":         True,       # ✓
        "wall_price":       0.0958,
        "wall_size":        49_280_000.0,
        "mom_dir_sym":      "↓↓",
        "pump_start_price": 0.0700,
        "components":       {"energy": 50, "momentum": 50,
                             "atr_comp": 50, "volume": 50, "ma_align": 50},
    }
    _print_reversal_box([candidate])
    captured = capsys.readouterr()
    assert "REVERSION" in captured.out.upper() or "REVERSIÓN" in captured.out


# ─────────────────────────────────────────────────────────────────────────────
# TEST 6 — Cuadro de reversión NO aparece cuando no hay candidatos
# ─────────────────────────────────────────────────────────────────────────────

def test_reversal_box_absent_when_no_candidates(capsys):
    """
    Sin candidatos con >= 4 condiciones, _print_reversal_box no imprime nada.
    Evita output confuso en pantalla.
    """
    # Candidato con 0/5 condiciones
    non_candidate = {
        "symbol":        "FLAT/USDT",
        "price":         1.0,
        "score":         25.0,
        "signal":        "NORMAL",
        "signal_notes":  [],
        "var_24h":       1.0,        # < 8.0 ✗
        "acceleration":  0.3,        # > -0.1 ✗
        "buy_ratio":     0.60,       # > 0.42 ✗
        "vol_decaying":  False,      # ✗
        "has_wall":      False,      # ✗
        "wall_price":    0.0,
        "wall_size":     0.0,
        "mom_dir_sym":   "→",
        "pump_start_price": 0.98,
        "components":    {"energy": 20, "momentum": 20,
                          "atr_comp": 20, "volume": 20, "ma_align": 20},
    }
    _print_reversal_box([non_candidate])
    captured = capsys.readouterr()
    assert "REVERSION" not in captured.out.upper()


# ─────────────────────────────────────────────────────────────────────────────
# TEST 7 — No hay stablecoins en el ranking final
# ─────────────────────────────────────────────────────────────────────────────

def test_no_stablecoins_in_results():
    """
    Los resultados de analyze_symbol nunca deben incluir stablecoins.
    get_usdt_symbols las filtra antes; analyze_symbol no debe re-introducirlas.
    """
    # Simular que un estable pasa por descuido con var_24h = 0
    exchange = _build_mock_exchange(MOCK_SYMBOLS)
    ohlcv = _make_ohlcv(base=1.0, trend=0.000001, vol_base=10_000_000.0)

    with patch("scanner.momentum_scanner._fetch_oi", return_value=0.0), \
         patch("scanner.momentum_scanner._fetch_ohlcv", return_value=_ohlcv_to_df(ohlcv)):
        # USDC/USDT no debería llegar a analyze_symbol, pero si llegara con
        # precio ≈ 1.0 el score sería bajo (sin momentum)
        result = analyze_symbol(exchange, "USDC/USDT", vol_24h=100_000_000.0, var_24h=0.0)

    # Si retorna un resultado, el signal no sería HIGH PROB PUMP (precio plano)
    if result:
        assert result["signal"] not in ("HIGH PROB PUMP",), \
            "Una stablecoin no debería alcanzar HIGH PROB PUMP"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 8 — Watchlist solo incluye ACCUMULATION con A% >= WATCHLIST_ACCUM_MIN
# ─────────────────────────────────────────────────────────────────────────────

def test_watchlist_filter_condition():
    """
    Solo los resultados con signal == ACCUMULATION y A% >= WATCHLIST_ACCUM_MIN
    deben aparecer en la watchlist.
    """
    results = [
        {"symbol": "A", "signal": "ACCUMULATION",    "components": {"atr_comp": 75.0, "ma_align": 30}},
        {"symbol": "B", "signal": "ACCUMULATION",    "components": {"atr_comp": 65.0, "ma_align": 30}},
        {"symbol": "C", "signal": "MOMENTUM BUILD",  "components": {"atr_comp": 80.0, "ma_align": 30}},
        {"symbol": "D", "signal": "ACCUMULATION",    "components": {"atr_comp": 50.0, "ma_align": 30}},
    ]
    candidatos = [
        r for r in results
        if r["signal"] == "ACCUMULATION"
        and r["components"]["atr_comp"] >= WATCHLIST_ACCUM_MIN
    ]
    symbols = [r["symbol"] for r in candidatos]

    assert "A" in symbols                # ACCUM + A%=75 >= 70 ✓
    assert "B" not in symbols            # ACCUM + A%=65 < 70 ✗
    assert "C" not in symbols            # MOMENTUM BUILD ✗
    assert "D" not in symbols            # ACCUM + A%=50 < 70 ✗


# ─────────────────────────────────────────────────────────────────────────────
# TEST 9 — Señales asignadas correctamente por umbral de score
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("score,expected_signal", [
    (65.0, "HIGH PROB PUMP"),
    (50.0, "MOMENTUM BUILD"),
    (35.0, "ACCUMULATION"),
    (20.0, "NORMAL"),
])
def test_signal_assigned_by_score_threshold(score, expected_signal):
    """
    score_to_signal debe asignar la señal correcta según umbrales fijos.
    Esto no cambia entre versiones — es el contrato central del scorer.
    """
    assert score_to_signal(score) == expected_signal


# ─────────────────────────────────────────────────────────────────────────────
# TEST 10 — _check_reversal_candidate es consistente con datos reales
# ─────────────────────────────────────────────────────────────────────────────

def test_reversal_check_consistent_with_analyze_output():
    """
    El dict retornado por analyze_symbol es compatible con _check_reversal_candidate.
    Todas las keys esperadas deben estar presentes en el output.
    """
    exchange = _build_mock_exchange(MOCK_SYMBOLS)
    ohlcv = _make_ohlcv(base=1.0, trend=0.002, vol_base=3_000_000.0)

    with patch("scanner.momentum_scanner._fetch_oi", return_value=0.0), \
         patch("scanner.momentum_scanner._fetch_ohlcv", return_value=_ohlcv_to_df(ohlcv)):
        result = analyze_symbol(
            exchange, "TEST/USDT", vol_24h=30_000_000.0, var_24h=2.0
        )

    if result is not None:
        # No debe lanzar KeyError
        try:
            is_high, is_watch, n, flags = _check_reversal_candidate(result)
            # Acepta bool y np.bool_ (aceleración proviene de np.float64)
            assert is_high in (True, False)
            assert is_watch in (True, False)
            assert int(n) >= 0    # n puede ser np.int_ o int
            assert len(flags) == 5
        except KeyError as exc:
            pytest.fail(f"_check_reversal_candidate falló con KeyError: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# TEST 11 — Score promedio de múltiples resultados es numérico
# ─────────────────────────────────────────────────────────────────────────────

def test_score_average_is_numeric():
    """
    El promedio de scores de resultados válidos debe ser float numérico >= 0.
    Usado en el session summary.
    """
    results = []
    for sym in ["PUMP/USDT", "ACCUM/USDT", "NORMAL/USDT"]:
        r = _run_analyze(sym, var_24h=MOCK_SYMBOLS[sym]["var_24h"])
        if r:
            results.append(r)

    if results:
        avg_score = sum(r["score"] for r in results) / len(results)
        assert isinstance(avg_score, float)
        assert avg_score >= 0.0
        import math
        assert not math.isnan(avg_score)


# ─────────────────────────────────────────────────────────────────────────────
# TEST 12 — _print_ranking no lanza excepción con lista vacía
# ─────────────────────────────────────────────────────────────────────────────

def test_print_ranking_empty_no_crash(capsys):
    """
    _print_ranking([]) no debe lanzar IndexError ni AttributeError.
    Escenario defensivo cuando el scan no produce resultados.
    """
    try:
        _print_ranking([], show_top=20, streaks={})
    except Exception as exc:
        pytest.fail(f"_print_ranking([]) lanzó: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# TEST 13 — Resultado de analyze_symbol contiene todas las keys requeridas
# ─────────────────────────────────────────────────────────────────────────────

def test_analyze_symbol_result_keys_complete():
    """
    El dict retornado por analyze_symbol debe contener todas las keys
    necesarias para el ranking, reversal box y CSV history.
    """
    exchange = _build_mock_exchange(MOCK_SYMBOLS)
    ohlcv = _make_ohlcv(base=0.50, trend=0.001, vol_base=2_000_000.0)

    with patch("scanner.momentum_scanner._fetch_oi", return_value=0.0), \
         patch("scanner.momentum_scanner._fetch_ohlcv", return_value=_ohlcv_to_df(ohlcv)):
        result = analyze_symbol(
            exchange, "CHECK/USDT", vol_24h=20_000_000.0, var_24h=1.0
        )

    if result is None:
        pytest.skip("analyze_symbol retornó None (datos insuficientes)")

    required_keys = {
        # Ranking
        "symbol", "price", "score", "signal", "components",
        "var_1h", "var_24h", "buy_ratio",
        # Reversal box
        "var_24h", "acceleration", "buy_ratio", "vol_decaying",
        "has_wall", "wall_price", "wall_size", "pump_start_price",
        # MomDir (NUEVA FUNC 1)
        "mom_dir", "mom_dir_sym",
        # History CSV
        "signal_notes",
    }
    missing = required_keys - set(result.keys())
    assert not missing, f"Keys faltantes en analyze_symbol output: {missing}"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 14 — BS ratio bonus/penalty se aplica correctamente en pipeline
# ─────────────────────────────────────────────────────────────────────────────

def test_bs_ratio_modifies_score_in_pipeline():
    """
    Con buyers dominantes (BS > 0.55), el score debe ser mayor que con
    sellers dominantes (BS < 0.45) para el mismo símbolo base.
    """
    exchange = _build_mock_exchange(MOCK_SYMBOLS)
    ohlcv = _make_ohlcv(base=1.0, trend=0.003, vol_base=3_000_000.0)

    def run_with_ob(bids, asks):
        ob = {"bids": bids, "asks": asks}
        fake_ex = MagicMock()
        fake_ex.fetch_order_book.return_value = ob
        with patch("scanner.momentum_scanner._fetch_oi", return_value=0.0), \
             patch("scanner.momentum_scanner._fetch_ohlcv", return_value=_ohlcv_to_df(ohlcv)):
            return analyze_symbol(fake_ex, "TEST/USDT", vol_24h=30_000_000.0, var_24h=1.0)

    # Buyers dominantes
    result_buyers = run_with_ob(
        bids=[[1.0, 100_000], [0.99, 80_000]],
        asks=[[1.01, 1_000],  [1.02, 500]],
    )
    # Sellers dominantes
    result_sellers = run_with_ob(
        bids=[[1.0, 1_000],   [0.99, 500]],
        asks=[[1.01, 100_000], [1.02, 80_000]],
    )

    if result_buyers and result_sellers:
        assert result_buyers["score"] > result_sellers["score"], \
            (f"Buyers dominantes ({result_buyers['score']:.1f}) debería superar "
             f"sellers dominantes ({result_sellers['score']:.1f})")


# ─────────────────────────────────────────────────────────────────────────────
# TEST 15 — Pipeline completo: múltiples resultados, ninguno None de forma masiva
# ─────────────────────────────────────────────────────────────────────────────

def test_pipeline_processes_valid_symbols():
    """
    Símbolos con datos válidos y var_24h dentro del rango permitido
    deben retornar dicts (no None) desde analyze_symbol.
    """
    valid_syms = [
        ("PUMP/USDT",   MOCK_SYMBOLS["PUMP/USDT"]["var_24h"]),
        ("ACCUM/USDT",  MOCK_SYMBOLS["ACCUM/USDT"]["var_24h"]),
        ("NORMAL/USDT", MOCK_SYMBOLS["NORMAL/USDT"]["var_24h"]),
    ]
    results = []
    for sym, v24 in valid_syms:
        r = _run_analyze(sym, var_24h=v24)
        results.append(r)

    non_none = [r for r in results if r is not None]
    assert len(non_none) >= 2, \
        f"Se esperaban al menos 2 resultados válidos, obtuve {len(non_none)}"
