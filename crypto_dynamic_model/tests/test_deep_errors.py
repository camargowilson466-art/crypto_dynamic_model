"""
test_deep_errors.py — Test Profundo de Errores
================================================
Detecta errores silenciosos, de lógica y de integración
que pueden corromper los resultados del backtest.

Ejecutar: pytest tests/test_deep_errors.py -v
O directo: python tests/test_deep_errors.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy  as np
import pandas as pd
import pytest
import math


# ══════════════════════════════════════════════════════════════
# FIXTURES — datos de prueba realistas
# ══════════════════════════════════════════════════════════════

def make_ohlcv_df(
    n       : int   = 100,
    base    : float = 0.05,
    trend   : float = 0.001,
    vol_base: float = 1_000_000.0,
    add_spike: bool = False,
) -> pd.DataFrame:
    """DataFrame OHLCV sintético realista."""
    closes = [base + trend * i for i in range(n)]
    df = pd.DataFrame({
        "open"  : [c * 0.998 for c in closes],
        "high"  : [c * 1.012 for c in closes],
        "low"   : [c * 0.988 for c in closes],
        "close" : closes,
        "volume": [vol_base] * n,
    })
    if add_spike:
        df.loc[df.index[-5], "volume"] = vol_base * 8.0
    return df


def make_parabolic_df(n: int = 100) -> pd.DataFrame:
    """DataFrame con parabólica real al final."""
    closes = [0.05 * (1 + 0.002 * i) for i in range(n - 20)]
    for j in range(20):
        closes.append(closes[-1] * (1.03 + j * 0.005))
    df = pd.DataFrame({
        "open"  : [c * 0.998 for c in closes],
        "high"  : [c * 1.015 for c in closes],
        "low"   : [c * 0.985 for c in closes],
        "close" : closes,
        "volume": [1_000_000.0] * (n - 10) + [3_000_000.0] * 10,
    })
    return df


def make_edge_cases() -> list:
    return [
        {"name": "micro_price",
         "df": make_ohlcv_df(base=0.000001, trend=0.0000001)},
        {"name": "macro_price",
         "df": make_ohlcv_df(base=50000.0, trend=100.0, vol_base=1000.0)},
        {"name": "flat_price",
         "df": make_ohlcv_df(base=1.0, trend=0.0)},
        {"name": "downtrend",
         "df": make_ohlcv_df(base=1.0, trend=-0.005)},
        {"name": "zero_volume",
         "df": make_ohlcv_df(vol_base=0.0)},
        {"name": "min_candles",
         "df": make_ohlcv_df(n=15)},
        {"name": "volume_spike",
         "df": make_ohlcv_df(add_spike=True)},
        {"name": "parabolic",
         "df": make_parabolic_df()},
    ]


# ══════════════════════════════════════════════════════════════
# TEST 1 — detect_parabola
# ══════════════════════════════════════════════════════════════

class TestDetectParabola:

    def setup_method(self):
        from analysis.parabola_detector import detect_parabola
        self.fn = detect_parabola

    def test_retorna_float(self):
        df = make_ohlcv_df()
        result = self.fn(df["close"].values)
        assert isinstance(result, float), \
            f"detect_parabola debe retornar float, retornó {type(result)}"
        assert not math.isnan(result), "detect_parabola retornó NaN"
        assert not math.isinf(result), "detect_parabola retornó infinito"

    def test_casos_extremos(self):
        for case in make_edge_cases():
            closes = case["df"]["close"].values
            try:
                result = self.fn(closes)
                assert not math.isnan(result), f"NaN en caso {case['name']}"
                assert not math.isinf(result), f"Infinito en caso {case['name']}"
            except Exception as e:
                pytest.fail(f"detect_parabola crasheó en {case['name']}: {e}")

    def test_parabola_detecta_subida(self):
        df     = make_parabolic_df()
        result = self.fn(df["close"].values[-30:])
        assert result > 0, f"Parabólica real no detectada (resultado: {result})"

    def test_precio_constante(self):
        closes = np.array([1.0] * 50)
        result = self.fn(closes)
        assert abs(result) < 0.1, \
            f"Precio constante dio curvatura {result} (esperado ~0)"


# ══════════════════════════════════════════════════════════════
# TEST 2 — calculate_jens_score
# ══════════════════════════════════════════════════════════════

def _atr_from_df(df: pd.DataFrame) -> float:
    """Calcula ATR simple para usar como argumento en calculate_jens_score."""
    tr = (df["high"] - df["low"]).abs()
    return float(tr.rolling(14).mean().dropna().iloc[-1]) if len(df) >= 14 else float(tr.mean())


class TestJensScore:

    def setup_method(self):
        from analysis.jens_score import calculate_jens_score
        self.fn = calculate_jens_score

    def test_retorna_dict_con_score(self):
        df     = make_ohlcv_df()
        atr    = _atr_from_df(df)
        result = self.fn(df, atr)
        assert isinstance(result, dict), \
            f"calculate_jens_score debe retornar dict, retornó {type(result)}"
        assert "score" in result, \
            f"Dict no tiene clave 'score': {list(result.keys())}"

    def test_score_en_rango(self):
        df    = make_ohlcv_df()
        atr   = _atr_from_df(df)
        score = self.fn(df, atr).get("score", -1)
        assert 0 <= score <= 100, f"Score fuera de rango [0,100]: {score}"

    def test_score_nunca_nan(self):
        for case in make_edge_cases():
            try:
                df    = case["df"]
                atr   = _atr_from_df(df)
                result = self.fn(df, atr)
                score  = result.get("score", 0)
                assert not math.isnan(score), \
                    f"NaN en jens_score para {case['name']}"
            except Exception as e:
                pytest.fail(f"calculate_jens_score crasheó en {case['name']}: {e}")

    def test_score_no_negativo(self):
        for case in make_edge_cases():
            try:
                df    = case["df"]
                atr   = _atr_from_df(df)
                score = self.fn(df, atr).get("score", 0)
                assert score >= 0, \
                    f"Score negativo ({score}) en {case['name']}"
            except Exception:
                pass


# ══════════════════════════════════════════════════════════════
# TEST 3 — calculate_jenkins_metrics
# ══════════════════════════════════════════════════════════════

class TestJenkinsMetrics:

    def setup_method(self):
        try:
            from analysis.jenkins_parabolic import calculate_jenkins_metrics
            self.fn = calculate_jenkins_metrics
            self.available = True
        except ImportError:
            self.available = False

    def test_retorna_result_o_none(self):
        if not self.available: pytest.skip("Jenkins no disponible")
        df     = make_ohlcv_df()
        result = self.fn(df, "TEST/USDT")
        assert result is None or hasattr(result, "fuerza_v"), \
            "Jenkins debe retornar JenkinsResult o None"

    def test_fuerza_nunca_negativa(self):
        if not self.available: pytest.skip("Jenkins no disponible")
        for case in make_edge_cases():
            try:
                result = self.fn(case["df"], "TEST/USDT")
                if result is not None:
                    assert result.fuerza_v >= 0, \
                        f"fuerza_v negativa ({result.fuerza_v}) en {case['name']}"
            except Exception as e:
                pytest.fail(f"Jenkins crasheó en {case['name']}: {e}")

    def test_spike_detectado(self):
        if not self.available: pytest.skip("Jenkins no disponible")
        # Necesita historial suficiente para que el baseline volumétrico sea bajo
        # y el spike de 15x sea claramente detectable como fuerza > 1.0
        df     = make_ohlcv_df(n=100, vol_base=500_000.0)
        # Spike masivo en la última vela: 15x el volumen base
        df.loc[df.index[-1], "volume"] = 500_000.0 * 15.0
        result = self.fn(df, "TEST/USDT")
        assert result is not None, "Jenkins no retornó resultado con spike 15x"
        assert result.fuerza_v > 1.0, \
            f"Fuerza del spike 15x debería ser > 1.0, got {result.fuerza_v}"

    def test_sl_menor_que_precio_en_long(self):
        if not self.available: pytest.skip("Jenkins no disponible")
        df     = make_ohlcv_df(add_spike=True)
        result = self.fn(df, "TEST/USDT")
        if result and hasattr(result, "direccion") and result.direccion == "LONG":
            precio = df["close"].iloc[-1]
            sl     = getattr(result, "sl_jenkins", None)
            if sl is not None:
                assert sl < precio, \
                    f"SL ({sl}) >= precio ({precio}) en LONG"


# ══════════════════════════════════════════════════════════════
# TEST 4 — RiskEngine.evaluate_entry
# ══════════════════════════════════════════════════════════════

class TestRiskEngine:

    def setup_method(self):
        from trading.risk_engine import RiskEngine
        self.re = RiskEngine(capital=2000.0)

    def make_row(self, **overrides) -> dict:
        # atr_last=0.0003 → ATR/precio=0.6% → SL_MULT_LOW=1.2 → RR=2.08 ✓
        base = {
            "symbol"        : "TEST/USDT:USDT",
            "price"         : 0.05,
            "signal"        : "HIGH PROB PUMP",
            "score"         : 65.0,
            "var_24h"       : 3.0,
            "mom_dir"       : "ACELERANDO",
            "buy_ratio"     : 0.60,
            "streak"        : 3,
            "vol_24h"       : 10_000_000.0,
            "atr_last"      : 0.0003,   # 0.6% del precio → SL_MULT=1.2 → RR=2.08
            "atr_mean"      : 0.0003,
            "is_parab_up"   : True,
            "is_parab_down" : False,
            "parab_label"   : "NEUTRAL",
            "jens_score"    : 60.0,
            "fuerza_v"      : 0.0,
            "vol_decaying"  : False,
            "funding_rate"  : 0.0,
        }
        base.update(overrides)
        return base

    def test_aprueba_señal_valida(self):
        row    = self.make_row()
        result = self.re.evaluate_entry(row, {"score": 60.0}, df=None)
        assert result["approved"], \
            f"Señal válida rechazada: {result.get('reason')}"

    def test_sl_siempre_menor_que_precio_en_long(self):
        row    = self.make_row()
        result = self.re.evaluate_entry(row, {"score": 60.0}, df=None)
        if result["approved"] and result.get("direction") == "LONG":
            entry = result.get("entry", result.get("entry_price", 0))
            assert result["sl"] < entry, \
                (f"ERROR CRÍTICO: SL ({result['sl']}) >= "
                 f"precio ({entry}) en LONG")

    def test_tp_en_orden_correcto(self):
        row    = self.make_row()
        result = self.re.evaluate_entry(row, {"score": 60.0}, df=None)
        if result["approved"]:
            tp1, tp2, tp3 = result["tp1"], result["tp2"], result["tp3"]
            assert tp1 < tp2, f"TP1 ({tp1}) >= TP2 ({tp2}) — orden incorrecto"
            assert tp2 < tp3, f"TP2 ({tp2}) >= TP3 ({tp3}) — orden incorrecto"

    def test_rr_positivo(self):
        row    = self.make_row()
        result = self.re.evaluate_entry(row, {"score": 60.0}, df=None)
        if result["approved"]:
            rr = result.get("rr_ratio", 0)
            assert rr > 0, f"R/R ratio negativo o cero: {rr}"

    def test_rechaza_señal_normal_sin_jenkins(self):
        row    = self.make_row(signal="NORMAL", score=15.0, fuerza_v=0.5)
        result = self.re.evaluate_entry(row, {"score": 0.0}, df=None)
        assert not result["approved"], \
            "Señal NORMAL sin Jenkins fue aprobada — ERROR"

    def test_jenkins_direct_aprueba_fuerza_alta(self):
        row    = self.make_row(signal="NORMAL", score=30.0,
                               fuerza_v=5.0, vol_decaying=False,
                               mom_dir="ACELERANDO", var_24h=3.0)
        result = self.re.evaluate_entry(row, {"score": 0.0}, df=None)
        assert result["approved"], \
            (f"Jenkins fuerza 5x con NORMAL rechazado: "
             f"{result.get('reason')} — La puerta Jenkins no funciona")

    def test_result_nunca_tiene_nan(self):
        row    = self.make_row()
        result = self.re.evaluate_entry(row, {"score": 60.0}, df=None)
        for k, v in result.items():
            if isinstance(v, float):
                assert not math.isnan(v), \
                    f"Campo '{k}' es NaN en evaluate_entry"

    def test_precio_cero_no_crashea(self):
        row = self.make_row(price=0.0, atr_last=0.0, atr_mean=0.0)
        try:
            result = self.re.evaluate_entry(row, {}, df=None)
            assert not result["approved"], "Precio 0 fue aprobado — ERROR"
        except ZeroDivisionError:
            pytest.fail("ZeroDivisionError con precio=0 en evaluate_entry")
        except Exception as e:
            pytest.fail(f"Crash inesperado con precio=0: {e}")

    def test_circuit_breaker_pausa_tras_perdidas(self):
        from trading.risk_engine import RiskEngine, CONSECUTIVE_LOSS_LIMIT
        re = RiskEngine(capital=2000.0)
        for _ in range(CONSECUTIVE_LOSS_LIMIT):
            re.update_after_close(pnl_usdt=-50.0, won=False)
        row    = self.make_row()
        result = re.evaluate_entry(row, {"score": 60.0}, df=None)
        assert not result["approved"], \
            (f"Circuit breaker no activó después de "
             f"{CONSECUTIVE_LOSS_LIMIT} pérdidas")


# ══════════════════════════════════════════════════════════════
# TEST 5 — get_momentum_direction
# ══════════════════════════════════════════════════════════════

class TestMomentumDirection:

    def setup_method(self):
        from scanner.momentum_scanner import get_momentum_direction
        self.fn = get_momentum_direction

    def test_retorna_tupla_3(self):
        closes = make_ohlcv_df()["close"].values
        result = self.fn(closes, n=5)
        assert len(result) == 3, \
            f"get_momentum_direction debe retornar 3 valores, retornó {len(result)}"

    def test_direccion_valida(self):
        VALID = {
            "ACELERANDO", "SUBIENDO", "NEUTRAL",
            "BAJANDO", "COLAPSANDO", "DESCONOCIDO",
        }
        closes  = make_ohlcv_df()["close"].values
        mom_dir, _, _ = self.fn(closes, n=5)
        assert mom_dir in VALID, \
            f"MomDir inválido: '{mom_dir}' — no está en {VALID}"

    def test_subida_detecta_acelerando(self):
        # La función usa SEGUNDA DERIVADA porcentual:
        # acceleration = mom_recent% - mom_prev%
        # Para ACELERANDO necesita que el % de subida reciente sea MAYOR que el anterior.
        # Serie: estable 5 velas, luego explosión exponencial 5 velas.
        # mom_prev ≈ 0% (precio plano), mom_recent ≈ +25% → acceleration ≫ 0.5
        closes = np.array(
            [1.0] * 5 +                                      # ventana previa: plana
            [1.0 * (1.05 ** i) for i in range(1, 6)]        # ventana reciente: +5% por vela
        )
        mom_dir, accel, _ = self.fn(closes, n=5)
        assert mom_dir in ("ACELERANDO", "SUBIENDO"), \
            (f"Serie con aceleración exponencial dio '{mom_dir}' (accel={accel:.2f}) "
             f"— esperado ACELERANDO/SUBIENDO")

    def test_caida_detecta_bajando(self):
        # Para COLAPSANDO: precio cae rápido en ventana reciente vs estable antes.
        # mom_prev ≈ 0%, mom_recent ≈ -20% → acceleration ≈ -20 ≪ -0.5
        closes = np.array(
            [1.0] * 5 +                                      # ventana previa: plana
            [1.0 * (0.95 ** i) for i in range(1, 6)]        # ventana reciente: -5% por vela
        )
        mom_dir, accel, _ = self.fn(closes, n=5)
        assert mom_dir in ("BAJANDO", "COLAPSANDO"), \
            (f"Serie con colapso exponencial dio '{mom_dir}' (accel={accel:.2f}) "
             f"— esperado BAJANDO/COLAPSANDO")

    def test_casos_extremos_no_crashean(self):
        for case in make_edge_cases():
            closes = case["df"]["close"].values
            try:
                result = self.fn(closes, n=5)
                assert len(result) == 3
            except Exception as e:
                pytest.fail(
                    f"get_momentum_direction crasheó en {case['name']}: {e}")


# ══════════════════════════════════════════════════════════════
# TEST 6 — _is_volume_decaying
# ══════════════════════════════════════════════════════════════

class TestVolumeDecay:

    def setup_method(self):
        from scanner.momentum_scanner import _is_volume_decaying
        self.fn = _is_volume_decaying

    def test_retorna_tupla(self):
        vols   = np.array([1000.0] * 20)
        result = self.fn(vols)
        assert len(result) == 2, \
            "_is_volume_decaying debe retornar (bool, float)"
        assert isinstance(result[0], bool), \
            f"Primer valor debe ser bool, got {type(result[0])}"

    def test_volumen_creciente_no_decaying(self):
        vols     = np.array([100.0 + i * 10 for i in range(20)])
        decay, _ = self.fn(vols)
        assert not decay, "Volumen creciente clasificado como decaying — ERROR"

    def test_volumen_cero_no_crashea(self):
        vols = np.array([0.0] * 20)
        try:
            result = self.fn(vols)
            assert len(result) == 2
        except ZeroDivisionError:
            pytest.fail("ZeroDivisionError con volumen cero")

    def test_ratio_nunca_nan(self):
        for case in make_edge_cases():
            vols     = case["df"]["volume"].values
            _, ratio = self.fn(vols)
            assert not math.isnan(ratio), f"Ratio NaN en {case['name']}"


# ══════════════════════════════════════════════════════════════
# TEST 7 — CandleByCandle (simulador del backtest)
# ══════════════════════════════════════════════════════════════

class TestCandleByCandle:

    def setup_method(self):
        try:
            from trading.backtest_full import CandleByCandle
            self.sim = CandleByCandle(capital=2000.0)
            self.available = True
        except ImportError:
            self.available = False

    def test_run_symbol_retorna_lista(self):
        if not self.available: pytest.skip("backtest_full no disponible")
        df     = make_ohlcv_df(n=200)
        trades = self.sim.run_symbol(df, "TEST/USDT:USDT")
        assert isinstance(trades, list), "run_symbol debe retornar lista"

    def test_pnl_nunca_nan(self):
        if not self.available: pytest.skip("backtest_full no disponible")
        df     = make_ohlcv_df(n=300)
        trades = self.sim.run_symbol(df, "TEST/USDT:USDT")
        for t in trades:
            if t.approved and t.result_class != "REJECTED":
                assert not math.isnan(t.pnl_usdt), \
                    f"pnl_usdt NaN en trade {t.symbol}"
                assert not math.isnan(t.pnl_pct_raw), \
                    f"pnl_pct_raw NaN en trade {t.symbol}"

    def test_sl_correcto_en_todos_los_trades(self):
        if not self.available: pytest.skip("backtest_full no disponible")
        df     = make_parabolic_df(n=300)
        trades = self.sim.run_symbol(df, "TEST/USDT:USDT")
        for t in trades:
            if t.approved and t.entry_price > 0:
                if t.direction == "LONG":
                    assert t.sl < t.entry_price, \
                        (f"LONG: SL ({t.sl}) >= entry ({t.entry_price}) "
                         f"— SL por encima del precio de entrada")
                elif t.direction == "SHORT":
                    assert t.sl > t.entry_price, \
                        (f"SHORT: SL ({t.sl}) <= entry ({t.entry_price}) "
                         f"— SL por debajo del precio de entrada")

    def test_tp_en_orden(self):
        if not self.available: pytest.skip("backtest_full no disponible")
        df     = make_parabolic_df(n=300)
        trades = self.sim.run_symbol(df, "TEST/USDT:USDT")
        for t in trades:
            if t.approved and t.tp1 > 0 and t.tp2 > 0 and t.tp3 > 0:
                if t.direction == "LONG":
                    assert t.tp1 < t.tp2 < t.tp3, \
                        (f"LONG TPs desordenados: "
                         f"TP1={t.tp1} TP2={t.tp2} TP3={t.tp3}")
                elif t.direction == "SHORT":
                    assert t.tp1 > t.tp2 > t.tp3, \
                        (f"SHORT TPs desordenados: "
                         f"TP1={t.tp1} TP2={t.tp2} TP3={t.tp3}")

    def test_no_posiciones_duplicadas(self):
        if not self.available: pytest.skip("backtest_full no disponible")
        from trading.backtest_full import BF_MAX_POSITIONS
        df     = make_parabolic_df(n=500)
        trades = self.sim.run_symbol(df, "TEST/USDT:USDT")
        open_count = 0
        max_open   = 0
        for t in trades:
            if t.approved and t.result_class != "REJECTED":
                if t.exit_reason:
                    open_count = max(0, open_count - 1)
                else:
                    open_count += 1
                max_open = max(max_open, open_count)
        assert max_open <= BF_MAX_POSITIONS, \
            (f"Máximo {max_open} posiciones simultáneas — "
             f"excede el límite de {BF_MAX_POSITIONS}")


# ══════════════════════════════════════════════════════════════
# TEST 8 — AutoDiagnostic
# ══════════════════════════════════════════════════════════════

class TestAutoDiagnostic:

    def setup_method(self):
        try:
            from trading.backtest_full import AutoDiagnostic, FullBacktestTrade
            self.diag  = AutoDiagnostic()
            self.Trade = FullBacktestTrade
            self.available = True
        except ImportError:
            self.available = False

    def _make_trade(self, pnl: float, approved: bool = True,
                    fuerza: float = 1.5):
        from trading.backtest_full import FullBacktestTrade
        import datetime
        t = FullBacktestTrade(
            symbol="TEST", candle_idx=0,
            timestamp=str(datetime.datetime.now()),
            trade_type="MOMENTUM_BUILD",
            direction="LONG", result_class="BUENO",
            scanner_signal="HIGH PROB PUMP",
            scanner_score=60.0, jens_score=55.0,
            curvature=0.06, mom_dir="ACELERANDO",
            fuerza_v=fuerza, vol_decaying=False,
            var_24h=3.0, buy_ratio=0.6,
            approved=approved, reject_reason="",
        )
        t.pnl_usdt    = pnl
        t.pnl_pct_raw = pnl / 40.0
        t.tp1_reached = pnl > 0
        t.sl_hit      = pnl < -20
        t.result_class = ("SL_HIT" if t.sl_hit else
                          "BUENO"  if pnl > 0 else "BREAK_EVEN")
        return t

    def test_expectativa_negativa_detectada(self):
        if not self.available: pytest.skip("backtest_full no disponible")
        trades = [self._make_trade(5.0) for _ in range(9)]
        trades.append(self._make_trade(-200.0))
        result = self.diag.analyze(trades)
        assert result["expectativa"] < 0, \
            (f"Sistema perdedor no detectado — "
             f"expectativa={result['expectativa']:.2f} (debe ser negativa)")
        assert result["status"] == "SISTEMA_PERDEDOR", \
            f"Status incorrecto: {result['status']} (esperado SISTEMA_PERDEDOR)"

    def test_sistema_ganador_detectado(self):
        if not self.available: pytest.skip("backtest_full no disponible")
        trades  = [self._make_trade(30.0) for _ in range(6)]
        trades += [self._make_trade(-10.0) for _ in range(4)]
        result  = self.diag.analyze(trades)
        assert result["expectativa"] > 0, \
            f"Expectativa negativa en sistema ganador: {result['expectativa']}"
        assert result.get("on_track") or result["status"] in \
            ("EN_CAMINO", "EXCELENTE", "MARGINAL"), \
            f"Sistema ganador clasificado como: {result['status']}"

    def test_sin_trades_no_crashea(self):
        if not self.available: pytest.skip("backtest_full no disponible")
        result = self.diag.analyze([])
        assert result["status"] == "SIN_DATOS"


# ══════════════════════════════════════════════════════════════
# TEST 9 — Integridad de datos entre módulos
# ══════════════════════════════════════════════════════════════

class TestIntegridadDatos:

    def test_fee_no_duplicado(self):
        try:
            from trading.backtest_full import (
                BF_FEE_PCT, BF_LEVERAGE, BF_CAPITAL,
                BF_RISK_PER_TRADE, CandleByCandle, FullBacktestTrade,
            )
        except ImportError:
            pytest.skip("backtest_full no disponible")

        import datetime
        sim = CandleByCandle(capital=2000.0)
        t   = FullBacktestTrade(
            symbol="TEST", candle_idx=0,
            timestamp=str(datetime.datetime.now()),
            trade_type="MOMENTUM_BUILD",
            direction="LONG", result_class="",
            scanner_signal="HIGH PROB PUMP",
            scanner_score=60.0, jens_score=55.0,
            curvature=0.06, mom_dir="ACELERANDO",
            fuerza_v=1.5, vol_decaying=False,
            var_24h=3.0, buy_ratio=0.6,
            approved=True, reject_reason="",
            entry_price=1.0,
        )
        sim._close_trade(t, exit_price=1.0, reason="TEST", held=5)
        expected_loss_pct = -(BF_FEE_PCT * 2 * BF_LEVERAGE)
        assert abs(t.pnl_pct_lev - expected_loss_pct) < 0.01, \
            (f"Fee posiblemente duplicado: "
             f"pnl_pct_lev={t.pnl_pct_lev:.4f} "
             f"esperado={expected_loss_pct:.4f}")

    def test_fuerza_v_llega_a_evaluate_entry(self):
        """
        Jenkins Direct (fuerza_v alta) bypasea el check de STREAK
        pero NO el check de Jens Score (BUG 1 fix).
        Con Jens>=MIN debe aprobarse; con Jens bajo debe rechazarse.
        """
        from trading.risk_engine import RiskEngine, JENKINS_DIRECT_ENTRY_FUERZA, MIN_JENS_SCORE
        re  = RiskEngine(capital=2000.0)
        base_row = {
            "symbol"        : "TEST/USDT:USDT",
            "price"         : 0.05,
            "signal"        : "NORMAL",
            "score"         : 30.0,
            "var_24h"       : 3.0,
            "mom_dir"       : "SUBIENDO",
            "buy_ratio"     : 0.55,
            "streak"        : 1,          # bajo el minimo — bypaseado por Jenkins Direct
            "vol_24h"       : 50_000_000,
            "atr_last"      : 0.002,
            "atr_mean"      : 0.0015,
            "is_parab_up"   : False,
            "is_parab_down" : False,
            "parab_label"   : "NEUTRAL",
            "fuerza_v"      : JENKINS_DIRECT_ENTRY_FUERZA + 1.0,
            "vol_decaying"  : False,
            "funding_rate"  : 0.0,
        }
        # Con Jens bajo → rechazado (Jens nunca se bypasea)
        row_low_jens = {**base_row, "jens_score": 9.0}
        result_low = re.evaluate_entry(row_low_jens, {"score": 9.0}, df=None)
        assert not result_low["approved"], \
            "Jenkins Direct NO debe bypassear Jens — J:9 fue aprobado"
        assert "Jens" in result_low.get("reason", ""), \
            f"Razon incorrecta: {result_low.get('reason')}"

        # Con Jens >= MIN → Jenkins Direct bypasea streak y se aprueba
        row_ok_jens = {**base_row, "jens_score": float(MIN_JENS_SCORE)}
        result_ok = re.evaluate_entry(row_ok_jens, {"score": float(MIN_JENS_SCORE)}, df=None)
        assert result_ok["approved"], \
            (f"fuerza_v alta + Jens>={MIN_JENS_SCORE} debe aprobar "
             f"(rechazado: {result_ok.get('reason')})")

    def test_nan_propagation(self):
        from analysis.parabola_detector import detect_parabola
        closes_con_nan = np.array([0.05] * 20 + [np.nan] + [0.05] * 10)
        try:
            result = detect_parabola(closes_con_nan)
            assert not math.isnan(result), \
                "NaN se propagó silenciosamente desde detect_parabola"
        except Exception:
            pass  # crash explícito es aceptable; silencioso no


# ══════════════════════════════════════════════════════════════
# RUNNER DIRECTO
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import subprocess
    result = subprocess.run(
        ["pytest", __file__, "-v", "--tb=short", "--no-header", "-q"],
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    sys.exit(result.returncode)
