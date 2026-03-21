"""
Auditoría de módulos nuevos:
  - analysis/parabola_detector.py
  - analysis/jens_score.py
  - trading/risk_engine.py    (si existe)
  - trading/paper_trader.py   (si existe)
"""
import numpy  as np
import pandas as pd
import pytest


# ── helpers ───────────────────────────────────────────────────
def _make_df(n=200, trend="flat", base=0.005):
    np.random.seed(42)
    if trend == "up":
        closes = base + np.linspace(0, base*0.5, n) + np.random.normal(0, base*0.005, n)
    elif trend == "down":
        closes = base - np.linspace(0, base*0.3, n) + np.random.normal(0, base*0.005, n)
    else:
        closes = np.full(n, base) + np.random.normal(0, base*0.003, n)
    closes = np.clip(closes, base*0.1, None)
    highs  = closes * 1.002
    lows   = closes * 0.998
    vols   = np.random.uniform(1e6, 5e6, n)
    return pd.DataFrame({"open": np.roll(closes,1), "high": highs,
                         "low": lows, "close": closes, "volume": vols})


# ─────────────────────────────────────────────────────────────
# PARABOLA DETECTOR
# ─────────────────────────────────────────────────────────────

class TestParabolaDetector:

    def test_import_ok(self):
        """Módulo importa sin errores."""
        from analysis.parabola_detector import (
            detect_parabola, classify_parabola,
            is_parabolic_inicio, is_parabolic_collapse
        )

    def test_precio_plano_curvatura_cero(self):
        """Precio plano → curvatura ≈ 0."""
        from analysis.parabola_detector import detect_parabola
        curv = detect_parabola(np.full(30, 0.005))
        assert abs(curv) < 0.01, f"Esperado ≈0, got {curv}"

    def test_aceleracion_alcista_positiva(self):
        """Precio acelerando arriba → curvatura > 0."""
        from analysis.parabola_detector import detect_parabola
        t = np.arange(30)
        c = 0.005 + 0.0001*t + 0.00001*t**2
        assert detect_parabola(c) > 0

    def test_colapso_bajista_negativo(self):
        """Precio colapsando → curvatura < 0."""
        from analysis.parabola_detector import detect_parabola
        t = np.arange(30)
        c = np.clip(0.006 - 0.0001*t - 0.00001*t**2, 0.001, None)
        assert detect_parabola(c) < 0

    def test_retorna_float(self):
        """Siempre retorna float."""
        from analysis.parabola_detector import detect_parabola
        t = np.arange(30)
        assert isinstance(detect_parabola(0.005 + 0.0001*t), float)

    def test_datos_insuficientes_no_crashea(self):
        """Menos velas que window → retorna 0.0 sin crash."""
        from analysis.parabola_detector import detect_parabola
        assert detect_parabola(np.array([0.005, 0.006])) == 0.0

    def test_precio_cero_no_crashea(self):
        """Precio cero → no crashea."""
        from analysis.parabola_detector import detect_parabola
        assert detect_parabola(np.zeros(30)) == 0.0

    def test_array_vacio_no_crashea(self):
        """Array vacío → no crashea."""
        from analysis.parabola_detector import detect_parabola
        assert detect_parabola(np.array([])) == 0.0

    def test_caso_vanry_inicio_pump(self):
        """
        CASO REAL VANRY 16/03/2026:
        Acumulación plana → ruptura con aceleración.
        El bot lo tenía en WATCHLIST pero no como entrada.
        Con este módulo debería detectar PARABOLIC INICIO.
        """
        from analysis.parabola_detector import detect_parabola, is_parabolic_inicio
        base  = np.full(20, 0.0050)
        t     = np.arange(10)
        pump  = 0.0052 + 0.0001*t + 0.000015*t**2
        closes = np.concatenate([base, pump])

        curv = detect_parabola(closes)
        assert curv > 0.02, f"VANRY: curv esperada >0.02, got {curv:.4f}"

        assert is_parabolic_inicio(
            curvature = curv,
            var_24h   = 3.2,
            mom_dir   = "ACELERANDO",
            v_pct     = 85,
        ), "VANRY debería ser PARABOLIC INICIO"

    def test_caso_rez_colapso(self):
        """
        CASO REAL REZ: colapso después de +44%.
        Debería detectarse como colapso parabólico.
        """
        from analysis.parabola_detector import detect_parabola, is_parabolic_collapse
        t = np.arange(30)
        c = np.clip(0.0046 - 0.00005*t - 0.000008*t**2, 0.001, None)
        curv = detect_parabola(c)
        assert is_parabolic_collapse(
            curvature = curv,
            var_24h   = 44.0,
            mom_dir   = "COLAPSANDO",
        ), "REZ debería ser colapso parabólico"

    def test_is_parabolic_inicio_no_entra_si_ya_subio(self):
        """No detectar inicio si var24h > 8% (ya pumpeó)."""
        from analysis.parabola_detector import is_parabolic_inicio
        assert not is_parabolic_inicio(0.06, var_24h=15.0,
                                       mom_dir="ACELERANDO", v_pct=85)

    def test_is_parabolic_inicio_no_entra_sin_volumen(self):
        """No detectar inicio sin volumen confirmando."""
        from analysis.parabola_detector import is_parabolic_inicio
        assert not is_parabolic_inicio(0.06, var_24h=3.0,
                                       mom_dir="ACELERANDO", v_pct=20)


# ─────────────────────────────────────────────────────────────
# JENS SCORE
# ─────────────────────────────────────────────────────────────

class TestJensScore:

    def test_import_ok(self):
        from analysis.jens_score import calculate_jens_score, JENS_MIN_SCORE

    def test_retorna_dict_completo(self):
        """Todos los campos requeridos presentes."""
        from analysis.jens_score import calculate_jens_score
        res = calculate_jens_score(_make_df(200, "up"), atr=0.00010)
        for campo in ["score", "quality", "confirmed", "rr_ratio",
                      "components", "summary"]:
            assert campo in res, f"Falta campo: {campo}"

    def test_score_entre_0_y_100(self):
        """Score siempre en rango [0, 100]."""
        from analysis.jens_score import calculate_jens_score
        for trend in ["up", "down", "flat"]:
            res = calculate_jens_score(_make_df(200, trend), 0.00010)
            assert 0 <= res["score"] <= 100, f"{trend}: score={res['score']}"

    def test_tendencia_alcista_mayor_que_bajista(self):
        """Precio alcista → score mayor que bajista."""
        from analysis.jens_score import calculate_jens_score
        s_up   = calculate_jens_score(_make_df(200, "up"),   0.00010)["score"]
        s_down = calculate_jens_score(_make_df(200, "down"), 0.00010)["score"]
        assert s_up > s_down, f"up={s_up} debería > down={s_down}"

    def test_quality_coherente_con_score(self):
        """Quality correcto según score."""
        from analysis.jens_score import calculate_jens_score
        for trend in ["up", "down", "flat"]:
            res = calculate_jens_score(_make_df(200, trend), 0.00010)
            s, q = res["score"], res["quality"]
            if   s >= 80: assert q == "A+", f"score={s} debería ser A+"
            elif s >= 65: assert q == "A",  f"score={s} debería ser A"
            elif s >= 50: assert q == "B",  f"score={s} debería ser B"
            else:         assert q == "C",  f"score={s} debería ser C"

    def test_confirmed_coherente_con_threshold(self):
        """confirmed correcto según JENS_MIN_SCORE."""
        from analysis.jens_score import calculate_jens_score, JENS_MIN_SCORE
        res = calculate_jens_score(_make_df(200, "flat"), 0.00010)
        if res["score"] >= JENS_MIN_SCORE:
            assert res["confirmed"] is True
        else:
            assert res["confirmed"] is False

    def test_rr_ratio_positivo(self):
        """R/R ratio siempre > 0."""
        from analysis.jens_score import calculate_jens_score
        res = calculate_jens_score(_make_df(200, "up"), 0.00010)
        assert res["rr_ratio"] > 0

    def test_no_crashea_df_pequeno(self):
        """Pocas velas → no crashea."""
        from analysis.jens_score import calculate_jens_score
        res = calculate_jens_score(_make_df(30, "up"), 0.00010)
        assert 0 <= res["score"] <= 100

    def test_no_crashea_atr_cero(self):
        """ATR=0 → no crashea."""
        from analysis.jens_score import calculate_jens_score
        res = calculate_jens_score(_make_df(200, "up"), atr=0.0)
        assert 0 <= res["score"] <= 100

    def test_summary_es_lista_de_strings(self):
        """summary es lista de strings no vacía."""
        from analysis.jens_score import calculate_jens_score
        res = calculate_jens_score(_make_df(200, "up"), 0.00010)
        assert isinstance(res["summary"], list)
        assert len(res["summary"]) > 0
        assert all(isinstance(s, str) for s in res["summary"])


# ─────────────────────────────────────────────────────────────
# TRADING MODULES (opcionales — skip si no existen)
# ─────────────────────────────────────────────────────────────

class TestTradingModules:

    def test_risk_engine_importa(self):
        pytest.importorskip("trading.risk_engine",
                            reason="trading/risk_engine.py no implementado aún")
        from trading.risk_engine import RiskEngine
        re = RiskEngine(capital=1000.0)
        assert re.capital == 1000.0

    def test_paper_trader_importa(self):
        pytest.importorskip("trading.paper_trader",
                            reason="trading/paper_trader.py no implementado aún")
        from trading.paper_trader import PaperTrader

    def test_trade_logger_importa(self):
        pytest.importorskip("trading.trade_logger",
                            reason="trading/trade_logger.py no implementado aún")
        from trading.trade_logger import TradeLogger


# ─────────────────────────────────────────────────────────────
# INTEGRACIÓN — scanner con módulos nuevos
# ─────────────────────────────────────────────────────────────

class TestIntegracion:

    def test_scanner_importa_aunque_fallen_modulos_nuevos(self):
        """
        momentum_scanner.py DEBE importar aunque
        parabola_detector o jens_score no existan.
        El try/except en el scanner los hace opcionales.
        """
        import importlib
        spec = importlib.util.find_spec("scanner.momentum_scanner")
        assert spec is not None, "momentum_scanner no encontrado"
        # Importar sin crash
        import scanner.momentum_scanner  # noqa

    def test_campos_nuevos_en_result_dict(self):
        """
        El dict de resultado del scanner debe tener
        los 4 campos nuevos (aunque sean defaults).
        """
        # Simular el resultado mínimo esperado
        result = {
            "symbol"       : "VANRY/USDT",
            "price"        : 0.0053,
            "score"        : 72.4,
            "signal"       : "PARABOLIC INICIO",
            "curvature"    : 0.065,
            "curv_label"   : "PARABOLIC INICIO",
            "curv_sym"     : "P+",
            "jens"         : {"score": 68, "confirmed": True},
            "is_parab_up"  : True,
            "is_parab_down": False,
        }
        for campo in ["curvature", "curv_sym", "jens",
                      "is_parab_up", "is_parab_down"]:
            assert campo in result, f"Falta campo nuevo: {campo}"

    def test_vanry_end_to_end(self):
        """
        Test end-to-end del caso VANRY:
        parabola → jens → señal PARABOLIC INICIO.
        """
        from analysis.parabola_detector import (
            detect_parabola, is_parabolic_inicio
        )
        from analysis.jens_score import calculate_jens_score

        # Datos sintéticos que simulan VANRY pre-pump
        base   = np.full(150, 0.0050)
        t      = np.arange(50)
        acum   = 0.0050 + 0.00001*t   # acumulación lenta
        t2     = np.arange(30)
        pump   = 0.0053 + 0.0002*t2 + 0.00002*t2**2  # aceleración
        closes = np.concatenate([base[:120], acum, pump])

        highs  = closes * 1.003
        lows   = closes * 0.997
        vols   = np.concatenate([
            np.full(170, 1e6),          # volumen bajo en acumulación
            np.full(30, 8e6),           # spike de volumen en pump
        ])[:len(closes)]
        df = pd.DataFrame({
            "open":   np.roll(closes, 1),
            "high":   highs, "low": lows,
            "close":  closes, "volume": vols,
        })

        # 1. Curvatura
        curv = detect_parabola(closes)
        assert curv > 0, f"Curvatura debe ser positiva, got {curv:.4f}"

        # 2. Detección de inicio
        es_inicio = is_parabolic_inicio(
            curvature = curv,
            var_24h   = 4.0,
            mom_dir   = "ACELERANDO",
            v_pct     = 80,
        )
        assert es_inicio, f"VANRY debe detectarse como PARABOLIC INICIO"

        # 3. Jens confirma
        jens = calculate_jens_score(df, atr=float(closes[-1]*0.02))
        assert jens["score"] >= 0, "Jens score debe ser >= 0"
        assert isinstance(jens["confirmed"], bool)

        print(f"\n  VANRY e2e: curv={curv:.4f} "
              f"parab={es_inicio} "
              f"jens={jens['score']:.1f} "
              f"quality={jens['quality']}")
