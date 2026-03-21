"""
test_auditoria_v3.py — Post integracion MacroFilter + IA
=========================================================
Cubre cambios nuevos de la sesion:
  - MacroFilter integrado en cadena completa (risk_engine + live_mode)
  - df_1d pasado desde live_mode via _fetch_df_1d
  - MOM_REVERSAL con max_price_seen/min_price_seen
  - Trailing stop dinamico
  - Blacklist correcta (STABLE/USELESS libres)
  - PnL simetrico LONG/SHORT
  - Integridad del sistema completo

NOTA SOBRE _check_trade:
  Retorna Optional[Trade] (Trade cerrado o None).
  Para verificar razon: result.exit_reason if result else None.

NOTA SOBRE _calc_pnl:
  Es metodo estatico: PaperTrader._calc_pnl(direction, entry, exit_p, qty)
"""

import sys
import os
import math
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import numpy  as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────

def make_trade(
    direction       = "LONG",
    entry           = 1.0,
    mom_dir         = "ACELERANDO",
    max_price_seen  = None,
    min_price_seen  = None,
    trailing_active = False,
    trailing_stop   = 0.0,
    tp1_hit         = False,
    tp2_hit         = False,
):
    """
    Construye un Trade dataclass real con campos completos.
    TP/SL calculados como multiplos del entry.
    """
    from trading.paper_trader import Trade

    sl  = entry * 0.975 if direction == "LONG" else entry * 1.025
    tp1 = entry * 1.025 if direction == "LONG" else entry * 0.975
    tp2 = entry * 1.045 if direction == "LONG" else entry * 0.955
    tp3 = entry * 1.08  if direction == "LONG" else entry * 0.92

    return Trade(
        symbol          = "TEST/USDT:USDT",
        direction       = direction,
        signal_type     = "LONG_PUMP" if direction == "LONG" else "SHORT_REVERSAL",
        entry_price     = entry,
        current_price   = entry,
        sl              = sl,
        tp1             = tp1,
        tp2             = tp2,
        tp3             = tp3,
        trailing_stop   = trailing_stop,
        trailing_active = trailing_active,
        position_size   = 100.0,
        qty             = 100.0,
        qty_remaining   = 100.0,
        risk_usdt       = 2.0,
        mom_dir         = mom_dir,
        max_price_seen  = max_price_seen if max_price_seen is not None else entry,
        min_price_seen  = min_price_seen if min_price_seen is not None else 999_999.0,
        tp1_hit         = tp1_hit,
        tp2_hit         = tp2_hit,
    )


def make_pt():
    from trading.paper_trader import PaperTrader
    from trading.risk_engine  import RiskEngine
    return PaperTrader(risk_engine=RiskEngine(capital=1000.0))


def make_df_1d(n=30, trend="neutral", seed=42):
    """Genera un DataFrame diario simulado."""
    rng = np.random.RandomState(seed)
    bias = {"bearish": -0.005, "bullish": 0.005}.get(trend, 0.0)
    returns = rng.randn(n) * 0.02 + bias
    closes  = np.cumprod(1 + returns) * 100.0
    return pd.DataFrame({
        "open"  : closes * 0.99,
        "high"  : closes * 1.02,
        "low"   : closes * 0.98,
        "close" : closes,
        "volume": np.abs(rng.randn(n) * 1000 + 5000),
    })


def make_row(**overrides):
    row = {
        "symbol"      : "TEST/USDT:USDT",
        "signal"      : "HIGH PROB PUMP",
        "score"       : 65.0,
        "jens_score"  : 55.0,
        "fuerza_v"    : 0.0,
        "mom_dir"     : "ACELERANDO",
        "var_24h"     : 3.0,
        "buy_ratio"   : 0.62,
        "streak"      : 2,
        "vol_24h"     : 5_000_000,
        "price"       : 0.05,
        "atr_last"    : 0.002,
        "atr_mean"    : 0.0015,
        "vol_decaying": False,
        "is_parab_up" : True,
        "is_parab_down": False,
    }
    row.update(overrides)
    return row


def exit_reason(result) -> "str | None":
    """Extrae exit_reason de un Optional[Trade]."""
    return result.exit_reason if result is not None else None


# ══════════════════════════════════════════════════════
# GRUPO 1 — MacroFilter cadena completa
# ══════════════════════════════════════════════════════

class TestMacroFilterCadena:

    def setup_method(self):
        from trading.macro_filter import MacroFilter
        self.mf = MacroFilter()
        self.mf.load()

    def test_modelo_1d_cargado(self):
        assert self.mf.loaded, "MacroFilter debe tener modelo 1d cargado"

    def test_short_precision_suficiente(self):
        prec = self.mf.metrics.get("precision_short", 0)
        assert prec >= 0.60, f"SHORT precision {prec:.1%} < 60%"

    def test_no_bloquea_sin_datos(self):
        ok, reason = self.mf.check(None, "LONG")
        assert ok, "Sin datos nunca debe bloquear"

    def test_retorna_tipos_correctos(self):
        df = make_df_1d()
        ok, reason = self.mf.check(df, "LONG")
        assert isinstance(ok, bool)
        assert isinstance(reason, str)

    def test_predict_retorna_valido(self):
        df = make_df_1d()
        direction, conf = self.mf.predict_1d(df)
        assert direction in ("LONG", "SHORT", "NEUTRAL")
        assert 0.0 <= conf <= 1.0

    def test_predict_none_retorna_neutral(self):
        direction, conf = self.mf.predict_1d(None)
        assert direction == "NEUTRAL"
        assert conf == 0.0

    def test_no_bloquea_si_no_cargado(self):
        """Sin modelo siempre deja pasar."""
        from trading.macro_filter import MacroFilter
        mf = MacroFilter()  # sin .load()
        ok, reason = mf.check(make_df_1d(), "LONG")
        assert ok
        assert "desactivado" in reason

    def test_macro_reason_en_evaluate_entry(self):
        """evaluate_entry aprobado debe incluir macro_reason."""
        from trading.risk_engine import RiskEngine
        re = RiskEngine(capital=1000.0)
        r  = re.evaluate_entry(make_row(), {"score": 55.0}, df=None)
        if r["approved"]:
            assert "macro_reason" in r

    def test_df_corto_no_bloquea(self):
        df_corto = make_df_1d(n=5)
        ok, _ = self.mf.check(df_corto, "LONG")
        assert ok, "df con < 20 velas no debe bloquear"

    def test_load_es_idempotente(self):
        from trading.macro_filter import MacroFilter
        mf = MacroFilter()
        mf.load()
        mf.load()  # segunda llamada no debe crashear


# ══════════════════════════════════════════════════════
# GRUPO 2 — MOM_REVERSAL con max/min price seen
# ══════════════════════════════════════════════════════

class TestMomReversalCompleto:

    def setup_method(self):
        self.pt = make_pt()

    def test_sl_prioridad_sobre_mom_reversal(self):
        """SL se verifica antes que MOM_REVERSAL."""
        # entry=1.0, sl=0.975, price 0.970 < sl
        t = make_trade("LONG", 1.0, "BAJANDO", max_price_seen=1.020)
        assert exit_reason(self.pt._check_trade(t, 0.970)) == "SL"

    def test_tp3_prioridad_sobre_mom_reversal(self):
        """TP3 se verifica antes que MOM_REVERSAL."""
        # tp1_hit=True tp2_hit=True => tp3 activo
        t = make_trade("LONG", 1.0, "BAJANDO", max_price_seen=1.20,
                       tp1_hit=True, tp2_hit=True)
        # tp3 = 1.08, precio = 1.09
        assert exit_reason(self.pt._check_trade(t, 1.09)) == "TP3"

    def test_mom_reversal_requiere_ganancia_minima(self):
        """Con ganancia < 0.8% no debe salir por momentum."""
        t = make_trade("LONG", 1.0, "BAJANDO", max_price_seen=1.005)
        # ganancia_actual = 0.2% < 0.8% → no MOM_REVERSAL
        assert exit_reason(self.pt._check_trade(t, 1.002)) != "MOM_REVERSAL"

    def test_long_mom_reversal_condiciones_ok(self):
        """LONG: +1.4% actual, +2% visto, retroceso 0.6%, mom BAJANDO."""
        # entry=1.0, max_price_seen=1.020, price=1.014
        # ganancia_actual = 1.4% >= 0.8% ✓
        # retroceso = (1.020-1.014)/1.020 = 0.59% >= 0.5% ✓
        t = make_trade("LONG", 1.0, "BAJANDO", max_price_seen=1.020)
        assert exit_reason(self.pt._check_trade(t, 1.014)) == "MOM_REVERSAL"

    def test_short_mom_reversal_condiciones_ok(self):
        """SHORT: +1.4% actual, +2% visto, rebote 0.6%, mom ACELERANDO."""
        # entry=1.0, min_price_seen=0.980, price=0.986
        # ganancia_actual = 1.4% >= 0.8% ✓
        # retroceso = (0.986-0.980)/0.980 = 0.61% >= 0.5% ✓
        t = make_trade("SHORT", 1.0, "ACELERANDO", min_price_seen=0.980)
        assert exit_reason(self.pt._check_trade(t, 0.986)) == "MOM_REVERSAL"

    def test_mom_reversal_no_sin_retroceso(self):
        """Sin retroceso del maximo no debe salir."""
        # max_price_seen=price → retroceso=0 → no MOM_REVERSAL
        t = make_trade("LONG", 1.0, "BAJANDO", max_price_seen=1.010)
        # precio == max_price_seen → sin retroceso
        assert exit_reason(self.pt._check_trade(t, 1.010)) != "MOM_REVERSAL"

    def test_colapsando_umbral_menor(self):
        """COLAPSANDO activa MOM_REVERSAL con 0.5% de ganancia (umbral menor)."""
        # entry=1.0, price=1.007 → ganancia=0.7% >= 0.5%
        # mom_dir=COLAPSANDO → condicion alternativa
        t = make_trade("LONG", 1.0, "COLAPSANDO", max_price_seen=1.010)
        assert exit_reason(self.pt._check_trade(t, 1.007)) == "MOM_REVERSAL"


# ══════════════════════════════════════════════════════
# GRUPO 3 — Trailing stop
# ══════════════════════════════════════════════════════

class TestTrailingStop:

    def setup_method(self):
        self.pt = make_pt()

    def test_trailing_activo_cierra_long(self):
        """LONG: precio cae bajo trailing_stop activo → TRAILING."""
        # trailing_stop=1.02, price=1.018 < trailing → cierra
        t = make_trade("LONG", 1.0, trailing_active=True, trailing_stop=1.02)
        assert exit_reason(self.pt._check_trade(t, 1.018)) == "TRAILING"

    def test_trailing_activo_cierra_short(self):
        """SHORT: precio sube sobre trailing_stop activo → TRAILING."""
        # trailing_stop=0.982, price=0.985 > trailing → cierra
        t = make_trade("SHORT", 1.0, trailing_active=True, trailing_stop=0.982)
        assert exit_reason(self.pt._check_trade(t, 0.985)) == "TRAILING"

    def test_trailing_inactivo_no_cierra(self):
        """Trailing inactivo no dispara cierre aunque el precio caiga."""
        t = make_trade("LONG", 1.0, trailing_active=False, trailing_stop=1.02)
        assert exit_reason(self.pt._check_trade(t, 1.018)) != "TRAILING"

    def test_sl_prioridad_sobre_trailing(self):
        """SL gana sobre trailing cuando ambos se activan."""
        # sl=0.975, price=0.970 < sl → SL antes que trailing
        t = make_trade("LONG", 1.0, trailing_active=True, trailing_stop=0.97)
        assert exit_reason(self.pt._check_trade(t, 0.970)) == "SL"

    def test_trailing_no_cierra_long_sobre_stop(self):
        """LONG con precio por encima del trailing → no cierra."""
        t = make_trade("LONG", 1.0, trailing_active=True, trailing_stop=1.02)
        # precio 1.03 > trailing_stop 1.02 → no cierra
        result = self.pt._check_trade(t, 1.03)
        assert exit_reason(result) != "TRAILING"


# ══════════════════════════════════════════════════════
# GRUPO 4 — Blacklist
# ══════════════════════════════════════════════════════

class TestBlacklistCorrecta:

    def test_stable_no_bloqueado(self):
        from trading.risk_engine import TOKEN_BLACKLIST
        assert "STABLE" not in TOKEN_BLACKLIST

    def test_useless_no_bloqueado(self):
        from trading.risk_engine import TOKEN_BLACKLIST
        assert "USELESS" not in TOKEN_BLACKLIST

    def test_stablecoins_bloqueados(self):
        from trading.risk_engine import TOKEN_BLACKLIST
        for token in ("USDC", "BUSD", "TUSD", "DAI", "FDUSD"):
            assert token in TOKEN_BLACKLIST, f"{token} debe estar en blacklist"

    def test_usdc_rechazado_por_evaluate(self):
        from trading.risk_engine import RiskEngine
        re  = RiskEngine(capital=1000.0)
        row = make_row(symbol="USDC/USDT:USDT", price=1.0, atr_last=0.001)
        r   = re.evaluate_entry(row, {"score": 55.0}, df=None)
        assert not r["approved"]
        assert "blacklist" in r["reason"].lower()

    def test_dai_rechazado_por_evaluate(self):
        from trading.risk_engine import RiskEngine
        re  = RiskEngine(capital=1000.0)
        row = make_row(symbol="DAI/USDT:USDT", price=1.0, atr_last=0.001)
        r   = re.evaluate_entry(row, {"score": 55.0}, df=None)
        assert not r["approved"]


# ══════════════════════════════════════════════════════
# GRUPO 5 — PnL simetrico LONG/SHORT
# ══════════════════════════════════════════════════════

class TestPnLSimetrico:

    def test_long_sube_gana(self):
        from trading.paper_trader import PaperTrader
        assert PaperTrader._calc_pnl("LONG", 1.0, 1.1, 1.0) > 0

    def test_long_baja_pierde(self):
        from trading.paper_trader import PaperTrader
        assert PaperTrader._calc_pnl("LONG", 1.0, 0.9, 1.0) < 0

    def test_short_baja_gana(self):
        from trading.paper_trader import PaperTrader
        assert PaperTrader._calc_pnl("SHORT", 1.0, 0.9, 1.0) > 0

    def test_short_sube_pierde(self):
        from trading.paper_trader import PaperTrader
        assert PaperTrader._calc_pnl("SHORT", 1.0, 1.1, 1.0) < 0

    def test_simetria_long_short(self):
        from trading.paper_trader import PaperTrader
        pnl_l = PaperTrader._calc_pnl("LONG",  1.0, 1.1, 1.0)
        pnl_s = PaperTrader._calc_pnl("SHORT", 1.0, 0.9, 1.0)
        assert abs(pnl_l - pnl_s) < 1e-9, \
            f"LONG+10% ({pnl_l}) != SHORT-10% ({pnl_s})"

    def test_pnl_sin_movimiento_pierde_fees(self):
        """Sin movimiento de precio el trade pierde exactamente las fees (0.10% round trip)."""
        from trading.paper_trader import PaperTrader
        from trading.risk_engine  import ROUND_TRIP_FEE
        pnl_l = PaperTrader._calc_pnl("LONG",  1.0, 1.0, 1.0)
        pnl_s = PaperTrader._calc_pnl("SHORT", 1.0, 1.0, 1.0)
        assert pnl_l < 0, "Sin movimiento LONG debe perder fees"
        assert pnl_s < 0, "Sin movimiento SHORT debe perder fees"
        assert abs(pnl_l - (-ROUND_TRIP_FEE)) < 1e-9

    def test_pnl_no_nan(self):
        from trading.paper_trader import PaperTrader
        pnl = PaperTrader._calc_pnl("LONG", 1.0, 1.05, 100.0)
        assert not math.isnan(pnl)
        assert not math.isinf(pnl)


# ══════════════════════════════════════════════════════
# GRUPO 6 — Integridad del sistema
# ══════════════════════════════════════════════════════

class TestIntegridadSistema:

    def test_trade_tiene_campos_requeridos(self):
        import dataclasses
        from trading.paper_trader import Trade
        campos = {f.name for f in dataclasses.fields(Trade)}
        for campo in (
            "symbol", "direction", "entry_price", "sl",
            "tp1", "tp2", "tp3", "mom_dir",
            "max_price_seen", "min_price_seen",
            "trailing_active", "trailing_stop",
        ):
            assert campo in campos, f"Trade falta campo: {campo}"

    def test_update_all_acepta_parametros(self):
        import inspect
        pt  = make_pt()
        sig = str(inspect.signature(pt.update_all))
        assert "exchange"  in sig
        assert "live_data" in sig

    def test_update_all_sin_posiciones(self):
        assert make_pt().update_all({}, live_data={}, exchange=None) == []

    def test_circuit_breaker_actua_en_3_perdidas(self):
        from trading.risk_engine import RiskEngine, CONSECUTIVE_LOSS_LIMIT
        re = RiskEngine(capital=1000.0)
        for _ in range(CONSECUTIVE_LOSS_LIMIT):
            re.update_after_close(pnl_usdt=-50.0, won=False)
        r = re.evaluate_entry(make_row(), {"score": 55.0}, df=None)
        assert not r["approved"]
        assert "pausa" in r["reason"].lower() or "pausado" in r["reason"].lower()

    def test_sistema_sobrevive_muchas_perdidas(self):
        """El sistema no debe crashear con muchas pérdidas consecutivas."""
        from trading.risk_engine import RiskEngine
        re = RiskEngine(capital=100.0)
        for _ in range(20):
            re.update_after_close(pnl_usdt=-200.0, won=False)
        # No debe lanzar excepcion — puede estar en negativo pero funcional
        status = re.get_status()
        assert isinstance(status, dict)

    def test_evaluate_entry_nunca_nan(self):
        from trading.risk_engine import RiskEngine
        re = RiskEngine(capital=1000.0)
        r  = re.evaluate_entry(make_row(), {"score": 55.0}, df=None)
        for k, v in r.items():
            if isinstance(v, float):
                assert not math.isnan(v),  f"Campo '{k}' es NaN"
                assert not math.isinf(v),  f"Campo '{k}' es Inf"

    def test_tp1_tp2_tp3_orden_long(self):
        """Para LONG: tp1 < tp2 < tp3."""
        from trading.risk_engine import RiskEngine
        re  = RiskEngine(capital=1000.0)
        row = make_row(price=0.05, atr_last=0.002)
        r   = re.evaluate_entry(row, {"score": 55.0}, df=None)
        if r["approved"]:
            assert r["tp1"] < r["tp2"] < r["tp3"]

    def test_rr_ratio_minimo(self):
        """RR aprobado debe ser >= 1.5."""
        from trading.risk_engine import RiskEngine, MIN_RR_RATIO
        re  = RiskEngine(capital=1000.0)
        row = make_row(price=0.05, atr_last=0.001)
        r   = re.evaluate_entry(row, {"score": 55.0}, df=None)
        if r["approved"]:
            assert r["rr_ratio"] >= MIN_RR_RATIO


# ══════════════════════════════════════════════════════
# GRUPO 7 — live_mode helper df_1d
# ══════════════════════════════════════════════════════

class TestLiveModeHelper:

    def test_fetch_df_1d_existe(self):
        from scanner.live_mode import _fetch_df_1d
        assert callable(_fetch_df_1d)

    def test_cache_constantes_correctas(self):
        from scanner.live_mode import _DF1D_TTL, _DF1D_CACHE
        assert _DF1D_TTL == 1800, f"TTL debe ser 1800s, got {_DF1D_TTL}"
        assert isinstance(_DF1D_CACHE, dict)

    def test_fetch_df_1d_retorna_none_en_fallo(self):
        """Con exchange fake (sin API) debe retornar None, no crashear."""
        from scanner.live_mode import _fetch_df_1d

        class FakeExchange:
            def fetch_ohlcv(self, *a, **k):
                raise RuntimeError("sin conexion")

        result = _fetch_df_1d(FakeExchange(), "BTC/USDT:USDT")
        assert result is None

    def test_cache_almacena_resultado(self):
        """Si la descarga funciona, el resultado queda en caché."""
        from scanner.live_mode import _fetch_df_1d, _DF1D_CACHE

        raw = [[i * 86400000, 1.0, 1.1, 0.9, 1.0, 1000.0] for i in range(25)]

        class FakeExchange:
            def fetch_ohlcv(self, *a, **k):
                return raw

        sym = "CACHETESTXXX/USDT:USDT"
        _DF1D_CACHE.pop(sym, None)   # limpiar antes

        df = _fetch_df_1d(FakeExchange(), sym)
        assert df is not None
        assert sym in _DF1D_CACHE
        assert len(df) == 25


# ══════════════════════════════════════════════════════
# RUNNER
# ══════════════════════════════════════════════════════

if __name__ == "__main__":
    import subprocess
    result = subprocess.run(
        ["pytest", __file__, "-v", "--tb=short"],
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    sys.exit(result.returncode)
