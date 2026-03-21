"""
test_auditoria_completa.py — Auditoría completa post-cambios
============================================================
Cubre todos los cambios realizados:
  - MAX_OPEN_TRADES = 20 (Markowitz eliminado)
  - MIN_RR_RATIO = 1.5, sin bypass Jenkins
  - _determine_direction() LONG/SHORT
  - TP1 < TP2 < TP3 orden correcto (incluye guard)
  - JENKINS_DIRECT_TP1/TP2/TP3 en orden correcto
  - Circuit breakers (max trades, pérdidas consecutivas)
  - PnL LONG y SHORT correcto
  - Perfiles de tokens (_get_profile_params)
  - Backtest 15m coherente (BF_MAX_HOLD_CANDLES)
  - ACCUMULATION / LATE ENTRY → LONG
  - update_all acepta exchange

Ejecutar: pytest tests/test_auditoria_completa.py -v
"""

import sys
import os
import math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import numpy  as np
import pandas as pd


# ══════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════

def make_row(
    symbol    = "TEST/USDT:USDT",
    signal    = "HIGH PROB PUMP",
    score     = 65.0,
    jens      = 55.0,
    fuerza_v  = 0.0,
    mom_dir   = "ACELERANDO",
    var24h    = 3.0,
    bs        = 0.62,
    streak    = 2,
    vol       = 5_000_000,
    price     = 1.0,       # 1 USDT con atr=0.01 → atr_pct=1% → NORMAL → RR=2.5/1.5=1.67x OK
    atr_last  = 0.01,
    atr_mean  = 0.008,
    vol_decay = False,
    parab_down= False,
) -> dict:
    return {
        "symbol"       : symbol,
        "signal"       : signal,
        "score"        : score,
        "jens_score"   : jens,
        "fuerza_v"     : fuerza_v,
        "mom_dir"      : mom_dir,
        "var_24h"      : var24h,
        "buy_ratio"    : bs,
        "streak"       : streak,
        "vol_24h"      : vol,
        "price"        : price,
        "atr_last"     : atr_last,
        "atr_mean"     : atr_mean,
        "vol_decaying" : vol_decay,
        "is_parab_up"  : not parab_down,
        "is_parab_down": parab_down,
        "parab_label"  : "PARAB_DOWN" if parab_down else "NEUTRAL",
    }


def make_re():
    from trading.risk_engine import RiskEngine
    return RiskEngine(capital=1000.0)


def approve(re, row):
    """Llama evaluate_entry y devuelve el resultado."""
    return re.evaluate_entry(row, {"score": row["jens_score"]}, df=None)


# ══════════════════════════════════════════════════════════════
# GRUPO 1 — Parámetros del sistema
# ══════════════════════════════════════════════════════════════

class TestParametrosSistema:
    """Valores críticos tras todos los cambios."""

    def test_max_open_trades_es_20(self):
        from trading.risk_engine import MAX_OPEN_TRADES
        assert MAX_OPEN_TRADES == 20, \
            f"MAX_OPEN_TRADES debe ser 20, es {MAX_OPEN_TRADES}"

    def test_min_rr_es_1_5(self):
        from trading.risk_engine import MIN_RR_RATIO
        assert MIN_RR_RATIO == 1.5, \
            f"MIN_RR_RATIO debe ser 1.5, es {MIN_RR_RATIO}"

    def test_min_jens_es_40(self):
        from trading.risk_engine import MIN_JENS_SCORE
        assert MIN_JENS_SCORE == 40, \
            f"MIN_JENS_SCORE debe ser 40, es {MIN_JENS_SCORE}"

    def test_tp_genericos_en_orden(self):
        from trading.risk_engine import TP1_ATR_MULT, TP2_ATR_MULT, TP3_ATR_MULT
        assert TP1_ATR_MULT < TP2_ATR_MULT, \
            f"TP1({TP1_ATR_MULT}) debe ser < TP2({TP2_ATR_MULT})"
        assert TP2_ATR_MULT < TP3_ATR_MULT, \
            f"TP2({TP2_ATR_MULT}) debe ser < TP3({TP3_ATR_MULT})"

    def test_jenkins_tp_en_orden(self):
        from trading.risk_engine import (
            JENKINS_DIRECT_TP1_MULT,
            JENKINS_DIRECT_TP2_MULT,
            JENKINS_DIRECT_TP3_MULT,
        )
        assert JENKINS_DIRECT_TP1_MULT < JENKINS_DIRECT_TP2_MULT, \
            f"Jenkins TP1({JENKINS_DIRECT_TP1_MULT}) debe ser < TP2({JENKINS_DIRECT_TP2_MULT})"
        assert JENKINS_DIRECT_TP2_MULT < JENKINS_DIRECT_TP3_MULT, \
            f"Jenkins TP2({JENKINS_DIRECT_TP2_MULT}) debe ser < TP3({JENKINS_DIRECT_TP3_MULT})"

    def test_min_volume_24h(self):
        from trading.risk_engine import MIN_VOLUME_24H
        assert MIN_VOLUME_24H == 2_000_000, \
            f"MIN_VOLUME_24H debe ser 2M, es {MIN_VOLUME_24H:,}"

    def test_jenkins_direct_fuerza(self):
        from trading.risk_engine import JENKINS_DIRECT_ENTRY_FUERZA
        assert JENKINS_DIRECT_ENTRY_FUERZA == 2.5

    def test_no_corr_categories_en_codigo(self):
        """CORR_CATEGORIES / Markowitz eliminado de risk_engine."""
        files = ["trading/risk_engine.py", "trading/paper_trader.py"]
        for f in files:
            if not os.path.exists(f):
                continue
            with open(f, encoding="utf-8") as fp:
                code = fp.read()
            assert "CORR_CATEGORIES" not in code, \
                f"CORR_CATEGORIES sigue en {f} — Markowitz no fue eliminado"
            assert "open_categories" not in code, \
                f"open_categories sigue en {f} — Markowitz no fue eliminado"

    def test_update_all_acepta_exchange(self):
        """BUG 2 fix: update_all debe tener parámetro exchange."""
        import inspect
        from trading.paper_trader import PaperTrader
        sig = inspect.signature(PaperTrader.update_all)
        assert "exchange" in sig.parameters, \
            "update_all no tiene parámetro exchange — BUG 2 no corregido"


# ══════════════════════════════════════════════════════════════
# GRUPO 2 — _determine_direction()
# ══════════════════════════════════════════════════════════════

class TestDireccion:
    """Única fuente de verdad para LONG/SHORT."""

    def setup_method(self):
        self.re = make_re()

    def _dir(self, **kw):
        return self.re._determine_direction(make_row(**kw))

    # LONG explícito
    def test_high_prob_pump_es_long(self):
        assert self._dir(signal="HIGH PROB PUMP") == "LONG"

    def test_momentum_build_es_long(self):
        assert self._dir(signal="MOMENTUM BUILD") == "LONG"

    def test_parabolic_inicio_es_long(self):
        assert self._dir(signal="PARABOLIC INICIO") == "LONG"

    def test_short_squeeze_es_long(self):
        assert self._dir(signal="SHORT SQUEEZE") == "LONG"

    def test_jenkins_direct_signal_es_long(self):
        assert self._dir(signal="JENKINS_DIRECT confirmed") == "LONG"

    def test_accumulation_es_long(self):
        """BUG 5 fix: ACCUMULATION debe ser LONG."""
        assert self._dir(signal="ACCUMULATION setup") == "LONG", \
            "ACCUMULATION no reconocido como LONG — BUG 5 no corregido"

    def test_late_entry_es_long(self):
        """BUG 5 fix: LATE ENTRY debe ser LONG."""
        assert self._dir(signal="LATE ENTRY ⚡ momentum") == "LONG", \
            "LATE ENTRY no reconocido como LONG — BUG 5 no corregido"

    # SHORT explícito
    def test_reversal_es_short(self):
        assert self._dir(signal="REVERSAL") == "SHORT"

    def test_exhausted_es_short(self):
        assert self._dir(signal="EXHAUSTED ❌") == "SHORT"

    def test_reversi_es_short(self):
        assert self._dir(signal="REVERSI confirmed") == "SHORT"

    def test_parab_down_label_es_short(self):
        assert self._dir(parab_down=True) == "SHORT"

    def test_agotamiento_sin_señal_es_short(self):
        """var24h>12 + BS<40% + vol_decay + COLAPSANDO → SHORT."""
        d = self._dir(
            signal="NORMAL", mom_dir="COLAPSANDO",
            var24h=15.0, bs=0.35, vol_decay=True, fuerza_v=0.5
        )
        assert d == "SHORT", \
            f"Condiciones de agotamiento deben dar SHORT, got {d}"

    def test_agotamiento_incompleto_no_es_short(self):
        """Faltan condiciones: no debe dar SHORT."""
        d = self._dir(
            signal="NORMAL", mom_dir="COLAPSANDO",
            var24h=15.0, bs=0.60,  # bs > 0.40 → no cumple
            vol_decay=True, fuerza_v=0.5
        )
        assert d != "SHORT"

    # Jenkins Direct por métricas
    def test_jenkins_direct_por_metricas(self):
        """fuerza_v >= 2.5 sin vol_decay → LONG."""
        d = self._dir(
            signal="NORMAL", fuerza_v=5.0,
            mom_dir="ACELERANDO", vol_decay=False
        )
        assert d == "LONG", \
            f"Jenkins Direct debe ser LONG, got {d}"

    def test_jenkins_direct_con_vol_decay_no_es_long(self):
        """fuerza_v alta pero con vol_decay NO debe activar Jenkins Direct."""
        d = self._dir(
            signal="NORMAL", fuerza_v=5.0,
            mom_dir="ACELERANDO", vol_decay=True
        )
        # Con vol_decay, Jenkins Direct no aplica
        assert d != "LONG" or "JENKINS" in make_row(signal="NORMAL")["signal"], \
            "Jenkins Direct con vol_decay activo no debería dar LONG"

    # Sin operar
    def test_normal_sin_condiciones_es_none(self):
        d = self._dir(signal="NORMAL", fuerza_v=0.5, mom_dir="NEUTRAL", var24h=1.0)
        assert d is None, f"NORMAL sin condiciones debe ser None, got {d}"


# ══════════════════════════════════════════════════════════════
# GRUPO 3 — Niveles SL/TP
# ══════════════════════════════════════════════════════════════

class TestNiveles:
    """SL/TP correctos para LONG y SHORT, orden garantizado."""

    def setup_method(self):
        self.re = make_re()

    def test_long_sl_bajo_precio(self):
        r = approve(self.re, make_row())
        if r["approved"] and r["direction"] == "LONG":
            assert r["sl"] < r["entry"], \
                f"LONG: SL({r['sl']:.4f}) debe ser < entry({r['entry']:.4f})"

    def test_long_tp_sobre_precio(self):
        r = approve(self.re, make_row())
        if r["approved"] and r["direction"] == "LONG":
            for tp in ["tp1", "tp2", "tp3"]:
                assert r[tp] > r["entry"], \
                    f"LONG: {tp}({r[tp]:.4f}) debe ser > entry({r['entry']:.4f})"

    def test_long_orden_tp(self):
        r = approve(self.re, make_row())
        if r["approved"] and r["direction"] == "LONG":
            assert r["tp1"] < r["tp2"], \
                f"LONG: TP1({r['tp1']:.4f}) debe ser < TP2({r['tp2']:.4f})"
            assert r["tp2"] < r["tp3"], \
                f"LONG: TP2({r['tp2']:.4f}) debe ser < TP3({r['tp3']:.4f})"

    def test_short_sl_sobre_precio(self):
        row = make_row(
            signal="REVERSAL", mom_dir="COLAPSANDO",
            var24h=18.0, bs=0.35, vol_decay=True, jens=42.0
        )
        r = approve(self.re, row)
        if r["approved"] and r["direction"] == "SHORT":
            assert r["sl"] > r["entry"], \
                f"SHORT: SL({r['sl']:.4f}) debe ser > entry({r['entry']:.4f})"

    def test_short_tp_bajo_precio(self):
        row = make_row(
            signal="REVERSAL", mom_dir="COLAPSANDO",
            var24h=18.0, bs=0.35, vol_decay=True, jens=42.0
        )
        r = approve(self.re, row)
        if r["approved"] and r["direction"] == "SHORT":
            for tp in ["tp1", "tp2", "tp3"]:
                assert r[tp] < r["entry"], \
                    f"SHORT: {tp}({r[tp]:.4f}) debe ser < entry({r['entry']:.4f})"

    def test_short_orden_tp(self):
        row = make_row(
            signal="REVERSAL", mom_dir="COLAPSANDO",
            var24h=18.0, bs=0.35, vol_decay=True, jens=42.0
        )
        r = approve(self.re, row)
        if r["approved"] and r["direction"] == "SHORT":
            assert r["tp1"] > r["tp2"], \
                f"SHORT: TP1({r['tp1']:.4f}) debe ser > TP2({r['tp2']:.4f})"
            assert r["tp2"] > r["tp3"], \
                f"SHORT: TP2({r['tp2']:.4f}) debe ser > TP3({r['tp3']:.4f})"

    def test_calculate_levels_guard_long(self):
        """Guard: aunque tp2_mult < tp1_mult, el resultado debe ser ordenado."""
        r = self.re._calculate_levels(
            100.0, 1.0, 2.5, "LONG",
            tp1_mult=4.0, tp2_mult=3.5, tp3_mult=6.0  # tp2_mult < tp1_mult intencional
        )
        assert r["tp1"] < r["tp2"], \
            f"Guard LONG falló: tp1={r['tp1']:.4f} >= tp2={r['tp2']:.4f}"
        assert r["tp2"] < r["tp3"], \
            f"Guard LONG falló: tp2={r['tp2']:.4f} >= tp3={r['tp3']:.4f}"

    def test_calculate_levels_guard_short(self):
        """Guard: aunque tp2_mult < tp1_mult, el resultado SHORT debe ser ordenado."""
        r = self.re._calculate_levels(
            100.0, 1.0, 2.5, "SHORT",
            tp1_mult=4.0, tp2_mult=3.5, tp3_mult=6.0
        )
        assert r["tp1"] > r["tp2"], \
            f"Guard SHORT falló: tp1={r['tp1']:.4f} <= tp2={r['tp2']:.4f}"
        assert r["tp2"] > r["tp3"], \
            f"Guard SHORT falló: tp2={r['tp2']:.4f} <= tp3={r['tp3']:.4f}"

    def test_rr_nunca_menor_que_minimo_cuando_aprobado(self):
        from trading.risk_engine import MIN_RR_RATIO
        r = approve(self.re, make_row())
        if r["approved"]:
            assert r["rr_ratio"] >= MIN_RR_RATIO, \
                f"RR({r['rr_ratio']:.2f}) aprobado pero < mínimo({MIN_RR_RATIO})"


# ══════════════════════════════════════════════════════════════
# GRUPO 4 — RR sin bypass Jenkins
# ══════════════════════════════════════════════════════════════

class TestRRSinBypass:
    """RR se aplica universalmente — sin bypass aunque Jenkins sea alto."""

    def setup_method(self):
        self.re = make_re()

    def test_rr_bajo_rechazado_con_jenkins_extremo(self):
        """ATR = 50% del precio → RR imposible incluso con fuerza Jenkins = 99."""
        row = make_row(
            price    = 1.0,
            atr_last = 0.50,   # ATR = 50% → SL dist enorme → RR < 1
            atr_mean = 0.50,
            fuerza_v = 99.0,
            jens     = 90.0,
            vol      = 50_000_000,
        )
        r = self.re.evaluate_entry(row, {"score": 90.0}, df=None)
        if r["approved"]:
            assert r["rr_ratio"] >= 1.5, \
                f"BYPASS ACTIVO: aprobado con RR={r['rr_ratio']:.2f}x y Jenkins=99x"

    def test_rr_bajo_rechazado_con_señal_jenkins_direct(self):
        """Señal JENKINS_DIRECT con ATR enorme debe rechazarse."""
        row = make_row(
            signal   = "JENKINS_DIRECT",
            price    = 1.0,
            atr_last = 0.50,
            atr_mean = 0.50,
            fuerza_v = 5.0,
        )
        r = self.re.evaluate_entry(row, {"score": 55.0}, df=None)
        if r["approved"]:
            assert r["rr_ratio"] >= 1.5, \
                f"BYPASS JENKINS_DIRECT: aprobado con RR={r['rr_ratio']:.2f}x"

    def test_rr_bajo_rechazado_con_var24h_alta(self):
        """var24h alta tampoco bypass el RR check."""
        row = make_row(
            price    = 1.0,
            atr_last = 0.50,
            var24h   = 50.0,
            jens     = 80.0,
        )
        r = self.re.evaluate_entry(row, {"score": 80.0}, df=None)
        if r["approved"]:
            assert r["rr_ratio"] >= 1.5, \
                f"var24h alta bypassea RR: aprobado con RR={r['rr_ratio']:.2f}x"


# ══════════════════════════════════════════════════════════════
# GRUPO 5 — Circuit Breakers
# ══════════════════════════════════════════════════════════════

class TestCircuitBreakers:

    def setup_method(self):
        self.re = make_re()

    def test_max_trades_bloquea_entrada(self):
        """MAX_OPEN_TRADES alcanzado → rechazar."""
        from trading.risk_engine import MAX_OPEN_TRADES
        self.re.n_open_trades = MAX_OPEN_TRADES
        r = approve(self.re, make_row())
        assert not r["approved"], \
            f"Se aprobó con {MAX_OPEN_TRADES} trades abiertos"
        assert "Max trades" in r["reason"]

    def test_max_trades_menos_uno_no_bloquea(self):
        """MAX_OPEN_TRADES - 1 → aún puede operar."""
        from trading.risk_engine import MAX_OPEN_TRADES
        self.re.n_open_trades = MAX_OPEN_TRADES - 1
        r = approve(self.re, make_row())
        # No rechazar por max trades (puede fallar por otro motivo)
        assert "Max trades" not in r.get("reason", ""), \
            "MAX_OPEN_TRADES - 1 no debe bloquear por max trades"

    def test_perdidas_consecutivas_pausan(self):
        """3 pérdidas consecutivas → trading_paused = True."""
        from trading.risk_engine import CONSECUTIVE_LOSS_LIMIT
        for _ in range(CONSECUTIVE_LOSS_LIMIT):
            self.re.update_after_close(pnl_usdt=-50.0, won=False)
        assert self.re.trading_paused, \
            f"Después de {CONSECUTIVE_LOSS_LIMIT} pérdidas debe estar pausado"

    def test_perdidas_consecutivas_rechazan_entrada(self):
        """Tras activar CB por pérdidas, evaluate_entry debe rechazar."""
        from trading.risk_engine import CONSECUTIVE_LOSS_LIMIT
        for _ in range(CONSECUTIVE_LOSS_LIMIT):
            self.re.update_after_close(pnl_usdt=-50.0, won=False)
        r = approve(self.re, make_row())
        assert not r["approved"], \
            "Circuit Breaker activo pero evaluate_entry aprobó"

    def test_ganancia_resetea_consecutivas(self):
        """Una ganancia después de pérdidas resetea consecutive_loss."""
        self.re.update_after_close(pnl_usdt=-50.0, won=False)
        self.re.update_after_close(pnl_usdt=-50.0, won=False)
        self.re.update_after_close(pnl_usdt=+100.0, won=True)
        assert self.re.consecutive_loss == 0, \
            f"Ganancia no reseteó consecutive_loss: {self.re.consecutive_loss}"


# ══════════════════════════════════════════════════════════════
# GRUPO 6 — PnL LONG y SHORT
# ══════════════════════════════════════════════════════════════

class TestPnL:
    """_calc_pnl: LONG gana cuando sube, SHORT gana cuando baja."""

    def _pnl(self, direction, entry, exit_p, qty=100.0):
        from trading.paper_trader import PaperTrader
        return PaperTrader._calc_pnl(direction, entry, exit_p, qty)

    def test_long_precio_sube_es_ganancia(self):
        pnl = self._pnl("LONG", 1.0, 1.2)
        assert pnl > 0, f"LONG subiendo debe ser ganancia, PnL={pnl:.2f}"

    def test_long_precio_baja_es_perdida(self):
        pnl = self._pnl("LONG", 1.0, 0.8)
        assert pnl < 0, f"LONG bajando debe ser pérdida, PnL={pnl:.2f}"

    def test_short_precio_baja_es_ganancia(self):
        pnl = self._pnl("SHORT", 1.0, 0.8)
        assert pnl > 0, f"SHORT bajando debe ser ganancia, PnL={pnl:.2f}"

    def test_short_precio_sube_es_perdida(self):
        pnl = self._pnl("SHORT", 1.0, 1.2)
        assert pnl < 0, f"SHORT subiendo debe ser pérdida, PnL={pnl:.2f}"

    def test_pnl_long_short_simetricos(self):
        """Mismo movimiento de precio → mismo PnL absoluto en LONG y SHORT."""
        pnl_long  = self._pnl("LONG",  1.0, 1.1, qty=100.0)
        pnl_short = self._pnl("SHORT", 1.0, 0.9, qty=100.0)
        assert abs(pnl_long - pnl_short) < 0.01, \
            f"PnL no simétrico: LONG={pnl_long:.4f}, SHORT={pnl_short:.4f}"

    def test_pnl_no_nan_ni_inf(self):
        for d in ("LONG", "SHORT"):
            pnl = self._pnl(d, 0.001, 0.002, qty=1000.0)
            assert not math.isnan(pnl), f"{d}: PnL es NaN"
            assert not math.isinf(pnl), f"{d}: PnL es inf"


# ══════════════════════════════════════════════════════════════
# GRUPO 7 — Lógica de _check_trade LONG/SHORT
# ══════════════════════════════════════════════════════════════

class TestCheckTrade:
    """SL y TP se activan en la dirección correcta."""

    def setup_method(self):
        from trading.paper_trader import PaperTrader, Trade
        from trading.risk_engine  import RiskEngine
        self.pt = PaperTrader(RiskEngine(capital=1000.0))
        self.Trade = Trade

    def _make_trade(self, direction, entry=1.0):
        import time, dataclasses
        t = self.Trade(
            symbol        = "TEST/USDT:USDT",
            direction     = direction,
            signal_type   = "TEST",
            entry_price   = entry,
            current_price = entry,
            sl            = (entry * 0.90) if direction == "LONG" else (entry * 1.10),
            tp1           = (entry * 1.10) if direction == "LONG" else (entry * 0.90),
            tp2           = (entry * 1.20) if direction == "LONG" else (entry * 0.80),
            tp3           = (entry * 1.35) if direction == "LONG" else (entry * 0.65),
            trailing_stop = entry,
            position_size = 100.0,
            qty           = 100.0,
            qty_remaining = 100.0,
            risk_usdt     = 2.0,
            atr_entry     = 0.01,
            entry_time    = time.time(),
        )
        return t

    def test_long_sl_activa_cuando_precio_baja(self):
        t = self._make_trade("LONG", entry=1.0)
        result = self.pt._check_trade(t, price=0.89)   # bajo el SL=0.90
        assert result is not None, "LONG: SL no se activó"
        assert result.exit_reason == "SL", \
            f"LONG: esperado exit_reason=SL, got {result.exit_reason}"

    def test_long_no_sl_si_precio_normal(self):
        t = self._make_trade("LONG", entry=1.0)
        result = self.pt._check_trade(t, price=0.95)   # entre SL y TP1
        assert result is None, "LONG: SL activado incorrectamente"

    def test_short_sl_activa_cuando_precio_sube(self):
        t = self._make_trade("SHORT", entry=1.0)
        result = self.pt._check_trade(t, price=1.11)   # sobre el SL=1.10
        assert result is not None, "SHORT: SL no se activó"
        assert result.exit_reason == "SL", \
            f"SHORT: esperado exit_reason=SL, got {result.exit_reason}"

    def test_short_no_sl_si_precio_normal(self):
        t = self._make_trade("SHORT", entry=1.0)
        result = self.pt._check_trade(t, price=1.05)   # entre entry y SL
        assert result is None, "SHORT: SL activado incorrectamente"

    def test_long_tp1_activa_cuando_precio_sube(self):
        t = self._make_trade("LONG", entry=1.0)
        self.pt._check_trade(t, price=1.11)  # sobre TP1=1.10
        assert t.tp1_hit, "LONG: TP1 no se activó"

    def test_short_tp1_activa_cuando_precio_baja(self):
        t = self._make_trade("SHORT", entry=1.0)
        self.pt._check_trade(t, price=0.89)  # bajo TP1=0.90
        assert t.tp1_hit, "SHORT: TP1 no se activó"


# ══════════════════════════════════════════════════════════════
# GRUPO 8 — Perfiles de tokens
# ══════════════════════════════════════════════════════════════

class TestPerfiles:

    def test_get_profile_params_retorna_dict(self):
        from trading.risk_engine import _get_profile_params
        result = _get_profile_params("VANRY/USDT:USDT")
        assert isinstance(result, dict), \
            "get_profile_params debe retornar dict"

    def test_perfil_inexistente_retorna_dict_vacio(self):
        from trading.risk_engine import _get_profile_params
        result = _get_profile_params("TOKEN_INEXISTENTE_XYZ/USDT:USDT")
        assert result == {}, \
            "Token sin perfil debe retornar dict vacío"

    def test_formato_simbolo_normalizado(self):
        """BTC/USDT:USDT y BTC/USDT y BTC deben dar mismo resultado."""
        from trading.risk_engine import _get_profile_params
        r1 = _get_profile_params("BTC/USDT:USDT")
        r2 = _get_profile_params("BTC/USDT")
        r3 = _get_profile_params("BTC")
        assert r1 == r2 == r3, \
            f"Formato símbolo no normalizado: {r1} vs {r2} vs {r3}"

    def test_bot_funciona_sin_profiles_json(self):
        """Si no hay symbol_profiles.json el bot no debe crashear."""
        from trading.risk_engine import RiskEngine
        re = RiskEngine(capital=1000.0)
        assert re is not None

    def test_profile_params_tienen_campos_requeridos(self):
        """Cada perfil en PROFILE_PARAMS tiene todos los campos requeridos."""
        try:
            sys.path.insert(0, os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                ".."
            ))
            from training.profiler import PROFILE_PARAMS
        except ImportError:
            pytest.skip("training/profiler no disponible")

        campos = ["sl_mult", "tp1_mult", "tp2_mult", "tp3_mult", "min_jens"]
        for perfil, params in PROFILE_PARAMS.items():
            for campo in campos:
                assert campo in params, \
                    f"Perfil '{perfil}' no tiene campo '{campo}'"

    def test_classify_token_pump_and_dump(self):
        """Stats de P&D clásico → PUMP_AND_DUMP."""
        try:
            sys.path.insert(0, os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                ".."
            ))
            from training.profiler import classify_token
        except ImportError:
            pytest.skip("training/profiler no disponible")

        stats = {
            "curvature"      : 0.05,
            "jens_score"     : 30.0,
            "std_return"     : 4.0,
            "trend_strength" : 0.05,
            "vol_spike_ratio": 9.0,   # >= 8.0
            "pump_dump_pairs": 4,     # >= 3
            "pump_events"    : 8,
            "max_drawdown"   : 60.0,
            "mom_direction"  : "BAJANDO",
        }
        perfil = classify_token(stats)
        assert perfil == "PUMP_AND_DUMP", \
            f"P&D clásico debe clasificarse como PUMP_AND_DUMP, got '{perfil}'"

    def test_classify_token_choppy(self):
        """Stats sin patrón claro → CHOPPY."""
        try:
            from training.profiler import classify_token
        except ImportError:
            pytest.skip("training/profiler no disponible")

        stats = {
            "curvature"      : 0.02,
            "jens_score"     : 25.0,
            "std_return"     : 1.0,
            "trend_strength" : 0.05,
            "vol_spike_ratio": 1.5,
            "pump_dump_pairs": 0,
            "pump_events"    : 1,
            "max_drawdown"   : 10.0,
            "mom_direction"  : "NEUTRAL",
        }
        perfil = classify_token(stats)
        assert perfil == "CHOPPY", \
            f"Stats neutral debe ser CHOPPY, got '{perfil}'"


# ══════════════════════════════════════════════════════════════
# GRUPO 9 — Backtest / Timeframe 15m
# ══════════════════════════════════════════════════════════════

class TestBacktest:

    def test_scanner_usa_15m(self):
        """El scanner descarga en 15m."""
        with open("scanner/momentum_scanner.py", encoding="utf-8") as f:
            code = f.read()
        assert '"15m"' in code or "'15m'" in code, \
            "momentum_scanner.py no tiene referencia a '15m'"

    def test_bf_max_hold_coherente_con_15m(self):
        """BF_MAX_HOLD_CANDLES debe ser múltiplo de 4 (15m × 4 = 1h)."""
        from trading.backtest_full import BF_MAX_HOLD_CANDLES
        assert BF_MAX_HOLD_CANDLES % 4 == 0, \
            f"BF_MAX_HOLD_CANDLES={BF_MAX_HOLD_CANDLES} no es múltiplo de 4 (15m)"

    def test_bf_max_hold_razonable(self):
        """BF_MAX_HOLD_CANDLES en rango [8, 200]."""
        from trading.backtest_full import BF_MAX_HOLD_CANDLES
        assert 8 <= BF_MAX_HOLD_CANDLES <= 200, \
            f"BF_MAX_HOLD_CANDLES={BF_MAX_HOLD_CANDLES} fuera de rango razonable"

    def test_bf_days_es_30(self):
        from trading.backtest_full import BF_DAYS
        assert BF_DAYS == 30, f"BF_DAYS debe ser 30, es {BF_DAYS}"


# ══════════════════════════════════════════════════════════════
# GRUPO 10 — Integridad general
# ══════════════════════════════════════════════════════════════

class TestIntegridad:

    def setup_method(self):
        self.re = make_re()

    def test_evaluate_entry_nunca_retorna_nan(self):
        r = approve(self.re, make_row())
        for k, v in r.items():
            if isinstance(v, float):
                assert not math.isnan(v), f"Campo '{k}' es NaN"
                assert not math.isinf(v), f"Campo '{k}' es inf"

    def test_precio_cero_rechazado(self):
        row = make_row(price=0.0, atr_last=0.0, atr_mean=0.0)
        r = approve(self.re, row)
        assert not r["approved"], "Precio 0 fue aprobado"

    def test_volumen_bajo_rechazado(self):
        from trading.risk_engine import MIN_VOLUME_24H
        row = make_row(vol=MIN_VOLUME_24H - 1)
        r = approve(self.re, row)
        assert not r["approved"], "Volumen bajo MIN fue aprobado"

    def test_jens_bajo_rechazado(self):
        from trading.risk_engine import MIN_JENS_SCORE
        row = make_row(jens=float(MIN_JENS_SCORE) - 1.0)
        r = approve(self.re, row)
        assert not r["approved"], \
            f"Jens={MIN_JENS_SCORE - 1} fue aprobado (mínimo={MIN_JENS_SCORE})"

    def test_streak_bajo_rechazado(self):
        from trading.risk_engine import MIN_STREAK
        row = make_row(streak=MIN_STREAK - 1)
        r = approve(self.re, row)
        assert not r["approved"], \
            f"Streak={MIN_STREAK - 1} fue aprobado (mínimo={MIN_STREAK})"

    def test_approved_incluye_direction(self):
        """Un trade aprobado siempre tiene direction != None."""
        r = approve(self.re, make_row())
        if r["approved"]:
            assert r.get("direction") in ("LONG", "SHORT"), \
                f"Trade aprobado sin direction: {r.get('direction')}"

    def test_rejected_incluye_reason(self):
        """Un trade rechazado siempre tiene reason."""
        from trading.risk_engine import MIN_VOLUME_24H
        # vol > 0 y < MIN activa el check; vol=0 = "desconocido" y no se rechaza
        row = make_row(vol=1)
        r = approve(self.re, row)
        assert not r["approved"], f"vol=1 fue aprobado: {r}"
        assert r.get("reason"), "Trade rechazado sin reason"

    def test_risk_engine_importable(self):
        from trading.risk_engine import RiskEngine
        assert RiskEngine is not None

    def test_paper_trader_importable(self):
        from trading.paper_trader import PaperTrader
        assert PaperTrader is not None

    def test_momentum_scanner_importable(self):
        from scanner.momentum_scanner import analyze_symbol, compute_scanner_score
        assert callable(analyze_symbol)
        assert callable(compute_scanner_score)


# ══════════════════════════════════════════════════════════════
# RUNNER DIRECTO
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import subprocess
    result = subprocess.run(
        ["pytest", __file__, "-v", "--tb=short", "-q", "--no-header"],
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    sys.exit(result.returncode)
