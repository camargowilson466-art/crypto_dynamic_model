"""
test_auditoria_v2.py — Auditoria post-sesion 3
================================================
Cubre cambios nuevos:
  - MOM_REVERSAL: salida por momentum reverso
  - Trailing stop dinamico en update_all
  - TOKEN_BLACKLIST sin STABLE/USELESS
  - mom_dir, max_price_seen, min_price_seen en Trade
  - update_all acepta live_data y exchange
  - Logger guarda exit_reason (incluye MOM_REVERSAL)
  - _calc_pnl firma correcta (static, 4 args)
  - Estado inconsistente TP2 sin TP1
  - Importacion limpia (TRAILING_ATR_MULT removido)
"""

import sys
import os
import math
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────

def make_row(**kwargs):
    base = {
        "symbol"       : "TEST/USDT:USDT",
        "signal"       : "HIGH PROB PUMP",
        "score"        : 65.0,
        "jens_score"   : 55.0,
        "fuerza_v"     : 0.0,
        "mom_dir"      : "ACELERANDO",
        "var_24h"      : 3.0,
        "buy_ratio"    : 0.62,
        "streak"       : 2,
        "vol_24h"      : 5_000_000,
        "price"        : 0.05,
        "atr_last"     : 0.002,
        "atr_mean"     : 0.0015,
        "vol_decaying" : False,
        "is_parab_up"  : True,
        "is_parab_down": False,
    }
    base.update(kwargs)
    return base


def make_trade(
    direction      = "LONG",
    entry          = 0.027500,
    mom_dir        = "ACELERANDO",
    ganancia_pct   = 0.0,
    trailing_active= False,
    trailing_stop  = 0.0,
    tp1_hit        = False,
    tp2_hit        = False,
    **extra,
):
    """Crea un Trade real del dataclass con valores controlados."""
    from trading.paper_trader import Trade

    current = entry * (1 + ganancia_pct)
    sl  = entry * 0.975 if direction == "LONG" else entry * 1.025
    tp1 = entry * 1.03  if direction == "LONG" else entry * 0.97
    tp2 = entry * 1.05  if direction == "LONG" else entry * 0.95
    tp3 = entry * 1.08  if direction == "LONG" else entry * 0.92

    max_ps = current if direction == "LONG" else entry
    min_ps = current if direction == "SHORT" else entry

    kwargs = dict(
        symbol         = "TEST/USDT:USDT",
        direction      = direction,
        signal_type    = "LONG_PUMP" if direction == "LONG" else "SHORT_REVERSAL",
        entry_price    = entry,
        current_price  = current,
        sl             = sl,
        tp1            = tp1,
        tp2            = tp2,
        tp3            = tp3,
        trailing_stop  = trailing_stop,
        trailing_active= trailing_active,
        position_size  = 100.0,
        qty            = 3636.0,
        qty_remaining  = 3636.0,
        tp1_hit        = tp1_hit,
        tp2_hit        = tp2_hit,
        mom_dir        = mom_dir,
        max_price_seen = max_ps,
        min_price_seen = min_ps,
    )
    kwargs.update(extra)
    return Trade(**kwargs)


def make_pt():
    from trading.paper_trader import PaperTrader
    from trading.risk_engine  import RiskEngine
    return PaperTrader(risk_engine=RiskEngine(capital=1000.0))


# ══════════════════════════════════════════════════════
# GRUPO 1 — Blacklist correcta
# ══════════════════════════════════════════════════════

class TestBlacklist:

    def setup_method(self):
        from trading.risk_engine import TOKEN_BLACKLIST
        self.bl = TOKEN_BLACKLIST

    def test_stablecoins_en_blacklist(self):
        for token in ["USDC", "BUSD", "TUSD", "FDUSD", "DAI", "USDP", "LUSD", "FRAX", "USDD"]:
            assert token in self.bl, f"{token} debe estar en blacklist"

    def test_stable_no_en_blacklist(self):
        assert "STABLE" not in self.bl, "STABLE es token real — no debe bloquearse"

    def test_useless_no_en_blacklist(self):
        assert "USELESS" not in self.bl, "USELESS es token real — no debe bloquearse"

    def test_usdc_rechazado_por_blacklist(self):
        from trading.risk_engine import RiskEngine
        re = RiskEngine(capital=1000.0)
        r = re.evaluate_entry(make_row(symbol="USDC/USDT:USDT"), {"score": 55.0}, df=None)
        assert not r["approved"]
        assert "blacklist" in r.get("reason", "").lower()

    def test_stable_no_rechazado_por_blacklist(self):
        from trading.risk_engine import RiskEngine
        re = RiskEngine(capital=1000.0)
        r = re.evaluate_entry(make_row(symbol="STABLE/USDT:USDT"), {"score": 55.0}, df=None)
        assert "blacklist" not in r.get("reason", "").lower()

    def test_blacklist_insensible_a_slash_usdt(self):
        """El check debe funcionar con /USDT y /USDT:USDT."""
        from trading.risk_engine import RiskEngine
        re = RiskEngine(capital=1000.0)
        r1 = re.evaluate_entry(make_row(symbol="BUSD/USDT"),      {"score": 55.0}, df=None)
        r2 = re.evaluate_entry(make_row(symbol="BUSD/USDT:USDT"), {"score": 55.0}, df=None)
        assert not r1["approved"]
        assert not r2["approved"]


# ══════════════════════════════════════════════════════
# GRUPO 2 — Campos nuevos del dataclass Trade
# ══════════════════════════════════════════════════════

class TestTradeFields:

    def test_mom_dir_existe(self):
        import dataclasses
        from trading.paper_trader import Trade
        nombres = [f.name for f in dataclasses.fields(Trade)]
        assert "mom_dir" in nombres

    def test_mom_dir_history_existe(self):
        import dataclasses
        from trading.paper_trader import Trade
        nombres = [f.name for f in dataclasses.fields(Trade)]
        assert "mom_dir_history" in nombres

    def test_max_price_seen_existe(self):
        import dataclasses
        from trading.paper_trader import Trade
        nombres = [f.name for f in dataclasses.fields(Trade)]
        assert "max_price_seen" in nombres

    def test_min_price_seen_existe(self):
        import dataclasses
        from trading.paper_trader import Trade
        nombres = [f.name for f in dataclasses.fields(Trade)]
        assert "min_price_seen" in nombres

    def test_mom_dir_default_neutral(self):
        import dataclasses
        from trading.paper_trader import Trade
        for f in dataclasses.fields(Trade):
            if f.name == "mom_dir":
                assert f.default == "NEUTRAL"

    def test_min_price_seen_default_grande(self):
        """min_price_seen default alto para que el min() funcione al primer update."""
        import dataclasses
        from trading.paper_trader import Trade
        for f in dataclasses.fields(Trade):
            if f.name == "min_price_seen":
                assert f.default > 1000, "min_price_seen debe iniciar alto"

    def test_max_price_seen_default_cero(self):
        """max_price_seen default 0 para que el max() funcione al primer update."""
        import dataclasses
        from trading.paper_trader import Trade
        for f in dataclasses.fields(Trade):
            if f.name == "max_price_seen":
                assert f.default == 0.0, "max_price_seen debe iniciar en 0"


# ══════════════════════════════════════════════════════
# GRUPO 3 — MOM_REVERSAL
# ══════════════════════════════════════════════════════

class TestMomReversal:

    def setup_method(self):
        self.pt = make_pt()

    def test_mom_reversal_implementado(self):
        import inspect
        src = inspect.getsource(self.pt._check_trade)
        assert "MOM_REVERSAL" in src

    def test_long_bajando_con_ganancia_y_retroceso(self):
        """LONG +1.5% con MomDir=BAJANDO y precio bajando desde maximo -> MOM_REVERSAL."""
        t = make_trade(direction="LONG", entry=0.0275, ganancia_pct=0.015,
                       mom_dir="BAJANDO", max_price_seen=0.0275 * 1.015)
        # Precio bajó 0.6% desde el máximo
        precio_actual = 0.0275 * 1.015 * (1 - 0.006)
        r = self.pt._check_trade(t, precio_actual)
        assert r is not None and r.exit_reason == "MOM_REVERSAL"

    def test_long_colapsando_con_medio_pct(self):
        """LONG +0.5% con MomDir=COLAPSANDO -> cierre inmediato sin retroceso."""
        t = make_trade(direction="LONG", entry=0.0275, ganancia_pct=0.006,
                       mom_dir="COLAPSANDO", max_price_seen=0.0275 * 1.006)
        r = self.pt._check_trade(t, 0.0275 * 1.006)
        assert r is not None and r.exit_reason == "MOM_REVERSAL"

    def test_long_sin_ganancia_no_sale(self):
        """LONG +0.1% con MomDir=BAJANDO -> no cierra por momentum."""
        t = make_trade(direction="LONG", entry=0.0275, ganancia_pct=0.001,
                       mom_dir="BAJANDO", max_price_seen=0.0275 * 1.001)
        r = self.pt._check_trade(t, 0.0275 * 1.001)
        assert r is None or r.exit_reason != "MOM_REVERSAL"

    def test_long_subiendo_no_sale(self):
        """LONG con MomDir=SUBIENDO no es reversal."""
        t = make_trade(direction="LONG", entry=0.0275, ganancia_pct=0.020,
                       mom_dir="SUBIENDO", max_price_seen=0.0275 * 1.02)
        r = self.pt._check_trade(t, 0.0275 * 1.015)
        assert r is None or r.exit_reason != "MOM_REVERSAL"

    def test_short_acelerando_con_ganancia_y_retroceso(self):
        """SHORT +1.5% con MomDir=ACELERANDO y precio subiendo -> MOM_REVERSAL."""
        entry = 0.027500
        t = make_trade(direction="SHORT", entry=entry, ganancia_pct=0.015,
                       mom_dir="ACELERANDO",
                       min_price_seen=entry * (1 - 0.015))
        # Precio subió 0.6% desde el mínimo
        precio_actual = entry * (1 - 0.015) * (1 + 0.006)
        r = self.pt._check_trade(t, precio_actual)
        assert r is not None and r.exit_reason == "MOM_REVERSAL"

    def test_short_colapsando_no_sale(self):
        """SHORT con MomDir=COLAPSANDO es a favor -> no cierra."""
        t = make_trade(direction="SHORT", entry=0.0275, ganancia_pct=0.020,
                       mom_dir="COLAPSANDO",
                       min_price_seen=0.0275 * (1 - 0.02))
        r = self.pt._check_trade(t, 0.0275 * 0.985)
        assert r is None or r.exit_reason != "MOM_REVERSAL"

    def test_sl_tiene_prioridad_sobre_mom_reversal(self):
        """SL siempre gana: aunque haya MOM_REVERSAL, si precio < SL -> SL."""
        t = make_trade(direction="LONG", entry=1.0, ganancia_pct=0.0,
                       mom_dir="BAJANDO", max_price_seen=1.0)
        # Precio cae del SL (entry * 0.975 = 0.975)
        r = self.pt._check_trade(t, 0.970)
        assert r is not None and r.exit_reason == "SL"

    def test_tp3_tiene_prioridad_sobre_mom_reversal(self):
        """Si precio llega a TP3 pero MomDir es adverso -> cierra en TP3."""
        t = make_trade(direction="LONG", entry=1.0, ganancia_pct=0.09,
                       mom_dir="BAJANDO", max_price_seen=1.09,
                       tp1_hit=True, tp2_hit=True)
        # Precio está en TP3 (entry * 1.08)
        r = self.pt._check_trade(t, 1.08)
        assert r is not None and r.exit_reason == "TP3"

    def test_ganancia_exactamente_en_limite_no_sale(self):
        """Ganancia exactamente al 0.8% con retroceso de 0.5% -> no dispara."""
        entry = 1.0
        max_seen = entry * 1.008   # +0.8%
        precio   = max_seen * (1 - 0.005)  # bajó 0.5%
        ganancia_actual = (precio - entry) / entry  # ~0.3% — por debajo de 0.8%
        t = make_trade(direction="LONG", entry=entry, mom_dir="BAJANDO",
                       max_price_seen=max_seen)
        r = self.pt._check_trade(t, precio)
        # ganancia_actual ~0.3% < 0.8%, no debe disparar
        assert r is None or r.exit_reason != "MOM_REVERSAL"


# ══════════════════════════════════════════════════════
# GRUPO 4 — Trailing stop dinamico
# ══════════════════════════════════════════════════════

class TestTrailingDinamico:

    def setup_method(self):
        self.pt = make_pt()

    def test_trailing_activo_cierra_long(self):
        t = make_trade(direction="LONG", entry=1.0, trailing_active=True,
                       trailing_stop=1.05)
        r = self.pt._check_trade(t, 1.04)
        assert r is not None and r.exit_reason == "TRAILING"

    def test_trailing_inactivo_no_cierra(self):
        # trailing_active=False, precio entre tp1 y tp2 — NO debe cerrar por TRAILING.
        # El precio debe estar por debajo de tp1 para que TP1 no active el trailing.
        t = make_trade(direction="LONG", entry=1.0, trailing_active=False,
                       trailing_stop=1.005)
        # Precio 1.01 está entre entry y tp1 (1.03) → TP1 no dispara, trailing no activo
        r = self.pt._check_trade(t, 1.01)
        assert r is None or r.exit_reason != "TRAILING"

    def test_trailing_activo_cierra_short(self):
        t = make_trade(direction="SHORT", entry=1.0, trailing_active=True,
                       trailing_stop=0.95)
        r = self.pt._check_trade(t, 0.96)
        assert r is not None and r.exit_reason == "TRAILING"

    def test_update_all_activa_trailing_en_1pct(self):
        """update_all debe activar trailing cuando ganancia >= 1%."""
        pt = make_pt()
        t = make_trade(direction="LONG", entry=1.0, trailing_active=False)
        pt.open["TEST/USDT:USDT"] = t
        # Precio +1.5% -> debe activar trailing
        pt.update_all({"TEST/USDT:USDT": 1.015})
        assert t.trailing_active is True
        assert t.trailing_stop > 0.0
        assert abs(t.trailing_stop - 1.015 * 0.995) < 1e-6

    def test_update_all_no_activa_trailing_bajo_1pct(self):
        """update_all NO activa trailing con ganancia < 1%."""
        pt = make_pt()
        t = make_trade(direction="LONG", entry=1.0, trailing_active=False)
        pt.open["TEST/USDT:USDT"] = t
        pt.update_all({"TEST/USDT:USDT": 1.005})
        assert t.trailing_active is False

    def test_trailing_stop_sigue_al_precio_long(self):
        """Cada vez que el precio sube, trailing_stop sube con el."""
        pt = make_pt()
        t = make_trade(direction="LONG", entry=1.0, trailing_active=True,
                       trailing_stop=0.99)
        pt.open["TEST/USDT:USDT"] = t
        pt.update_all({"TEST/USDT:USDT": 1.02})
        expected = 1.02 * 0.995
        assert abs(t.trailing_stop - expected) < 1e-6

    def test_trailing_stop_no_baja_long(self):
        """Si precio baja, trailing_stop no se mueve hacia abajo."""
        pt = make_pt()
        t = make_trade(direction="LONG", entry=1.0, trailing_active=True,
                       trailing_stop=1.005)
        pt.open["TEST/USDT:USDT"] = t
        # Precio bajó — trailing_stop no debe bajar
        # (si es < trailing_stop / 0.995, la condicion de update no se cumple)
        initial_ts = t.trailing_stop
        # Precio levemente bajo trailing_stop / 0.995 = 1.005 / 0.995 ≈ 1.0101
        pt.update_all({"TEST/USDT:USDT": 1.006})
        # 1.006 > 1.0101? No → trailing_stop no se actualiza
        assert t.trailing_stop == initial_ts


# ══════════════════════════════════════════════════════
# GRUPO 5 — update_all firma y comportamiento
# ══════════════════════════════════════════════════════

class TestUpdateAll:

    def setup_method(self):
        self.pt = make_pt()

    def test_acepta_exchange(self):
        import inspect
        sig = str(inspect.signature(self.pt.update_all))
        assert "exchange" in sig

    def test_acepta_live_data(self):
        import inspect
        sig = str(inspect.signature(self.pt.update_all))
        assert "live_data" in sig

    def test_sin_posiciones_retorna_lista_vacia(self):
        r = self.pt.update_all({}, live_data={}, exchange=None)
        assert r == []

    def test_live_data_actualiza_mom_dir(self):
        """Si live_data tiene mom_dir, el trade lo actualiza."""
        pt = make_pt()
        t = make_trade(direction="LONG", entry=1.0, mom_dir="NEUTRAL")
        pt.open["TEST/USDT:USDT"] = t

        live_data = {"TEST/USDT:USDT": {"price": 1.005, "mom_dir": "BAJANDO"}}
        pt.update_all({"TEST/USDT:USDT": 1.005}, live_data=live_data)
        assert t.mom_dir == "BAJANDO"

    def test_live_data_guarda_historial_mom_dir(self):
        """Cambios de mom_dir se acumulan en mom_dir_history."""
        pt = make_pt()
        t = make_trade(direction="LONG", entry=1.0, mom_dir="ACELERANDO")
        pt.open["TEST/USDT:USDT"] = t

        live_data = {"TEST/USDT:USDT": {"price": 1.005, "mom_dir": "BAJANDO"}}
        pt.update_all({"TEST/USDT:USDT": 1.005}, live_data=live_data)
        assert "ACELERANDO" in t.mom_dir_history

    def test_max_price_seen_se_actualiza(self):
        pt = make_pt()
        t = make_trade(direction="LONG", entry=1.0, max_price_seen=1.0)
        pt.open["TEST/USDT:USDT"] = t
        pt.update_all({"TEST/USDT:USDT": 1.05})
        assert t.max_price_seen == pytest.approx(1.05)

    def test_min_price_seen_se_actualiza_short(self):
        pt = make_pt()
        t = make_trade(direction="SHORT", entry=1.0, min_price_seen=1.0)
        pt.open["TEST/USDT:USDT"] = t
        pt.update_all({"TEST/USDT:USDT": 0.95})
        assert t.min_price_seen == pytest.approx(0.95)

    def test_max_price_seen_no_baja(self):
        """max_price_seen solo sube, nunca baja."""
        pt = make_pt()
        t = make_trade(direction="LONG", entry=1.0, max_price_seen=1.05)
        pt.open["TEST/USDT:USDT"] = t
        pt.update_all({"TEST/USDT:USDT": 1.02})  # precio bajó del máximo
        assert t.max_price_seen == pytest.approx(1.05)  # no cambió


# ══════════════════════════════════════════════════════
# GRUPO 6 — Integridad numerica
# ══════════════════════════════════════════════════════

class TestIntegridadNumerica:

    def setup_method(self):
        from trading.risk_engine import RiskEngine
        self.re = RiskEngine(capital=1000.0)
        self.pt = make_pt()

    def test_pnl_long_sube_gana(self):
        pnl = self.pt._calc_pnl("LONG", 1.0, 1.1, 100.0)
        assert pnl > 0

    def test_pnl_long_baja_pierde(self):
        pnl = self.pt._calc_pnl("LONG", 1.0, 0.9, 100.0)
        assert pnl < 0

    def test_pnl_short_baja_gana(self):
        pnl = self.pt._calc_pnl("SHORT", 1.0, 0.9, 100.0)
        assert pnl > 0

    def test_pnl_short_sube_pierde(self):
        pnl = self.pt._calc_pnl("SHORT", 1.0, 1.1, 100.0)
        assert pnl < 0

    def test_pnl_simetrico_long_short(self):
        """LONG+10% y SHORT-10% deben producir el mismo PnL absoluto."""
        pnl_l = self.pt._calc_pnl("LONG",  1.0, 1.1, 100.0)
        pnl_s = self.pt._calc_pnl("SHORT", 1.0, 0.9, 100.0)
        assert abs(pnl_l - pnl_s) < 1e-9

    def test_rr_no_nan_ni_negativo(self):
        row = make_row()
        r = self.re.evaluate_entry(row, {"score": 55.0}, df=None)
        if r["approved"]:
            rr = r.get("rr_ratio", 0)
            assert not math.isnan(rr)
            assert rr > 0

    def test_tp_no_nan_ni_cero(self):
        row = make_row()
        r = self.re.evaluate_entry(row, {"score": 55.0}, df=None)
        if r["approved"]:
            for campo in ["sl", "tp1", "tp2", "tp3"]:
                val = r.get(campo, 0)
                assert not math.isnan(val), f"{campo} es NaN"
                assert val > 0, f"{campo} es 0 o negativo"

    def test_tp_orden_correcto_long(self):
        """Para LONG: sl < entry < tp1 < tp2 < tp3."""
        row = make_row()
        r = self.re.evaluate_entry(row, {"score": 55.0}, df=None)
        if r["approved"] and r["direction"] == "LONG":
            assert r["sl"] < r["entry"] < r["tp1"] < r["tp2"] < r["tp3"]

    def test_tp_orden_correcto_short(self):
        """Para SHORT: tp3 < tp2 < tp1 < entry < sl."""
        row = make_row(
            signal="REVERSIÓN POTENCIAL",
            mom_dir="COLAPSANDO",
            var_24h=20.0,
            buy_ratio=0.30,
            vol_decaying=True,
        )
        r = self.re.evaluate_entry(row, {"score": 55.0}, df=None)
        if r["approved"] and r["direction"] == "SHORT":
            assert r["tp3"] < r["tp2"] < r["tp1"] < r["entry"] < r["sl"]


# ══════════════════════════════════════════════════════
# GRUPO 7 — Direccion correcta
# ══════════════════════════════════════════════════════

class TestDireccion:

    def setup_method(self):
        from trading.risk_engine import RiskEngine
        self.re = RiskEngine(capital=1000.0)

    def test_high_prob_pump_es_long(self):
        row = make_row(signal="HIGH PROB PUMP", mom_dir="ACELERANDO")
        d = self.re._determine_direction(row)
        assert d == "LONG"

    def test_momentum_build_es_long(self):
        row = make_row(signal="MOMENTUM BUILD", mom_dir="SUBIENDO")
        d = self.re._determine_direction(row)
        assert d == "LONG"

    def test_late_entry_es_long(self):
        row = make_row(signal="LATE ENTRY", mom_dir="SUBIENDO")
        d = self.re._determine_direction(row)
        assert d == "LONG"

    def test_accumulation_es_long(self):
        row = make_row(signal="ACCUMULATION", mom_dir="SUBIENDO")
        d = self.re._determine_direction(row)
        assert d == "LONG"

    def test_reversal_es_short(self):
        row = make_row(signal="REVERSIÓN POTENCIAL", mom_dir="COLAPSANDO")
        d = self.re._determine_direction(row)
        assert d == "SHORT"

    def test_exhausted_es_short(self):
        row = make_row(signal="EXHAUSTED", mom_dir="BAJANDO")
        d = self.re._determine_direction(row)
        assert d == "SHORT"

    def test_agotamiento_pump_es_short(self):
        """var24h>12, bs<40%, vol_decaying, COLAPSANDO -> SHORT."""
        row = make_row(
            signal="NORMAL",
            var_24h=18.0,
            buy_ratio=0.30,
            vol_decaying=True,
            mom_dir="COLAPSANDO",
        )
        d = self.re._determine_direction(row)
        assert d == "SHORT"

    def test_jenkins_direct_es_long(self):
        row = make_row(signal="NORMAL", fuerza_v=3.0, mom_dir="SUBIENDO",
                       score=30.0, vol_decaying=False)
        d = self.re._determine_direction(row)
        assert d == "LONG"

    def test_normal_sin_fuerza_es_none(self):
        row = make_row(signal="NORMAL", fuerza_v=0.5, mom_dir="NEUTRAL")
        d = self.re._determine_direction(row)
        assert d is None


# ══════════════════════════════════════════════════════
# GRUPO 8 — Logger guarda MOM_REVERSAL
# ══════════════════════════════════════════════════════

class TestLogger:

    def test_exit_reason_en_columnas(self):
        from trading.trade_logger import COLUMNS
        assert "exit_reason" in COLUMNS

    def test_logger_inicializado_en_paper_trader(self):
        pt = make_pt()
        assert hasattr(pt, "logger")
        assert pt.logger is not None

    def test_log_close_acepta_mom_reversal(self):
        """log_close no debe fallar con exit_reason=MOM_REVERSAL."""
        import tempfile, os, csv
        from trading.trade_logger import TradeLogger

        # Usar path que NO existe para que TradeLogger cree header limpio
        tmp_dir = tempfile.mkdtemp()
        tmp = os.path.join(tmp_dir, "test_trades.csv")
        try:
            logger = TradeLogger(path=tmp)
            t = make_trade(direction="LONG", entry=1.0, ganancia_pct=0.015,
                           mom_dir="BAJANDO", max_price_seen=1.015)
            t.exit_price  = 1.012
            t.exit_time   = time.time()
            t.exit_reason = "MOM_REVERSAL"
            t.pnl_usdt    = 4.36
            t.pnl_pct     = 1.45
            t.is_closed   = True
            logger.log_close(t, capital=1004.36)
            with open(tmp, newline="", encoding="utf-8") as f2:
                rows = list(csv.DictReader(f2))
            assert len(rows) == 1, f"Esperaba 1 fila, got {len(rows)}"
            assert rows[0]["exit_reason"] == "MOM_REVERSAL"
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
            os.rmdir(tmp_dir)


# ══════════════════════════════════════════════════════
# GRUPO 9 — Circuit Breaker
# ══════════════════════════════════════════════════════

class TestCircuitBreaker:

    def setup_method(self):
        from trading.risk_engine import RiskEngine, CONSECUTIVE_LOSS_LIMIT
        self.re = RiskEngine(capital=1000.0)
        self.limit = CONSECUTIVE_LOSS_LIMIT

    def test_cb_actua_tras_n_perdidas(self):
        for _ in range(self.limit):
            self.re.update_after_close(pnl_usdt=-50.0, won=False)
        r = self.re.evaluate_entry(make_row(), {"score": 55.0}, df=None)
        assert not r["approved"]
        assert "pausa" in r.get("reason", "").lower() or "pausado" in r.get("reason", "").lower()

    def test_ganancia_resetea_consecutivas(self):
        for _ in range(self.limit - 1):
            self.re.update_after_close(pnl_usdt=-50.0, won=False)
        self.re.update_after_close(pnl_usdt=+50.0, won=True)
        assert self.re.consecutive_loss == 0

    def test_consecutive_loss_limit_es_3(self):
        from trading.risk_engine import CONSECUTIVE_LOSS_LIMIT
        assert CONSECUTIVE_LOSS_LIMIT == 3


# ══════════════════════════════════════════════════════
# GRUPO 10 — Importaciones limpias
# ══════════════════════════════════════════════════════

class TestImportaciones:

    def test_trailing_atr_mult_no_importado_en_paper_trader(self):
        """TRAILING_ATR_MULT fue removido — no debe estar en paper_trader."""
        import inspect
        import trading.paper_trader as mod
        src = inspect.getsource(mod)
        assert "TRAILING_ATR_MULT" not in src, \
            "TRAILING_ATR_MULT es codigo muerto — debe estar removido"

    def test_paper_trader_importa_trade_logger(self):
        import trading.paper_trader as mod
        import inspect
        src = inspect.getsource(mod)
        assert "TradeLogger" in src

    def test_risk_engine_exporta_token_blacklist(self):
        from trading.risk_engine import TOKEN_BLACKLIST
        assert isinstance(TOKEN_BLACKLIST, set)
        assert len(TOKEN_BLACKLIST) > 0


# ══════════════════════════════════════════════════════
# GRUPO 11 — Estado inconsistente TP
# ══════════════════════════════════════════════════════

class TestEstadoTP:

    def setup_method(self):
        self.pt = make_pt()

    def test_tp2_hit_sin_tp1_no_crashea(self):
        """Estado inconsistente tp2_hit=True, tp1_hit=False no debe crashear."""
        t = make_trade(direction="LONG", entry=1.0, tp1_hit=False, tp2_hit=True)
        # No debe lanzar excepcion
        try:
            r = self.pt._check_trade(t, t.tp1 - 0.01)  # precio aun abajo de tp1
        except Exception as e:
            pytest.fail(f"_check_trade crasheo con estado inconsistente: {e}")

    def test_tp1_hit_sin_cierre_parcial_no_crashea(self):
        """tp1_hit=True pero qty_remaining intacta — no debe crashear."""
        t = make_trade(direction="LONG", entry=1.0, tp1_hit=True)
        try:
            r = self.pt._check_trade(t, 1.04)
        except Exception as e:
            pytest.fail(f"_check_trade crasheo: {e}")

    def test_mom_reversal_con_max_price_seen_cero(self):
        """max_price_seen=0.0 no debe producir division by zero."""
        t = make_trade(direction="LONG", entry=1.0, mom_dir="BAJANDO",
                       ganancia_pct=0.015, max_price_seen=0.0)
        try:
            r = self.pt._check_trade(t, 1.015)
        except ZeroDivisionError:
            pytest.fail("Division by zero con max_price_seen=0.0")


# ══════════════════════════════════════════════════════
# GRUPO 12 — MacroFilter
# ══════════════════════════════════════════════════════

class TestMacroFilter:

    def setup_method(self):
        import numpy as np
        import pandas as pd
        from trading.macro_filter import MacroFilter
        self.MacroFilter = MacroFilter
        self.mf = MacroFilter()
        self.mf.load()   # puede fallar si no hay modelo — tests deben funcionar igual

    def _fake_df(self, n=30):
        import numpy as np
        import pandas as pd
        np.random.seed(42)
        closes = np.cumprod(1 + np.random.randn(n) * 0.02) * 100
        return pd.DataFrame({
            "open"  : closes * 0.99,
            "high"  : closes * 1.02,
            "low"   : closes * 0.98,
            "close" : closes,
            "volume": np.abs(np.random.randn(n) * 1000 + 5000),
        })

    def test_filter_clase_existe(self):
        from trading.macro_filter import MacroFilter
        assert MacroFilter is not None

    def test_sin_datos_retorna_aprobado(self):
        """Sin df debe dejar pasar al bot (fail-safe)."""
        approved, reason = self.mf.check(df_1d=None, bot_direction="LONG")
        assert approved is True

    def test_df_corto_retorna_aprobado(self):
        """Con df de menos de 20 velas debe dejar pasar."""
        import pandas as pd, numpy as np
        df_corto = self._fake_df(n=5)
        approved, reason = self.mf.check(df_corto, "LONG")
        assert approved is True

    def test_retorna_tuple_bool_str(self):
        df = self._fake_df()
        result = self.mf.check(df, "LONG")
        assert isinstance(result, tuple)
        assert isinstance(result[0], bool)
        assert isinstance(result[1], str)

    def test_modelo_no_cargado_siempre_aprueba(self):
        """Un MacroFilter sin modelo no debe bloquear nunca."""
        mf_vacio = self.MacroFilter()   # sin llamar .load()
        df = self._fake_df()
        approved, reason = mf_vacio.check(df, "LONG")
        assert approved is True
        assert "desactivado" in reason

    def test_predict_1d_retorna_direccion_valida(self):
        df = self._fake_df()
        direction, conf = self.mf.predict_1d(df)
        assert direction in ("LONG", "SHORT", "NEUTRAL")
        assert 0.0 <= conf <= 1.0

    def test_predict_1d_con_none_retorna_neutral(self):
        direction, conf = self.mf.predict_1d(None)
        assert direction == "NEUTRAL"
        assert conf == 0.0

    def test_macro_filter_en_risk_engine(self):
        """evaluate_entry debe incluir macro_reason en el resultado aprobado."""
        from trading.risk_engine import RiskEngine
        re = RiskEngine(capital=1000.0)
        row = make_row()
        result = re.evaluate_entry(row, {"score": 55.0}, df=None)
        # Con df=None el filtro no actua, pero el key debe existir si aprobado
        if result["approved"]:
            assert "macro_reason" in result

    def test_macro_filter_load_es_idempotente(self):
        """Llamar load() dos veces no debe crashear."""
        mf = self.MacroFilter()
        mf.load()
        mf.load()   # segunda llamada
        # no debe lanzar excepcion
