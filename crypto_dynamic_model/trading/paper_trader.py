"""
paper_trader.py — Simulacion de trades sin dinero real
=======================================================
Usa precios reales de Binance pero no ejecuta ordenes.
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing      import Optional
import time
import json
import os
import threading

from trading.trade_logger import TradeLogger
from trading.risk_engine import (
    RiskEngine,
    TP1_CLOSE_PCT,
    TP2_CLOSE_PCT,
    TP3_CLOSE_PCT,
    TRAILING_ACTIVATE_TP1,
    MAX_HOLD_HOURS_LONG,
    MAX_HOLD_HOURS_SHORT,
    ROUND_TRIP_FEE,
)


OPEN_TRADES_FILE = "data/open_trades.json"


@dataclass
class Trade:
    # Identificacion
    symbol          : str
    direction       : str             # 'LONG' | 'SHORT'
    signal_type     : str             # 'LONG_PUMP' | 'SHORT_REVERSAL'

    # Precios y niveles
    entry_price     : float
    current_price   : float
    sl              : float
    tp1             : float
    tp2             : float
    tp3             : float
    trailing_stop   : float
    trailing_active : bool = False

    # Sizing
    position_size   : float = 0.0    # USDT margin depositado
    qty             : float = 0.0    # unidades del activo controladas (margin * leverage / price)
    qty_remaining   : float = 0.0    # tras TPs parciales
    risk_usdt       : float = 0.0
    leverage        : int   = 1      # apalancamiento aplicado (1-10x, calculado por LeverageOptimizer)

    # Estado
    tp1_hit         : bool  = False
    tp2_hit         : bool  = False
    is_closed       : bool  = False

    # Metadata
    entry_time      : float = field(default_factory=time.time)
    exit_time       : Optional[float] = None
    exit_price      : Optional[float] = None
    exit_reason     : Optional[str]   = None
    pnl_usdt        : float = 0.0
    pnl_pct         : float = 0.0
    fees_usdt       : float = 0.0   # fees pagadas (Binance taker 0.10% round trip)

    # Contexto del scanner
    atr_entry       : float = 0.0
    rr_ratio        : float = 0.0
    jens_score      : float = 0.0
    entry_signal    : str   = ""
    entry_score     : float = 0.0
    streak          : int   = 0
    vol_regime      : str   = "NORMAL"
    category        : str   = "C"

    # Señal original del scanner (antes de slippage)
    signal_price    : float = 0.0

    # Quality score calculado al cierre por stats engine
    quality_score   : float = 0.0

    # Momentum live
    mom_dir         : str   = "NEUTRAL"
    mom_dir_history : list  = field(default_factory=list)
    max_price_seen  : float = 0.0
    min_price_seen  : float = 999_999.0

    def hold_hours(self) -> float:
        ref = self.exit_time if self.is_closed else time.time()
        return (ref - self.entry_time) / 3600

    def unrealized_pnl(self) -> float:
        if self.direction == "LONG":
            return (self.current_price - self.entry_price) * self.qty_remaining
        return (self.entry_price - self.current_price) * self.qty_remaining


class PaperTrader:

    def __init__(self, risk_engine: RiskEngine):
        self.risk     = risk_engine
        self.open     : dict[str, Trade] = {}
        self.closed   : list[Trade]      = []
        self.rejected : list[dict]       = []   # senales rechazadas hoy
        self.logger   = TradeLogger()
        self._lock    = threading.RLock()       # protege open dict (check-then-act)
        self._load_open_trades()

    def _save_open_trades(self) -> None:
        try:
            os.makedirs("data", exist_ok=True)
            data = {sym: asdict(t) for sym, t in self.open.items()}
            with open(OPEN_TRADES_FILE, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"[PaperTrader] Error guardando trades: {e}")

    def _load_open_trades(self) -> None:
        if not os.path.exists(OPEN_TRADES_FILE):
            return
        try:
            with open(OPEN_TRADES_FILE) as f:
                data = json.load(f)
            for sym, d in data.items():
                known = {k: v for k, v in d.items() if k in Trade.__dataclass_fields__}
                trade = Trade(**known)
                self.open[sym] = trade
                self.risk.register_open(trade.position_size, trade.category)
            print(f"[PaperTrader] {len(self.open)} trades restaurados desde disco.")
        except Exception as e:
            print(f"[PaperTrader] Error cargando trades: {e}")

    # ── Procesar senal del scanner ────────────────────────────

    def process_signal(
        self,
        scanner_row : dict,
        jens        : "dict | None",
        df          : "pd.DataFrame | None" = None,
    ) -> dict:
        """
        Punto de entrada principal.
        Llamar para cada senal del scanner en el live mode.
        """
        symbol = scanner_row.get("symbol", "")

        with self._lock:
            # No abrir si ya hay posicion en este simbolo
            if symbol in self.open:
                return {"opened": False, "reason": "Posicion ya abierta"}

        # Evaluar con RiskEngine (fuera del lock — puede tardar)
        eval_r = self.risk.evaluate_entry(scanner_row, jens, df)

        if not eval_r["approved"]:
            self.rejected.append({
                "symbol": symbol,
                "reason": eval_r["reason"],
                "signal": scanner_row.get("signal", ""),
                "ts"    : time.time(),
            })
            try:
                from scanner.diagnostics import diag as _d
                _d.add_rejection(symbol, eval_r["reason"], scanner_row.get("signal", ""))
            except Exception:
                pass
            return {"opened": False, "reason": eval_r["reason"]}

        # Abrir trade — aplicar leverage al qty (margin queda fijo, notional = margin * leverage)
        lev           = eval_r.get("leverage", 1)
        qty_leveraged = eval_r["qty"] * lev

        trade = Trade(
            symbol         = symbol,
            direction      = eval_r["direction"],
            signal_type    = ("LONG_PUMP" if eval_r["direction"] == "LONG"
                              else "SHORT_REVERSAL"),
            entry_price    = eval_r["entry"],
            current_price  = eval_r["entry"],
            sl             = eval_r["sl"],
            tp1            = eval_r["tp1"],
            tp2            = eval_r["tp2"],
            tp3            = eval_r["tp3"],
            trailing_stop  = eval_r["trailing"],
            position_size  = eval_r["position_size"],
            qty            = qty_leveraged,
            qty_remaining  = qty_leveraged,
            risk_usdt      = eval_r["risk_usdt"],
            leverage       = lev,
            atr_entry      = eval_r["atr_used"],
            rr_ratio       = eval_r["rr_ratio"],
            jens_score     = eval_r["jens_score"],
            entry_signal   = scanner_row.get("signal", ""),
            entry_score    = scanner_row.get("score", 0.0),
            streak         = int(scanner_row.get("streak", 0)),
            vol_regime     = eval_r["vol_regime"],
            category       = eval_r["category"],
            mom_dir        = scanner_row.get("mom_dir", "NEUTRAL"),
            signal_price   = float(scanner_row.get("price", eval_r["entry"])),
            max_price_seen = eval_r["entry"],
            min_price_seen = eval_r["entry"],
        )

        with self._lock:
            self.open[symbol] = trade
        self._save_open_trades()
        self.risk.register_open(eval_r["position_size"], eval_r["category"])
        try:
            from scanner.diagnostics import diag as _d
            _d.add_approval(symbol)
            _d.add_trade_event(symbol, "OPEN",
                               f"{eval_r['direction']} @ {eval_r['entry']:.4f}")
        except Exception:
            pass

        try:
            self.logger.log_open(trade, self.risk.get_status()["capital"])
        except Exception:
            pass

        return {"opened": True, "trade": trade, "eval": eval_r}

    # ── Actualizar posiciones (llamar cada 5s) ────────────────

    def update_all(
        self,
        live_prices : "dict[str, float]",
        live_data   : "dict[str, dict] | None" = None,
        exchange    = None,
    ) -> "list[Trade]":
        """
        Verificar SL/TP/trailing para todas las posiciones.
        Retorna lista de trades cerrados en este ciclo.

        live_data: dict {symbol: {"price": float, "mom_dir": str, ...}}
        Si exchange se provee, se usa para buscar el precio de tokens
        que ya no aparecen en el ranking (live_prices).
        """
        closed_now = []

        for symbol, trade in list(self.open.items()):
            price = live_prices.get(symbol)

            # FIX FROZEN TRADES: normalizar formato spot <-> futures si no se encuentra.
            # El ranking puede tener "AT/USDT" mientras el trade está guardado
            # como "AT/USDT:USDT" (o viceversa) -> .get() devuelve None -> skip eterno.
            if price is None:
                if "/USDT:USDT" in symbol:
                    price = live_prices.get(symbol.replace("/USDT:USDT", "/USDT"))
                else:
                    price = live_prices.get(symbol.replace("/USDT", "/USDT:USDT"))

            if price is None:
                continue  # sin precio en ningún formato → saltar este ciclo
            trade.current_price = price

            # Actualizar máximo/mínimo visto (ambas direcciones siempre)
            trade.max_price_seen = max(trade.max_price_seen, price)
            trade.min_price_seen = min(trade.min_price_seen, price)

            # Actualizar mom_dir desde live_data si está disponible
            if live_data is not None and symbol in live_data:
                new_mom = live_data[symbol].get("mom_dir", trade.mom_dir)
                if new_mom != trade.mom_dir:
                    trade.mom_dir_history.append(trade.mom_dir)
                    trade.mom_dir = new_mom

            # Trailing dinámico — activa en +1%, sigue a 0.5% del precio
            if trade.direction == "LONG":
                gain_pct = (price - trade.entry_price) / trade.entry_price
                if gain_pct >= 0.01 and not trade.trailing_active:
                    trade.trailing_active = True
                    trade.trailing_stop   = price * (1 - 0.005)
                if trade.trailing_active and price > trade.trailing_stop / 0.995:
                    trade.trailing_stop = price * (1 - 0.005)
            elif trade.direction == "SHORT":
                gain_pct = (trade.entry_price - price) / trade.entry_price
                if gain_pct >= 0.01 and not trade.trailing_active:
                    trade.trailing_active = True
                    trade.trailing_stop   = price * (1 + 0.005)
                if trade.trailing_active and price < trade.trailing_stop / 1.005:
                    trade.trailing_stop = price * (1 + 0.005)

            result = self._check_trade(trade, price)
            if result:
                closed_now.append(result)
                with self._lock:
                    self.open.pop(symbol, None)
                self._save_open_trades()

        return closed_now

    def _check_trade(self, t: Trade, price: float) -> "Optional[Trade]":
        """
        Verificar condiciones de salida en orden de prioridad.
        LeBeau Chandelier: trailing que solo se mueve a favor.
        """
        d = t.direction

        # 1. Stop Loss
        sl_hit = (d == "LONG"  and price <= t.sl) or \
                 (d == "SHORT" and price >= t.sl)
        if sl_hit:
            return self._close(t, price, "SL", pct=1.0)

        # 2. Max tiempo
        max_h = MAX_HOLD_HOURS_LONG if d == "LONG" else MAX_HOLD_HOURS_SHORT
        if t.hold_hours() >= max_h:
            return self._close(t, price, "MAX_TIME", pct=1.0)

        # 3. TP1
        tp1_hit = (
            (d == "LONG"  and price >= t.tp1 and not t.tp1_hit) or
            (d == "SHORT" and price <= t.tp1 and not t.tp1_hit)
        )
        if tp1_hit:
            t.tp1_hit = True
            closed_qty      = t.qty * TP1_CLOSE_PCT
            t.qty_remaining -= closed_qty
            pnl             = self._calc_pnl(d, t.entry_price, price, closed_qty)
            t.pnl_usdt     += pnl
            t.fees_usdt    += ROUND_TRIP_FEE * t.entry_price * closed_qty
            if TRAILING_ACTIVATE_TP1:
                t.trailing_active = True

        # 4. TP2
        tp2_hit = t.tp1_hit and not t.tp2_hit and (
            (d == "LONG"  and price >= t.tp2) or
            (d == "SHORT" and price <= t.tp2)
        )
        if tp2_hit:
            t.tp2_hit       = True
            closed_qty      = t.qty * TP2_CLOSE_PCT
            t.qty_remaining -= closed_qty
            pnl             = self._calc_pnl(d, t.entry_price, price, closed_qty)
            t.pnl_usdt     += pnl
            t.fees_usdt    += ROUND_TRIP_FEE * t.entry_price * closed_qty

        # 5. TP3 — cierra todo
        tp3_hit = t.tp2_hit and (
            (d == "LONG"  and price >= t.tp3) or
            (d == "SHORT" and price <= t.tp3)
        )
        if tp3_hit:
            return self._close(t, price, "TP3", pct=1.0)

        # 6. Trailing Stop — stop actualizado en update_all(), solo verificar
        if t.trailing_active:
            if d == "LONG"  and price <= t.trailing_stop:
                return self._close(t, price, "TRAILING", pct=1.0)
            if d == "SHORT" and price >= t.trailing_stop:
                return self._close(t, price, "TRAILING", pct=1.0)

        # 7. Salida por momentum reverso — solo si hay ganancia mínima
        entry = t.entry_price
        if d == "LONG":
            ganancia_actual = (price - entry) / entry
            ganancia_maxima = (t.max_price_seen - entry) / entry
            retroceso       = (
                ganancia_maxima > 0 and
                (t.max_price_seen - price) / t.max_price_seen >= 0.005
            )
            if t.mom_dir in ("BAJANDO", "COLAPSANDO") and ganancia_actual >= 0.008 and retroceso:
                return self._close(t, price, "MOM_REVERSAL", pct=1.0)
            if t.mom_dir == "COLAPSANDO" and ganancia_actual >= 0.005:
                return self._close(t, price, "MOM_REVERSAL", pct=1.0)
        elif d == "SHORT":
            ganancia_actual = (entry - price) / entry
            ganancia_maxima = (entry - t.min_price_seen) / entry
            retroceso       = (
                ganancia_maxima > 0 and
                (price - t.min_price_seen) / t.min_price_seen >= 0.005
            )
            if t.mom_dir in ("SUBIENDO", "ACELERANDO") and ganancia_actual >= 0.008 and retroceso:
                return self._close(t, price, "MOM_REVERSAL", pct=1.0)
            if t.mom_dir == "ACELERANDO" and ganancia_actual >= 0.005:
                return self._close(t, price, "MOM_REVERSAL", pct=1.0)

        return None

    def _close(self, t: Trade, price: float, reason: str, pct: float) -> Trade:
        qty_to_close    = t.qty_remaining * pct
        pnl             = self._calc_pnl(t.direction, t.entry_price, price, qty_to_close)
        t.pnl_usdt     += pnl
        t.fees_usdt    += ROUND_TRIP_FEE * t.entry_price * qty_to_close
        t.pnl_pct       = t.pnl_usdt / t.position_size * 100 if t.position_size else 0.0
        t.exit_price    = price
        t.exit_time     = time.time()
        t.exit_reason   = reason
        t.is_closed     = True
        t.qty_remaining = 0.0

        # Calcular quality_score al cierre (lazy import para evitar circular)
        try:
            from trading.stats_engine import compute_quality_score
            t.quality_score = compute_quality_score(
                entry_price = t.entry_price,
                exit_price  = t.exit_price,
                sl          = t.sl,
                tp3         = t.tp3,
                max_price   = t.max_price_seen,
                min_price   = t.min_price_seen,
                direction   = t.direction,
                pnl_pct     = t.pnl_pct,
            )
        except Exception:
            pass

        try:
            from scanner.diagnostics import diag as _d
            _d.add_trade_event(t.symbol, t.exit_reason or "CLOSE",
                               f"pnl={t.pnl_pct:+.2f}% @ {price:.4f}")
        except Exception:
            pass

        won = t.pnl_usdt > 0
        self.risk.update_after_close(t.pnl_usdt, won)
        self.risk.register_close(t.position_size, t.category)
        self.closed.append(t)

        try:
            st = self.risk.get_status()
            self.logger.log_close(
                trade         = t,
                capital       = st["capital"],
                daily_loss_pct= st["daily_loss_pct"],
                dd_pct        = st["drawdown_pct"],
                consec_loss   = st["consecutive_loss"],
            )
        except Exception:
            pass

        return t

    @staticmethod
    def _calc_pnl(direction: str, entry: float, exit_p: float, qty: float) -> float:
        """Retorna PnL neto en USDT descontando fees de Binance Futures (taker 0.10% round trip)."""
        if direction == "LONG":
            gross = (exit_p - entry) * qty
        else:
            gross = (entry - exit_p) * qty
        fee_usdt = ROUND_TRIP_FEE * entry * qty
        return gross - fee_usdt

    # ── Cierre de emergencia ───────────────────────────────────

    def close_all_at_market(self, exchange=None) -> int:
        """Cierra todas las posiciones abiertas al precio de mercado actual.
        Llamar en el finally block al detener el bot."""
        if not self.open:
            return 0
        n_closed = 0
        for symbol, trade in list(self.open.items()):
            price = trade.current_price
            if exchange is not None:
                try:
                    ticker = exchange.fetch_ticker(symbol)
                    price = float(
                        ticker.get("last") or
                        ticker.get("lastPrice") or
                        trade.current_price
                    )
                except Exception:
                    pass
            self._close(trade, price, reason="BOT_EXIT", pct=1.0)
            del self.open[symbol]
            n_closed += 1
        try:
            if os.path.exists(OPEN_TRADES_FILE):
                os.remove(OPEN_TRADES_FILE)
        except Exception:
            pass
        return n_closed

    # ── Estadisticas ──────────────────────────────────────────

    def get_performance(self) -> dict:
        if not self.closed:
            return {
                "total_trades" : 0,
                "win_rate"     : 0.0,
                "profit_factor": 0.0,
                "avg_hold_hours": 0.0,
                "jens_winners" : 0.0,
                "jens_losers"  : 0.0,
                "total_pnl_usdt": 0.0,
                "drawdown_pct" : 0.0,
                "ready_phase2" : False,
            }

        wins   = [t for t in self.closed if t.pnl_usdt > 0]
        loses  = [t for t in self.closed if t.pnl_usdt <= 0]
        total  = len(self.closed)

        win_rate      = len(wins) / total * 100
        sum_wins      = sum(t.pnl_usdt for t in wins)
        sum_loses     = abs(sum(t.pnl_usdt for t in loses))
        profit_factor = sum_wins / sum_loses if sum_loses > 0 else float("inf")
        avg_hold      = sum(t.hold_hours() for t in self.closed) / total

        j_winners = (sum(t.jens_score for t in wins)  / len(wins))  if wins  else 0.0
        j_losers  = (sum(t.jens_score for t in loses) / len(loses)) if loses else 0.0

        status = self.risk.get_status()

        ready = (
            win_rate      >= 55.0 and
            profit_factor >= 1.5  and
            status["drawdown_pct"] <= 10.0 and
            total >= 20
        )

        return {
            "total_trades"   : total,
            "win_rate"       : round(win_rate, 1),
            "profit_factor"  : round(profit_factor, 2),
            "avg_hold_hours" : round(avg_hold, 1),
            "jens_winners"   : round(j_winners, 1),
            "jens_losers"    : round(j_losers, 1),
            "total_pnl_usdt" : round(status["pnl_usdt"], 2),
            "drawdown_pct"   : round(status["drawdown_pct"], 2),
            "ready_phase2"   : ready,
        }

    def get_rejected_today(self) -> list:
        cutoff = time.time() - 86400
        return [r for r in self.rejected if r["ts"] > cutoff]
