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
    TP1_ATR_MULT,
    TP1_CLOSE_PCT,
    TP2_CLOSE_PCT,
    TP3_CLOSE_PCT,
    TRAILING_ACTIVATE_TP1,
    TRAILING_ATR_MULT,
    MAX_HOLD_HOURS_LONG,
    MAX_HOLD_HOURS_SHORT,
    ROUND_TRIP_FEE,
)


OPEN_TRADES_FILE  = "data/open_trades.json"
RISK_STATE_FILE   = "data/risk_state.json"   # S1-2: persistencia de estado de riesgo

# FIX FROZEN: si el precio de un trade lleva más de este tiempo sin actualizarse,
# se cierra al último precio conocido para evitar que llegue a BOT_EXIT con precio
# muy adverso acumulado. 300s = 5 minutos = 60 ciclos de price_updater (5s cada uno).
STALE_PRICE_TIMEOUT = 300.0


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
    trailing_stop   : float = 0.0
    trailing_active : bool  = False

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

    # Hold máximo por subtipo de pipeline (override de MAX_HOLD_HOURS_LONG/SHORT)
    # 0 = usar el valor global por defecto
    max_hold_hours_override: float = 0.0

    # P3-A: timestamp unix cuando expira la ventana de emergencia (0 = no activado)
    emergency_trailing_deadline: float = 0.0

    # FIX FROZEN: timestamp del último update de precio (0 = recién creado)
    # Si lleva más de STALE_PRICE_TIMEOUT segundos sin actualización, se fuerza cierre.
    price_update_ts: float = field(default_factory=time.time)

    # C2: TP dinámico por proximidad (Mejora C2)
    # Zona 0 = libre, 2 = break-even activado, 3 = trailing zona75, 4 = cierre forzado
    tp_din_zona          : int   = 0      # última zona evaluada
    tp_din_near_count    : int   = 0      # veces que precio entró en zona 75-90% y retrocedió
    tp_din_zone3_max     : float = 0.0    # precio extremo alcanzado en zona 3 (para trailing)
    tp_din_trailing_cb   : float = 0.0    # callback del trailing de zona 3 (0 = inactivo)

    # I5: ATR timeout — almacena ATR en el momento de apertura (para comparar en hold)
    # (atr_entry ya existe en el dataclass — se reutiliza)

    # I4: EV — p_tp1 estimada en apertura (actualizada por el calibrador si disponible)
    p_tp1_entrada        : float = 0.0    # probabilidad estimada de alcanzar TP1 al entrar

    # [FIX3] Counter de velas consecutivas con mom_dir COLAPSANDO/adverso.
    # Cierre por momentum solo se ejecuta cuando contador >= 2 (2 velas confirmadas).
    # Se resetea a 0 cuando mom_dir cambia a cualquier estado no adverso.
    contador_colapsando  : int   = 0

    # FIX sistema hibrido — 2026-04-07: trazabilidad pullback vs breakout
    signal_id        : str   = ""       # UUID5 reproducible por senal Heston
    system_type      : str   = ""       # "pullback" | "breakout" | ""
    entry_type       : str   = ""       # "market" | "stop_limit" | ""
    skew             : float = 0.0      # asimetria de la vela del shock
    activation_delay : float = 0.0      # velas hasta activacion (breakout)
    risk_factor      : float = 1.0      # 1.0 base | 1.5 premium

    # FIX sistema dual base+premium — 2026-04-07
    tier             : str   = ""       # "base" | "premium"
    quality_score    : int   = 0        # 0-3 score de calidad
    shock_duration_val: int  = 0        # velas consecutivas subiendo
    upper_wick_val   : float = 0.0      # (high - max(open,close)) / rango

    def hold_hours(self) -> float:
        ref = self.exit_time if self.is_closed else time.time()
        return (ref - self.entry_time) / 3600

    def unrealized_pnl(self) -> float:
        if self.direction == "LONG":
            return (self.current_price - self.entry_price) * self.qty_remaining
        return (self.entry_price - self.current_price) * self.qty_remaining


class PaperTrader:

    def __init__(
        self,
        risk_engine : RiskEngine,
        csv_path    : "str | None" = None,
        fresh_start : bool         = True,
    ):
        """
        fresh_start=True (por defecto):
          • No carga open_trades.json ni risk_state.json del run anterior.
          • Borra esos archivos para evitar re-carga accidental.
          • Desactiva la escritura de open_trades.json y risk_state.json
            durante la sesión — no tiene sentido persistir si nunca se lee.
          • Reinicia el RiskEngine a estado limpio (capital inicial, sin pausa).

          Por qué: si el bot estuvo caído X horas, los precios de las posiciones
          abiertas ya pueden haber caído por debajo del SL. Restaurarlas genera
          pérdidas garantizadas. Además, un consecutive_loss o trading_paused
          del run anterior bloquea el módulo desde el primer ciclo.

        fresh_start=False (legacy):
          • Comportamiento anterior: restaura estado completo entre sesiones.
          • Usar solo en backtests o ejecuciones continuas sin reinicios.
        """
        self._fresh_start  = fresh_start
        self.risk          = risk_engine
        self.open          : dict[str, Trade] = {}
        self.closed        : list[Trade]      = []
        self.rejected      : list[dict]       = []
        self._trades_cerrados_total : int     = 0   # Mejora E: contador para recalibración
        # csv_path permite que los tests usen un archivo temporal en lugar de
        # contaminar paper_trades.csv de producción con datos de test.
        self.logger        = TradeLogger(path=csv_path) if csv_path else TradeLogger()
        self._lock         = threading.RLock()
        self._pending_open : set[str]         = set()

        if fresh_start:
            self._reset_session()
        else:
            self._load_risk_state()
            self._load_open_trades()

    # ── Fresh-start: arranque limpio ─────────────────────────────

    def _reset_session(self) -> None:
        """
        Limpia TODO el estado operacional para empezar desde cero.
        Llamar SOLO en fresh_start=True.

        Acciones:
          1. Reinicia el RiskEngine (capital al valor inicial, sin pausa).
          2. Borra data/open_trades.json y data/risk_state.json del disco
             para evitar que otra instancia o un restart accidental los cargue.
          3. Loguea el evento en el panel de diagnóstico.
        """
        # 1. Reiniciar RiskEngine al estado inicial
        self.risk.reset()

        # 2. Borrar JSONs de sesiones anteriores
        for _path in (OPEN_TRADES_FILE, RISK_STATE_FILE):
            try:
                if os.path.exists(_path):
                    os.remove(_path)
            except Exception:
                pass

        # 3. Registrar en diagnóstico
        print("[PaperTrader] FRESH START — estado reiniciado, JSONs eliminados.")
        try:
            from scanner.diagnostics import diag as _d
            _d.add("INFO", "paper_trader", "STARTUP",
                   "FRESH START: sin herencia de sesión anterior")
        except Exception:
            pass

    # ── Persistencia de estado ────────────────────────────────────

    def _save_open_trades(self) -> None:
        if self._fresh_start:
            return   # fresh_start: sin persistencia entre sesiones
        try:
            os.makedirs("data", exist_ok=True)
            data = {sym: asdict(t) for sym, t in self.open.items()}
            with open(OPEN_TRADES_FILE, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"[PaperTrader] Error guardando trades: {e}")

    def _save_risk_state(self) -> None:
        """S1-2: Persistir estado critico de RiskEngine entre sesiones."""
        if self._fresh_start:
            return   # fresh_start: sin persistencia entre sesiones
        try:
            os.makedirs("data", exist_ok=True)
            state = {
                "capital"         : self.risk.capital,
                "capital_peak"    : self.risk.capital_peak,
                "trading_paused"  : self.risk.trading_paused,
                "pause_until_ts"  : getattr(self.risk, "pause_until_ts", 0.0),
                "daily_loss_usdt" : self.risk.daily_loss_usdt,
                "daily_reset_ts"  : self.risk.daily_reset_ts,
            }
            with open(RISK_STATE_FILE, "w") as f:
                json.dump(state, f, indent=2)
        except Exception as e:
            print(f"[PaperTrader] Error guardando risk state: {e}")

    def _load_risk_state(self) -> None:
        """S1-2: Restaurar estado critico de RiskEngine al arrancar."""
        if not os.path.exists(RISK_STATE_FILE):
            return
        try:
            with open(RISK_STATE_FILE) as f:
                state = json.load(f)
            self.risk.capital           = float(state.get("capital",          self.risk.capital))
            self.risk.capital_peak      = float(state.get("capital_peak",     self.risk.capital_peak))
            self.risk.trading_paused    = bool (state.get("trading_paused",   False))
            self.risk.daily_loss_usdt   = float(state.get("daily_loss_usdt",  0.0))
            self.risk.daily_reset_ts    = float(state.get("daily_reset_ts",   0.0))
            _put = float(state.get("pause_until_ts", 0.0))
            if hasattr(self.risk, "pause_until_ts"):
                self.risk.pause_until_ts = _put
            # consecutive_loss NUNCA se restaura: el CB cuenta racha dentro de la sesión.
            # Si hay pausa activa se restaura la pausa; al expirar el contador arranca en 0.
            self.risk.consecutive_loss = 0
            _pausa_activa = bool(state.get("trading_paused", False)) and time.time() < _put
            if _pausa_activa:
                self.risk.trading_paused = True
                mins_restantes = (_put - time.time()) / 60
                print(
                    f"[PaperTrader] Pausa activa restaurada — "
                    f"expira en {mins_restantes:.0f} min (consecutive_loss=0 al reanudar)"
                )
            else:
                self.risk.trading_paused = False
                self.risk.pause_reason   = ""
                self.risk.pause_until_ts = 0.0
        except Exception as e:
            print(f"[PaperTrader] Error cargando risk state: {e}")

    def _load_open_trades(self) -> None:
        if not os.path.exists(OPEN_TRADES_FILE):
            return
        try:
            with open(OPEN_TRADES_FILE) as f:
                data = json.load(f)
            total_restored_usdt = 0.0
            for sym, d in data.items():
                known = {k: v for k, v in d.items() if k in Trade.__dataclass_fields__}
                trade = Trade(**known)
                self.open[sym] = trade
                # P2-D: trailing_stop puede estar desactualizado tras restart
                # Recalcular desde max/min visto con ATR actual
                if trade.trailing_active and trade.atr_entry > 0:
                    if trade.direction == "LONG":
                        recalc = trade.max_price_seen - trade.atr_entry * TRAILING_ATR_MULT
                        trade.trailing_stop = recalc
                        # Si el trailing quedo por encima del precio, mover a breakeven
                        if trade.trailing_stop > trade.current_price:
                            trade.trailing_stop = trade.entry_price * (1 + ROUND_TRIP_FEE)
                    else:
                        recalc = trade.min_price_seen + trade.atr_entry * TRAILING_ATR_MULT
                        trade.trailing_stop = recalc
                        if trade.trailing_stop < trade.current_price:
                            trade.trailing_stop = trade.entry_price * (1 - ROUND_TRIP_FEE)
                # S1-6: resetear min/max_price_seen si cruzaron el SL antes del restart
                # para evitar cierres falsos inmediatos en el primer update_all()
                if trade.direction == "LONG":
                    if trade.min_price_seen <= trade.sl:
                        trade.min_price_seen = trade.current_price
                elif trade.direction == "SHORT":
                    if trade.max_price_seen >= trade.sl:
                        trade.max_price_seen = trade.current_price

                self.risk.register_open(trade.position_size, trade.category)
                total_restored_usdt += trade.position_size

            # S1-5: Reconciliar capital_deployed con la suma real de posiciones abiertas
            # register_open() ya sumó cada position_size — pero puede haber discrepancia
            # si el estado de riesgo se restauró con un valor distinto. Forzar sincronía.
            self.risk.capital_deployed = total_restored_usdt

            if total_restored_usdt >= self.risk.capital:
                print(
                    f"[PaperTrader] Aviso: capital desplegado "
                    f"(${total_restored_usdt:.0f}) >= capital sesion "
                    f"(${self.risk.capital:.0f}). Verifica la configuracion."
                )

            print(
                f"[PaperTrader] {len(self.open)} trades restaurados "
                f"(${total_restored_usdt:.0f} USDT desplegados)."
            )
        except Exception as e:
            print(f"[PaperTrader] Error cargando trades: {e}")

    # ── Procesar senal del scanner ────────────────────────────

    # ── Validación de señal del scanner ──────────────────────────
    _CAMPOS_REQUERIDOS = [
        "symbol", "score", "buy_ratio", "atr_last", "price", "mom_dir", "signal",
    ]

    @staticmethod
    def _validar_scanner_row(row: dict) -> "tuple[bool, str]":
        """
        [FIX_ADICIONAL] Valida que la señal tenga campos y rangos correctos.
        Evita crashes silenciosos por None o valores fuera de rango.
        """
        for campo in PaperTrader._CAMPOS_REQUERIDOS:
            if campo not in row:
                return False, f"campo_faltante:{campo}"
            if row[campo] is None:
                return False, f"campo_none:{campo}"
        try:
            if not (0 <= float(row["score"]) <= 100):
                return False, f"score_fuera_de_rango:{row['score']}"
            if not (0 <= float(row["buy_ratio"]) <= 1):
                return False, f"buy_ratio_invalido:{row['buy_ratio']}"
            if float(row["atr_last"]) < 0:
                return False, f"atr_invalido:{row['atr_last']}"
            if float(row["price"]) <= 0:
                return False, f"price_invalido:{row['price']}"
        except (TypeError, ValueError) as e:
            return False, f"conversion_error:{e}"
        return True, "ok"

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
        # [FIX_ADICIONAL] Validar campos requeridos antes de procesar
        _valido, _razon = self._validar_scanner_row(scanner_row)
        if not _valido:
            import logging as _logging
            _logging.getLogger(__name__).warning(
                "[VALIDACION] Señal rechazada por datos inválidos: %s | symbol=%s",
                _razon, scanner_row.get("symbol", "?"),
            )
            return {"opened": False, "reason": f"scanner_row invalido: {_razon}"}

        # S2-5: normalizar a formato canónico spot /USDT para que coincida
        # con las claves de live_prices (evita trades congelados por mismatch /USDT:USDT vs /USDT)
        symbol = scanner_row.get("symbol", "")
        if "/USDT:USDT" in symbol:
            symbol = symbol.replace("/USDT:USDT", "/USDT")
            scanner_row = dict(scanner_row)
            scanner_row["symbol"] = symbol

        with self._lock:
            # No abrir si ya hay posicion en este simbolo
            if symbol in self.open:
                _reason = "Posicion ya abierta"
                self.rejected.append({
                    "symbol": symbol,
                    "reason": _reason,
                    "signal": scanner_row.get("signal", ""),
                    "ts"    : time.time(),
                })
                try:
                    from scanner.diagnostics import diag as _d
                    _d.add_rejection(symbol, _reason, scanner_row.get("signal", ""))
                except Exception:
                    pass
                return {"opened": False, "reason": _reason}
            # S2-4: bloquear si otro thread ya está evaluando el mismo símbolo
            # para evitar que dos threads pasen el check 'symbol in self.open'
            # simultáneamente y ambos llamen a evaluate_entry() + abran un trade.
            if symbol in self._pending_open:
                return {"opened": False, "reason": "Evaluacion en curso (dedup)"}
            self._pending_open.add(symbol)

        try:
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
        finally:
            # S2-4: siempre liberar la reserva, tanto si evaluate_entry lanza excepción
            # como si el trade se rechaza — solo se mantiene hasta la apertura real.
            with self._lock:
                self._pending_open.discard(symbol)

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
            mom_dir                 = scanner_row.get("mom_dir", "NEUTRAL"),
            signal_price            = float(scanner_row.get("price", eval_r["entry"])),
            max_price_seen          = eval_r["entry"],
            min_price_seen          = eval_r["entry"],
            max_hold_hours_override = eval_r.get("max_hold_hours_override", 0.0),
            p_tp1_entrada           = float(eval_r.get("p_tp1", 0.0)),
        )

        # FIX sistema hibrido — 2026-04-07: copiar campos de trazabilidad
        trade.signal_id        = str(scanner_row.get("signal_id",        ""))
        trade.system_type      = str(scanner_row.get("system_type",      ""))
        trade.entry_type       = str(scanner_row.get("entry_type",       ""))
        trade.skew             = float(scanner_row.get("skew",            0.0))
        trade.activation_delay = float(scanner_row.get("activation_delay", 0.0))
        trade.risk_factor      = float(scanner_row.get("risk_factor",     1.0))
        # FIX sistema dual base+premium — 2026-04-07
        trade.tier              = str(scanner_row.get("tier",              ""))
        trade.quality_score     = int(scanner_row.get("quality_score",     0))
        trade.shock_duration_val = int(scanner_row.get("shock_duration",   0))
        trade.upper_wick_val    = float(scanner_row.get("upper_wick",      0.0))

        # FIX SL/TP override Heston normalizado — 2026-04-05
        # Log de variables normalizadas cuando el trade viene del pipeline Heston.
        if scanner_row.get("pipeline") == "COMMODITY_HESTON":
            import logging as _log_ht
            _ht_log = _log_ht.getLogger(__name__)
            _ht_log.info(
                "[%s] COMMODITY_HESTON %s  v_norm=%.2f  F_norm=%.3f  "
                "SL=%s%%  TP1=%s%%  RR=%.2fx  P(TP)=%.2f",
                scanner_row.get("symbol", "?"),
                eval_r.get("direction", "?"),
                scanner_row.get("v_norm_actual", 0.0),
                scanner_row.get("F_norm", 0.0),
                scanner_row.get("sl_pct",  "?"),
                scanner_row.get("tp1_pct", "?"),
                scanner_row.get("rr",  0.0),
                scanner_row.get("prob_tp", 0.0),
            )

        # FIX ODE log — 2026-04-03: almacenar métricas G* para CSV
        _d_ode = eval_r["direction"]
        try:
            trade.ode_G_star = float(scanner_row.get(
                "ode_G_long" if _d_ode == "LONG" else "ode_G_short", 0.0))
            trade.ode_sizing = float(eval_r.get("ode_sizing", 1.0))
            trade.ode_C0     = float(scanner_row.get("ode_C0",    0.0))
            trade.ode_sigma  = float(scanner_row.get("ode_sigma", 1.0))
            trade.ode_R0     = float(scanner_row.get("ode_R0",    0.5))
        except Exception:
            pass
        try:
            # FIX bar timestamp — 2026-04-05: hora UTC de la vela (no wall-clock)
            _bar_ts = scanner_row.get("bar_ts")
            trade.bar_utc_hour = int(_bar_ts.hour) if _bar_ts is not None else -1
        except Exception:
            trade.bar_utc_hour = -1

        # FIX EWS log — 2026-04-03: almacenar EWS para CSV
        try:
            trade.ews_Phi      = float(eval_r.get("ews_Phi",       0.0))
            trade.ews_AR1      = float(scanner_row.get("ews_AR1",      0.0))
            trade.ews_VarRatio = float(scanner_row.get("ews_VarRatio", 1.0))
            trade.ews_Skewness = float(scanner_row.get("ews_Skewness", 0.0))
            trade.ews_signal   = str(scanner_row.get("ews_signal",     "NEUTRAL"))
        except Exception:
            pass

        with self._lock:
            # Re-verificar: otro thread pudo haber abierto el mismo símbolo
            # mientras evaluate_entry() corría sin lock (TOCTOU fix)
            if symbol in self.open:
                return {"opened": False, "reason": "Posicion ya abierta (race condition)"}
            # FIX: re-check n_open_trades bajo el lock para evitar race condition
            # donde dos threads pasan el check de evaluate_entry antes de que
            # register_open incremente el contador.
            import trading.risk_engine as _re_mod
            _max_din = self.risk._calcular_max_trades_dinamico()
            if self.risk.n_open_trades >= _max_din:
                return {"opened": False,
                        "reason": f"Max trades dinámico ({_max_din}) — race condition"}
            self.open[symbol] = trade
            self._save_open_trades()
            # register_open dentro del lock para que n_open_trades y self.open
            # sean siempre consistentes (ningún thread puede ver n < len(open))
            self.risk.register_open(eval_r["position_size"], eval_r["category"])
        try:
            from scanner.diagnostics import diag as _d
            _d.add_approval(symbol)
            _d.add_trade_event(symbol, "OPEN",
                               f"{eval_r['direction']} @ {eval_r['entry']:.4f}")
        except Exception:
            pass

        try:
            _phase = ""  # FIX market_phase — 2026-04-03
            try:
                from scanner.momentum_scanner import _current_market_phase as _phase  # FIX market_phase — 2026-04-03
            except Exception:
                pass
            self.logger.log_open(trade, self.risk.get_status()["capital"], phase=_phase)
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
                # FIX FROZEN: si el precio lleva >STALE_PRICE_TIMEOUT sin actualizarse,
                # cerrar al último precio conocido para evitar BOT_EXIT con pérdida enorme.
                stale_secs = time.time() - trade.price_update_ts
                if stale_secs > STALE_PRICE_TIMEOUT and trade.current_price > 0:
                    try:
                        from scanner.diagnostics import diag as _d
                        _d.add("WARNING", trade.symbol, "FROZEN",
                               f"Precio no actualizado {stale_secs:.0f}s — cerrando STALE_EXIT")
                    except Exception:
                        pass
                    result = self._close(trade, trade.current_price, "STALE_EXIT", pct=1.0)
                    closed_now.append(result)
                    with self._lock:
                        if symbol in self.open:
                            self.open.pop(symbol)
                            self.risk.n_open_trades = max(0, self.risk.n_open_trades - 1)
                        self._save_open_trades()
                continue  # sin precio en este ciclo → saltar (o ya cerrado)
            trade.current_price  = price
            trade.price_update_ts = time.time()

            # Actualizar máximo/mínimo visto (ambas direcciones siempre)
            trade.max_price_seen = max(trade.max_price_seen, price)
            trade.min_price_seen = min(trade.min_price_seen, price)

            # Actualizar mom_dir desde live_data si está disponible.
            # live_data tiene claves en formato FUTURES (/USDT:USDT), pero self.open
            # usa SPOT (/USDT) — normalizar antes del lookup.
            if live_data is not None:
                _ld_key = (symbol if symbol in live_data
                           else symbol.replace("/USDT", "/USDT:USDT")
                                if "/USDT:USDT" not in symbol
                                else symbol.replace("/USDT:USDT", "/USDT"))
            if live_data is not None and _ld_key in live_data:
                new_mom = live_data[_ld_key].get("mom_dir", trade.mom_dir)
                if new_mom != trade.mom_dir:
                    trade.mom_dir_history.append(trade.mom_dir)
                    trade.mom_dir = new_mom

            # ATR trailing — solo ajusta si ya activo (activado tras TP1 en _check_trade)
            # P1-A + P3-C: trailing basado en ATR desde el max/min visto, no porcentaje fijo
            if trade.trailing_active and trade.atr_entry > 0:
                if trade.direction == "LONG":
                    new_trail = trade.max_price_seen - trade.atr_entry * TRAILING_ATR_MULT
                    if new_trail > trade.trailing_stop:
                        trade.trailing_stop = new_trail
                elif trade.direction == "SHORT":
                    new_trail = trade.min_price_seen + trade.atr_entry * TRAILING_ATR_MULT
                    if trade.trailing_stop <= 0 or new_trail < trade.trailing_stop:
                        trade.trailing_stop = new_trail

            try:
                result = self._check_trade(trade, price)
            except Exception as _e:
                import logging as _log
                _log.getLogger(__name__).error(
                    "update_all: _check_trade falló para %s: %s", symbol, _e, exc_info=True
                )
                result = None
            if result:
                closed_now.append(result)
                with self._lock:
                    if symbol in self.open:   # P2-C: guard contra double-pop
                        self.open.pop(symbol)
                        self.risk.n_open_trades = max(0, self.risk.n_open_trades - 1)
                    self._save_open_trades()

        # P3-B: persistir estado en cada ciclo (no solo al abrir/cerrar)
        with self._lock:
            self._save_open_trades()
        return closed_now

    def _check_trade(self, t: Trade, price: float) -> "Optional[Trade]":
        """
        Verificar condiciones de salida en orden de prioridad.
        LeBeau Chandelier: trailing que solo se mueve a favor.

        P2-B: usa max_price_seen / min_price_seen para detectar SL/TP intracandle
              (actualizados en update_all() antes de llamar a este metodo).
        """
        d  = t.direction
        hi = t.max_price_seen   # P2-B: max precio visto desde entrada
        lo = t.min_price_seen   # P2-B: min precio visto desde entrada

        # 1. Stop Loss — detectar via hi/lo, cerrar al peor precio real (gap incluido)
        if d == "LONG" and lo <= t.sl:
            return self._close(t, min(price, t.sl), "SL", pct=1.0)
        if d == "SHORT" and hi >= t.sl:
            return self._close(t, max(price, t.sl), "SL", pct=1.0)

        # 2. Max tiempo (override por subtipo de pipeline)
        _default_max_h = MAX_HOLD_HOURS_LONG if d == "LONG" else MAX_HOLD_HOURS_SHORT
        max_h = t.max_hold_hours_override if t.max_hold_hours_override > 0 else _default_max_h
        if t.hold_hours() >= max_h:
            # P3-A: si hay ganancia, activar trailing de emergencia 30 min
            if t.unrealized_pnl() > 0:
                if t.emergency_trailing_deadline == 0.0:
                    # Primera vez: activar trailing ajustado (0.5xATR) y dar 30 min
                    t.emergency_trailing_deadline = time.time() + 1800
                    t.trailing_active = True
                    if t.atr_entry > 0:
                        if d == "LONG":
                            tight = t.max_price_seen - t.atr_entry * 0.5
                            t.trailing_stop = max(t.trailing_stop, tight)
                        else:
                            tight = t.min_price_seen + t.atr_entry * 0.5
                            t.trailing_stop = (
                                min(t.trailing_stop, tight) if t.trailing_stop > 0 else tight
                            )
                elif time.time() >= t.emergency_trailing_deadline:
                    return self._close(t, price, "MAX_TIME", pct=1.0)
                # dentro del plazo: el trailing cerrara cuando corresponda
            else:
                return self._close(t, price, "MAX_TIME", pct=1.0)

        # 2.5. Salida por falta de progreso hacia TP1 — evita esperar 2h hasta el SL
        # Si en 45 min el precio no avanzó ≥25% del camino a TP1 → entrada fallida, salir
        if not t.tp1_hit:
            _hold_min = (time.time() - t.entry_time) / 60
            if _hold_min >= 45:
                _entry    = t.entry_price
                _tp1      = t.tp1
                if d == "LONG":
                    _tp1_dist = _tp1 - _entry
                    _progreso = (price - _entry) / _tp1_dist if _tp1_dist > 0 else 0.0
                else:
                    _tp1_dist = _entry - _tp1
                    _progreso = (_entry - price) / _tp1_dist if _tp1_dist > 0 else 0.0
                if _progreso < 0.25:
                    return self._close(t, price, "NO_PROGRESS", pct=1.0)

        # 3. TP1 — detectar via hi/lo, cerrar parcial al nivel TP1
        tp1_hit = (
            (d == "LONG"  and hi >= t.tp1 and not t.tp1_hit) or
            (d == "SHORT" and lo <= t.tp1 and not t.tp1_hit)
        )
        if tp1_hit:
            tp1_exit        = t.tp1
            t.tp1_hit       = True
            closed_qty      = t.qty * TP1_CLOSE_PCT
            t.qty_remaining -= closed_qty
            pnl             = self._calc_pnl(d, t.entry_price, tp1_exit, closed_qty)
            fees_tp1        = ROUND_TRIP_FEE * t.entry_price * closed_qty
            t.pnl_usdt     += pnl
            t.fees_usdt    += fees_tp1
            # Fix A+B: actualizar capital y capital_deployed inmediatamente con el delta TP1
            pnl_tp1_neto = pnl - fees_tp1
            self.risk.update_partial_close(pnl_tp1_neto)
            self.risk.register_partial_close(fraccion=TP1_CLOSE_PCT)
            # REVERT BT8 — 2026-04-03: trailing activa inmediatamente tras TP1
            if TRAILING_ACTIVATE_TP1:
                t.trailing_active = True
            # P2-A: mover SL a breakeven (entry + fees round-trip) tras TP1
            if d == "LONG":
                t.sl = t.entry_price * (1 + ROUND_TRIP_FEE)
                t.min_price_seen = price  # FIX trailing tp1_hit — 2026-04-03: reset min_seen para evitar SL falso tras BE
            else:
                t.sl = t.entry_price * (1 - ROUND_TRIP_FEE)
                t.max_price_seen = price  # FIX trailing tp1_hit — 2026-04-03: reset max_seen para evitar SL falso tras BE
            # S2-2: registrar cierre parcial en CSV
            try:
                st = self.risk.get_status()
                self.logger.log_partial(
                    trade=t, event="PARTIAL_TP1",
                    exit_price=tp1_exit, qty_closed=closed_qty,
                    partial_pnl=pnl, partial_fees=fees_tp1,
                    capital=st["capital"],
                )
            except Exception:
                pass

        # 4. TP2 — detectar via hi/lo, cerrar parcial al nivel TP2
        tp2_hit = t.tp1_hit and not t.tp2_hit and (
            (d == "LONG"  and hi >= t.tp2) or
            (d == "SHORT" and lo <= t.tp2)
        )
        if tp2_hit:
            tp2_exit        = t.tp2
            t.tp2_hit       = True
            closed_qty      = t.qty * TP2_CLOSE_PCT   # BUG FIX: % del qty TOTAL original, no del remanente
            t.qty_remaining -= closed_qty
            pnl             = self._calc_pnl(d, t.entry_price, tp2_exit, closed_qty)
            fees_tp2        = ROUND_TRIP_FEE * t.entry_price * closed_qty
            t.pnl_usdt     += pnl
            t.fees_usdt    += fees_tp2
            # Fix A+B: actualizar capital y capital_deployed inmediatamente con el delta TP2
            pnl_tp2_neto = pnl - fees_tp2
            self.risk.update_partial_close(pnl_tp2_neto)
            self.risk.register_partial_close(fraccion=TP2_CLOSE_PCT)
            # S2-2: registrar cierre parcial en CSV
            try:
                st = self.risk.get_status()
                self.logger.log_partial(
                    trade=t, event="PARTIAL_TP2",
                    exit_price=tp2_exit, qty_closed=closed_qty,
                    partial_pnl=pnl, partial_fees=fees_tp2,
                    capital=st["capital"],
                )
            except Exception:
                pass

        # 5. TP3 — detectar via hi/lo, cierra todo al nivel TP3
        tp3_hit = t.tp2_hit and (
            (d == "LONG"  and hi >= t.tp3) or
            (d == "SHORT" and lo <= t.tp3)
        )
        if tp3_hit:
            return self._close(t, t.tp3, "TP3", pct=1.0)

        # 6. Trailing Stop — verificar contra precio actual
        if t.trailing_active:
            if d == "LONG"  and price <= t.trailing_stop:
                return self._close(t, price, "TRAILING", pct=1.0)
            if d == "SHORT" and price >= t.trailing_stop:
                return self._close(t, price, "TRAILING", pct=1.0)

        # 7. Salida por momentum reverso — solo si hay ganancia mínima
        # [FIX3] Requiere 2 velas consecutivas en estado adverso antes de cerrar.
        # Evita cierres por ruido de mercado (retroceso de -0.8% en una sola vela).
        # Umbrales dinámicos basados en ATR del trade para ser relativos a TP1.
        entry   = t.entry_price
        atr_rel = t.atr_entry / entry if entry > 0 and t.atr_entry > 0 else 0.0
        # umbral_tp1: ganancia equivalente a ~80% del camino a TP1 (activa protección breakeven)
        _tp1_equiv  = TP1_ATR_MULT * atr_rel * 0.80   # 80% del TP1 → da margen antes de salir
        _mom_rev_colapsando = max(0.010, min(_tp1_equiv, 0.030))   # entre 1.0% y 3.0%
        _mom_rev_bajando    = max(0.015, min(_tp1_equiv * 1.5, 0.040))  # algo por encima del TP1
        # FIX _retroceso_min: dinámico basado en ATR para que en tokens volátiles (ATR 3-5%)
        # no se salga por ruido de 0.7%. Mínimo 1.5% fijo + 1.0×ATR_rel para tokens
        # más volátiles. Ej: ATR=3% → retroceso_min=4.5%; ATR=0.5% → retroceso_min=2.0%.
        _retroceso_min = max(0.015, atr_rel * 1.0)
        if d == "LONG":
            _mom_adverso = t.mom_dir in ("BAJANDO", "COLAPSANDO")
        else:
            _mom_adverso = t.mom_dir in ("SUBIENDO", "ACELERANDO")

        # [FIX3] Actualizar counter de velas adversas consecutivas
        if _mom_adverso:
            t.contador_colapsando += 1
            import logging as _logging
            _logging.getLogger(__name__).info(
                "[FIX3] %s contador_colapsando=%d/2 mom_dir=%s",
                t.symbol, t.contador_colapsando, t.mom_dir,
            )
        else:
            t.contador_colapsando = 0  # reset si mom_dir deja de ser adverso

        _colapsando_confirmado = t.contador_colapsando >= 2

        if d == "LONG":
            ganancia_actual = (price - entry) / entry
            ganancia_maxima = (t.max_price_seen - entry) / entry
            retroceso       = (
                ganancia_maxima > 0 and
                (t.max_price_seen - price) / t.max_price_seen >= _retroceso_min
            )
            if (_colapsando_confirmado and
                    t.mom_dir in ("BAJANDO", "COLAPSANDO") and
                    ganancia_actual >= _mom_rev_bajando and retroceso):
                return self._close(t, price, "MOM_REVERSAL", pct=1.0)
            if (_colapsando_confirmado and
                    t.mom_dir == "COLAPSANDO" and
                    ganancia_actual >= _mom_rev_colapsando):
                return self._close(t, price, "MOM_REVERSAL", pct=1.0)
        elif d == "SHORT":
            ganancia_actual = (entry - price) / entry
            ganancia_maxima = (entry - t.min_price_seen) / entry
            retroceso       = (
                ganancia_maxima > 0 and
                (price - t.min_price_seen) / t.min_price_seen >= _retroceso_min
            )
            if (_colapsando_confirmado and
                    t.mom_dir in ("SUBIENDO", "ACELERANDO") and
                    ganancia_actual >= _mom_rev_bajando and retroceso):
                return self._close(t, price, "MOM_REVERSAL", pct=1.0)
            if (_colapsando_confirmado and
                    t.mom_dir == "ACELERANDO" and
                    ganancia_actual >= _mom_rev_colapsando):
                return self._close(t, price, "MOM_REVERSAL", pct=1.0)

        # C2: TP dinámico por proximidad — ejecutar ANTES de retornar None
        # Solo aplica si TP1 aún no fue tocado (post-TP1 ya tiene trailing y BE activos)
        if not t.tp1_hit:
            tp_din_result = self._evaluar_tp_dinamico(t, price)
            if tp_din_result is not None:
                return tp_din_result

        # I4: EV en tiempo real — calcular si vale la pena esperar
        if t.tp1_hit and not t.tp2_hit and t.p_tp1_entrada > 0:
            ev_result = self._debe_cerrar_por_ev(t, price)
            if ev_result is not None:
                return ev_result

        # I5: ATR timeout — cerrar si el ATR colapsó y el trade se volvió estéril
        atr_timeout = self._check_atr_timeout(t, price)
        if atr_timeout is not None:
            return atr_timeout

        return None

    # ── C2: TP dinámico por proximidad ───────────────────────────

    def _evaluar_tp_dinamico(self, t: Trade, price: float) -> "Optional[Trade]":
        """
        C2: Sistema de zonas progresivas para gestionar near-miss reversals.
        Solo actúa sobre la posición PRE-TP1.
        Retorna Trade cerrado si debe cerrarse, None si debe continuar.
        """
        entry = t.entry_price
        tp1   = t.tp1
        d     = t.direction

        # Calcular % del camino recorrido hacia TP1
        if d == "LONG":
            dist_total     = tp1 - entry
            dist_recorrida = price - entry
        else:
            dist_total     = entry - tp1
            dist_recorrida = entry - price

        if dist_total <= 0:
            return None   # TP1 por debajo del entry — datos inconsistentes, no actuar

        pct_recorrido = dist_recorrida / dist_total

        import logging as _log
        _logger = _log.getLogger(__name__)

        # ZONA 1: 0-50% — libre, no hacer nada
        if pct_recorrido < 0.50:
            t.tp_din_zona = 1
            return None

        # ZONA 2: 50-75% — mover SL a break-even si aún no lo está
        if pct_recorrido < 0.75:
            t.tp_din_zona = 2
            be_price = (
                entry * (1 + ROUND_TRIP_FEE) if d == "LONG"
                else entry * (1 - ROUND_TRIP_FEE)
            )
            sl_en_perdida = (d == "LONG" and t.sl < be_price) or (d == "SHORT" and t.sl > be_price)
            if sl_en_perdida:
                t.sl = be_price
                if d == "LONG":                   # FIX trailing tp1_hit — 2026-04-03
                    t.min_price_seen = price       # FIX trailing tp1_hit — 2026-04-03: reset min_seen tras BE
                else:                             # FIX trailing tp1_hit — 2026-04-03
                    t.max_price_seen = price       # FIX trailing tp1_hit — 2026-04-03: reset max_seen tras BE
                _logger.info(
                    "[TP_DIN] %s zona2 SL→break-even %.6f pct=%.0f%%",
                    t.symbol, be_price, pct_recorrido * 100
                )
            return None

        # ZONA 3: 75-90% — evaluar señales de reversión y activar trailing ajustado
        if pct_recorrido < 0.90:
            t.tp_din_zona = 3

            # Actualizar precio extremo en zona 3
            if d == "LONG":
                if t.tp_din_zone3_max < price:
                    t.tp_din_zone3_max = price
                # Contar retrocesos desde zona 3 (precio bajó > 0.3% desde el máximo)
                if t.tp_din_zone3_max > 0:
                    retroceso_zona3 = (t.tp_din_zone3_max - price) / t.tp_din_zone3_max
                    if retroceso_zona3 > 0.003:
                        t.tp_din_near_count += 1
                        t.tp_din_zone3_max   = price   # reset tras contar
            else:
                if t.tp_din_zone3_max == 0.0 or price < t.tp_din_zone3_max:
                    t.tp_din_zone3_max = price
                if t.tp_din_zone3_max > 0:
                    retroceso_zona3 = (price - t.tp_din_zone3_max) / t.tp_din_zone3_max
                    if retroceso_zona3 > 0.003:
                        t.tp_din_near_count += 1
                        t.tp_din_zone3_max   = price

            # Señales de reversión: mom_dir bajista, volumen agotado, o 2+ retrocesos
            mom_negativo = (
                (d == "LONG"  and t.mom_dir in ("BAJANDO", "COLAPSANDO")) or
                (d == "SHORT" and t.mom_dir in ("SUBIENDO", "ACELERANDO"))
            )
            if mom_negativo or t.tp_din_near_count >= 2:
                _logger.info(
                    "[TP_DIN] %s zona3 CIERRE mom=%s near_count=%d pct=%.0f%%",
                    t.symbol, t.mom_dir, t.tp_din_near_count, pct_recorrido * 100
                )
                return self._close(
                    t, price,
                    f"TP_DIN_Z3 mom={t.mom_dir} near={t.tp_din_near_count}",
                    pct=1.0
                )

            # Sin señales negativas: activar trailing ajustado (0.05%)
            if t.tp_din_trailing_cb == 0.0:
                t.tp_din_trailing_cb = 0.0005
                _logger.debug(
                    "[TP_DIN] %s zona3 trailing activado cb=0.05%% pct=%.0f%%",
                    t.symbol, pct_recorrido * 100
                )

            # Verificar trailing de zona 3
            if t.tp_din_trailing_cb > 0 and t.tp_din_zone3_max > 0:
                if d == "LONG":
                    umbral_trailing = t.tp_din_zone3_max * (1 - t.tp_din_trailing_cb)
                    if price <= umbral_trailing:
                        _logger.info(
                            "[TP_DIN] %s zona3 trailing hit price=%.6f umbral=%.6f",
                            t.symbol, price, umbral_trailing
                        )
                        return self._close(t, price, "TP_DIN_Z3_TRAIL", pct=1.0)
                else:
                    umbral_trailing = t.tp_din_zone3_max * (1 + t.tp_din_trailing_cb)
                    if price >= umbral_trailing:
                        _logger.info(
                            "[TP_DIN] %s zona3 trailing hit price=%.6f umbral=%.6f",
                            t.symbol, price, umbral_trailing
                        )
                        return self._close(t, price, "TP_DIN_Z3_TRAIL", pct=1.0)

            return None

        # ZONA 4: 90%+ — cierre siempre sin excepción
        t.tp_din_zona = 4
        _logger.info(
            "[TP_DIN] %s zona4 CIERRE_FORZADO pct=%.1f%%",
            t.symbol, pct_recorrido * 100
        )
        return self._close(t, price, f"TP_DIN_Z4 pct={pct_recorrido:.1%}", pct=1.0)

    # ── I4: EV en tiempo real ─────────────────────────────────────

    def _debe_cerrar_por_ev(self, t: Trade, price: float) -> "Optional[Trade]":
        """
        I4: Cierra si EV(cerrar ahora) > EV(esperar TP2) con ganancia actual positiva.
        Solo actúa entre TP1 y TP2 para no interferir con TP1 ni TP3.
        """
        import logging as _log
        _logger = _log.getLogger(__name__)

        entry  = t.entry_price
        d      = t.direction

        if d == "LONG":
            ganancia_actual = (price - entry) * t.qty_remaining
            ganancia_tp     = (t.tp2   - entry) * t.qty_remaining
            perdida_sl      = (entry   - t.sl)  * t.qty_remaining
        else:
            ganancia_actual = (entry  - price) * t.qty_remaining
            ganancia_tp     = (entry  - t.tp2) * t.qty_remaining
            perdida_sl      = (t.sl   - entry) * t.qty_remaining

        if ganancia_actual <= 0:
            return None   # nunca salir con pérdida por EV

        p_tp = t.p_tp1_entrada   # p_tp1 es aproximación razonable para p_tp2
        ev_cerrar  = ganancia_actual
        ev_esperar = p_tp * ganancia_tp - (1 - p_tp) * perdida_sl

        if ev_cerrar > ev_esperar:
            _logger.info(
                "[EV] %s EV_cerrar=%.4f > EV_esperar=%.4f → cierre anticipado",
                t.symbol, ev_cerrar, ev_esperar
            )
            return self._close(
                t, price,
                f"EV_SUPERIOR ev_c={ev_cerrar:.3f}>ev_e={ev_esperar:.3f}",
                pct=1.0
            )
        return None

    # ── I5: ATR timeout adaptativo ────────────────────────────────

    def _check_atr_timeout(self, t: Trade, price: float) -> "Optional[Trade]":
        """
        I5: Cierra si el ATR cayó > 60% vs entrada y llevamos > 30 minutos en el trade.
        Un ATR colapsado indica que el token dejó de moverse — el trade se volvió estéril.
        """
        if t.atr_entry <= 0:
            return None

        # Estimar ATR actual como ATR relativo al precio actual (usando max/min window reciente)
        # Approximación: ATR_actual ≈ (max_price_seen - min_price_seen) / 2 durante el hold
        hold_range = t.max_price_seen - t.min_price_seen
        if hold_range <= 0 or price <= 0:
            return None

        # Normalizar por precio para comparabilidad
        atr_actual_est = hold_range / 2.0
        ratio_atr      = atr_actual_est / t.atr_entry
        tiempo_hold    = time.time() - t.entry_time

        if ratio_atr < 0.40 and tiempo_hold > 1800:   # 30 minutos
            import logging as _log
            _log.getLogger(__name__).info(
                "[I5_ATR] %s ATR_colapsado ratio=%.2f hold=%.0fmin → cierre",
                t.symbol, ratio_atr, tiempo_hold / 60
            )
            return self._close(
                t, price,
                f"ATR_TIMEOUT ratio={ratio_atr:.2f} hold={tiempo_hold/60:.0f}min",
                pct=1.0
            )
        return None

    def _close(self, t: Trade, price: float, reason: str, pct: float) -> Trade:
        qty_to_close     = t.qty_remaining * pct
        pnl              = self._calc_pnl(t.direction, t.entry_price, price, qty_to_close)
        fees_final       = ROUND_TRIP_FEE * t.entry_price * qty_to_close
        pnl_final_neto   = pnl - fees_final   # Fix A: delta del cierre final (sin TP1/TP2)
        t.pnl_usdt      += pnl
        t.fees_usdt     += fees_final
        t.pnl_pct        = t.pnl_usdt / t.position_size * 100 if t.position_size else 0.0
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

        # Gate 6.5 (Markov): registrar último resultado por par para el próximo trade
        try:
            _sym_clean = (t.symbol.replace("/USDT:USDT", "")
                                  .replace("/USDT", "")
                                  .replace("USDT", "") + "USDT")
            if not hasattr(self, "_last_result"):
                self._last_result = {}
            self._last_result[_sym_clean] = "WIN" if won else "LOSS"
            self.risk._last_result = self._last_result
        except Exception:
            pass

        # Fix A: pasar solo el delta del cierre final (TP1/TP2 ya sumaron a capital)
        self.risk.update_after_close(pnl_final_neto, won)
        self.risk.register_close(t.position_size, t.category)
        self.closed.append(t)

        try:
            _phase = ""  # FIX market_phase — 2026-04-03
            try:
                from scanner.momentum_scanner import _current_market_phase as _phase  # FIX market_phase — 2026-04-03
            except Exception:
                pass
            st = self.risk.get_status()
            self.logger.log_close(
                trade         = t,
                capital       = st["capital"],
                daily_loss_pct= st["daily_loss_pct"],
                dd_pct        = st["drawdown_pct"],
                consec_loss   = st["consecutive_loss"],
                phase         = _phase,  # FIX market_phase — 2026-04-03
            )
        except Exception as _log_err:
            import logging as _logging
            _logging.getLogger(__name__).warning(
                "[LOGGER] Error escribiendo trade en CSV: %s: %s",
                type(_log_err).__name__, _log_err,
            )

        # Kelly Dinámico: registrar resultado para actualizar estimaciones futuras
        try:
            from trading.kelly_optimizer import record_trade as _kelly_record
            _risk_pct = t.risk_usdt / (self.risk.capital_initial or 1) * 100
            _kelly_record(
                signal_type = t.signal_type,
                pnl_pct     = t.pnl_pct,
                risk_pct    = _risk_pct,
            )
        except Exception:
            pass

        # S1-2: persistir estado de riesgo tras cada cierre
        self._save_risk_state()

        # Mejora E: Recalibración automática en background cada 100 trades cerrados
        self._trades_cerrados_total += 1
        if self._trades_cerrados_total % 100 == 0:
            try:
                import logging as _log
                _log.getLogger(__name__).info(
                    "[CALIB] %d trades cerrados — disparando recalibración en background",
                    self._trades_cerrados_total
                )
                # Importación lazy para no añadir dependencia dura en el import de paper_trader
                import sys as _sys, os as _os
                _calib_dir = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
                if _calib_dir not in _sys.path:
                    _sys.path.insert(0, _calib_dir)
                from calibrator import disparar_calibracion_en_background
                disparar_calibracion_en_background()
            except Exception as _ce:
                import logging as _log
                _log.getLogger(__name__).debug("[CALIB] No se pudo disparar recalibracion: %s", _ce)

        return t

    @staticmethod
    def _calc_pnl(direction: str, entry: float, exit_p: float, qty: float) -> float:
        """
        Retorna PnL neto en USDT descontando costos reales de Binance Futures.
        FIX fees reales — 2026-04-04:
          Antes: ROUND_TRIP_FEE=0.001 (0.10%) — sobreestimaba 2.5×
          Ahora: taker 0.040% × 2 lados + slippage 0.030% × 2 lados = 0.14% total
        """
        from config.trading_costs import calcular_fees
        if direction == "LONG":
            gross = (exit_p - entry) * qty
        else:
            gross = (entry - exit_p) * qty
        costos = calcular_fees(entry, exit_p, qty, hold_hours=0.0,
                               direction=direction, incluir_funding=False)
        return gross - costos["costo_total"]

    # ── Cierre de emergencia ───────────────────────────────────

    def close_all_at_market(self, exchange=None) -> int:
        """
        Cierra TODAS las posiciones al precio de mercado cuando el bot se detiene.

        Estrategia de salida: cierre completo en shutdown.
        Razón: dejar posiciones abiertas en JSON es peligroso — si el bot está
        offline 2-6h y el mercado se mueve -15% con leverage 2-3x, al reiniciar
        esas posiciones se liquidan con pérdidas de -30-45% del margen.
        Histórico: el 87% de las pérdidas >1.5× el riesgo esperado provenían de
        posiciones que sobrevivieron un restart con precio lejos del SL.
        """
        with self._lock:
            if not self.open:
                return 0
            snapshot = list(self.open.items())

        # S2-3: pre-fetch todos los precios ANTES de adquirir el lock,
        # así evitamos I/O de red mientras bloqueamos el lock.
        prices: dict = {}
        for symbol, trade in snapshot:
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
            prices[symbol] = price

        # Cerrar TODAS las posiciones bajo lock para evitar race con update_all()
        n_closed = 0
        with self._lock:
            for symbol, trade in snapshot:
                if trade.is_closed:
                    continue  # ya cerrado por update_all en el ínterin
                price = prices.get(symbol, trade.current_price)
                self._close(trade, price, reason="BOT_EXIT", pct=1.0)
                if self.open.pop(symbol, None) is not None:
                    self.risk.n_open_trades = max(0, self.risk.n_open_trades - 1)
                n_closed += 1

        # Eliminar JSON de trades abiertos — ya no quedan posiciones pendientes
        if os.path.exists(OPEN_TRADES_FILE):
            try:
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


# ══════════════════════════════════════════════════════════════════════════════
# PTC NEW — Portfolio Trailing Capture
# ══════════════════════════════════════════════════════════════════════════════

import logging as _logging
import threading as _threading
import json as _json
from enum import Enum as _Enum
from datetime import datetime as _datetime, timedelta as _timedelta
from dataclasses import dataclass as _dataclass, field as _field

_log_ptc = _logging.getLogger("ptc")


def _log_diagnostico(msg: str) -> None:
    """Wrapper centralizado: escribe en el logger PTC y en el panel de diagnóstico."""
    _log_ptc.info(msg)
    try:
        from scanner.diagnostics import diag as _d
        level = "ERROR" if "[ERROR]" in msg or "[WARNING]" in msg else "INFO"
        _d.add(level, "basket_manager", "LOGIC", msg[:150])
    except Exception:
        pass


# ── Dataclasses de señal y posición ──────────────────────────────────────────

@_dataclass
class Signal:
    """Señal del scanner o de Jenkins para consumo del BasketManager."""
    symbol:      str
    signal_type: str
    score:       float
    source:      str = "scanner"   # "scanner" | "jenkins"


@_dataclass
class Posicion:
    """
    Posición abierta en Pool A.
    pnl_actual se actualiza externamente por el scanner —
    NUNCA se calcula en tiempo real dentro de locks.
    """
    symbol:         str
    direction:      str    # "LONG" | "SHORT"
    size:           float  # capital desplegado (margen, en USDT)
    leverage:       int
    precio_entrada: float
    sl_precio:      float
    pool:           str    # "A" | "B" | "B_LEGACY"
    legacy:         bool  = False
    pnl_actual:     float = 0.0

    def to_dict(self) -> dict:
        return self.__dict__.copy()

    @classmethod
    def from_dict(cls, d: dict) -> "Posicion":
        campos_validos = {k: v for k, v in d.items()
                         if k in cls.__dataclass_fields__}
        return cls(**campos_validos)


# ── Persistencia de trades open (Pool B / B_LEGACY) ──────────────────────────

OPEN_TRADES_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "..", "data", "open_trades.json"
)


def load_open_trades() -> list:
    try:
        with open(OPEN_TRADES_PATH) as f:
            return _json.load(f)
    except (FileNotFoundError, _json.JSONDecodeError):
        return []


def save_open_trades(trades: list) -> None:
    os.makedirs(os.path.dirname(OPEN_TRADES_PATH), exist_ok=True)
    with open(OPEN_TRADES_PATH, "w") as f:
        _json.dump(trades, f, indent=2)


# ── PnL y SL usando el caché del scanner ─────────────────────────────────────

def calcular_pnl(posicion: Posicion) -> float:
    """
    PnL bruto usando el caché de precios del scanner.
    Sin llamadas de red — seguro dentro de locks.
    """
    from scanner.momentum_scanner import get_last_price
    try:
        precio_actual = get_last_price(posicion.symbol)
    except KeyError:
        return 0.0
    variacion = (precio_actual - posicion.precio_entrada) / posicion.precio_entrada
    if posicion.direction == "SHORT":
        variacion = -variacion
    return posicion.size * posicion.leverage * variacion


def precio_toco_sl(posicion: Posicion) -> bool:
    """Verifica SL sin llamadas de red."""
    from scanner.momentum_scanner import get_last_price
    try:
        precio_actual = get_last_price(posicion.symbol)
    except KeyError:
        return False
    if posicion.direction == "LONG":
        return precio_actual <= posicion.sl_precio
    return precio_actual >= posicion.sl_precio


def calcular_atr(symbol: str) -> float:
    """ATR del caché del scanner. Fallback: 2% del precio."""
    from scanner.momentum_scanner import get_last_atr
    return get_last_atr(symbol)


def abrir_posicion_paper(symbol: str, direction: str, size: float,
                         leverage: int, sl_atr_mult: float,
                         pool: str) -> "Posicion | None":
    """Abre posición simulada. Retorna Posicion o None si falla."""
    from scanner.momentum_scanner import get_last_price
    try:
        precio_entrada = get_last_price(symbol)
    except KeyError:
        _log_diagnostico(f"[OPEN POSICION ERROR] {symbol} sin precio en cache")
        return None

    atr      = calcular_atr(symbol)
    sl_dist  = sl_atr_mult * atr
    sl_precio = (precio_entrada - sl_dist if direction == "LONG"
                 else precio_entrada + sl_dist)

    return Posicion(
        symbol=symbol,
        direction=direction,
        size=size,
        leverage=leverage,
        precio_entrada=precio_entrada,
        sl_precio=sl_precio,
        pool=pool,
        pnl_actual=0.0,
    )


def cerrar_posicion_paper(posicion: Posicion) -> None:
    """
    Cierra posición simulada (paper — sin orden real).
    El registro de PnL lo hace el llamador (BasketManager).
    """
    pass  # En paper trading no hay que cancelar ninguna orden real


# ── Migración y arranque ──────────────────────────────────────────────────────

def migrate_legacy_trades() -> None:
    """
    Al arrancar con PTC por primera vez, marca todos los trades abiertos
    del sistema anterior como B_LEGACY.
    Los gestiona con TP1/TP2/TP3 hasta que cierren naturalmente.
    No los incluye en ningún basket.
    """
    raw = load_open_trades()
    if not raw:
        return
    # Legacy dict format written by PaperTrader._save_open_trades() (keyed by symbol)
    if isinstance(raw, dict):
        trades = list(raw.values())
    else:
        trades = raw
    modificados = 0
    for trade in trades:
        if trade.get("pool") is None:
            trade["pool"]   = "B_LEGACY"
            trade["legacy"] = True
            trade.setdefault("tp1_hit", False)
            trade.setdefault("tp2_hit", False)
            modificados += 1
        elif trade.get("pool") == "A":
            # Trade de Pool A encontrado en open_trades.json — anomalía de restart
            _log_diagnostico(
                f"[MIGRACION WARNING] Trade Pool A en open_trades.json: "
                f"{trade.get('symbol')} — reasignando a B_LEGACY"
            )
            trade["pool"]   = "B_LEGACY"
            trade["legacy"] = True
            modificados += 1
    if modificados > 0:
        save_open_trades(trades)
        _log_diagnostico(f"[MIGRACION PTC] {modificados} trades asignados a B_LEGACY")


# ── Estado del BasketManager ──────────────────────────────────────────────────

class BasketState(_Enum):
    LIBRE    = "libre"
    ACTIVO   = "activo"
    CERRANDO = "cerrando"
    COOLDOWN = "cooldown"


# ── BasketManager ─────────────────────────────────────────────────────────────

class BasketManager:
    """
    Gestiona el ciclo completo del basket (Pool A):
      LIBRE → ACTIVO → CERRANDO → COOLDOWN → LIBRE

    Diseño thread-safe con RLock (permite re-adquisición desde el mismo thread).
    pnl_neto_estimado es la fuente única de verdad del PnL — usada por el
    monitor Y por el dashboard para garantizar consistencia.
    """

    SECTORES = {
        "L1":       ["SOL", "AVAX", "DOT", "ADA", "NEAR", "APT", "SUI", "ATOM"],
        "DeFi":     ["UNI", "AAVE", "CRV", "MKR", "SNX", "COMP", "BAL", "YFI"],
        "GameFi":   ["AXS", "SAND", "MANA", "IMX", "GALA", "ILV"],
        "AI":       ["FET", "AGIX", "OCEAN", "RNDR", "WLD", "TAO"],
        "Meme":     ["DOGE", "SHIB", "PEPE", "FLOKI", "BONK", "WIF"],
        "Exchange": ["BNB", "OKB", "CRO", "KCS", "GT"],
    }

    STATE_FILE = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..", "..", "data", "basket_state.json"
    )

    def __init__(self, pool_capital_tracker, risk_engine):
        # RLock: permite re-adquisicion desde el mismo thread sin deadlock
        self._lock     = _threading.RLock()
        self._state    = BasketState.LIBRE
        self._cerrando = False   # flag explícito para evitar doble cierre

        # Event para cooldown interrumpible (reemplaza time.sleep fijo)
        self._cooldown_event = _threading.Event()

        self.pool_capital_tracker = pool_capital_tracker
        self.risk_engine          = risk_engine

        # Estado del basket activo
        self.posiciones:                   list  = []
        self.basket_open_timestamp:        "_datetime | None" = None
        self.peak_pnl:                     float = 0.0
        self.floor_pnl:                    float = 0.0
        self.target:                       float = 0.0
        self.trailing_activado:            bool  = False
        self.fees_apertura_acumulados:     float = 0.0
        self.slippage_apertura_acumulado:  float = 0.0
        self.capital_desplegado_basket:    float = 0.0
        self.exposicion_efectiva_basket:   float = 0.0

        # Circuit breaker Pool A
        self.ciclos_negativos_consecutivos: int                    = 0
        self.pool_a_pausado_hasta:          "_datetime | None"     = None

        # Cooldowns por token — {symbol: datetime}
        self.token_cooldowns: "dict[str, _datetime]" = {}

        # Llenado parcial
        self.pending_signals:    list = []
        self.pending_scan_count: int  = 0

        # Para el dashboard — último ciclo cerrado
        self.ultimo_ciclo: dict = {}

    # ── Estado ───────────────────────────────────────────────────────────────

    def set_state(self, new_state: BasketState) -> None:
        with self._lock:
            self._state = new_state
        self.save_state()

    @property
    def state(self) -> BasketState:
        with self._lock:
            return self._state

    # ── PnL estimado — fuente única de verdad ─────────────────────────────────

    @property
    def pnl_neto_estimado(self) -> float:
        """
        Fuente única de verdad del PnL neto estimado del basket activo.
        Incluye fees de apertura ya pagados + estimación de fees de cierre.
        Usa el caché de precios del scanner — sin llamadas de red.
        """
        from trading.ptc_constants import FEES_PCT, SLIPPAGE_PCT
        with self._lock:
            if self._state != BasketState.ACTIVO or not self.posiciones:
                return 0.0
            posiciones_snap = list(self.posiciones)
            fees_ap  = self.fees_apertura_acumulados
            slip_ap  = self.slippage_apertura_acumulado
            exp_act  = max(0.0, self.exposicion_efectiva_basket)

        pnl_bruto       = sum(calcular_pnl(p) for p in posiciones_snap)
        fees_cierre_est = exp_act * FEES_PCT
        slip_cierre_est = exp_act * SLIPPAGE_PCT
        return pnl_bruto - fees_ap - slip_ap - fees_cierre_est - slip_cierre_est

    # ── Helpers internos ─────────────────────────────────────────────────────

    def _get_sector(self, symbol: str) -> str:
        base = symbol.replace("USDT", "").replace("BUSD", "").replace("/", "").replace(":", "")
        for sector, tokens in self.SECTORES.items():
            if base in tokens:
                return sector
        return "Other"

    def _filtrar_por_sector(self, signals: list, max_por_sector: int = 2) -> list:
        """Ordena por score desc antes de filtrar — conserva las de mayor score."""
        signals_ord = sorted(signals, key=lambda s: s.score, reverse=True)
        conteo, resultado = {}, []
        for s in signals_ord:
            sector = self._get_sector(s.symbol)
            conteo[sector] = conteo.get(sector, 0) + 1
            if conteo[sector] <= max_por_sector:
                resultado.append(s)
        return resultado

    def _rebalancear_direcciones(self, signals: list, max_sesgo: float = 0.70) -> list:
        """
        Si el sesgo LONG/SHORT supera max_sesgo, elimina señales del lado
        dominante empezando por las de menor score.
        Basket unidireccional es válido — no se rebalancea.
        """
        longs  = sorted(
            [s for s in signals
             if self.risk_engine._determine_direction(
                 {"signal": s.signal_type, "mom_dir": "", "var_24h": 0,
                  "buy_ratio": 0.5, "vol_decaying": False, "fuerza_v": 0,
                  "score": s.score, "parab_label": "NEUTRAL"}) == "LONG"],
            key=lambda s: s.score,
        )
        shorts = sorted(
            [s for s in signals
             if self.risk_engine._determine_direction(
                 {"signal": s.signal_type, "mom_dir": "", "var_24h": 0,
                  "buy_ratio": 0.5, "vol_decaying": False, "fuerza_v": 0,
                  "score": s.score, "parab_label": "NEUTRAL"}) == "SHORT"],
            key=lambda s: s.score,
        )
        # Basket unidireccional — válido
        if not longs or not shorts:
            return signals

        while longs and shorts:
            total = len(longs) + len(shorts)
            sesgo = abs(len(longs) - len(shorts)) / total
            if sesgo <= max_sesgo:
                break
            if len(longs) > len(shorts):
                longs.pop(0)
            else:
                shorts.pop(0)
        return longs + shorts

    def _get_score_safe(self, symbol: str, fallback_score: float) -> float:
        """Score del caché del scanner. Fallback si hay error."""
        try:
            from scanner.momentum_scanner import get_current_score
            val = get_current_score(symbol)
            return val if val is not None else fallback_score
        except Exception as e:
            _log_diagnostico(f"[SCORE ERROR] {symbol}: {e} — usando score del scan")
            return fallback_score

    def _signal_sigue_siendo_pool_a(self, signal: Signal) -> bool:
        """
        Re-valida que la señal pendiente siga siendo Pool A y tenga score >= 45.
        """
        score_actual = self._get_score_safe(signal.symbol, signal.score)
        if score_actual < 45:
            return False
        from scanner.momentum_scanner import get_current_signal_type
        tipo_actual = get_current_signal_type(signal.symbol) or signal.signal_type
        pool_actual = self.risk_engine._determine_pool(tipo_actual)
        return pool_actual == "A"

    # ── Llenado parcial ───────────────────────────────────────────────────────

    def update_pending_signals(self, nuevas: list) -> "list | None":
        """
        Gestiona el llenado parcial. Re-valida pendientes antes de combinar.
        Retorna lista de signals cuando hay >= 2, None si hay que esperar.
        Thread-safe: toda la operación se ejecuta bajo self._lock.
        """
        from trading.ptc_constants import MAX_PENDING_SCANS

        with self._lock:
            # Re-validar pendientes previos (usa RLock — re-entrant safe)
            self.pending_signals = [
                s for s in self.pending_signals
                if self._signal_sigue_siendo_pool_a(s)
            ]
            tokens_existentes = {s.symbol for s in self.pending_signals}
            for s in nuevas:
                if s.symbol not in tokens_existentes:
                    self.pending_signals.append(s)

            self.pending_scan_count += 1

            if len(self.pending_signals) >= 2:
                resultado = list(self.pending_signals)
                self.pending_signals    = []
                self.pending_scan_count = 0
                return resultado

            if self.pending_scan_count >= MAX_PENDING_SCANS:
                _log_diagnostico(
                    f"[BASKET] llenado parcial expiró tras {self.pending_scan_count} scans "
                    f"({len(self.pending_signals)} señal(es) descartada(s))"
                )
                self.pending_signals    = []
                self.pending_scan_count = 0
                return None

            return None

    # ── Apertura del basket ───────────────────────────────────────────────────

    def can_open_basket(self, signals_del_scan: list,
                        open_trades: list) -> "tuple[bool, list]":
        from trading.ptc_constants import LEVERAGE_MAX_POOL_A

        with self._lock:
            if self._state != BasketState.LIBRE:
                return False, []

        if (self.pool_a_pausado_hasta and
                _datetime.now() < self.pool_a_pausado_hasta):
            return False, []

        # 1. Filtros de entry individuales
        signals_validas = [
            s for s in signals_del_scan
            if self.risk_engine.check_pool_a_entry(
                s.signal_type, s.symbol,
                self, self.pool_capital_tracker, open_trades)
        ]

        # 2. Eliminar tokens en cooldown
        signals_validas = [
            s for s in signals_validas
            if s.symbol not in self.token_cooldowns
            or _datetime.now() > self.token_cooldowns[s.symbol]
        ]

        # 3. Re-validar score en tiempo real
        signals_validas = [
            s for s in signals_validas
            if (self._get_score_safe(s.symbol, s.score) or 0) >= 45
        ]

        # 4. Llenado parcial si hay menos de 2
        if len(signals_validas) < 2:
            candidatas = self.update_pending_signals(signals_validas)
            if candidatas is None:
                return False, []
            signals_validas = candidatas

        # 5. Filtrar por sector
        signals_validas = self._filtrar_por_sector(signals_validas, max_por_sector=2)
        if len(signals_validas) < 2:
            return False, []

        # 6. Rebalancear direcciones
        signals_validas = self._rebalancear_direcciones(signals_validas, max_sesgo=0.70)
        if len(signals_validas) < 2:
            return False, []

        # 7. Verificar leverage acumulado (usa LEVERAGE_MAX_POOL_A como cota)
        size_por_posicion  = self.pool_capital_tracker.pool_a_total * 0.05
        exposicion_estimada = len(signals_validas) * size_por_posicion * LEVERAGE_MAX_POOL_A
        if exposicion_estimada > self.pool_capital_tracker.pool_a_total * 3:
            max_pos = int(
                (self.pool_capital_tracker.pool_a_total * 3)
                / (size_por_posicion * LEVERAGE_MAX_POOL_A)
            )
            signals_validas = signals_validas[:max_pos]
            if len(signals_validas) < 2:
                _log_diagnostico("[POOL A RECHAZADO] basket — leverage acumulado excede 3x pool A")
                return False, []

        return True, signals_validas

    def open_basket(self, signals_validas: list) -> bool:
        from trading.ptc_constants import LEVERAGE_MAX_POOL_A, FEES_PCT, SLIPPAGE_PCT

        with self._lock:
            if self._state != BasketState.LIBRE:
                return False
            # Marcar CERRANDO provisionalmente para bloquear re-entradas
            # mientras las posiciones se abren fuera del lock.
            # Si la apertura falla, se revierte a LIBRE.
            self._state = BasketState.CERRANDO

        posiciones_abiertas       = []
        capital_total_desplegado  = 0.0
        exposicion_total          = 0.0
        fees_apertura_total       = 0.0
        slippage_apertura_total   = 0.0

        for signal in signals_validas:
            size = self.pool_capital_tracker.pool_a_total * 0.05
            if not self.pool_capital_tracker.puede_abrir_pool_a(size):
                continue

            # Cap de leverage Pool A también en apertura real
            try:
                from trading.leverage_optimizer import calculate_optimal_leverage
                leverage_raw = calculate_optimal_leverage(
                    vol_regime="NORMAL", atr_pct=2.0,
                    sl_dist_pct=1.6, rr_ratio=2.0,
                    jens_score=signal.score,
                    mom_dir="SUBIENDO",
                )
            except Exception:
                leverage_raw = 3
            leverage = min(leverage_raw, LEVERAGE_MAX_POOL_A)

            exposicion = size * leverage
            fee_ap     = exposicion * FEES_PCT
            slip_ap    = exposicion * SLIPPAGE_PCT

            direction = self.risk_engine._determine_direction(
                {"signal": signal.signal_type, "mom_dir": "SUBIENDO",
                 "var_24h": 0, "buy_ratio": 0.5,
                 "vol_decaying": False, "fuerza_v": 0,
                 "score": signal.score, "parab_label": "NEUTRAL"})
            if direction is None:
                continue

            posicion = abrir_posicion_paper(
                symbol=signal.symbol,
                direction=direction,
                size=size,
                leverage=leverage,
                sl_atr_mult=0.8,
                pool="A",
            )
            if posicion:
                posiciones_abiertas.append(posicion)
                self.pool_capital_tracker.registrar_apertura("A", size, posicion)
                capital_total_desplegado += size
                exposicion_total         += exposicion
                fees_apertura_total      += fee_ap
                slippage_apertura_total  += slip_ap

        if len(posiciones_abiertas) < 2:
            # Revertir sin registrar como pérdida
            for pos in posiciones_abiertas:
                cerrar_posicion_paper(pos)
                self.pool_capital_tracker.revertir_apertura("A", pos.size, pos)
            # Revertir el estado provisional a LIBRE
            with self._lock:
                self._state = BasketState.LIBRE
            return False

        with self._lock:
            self.posiciones                  = posiciones_abiertas
            self.basket_open_timestamp       = _datetime.now()
            self.capital_desplegado_basket   = capital_total_desplegado
            self.exposicion_efectiva_basket  = exposicion_total
            self.fees_apertura_acumulados    = fees_apertura_total
            self.slippage_apertura_acumulado = slippage_apertura_total
            self.trailing_activado           = False
            self.peak_pnl                    = 0.0
            self.floor_pnl                   = 0.0
            self.target = self._calcular_target(
                exposicion_efectiva=exposicion_total,
                capital_desplegado=capital_total_desplegado,
            )
            self._state = BasketState.ACTIVO

        self.save_state()
        _log_diagnostico(
            f"[BASKET ABIERTO] {len(posiciones_abiertas)} pos | "
            f"cap=${capital_total_desplegado:.2f} | "
            f"exp=${exposicion_total:.2f} | target=${self.target:.3f}"
        )
        return True

    def _calcular_target(self, exposicion_efectiva: float,
                         capital_desplegado: float) -> float:
        """
        Target basado en capital_desplegado (margen real).
        Fees y slippage calculados sobre exposicion_efectiva (nocional).
        Incluye ida Y vuelta (apertura + cierre estimado).
        """
        from trading.ptc_constants import BASKET_TARGET_PCT, BASKET_TARGET_MIN_USD, FEES_PCT, SLIPPAGE_PCT
        fees_total     = exposicion_efectiva * FEES_PCT * 2
        slippage_total = exposicion_efectiva * SLIPPAGE_PCT * 2
        return (
            max(capital_desplegado * BASKET_TARGET_PCT, BASKET_TARGET_MIN_USD)
            + fees_total
            + slippage_total
        )

    def _calcular_floor(self, peak: float) -> float:
        """
        Floor = max(65% del peak, fees de apertura × 1.1).
        Garantiza que el floor nunca sea negativo ni inferior al costo de apertura.
        """
        from trading.ptc_constants import BASKET_TRAILING_FLOOR_PCT
        floor_porcentual = peak * BASKET_TRAILING_FLOOR_PCT
        floor_minimo     = self.fees_apertura_acumulados * 1.1
        return max(floor_porcentual, floor_minimo)

    # ── Monitor del basket (cada ~15s) ────────────────────────────────────────

    def monitor_basket(self) -> None:
        from trading.ptc_constants import BASKET_SL_PCT, BASKET_TIMEOUT_SECONDS

        with self._lock:
            if self._state != BasketState.ACTIVO or self._cerrando:
                return

        # Actualizar pnl_actual de cada posición para que pool_a_disponible sea correcto.
        # calcular_pnl() usa el caché del scanner — sin red, seguro fuera del lock.
        with self._lock:
            posiciones_para_actualizar = list(self.posiciones)
        for _pos in posiciones_para_actualizar:
            _pos.pnl_actual = calcular_pnl(_pos)

        pnl_neto_est = self.pnl_neto_estimado
        # Leer basket_open_timestamp bajo lock para evitar race condition con _cerrar_basket
        with self._lock:
            ts_open = self.basket_open_timestamp
        if ts_open is None:
            return  # basket cerrado entre el chequeo de estado y aqui
        tiempo_s     = (_datetime.now() - ts_open).total_seconds()
        max_loss     = self.pool_capital_tracker.pool_a_total * BASKET_SL_PCT

        # Verificar SLs individuales — snapshot bajo lock
        with self._lock:
            posiciones_snap = list(self.posiciones)

        for posicion in posiciones_snap:
            if precio_toco_sl(posicion):
                self._cerrar_posicion_individual(posicion, "individual_sl")
                self.activar_token_cooldown(posicion.symbol)
                with self._lock:
                    quedan = len(self.posiciones)
                if quedan < 1:
                    self._cerrar_basket("individual_sl")
                    return
                with self._lock:
                    exp_rest = sum(p.size * p.leverage for p in self.posiciones)
                    cap_rest = sum(p.size for p in self.posiciones)
                self.target = self._calcular_target(exp_rest, cap_rest)
                return  # re-evaluar en el siguiente ciclo

        # Fase 1 — construcción: trailing no activado
        if not self.trailing_activado:
            if pnl_neto_est >= self.target:
                with self._lock:
                    self.trailing_activado = True
                    self.peak_pnl  = pnl_neto_est
                    self.floor_pnl = self._calcular_floor(pnl_neto_est)
            elif tiempo_s >= BASKET_TIMEOUT_SECONDS:
                self._cerrar_basket("timeout")
            elif pnl_neto_est <= -max_loss:
                self._cerrar_basket("basket_sl")
            return

        # Fase 2 — trailing activo
        if pnl_neto_est > self.peak_pnl:
            with self._lock:
                self.peak_pnl  = pnl_neto_est
                self.floor_pnl = self._calcular_floor(pnl_neto_est)

        if pnl_neto_est < self.floor_pnl:
            self._cerrar_basket("trailing_floor")
        elif tiempo_s >= BASKET_TIMEOUT_SECONDS:
            self._cerrar_basket("timeout")
        elif pnl_neto_est <= -max_loss:
            self._cerrar_basket("basket_sl")

    def _cerrar_posicion_individual(self, posicion: Posicion,
                                    exit_reason: str) -> None:
        from trading.ptc_constants import FEES_PCT, SLIPPAGE_PCT
        pnl_bruto   = calcular_pnl(posicion)
        fee_cierre  = posicion.size * posicion.leverage * FEES_PCT
        slip_cierre = posicion.size * posicion.leverage * SLIPPAGE_PCT
        pnl_neto_pos = pnl_bruto - fee_cierre - slip_cierre

        cerrar_posicion_paper(posicion)
        self.pool_capital_tracker.registrar_cierre("A", posicion.size,
                                                    pnl_neto_pos, posicion)
        with self._lock:
            self.exposicion_efectiva_basket = max(
                0.0,
                self.exposicion_efectiva_basket - posicion.size * posicion.leverage,
            )
            self.posiciones = [p for p in self.posiciones
                               if p.symbol != posicion.symbol]
        self.save_state()

    def _cerrar_basket(self, exit_reason: str) -> None:
        from trading.ptc_constants import (
            FEES_PCT, SLIPPAGE_PCT,
            POOL_A_CB_CICLOS, POOL_A_CB_PAUSA_MIN,
            BASKET_COOLDOWN_SECONDS,
        )
        from trading import basket_logger

        # Flag explícito para evitar doble cierre concurrente
        with self._lock:
            if self._cerrando or self._state not in (BasketState.ACTIVO,):
                return
            self._cerrando = True
            self._state    = BasketState.CERRANDO
            posiciones_a_cerrar = list(self.posiciones)

        timestamp_cierre  = _datetime.now()
        pnl_bruto_total   = 0.0
        fees_cierre_total  = 0.0
        slip_cierre_total  = 0.0

        for pos in posiciones_a_cerrar:
            pnl    = calcular_pnl(pos)
            fee_c  = pos.size * pos.leverage * FEES_PCT
            slip_c = pos.size * pos.leverage * SLIPPAGE_PCT
            pnl_bruto_total   += pnl
            fees_cierre_total  += fee_c
            slip_cierre_total  += slip_c
            cerrar_posicion_paper(pos)
            self.pool_capital_tracker.registrar_cierre(
                "A", pos.size, pnl - fee_c - slip_c, pos)

        pnl_neto_final = (
            pnl_bruto_total
            - self.fees_apertura_acumulados
            - self.slippage_apertura_acumulado
            - fees_cierre_total
            - slip_cierre_total
        )

        basket_logger.log_ciclo(
            timestamp_open=self.basket_open_timestamp,
            timestamp_close=timestamp_cierre,
            posiciones=posiciones_a_cerrar,
            capital_desplegado=self.capital_desplegado_basket,
            exposicion_efectiva=self.exposicion_efectiva_basket,
            peak_pnl=self.peak_pnl,
            final_pnl_bruto=pnl_bruto_total,
            fees_apertura=self.fees_apertura_acumulados,
            fees_cierre=fees_cierre_total,
            slippage_apertura=self.slippage_apertura_acumulado,
            slippage_cierre=slip_cierre_total,
            pnl_neto=pnl_neto_final,
            exit_reason=exit_reason,
            pool="A",
        )

        _log_diagnostico(
            f"[BASKET CERRADO] {exit_reason} | "
            f"PnL neto=${pnl_neto_final:+.3f} | "
            f"peak=${self.peak_pnl:.3f} | "
            f"{len(posiciones_a_cerrar)} pos"
        )

        # Circuit breaker Pool A
        if pnl_neto_final < 0:
            self.ciclos_negativos_consecutivos += 1
        else:
            self.ciclos_negativos_consecutivos = 0

        if self.ciclos_negativos_consecutivos >= POOL_A_CB_CICLOS:
            self.pool_a_pausado_hasta          = _datetime.now() + _timedelta(minutes=POOL_A_CB_PAUSA_MIN)
            self.ciclos_negativos_consecutivos = 0
            _log_diagnostico(
                f"[CIRCUIT BREAKER POOL A] Pausado {POOL_A_CB_PAUSA_MIN} min — "
                f"{POOL_A_CB_CICLOS} ciclos negativos consecutivos"
            )

        self.ultimo_ciclo = {
            "pnl_neto":    pnl_neto_final,
            "duracion":    (timestamp_cierre - self.basket_open_timestamp).total_seconds(),
            "exit_reason": exit_reason,
            "fees_total":  self.fees_apertura_acumulados + fees_cierre_total,
            "slip_total":  self.slippage_apertura_acumulado + slip_cierre_total,
            "peak":        self.peak_pnl,
            "n_pos":       len(posiciones_a_cerrar),
        }

        # Limpiar estado
        with self._lock:
            self.posiciones                   = []
            self.basket_open_timestamp        = None
            self.peak_pnl                     = 0.0
            self.floor_pnl                    = 0.0
            self.target                       = 0.0
            self.fees_apertura_acumulados     = 0.0
            self.slippage_apertura_acumulado  = 0.0
            self.capital_desplegado_basket    = 0.0
            self.exposicion_efectiva_basket   = 0.0
            self.trailing_activado            = False
            self._cerrando                    = False
            self._state                       = BasketState.COOLDOWN

        self.save_state()
        self.pool_capital_tracker.aplicar_reset_pendiente_si_corresponde()

        # Cooldown interrumpible
        self._cooldown_event.clear()
        self._cooldown_event.wait(timeout=BASKET_COOLDOWN_SECONDS)

        with self._lock:
            self._state = BasketState.LIBRE
        self.save_state()

    # ── P&D Detector ─────────────────────────────────────────────────────────

    def notify_pd_detected(self, symbol: str) -> None:
        """Llamado por el P&D detector cuando confirma un pump & dump."""
        from trading.ptc_constants import PD_COOLDOWN_MINUTES
        with self._lock:
            posicion      = next((p for p in self.posiciones if p.symbol == symbol), None)
            estado_actual = self._state

        if posicion and estado_actual == BasketState.ACTIVO:
            self._cerrar_posicion_individual(posicion, "pd_detected")
            self.activar_token_cooldown(symbol, minutos=PD_COOLDOWN_MINUTES)
            with self._lock:
                quedan   = len(self.posiciones)
                exp_rest = sum(p.size * p.leverage for p in self.posiciones)
                cap_rest = sum(p.size for p in self.posiciones)
            if quedan >= 1:
                self.target = self._calcular_target(exp_rest, cap_rest)
            else:
                self._cerrar_basket("pd_detected")
        else:
            self.activar_token_cooldown(symbol, minutos=PD_COOLDOWN_MINUTES)
            _log_diagnostico(
                f"[P&D BLOQUEADO] {symbol} — cooldown preventivo {PD_COOLDOWN_MINUTES} min"
            )

    # ── Cooldown por token ────────────────────────────────────────────────────

    def activar_token_cooldown(self, symbol: str, minutos: int = None) -> None:
        from trading.ptc_constants import TOKEN_COOLDOWN_MINUTES
        mins = minutos if minutos is not None else TOKEN_COOLDOWN_MINUTES
        with self._lock:
            self.token_cooldowns[symbol] = _datetime.now() + _timedelta(minutes=mins)

    # ── Persistencia de estado ────────────────────────────────────────────────

    def save_state(self) -> None:
        """Persiste el estado del basket para recovery en caso de restart."""
        os.makedirs(os.path.dirname(self.STATE_FILE), exist_ok=True)
        with self._lock:
            data = {
                "state":                    self._state.value,
                "basket_open_timestamp":    self.basket_open_timestamp.isoformat()
                                            if self.basket_open_timestamp else None,
                "peak_pnl":                 self.peak_pnl,
                "floor_pnl":                self.floor_pnl,
                "target":                   self.target,
                "trailing_activado":        self.trailing_activado,
                "fees_apertura_acumulados": self.fees_apertura_acumulados,
                "slippage_apertura_acumulado": self.slippage_apertura_acumulado,
                "capital_desplegado":       self.capital_desplegado_basket,
                "exposicion_efectiva":      self.exposicion_efectiva_basket,
                "ciclos_negativos":         self.ciclos_negativos_consecutivos,
                "pool_a_pausado_hasta":     self.pool_a_pausado_hasta.isoformat()
                                            if self.pool_a_pausado_hasta else None,
                "posiciones":               [p.to_dict() for p in self.posiciones],
            }
        try:
            with open(self.STATE_FILE, "w") as f:
                _json.dump(data, f, indent=2)
        except Exception:
            pass

    @classmethod
    def load_state_raw(cls) -> dict:
        """Lee el JSON de estado sin instanciar BasketManager."""
        try:
            with open(cls.STATE_FILE) as f:
                return _json.load(f)
        except (FileNotFoundError, _json.JSONDecodeError):
            return {}

    # ── Arranque con recovery ─────────────────────────────────────────────────

    def on_startup(self) -> None:
        """
        Llamar al arrancar el bot.
        Si había un basket activo o en cierre, lo cierra limpiamente y lo loguea.
        Migra trades legacy del sistema anterior.
        """
        from trading import basket_logger
        state = self.load_state_raw()

        if state.get("state") in ("activo", "cerrando"):
            posiciones_raw = state.get("posiciones", [])
            posiciones     = [Posicion.from_dict(p) for p in posiciones_raw]
            for pos in posiciones:
                cerrar_posicion_paper(pos)
            ts_open_raw = state.get("basket_open_timestamp")
            ts_open = (_datetime.fromisoformat(ts_open_raw)
                       if ts_open_raw else _datetime.now())
            basket_logger.log_ciclo(
                timestamp_open=ts_open,
                timestamp_close=_datetime.now(),
                posiciones=posiciones,
                capital_desplegado=state.get("capital_desplegado", 0),
                exposicion_efectiva=state.get("exposicion_efectiva", 0),
                peak_pnl=state.get("peak_pnl", 0),
                final_pnl_bruto=0,
                fees_apertura=state.get("fees_apertura_acumulados", 0),
                fees_cierre=0,
                slippage_apertura=state.get("slippage_apertura_acumulado", 0),
                slippage_cierre=0,
                pnl_neto=0,
                exit_reason="restart",
                pool="A",
            )
            _log_diagnostico(
                f"[RESTART] {len(posiciones)} posiciones del basket previo cerradas")

        # Restaurar circuit breaker y cooldown Pool A desde disco
        cb_raw = state.get("pool_a_pausado_hasta")
        if cb_raw:
            try:
                self.pool_a_pausado_hasta = _datetime.fromisoformat(cb_raw)
            except Exception:
                pass
        self.ciclos_negativos_consecutivos = state.get("ciclos_negativos", 0)

        migrate_legacy_trades()
        self.set_state(BasketState.LIBRE)
        self.pool_capital_tracker.aplicar_reset_pendiente_si_corresponde()

    # ── Status para el dashboard ──────────────────────────────────────────────

    def get_status(self) -> dict:
        with self._lock:
            return {
                "state":          self._state.value,
                "n_posiciones":   len(self.posiciones),
                "pnl_neto_est":   round(self.pnl_neto_estimado, 4),
                "peak_pnl":       round(self.peak_pnl, 4),
                "floor_pnl":      round(self.floor_pnl, 4),
                "target":         round(self.target, 4),
                "trailing_on":    self.trailing_activado,
                "cb_pausado":     self.pool_a_pausado_hasta is not None
                                  and _datetime.now() < (self.pool_a_pausado_hasta or _datetime.min),
                "ultimo_ciclo":   dict(self.ultimo_ciclo),
            }
