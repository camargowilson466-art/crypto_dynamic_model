"""
trade_logger.py — Registro CSV de todos los trades
===================================================
"""

import csv
import os
import threading
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from trading.paper_trader import Trade

CSV_PATH = "paper_trades.csv"

COLUMNS = [
    "timestamp_utc",  "event",          "symbol",        "direction",
    "signal_type",    "entry_price",    "exit_price",    "sl",
    "tp1",            "tp2",            "tp3",           "position_size",
    "qty",            "pnl_usdt",       "pnl_pct",       "rr_ratio",
    "atr_entry",      "jens_score",     "entry_signal",  "entry_score",
    "streak",         "hold_hours",     "capital_after", "exit_reason",
    "tp1_hit",        "tp2_hit",        "vol_regime",    "category",
    "market_phase",   "daily_loss_pct", "drawdown_pct",  "consecutive_losses",
    # Extended columns — appended after legacy fields to avoid header shift
    "fees_usdt",      "leverage",
    "signal_price",   "max_price_seen", "min_price_seen","quality_score",
    # FIX ODE — 2026-04-03: G* energy metrics
    "ode_G_star",     "ode_sizing",     "ode_C0",        "ode_sigma",    "ode_R0",
    # FIX EWS — 2026-04-03: Early Warning Signals de bifurcación
    "ews_Phi",        "ews_AR1",        "ews_VarRatio",  "ews_Skewness", "ews_signal",
    # FIX bar timestamp — 2026-04-05: hora UTC de la vela (no wall-clock)
    "bar_utc_hour",
    # FIX sistema hibrido — 2026-04-07: trazabilidad pullback vs breakout
    "signal_id",        # UUID5 reproducible por senal Heston
    "system_type",      # "pullback" | "breakout" | ""
    "entry_type",       # "market" | "stop_limit" | ""
    "skew",             # asimetria de la vela del shock
    "activation_delay", # velas hasta activacion del stop (breakout only)
    "risk_factor",      # 1.0 base | 1.5 premium
    # FIX sistema dual base+premium — 2026-04-07
    "tier",             # "base" | "premium"
    "quality_score",    # 0-3 score de calidad del shock
    "shock_duration",   # velas consecutivas subiendo antes del shock
    "upper_wick",       # (high - max(open,close)) / (high - low)
]


def _get_current_phase() -> str:
    """FIX market_phase — 2026-04-03: lee el global de momentum_scanner sin importar al nivel de módulo."""
    try:
        from scanner.momentum_scanner import _current_market_phase
        return _current_market_phase
    except Exception:
        return ""


class TradeLogger:

    _migrate_lock = threading.Lock()   # class-level: protege migración entre instancias

    def __init__(self, path: str = CSV_PATH):
        self.path = path
        self._write_lock = threading.Lock()   # protege escrituras concurrentes al CSV
        if not os.path.exists(self.path):
            self._write_header()
        else:
            self._migrate_header_if_needed()

    def log_open(self, trade: "Trade", capital: float, phase: str = "") -> None:
        self._write_row(trade, "OPEN", capital, phase)

    def log_close(
        self,
        trade         : "Trade",
        capital       : float,
        daily_loss_pct: float = 0.0,
        dd_pct        : float = 0.0,
        consec_loss   : int   = 0,
        phase         : str   = "",
    ) -> None:
        self._write_row(trade, "CLOSE", capital, phase,
                        daily_loss_pct, dd_pct, consec_loss)

    def log_partial(
        self,
        trade       : "Trade",
        event       : str,    # "PARTIAL_TP1" | "PARTIAL_TP2"
        exit_price  : float,
        qty_closed  : float,
        partial_pnl : float,
        partial_fees: float,
        capital     : float,
    ) -> None:
        """S2-2: Registrar cierre parcial en TP1/TP2 en el CSV."""
        from datetime import datetime, timezone
        row = {
            "timestamp_utc"     : datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "event"             : event,
            "symbol"            : trade.symbol,
            "direction"         : trade.direction,
            "signal_type"       : trade.signal_type,
            "entry_price"       : trade.entry_price,
            "exit_price"        : exit_price,
            "sl"                : trade.sl,
            "tp1"               : trade.tp1,
            "tp2"               : trade.tp2,
            "tp3"               : trade.tp3,
            "position_size"     : trade.position_size,
            "qty"               : qty_closed,
            "pnl_usdt"          : round(partial_pnl, 4),
            "pnl_pct"           : round(partial_pnl / (trade.position_size or 1) * 100, 4),
            "rr_ratio"          : trade.rr_ratio,
            "atr_entry"         : trade.atr_entry,
            "jens_score"        : trade.jens_score,
            "entry_signal"      : trade.entry_signal,
            "entry_score"       : trade.entry_score,
            "streak"            : trade.streak,
            "hold_hours"        : round(trade.hold_hours(), 2),
            "capital_after"     : capital,
            "exit_reason"       : event,
            "tp1_hit"           : trade.tp1_hit,
            "tp2_hit"           : trade.tp2_hit,
            "vol_regime"        : trade.vol_regime,
            "category"          : trade.category,
            "market_phase"      : _get_current_phase(),  # FIX market_phase — 2026-04-03
            "daily_loss_pct"    : 0.0,
            "drawdown_pct"      : 0.0,
            "consecutive_losses": 0,
            "fees_usdt"         : round(partial_fees, 6),
            "leverage"          : getattr(trade, "leverage", 1),
            "signal_price"      : getattr(trade, "signal_price", ""),
            "max_price_seen"    : getattr(trade, "max_price_seen", ""),
            "min_price_seen"    : getattr(trade, "min_price_seen", ""),
            "quality_score"     : getattr(trade, "quality_score", ""),
            # FIX ODE log — 2026-04-03
            "ode_G_star"        : getattr(trade, "ode_G_star",  0.0),
            "ode_sizing"        : getattr(trade, "ode_sizing",  1.0),
            "ode_C0"            : getattr(trade, "ode_C0",      0.0),
            "ode_sigma"         : getattr(trade, "ode_sigma",   1.0),
            "ode_R0"            : getattr(trade, "ode_R0",      0.5),
            # FIX EWS log — 2026-04-03
            "ews_Phi"           : getattr(trade, "ews_Phi",      0.0),
            "ews_AR1"           : getattr(trade, "ews_AR1",      0.0),
            "ews_VarRatio"      : getattr(trade, "ews_VarRatio", 1.0),
            "ews_Skewness"      : getattr(trade, "ews_Skewness", 0.0),
            "ews_signal"        : getattr(trade, "ews_signal",   "NEUTRAL"),
            # FIX bar timestamp — 2026-04-05
            "bar_utc_hour"      : getattr(trade, "bar_utc_hour", -1),
            # FIX sistema hibrido — 2026-04-07
            "signal_id"         : getattr(trade, "signal_id",        ""),
            "system_type"       : getattr(trade, "system_type",      ""),
            "entry_type"        : getattr(trade, "entry_type",       ""),
            "skew"              : getattr(trade, "skew",             ""),
            "activation_delay"  : getattr(trade, "activation_delay", ""),
            "risk_factor"       : getattr(trade, "risk_factor",      1.0),
            # FIX sistema dual base+premium — 2026-04-07
            "tier"              : getattr(trade, "tier",             ""),
            "quality_score"     : getattr(trade, "quality_score",    ""),
            "shock_duration"    : getattr(trade, "shock_duration_val", ""),
            "upper_wick"        : getattr(trade, "upper_wick_val",   ""),
        }
        with self._write_lock:
            with open(self.path, "a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=COLUMNS).writerow(row)

    def _write_header(self) -> None:
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(COLUMNS)

    def _migrate_header_if_needed(self) -> None:
        """
        Si el header del CSV no coincide con COLUMNS, hace backup y reescribe
        el archivo con el header correcto Y transforma los datos existentes.

        Transformación de filas en formato intermedio (fees_usdt en posición 15):
          - Filas con 38 valores: fees_usdt estaba en pos 15, se mueve a pos 32.
          - Filas con 32 valores: formato legacy sin fees_usdt, se dejan intactas
            (se alinean correctamente con las primeras 32 columnas de COLUMNS).
          - Otras longitudes: se preservan sin modificar.

        Thread-safe: usa _migrate_lock para evitar doble migración concurrente.
        """
        with TradeLogger._migrate_lock:
            try:
                with open(self.path, "r", newline="", encoding="utf-8") as f:
                    rows = list(csv.reader(f))
                if not rows:
                    return
                if rows[0] == COLUMNS:
                    return  # ya está actualizado

                import shutil
                shutil.copy2(self.path, self.path + ".bak")

                new_data_rows = []
                for row in rows[1:]:
                    if len(row) == 38:
                        # Formato intermedio: fees_usdt en pos 15, resto desplazado +1.
                        # Transformar:  [0:15] + [16:33] + [row[15]] + [33:]
                        # Resultado:    [0:15] (base) + [15:31] (rr→consec) + [32] (fees) + [33:] (ext)
                        new_data_rows.append(
                            row[:15] + row[16:33] + [row[15]] + row[33:]
                        )
                    else:
                        # 32 cols (legacy) u otro: dejar intacto
                        new_data_rows.append(row)

                with open(self.path, "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(COLUMNS)
                    w.writerows(new_data_rows)

            except Exception:
                pass  # graceful — un CSV corrupto no debe crashear el bot

    def _write_row(
        self,
        t             : "Trade",
        event         : str,
        capital       : float,
        phase         : str   = "",
        daily_loss_pct: float = 0.0,
        dd_pct        : float = 0.0,
        consec        : int   = 0,
    ) -> None:
        from datetime import datetime, timezone
        row = {
            "timestamp_utc"     : datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "event"             : event,
            "symbol"            : t.symbol,
            "direction"         : t.direction,
            "signal_type"       : t.signal_type,
            "entry_price"       : t.entry_price,
            "exit_price"        : t.exit_price or "",
            "sl"                : t.sl,
            "tp1"               : t.tp1,
            "tp2"               : t.tp2,
            "tp3"               : t.tp3,
            "position_size"     : t.position_size,
            "qty"               : t.qty,
            "pnl_usdt"          : t.pnl_usdt,
            "pnl_pct"           : t.pnl_pct,
            "fees_usdt"         : round(t.fees_usdt, 6),
            "rr_ratio"          : t.rr_ratio,
            "atr_entry"         : t.atr_entry,
            "jens_score"        : t.jens_score,
            "entry_signal"      : t.entry_signal,
            "entry_score"       : t.entry_score,
            "streak"            : t.streak,
            "hold_hours"        : round(t.hold_hours(), 2),
            "capital_after"     : capital,
            "exit_reason"       : t.exit_reason or "",
            "tp1_hit"           : t.tp1_hit,
            "tp2_hit"           : t.tp2_hit,
            "vol_regime"        : t.vol_regime,
            "category"          : t.category,
            "market_phase"      : phase,
            "daily_loss_pct"    : daily_loss_pct,
            "drawdown_pct"      : dd_pct,
            "consecutive_losses": consec,
            "leverage"          : getattr(t, "leverage", 1),
            "signal_price"      : getattr(t, "signal_price", ""),
            "max_price_seen"    : getattr(t, "max_price_seen", ""),
            "min_price_seen"    : getattr(t, "min_price_seen", ""),
            "quality_score"     : getattr(t, "quality_score", ""),
            # FIX ODE log — 2026-04-03
            "ode_G_star"        : getattr(t, "ode_G_star",  0.0),
            "ode_sizing"        : getattr(t, "ode_sizing",  1.0),
            "ode_C0"            : getattr(t, "ode_C0",      0.0),
            "ode_sigma"         : getattr(t, "ode_sigma",   1.0),
            "ode_R0"            : getattr(t, "ode_R0",      0.5),
            # FIX EWS log — 2026-04-03
            "ews_Phi"           : getattr(t, "ews_Phi",      0.0),
            "ews_AR1"           : getattr(t, "ews_AR1",      0.0),
            "ews_VarRatio"      : getattr(t, "ews_VarRatio", 1.0),
            "ews_Skewness"      : getattr(t, "ews_Skewness", 0.0),
            "ews_signal"        : getattr(t, "ews_signal",   "NEUTRAL"),
            # FIX bar timestamp — 2026-04-05
            "bar_utc_hour"      : getattr(t, "bar_utc_hour", -1),
            # FIX sistema hibrido — 2026-04-07
            "signal_id"         : getattr(t, "signal_id",        ""),
            "system_type"       : getattr(t, "system_type",      ""),
            "entry_type"        : getattr(t, "entry_type",       ""),
            "skew"              : getattr(t, "skew",             ""),
            "activation_delay"  : getattr(t, "activation_delay", ""),
            "risk_factor"       : getattr(t, "risk_factor",      1.0),
            # FIX sistema dual base+premium — 2026-04-07
            "tier"              : getattr(t, "tier",             ""),
            "quality_score"     : getattr(t, "quality_score",    ""),
            "shock_duration"    : getattr(t, "shock_duration_val", ""),
            "upper_wick"        : getattr(t, "upper_wick_val",   ""),
        }
        with self._write_lock:
            with open(self.path, "a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=COLUMNS).writerow(row)

        # Mejora E: También loggear al JSONL para el sistema de calibración
        _jsonl_event = "OPEN" if event == "OPEN" else "CLOSE"
        _hora_utc = datetime.now(timezone.utc).hour
        if _jsonl_event == "OPEN":
            _data = {
                "id":             id(t),
                "symbol":         t.symbol,
                "side":           t.direction,
                "score":          t.entry_score,
                "score_M":        0.0,   # no disponible en cierre — bootstrap lo llena
                "score_V":        0.0,
                "score_A":        0.0,
                "score_E":        0.0,
                "score_MA":       0.0,
                "bs_ratio":       0.0,   # no almacenado en Trade aún — placeholder
                "atr_ratio":      t.atr_entry / t.entry_price if t.entry_price > 0 else 0,
                "p_tp1_estimada": getattr(t, "p_tp1_entrada", 0.0),
                "mom_dir":        t.mom_dir,
                "btc_phase":      "",
                "hora_utc":       _hora_utc,
            }
        else:
            _data = {
                "id":          id(t),
                "symbol":      t.symbol,
                "resultado":   t.exit_reason or event,
                "pnl_usdt":    round(t.pnl_usdt, 4),
                "duracion_seg": int(t.hold_hours() * 3600),
            }
        log_trade_event(_jsonl_event, _data)


# ─────────────────────────────────────────────────────────────────────────────
# Sistema de calibración — JSONL logger (Mejora E)
# ─────────────────────────────────────────────────────────────────────────────

import json
from datetime import datetime as _dt, timezone as _tz

TRADES_LOG_JSONL = "trades_log.jsonl"
_jsonl_lock      = threading.Lock()


def log_trade_event(event: str, data: dict, fuente: str = "real") -> None:
    """
    Registra un evento OPEN o CLOSE en trades_log.jsonl.

    Args:
        event:  'OPEN' | 'CLOSE'
        data:   dict con los campos del trade relevantes para el evento
        fuente: 'real' (bot en vivo) | 'historico' (bootstrap)
    """
    record = {
        "ts":     _dt.now(_tz.utc).isoformat(),
        "event":  event,
        "fuente": fuente,
        **data,
    }
    try:
        with _jsonl_lock:
            with open(TRADES_LOG_JSONL, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, default=str) + "\n")
    except Exception as _e:
        import logging as _log
        _log.getLogger(__name__).warning("[CALIB] log_trade_event fallo: %s", _e)
