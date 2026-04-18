"""
backtest_full.py — Backtesting Completo Vela a Vela
====================================================

Simula el bot corriendo en el PASADO, vela por vela,
sobre historial real de Binance.

Es como si el bot hubiera estado activo los ultimos 90 dias.
Con toda la logica combinada:
  -> Scanner momentum (score + dZdt + MA alignment)
  -> Jens Score multi-indicador
  -> Parabola Detector (curvatura polinomica)
  -> Jenkins Fuerza Volumetrica + VPVR POC
  -> Short Squeeze detector
  -> Risk Engine completo (SL/TP/trailing)

CONFIGURACION:
  90 dias de historial
  Top 50 simbolos por volumen + extras conocidos
  Apalancamiento: 5x fijo (configurable)
  Capital ficticio: $2,000

CLASIFICACION DE TRADES:
  Por tipo: PARABOLIC_GENUINE / JENKINS_SPIKE /
            SHORT_SQUEEZE / PD_REVERSAL /
            MOMENTUM_BUILD / ACCUMULATION_BREAK
  Por resultado: PERFECTO / BUENO / BREAK_EVEN /
                 SL_HIT / MAX_TIME

USO:
  python trading/backtest_full.py              # 90 dias top 50
  python trading/backtest_full.py --days 30    # 30 dias
  python trading/backtest_full.py --symbol VANRY
  python trading/backtest_full.py --symbols 20 --days 60
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

# ── Reusar TODO lo existente — NUNCA reimplementar ──────────────────────────
from data.binance_connector import connect
from scanner.momentum_scanner import (
    _fetch_ohlcv,
    _compute_metrics,
    compute_scanner_score,
    score_to_signal,
)
from analysis.jens_score import calculate_jens_score
from analysis.parabola_detector import detect_parabola
from trading.risk_engine import (
    RiskEngine,
    MIN_JENS_SCORE,
    MIN_STREAK,
    TP3_ATR_MULT,
    TRAILING_ATR_MULT,
    SL_ATR_MULT_NORMAL,
)

# Parabola thresholds — mismos valores que usa backtester.py
PARABOLA_UP_SOFT   =  0.05
PARABOLA_DOWN_SOFT = -0.05

# Jenkins (con fallback si no esta disponible)
_JENKINS_OK = False
try:
    from analysis.jenkins_parabolic import (
        calculate_jenkins_metrics,
        JENKINS_FUERZA_MIN,
        JENKINS_FUERZA_FUERTE,
    )
    _JENKINS_OK = True
except ImportError:
    JENKINS_FUERZA_MIN    = 1.10
    JENKINS_FUERZA_FUERTE = 2.50

    def calculate_jenkins_metrics(df, symbol, lev_max=20):  # type: ignore
        return None


# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURACION CENTRAL
# ══════════════════════════════════════════════════════════════════════════════

BF_DAYS             = 30       # dias de historial (15m: 30d × 96 velas = 2880)
BF_TOP_SYMBOLS      = 50       # top N por volumen
BF_LEVERAGE         = 5        # apalancamiento simulado
BF_CAPITAL          = 2_000.0  # capital ficticio total
BF_RISK_PER_TRADE   = 0.02     # 2% del capital por trade
BF_MAX_POSITIONS    = 5        # maximo posiciones simultaneas
BF_FEE_PCT          = 0.04     # futuros 0.04% x 2 lados = 0.08% total
BF_SLIPPAGE_PCT     = 0.05     # slippage simulado (0.05%)
BF_LOOKBACK         = 100      # velas de contexto para senales (100×15m = 25h warmup)
BF_MAX_HOLD_CANDLES = 96       # maximo 24h por posicion (96 velas de 15m)

# ── Flag de modo historico (solo se activa con --start-date/--end-date) ──
# None  = modo normal (asume 15m, comportamiento intacto)
# "1d"  = modo historico sobre velas diarias, ajusta var_24h lookback y week size
_HISTORICAL_TF: Optional[str] = None

# Simbolos adicionales conocidos — siempre incluidos aunque no esten en el top
BF_EXTRA_SYMBOLS = [
    "VANRY/USDT:USDT",
    "NAORIS/USDT:USDT",
    "MBOX/USDT:USDT",
    "DEGO/USDT:USDT",
    "ANIME/USDT:USDT",
    "REZ/USDT:USDT",
]


# ── Circuit Breaker (espeja al RiskEngine real) ─────────────────────────────
CB_MAX_CONSECUTIVE_LOSSES = 3      # reducir size tras 3 perdidas seguidas
CB_WEEKLY_LOSS_LIMIT_PCT  = 8.0    # pausa completa si semana > -8%
CB_DRAWDOWN_LIMIT_PCT     = 8.0    # pausa completa si drawdown > 8%
CB_REDUCED_SIZE_FACTOR    = 0.5    # reducir position size al 50%
CB_RESUME_AFTER_CANDLES   = 12     # reanudar despues de 12 velas (12h)


# ══════════════════════════════════════════════════════════════════════════════
# CLASIFICACION DE TRADES
# ══════════════════════════════════════════════════════════════════════════════

TRADE_TYPE_PARABOLIC_GENUINE  = "PARABOLIC_GENUINE"
TRADE_TYPE_JENKINS_SPIKE      = "JENKINS_SPIKE"
TRADE_TYPE_SHORT_SQUEEZE      = "SHORT_SQUEEZE"
TRADE_TYPE_PD_REVERSAL        = "PD_REVERSAL"
TRADE_TYPE_MOMENTUM_BUILD     = "MOMENTUM_BUILD"
TRADE_TYPE_ACCUMULATION_BREAK = "ACCUMULATION_BREAK"

RESULT_PERFECTO   = "PERFECTO"
RESULT_BUENO      = "BUENO"
RESULT_BREAK_EVEN = "BREAK_EVEN"
RESULT_SL_HIT     = "SL_HIT"
RESULT_MAX_TIME   = "MAX_TIME"


# ══════════════════════════════════════════════════════════════════════════════
# DATACLASSES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class FullBacktestTrade:
    """Un trade completo simulado vela a vela."""
    # Identificacion
    symbol      : str
    candle_idx  : int
    timestamp   : str

    # Clasificacion
    trade_type  : str
    direction   : str
    result_class: str

    # Senales en el momento de entrada
    scanner_signal : str
    scanner_score  : float
    jens_score     : float
    curvature      : float
    mom_dir        : str
    fuerza_v       : float
    vol_decaying   : bool
    var_24h        : float
    buy_ratio      : float

    # Decision del bot
    approved     : bool
    reject_reason: str = ""

    # Niveles de entrada
    entry_price: float = 0.0
    sl         : float = 0.0
    tp1        : float = 0.0
    tp2        : float = 0.0
    tp3        : float = 0.0
    lev_sug    : int   = 5

    # Resultado real
    exit_price    : float = 0.0
    exit_reason   : str   = ""
    candles_held  : int   = 0
    pnl_pct_raw   : float = 0.0
    pnl_pct_lev   : float = 0.0
    pnl_usdt      : float = 0.0
    max_profit_pct: float = 0.0
    max_loss_pct  : float = 0.0
    tp1_reached   : bool  = False
    tp2_reached   : bool  = False
    tp3_reached   : bool  = False
    sl_hit        : bool  = False

    # Stats engine
    signal_price  : float = 0.0    # = entry_price en backtest (sin slippage observable)
    quality_score : float = 0.0    # calculado en save_results


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _buy_ratio_from_candle(o: float, h: float, l: float, c: float) -> float:
    """
    Aproxima buy_ratio desde datos OHLC cuando no hay order book.
    Usa la posicion del cierre dentro del rango high-low.
    """
    rng = h - l
    if rng < 1e-12:
        return 0.50
    return float(np.clip((c - l) / rng, 0.0, 1.0))


def _classify_trade_type(
    signal   : str,
    curvature: float,
    fuerza_v : float,
    buy_ratio: float,
    mom_dir  : str,
    direction: str,
) -> str:
    """Clasifica el trade por tipo. Orden: mas especifico primero."""
    # SHORT SQUEEZE: BS bajo pero precio subiendo
    if (direction == "LONG"
            and buy_ratio < 0.40
            and mom_dir in ("ACELERANDO", "SUBIENDO")):
        return TRADE_TYPE_SHORT_SQUEEZE

    # PARABOLICA GENUINA: curvatura alta + Jenkins confirma
    if (curvature > PARABOLA_UP_SOFT
            and fuerza_v >= JENKINS_FUERZA_FUERTE
            and "PARAB" in signal.upper()):
        return TRADE_TYPE_PARABOLIC_GENUINE

    # JENKINS SPIKE: fuerza volumetrica alta sin parabola previa
    if fuerza_v >= JENKINS_FUERZA_MIN:
        return TRADE_TYPE_JENKINS_SPIKE

    # P&D REVERSAL: short en agotamiento
    if direction == "SHORT":
        return TRADE_TYPE_PD_REVERSAL

    # MOMENTUM BUILD
    if "MOMENTUM" in signal.upper() or "HIGH PROB" in signal.upper():
        return TRADE_TYPE_MOMENTUM_BUILD

    return TRADE_TYPE_ACCUMULATION_BREAK


def _classify_result(
    tp1_reached: bool,
    tp2_reached: bool,
    tp3_reached: bool,
    sl_hit     : bool,
    pnl_pct    : float,
) -> str:
    if tp3_reached or tp2_reached: return RESULT_PERFECTO
    if tp1_reached:                return RESULT_BUENO
    if sl_hit:                     return RESULT_SL_HIT
    if abs(pnl_pct) <= 0.5:       return RESULT_BREAK_EVEN
    return RESULT_MAX_TIME


# ══════════════════════════════════════════════════════════════════════════════
# SIMULADOR VELA A VELA
# ══════════════════════════════════════════════════════════════════════════════

class CandleByCandle:
    """
    Simula el bot corriendo vela a vela sobre historial real.
    En cada vela calcula TODAS las senales exactamente como lo
    haria el bot en tiempo real, y decide si entrar o no.
    """

    def __init__(self, capital: float = BF_CAPITAL) -> None:
        self.risk             = RiskEngine(capital=capital)
        self.capital          = capital
        self.open_positions   : dict[str, FullBacktestTrade] = {}
        # ── Circuit Breaker state ─────────────────────────────────────────
        self.consecutive_losses : int   = 0
        self.cb_active          : bool  = False
        self.cb_activated_at    : int   = 0
        self.cb_events          : list  = []
        self.capital_peak       : float = capital
        self.weekly_pnl         : dict  = {}
        self.pos_size_factor    : float = 1.0   # 1.0 normal, 0.5 reducido

    def run_symbol(
        self,
        df    : pd.DataFrame,
        symbol: str,
    ) -> list[FullBacktestTrade]:
        """
        Procesa un simbolo completo vela por vela.
        Simula EXACTAMENTE lo que haria el bot en tiempo real.
        """
        closes  = df["close"].values.astype(float)
        highs   = df["high"].values.astype(float)
        lows    = df["low"].values.astype(float)
        opens   = df["open"].values.astype(float)

        n      = len(closes)
        trades : list[FullBacktestTrade] = []
        streak = 0   # velas consecutivas con senal valida

        start = BF_LOOKBACK + 5
        end   = n - BF_MAX_HOLD_CANDLES - 1

        for i in range(start, end):

            # ── Actualizar posiciones abiertas ───────────────────────────
            closed = self._update_open_positions(
                symbol, i, closes, highs, lows
            )
            trades.extend(closed)

            # ── Una posicion por simbolo a la vez ────────────────────────
            if symbol in self.open_positions:
                continue

            # ── Limite global de posiciones simultaneas ──────────────────
            if len(self.open_positions) >= BF_MAX_POSITIONS:
                continue

            # ── Circuit Breaker: reactivar si pasaron suficientes velas ──
            if (self.cb_active
                    and i - self.cb_activated_at >= CB_RESUME_AFTER_CANDLES):
                self.cb_active          = False
                self.pos_size_factor    = 1.0
                self.consecutive_losses = 0
                if self.cb_events:
                    self.cb_events[-1]["saved"] = round(
                        self.capital - self.cb_events[-1]["capital_at"], 2
                    )

            # ── Si CB activo con pausa completa → no entrar ──────────────
            if (self.cb_active
                    and self.cb_events
                    and self.cb_events[-1]["action"] == "PAUSA_COMPLETA"):
                continue

            # ── Ventana de contexto (simula lo que el bot ve en vivo) ────
            w_df = df.iloc[i - BF_LOOKBACK : i + 1].copy()

            # ── 1. Metricas del scanner (dZdt, ATR, MA, etc.) ────────────
            precio      = float(closes[i])
            vol_24h_est = precio * float(df["volume"].iloc[i]) * 24
            try:
                metrics = _compute_metrics(w_df, oi=0.0, vol_24h=vol_24h_est)
            except Exception:
                streak = max(0, streak - 1)
                continue

            # ── 2. Score cuantitativo ────────────────────────────────────
            try:
                score, _components = compute_scanner_score(
                    dZdt_last = metrics["dZdt_last"],
                    dZdt_mean = metrics["dZdt_mean"],
                    dZdt_std  = metrics["dZdt_std"],
                    atr_last  = metrics["atr_last"],
                    atr_mean  = metrics["atr_mean"],
                    mom_last  = metrics["mom"],
                    vol_last  = metrics["vol_last"],
                    vol_mean  = metrics["vol_mean"],
                    ma_score  = metrics["ma_score"],
                    symbol    = symbol,
                )
            except Exception:
                streak = max(0, streak - 1)
                continue

            signal = score_to_signal(score)

            # Incrementar/decrementar streak
            if signal not in ("NORMAL", "ACCUMULATION"):
                streak += 1
            else:
                streak = max(0, streak - 1)

            # ── 3. Curvatura parabolica ──────────────────────────────────
            curvature = float(metrics.get("curv", 0.0))
            if curvature == 0.0:
                try:
                    curvature = float(detect_parabola(
                        closes[max(0, i - 30) : i + 1]
                    ))
                except Exception:
                    curvature = 0.0

            # ── 4. Buy ratio desde OHLC ──────────────────────────────────
            buy_ratio = _buy_ratio_from_candle(
                opens[i], highs[i], lows[i], closes[i]
            )

            # ── 5. Jens Score ────────────────────────────────────────────
            atr_now = float(metrics["atr_last"])
            try:
                jens_d   = calculate_jens_score(w_df, atr=atr_now)
                jens_val = float(jens_d.get("score", 0.0))
            except Exception:
                jens_d   = {"score": 0.0}
                jens_val = 0.0

            # ── 6. Jenkins fuerza volumetrica ────────────────────────────
            fuerza_v = 0.0
            lev_sug  = BF_LEVERAGE
            if _JENKINS_OK:
                try:
                    jr = calculate_jenkins_metrics(w_df, symbol)
                    if jr is not None:
                        fuerza_v = float(jr.fuerza_v)
                        lev_sug  = int(jr.lev_sug)
                except Exception:
                    pass

            # ── 7. Metricas de precio ────────────────────────────────────
            # En modo historico 1d, 24 velas atras son 24 DIAS, no 24 horas.
            # Ajuste: usar 1 vela atras (= 24h anteriores) para reproducir
            # la semantica original del gate var_24h del risk_engine.
            _var24_lookback = 1 if _HISTORICAL_TF == "1d" else 24
            ref24   = closes[max(0, i - _var24_lookback)]
            var_24h = ((precio - ref24) / ref24 * 100) if ref24 > 0 else 0.0

            mom_dir      = str(metrics.get("mom_dir", "NEUTRAL"))
            vol_decaying = bool(metrics.get("vol_decaying", False))

            # ── 8. SHORT SQUEEZE ─────────────────────────────────────────
            is_squeeze = (
                buy_ratio < 0.40
                and mom_dir in ("ACELERANDO", "SUBIENDO")
                and var_24h < 15
            )
            if is_squeeze and signal not in ("HIGH PROB PUMP",):
                signal = "SHORT SQUEEZE"

            # ── 9. Direction ─────────────────────────────────────────────
            is_parab_down = curvature < PARABOLA_DOWN_SOFT
            direction     = "SHORT" if is_parab_down else "LONG"

            # ── 10. Tipo de trade ────────────────────────────────────────
            trade_type = _classify_trade_type(
                signal, curvature, fuerza_v,
                buy_ratio, mom_dir, direction,
            )

            # ── 11. Timestamp ────────────────────────────────────────────
            try:
                ts = str(df.index[i])
            except Exception:
                ts = datetime.now(timezone.utc).isoformat()

            # ── 12. Evaluar entrada con RiskEngine ───────────────────────
            scanner_row = {
                "symbol"       : symbol,
                "price"        : precio,
                "signal"       : signal,
                "score"        : score,
                "var_24h"      : var_24h,
                "mom_dir"      : mom_dir,
                "buy_ratio"    : buy_ratio,
                "streak"       : streak,
                "vol_24h"      : vol_24h_est,
                "atr_last"     : atr_now,
                "atr_mean"     : float(metrics["atr_mean"]),
                "is_parab_up"  : curvature > PARABOLA_UP_SOFT,
                "is_parab_down": is_parab_down,
                "parab_label"  : ("PARAB_DOWN" if is_parab_down else
                                  ("PARAB_UP" if curvature > PARABOLA_UP_SOFT
                                   else "NEUTRAL")),
                "jens_score"   : jens_val,
                "is_squeeze"   : is_squeeze,
                "funding_rate" : 0.0,   # sin datos en backtest
                "fuerza_v"     : fuerza_v,
                "vol_decaying" : vol_decaying,
            }
            eval_r = self.risk.evaluate_entry(scanner_row, jens_d, df=None)

            if not eval_r["approved"]:
                t = FullBacktestTrade(
                    symbol=symbol, candle_idx=i, timestamp=ts,
                    trade_type=trade_type, direction=direction,
                    result_class="REJECTED",
                    scanner_signal=signal,
                    scanner_score=round(score, 2),
                    jens_score=round(jens_val, 2),
                    curvature=round(curvature, 4),
                    mom_dir=mom_dir, fuerza_v=round(fuerza_v, 3),
                    vol_decaying=vol_decaying,
                    var_24h=round(var_24h, 2),
                    buy_ratio=round(buy_ratio, 3),
                    approved=False,
                    reject_reason=eval_r.get("reason", ""),
                    lev_sug=lev_sug,
                )
                trades.append(t)
                continue

            # ── Trade aprobado: abrir posicion ───────────────────────────
            entry = precio * (1.0 + BF_SLIPPAGE_PCT / 100.0)

            t = FullBacktestTrade(
                symbol=symbol, candle_idx=i, timestamp=ts,
                trade_type=trade_type,
                direction=str(eval_r["direction"]),
                result_class="",
                scanner_signal=signal,
                scanner_score=round(score, 2),
                jens_score=round(jens_val, 2),
                curvature=round(curvature, 4),
                mom_dir=mom_dir, fuerza_v=round(fuerza_v, 3),
                vol_decaying=vol_decaying,
                var_24h=round(var_24h, 2),
                buy_ratio=round(buy_ratio, 3),
                approved=True, reject_reason="",
                entry_price=round(entry, 8),
                sl=round(eval_r["sl"], 8),
                tp1=round(eval_r["tp1"], 8),
                tp2=round(eval_r["tp2"], 8),
                tp3=round(eval_r["tp3"], 8),
                lev_sug=lev_sug,
            )
            self.open_positions[symbol] = t

        # ── Cerrar posiciones abiertas al final del historial ────────────────
        if symbol in self.open_positions:
            t = self.open_positions[symbol]
            if t.exit_price == 0.0:
                self._close_trade(t, float(closes[-1]), "END_OF_DATA",
                                  n - 1 - t.candle_idx)
                trades.append(t)
            del self.open_positions[symbol]

        return trades

    # ── Gestion de posiciones abiertas ──────────────────────────────────────

    def _update_open_positions(
        self,
        symbol: str,
        i     : int,
        closes: np.ndarray,
        highs : np.ndarray,
        lows  : np.ndarray,
    ) -> list[FullBacktestTrade]:
        """Verifica SL, TPs y trailing en la vela actual."""
        if symbol not in self.open_positions:
            return []

        t    = self.open_positions[symbol]
        h    = float(highs[i])
        l    = float(lows[i])
        c    = float(closes[i])
        held = i - t.candle_idx

        # Tracking max profit/loss
        if t.direction == "LONG":
            t.max_profit_pct = max(t.max_profit_pct,
                (h - t.entry_price) / t.entry_price * 100)
            t.max_loss_pct   = min(t.max_loss_pct,
                (l - t.entry_price) / t.entry_price * 100)
        else:
            t.max_profit_pct = max(t.max_profit_pct,
                (t.entry_price - l) / t.entry_price * 100)
            t.max_loss_pct   = min(t.max_loss_pct,
                (t.entry_price - h) / t.entry_price * 100)

        # Trailing stop dinamico (activar tras TP1)
        if t.tp1_reached:
            atr_proxy = max(h - l, t.entry_price * 0.005)
            if t.direction == "LONG":
                new_trail = c - atr_proxy * TRAILING_ATR_MULT
                t.sl = max(t.sl, new_trail)
            else:
                new_trail = c + atr_proxy * TRAILING_ATR_MULT
                t.sl = min(t.sl, new_trail)

        # Verificar SL
        if t.direction == "LONG" and l <= t.sl:
            self._close_trade(t, t.sl, "SL", held)
            del self.open_positions[symbol]
            return [t]
        if t.direction == "SHORT" and h >= t.sl:
            self._close_trade(t, t.sl, "SL", held)
            del self.open_positions[symbol]
            return [t]

        # Verificar TPs en orden
        if t.direction == "LONG":
            if not t.tp1_reached and h >= t.tp1:
                t.tp1_reached = True
            if t.tp1_reached and not t.tp2_reached and h >= t.tp2:
                t.tp2_reached = True
            if t.tp2_reached and not t.tp3_reached and h >= t.tp3:
                t.tp3_reached = True
                self._close_trade(t, t.tp3, "TP3", held)
                del self.open_positions[symbol]
                return [t]
        else:
            if not t.tp1_reached and l <= t.tp1:
                t.tp1_reached = True
            if t.tp1_reached and not t.tp2_reached and l <= t.tp2:
                t.tp2_reached = True
            if t.tp2_reached and not t.tp3_reached and l <= t.tp3:
                t.tp3_reached = True
                self._close_trade(t, t.tp3, "TP3", held)
                del self.open_positions[symbol]
                return [t]

        # Tiempo maximo en posicion
        if held >= BF_MAX_HOLD_CANDLES:
            self._close_trade(t, c, "MAX_TIME", held)
            del self.open_positions[symbol]
            return [t]

        return []

    def _close_trade(
        self,
        t         : FullBacktestTrade,
        exit_price: float,
        reason    : str,
        held      : int,
    ) -> None:
        """Cierra un trade y calcula PnL."""
        t.exit_price   = round(exit_price, 8)
        t.exit_reason  = reason
        t.candles_held = held
        t.sl_hit       = (reason == "SL")

        if t.direction == "LONG":
            raw = (exit_price - t.entry_price) / t.entry_price * 100
        else:
            raw = (t.entry_price - exit_price) / t.entry_price * 100

        # Descontar fees (ida + vuelta)
        t.pnl_pct_raw = round(raw - BF_FEE_PCT * 2, 4)
        t.pnl_pct_lev = round(t.pnl_pct_raw * BF_LEVERAGE, 4)
        pos_size      = BF_CAPITAL * BF_RISK_PER_TRADE * self.pos_size_factor
        t.pnl_usdt    = round(pos_size * t.pnl_pct_lev / 100.0, 2)

        t.result_class = _classify_result(
            t.tp1_reached, t.tp2_reached, t.tp3_reached,
            t.sl_hit, t.pnl_pct_raw,
        )

        # Actualizar circuit breaker tras cada cierre
        self._update_circuit_breaker(t, t.candle_idx + held)


    def _update_circuit_breaker(
        self,
        trade     : FullBacktestTrade,
        candle_idx: int,
    ) -> None:
        """
        Actualiza el circuit breaker despues de cada trade cerrado.
        Tres condiciones de activacion:
          1. 3 perdidas consecutivas → reducir size al 50%
          2. Perdida semanal > -8%   → pausa completa
          3. Drawdown > 8%           → pausa completa
        """
        # Actualizar racha de perdidas
        if trade.pnl_usdt <= 0:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0

        # Actualizar capital y peak
        self.capital      += trade.pnl_usdt
        self.capital_peak  = max(self.capital_peak, self.capital)
        drawdown_pct       = (self.capital_peak - self.capital) / self.capital_peak * 100

        # Actualizar PnL semanal (168 velas = 7 dias x 24h en 15m; 7 velas en 1d)
        _week_size = 7 if _HISTORICAL_TF == "1d" else 168
        week = candle_idx // _week_size
        self.weekly_pnl[week] = self.weekly_pnl.get(week, 0.0) + trade.pnl_usdt
        weekly_loss_pct = self.weekly_pnl.get(week, 0.0) / BF_CAPITAL * 100

        if self.cb_active:
            return   # ya activo — esperar a que expire

        # Condicion 1: 3 perdidas consecutivas → reducir size
        if self.consecutive_losses >= CB_MAX_CONSECUTIVE_LOSSES:
            self.cb_active       = True
            self.cb_activated_at = candle_idx
            self.pos_size_factor = CB_REDUCED_SIZE_FACTOR
            self.cb_events.append({
                "candle"    : candle_idx,
                "reason"    : f"{CB_MAX_CONSECUTIVE_LOSSES} perdidas consecutivas",
                "action"    : "REDUCIR_SIZE_50%",
                "capital_at": round(self.capital, 2),
                "saved"     : None,
            })
            return

        # Condicion 2: perdida semanal > 8%
        if weekly_loss_pct <= -CB_WEEKLY_LOSS_LIMIT_PCT:
            self.cb_active       = True
            self.cb_activated_at = candle_idx
            self.pos_size_factor = 0.0   # pausa completa
            self.cb_events.append({
                "candle"    : candle_idx,
                "reason"    : f"Perdida semanal {weekly_loss_pct:.1f}%",
                "action"    : "PAUSA_COMPLETA",
                "capital_at": round(self.capital, 2),
                "saved"     : None,
            })
            return

        # Condicion 3: drawdown > 8%
        if drawdown_pct >= CB_DRAWDOWN_LIMIT_PCT:
            self.cb_active       = True
            self.cb_activated_at = candle_idx
            self.pos_size_factor = 0.0   # pausa completa
            self.cb_events.append({
                "candle"    : candle_idx,
                "reason"    : f"Drawdown {drawdown_pct:.1f}%",
                "action"    : "PAUSA_COMPLETA",
                "capital_at": round(self.capital, 2),
                "saved"     : None,
            })


# ══════════════════════════════════════════════════════════════════════════════
# DIAGNOSTICO AUTOMATICO
# ══════════════════════════════════════════════════════════════════════════════

class AutoDiagnostic:
    """
    Analiza trades cerrados, detecta patrones y propone mejoras
    de parametros con evidencia cuantitativa.
    """

    def analyze(
        self,
        trades   : list[FullBacktestTrade],
        simulator: "CandleByCandle | None" = None,
    ) -> dict:
        """
        Diagnostico completo con 4 metricas de riesgo real:
          1. Expectativa por trade (la metrica que no miente)
          2. Recovery Factor
          3. Trade destructor
          4. Consistencia semanal
          + Resumen del circuit breaker
        """
        approved = [t for t in trades
                    if t.approved and t.result_class != "REJECTED"]
        if not approved:
            return {"status": "SIN_DATOS", "on_track": False,
                    "wr": 0.0, "pf": 0.0, "total_pnl": 0.0,
                    "n_trades": 0, "type_stats": {}, "proposals": [],
                    "expectativa": 0.0, "avg_win": 0.0, "avg_loss": 0.0,
                    "recovery_factor": 0.0, "max_drawdown_usdt": 0.0,
                    "max_drawdown_pct": 0.0, "destructor_found": False,
                    "destructor": None, "worst_week_pct": 0.0,
                    "best_week_pct": 0.0, "n_weeks_pos": 0,
                    "n_weeks_neg": 0, "cb_summary": None}

        won  = [t for t in approved if t.pnl_usdt > 0]
        lost = [t for t in approved if t.pnl_usdt <= 0]
        wr   = len(won) / len(approved) * 100

        sum_won  = sum(t.pnl_usdt for t in won)
        sum_lost = abs(sum(t.pnl_usdt for t in lost))
        pf       = sum_won / sum_lost if sum_lost > 0 else 99.0
        total    = sum(t.pnl_usdt for t in approved)

        # ── METRICA 1: EXPECTATIVA POR TRADE ─────────────────────────────
        # La unica metrica que no miente sobre la rentabilidad real.
        # E = (WR * avg_win) - ((1-WR) * avg_loss)
        avg_win  = sum_won  / len(won)  if won  else 0.0
        avg_loss = sum_lost / len(lost) if lost else 0.0
        expectativa = (wr / 100 * avg_win) - ((1 - wr / 100) * avg_loss)

        # ── METRICA 2: RECOVERY FACTOR ────────────────────────────────────
        # PnL total / Max Drawdown. Si RF > 2.0 las ganancias justifican el riesgo.
        cumulative = 0.0
        peak_cum   = 0.0
        max_dd     = 0.0
        for t in approved:
            cumulative += t.pnl_usdt
            if cumulative > peak_cum:
                peak_cum = cumulative
            dd = peak_cum - cumulative
            if dd > max_dd:
                max_dd = dd

        recovery_factor = total / max_dd if max_dd > 0 else 99.0

        # ── METRICA 3: TRADE DESTRUCTOR ───────────────────────────────────
        # Un solo trade que domina el PnL = el sistema depende de suerte.
        destructor_found   = False
        destructor_details = None
        if abs(total) > 1e-9:
            for t in approved:
                pct_of_total = abs(t.pnl_usdt) / abs(total) * 100
                if pct_of_total > 15:
                    destructor_found   = True
                    destructor_details = {
                        "symbol": t.symbol,
                        "pnl"   : t.pnl_usdt,
                        "pct"   : round(pct_of_total, 1),
                        "tipo"  : "GANADOR" if t.pnl_usdt > 0 else "PERDEDOR",
                    }
                    break

        # ── METRICA 4: CONSISTENCIA SEMANAL ──────────────────────────────
        # Agrupar por semana (168 velas=7 dias en 15m; 7 velas en 1d)
        _week_size = 7 if _HISTORICAL_TF == "1d" else 168
        weekly: dict[int, float] = {}
        for t in approved:
            week = t.candle_idx // _week_size
            weekly[week] = weekly.get(week, 0.0) + t.pnl_usdt

        worst_week     = min(weekly.values()) if weekly else 0.0
        best_week      = max(weekly.values()) if weekly else 0.0
        n_weeks_pos    = sum(1 for v in weekly.values() if v > 0)
        n_weeks_neg    = sum(1 for v in weekly.values() if v <= 0)
        worst_week_pct = worst_week / BF_CAPITAL * 100

        # ── RESUMEN CIRCUIT BREAKER ───────────────────────────────────────
        cb_summary = None
        _sim = simulator
        if _sim is not None and hasattr(_sim, "cb_events"):
            total_saved = sum(
                e.get("saved") or 0 for e in _sim.cb_events
            )
            cb_summary = {
                "activaciones" : len(_sim.cb_events),
                "capital_saved": round(total_saved, 2),
                "events"       : _sim.cb_events[:5],
            }

        proposals: list[dict] = []

        # ── PROPUESTA: Expectativa negativa (CRITICO) ─────────────────────
        if expectativa < 0:
            proposals.append({
                "tipo"     : "EXPECTATIVA_NEGATIVA",
                "evidencia": (f"E = ${expectativa:.2f}/trade "
                              f"(avg_win=${avg_win:.2f}, avg_loss=${avg_loss:.2f})"),
                "propuesta": ("El sistema PIERDE dinero por trade. "
                              "Aumentar TP o reducir SL para mejorar avg_win/avg_loss"),
                "impacto"  : "CRITICO",
            })
        elif expectativa < 1.0:
            proposals.append({
                "tipo"     : "EXPECTATIVA_MARGINAL",
                "evidencia": f"E = ${expectativa:.2f}/trade — muy bajo",
                "propuesta": "Subir TP1_ATR_MULT para aumentar avg_win",
                "impacto"  : "ALTO",
            })

        # ── PROPUESTA: Trade destructor ───────────────────────────────────
        if destructor_found and destructor_details:
            proposals.append({
                "tipo"     : "TRADE_DESTRUCTOR",
                "evidencia": (f"{destructor_details['symbol'].replace('/USDT:USDT','').replace('/USDT','')} "
                              f"{destructor_details['tipo']} representa "
                              f"{destructor_details['pct']:.0f}% del PnL total"),
                "propuesta": ("Sistema depende de un solo trade. "
                              "Ampliar a 90 dias o mas simbolos para validar."),
                "impacto"  : "ALTO",
            })

        # ── PROPUESTA: Semana catastrofica ────────────────────────────────
        if worst_week_pct < -8:
            proposals.append({
                "tipo"     : "SEMANA_CATASTROFICA",
                "evidencia": f"Peor semana: {worst_week_pct:.1f}% del capital",
                "propuesta": ("Una semana puede destruir el capital. "
                              "Circuit breaker -8% semanal es OBLIGATORIO en produccion."),
                "impacto"  : "CRITICO",
            })

        # ── PROPUESTA: Recovery Factor bajo ──────────────────────────────
        if recovery_factor < 1.0:
            proposals.append({
                "tipo"     : "RECOVERY_FACTOR_BAJO",
                "evidencia": f"RF = {recovery_factor:.2f} (meta: > 2.0)",
                "propuesta": ("Las ganancias no compensan el drawdown. "
                              "Reducir riesgo por trade o mejorar los TP."),
                "impacto"  : "ALTO",
            })

        # ── Propuestas existentes ─────────────────────────────────────────
        type_stats: dict[str, dict] = {}
        for t in approved:
            s = type_stats.setdefault(t.trade_type,
                                      {"won": 0, "lost": 0, "pnl": 0.0})
            if t.pnl_usdt > 0:
                s["won"] += 1
            else:
                s["lost"] += 1
            s["pnl"] += t.pnl_usdt

        for ttype, s in type_stats.items():
            n_t  = s["won"] + s["lost"]
            wr_t = s["won"] / n_t * 100 if n_t > 0 else 0
            if n_t >= 3 and wr_t < 40:
                proposals.append({
                    "tipo"     : "DESACTIVAR_TIPO",
                    "evidencia": f"{ttype}: WR={wr_t:.0f}% en {n_t} trades",
                    "propuesta": f"Subir filtros para {ttype} o desactivarlo",
                    "impacto"  : "ALTO",
                })

        fuerza_won  = [t.fuerza_v for t in won  if t.fuerza_v > 0]
        fuerza_lost = [t.fuerza_v for t in lost if t.fuerza_v > 0]
        if fuerza_won and fuerza_lost:
            avg_fw  = float(np.mean(fuerza_won))
            avg_fl  = float(np.mean(fuerza_lost))
            if avg_fw > avg_fl * 1.3:
                opt_th = float(np.percentile(fuerza_won, 25))
                proposals.append({
                    "tipo"     : "AJUSTAR_JENKINS_MIN",
                    "evidencia": (f"Ganadores: fuerza {avg_fw:.1f}x "
                                  f"vs perdedores {avg_fl:.1f}x"),
                    "propuesta": (f"Subir JENKINS_FUERZA_MIN de "
                                  f"{JENKINS_FUERZA_MIN:.2f} a {opt_th:.1f}"),
                    "impacto"  : "ALTO",
                })

        jens_won  = [t.jens_score for t in won]
        jens_lost = [t.jens_score for t in lost]
        if jens_won and jens_lost:
            avg_jw = float(np.mean(jens_won))
            avg_jl = float(np.mean(jens_lost))
            if avg_jw > avg_jl + 10:
                opt_jens = float(np.percentile(jens_won, 25))
                proposals.append({
                    "tipo"     : "AJUSTAR_JENS_MIN",
                    "evidencia": f"Jens ganadores: {avg_jw:.0f} vs perdedores: {avg_jl:.0f}",
                    "propuesta": (f"Subir MIN_JENS_SCORE de "
                                  f"{MIN_JENS_SCORE} a {opt_jens:.0f}"),
                    "impacto"  : "MEDIO",
                })

        n_tp3 = sum(1 for t in approved if t.tp3_reached)
        if len(approved) >= 10 and n_tp3 / len(approved) < 0.05:
            proposals.append({
                "tipo"     : "REDUCIR_TP3",
                "evidencia": (f"TP3 alcanzado {n_tp3}/{len(approved)} veces "
                              f"({n_tp3 / len(approved) * 100:.0f}%)"),
                "propuesta": (f"Reducir TP3_ATR_MULT de "
                              f"{TP3_ATR_MULT} a {TP3_ATR_MULT * 0.7:.1f}"),
                "impacto"  : "MEDIO",
            })

        pct_sl = sum(1 for t in approved if t.sl_hit) / len(approved) * 100
        if pct_sl > 60:
            proposals.append({
                "tipo"     : "AMPLIAR_SL",
                "evidencia": f"SL activado en {pct_sl:.0f}% de los trades",
                "propuesta": (f"Subir SL_ATR_MULT de "
                              f"{SL_ATR_MULT_NORMAL} a "
                              f"{SL_ATR_MULT_NORMAL * 1.3:.1f}"),
                "impacto"  : "ALTO",
            })

        neg24_won  = [t for t in won  if t.var_24h < -3]
        neg24_lost = [t for t in lost if t.var_24h < -3]
        n_neg = len(neg24_won) + len(neg24_lost)
        if n_neg >= 5:
            wr_neg = len(neg24_won) / n_neg * 100
            if wr_neg >= 60:
                proposals.append({
                    "tipo"     : "PERMITIR_VAR24H_NEGATIVO",
                    "evidencia": (f"Trades con var24h < -3%: "
                                  f"WR={wr_neg:.0f}% ({n_neg} casos)"),
                    "propuesta": "Relajar filtro de var24h — rebotes frecuentes",
                    "impacto"  : "ALTO",
                })

        # ── Veredicto ────────────────────────────────────────────────────
        if expectativa < 0:
            status = "SISTEMA_PERDEDOR"
        elif wr >= 60 and pf >= 2.0:
            status = "EXCELENTE"
        elif wr >= 52 and pf >= 1.5:
            status = "EN_CAMINO"
        elif wr >= 45:
            status = "MARGINAL"
        else:
            status = "NECESITA_AJUSTES"

        on_track = (
            wr >= 52
            and pf >= 1.5
            and total > 0
            and expectativa > 0
            and recovery_factor > 1.0
        )

        return {
            "status"           : status,
            "on_track"         : on_track,
            "wr"               : round(wr, 1),
            "pf"               : round(pf, 2),
            "total_pnl"        : round(total, 2),
            "n_trades"         : len(approved),
            "type_stats"       : type_stats,
            "proposals"        : proposals,
            # Metricas de riesgo real
            "expectativa"      : round(expectativa, 2),
            "avg_win"          : round(avg_win, 2),
            "avg_loss"         : round(avg_loss, 2),
            "recovery_factor"  : round(recovery_factor, 2),
            "max_drawdown_usdt": round(max_dd, 2),
            "max_drawdown_pct" : round(max_dd / BF_CAPITAL * 100, 1),
            "destructor_found" : destructor_found,
            "destructor"       : destructor_details,
            "worst_week_pct"   : round(worst_week_pct, 1),
            "best_week_pct"    : round(best_week / BF_CAPITAL * 100, 1),
            "n_weeks_pos"      : n_weeks_pos,
            "n_weeks_neg"      : n_weeks_neg,
            "cb_summary"       : cb_summary,
        }


# ══════════════════════════════════════════════════════════════════════════════
# REPORTE COMPLETO
# ══════════════════════════════════════════════════════════════════════════════

def _print_trade_rows(trades: list[FullBacktestTrade]) -> None:
    print(f"  {'Simbolo':<12} {'Tipo':<22} {'Dir':<6} "
          f"{'PnL%':>7} {'PnL$':>8} {'Salida':>9} {'Fza':>5}")
    for t in trades:
        sym  = t.symbol.replace("/USDT:USDT", "").replace("/USDT", "")
        sign = "+" if t.pnl_usdt >= 0 else ""
        print(f"  {sym:<12} {t.trade_type:<22} {t.direction:<6} "
              f"{sign}{t.pnl_pct_lev:>6.1f}% "
              f"${t.pnl_usdt:>+7.2f} "
              f"{t.exit_reason:>9} "
              f"{t.fuerza_v:>4.1f}x")


def print_full_report(
    trades    : list[FullBacktestTrade],
    diagnostic: dict,
    days      : int,
    n_symbols : int,
) -> None:
    SEP  = "=" * 70
    SEP2 = "-" * 70

    approved  = [t for t in trades if t.approved and t.result_class != "REJECTED"]
    won       = [t for t in approved if t.pnl_usdt > 0]
    total_pnl = sum(t.pnl_usdt for t in approved)
    wr        = diagnostic["wr"]
    pf        = diagnostic["pf"]

    print(f"\n+{SEP}")
    print(f"  BACKTEST COMPLETO - BOT VELA A VELA")
    print(f"  {days} dias x top {n_symbols} simbolos x {BF_LEVERAGE}x leverage")
    print(f"  Capital: ${BF_CAPITAL:,.0f}  |  "
          f"{BF_RISK_PER_TRADE*100:.0f}% riesgo/trade  |  "
          f"Jenkins: {'OK' if _JENKINS_OK else 'no disponible'}")
    print(f"+{SEP}")

    # ── Resumen general ──────────────────────────────────────────────────────
    print(f"\n  RESULTADO GENERAL")
    print(f"  {SEP2}")
    print(f"  Trades ejecutados  : {len(approved)}")
    print(f"  Trades ganadores   : {len(won)}")
    print(f"  Win Rate           : {wr:.1f}%  "
          f"{'[OK]' if wr >= 52 else '[~]' if wr >= 45 else '[!!]'}")
    print(f"  Profit Factor      : {pf:.2f}   "
          f"{'[OK]' if pf >= 1.5 else '[!!]'}")
    print(f"  PnL total          : ${total_pnl:+,.2f}")
    print(f"  Capital final      : ${BF_CAPITAL + total_pnl:,.2f}")
    print(f"  Rechazados         : "
          f"{sum(1 for t in trades if not t.approved)}")

    # ── Por tipo de movimiento ───────────────────────────────────────────────
    print(f"\n  POR TIPO DE MOVIMIENTO")
    print(f"  {SEP2}")
    print(f"  {'Tipo':<25} {'N':>5} {'WR':>6} {'PnL':>10}")

    by_type: dict[str, list] = {}
    for t in approved:
        by_type.setdefault(t.trade_type, []).append(t)

    for ttype, group in sorted(
        by_type.items(),
        key=lambda x: sum(t.pnl_usdt for t in x[1]),
        reverse=True,
    ):
        g_won = sum(1 for t in group if t.pnl_usdt > 0)
        g_wr  = g_won / len(group) * 100
        g_pnl = sum(t.pnl_usdt for t in group)
        icon  = "[OK]" if g_wr >= 52 else "[~]" if g_wr >= 42 else "[!!]"
        print(f"  {icon} {ttype:<23} {len(group):>5} "
              f"{g_wr:>5.0f}% ${g_pnl:>+8.2f}")

    # ── Por resultado ────────────────────────────────────────────────────────
    print(f"\n  POR RESULTADO")
    print(f"  {SEP2}")
    by_result: dict[str, int] = {}
    for t in approved:
        by_result[t.result_class] = by_result.get(t.result_class, 0) + 1

    order = [RESULT_PERFECTO, RESULT_BUENO, RESULT_BREAK_EVEN,
             RESULT_MAX_TIME, RESULT_SL_HIT]
    for r in order:
        n   = by_result.get(r, 0)
        pct = n / len(approved) * 100 if approved else 0
        bar = "#" * int(pct / 5)
        print(f"  {r:<12} {n:>4} ({pct:>4.0f}%)  {bar}")

    # ── Top trades ───────────────────────────────────────────────────────────
    if approved:
        print(f"\n  TOP 5 MEJORES TRADES")
        print(f"  {SEP2}")
        _print_trade_rows(
            sorted(approved, key=lambda t: t.pnl_usdt, reverse=True)[:5]
        )

        print(f"\n  TOP 5 PEORES TRADES")
        print(f"  {SEP2}")
        _print_trade_rows(sorted(approved, key=lambda t: t.pnl_usdt)[:5])

    # ── Metricas de riesgo real ──────────────────────────────────────────────
    print(f"\n  METRICAS DE RIESGO REAL")
    print(f"  {SEP2}")

    exp     = diagnostic.get("expectativa", 0.0)
    exp_tag = "[OK]" if exp > 1.0 else "[~]" if exp > 0 else "[!!]"
    print(f"  {exp_tag} Expectativa/trade  : ${exp:>+7.2f}  "
          f"(avg_win=${diagnostic.get('avg_win', 0):.2f}  "
          f"avg_loss=${diagnostic.get('avg_loss', 0):.2f})")
    if exp < 0:
        print(f"       ALERTA: El bot PIERDE ${abs(exp):.2f} por trade en promedio")
        print(f"       Aunque el WR sea {wr:.0f}%, el sistema es PERDEDOR")

    rf      = diagnostic.get("recovery_factor", 0.0)
    dd_pct  = diagnostic.get("max_drawdown_pct", 0.0)
    dd_usd  = diagnostic.get("max_drawdown_usdt", 0.0)
    rf_tag  = "[OK]" if rf >= 2.0 else "[~]" if rf >= 1.0 else "[!!]"
    print(f"  {rf_tag} Recovery Factor    : {rf:>6.2f}    (meta: > 2.0)")
    print(f"       Max Drawdown: ${dd_usd:.2f} ({dd_pct:.1f}% del capital)")

    ww      = diagnostic.get("worst_week_pct", 0.0)
    bw      = diagnostic.get("best_week_pct", 0.0)
    nwp     = diagnostic.get("n_weeks_pos", 0)
    nwn     = diagnostic.get("n_weeks_neg", 0)
    ww_tag  = "[OK]" if ww > -8 else "[~]" if ww > -12 else "[!!]"
    print(f"  {ww_tag} Semanas positivas  : {nwp}/{nwp+nwn}  "
          f"mejor: {bw:>+.1f}%  peor: {ww:>+.1f}%")

    dest = diagnostic.get("destructor_found", False)
    if dest and diagnostic.get("destructor"):
        d = diagnostic["destructor"]
        sym_d = d["symbol"].replace("/USDT:USDT", "").replace("/USDT", "")
        print(f"  [~]  Trade dominante    : "
              f"{sym_d} {d['tipo']} ${d['pnl']:+.2f} = {d['pct']:.0f}% del PnL")
        print(f"       Necesitas mas trades para validar estadisticamente")
    else:
        print(f"  [OK] Sin trade dominante: PnL distribuido correctamente")

    # ── Circuit Breaker ──────────────────────────────────────────────────────
    cb = diagnostic.get("cb_summary")
    if cb is not None:
        print(f"\n  CIRCUIT BREAKER — Simulacion")
        print(f"  {SEP2}")
        if cb["activaciones"] == 0:
            print(f"  [OK] No se activo en todo el periodo")
            print(f"       El bot habria operado sin interrupciones")
        else:
            saved_tag = "[OK]" if cb["capital_saved"] > 0 else "[~]"
            print(f"  [!]  Activaciones      : {cb['activaciones']} veces")
            print(f"  {saved_tag} Capital protegido  : ${cb['capital_saved']:+.2f}")
            print(f"\n  Detalle de activaciones:")
            for e in cb["events"][:3]:
                saved_str = (f"protegido ${e['saved']:+.2f}"
                             if e.get("saved") is not None else "en curso")
                print(f"    Vela {e['candle']:>5}  "
                      f"[{e['action']}]  "
                      f"Capital: ${e['capital_at']:.0f}  -> {saved_str}")
                print(f"             Razon: {e['reason']}")

    # ── Diagnostico automatico ───────────────────────────────────────────────
    print(f"\n+{SEP}")
    status_map = {
        "SISTEMA_PERDEDOR": "SISTEMA PERDEDOR [!!]",
        "EXCELENTE"       : "EXCELENTE",
        "EN_CAMINO"       : "EN_CAMINO",
        "MARGINAL"        : "MARGINAL [!]",
        "NECESITA_AJUSTES": "NECESITA AJUSTES [!!]",
        "SIN_DATOS"       : "SIN DATOS",
    }
    print(f"  DIAGNOSTICO: {status_map.get(diagnostic['status'], diagnostic['status'])}")
    print(f"  {SEP2}")

    if diagnostic["on_track"]:
        print(f"  El bot va por BUEN camino")
        print(f"    WR {wr:.0f}% y PF {pf:.2f} cumplen los criterios minimos")
        print(f"    PnL positivo: ${total_pnl:+.2f}")
    else:
        print(f"  El bot NECESITA ajustes antes de operar con dinero real")

    proposals = diagnostic.get("proposals", [])
    if proposals:
        print(f"\n  PROPUESTAS DE MEJORA ({len(proposals)} encontradas)")
        print(f"  {SEP2}")
        for idx, p in enumerate(proposals, 1):
            print(f"\n  [{idx}] {p['tipo']}  [impacto: {p['impacto']}]")
            print(f"      Evidencia : {p['evidencia']}")
            print(f"      Propuesta : {p['propuesta']}")
    else:
        print(f"\n  Sin propuestas — parametros actuales son optimos")

    # ── Veredicto para testnet ───────────────────────────────────────────────
    print(f"\n+{SEP}")
    print(f"  LISTO PARA TESTNET?")
    print(f"  {SEP2}")

    exp_v = diagnostic.get("expectativa", 0.0)
    rf_v  = diagnostic.get("recovery_factor", 0.0)
    dd_v  = diagnostic.get("max_drawdown_pct", 0.0)
    ww_v  = diagnostic.get("worst_week_pct", 0.0)

    criteria = {
        f"Expectativa > $0/trade (actual: ${exp_v:+.2f})"       : exp_v > 0,
        f"Win Rate >= 52% (actual: {wr:.0f}%)"                   : wr >= 52,
        f"Profit Factor >= 1.5 (actual: {pf:.2f})"               : pf >= 1.5,
        f"Recovery Factor >= 1.5 (actual: {rf_v:.2f})"           : rf_v >= 1.5,
        f"Max DD <= 12% (actual: {dd_v:.1f}%)"                   : dd_v <= 12,
        f"Peor semana > -8% (actual: {ww_v:.1f}%)"               : ww_v > -8,
        f"Trades >= 30 (actual: {len(approved)})"                 : len(approved) >= 30,
        f"PnL positivo (actual: ${total_pnl:+.0f})"              : total_pnl > 0,
    }

    for crit, passes in criteria.items():
        print(f"  {'[OK]' if passes else '[!!]':<6} {crit}")

    all_pass = all(criteria.values())
    n_fail   = sum(1 for v in criteria.values() if not v)
    proposals = diagnostic.get("proposals", [])
    print()

    if all_pass:
        print(f"  APROBADO PARA TESTNET — todos los criterios cumplidos")
        print(f"  Siguiente paso:")
        print(f"    1. Activar Binance Testnet en config")
        print(f"    2. Correr 1 semana en testnet")
        print(f"    3. Si resultados coinciden -> dinero real")
    elif exp_v < 0:
        print(f"  SISTEMA PERDEDOR — la expectativa negativa es bloqueante")
        print(f"  El WR no importa si pierdes dinero por trade")
        first_prop = proposals[0]["propuesta"] if proposals else "revisar TP/SL"
        print(f"  Aplicar primero: {first_prop}")
    else:
        print(f"  AUN NO — {n_fail} criterio(s) sin cumplir")
        critical = [p for p in proposals if p.get("impacto") == "CRITICO"]
        if critical:
            print(f"\n  CRITICO — resolver primero:")
            for cp in critical:
                print(f"    -> {cp['propuesta']}")
        print(f"  Aplicar propuestas de mejora y volver a correr")

    print(f"+{SEP}\n")


# ══════════════════════════════════════════════════════════════════════════════
# GUARDAR CSV
# ══════════════════════════════════════════════════════════════════════════════

def save_results(trades: list[FullBacktestTrade], days: int) -> None:
    path = f"backtest_full_{days}d.csv"
    fields = [
        "symbol", "timestamp", "trade_type", "direction", "result_class",
        "scanner_signal", "scanner_score", "jens_score", "curvature",
        "mom_dir", "fuerza_v", "var_24h", "buy_ratio",
        "approved", "reject_reason",
        "entry_price", "sl", "tp1", "tp2", "tp3", "lev_sug",
        "exit_price", "exit_reason", "candles_held",
        "pnl_pct_raw", "pnl_pct_lev", "pnl_usdt",
        "max_profit_pct", "max_loss_pct",
        "tp1_reached", "tp2_reached", "tp3_reached", "sl_hit",
        "signal_price", "quality_score",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for t in trades:
            # Calcular quality_score al guardar si no fue calculado antes
            if t.quality_score == 0.0 and t.approved and t.entry_price > 0:
                sl_dist = abs(t.entry_price - t.sl) if t.sl > 0 else (t.entry_price * 0.02)
                mae_norm = min(t.max_loss_pct / 100.0, 1.0) if t.max_loss_pct > 0 else 0.0
                tp_range = abs(t.tp3 - t.entry_price) if t.tp3 > 0 else sl_dist * 3
                mfe_pct  = t.max_profit_pct / 100.0 if t.max_profit_pct > 0 else 0.0
                mfe_captured = min(mfe_pct / (tp_range / t.entry_price), 1.0) if tp_range > 0 else 0.0
                rr_real  = t.pnl_pct_raw / (sl_dist / t.entry_price * 100) if sl_dist > 0 else 0.0
                rr_norm  = max(0.0, min(rr_real / 3.0, 1.0))
                t.quality_score = round(
                    (1 - mae_norm) * 0.35 + mfe_captured * 0.40 + rr_norm * 0.25, 4
                )
            if t.signal_price == 0.0:
                t.signal_price = t.entry_price
            w.writerow({
                "symbol"        : t.symbol,
                "timestamp"     : t.timestamp,
                "trade_type"    : t.trade_type,
                "direction"     : t.direction,
                "result_class"  : t.result_class,
                "scanner_signal": t.scanner_signal,
                "scanner_score" : t.scanner_score,
                "jens_score"    : t.jens_score,
                "curvature"     : t.curvature,
                "mom_dir"       : t.mom_dir,
                "fuerza_v"      : t.fuerza_v,
                "var_24h"       : t.var_24h,
                "buy_ratio"     : t.buy_ratio,
                "approved"      : t.approved,
                "reject_reason" : t.reject_reason,
                "entry_price"   : t.entry_price,
                "sl"            : t.sl,
                "tp1"           : t.tp1,
                "tp2"           : t.tp2,
                "tp3"           : t.tp3,
                "lev_sug"       : t.lev_sug,
                "exit_price"    : t.exit_price,
                "exit_reason"   : t.exit_reason,
                "candles_held"  : t.candles_held,
                "pnl_pct_raw"   : t.pnl_pct_raw,
                "pnl_pct_lev"   : t.pnl_pct_lev,
                "pnl_usdt"      : t.pnl_usdt,
                "max_profit_pct": t.max_profit_pct,
                "max_loss_pct"  : t.max_loss_pct,
                "tp1_reached"   : t.tp1_reached,
                "tp2_reached"   : t.tp2_reached,
                "tp3_reached"   : t.tp3_reached,
                "sl_hit"        : t.sl_hit,
                "signal_price"  : t.signal_price,
                "quality_score" : t.quality_score,
            })
    print(f"  CSV guardado: {path} ({len(trades)} registros totales)")


# ══════════════════════════════════════════════════════════════════════════════
# DISCO — helpers para leer historial guardado
# ══════════════════════════════════════════════════════════════════════════════

def _load_from_disk(symbol: str, candles: int) -> Optional[pd.DataFrame]:
    """
    Carga datos desde disco (parquet o csv.gz).
    Retorna None si no existen.
    """
    try:
        from trading.downloader import load_from_disk
        return load_from_disk(symbol, candles)
    except Exception:
        return None


def _get_symbols_from_disk() -> list[str]:
    """Lista de símbolos disponibles en disco."""
    try:
        from trading.downloader import get_symbols_from_disk
        return get_symbols_from_disk()
    except Exception:
        return []


# ══════════════════════════════════════════════════════════════════════════════
# HISTORICAL CSV LOADER — rango de fechas arbitrario desde disco
# ══════════════════════════════════════════════════════════════════════════════

def _load_from_historical_csv(
    symbol    : str,
    start_date: str,
    end_date  : str,
) -> Optional[pd.DataFrame]:
    """
    Carga OHLCV desde data/historical_backtest/ por rango de fechas absoluto.

    Busca primero el archivo con el naming convention
      BTC_USDT_1d_<YYYY>.csv  (si start y end estan dentro del mismo ano)
    y cae a cualquier CSV con prefijo SYMBOL si no hay match exacto.

    Devuelve DataFrame con DatetimeIndex UTC y columnas
      [open, high, low, close, volume]
    filtrado al rango [start_date, end_date] inclusive, o None si no existe.
    """
    here     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    hist_dir = os.path.join(here, "data", "historical_backtest")
    if not os.path.isdir(hist_dir):
        return None

    # Normalizar symbol a stem: 'BTC/USDT:USDT' -> 'BTC_USDT'
    safe = symbol.replace("/", "_").replace(":", "_")
    safe = safe.replace("_USDT_USDT", "_USDT")

    # Buscar archivos que empiezen por <safe>_
    candidates = [
        fn for fn in sorted(os.listdir(hist_dir))
        if fn.startswith(safe + "_") and fn.endswith(".csv")
        and not fn.endswith("_extended.csv")
    ]
    if not candidates:
        return None

    # Cargar y concatenar (permite multi-archivo por ano)
    dfs: list[pd.DataFrame] = []
    for fn in candidates:
        path = os.path.join(hist_dir, fn)
        try:
            df = pd.read_csv(path, index_col="timestamp", parse_dates=["timestamp"])
            dfs.append(df)
        except Exception:
            continue

    if not dfs:
        return None

    df_all = pd.concat(dfs).sort_index()
    df_all = df_all[~df_all.index.duplicated(keep="first")]

    # Filtrar por rango de fechas (timezone-aware UTC)
    start_ts = pd.Timestamp(start_date, tz="UTC")
    end_ts   = pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    mask = (df_all.index >= start_ts) & (df_all.index <= end_ts)
    return df_all.loc[mask].copy()


def _detect_timeframe(df: pd.DataFrame) -> str:
    """Infiere timeframe desde el spacing del index. Devuelve '15m', '1h', '1d', 'unknown'."""
    if len(df) < 2:
        return "unknown"
    try:
        delta = df.index[1] - df.index[0]
        secs = delta.total_seconds()
        if   abs(secs -   900) < 1: return "15m"
        elif abs(secs -  3600) < 1: return "1h"
        elif abs(secs -  14400) < 1: return "4h"
        elif abs(secs - 86400) < 1: return "1d"
        else: return f"{secs:.0f}s"
    except Exception:
        return "unknown"


# ══════════════════════════════════════════════════════════════════════════════
# MOTOR PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

def _get_top_symbols(exchange, n: int) -> list[str]:
    """Top N simbolos de futuros USDT por volumen 24h."""
    try:
        tickers = exchange.fetch_tickers(params={"type": "future"})
        usdt = {
            s: t for s, t in tickers.items()
            if ("USDT" in s
                and float(t.get("quoteVolume") or 0) > 1_000_000)
        }
        return [
            s for s, _ in sorted(
                usdt.items(),
                key=lambda x: float(x[1].get("quoteVolume") or 0),
                reverse=True,
            )[:n]
        ]
    except Exception:
        return list(BF_EXTRA_SYMBOLS)


def run(
    days          : int           = BF_DAYS,
    n_symbols     : int           = BF_TOP_SYMBOLS,
    symbol        : Optional[str] = None,
    force_download: bool          = False,
    jenkins_min   : Optional[float] = None,
    sl_mult       : Optional[float] = None,
    start_date    : Optional[str] = None,
    end_date      : Optional[str] = None,
) -> None:
    """
    Motor principal del backtest.

    Args:
      force_download  : ignorar disco, re-descargar todo
      jenkins_min     : override JENKINS_DIRECT_ENTRY_FUERZA (ej: 3.0)
      sl_mult         : override SL_ATR_MULT_NORMAL (ej: 2.0)
      start_date      : fecha inicio (YYYY-MM-DD) para modo historico
      end_date        : fecha fin (YYYY-MM-DD) para modo historico

    MODO HISTORICO:
      Si se pasan start_date y end_date, el backtest lee de
      data/historical_backtest/ en lugar de disco/Binance.
      Requiere que los CSVs ya existan (ver descargar_btc_2022.py).
      En este modo, --days y --symbols se IGNORAN; --symbol es opcional
      (default BTC).
    """
    import trading.risk_engine as _re

    global BF_LOOKBACK, BF_MAX_HOLD_CANDLES, _HISTORICAL_TF
    historical_mode = (start_date is not None) and (end_date is not None)

    # ── Override de parámetros ────────────────────────────────────────────────
    overrides = []
    if jenkins_min is not None:
        _re.JENKINS_DIRECT_ENTRY_FUERZA = jenkins_min
        overrides.append(f"jenkins_min={jenkins_min}")
    if sl_mult is not None:
        _re.SL_ATR_MULT_NORMAL  = sl_mult
        _re.SL_ATR_MULT_HIGH    = sl_mult + 0.5
        _re.SL_ATR_MULT_EXTREME = sl_mult + 1.0
        overrides.append(f"sl_mult={sl_mult}")

    print(f"\n  BACKTEST COMPLETO — vela a vela")
    if historical_mode:
        print(f"  MODO HISTORICO: {start_date} -> {end_date}")
        print(f"  Fuente: data/historical_backtest/ (CSV local)")
    else:
        print(f"  {days} dias | {n_symbols} simbolos | {BF_LEVERAGE}x leverage")
    print(f"  Capital: ${BF_CAPITAL:,.0f} | "
          f"Jenkins: {'OK' if _JENKINS_OK else 'no disponible'}")
    if overrides:
        print(f"  ⚙️  Overrides: {', '.join(overrides)}")
    print(f"  {'-'*50}\n")

    simulator = CandleByCandle(capital=BF_CAPITAL)

    # ══════════════════════════════════════════════════════════════════════════
    # MODO HISTORICO (--start-date / --end-date): lee CSV local, salta Binance
    # ══════════════════════════════════════════════════════════════════════════
    if historical_mode:
        # Default symbol = BTC si no se especifica
        sym = (symbol or "BTC").upper()
        if "/" not in sym:
            sym = sym + "/USDT:USDT"
        symbols = [sym]

        print(f"  {len(symbols)} simbolo(s) a analizar en modo historico\n")

        # Guardar valores originales para restaurar al final del bloque
        _orig_lookback = BF_LOOKBACK
        _orig_max_hold = BF_MAX_HOLD_CANDLES
        _orig_htf      = _HISTORICAL_TF

        all_trades: list[FullBacktestTrade] = []
        for i, sym in enumerate(symbols, 1):
            label = sym.replace("/USDT:USDT", "").replace("/USDT", "")
            print(f"\r  [{i:>3}/{len(symbols)}] {label:<12}", end=" ", flush=True)
            try:
                df = _load_from_historical_csv(sym, start_date, end_date)
                if df is None or len(df) == 0:
                    print(f"[NO DATA] {sym} no esta en data/historical_backtest/")
                    continue

                tf = _detect_timeframe(df)
                print(f"[DISK] {len(df)}v ({tf})", end=" ", flush=True)

                # ── Ajuste de parametros de ventana segun timeframe ────
                # SOLO aplica al modo historico. La restauracion se hace
                # DESPUES de analyze() + print_report (fuera del for),
                # porque analyze() tambien lee _HISTORICAL_TF para week_size.
                if tf == "1d":
                    BF_LOOKBACK         = 20   # 20 dias de warmup
                    BF_MAX_HOLD_CANDLES = 20   # max hold 20 dias
                    _HISTORICAL_TF      = "1d"
                    print()
                    print(f"    [1D MODE] BF_LOOKBACK=20  BF_MAX_HOLD_CANDLES=20  "
                          f"var_24h_lookback=1  week_size=7")
                    start_bar   = BF_LOOKBACK + 5
                    end_bar     = len(df) - BF_MAX_HOLD_CANDLES - 1
                    n_processed = max(0, end_bar - start_bar)
                    print(f"    [1D MODE] Velas procesables: {n_processed} de {len(df)}")
                    if n_processed <= 0:
                        print(f"    [ABORT] Insuficientes velas tras warmup en {label}.")
                        continue
                    start_eff = str(df.index[start_bar].date())
                    end_eff   = str(df.index[min(end_bar, len(df)-1)].date())
                    print(f"    [1D MODE] Rango efectivo: {start_eff} -> {end_eff}")
                    print(f"    [{i:>3}/{len(symbols)}] {label:<12} [DISK] {len(df)}v ({tf})",
                          end=" ", flush=True)
                elif tf != "15m":
                    print()
                    print(f"    [WARN] timeframe={tf} sin ajuste automatico de "
                          f"ventanas; BF_LOOKBACK={BF_LOOKBACK} BF_MAX_HOLD={BF_MAX_HOLD_CANDLES}")
                    print(f"    [{i:>3}/{len(symbols)}] {label:<12} [DISK] {len(df)}v ({tf})",
                          end=" ", flush=True)

                sym_trades = simulator.run_symbol(df, sym)
                all_trades.extend(sym_trades)

                approved = [t for t in sym_trades if t.approved]
                won_     = [t for t in approved if t.pnl_usdt > 0]
                wr_str   = (f"WR:{len(won_)/len(approved)*100:.0f}%"
                            if approved else "--")
                print(f"-> {len(approved)} trades {wr_str}")

            except KeyboardInterrupt:
                print(f"\n  Interrumpido en {sym}")
                break
            except Exception as e:
                import traceback
                print(f"[ERR] error: {str(e)[:80]}")
                traceback.print_exc()

        print(f"\n  {'-'*50}")
        print(f"  Analisis completo — {len(all_trades)} registros totales\n")

        try:
            diagnostic = AutoDiagnostic().analyze(all_trades, simulator=simulator)
            # Pasar days=0 como marcador de modo historico al reporte
            label_days = f"{start_date}_to_{end_date}"
            print_full_report(all_trades, diagnostic, 0, len(symbols))
            save_results(all_trades, label_days)
        finally:
            # Restaurar constantes mutadas — indispensable si este modulo
            # se importa y se reutiliza en la misma sesion de Python.
            BF_LOOKBACK         = _orig_lookback
            BF_MAX_HOLD_CANDLES = _orig_max_hold
            _HISTORICAL_TF      = _orig_htf
        return

    # ══════════════════════════════════════════════════════════════════════════
    # MODO ORIGINAL (últimos N días) — intacto desde aquí hacia abajo
    # ══════════════════════════════════════════════════════════════════════════
    candles   = days * 24 * 4   # ×4 por ser velas de 15m

    # ── Resolver fuente de datos ──────────────────────────────────────────────
    disk_syms   = _get_symbols_from_disk() if not force_download else []
    use_disk    = len(disk_syms) > 0
    exchange    = None   # solo se conecta si hace falta

    if use_disk and not force_download:
        print(f"  💾 DISCO: {len(disk_syms)} símbolos disponibles")
    else:
        print(f"  🌐 BINANCE: descargando en tiempo real")
        exchange = connect()

    # ── Lista de símbolos ─────────────────────────────────────────────────────
    if symbol:
        sym = symbol.upper()
        if "/" not in sym:
            sym = sym + "/USDT:USDT"
        symbols = [sym]
    elif use_disk and not force_download:
        # Usar los que hay en disco (ya filtrados por volumen en la descarga)
        symbols = disk_syms
        # Añadir extras si existen en disco
        for s in BF_EXTRA_SYMBOLS:
            if s not in symbols and s in disk_syms:
                symbols.append(s)
    else:
        if exchange is None:
            exchange = connect()
        symbols = _get_top_symbols(exchange, n_symbols)
        for s in BF_EXTRA_SYMBOLS:
            if s not in symbols:
                symbols.append(s)

    print(f"  {len(symbols)} simbolos a analizar\n")

    all_trades: list[FullBacktestTrade] = []

    for i, sym in enumerate(symbols, 1):
        label = sym.replace("/USDT:USDT", "").replace("/USDT", "")
        print(f"\r  [{i:>3}/{len(symbols)}] {label:<12}", end=" ", flush=True)
        try:
            df = None

            # 1. Intentar disco
            if not force_download:
                df = _load_from_disk(sym, candles)
                if df is not None:
                    src = "💾"

            # 2. Fallback a Binance
            if df is None:
                if exchange is None:
                    exchange = connect()
                df  = _fetch_ohlcv(exchange, sym, limit=candles)
                src = "🌐"

            if df is None or len(df) < BF_LOOKBACK + 30:
                n_got = len(df) if df is not None else 0
                print(f"datos insuficientes ({n_got} velas)")
                continue

            sym_trades = simulator.run_symbol(df, sym)
            all_trades.extend(sym_trades)

            approved = [t for t in sym_trades if t.approved]
            won_     = [t for t in approved if t.pnl_usdt > 0]
            wr_str   = (f"WR:{len(won_)/len(approved)*100:.0f}%"
                        if approved else "--")
            print(f"{src} {len(df)}v -> {len(approved)} trades {wr_str}")

        except KeyboardInterrupt:
            print(f"\n  Interrumpido en {sym}")
            break
        except Exception as e:
            print(f"error: {str(e)[:50]}")

    print(f"\n  {'-'*50}")
    print(f"  Analisis completo — {len(all_trades)} registros totales\n")

    diagnostic = AutoDiagnostic().analyze(all_trades, simulator=simulator)
    print_full_report(all_trades, diagnostic, days, len(symbols))
    save_results(all_trades, days)


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Backtest Completo — Bot vela a vela"
    )
    parser.add_argument(
        "--days", type=int, default=BF_DAYS,
        help=f"Dias de historial (default: {BF_DAYS})",
    )
    parser.add_argument(
        "--symbols", type=int, default=BF_TOP_SYMBOLS,
        help=f"Top N simbolos (default: {BF_TOP_SYMBOLS})",
    )
    parser.add_argument(
        "--symbol", type=str, default=None,
        help="Simbolo especifico (ej: VANRY o VANRY/USDT:USDT)",
    )
    parser.add_argument(
        "--force-download", action="store_true",
        help="Ignorar disco y re-descargar desde Binance",
    )
    parser.add_argument(
        "--jenkins-min", type=float, default=None,
        help="Override JENKINS_DIRECT_ENTRY_FUERZA (ej: 2.5, 3.0, 4.0)",
    )
    parser.add_argument(
        "--sl-mult", type=float, default=None,
        help="Override SL_ATR_MULT_NORMAL (ej: 1.5, 2.0, 2.5)",
    )
    parser.add_argument(
        "--start-date", type=str, default=None,
        help="Fecha inicio YYYY-MM-DD (modo historico; requiere --end-date y CSV en data/historical_backtest/)",
    )
    parser.add_argument(
        "--end-date", type=str, default=None,
        help="Fecha fin YYYY-MM-DD (modo historico; requiere --start-date)",
    )
    args = parser.parse_args()

    # Validacion del modo historico
    if bool(args.start_date) != bool(args.end_date):
        parser.error("--start-date y --end-date deben ir juntos")

    run(
        days           = args.days,
        n_symbols      = args.symbols,
        symbol         = args.symbol,
        force_download = args.force_download,
        jenkins_min    = args.jenkins_min,
        sl_mult        = args.sl_mult,
        start_date     = args.start_date,
        end_date       = args.end_date,
    )
