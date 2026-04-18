"""
backtester.py — Motor de Backtesting con Historia Real de Binance
=================================================================

Descarga historial OHLCV real de Binance y simula si el bot con
sus parámetros actuales habría detectado y ganado en:

  TIPO 1 — PARABOLIC PUMP      : subida acelerada +20%+ en pocas horas
  TIPO 2 — EXPONENTIAL MOVE    : crecimiento exponencial sostenido
  TIPO 3 — SPIKE               : movimiento brusco +10% en 1-3 velas
  TIPO 4 — SEMI-PARABOLIC      : parabólica moderada +8-20%
  TIPO 5 — REVERSAL            : agotamiento de pump + colapso
  TIPO 6 — HIGH VOLATILITY     : ATR > percentil 80 histórico
  TIPO 7 — STORMY MARKET       : múltiples spikes en ambas direcciones

Uso:
    python trading/backtester.py                    # últimos 30 días top 50
    python trading/backtester.py --symbol VANRY     # símbolo específico
    python trading/backtester.py --days 90          # últimos 90 días
    python trading/backtester.py --type PARABOLIC_PUMP  # solo ese tipo
"""

import argparse
import io
import os
import sys

# Forzar UTF-8 en Windows (cp1252 no soporta ╔ ═ → ↑↑ etc.)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
else:
    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer, encoding="utf-8", errors="replace"
    )

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy  as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional

# ── Módulos existentes del bot — NO reimplementar ─────────────
from data.binance_connector import connect
from analysis.parabola_detector import (
    detect_parabola,
    classify_parabola,
    is_parabolic_inicio,
    is_parabolic_collapse,
)
from analysis.jens_score import calculate_jens_score, JENS_MIN_SCORE
from scanner.momentum_scanner import (
    get_momentum_direction,
    _is_volume_decaying,
    compute_scanner_score,
    _fetch_ohlcv,
)
from trading.risk_engine import (
    RiskEngine,
    MIN_JENS_SCORE,
    MIN_STREAK,
    MIN_RR_RATIO,
    TP1_CLOSE_PCT, TP2_CLOSE_PCT, TP3_CLOSE_PCT,
    TP1_ATR_MULT, TP2_ATR_MULT, TP3_ATR_MULT,
    SL_ATR_MULT_EXTREME, SL_ATR_MULT_NORMAL,
    TRAILING_ATR_MULT,
)


# ══════════════════════════════════════════════════════════════
# CONSTANTES LOCALES
# ══════════════════════════════════════════════════════════════

# Umbrales de curvatura (no exportados por parabola_detector)
PARABOLA_UP_SOFT   =  0.05   # curvatura mínima para considerar inicio parabólico
PARABOLA_DOWN_SOFT = -0.05   # curvatura mínima para considerar colapso


# ══════════════════════════════════════════════════════════════
# CONFIGURACIÓN DEL BACKTESTER
# ══════════════════════════════════════════════════════════════

BT_TIMEFRAME        = "1h"
BT_CANDLES_HISTORY  = 720     # 30 días × 24h = 720 velas
BT_TOP_SYMBOLS      = 50
BT_PARABOLIC_MIN    = 20.0    # % mínimo para PARABOLIC_PUMP
BT_SPIKE_MIN        = 10.0    # % en 1-3 velas para SPIKE
BT_SEMI_PARAB_MIN   =  8.0    # % para SEMI_PARABOLIC
BT_REVERSAL_MIN     =  8.0    # % caída tras pump para REVERSAL
BT_LOOKBACK_WINDOW  = 30      # velas de contexto antes del evento
BT_SLIPPAGE_PCT     = 0.03    # 0.03% slippage — FIX fees reales 2026-04-04
BT_FEE_PCT          = 0.04    # 0.04% taker Binance Futures — FIX fees reales 2026-04-04

MOVEMENT_TYPES = {
    "PARABOLIC_PUMP"  : "Subida acelerada +20%+ en pocas horas",
    "EXPONENTIAL"     : "Crecimiento exponencial sostenido",
    "SPIKE"           : "Movimiento brusco +10% en 1-3 velas",
    "SEMI_PARABOLIC"  : "Parabólica moderada +8-20%",
    "REVERSAL"        : "Agotamiento de pump + colapso",
    "HIGH_VOLATILITY" : "ATR > percentil 80 histórico",
    "STORMY"          : "Múltiples spikes en ambas direcciones",
}


# ══════════════════════════════════════════════════════════════
# DATACLASSES
# ══════════════════════════════════════════════════════════════

@dataclass
class MarketEvent:
    """Evento de movimiento detectado en el historial."""
    symbol          : str
    event_type      : str
    start_idx       : int
    peak_idx        : int
    start_price     : float
    peak_price      : float
    move_pct        : float
    duration_hours  : int
    atr_at_start    : float
    vol_spike       : float
    timestamp_start : str


@dataclass
class BacktestTrade:
    """Resultado de simular un trade en un evento."""
    event           : MarketEvent
    direction       : str

    # Señales del scanner en el momento de entrada
    bot_signal      : str
    bot_score       : float
    jens_score      : float
    curvature       : float
    mom_dir         : str
    vol_decaying    : bool

    # Decisión del risk engine
    approved        : bool
    reject_reason   : str

    # Niveles (si fue aprobado)
    entry_price     : float = 0.0
    sl              : float = 0.0
    tp1             : float = 0.0
    tp2             : float = 0.0
    tp3             : float = 0.0

    # Resultado real
    exit_price      : float = 0.0
    exit_reason     : str   = ""
    pnl_pct         : float = 0.0
    pnl_usdt        : float = 0.0   # posición base $100
    max_profit_pct  : float = 0.0
    max_loss_pct    : float = 0.0
    tp1_reached     : bool  = False
    tp2_reached     : bool  = False
    tp3_reached     : bool  = False
    sl_hit          : bool  = False


# ══════════════════════════════════════════════════════════════
# HELPER ATR
# ══════════════════════════════════════════════════════════════

def _calc_atr_series(df: pd.DataFrame) -> pd.Series:
    h      = df["high"]
    l      = df["low"]
    c_prev = df["close"].shift(1)
    tr     = pd.concat(
        [h - l, (h - c_prev).abs(), (l - c_prev).abs()], axis=1
    ).max(axis=1)
    return tr.rolling(14).mean().bfill()


# ══════════════════════════════════════════════════════════════
# DETECTOR DE EVENTOS
# ══════════════════════════════════════════════════════════════

class EventDetector:
    """
    Detecta eventos de movimiento en series de precios históricas.
    Reutiliza detect_parabola() del módulo analysis existente.
    """

    def detect_all(self, df: pd.DataFrame, symbol: str) -> list[MarketEvent]:
        closes  = df["close"].values.astype(float)
        highs   = df["high"].values.astype(float)
        lows    = df["low"].values.astype(float)
        volumes = df["volume"].values.astype(float)
        atr_s   = _calc_atr_series(df)
        events  = []

        detectors = [
            self._check_parabolic_pump,
            self._check_exponential,
            self._check_spike,
            self._check_semi_parabolic,
            self._check_reversal,
            self._check_high_volatility,
            self._check_stormy,
        ]

        for i in range(BT_LOOKBACK_WINDOW + 5, len(closes) - 10):
            if closes[i] <= 0:
                continue
            atr_now = float(atr_s.iloc[i])
            for fn in detectors:
                ev = fn(df, i, symbol, closes, highs, lows, volumes,
                        atr_now, atr_s)
                if ev is not None:
                    events.append(ev)
                    break   # un evento por vela — el más relevante

        return self._deduplicate(events)

    # ── Detectores individuales ───────────────────────────────

    def _check_parabolic_pump(
        self, df, i, symbol, closes, highs, lows,
        vols, atr, atr_s
    ) -> Optional[MarketEvent]:
        """PARABOLIC_PUMP: +20% en ≤12 velas con curvatura positiva."""
        for window in [6, 8, 12]:
            if i < window:
                continue
            start_p = closes[i - window]
            if start_p <= 0:
                continue
            move = (closes[i] - start_p) / start_p * 100
            if move >= BT_PARABOLIC_MIN:
                curv = detect_parabola(closes[i - window:i + 1])
                if curv > PARABOLA_UP_SOFT:
                    vol_spike = (
                        vols[i] / (np.mean(vols[max(0, i - 20):i]) + 1e-10)
                    )
                    return MarketEvent(
                        symbol=symbol,
                        event_type="PARABOLIC_PUMP",
                        start_idx=i - window,
                        peak_idx=i,
                        start_price=start_p,
                        peak_price=closes[i],
                        move_pct=round(move, 2),
                        duration_hours=window,
                        atr_at_start=float(atr_s.iloc[i - window]),
                        vol_spike=round(vol_spike, 2),
                        timestamp_start=str(df.index[i - window]),
                    )
        return None

    def _check_spike(
        self, df, i, symbol, closes, highs, lows,
        vols, atr, atr_s
    ) -> Optional[MarketEvent]:
        """SPIKE: +10% en 1-3 velas con volumen 3x+."""
        for window in [1, 2, 3]:
            if i < window:
                continue
            start_p = closes[i - window]
            if start_p <= 0:
                continue
            move = (closes[i] - start_p) / start_p * 100
            if move >= BT_SPIKE_MIN:
                vol_spike = (
                    vols[i] / (np.mean(vols[max(0, i - 10):i]) + 1e-10)
                )
                if vol_spike >= 3.0:
                    return MarketEvent(
                        symbol=symbol,
                        event_type="SPIKE",
                        start_idx=i - window,
                        peak_idx=i,
                        start_price=start_p,
                        peak_price=closes[i],
                        move_pct=round(move, 2),
                        duration_hours=window,
                        atr_at_start=float(atr_s.iloc[i - window]),
                        vol_spike=round(vol_spike, 2),
                        timestamp_start=str(df.index[i - window]),
                    )
        return None

    def _check_reversal(
        self, df, i, symbol, closes, highs, lows,
        vols, atr, atr_s
    ) -> Optional[MarketEvent]:
        """REVERSAL: pump +8%+ seguido de caída -5%+."""
        if i < 12:
            return None
        seg       = closes[i - 12:i]
        prev_low  = float(np.min(seg))
        prev_high = float(np.max(seg))
        if prev_low <= 0 or prev_high <= 0:
            return None
        pump_pct = (prev_high - prev_low) / prev_low * 100
        fall_pct = (prev_high - closes[i]) / prev_high * 100
        if pump_pct >= BT_REVERSAL_MIN and fall_pct >= 5.0:
            curv = detect_parabola(closes[i - 8:i + 1])
            if curv < PARABOLA_DOWN_SOFT:
                return MarketEvent(
                    symbol=symbol,
                    event_type="REVERSAL",
                    start_idx=max(0, i - 6),
                    peak_idx=i,
                    start_price=prev_high,
                    peak_price=closes[i],
                    move_pct=round(-fall_pct, 2),
                    duration_hours=6,
                    atr_at_start=float(atr_s.iloc[max(0, i - 6)]),
                    vol_spike=1.0,
                    timestamp_start=str(df.index[max(0, i - 6)]),
                )
        return None

    def _check_semi_parabolic(
        self, df, i, symbol, closes, highs, lows,
        vols, atr, atr_s
    ) -> Optional[MarketEvent]:
        """SEMI_PARABOLIC: +8% a +20% con curvatura moderada."""
        if i < 8:
            return None
        start_p = closes[i - 8]
        if start_p <= 0:
            return None
        move = (closes[i] - start_p) / start_p * 100
        if BT_SEMI_PARAB_MIN <= move < BT_PARABOLIC_MIN:
            curv = detect_parabola(closes[i - 8:i + 1])
            if curv > 0.01:
                return MarketEvent(
                    symbol=symbol,
                    event_type="SEMI_PARABOLIC",
                    start_idx=i - 8,
                    peak_idx=i,
                    start_price=start_p,
                    peak_price=closes[i],
                    move_pct=round(move, 2),
                    duration_hours=8,
                    atr_at_start=float(atr_s.iloc[i - 8]),
                    vol_spike=1.0,
                    timestamp_start=str(df.index[i - 8]),
                )
        return None

    def _check_exponential(
        self, df, i, symbol, closes, highs, lows,
        vols, atr, atr_s
    ) -> Optional[MarketEvent]:
        """EXPONENTIAL: +30% sostenido en 24h con checkpoints positivos."""
        if i < 24:
            return None
        start_p = closes[i - 24]
        if start_p <= 0:
            return None
        move = (closes[i] - start_p) / start_p * 100
        if move >= 30.0:
            cps = [closes[i - 18], closes[i - 12], closes[i - 6], closes[i]]
            if all(cps[j] > cps[j - 1] for j in range(1, 4)):
                return MarketEvent(
                    symbol=symbol,
                    event_type="EXPONENTIAL",
                    start_idx=i - 24,
                    peak_idx=i,
                    start_price=start_p,
                    peak_price=closes[i],
                    move_pct=round(move, 2),
                    duration_hours=24,
                    atr_at_start=float(atr_s.iloc[i - 24]),
                    vol_spike=1.0,
                    timestamp_start=str(df.index[i - 24]),
                )
        return None

    def _check_high_volatility(
        self, df, i, symbol, closes, highs, lows,
        vols, atr, atr_s
    ) -> Optional[MarketEvent]:
        """HIGH_VOLATILITY: ATR > percentil 80 con movimiento ≥3%."""
        if i < 50:
            return None
        p80 = float(atr_s.iloc[max(0, i - 100):i].quantile(0.80))
        if float(atr_s.iloc[i]) > p80:
            if closes[i - 1] <= 0:
                return None
            move = (closes[i] - closes[i - 1]) / closes[i - 1] * 100
            if abs(move) >= 3.0:
                return MarketEvent(
                    symbol=symbol,
                    event_type="HIGH_VOLATILITY",
                    start_idx=i - 1,
                    peak_idx=i,
                    start_price=closes[i - 1],
                    peak_price=closes[i],
                    move_pct=round(move, 2),
                    duration_hours=1,
                    atr_at_start=float(atr_s.iloc[i]),
                    vol_spike=1.0,
                    timestamp_start=str(df.index[i - 1]),
                )
        return None

    def _check_stormy(
        self, df, i, symbol, closes, highs, lows,
        vols, atr, atr_s
    ) -> Optional[MarketEvent]:
        """STORMY: 3+ spikes grandes en ambas direcciones en 12 velas."""
        if i < 12:
            return None
        seg     = closes[i - 12:i + 1]
        changes = np.diff(seg) / (seg[:-1] + 1e-10) * 100
        big     = np.abs(changes) >= 3.0
        signs   = np.sign(changes)
        dir_chg = int(np.sum(np.diff(signs) != 0))
        if int(np.sum(big)) >= 3 and dir_chg >= 2:
            return MarketEvent(
                symbol=symbol,
                event_type="STORMY",
                start_idx=i - 12,
                peak_idx=i,
                start_price=closes[i - 12],
                peak_price=closes[i],
                move_pct=round(float(np.max(np.abs(changes))), 2),
                duration_hours=12,
                atr_at_start=float(atr_s.iloc[i - 12]),
                vol_spike=1.0,
                timestamp_start=str(df.index[i - 12]),
            )
        return None

    # ── Deduplicación ─────────────────────────────────────────

    def _deduplicate(self, events: list[MarketEvent]) -> list[MarketEvent]:
        """Mantiene solo el evento más fuerte dentro de ventana de 6 velas."""
        if not events:
            return []
        result = [events[0]]
        for ev in events[1:]:
            last = result[-1]
            if ev.start_idx - last.start_idx > 6:
                result.append(ev)
            elif abs(ev.move_pct) > abs(last.move_pct):
                result[-1] = ev
        return result


# ══════════════════════════════════════════════════════════════
# SIMULADOR DE TRADES
# ══════════════════════════════════════════════════════════════

class TradeSimulator:
    """
    Para cada evento detectado, simula qué habría hecho el bot:
      1. ¿Qué señal habría dado el scanner en el momento previo?
      2. ¿Habría aprobado el risk engine la entrada?
      3. ¿Habría ganado dinero en las velas siguientes?

    Reutiliza: detect_parabola, calculate_jens_score,
               get_momentum_direction, _is_volume_decaying, evaluate_entry
    """

    def __init__(self):
        self.risk = RiskEngine(capital=10_000.0)

    def simulate(self, event: MarketEvent, df: pd.DataFrame) -> BacktestTrade:
        closes  = df["close"].values.astype(float)
        highs   = df["high"].values.astype(float)
        lows    = df["low"].values.astype(float)
        volumes = df["volume"].values.astype(float)

        i = event.start_idx
        if i < BT_LOOKBACK_WINDOW:
            return self._no_data(event)

        # ── Ventana de análisis (igual que el scanner en vivo) ─
        w_closes  = closes[i - BT_LOOKBACK_WINDOW:i + 1]
        w_volumes = volumes[i - BT_LOOKBACK_WINDOW:i + 1]
        window_df = df.iloc[i - BT_LOOKBACK_WINDOW:i + 1].copy()

        atr_s   = _calc_atr_series(window_df)
        atr_now = float(atr_s.iloc[-1])

        # ── Señales reutilizando funciones del bot ─────────────

        # 1. Curvatura — reutiliza detect_parabola()
        curvature = detect_parabola(w_closes)

        # 2. Momentum direction — reutiliza get_momentum_direction()
        mom_dir, acceleration, mom_sym = get_momentum_direction(w_closes, n=5)

        # 3. Volumen decaying — reutiliza _is_volume_decaying()
        vol_decaying, vol_decay_ratio = _is_volume_decaying(w_volumes)

        # 4. Jens Score — reutiliza calculate_jens_score()
        try:
            jens_dict      = calculate_jens_score(window_df, atr=atr_now)
            jens_score_val = float(jens_dict.get("score", 0.0))
        except Exception:
            jens_dict      = {"score": 0.0}
            jens_score_val = 0.0

        # 5. Métricas de precio
        var_24h = (
            (closes[i] - closes[max(0, i - 24)]) / closes[max(0, i - 24)] * 100
            if closes[max(0, i - 24)] > 0 else 0.0
        )
        vol_mean = float(np.mean(volumes[max(0, i - 20):i])) if i > 0 else 1.0
        v_pct    = min(100.0, volumes[i] / (vol_mean + 1e-10) * 50)
        buy_ratio = 0.60 if closes[i] > closes[max(0, i - 1)] else 0.40

        # ── Señal del scanner (simulada) ───────────────────────
        bot_signal, bot_score = self._simulate_scanner_signal(
            w_closes, atr_now, var_24h, buy_ratio,
            curvature, mom_dir, vol_decaying, v_pct,
            event.event_type,
        )

        # ── Dirección del trade ────────────────────────────────
        direction = "SHORT" if event.event_type == "REVERSAL" else "LONG"

        # ── Evaluate entry con RiskEngine ─────────────────────
        scanner_row = {
            "symbol"       : event.symbol,
            "price"        : closes[i],
            "signal"       : bot_signal,
            "score"        : bot_score,
            "var_24h"      : var_24h,
            "mom_dir"      : mom_dir,
            "buy_ratio"    : buy_ratio,
            "streak"       : MIN_STREAK,   # asumimos streak mínimo cumplido
            "vol_24h"      : float(volumes[i]) * closes[i] * 24,
            "atr_last"     : atr_now,
            "atr_mean"     : float(atr_s.mean()),
            "is_parab_up"  : curvature > PARABOLA_UP_SOFT and direction == "LONG",
            "is_parab_down": curvature < PARABOLA_DOWN_SOFT and direction == "SHORT",
            "jens_score"   : jens_score_val,
        }
        eval_result = self.risk.evaluate_entry(scanner_row, jens_dict, df=None)

        if not eval_result["approved"]:
            return BacktestTrade(
                event=event, direction=direction,
                bot_signal=bot_signal, bot_score=bot_score,
                jens_score=jens_score_val, curvature=curvature,
                mom_dir=mom_dir, vol_decaying=vol_decaying,
                approved=False,
                reject_reason=eval_result.get("reason", "Rechazado"),
            )

        # ── Simular ejecución del trade ────────────────────────
        entry = closes[i] * (1 + BT_SLIPPAGE_PCT / 100)
        sl    = eval_result["sl"]
        tp1   = eval_result["tp1"]
        tp2   = eval_result["tp2"]
        tp3   = eval_result["tp3"]

        future_end    = min(i + 25, len(closes))
        f_closes      = closes[i + 1:future_end]
        f_highs       = highs[i + 1:future_end]
        f_lows        = lows[i + 1:future_end]

        exit_price, exit_reason, tp1_r, tp2_r, tp3_r, sl_hit = (
            self._simulate_exit(direction, entry, sl, tp1, tp2, tp3,
                                f_closes, f_highs, f_lows)
        )

        if direction == "LONG":
            pnl_pct = (exit_price - entry) / entry * 100
        else:
            pnl_pct = (entry - exit_price) / entry * 100
        pnl_pct  -= BT_FEE_PCT * 2
        pnl_usdt  = 100.0 * pnl_pct / 100

        if len(f_highs) > 0 and len(f_lows) > 0:
            if direction == "LONG":
                max_profit = max((float(np.max(f_highs)) - entry) / entry * 100, 0)
                max_loss   = min((float(np.min(f_lows))  - entry) / entry * 100, 0)
            else:
                max_profit = max((entry - float(np.min(f_lows)))  / entry * 100, 0)
                max_loss   = min((entry - float(np.max(f_highs))) / entry * 100, 0)
        else:
            max_profit = max_loss = 0.0

        return BacktestTrade(
            event=event, direction=direction,
            bot_signal=bot_signal, bot_score=bot_score,
            jens_score=jens_score_val, curvature=curvature,
            mom_dir=mom_dir, vol_decaying=vol_decaying,
            approved=True, reject_reason="",
            entry_price=round(entry, 8), sl=round(sl, 8),
            tp1=round(tp1, 8), tp2=round(tp2, 8), tp3=round(tp3, 8),
            exit_price=round(exit_price, 8),
            exit_reason=exit_reason,
            pnl_pct=round(pnl_pct, 2),
            pnl_usdt=round(pnl_usdt, 2),
            max_profit_pct=round(max_profit, 2),
            max_loss_pct=round(max_loss, 2),
            tp1_reached=tp1_r, tp2_reached=tp2_r,
            tp3_reached=tp3_r, sl_hit=sl_hit,
        )

    # ── Lógica de salida ──────────────────────────────────────

    def _simulate_exit(
        self, direction: str,
        entry: float, sl: float, tp1: float, tp2: float, tp3: float,
        f_closes, f_highs, f_lows
    ):
        tp1_hit = tp2_hit = tp3_hit = sl_hit = False
        trailing        = sl
        trailing_active = False

        for j in range(len(f_closes)):
            h = f_highs[j]
            l = f_lows[j]
            c = f_closes[j]

            if direction == "LONG":
                # Stop loss / trailing
                if l <= trailing:
                    return trailing, ("SL" if not trailing_active else "TRAILING"), \
                           tp1_hit, tp2_hit, tp3_hit, True
                # Take profits
                if not tp1_hit and h >= tp1:
                    tp1_hit = True
                    trailing_active = True
                if tp1_hit and not tp2_hit and h >= tp2:
                    tp2_hit = True
                if tp2_hit and not tp3_hit and h >= tp3:
                    tp3_hit = True
                    return tp3, "TP3", tp1_hit, tp2_hit, tp3_hit, False
                # Actualizar trailing (Chandelier — LeBeau)
                if trailing_active:
                    atr_proxy   = abs(h - l)
                    new_trail   = c - atr_proxy * TRAILING_ATR_MULT
                    trailing    = max(trailing, new_trail)
            else:  # SHORT
                if h >= trailing:
                    return trailing, ("SL" if not trailing_active else "TRAILING"), \
                           tp1_hit, tp2_hit, tp3_hit, True
                if not tp1_hit and l <= tp1:
                    tp1_hit = True
                    trailing_active = True
                if tp1_hit and not tp2_hit and l <= tp2:
                    tp2_hit = True
                if tp2_hit and not tp3_hit and l <= tp3:
                    tp3_hit = True
                    return tp3, "TP3", tp1_hit, tp2_hit, tp3_hit, False
                if trailing_active:
                    atr_proxy   = abs(h - l)
                    new_trail   = c + atr_proxy * TRAILING_ATR_MULT
                    trailing    = min(trailing, new_trail)

        # Tiempo expirado
        last_c = float(f_closes[-1]) if len(f_closes) > 0 else entry
        return last_c, "MAX_TIME", tp1_hit, tp2_hit, tp3_hit, False

    # ── Señal del scanner (versión simplificada para backtesting) ─

    def _simulate_scanner_signal(
        self,
        closes, atr, var_24h, buy_ratio,
        curvature, mom_dir, vol_decaying, v_pct,
        event_type: str,
    ) -> tuple[str, float]:
        """
        Aproxima la señal que habría dado el scanner.
        Reutiliza is_parabolic_inicio() e is_parabolic_collapse()
        del módulo analysis existente.
        """
        score = 50.0

        if mom_dir in ("ACELERANDO", "SUBIENDO"):
            score += 10
        if buy_ratio > 0.55:
            score += 8
        if v_pct > 50:
            score += 8
        if curvature > PARABOLA_UP_SOFT:
            score += 10
        if abs(var_24h) < 8:
            score += 5
        if not vol_decaying:
            score += 5

        # Usar is_parabolic_inicio() existente
        if is_parabolic_inicio(curvature, var_24h, mom_dir, v_pct):
            return "PARABOLIC INICIO", round(score + 5, 1)

        if event_type == "REVERSAL":
            if mom_dir in ("COLAPSANDO", "BAJANDO"):
                score += 15
            if buy_ratio < 0.42:
                score += 10
            if vol_decaying:
                score += 8
            # Usar is_parabolic_collapse() existente
            if is_parabolic_collapse(curvature, var_24h, mom_dir):
                score += 10
            return "REVERSIÓN POTENCIAL", round(score, 1)

        if score >= 68:
            return "HIGH PROB PUMP", round(score, 1)
        if score >= 50:
            return "MOMENTUM BUILD", round(score, 1)
        if score >= 35:
            return "ACCUMULATION", round(score, 1)
        return "NORMAL", round(score, 1)

    def _no_data(self, event: MarketEvent) -> BacktestTrade:
        return BacktestTrade(
            event=event, direction="LONG",
            bot_signal="SIN DATOS", bot_score=0.0, jens_score=0.0,
            curvature=0.0, mom_dir="NEUTRAL", vol_decaying=False,
            approved=False, reject_reason="Datos insuficientes",
        )


# ══════════════════════════════════════════════════════════════
# REPORTE
# ══════════════════════════════════════════════════════════════

class BacktestReporter:

    SEP  = "═" * 68
    SEP2 = "─" * 68

    def print_full_report(
        self,
        trades: list[BacktestTrade],
        symbol: str,
        days  : int,
    ) -> None:
        print(f"\n╔{self.SEP}")
        print(f"  BACKTESTING REPORT — {symbol}")
        print(f"  Período: últimos {days} días  |  "
              f"Timeframe: 1h  |  Capital base: $100/trade")
        print(f"╠{self.SEP}")

        if not trades:
            print(f"  Sin eventos detectados en el período.")
            print(f"╚{self.SEP}\n")
            return

        # ── Por tipo ──────────────────────────────────────────
        print(f"\n  EVENTOS DETECTADOS Y RESULTADOS")
        print(f"  {self.SEP2}")
        print(f"  {'Tipo':<20} {'Total':>6} {'Bot vio':>8} "
              f"{'Aprobó':>8} {'Ganó':>6} {'PnL$':>8} {'WR':>6}")
        print(f"  {self.SEP2}")

        by_type: dict[str, list[BacktestTrade]] = {}
        for t in trades:
            by_type.setdefault(t.event.event_type, []).append(t)

        total_approved = total_won = 0
        total_pnl = 0.0

        for etype, etrades in sorted(by_type.items()):
            n_total    = len(etrades)
            n_signal   = sum(
                1 for t in etrades
                if t.bot_signal not in ("NORMAL", "SIN DATOS", "ACCUMULATION")
            )
            n_approved = sum(1 for t in etrades if t.approved)
            n_won      = sum(1 for t in etrades if t.approved and t.pnl_usdt > 0)
            pnl_type   = sum(t.pnl_usdt for t in etrades if t.approved)
            wr         = n_won / n_approved * 100 if n_approved > 0 else 0.0
            icon       = "✅" if wr >= 55 else "⚠️ " if wr >= 40 else "❌"

            total_approved += n_approved
            total_won      += n_won
            total_pnl      += pnl_type

            print(f"  {etype:<20} {n_total:>6} {n_signal:>8} "
                  f"{n_approved:>8} {n_won:>6} "
                  f"${pnl_type:>+6.2f} "
                  f"{icon}{wr:>4.0f}%")

        print(f"  {self.SEP2}")
        total_wr = total_won / total_approved * 100 if total_approved > 0 else 0.0
        print(f"  {'TOTAL':<20} {len(trades):>6} {'':>8} "
              f"{total_approved:>8} {total_won:>6} "
              f"${total_pnl:>+6.2f} "
              f"{'✅' if total_wr >= 55 else '❌'}{total_wr:>4.0f}%")

        # ── Mejores / peores trades ───────────────────────────
        approved = [t for t in trades if t.approved]
        if approved:
            print(f"\n  TOP 5 MEJORES TRADES")
            print(f"  {self.SEP2}")
            self._print_trade_rows(
                sorted(approved, key=lambda x: x.pnl_usdt, reverse=True)[:5]
            )
            print(f"\n  TOP 5 PEORES TRADES")
            print(f"  {self.SEP2}")
            self._print_trade_rows(
                sorted(approved, key=lambda x: x.pnl_usdt)[:5]
            )

        # ── Razones de rechazo ────────────────────────────────
        rejected = [t for t in trades if not t.approved]
        if rejected:
            print(f"\n  SEÑALES RECHAZADAS — TOP RAZONES")
            print(f"  {self.SEP2}")
            reasons: dict[str, int] = {}
            for t in rejected:
                reasons[t.reject_reason] = reasons.get(t.reject_reason, 0) + 1
            for reason, count in sorted(reasons.items(), key=lambda x: -x[1])[:8]:
                print(f"  {count:>4}x ({count/len(rejected)*100:>4.0f}%)  {reason}")

        # ── Análisis por tipo ─────────────────────────────────
        print(f"\n  ANÁLISIS — ¿Qué tipo es más rentable para tu bot?")
        print(f"  {self.SEP2}")
        sorted_types = sorted(
            by_type.items(),
            key=lambda x: sum(t.pnl_usdt for t in x[1] if t.approved),
            reverse=True,
        )
        for etype, etrades in sorted_types:
            ap = [t for t in etrades if t.approved]
            if not ap:
                continue
            pnl      = sum(t.pnl_usdt for t in ap)
            wr       = sum(1 for t in ap if t.pnl_usdt > 0) / len(ap) * 100
            avg_jens = sum(t.jens_score for t in ap) / len(ap)
            from collections import Counter
            best_exit = Counter(t.exit_reason for t in ap).most_common(1)[0][0]
            print(f"  {etype:<20} PnL:${pnl:>+7.2f}  "
                  f"WR:{wr:>4.0f}%  "
                  f"Jens:{avg_jens:>4.0f}  "
                  f"Salida típica:{best_exit}")

        # ── Veredicto ─────────────────────────────────────────
        print(f"\n╠{self.SEP}")
        print(f"  VEREDICTO — ¿Funciona el bot en {symbol}?")
        print(f"  {self.SEP2}")
        if total_wr >= 55 and total_pnl > 0:
            print(f"  ✅ BOT RENTABLE en este símbolo")
            print(f"     WR {total_wr:.0f}% con ${total_pnl:+.2f} en {total_approved} trades")
        elif total_wr >= 45 and total_pnl > 0:
            print(f"  ⚠️  BOT MARGINAL — considera ajustar MIN_JENS o ATR mult")
            print(f"     WR {total_wr:.0f}% — ${total_pnl:+.2f} en {total_approved} trades")
        else:
            print(f"  ❌ BOT NO RENTABLE en este escenario")
            print(f"     WR {total_wr:.0f}% — revisar parámetros del risk engine")
        print(f"╚{self.SEP}\n")

    def print_summary(
        self,
        trades: list[BacktestTrade],
        days  : int,
    ) -> None:
        approved  = [t for t in trades if t.approved]
        won       = [t for t in approved if t.pnl_usdt > 0]
        total_pnl = sum(t.pnl_usdt for t in approved)
        wr        = len(won) / len(approved) * 100 if approved else 0.0

        print(f"\n╔{self.SEP}")
        print(f"  BACKTESTING SUMMARY — Top {BT_TOP_SYMBOLS} símbolos")
        print(f"  Período: {days} días  |  {len(trades)} eventos totales")
        print(f"╠{self.SEP}")
        print(f"  Trades aprobados : {len(approved)}")
        print(f"  Win Rate         : {wr:.1f}%  {'✅' if wr >= 55 else '❌'}")
        print(f"  PnL total        : ${total_pnl:+.2f}  ($100/trade base)")
        print(f"  {'✅ SISTEMA RENTABLE' if wr >= 55 and total_pnl > 0 else '❌ AJUSTAR PARÁMETROS'}")
        print(f"╚{self.SEP}\n")

    def _print_trade_rows(self, trades: list[BacktestTrade]) -> None:
        hdr = (f"  {'Tipo':<18} {'Dir':<5} {'PnL%':>7} {'PnL$':>7} "
               f"{'Exit':>10} {'Jens':>5} {'Curv':>6} {'TPs':>6}")
        print(hdr)
        for t in trades:
            tps  = ("TP1" if t.tp1_reached else "") + \
                   ("TP2" if t.tp2_reached else "") + \
                   ("TP3" if t.tp3_reached else "")
            icon = "✅" if t.pnl_usdt > 0 else "❌"
            print(
                f"  {t.event.event_type:<18} "
                f"{t.direction:<5} "
                f"{t.pnl_pct:>+6.1f}% "
                f"{icon}${t.pnl_usdt:>+5.2f} "
                f"{t.exit_reason:>10} "
                f"{t.jens_score:>5.0f} "
                f"{t.curvature:>+6.3f} "
                f"{tps or '--':>6}"
            )


# ══════════════════════════════════════════════════════════════
# MOTOR PRINCIPAL
# ══════════════════════════════════════════════════════════════

class Backtester:

    def __init__(self):
        self.exchange  = connect()
        self.detector  = EventDetector()
        self.simulator = TradeSimulator()
        self.reporter  = BacktestReporter()

    def run(
        self,
        symbol    : Optional[str] = None,
        days      : int           = 30,
        event_type: Optional[str] = None,
    ) -> None:
        candles = days * 24

        if symbol:
            clean  = symbol.upper()
            if "/" not in clean:
                clean += "/USDT"
            symbols = [clean]
        else:
            symbols = self._get_top_symbols(BT_TOP_SYMBOLS)

        all_trades: list[BacktestTrade] = []

        for sym in symbols:
            print(f"  Analizando {sym:<16}", end=" ", flush=True)
            try:
                # Reutiliza _fetch_ohlcv del scanner
                df = _fetch_ohlcv(self.exchange, sym, limit=candles)
                if df is None or len(df) < BT_LOOKBACK_WINDOW + 20:
                    print("insuficiente")
                    continue

                events = self.detector.detect_all(df, sym)
                if event_type:
                    events = [e for e in events
                              if e.event_type == event_type.upper()]

                trades     = [self.simulator.simulate(e, df) for e in events]
                n_approved = sum(1 for t in trades if t.approved)
                n_won      = sum(1 for t in trades if t.approved and t.pnl_usdt > 0)
                all_trades.extend(trades)
                print(f"{len(events):>3} eventos → "
                      f"{n_approved:>3} trades → {n_won:>3} ganados")

            except Exception as exc:
                print(f"error: {exc}")
                continue

        if symbol:
            self.reporter.print_full_report(all_trades, symbol, days)
        else:
            self.reporter.print_summary(all_trades, days)

        self._save_csv(all_trades)

    def _get_top_symbols(self, n: int) -> list[str]:
        try:
            tickers   = self.exchange.fetch_tickers(params={"type": "spot"})
            usdt_only = {s: t for s, t in tickers.items() if s.endswith("/USDT")}
            ranked    = sorted(
                usdt_only.items(),
                key=lambda x: float(x[1].get("quoteVolume") or 0),
                reverse=True,
            )
            return [s for s, _ in ranked[:n]]
        except Exception:
            return ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT"]

    def _save_csv(
        self,
        trades: list[BacktestTrade],
        path  : str = "backtest_results.csv",
    ) -> None:
        import csv
        if not trades:
            return
        fields = [
            "symbol", "event_type", "direction", "move_pct",
            "duration_hours", "timestamp_start",
            "bot_signal", "bot_score", "jens_score",
            "curvature", "mom_dir", "vol_decaying",
            "approved", "reject_reason",
            "entry_price", "sl", "tp1", "tp2", "tp3",
            "exit_price", "exit_reason",
            "pnl_pct", "pnl_usdt",
            "max_profit_pct", "max_loss_pct",
            "tp1_reached", "tp2_reached", "tp3_reached", "sl_hit",
        ]
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for t in trades:
                w.writerow({
                    "symbol"          : t.event.symbol,
                    "event_type"      : t.event.event_type,
                    "direction"       : t.direction,
                    "move_pct"        : t.event.move_pct,
                    "duration_hours"  : t.event.duration_hours,
                    "timestamp_start" : t.event.timestamp_start,
                    "bot_signal"      : t.bot_signal,
                    "bot_score"       : t.bot_score,
                    "jens_score"      : t.jens_score,
                    "curvature"       : round(t.curvature, 4),
                    "mom_dir"         : t.mom_dir,
                    "vol_decaying"    : t.vol_decaying,
                    "approved"        : t.approved,
                    "reject_reason"   : t.reject_reason,
                    "entry_price"     : t.entry_price,
                    "sl"              : t.sl,
                    "tp1"             : t.tp1,
                    "tp2"             : t.tp2,
                    "tp3"             : t.tp3,
                    "exit_price"      : t.exit_price,
                    "exit_reason"     : t.exit_reason,
                    "pnl_pct"         : t.pnl_pct,
                    "pnl_usdt"        : t.pnl_usdt,
                    "max_profit_pct"  : t.max_profit_pct,
                    "max_loss_pct"    : t.max_loss_pct,
                    "tp1_reached"     : t.tp1_reached,
                    "tp2_reached"     : t.tp2_reached,
                    "tp3_reached"     : t.tp3_reached,
                    "sl_hit"          : t.sl_hit,
                })
        print(f"  CSV guardado: {path} ({len(trades)} registros)")


# ══════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backtester CRYPTO ANALYZER v5.3")
    parser.add_argument("--symbol", type=str, default=None,
                        help="Símbolo (ej: VANRY, REZ, BTC)")
    parser.add_argument("--days",   type=int, default=30,
                        help="Días de historial (default: 30)")
    parser.add_argument("--type",   type=str, default=None,
                        help="Filtrar tipo: PARABOLIC_PUMP, SPIKE, REVERSAL, "
                             "EXPONENTIAL, SEMI_PARABOLIC, HIGH_VOLATILITY, STORMY")
    args = parser.parse_args()

    print("\n  BACKTESTER — CRYPTO ANALYZER v5.3")
    print(f"  Modo    : "
          f"{'Símbolo: ' + args.symbol if args.symbol else f'Top {BT_TOP_SYMBOLS} símbolos'}")
    print(f"  Período : {args.days} días")
    print(f"  Tipo    : {args.type or 'Todos'}")
    print()

    bt = Backtester()
    bt.run(symbol=args.symbol, days=args.days, event_type=args.type)
