"""
analysis/phase_detector.py — Market phase state machine.

Phases:
  UNKNOWN → ACCUMULATION → IGNITION → PUMP → DISTRIBUTION → DUMP
  (or GENUINE_BREAKOUT for organic moves)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Sequence

import numpy as np

import config
from analysis.orderbook_analyzer import OrderBookAnalysisResult
from analysis.volume_forensics import VolumeForensicsResult
from data.fetcher import Kline, OrderBook

logger = logging.getLogger(__name__)


class MarketPhase(Enum):
    UNKNOWN = 0
    ACCUMULATION = 1
    IGNITION = 2
    PUMP = 3
    DISTRIBUTION = 4
    DUMP = 5
    GENUINE_BREAKOUT = 6


PHASE_COLORS = {
    MarketPhase.UNKNOWN: "white",
    MarketPhase.ACCUMULATION: "cyan",
    MarketPhase.IGNITION: "yellow",
    MarketPhase.PUMP: "green",
    MarketPhase.DISTRIBUTION: "orange3",
    MarketPhase.DUMP: "red",
    MarketPhase.GENUINE_BREAKOUT: "bright_green",
}

PHASE_LABELS = {
    MarketPhase.UNKNOWN: "UNKNOWN",
    MarketPhase.ACCUMULATION: "ACCUMULATION",
    MarketPhase.IGNITION: "IGNITION",
    MarketPhase.PUMP: "PUMP",
    MarketPhase.DISTRIBUTION: "DISTRIBUTION",
    MarketPhase.DUMP: "DUMP",
    MarketPhase.GENUINE_BREAKOUT: "GENUINE",
}


@dataclass
class PhaseResult:
    phase: MarketPhase
    confidence: float                    # 0.0 - 1.0
    signals_met: list[str] = field(default_factory=list)
    signals_missing: list[str] = field(default_factory=list)
    price_from_ignition_pct: float = 0.0
    price_from_peak_pct: float = 0.0     # negative = below peak


# ---------------------------------------------------------------------------
# Technical indicator helpers
# ---------------------------------------------------------------------------

def _rsi(closes: np.ndarray, period: int = 14) -> float:
    if len(closes) < period + 1:
        return 50.0
    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = gains[-period:].mean() + 1e-9
    avg_loss = losses[-period:].mean() + 1e-9
    rs = avg_gain / avg_loss
    return float(100 - 100 / (1 + rs))


def _atr(klines: Sequence[Kline], period: int = 14) -> float:
    if len(klines) < 2:
        return 0.0
    trs = []
    klist = list(klines)
    for i in range(1, len(klist)):
        high = klist[i].high
        low = klist[i].low
        prev_close = klist[i - 1].close
        trs.append(max(high - low, abs(high - prev_close), abs(low - prev_close)))
    if not trs:
        return 0.0
    return float(np.mean(trs[-period:]))


def _avg_volume(klines: Sequence[Kline]) -> float:
    if not klines:
        return 1.0
    return float(np.mean([k.volume for k in klines])) + 1e-9


def _recent_high(klines: Sequence[Kline], n: int = 20) -> float:
    if not klines:
        return 0.0
    return max(k.high for k in list(klines)[-n:])


def _buy_sell_ratio(klines: Sequence[Kline], n: int = 3) -> float:
    """
    Approximate buy/sell ratio from taker buy volume in last N candles.
    Binance klines don't include taker buy vol in WS stream at this depth,
    so we use price-close direction as proxy.
    """
    ks = list(klines)[-n:]
    buys = sum(1 for k in ks if k.close > k.open)
    sells = sum(1 for k in ks if k.close <= k.open)
    return buys / (buys + sells + 1e-9)


# ---------------------------------------------------------------------------
# Phase detector
# ---------------------------------------------------------------------------

class PhaseDetector:
    """
    Stateful phase detector per symbol.
    Call update() on each new closed candle.
    """

    def __init__(self, symbol: str):
        self.symbol = symbol
        self._phase = MarketPhase.UNKNOWN
        self._ignition_price: Optional[float] = None
        self._peak_price: float = 0.0
        self._consecutive_sell_candles = 0

    @property
    def current_phase(self) -> MarketPhase:
        return self._phase

    def update(
        self,
        klines_1m: Sequence[Kline],
        klines_5m: Sequence[Kline],
        vol_result: VolumeForensicsResult,
        ob_result: OrderBookAnalysisResult,
        social_mention_spike_pct: float = 0.0,
        funding_rate: float = 0.0,
        oi_history: Sequence[tuple[float, float]] = (),
    ) -> PhaseResult:
        """Evaluate all phase conditions and transition if appropriate."""

        if len(klines_1m) < 10:
            return PhaseResult(phase=MarketPhase.UNKNOWN, confidence=0.0)

        closes_1m = np.array([k.close for k in klines_1m], dtype=float)
        closes_5m = np.array([k.close for k in klines_5m], dtype=float) if klines_5m else closes_1m
        current_price = closes_1m[-1]

        # Track peak
        self._peak_price = max(self._peak_price, current_price)

        # RSI on 5m
        rsi_5m = _rsi(closes_5m)

        # ATR as % of price (4-hour lookback ≈ 240 1m candles)
        lookback_candles = config.PHASE_LOOKBACK_HOURS * 60
        atr_window = list(klines_1m)[-lookback_candles:]
        atr_val = _atr(atr_window)
        atr_pct = atr_val / (current_price + 1e-9)

        # Volume stats
        avg_vol = _avg_volume(list(klines_1m)[:-1])  # exclude current forming candle
        current_vol = klines_1m[-1].volume if klines_1m else 0.0
        vol_ratio = current_vol / (avg_vol + 1e-9)

        # Price from ignition / peak
        price_from_ignition = 0.0
        if self._ignition_price and self._ignition_price > 0:
            price_from_ignition = (current_price - self._ignition_price) / self._ignition_price

        price_from_peak = (current_price - self._peak_price) / (self._peak_price + 1e-9)

        # Buy/sell balance
        buy_ratio_3c = _buy_sell_ratio(klines_1m, 3)
        if buy_ratio_3c < 0.34:   # 0 of 3 or 1 of 3 candles bullish
            self._consecutive_sell_candles = min(self._consecutive_sell_candles + 1, 10)
        else:
            self._consecutive_sell_candles = 0

        # --- Evaluate each phase ---
        result = self._evaluate_phases(
            atr_pct=atr_pct,
            vol_ratio=vol_ratio,
            current_price=current_price,
            rsi_5m=rsi_5m,
            ob_result=ob_result,
            vol_result=vol_result,
            social_mention_spike_pct=social_mention_spike_pct,
            funding_rate=funding_rate,
            price_from_ignition=price_from_ignition,
            price_from_peak=price_from_peak,
            klines_1m=klines_1m,
            oi_history=oi_history,
        )

        # State transition
        if result.confidence >= 0.5:
            if self._phase != result.phase:
                logger.info("[%s] Phase transition: %s → %s (conf=%.2f)",
                            self.symbol, self._phase.name, result.phase.name, result.confidence)
            if result.phase == MarketPhase.IGNITION and self._ignition_price is None:
                self._ignition_price = current_price
            if result.phase in (MarketPhase.UNKNOWN, MarketPhase.GENUINE_BREAKOUT):
                self._ignition_price = None
                self._peak_price = current_price
            self._phase = result.phase

        result.price_from_ignition_pct = price_from_ignition
        result.price_from_peak_pct = price_from_peak
        return result

    # ------------------------------------------------------------------

    def _evaluate_phases(
        self,
        atr_pct: float,
        vol_ratio: float,
        current_price: float,
        rsi_5m: float,
        ob_result: OrderBookAnalysisResult,
        vol_result: VolumeForensicsResult,
        social_mention_spike_pct: float,
        funding_rate: float,
        price_from_ignition: float,
        price_from_peak: float,
        klines_1m: Sequence[Kline],
        oi_history: Sequence[tuple[float, float]] = (),
    ) -> PhaseResult:

        # --- DUMP (highest priority — immediate short trigger) ---
        dump_signals = []
        dump_missing = []
        if price_from_peak <= -config.DUMP_PRICE_DROP_PCT:
            dump_signals.append(f"Price -{abs(price_from_peak)*100:.1f}% from peak")
        else:
            dump_missing.append("Price drop < 8% from peak")

        if self._consecutive_sell_candles >= config.DUMP_CONSECUTIVE_SELL_CANDLES:
            dump_signals.append(f"{self._consecutive_sell_candles} consecutive sell candles")
        else:
            dump_missing.append("< 3 consecutive sell candles")

        if ob_result.obi <= config.OBI_STRONG_SELL:
            dump_signals.append(f"OBI {ob_result.obi:.2f} (sell-heavy)")
        else:
            dump_missing.append("OBI not sell-heavy")

        if not ob_result.bid_wall.detected or ob_result.bid_wall.disappeared_near_price:
            dump_signals.append("Bid walls absent/vanished")
        else:
            dump_missing.append("Bid wall still present")

        dump_conf = len(dump_signals) / (len(dump_signals) + len(dump_missing) + 1e-9)
        if dump_conf >= 0.60:
            return PhaseResult(MarketPhase.DUMP, dump_conf, dump_signals, dump_missing,
                               price_from_ignition, price_from_peak)

        # --- DISTRIBUTION ---
        dist_signals = []
        dist_missing = []
        if vol_result.volume_price_divergence > 0.4:
            dist_signals.append("High vol but price losing momentum")
        else:
            dist_missing.append("Volume-price divergence not in distribution pattern")

        if ob_result.obi < config.DISTRIBUTION_OBI_DROP and self._phase == MarketPhase.PUMP:
            dist_signals.append(f"OBI dropped from pump levels to {ob_result.obi:.2f}")
        else:
            dist_missing.append("OBI shift not detected from pump levels")

        if funding_rate < 0 and self._phase == MarketPhase.PUMP:
            dist_signals.append("Funding rate declining from peak")
        else:
            dist_missing.append("Funding rate not declining")

        if rsi_5m > 75:
            dist_signals.append(f"RSI {rsi_5m:.1f} still elevated")
        else:
            dist_missing.append("RSI not elevated")

        dist_conf = len(dist_signals) / (len(dist_signals) + len(dist_missing) + 1e-9)
        if dist_conf >= 0.50 and self._phase in (MarketPhase.PUMP, MarketPhase.DISTRIBUTION):
            return PhaseResult(MarketPhase.DISTRIBUTION, dist_conf, dist_signals, dist_missing,
                               price_from_ignition, price_from_peak)

        # --- PUMP ---
        pump_signals = []
        pump_missing = []
        if price_from_ignition >= config.PUMP_MIN_GAIN_PCT:
            pump_signals.append(f"Price +{price_from_ignition*100:.1f}% from ignition")
        else:
            pump_missing.append(f"Price gain < {config.PUMP_MIN_GAIN_PCT*100:.0f}% from ignition")

        if rsi_5m >= config.RSI_OVERBOUGHT:
            pump_signals.append(f"RSI 5m {rsi_5m:.1f} (overbought)")
        else:
            pump_missing.append(f"RSI {rsi_5m:.1f} < {config.RSI_OVERBOUGHT}")

        if funding_rate > 0:
            pump_signals.append(f"Funding rate positive ({funding_rate:.4f})")
        else:
            pump_missing.append("Funding rate not positive")

        pump_conf = len(pump_signals) / (len(pump_signals) + len(pump_missing) + 1e-9)
        if pump_conf >= 0.50 and self._phase in (MarketPhase.IGNITION, MarketPhase.PUMP):
            return PhaseResult(MarketPhase.PUMP, pump_conf, pump_signals, pump_missing,
                               price_from_ignition, price_from_peak)

        # --- IGNITION (mathematical — zero dependency on social data) ---
        ign_signals = []
        ign_missing = []

        # A) Volume explosion
        if vol_ratio >= config.IGNITION_VOLUME_SPIKE_X:
            ign_signals.append(f"Volume spike {vol_ratio:.1f}x (ignition)")
        else:
            ign_missing.append(f"Volume {vol_ratio:.1f}x < {config.IGNITION_VOLUME_SPIKE_X}x baseline")

        # B) Ask-side liquidity collapse (asks swept in 3 consecutive snapshots)
        if ob_result.ask_drain_3snap >= config.IGNITION_ASK_DRAIN_3SNAP:
            ign_signals.append(f"Ask collapse: {ob_result.ask_drain_3snap:.2f} drain/snap")
        else:
            ign_missing.append(f"Ask drain {ob_result.ask_drain_3snap:.2f} < {config.IGNITION_ASK_DRAIN_3SNAP}")

        # C) Price velocity acceleration (parabolic, not linear)
        vel_ratio = 0.0
        if len(klines_1m) >= 12:
            ks = list(klines_1m)
            vels = [
                abs(ks[i].close - ks[i - 1].close) / (ks[i - 1].close + 1e-9)
                for i in range(len(ks) - 11, len(ks) - 1)
            ]
            avg_vel = float(np.mean(vels)) + 1e-9
            curr_vel = abs(ks[-1].close - ks[-2].close) / (ks[-2].close + 1e-9)
            vel_ratio = curr_vel / avg_vel
        if vel_ratio >= config.IGNITION_PRICE_VEL_MULT:
            ign_signals.append(f"Price velocity {vel_ratio:.1f}x mean (parabolic)")
        else:
            ign_missing.append(f"Price velocity {vel_ratio:.1f}x < {config.IGNITION_PRICE_VEL_MULT}x")

        # D) Open Interest spike: OI increased >= 15% in last 5 minutes = new capital entering
        oi_spike_pct = 0.0
        if len(oi_history) >= 2:
            oi_recent = oi_history[-1][1]
            cutoff = oi_history[-1][0] - 300.0   # 5 minutes ago
            oi_baseline = next(
                (oi for ts, oi in reversed(oi_history) if ts <= cutoff), None
            )
            if oi_baseline and oi_baseline > 0:
                oi_spike_pct = (oi_recent - oi_baseline) / oi_baseline
        if oi_spike_pct >= 0.15:
            ign_signals.append(f"OI spike +{oi_spike_pct*100:.0f}% in 5min (new capital)")
        else:
            ign_missing.append(
                f"OI spike {oi_spike_pct*100:.0f}% < 15%" if oi_spike_pct else "OI history unavailable (spot-only token)"
            )

        # E) Sustained buy pressure (OBI >= threshold for N consecutive snapshots)
        if ob_result.obi_consecutive_bullish >= config.IGNITION_OBI_CONSECUTIVE:
            ign_signals.append(
                f"Sustained buy OBI>={config.IGNITION_OBI_MIN} "
                f"x{ob_result.obi_consecutive_bullish} snapshots"
            )
        else:
            ign_missing.append(
                f"OBI consecutive bullish {ob_result.obi_consecutive_bullish}"
                f" < {config.IGNITION_OBI_CONSECUTIVE}"
            )

        # DISABLED — social data dependency (always 0.0 — stub not connected to Telegram)
        # if social_mention_spike_pct >= config.IGNITION_SOCIAL_SPIKE_PCT:
        #     ign_signals.append(f"Social mentions +{social_mention_spike_pct:.0f}%")
        # else:
        #     ign_missing.append(f"Social spike < {config.IGNITION_SOCIAL_SPIKE_PCT}%")

        # DISABLED — bid wall replaced by ask collapse (B) and sustained OBI (E)
        # if ob_result.bid_wall.is_moving_up:
        #     ign_signals.append("Bid wall moving up")
        # else:
        #     ign_missing.append("No moving bid wall")

        # 5 conditions (D always missing until OI infra added) — need 3/5 = conf >= 0.60
        ign_conf = len(ign_signals) / (len(ign_signals) + len(ign_missing) + 1e-9)
        if ign_conf >= 0.60 and self._phase in (MarketPhase.ACCUMULATION, MarketPhase.IGNITION, MarketPhase.UNKNOWN):
            return PhaseResult(MarketPhase.IGNITION, ign_conf, ign_signals, ign_missing,
                               price_from_ignition, price_from_peak)

        # --- ACCUMULATION ---
        acc_signals = []
        acc_missing = []
        if atr_pct <= config.ACCUMULATION_ATR_PCT:
            acc_signals.append(f"ATR {atr_pct*100:.2f}% (tight range)")
        else:
            acc_missing.append(f"ATR {atr_pct*100:.2f}% > {config.ACCUMULATION_ATR_PCT*100:.1f}%")

        if config.ACCUMULATION_VOLUME_MIN_X <= vol_ratio <= config.ACCUMULATION_VOLUME_MAX_X:
            acc_signals.append(f"Volume {vol_ratio:.1f}x (accumulation range)")
        else:
            acc_missing.append(f"Volume ratio {vol_ratio:.1f}x outside accumulation window")

        if ob_result.ask_drain_rate > 0.2:
            acc_signals.append(f"Ask liquidity draining ({ob_result.ask_drain_rate:.2f})")
        else:
            acc_missing.append("No significant ask drain")

        if ob_result.obi >= 0.4:
            acc_signals.append(f"OBI {ob_result.obi:.2f} (buy pressure)")
        else:
            acc_missing.append(f"OBI {ob_result.obi:.2f} < 0.4")

        acc_conf = len(acc_signals) / (len(acc_signals) + len(acc_missing) + 1e-9)
        if acc_conf >= 0.50:
            return PhaseResult(MarketPhase.ACCUMULATION, acc_conf, acc_signals, acc_missing,
                               price_from_ignition, price_from_peak)

        # --- GENUINE BREAKOUT ---
        if vol_ratio >= 3 and vol_result.wash_trading_score < 0.3 and rsi_5m < config.RSI_OVERBOUGHT:
            return PhaseResult(
                MarketPhase.GENUINE_BREAKOUT,
                0.55,
                ["Moderate vol increase", "Low wash trading", "RSI not extreme"],
                [],
                price_from_ignition,
                price_from_peak,
            )

        return PhaseResult(
            phase=self._phase if self._phase != MarketPhase.UNKNOWN else MarketPhase.UNKNOWN,
            confidence=0.3,
            signals_met=["No clear phase signals"],
            price_from_ignition_pct=price_from_ignition,
            price_from_peak_pct=price_from_peak,
        )
