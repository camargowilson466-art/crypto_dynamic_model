"""
analysis/volume_forensics.py — Volume anomaly detection.

Detectors:
  a) Volume spike ratio
  b) Wash trading score
  c) Volume-price divergence
  d) Pre-pump volume buildup
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from typing import Sequence

import numpy as np

import config
from data.fetcher import Kline, Trade

logger = logging.getLogger(__name__)


@dataclass
class VolumeForensicsResult:
    spike_ratio: float             # current vol / 20d avg
    spike_alert: str               # "NORMAL" | "SUSPICIOUS" | "HIGH_ALERT"
    wash_trading_score: float      # 0.0 - 1.0
    volume_price_divergence: float # -1.0 = absorption, +1.0 = parabolic, 0 = neutral
    pre_pump_buildup: bool
    composite_score: float         # 0.0 (clean) - 1.0 (highly suspicious)
    triggered: list[str]


# ---------------------------------------------------------------------------
# a) Volume spike ratio
# ---------------------------------------------------------------------------

def volume_spike_ratio(current_volume: float, avg_volume: float) -> float:
    """Returns ratio of current volume to average. >10x suspicious, >30x high alert."""
    if avg_volume <= 0:
        return 0.0
    return current_volume / avg_volume


def _spike_alert(ratio: float) -> str:
    if ratio >= config.VOLUME_SPIKE_HIGH_ALERT:
        return "HIGH_ALERT"
    if ratio >= config.VOLUME_SPIKE_SUSPICIOUS:
        return "SUSPICIOUS"
    return "NORMAL"


# ---------------------------------------------------------------------------
# b) Wash trading score
# ---------------------------------------------------------------------------

def wash_trading_score(trades: Sequence[Trade]) -> float:
    """
    Detect circular trading patterns in a sequence of trades.
    Score: 0.0 (clean) to 1.0 (highly suspicious wash trading).

    Heuristics:
    1. Buy-sell pairs with equal size within WASH_TRADING_WINDOW_SECONDS
    2. Very stable bid-ask spread despite massive volume
    3. Large number of self-cancelling volume pairs
    """
    if len(trades) < 4:
        return 0.0

    window_ms = config.WASH_TRADING_WINDOW_SECONDS * 1_000
    suspicion_count = 0
    total_pairs = 0

    # Group by approximate size bucket (±2% tolerance)
    buys: list[Trade] = [t for t in trades if not t.is_buyer_maker]
    sells: list[Trade] = [t for t in trades if t.is_buyer_maker]

    for buy in buys:
        for sell in sells:
            if abs(sell.timestamp - buy.timestamp) > window_ms:
                continue
            size_diff = abs(buy.qty - sell.qty) / max(buy.qty, sell.qty)
            if size_diff < 0.02:       # within 2% = suspicious match
                suspicion_count += 1
            total_pairs += 1

    if total_pairs == 0:
        return 0.0

    raw_score = suspicion_count / max(total_pairs, 1)

    # Bonus: if total buy vol ≈ total sell vol within 5% = strong indicator
    total_buy_vol = sum(t.qty for t in buys)
    total_sell_vol = sum(t.qty for t in sells)
    if total_buy_vol > 0 and total_sell_vol > 0:
        vol_balance = abs(total_buy_vol - total_sell_vol) / max(total_buy_vol, total_sell_vol)
        if vol_balance < 0.05:
            raw_score = min(1.0, raw_score + 0.3)

    return min(1.0, raw_score)


# ---------------------------------------------------------------------------
# c) Volume-price divergence
# ---------------------------------------------------------------------------

def volume_price_divergence(klines: Sequence[Kline]) -> float:
    """
    Correlate volume change with price change.
    Returns:
        ~0.0  = neutral / proportional
        -1.0  = high volume, no price move (absorption / accumulation)
        +1.0  = high volume, parabolic price move (ignition / pump)
        +0.5 with falling price = distribution / dump signal
    """
    if len(klines) < 3:
        return 0.0

    recent = list(klines)[-10:]  # last 10 candles
    volumes = np.array([k.volume for k in recent], dtype=float)
    closes = np.array([k.close for k in recent], dtype=float)

    if volumes.std() == 0 or closes.std() == 0:
        return 0.0

    # Normalize
    vol_norm = (volumes - volumes.mean()) / (volumes.std() + 1e-9)
    price_norm = (closes - closes.mean()) / (closes.std() + 1e-9)

    corr = float(np.corrcoef(vol_norm, price_norm)[0, 1])

    # If recent volume is very high but price is now falling → distribution signal
    recent_vol_avg = volumes[-3:].mean()
    baseline_vol_avg = volumes[:-3].mean() if len(volumes) > 3 else volumes.mean()
    price_change = (closes[-1] - closes[-3]) / (closes[-3] + 1e-9) if len(closes) >= 3 else 0.0

    if recent_vol_avg > baseline_vol_avg * 2 and price_change < -0.02:
        return 0.7   # Distribution / dump signal

    return float(np.clip(corr, -1.0, 1.0))


# ---------------------------------------------------------------------------
# d) Pre-pump volume buildup
# ---------------------------------------------------------------------------

def pre_pump_volume_buildup(klines: Sequence[Kline]) -> bool:
    """
    Detect if volume was building BEFORE the price move.
    Compares last PRE_PUMP_RECENT_HOURS vs prior window.
    """
    if len(klines) < config.PRE_PUMP_LOOKBACK_HOURS:
        return False

    candles_per_hour = _candles_per_hour(klines)
    recent_n = config.PRE_PUMP_RECENT_HOURS * candles_per_hour
    prior_n = (config.PRE_PUMP_LOOKBACK_HOURS - config.PRE_PUMP_RECENT_HOURS) * candles_per_hour

    kline_list = list(klines)
    recent_vol = sum(k.volume for k in kline_list[-recent_n:])
    prior_vol = sum(k.volume for k in kline_list[-recent_n - prior_n: -recent_n])

    if prior_vol <= 0 or prior_n <= 0 or recent_n <= 0:
        return False

    # Compare average per-candle volume (rate), not raw totals
    recent_avg = recent_vol / recent_n
    prior_avg = prior_vol / prior_n
    ratio = recent_avg / prior_avg
    # Volume growing steadily before price explodes = insider accumulation
    price_start = kline_list[-recent_n].close if len(kline_list) > recent_n else kline_list[0].close
    price_end = kline_list[-1].close
    price_change = abs(price_end - price_start) / (price_start + 1e-9)

    # Volume grew but price didn't move much yet
    return ratio > 2.0 and price_change < 0.10


def _candles_per_hour(klines: Sequence[Kline]) -> int:
    if len(klines) < 2:
        return 60
    interval_ms = klines[1].open_time - klines[0].open_time
    if interval_ms <= 0:
        return 60
    candles_ph = int(3_600_000 / interval_ms)
    return max(1, candles_ph)


# ---------------------------------------------------------------------------
# Composite analyser
# ---------------------------------------------------------------------------

def analyze_volume(
    klines: Sequence[Kline],
    trades: Sequence[Trade],
    avg_volume: float,
) -> VolumeForensicsResult:
    """
    Run all volume forensic detectors and return a composite result.
    """
    triggered: list[str] = []

    current_vol = klines[-1].volume if klines else 0.0
    spike = volume_spike_ratio(current_vol, avg_volume)
    alert = _spike_alert(spike)
    if alert != "NORMAL":
        triggered.append(f"Volume spike {spike:.1f}x [{alert}]")

    wash = wash_trading_score(list(trades)[-200:])
    if wash >= config.WASH_TRADING_THRESHOLD:
        triggered.append(f"Wash trading score {wash:.2f}")

    vpd = volume_price_divergence(klines)
    if vpd > 0.5:
        triggered.append(f"Volume-price divergence (parabolic) {vpd:.2f}")
    elif vpd < -0.3:
        triggered.append(f"Volume-price divergence (absorption) {vpd:.2f}")

    pre_pump = pre_pump_volume_buildup(klines)
    if pre_pump:
        triggered.append("Pre-pump volume buildup detected")

    # Composite suspicion score
    score_parts = []
    if alert == "HIGH_ALERT":
        score_parts.append(0.8)
    elif alert == "SUSPICIOUS":
        score_parts.append(0.5)
    else:
        score_parts.append(0.1)

    score_parts.append(wash)
    score_parts.append(max(0, vpd * 0.5))
    score_parts.append(0.6 if pre_pump else 0.0)

    composite = float(np.clip(np.mean(score_parts), 0.0, 1.0))

    return VolumeForensicsResult(
        spike_ratio=spike,
        spike_alert=alert,
        wash_trading_score=wash,
        volume_price_divergence=vpd,
        pre_pump_buildup=pre_pump,
        composite_score=composite,
        triggered=triggered,
    )
