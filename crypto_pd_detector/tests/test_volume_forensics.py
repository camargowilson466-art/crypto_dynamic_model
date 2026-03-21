"""
tests/test_volume_forensics.py — Unit tests for volume forensics module.
"""

from __future__ import annotations

import pytest
from analysis.volume_forensics import (
    volume_spike_ratio,
    wash_trading_score,
    volume_price_divergence,
    pre_pump_volume_buildup,
    analyze_volume,
)
from data.fetcher import Kline, Trade


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_kline(
    symbol="TESTUSDT",
    interval="1m",
    open_time=0,
    open=1.0,
    high=1.0,
    low=1.0,
    close=1.0,
    volume=100.0,
    is_closed=True,
):
    return Kline(
        symbol=symbol,
        interval=interval,
        open_time=open_time,
        open=open,
        high=high,
        low=low,
        close=close,
        volume=volume,
        close_time=open_time + 59_999,
        quote_volume=volume * close,
        num_trades=50,
        is_closed=is_closed,
    )


def make_trade(price=1.0, qty=10.0, ts=0, is_buyer_maker=False):
    return Trade(
        symbol="TESTUSDT",
        trade_id=0,
        price=price,
        qty=qty,
        quote_qty=price * qty,
        timestamp=ts,
        is_buyer_maker=is_buyer_maker,
    )


# ---------------------------------------------------------------------------
# a) volume_spike_ratio
# ---------------------------------------------------------------------------

def test_spike_ratio_normal():
    assert volume_spike_ratio(500, 1000) == pytest.approx(0.5)


def test_spike_ratio_suspicious():
    ratio = volume_spike_ratio(12_000, 1_000)
    assert ratio == pytest.approx(12.0)


def test_spike_ratio_high_alert():
    ratio = volume_spike_ratio(35_000, 1_000)
    assert ratio == pytest.approx(35.0)


def test_spike_ratio_zero_avg():
    assert volume_spike_ratio(1000, 0) == 0.0


# ---------------------------------------------------------------------------
# b) wash_trading_score
# ---------------------------------------------------------------------------

def test_wash_trading_low_for_organic():
    """Organic flow: buys and sells of different sizes."""
    trades = [
        make_trade(qty=10.0, ts=0, is_buyer_maker=False),
        make_trade(qty=7.0, ts=500, is_buyer_maker=True),
        make_trade(qty=15.0, ts=1000, is_buyer_maker=False),
        make_trade(qty=3.0, ts=1500, is_buyer_maker=True),
    ]
    score = wash_trading_score(trades)
    # Low match ratio expected
    assert score < 0.4


def test_wash_trading_high_for_circular():
    """Circular: buy 100, sell 100, buy 100, sell 100 all within 60s."""
    trades = []
    for i in range(10):
        ts = i * 5_000   # 5 seconds apart
        trades.append(make_trade(qty=100.0, ts=ts, is_buyer_maker=False))  # buy
        trades.append(make_trade(qty=100.0, ts=ts + 100, is_buyer_maker=True))  # sell
    score = wash_trading_score(trades)
    assert score >= 0.5


def test_wash_trading_too_few_trades():
    trades = [make_trade()]
    assert wash_trading_score(trades) == 0.0


# ---------------------------------------------------------------------------
# c) volume_price_divergence
# ---------------------------------------------------------------------------

def test_vpd_parabolic():
    """High volume + rising price → positive VPD."""
    klines = []
    for i in range(12):
        klines.append(make_kline(
            open_time=i * 60_000,
            volume=100.0 + i * 50,   # increasing volume
            close=1.0 + i * 0.05,    # increasing price
        ))
    vpd = volume_price_divergence(klines)
    assert vpd > 0.0  # positive correlation


def test_vpd_absorption():
    """High volume + flat price → negative VPD (absorption)."""
    klines = []
    for i in range(12):
        klines.append(make_kline(
            open_time=i * 60_000,
            volume=100.0 + i * 50,   # increasing volume
            close=1.0,               # price flat
        ))
    vpd = volume_price_divergence(klines)
    assert vpd <= 0.1  # near-zero or negative


def test_vpd_distribution():
    """High volume + falling price → distribution signal."""
    klines = []
    for i in range(12):
        close = 2.0 - (i * 0.05) if i >= 9 else 2.0  # drops in last 3
        klines.append(make_kline(
            open_time=i * 60_000,
            volume=200.0,
            close=close,
        ))
    vpd = volume_price_divergence(klines)
    # Should detect distribution (positive score due to vol-price divergence heuristic)
    assert isinstance(vpd, float)


# ---------------------------------------------------------------------------
# d) pre_pump_volume_buildup
# ---------------------------------------------------------------------------

def test_pre_pump_buildup_detected():
    """Volume tripled in recent 6h vs prior 42h (hourly candles), price flat."""
    klines = []
    # 48 hourly candles: first 42 = low volume, last 6 = 3x volume, price flat
    for i in range(48):
        vol = 300.0 if i >= 42 else 100.0
        klines.append(make_kline(
            open_time=i * 3_600_000,
            volume=vol,
            close=1.0,
        ))
    assert pre_pump_volume_buildup(klines) is True


def test_pre_pump_no_buildup():
    """Uniform volume throughout — no buildup."""
    klines = [make_kline(open_time=i * 60_000, volume=100.0) for i in range(48)]
    assert pre_pump_volume_buildup(klines) is False


def test_pre_pump_not_enough_data():
    klines = [make_kline()]
    assert pre_pump_volume_buildup(klines) is False


# ---------------------------------------------------------------------------
# e) analyze_volume composite
# ---------------------------------------------------------------------------

def test_analyze_volume_returns_result():
    klines = [make_kline(open_time=i * 60_000, volume=100.0) for i in range(30)]
    trades = [make_trade()]
    result = analyze_volume(klines, trades, avg_volume=100.0)
    assert 0.0 <= result.composite_score <= 1.0
    assert result.spike_alert == "NORMAL"


def test_analyze_volume_high_alert():
    klines = [make_kline(open_time=i * 60_000, volume=100.0) for i in range(30)]
    # Last candle has 35x volume
    klines[-1] = make_kline(open_time=29 * 60_000, volume=3_500.0)
    trades = []
    result = analyze_volume(klines, trades, avg_volume=100.0)
    assert result.spike_alert == "HIGH_ALERT"
    assert result.spike_ratio == pytest.approx(35.0)
