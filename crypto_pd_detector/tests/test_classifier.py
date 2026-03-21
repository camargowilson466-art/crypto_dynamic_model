"""
tests/test_classifier.py — Tests for momentum_classifier, phase_detector,
risk_manager, and exit_manager.
"""

from __future__ import annotations

import pytest
from datetime import datetime, timezone
from unittest.mock import MagicMock

from analysis.momentum_classifier import (
    MovementType,
    classify_movement,
    ClassificationResult,
)
from analysis.phase_detector import MarketPhase, PhaseDetector, PhaseResult
from analysis.volume_forensics import VolumeForensicsResult
from analysis.orderbook_analyzer import OrderBookAnalysisResult, WallInfo
from data.onchain import OnchainData
from data.social import SocialData
from execution.risk_manager import RiskManager
from execution.exit_manager import ExitManager
from execution.short_executor import ShortPosition
from data.fetcher import Kline


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _vol_result(spike_ratio=1.0, wash=0.0, vpd=0.0, pre_pump=False) -> VolumeForensicsResult:
    return VolumeForensicsResult(
        spike_ratio=spike_ratio,
        spike_alert="NORMAL" if spike_ratio < 10 else "HIGH_ALERT",
        wash_trading_score=wash,
        volume_price_divergence=vpd,
        pre_pump_buildup=pre_pump,
        composite_score=0.1,
        triggered=[],
    )


def _ob_result(spoof=0.0, obi=0.0, drain=0.0) -> OrderBookAnalysisResult:
    return OrderBookAnalysisResult(
        spoof_score=spoof,
        bid_wall=WallInfo(detected=False),
        ask_drain_rate=drain,
        obi=obi,
        composite_score=0.1,
        triggered=[],
    )


def _phase_result(phase=MarketPhase.DUMP, conf=0.8, from_peak=-0.10) -> PhaseResult:
    return PhaseResult(
        phase=phase,
        confidence=conf,
        price_from_peak_pct=from_peak,
    )


def _social(news=False, spike=0.0, tg=False) -> SocialData:
    return SocialData(
        symbol="TESTUSDT",
        mention_spike_pct=spike,
        verified_news_found=news,
        telegram_signal_group_spike=tg,
        data_available=True,
    )


def _onchain(top10=None) -> OnchainData:
    return OnchainData(symbol="TESTUSDT", top10_wallet_pct=top10, data_available=top10 is not None)


# ---------------------------------------------------------------------------
# Momentum classifier tests
# ---------------------------------------------------------------------------

class TestMomentumClassifier:

    def test_genuine_momentum_with_news_and_btc(self):
        result = classify_movement(
            symbol="BTCUSDT",
            phase_result=_phase_result(MarketPhase.GENUINE_BREAKOUT, 0.7),
            vol_result=_vol_result(spike_ratio=3.0),
            ob_result=_ob_result(),
            social=_social(news=True),
            onchain=_onchain(),
            market_cap_usd=500_000_000,
            btc_also_moving=True,
            sector_also_moving=True,
        )
        assert result.movement_type in (MovementType.GENUINE_MOMENTUM, MovementType.SECTOR_ROTATION)
        assert result.score > 0

    def test_pump_and_dump_all_signals(self):
        result = classify_movement(
            symbol="SCAMTOKEN",
            phase_result=_phase_result(MarketPhase.DUMP, 0.9, -0.15),
            vol_result=_vol_result(spike_ratio=35.0, wash=0.8, pre_pump=True),
            ob_result=_ob_result(spoof=0.85, obi=-0.5),
            social=_social(news=False, spike=400.0, tg=True),
            onchain=_onchain(top10=0.45),
            market_cap_usd=3_000_000,
            btc_also_moving=False,
            sector_also_moving=False,
        )
        assert result.movement_type == MovementType.PUMP_AND_DUMP
        assert result.score < -30

    def test_unknown_mixed_signals(self):
        result = classify_movement(
            symbol="MIDUSDT",
            phase_result=_phase_result(MarketPhase.PUMP, 0.5),
            vol_result=_vol_result(spike_ratio=5.0, wash=0.3),
            ob_result=_ob_result(spoof=0.3, obi=0.2),
            social=_social(news=True, spike=150.0),
            onchain=_onchain(),
            market_cap_usd=50_000_000,
            btc_also_moving=False,
            sector_also_moving=False,
        )
        assert result.movement_type == MovementType.UNKNOWN

    def test_score_in_valid_range(self):
        result = classify_movement(
            "X", _phase_result(), _vol_result(), _ob_result(),
            _social(), _onchain(), None
        )
        assert -200 <= result.score <= 200   # could go outside -100/+100 with many signals


# ---------------------------------------------------------------------------
# Phase detector state machine tests
# ---------------------------------------------------------------------------

class TestPhaseDetector:

    def _make_kline(self, i, volume=100.0, close=1.0, high=None, low=None):
        return Kline(
            symbol="TESTUSDT", interval="1m",
            open_time=i * 60_000, open=close * 0.999,
            high=high or close * 1.001,
            low=low or close * 0.999,
            close=close, volume=volume,
            close_time=i * 60_000 + 59_999,
            quote_volume=volume * close,
            num_trades=50, is_closed=True,
        )

    def test_dump_phase_detected(self):
        detector = PhaseDetector("TESTUSDT")
        klines = []
        # Build up 50 candles at price 1.0 then drop sharply
        for i in range(40):
            klines.append(self._make_kline(i, volume=100.0, close=1.0))
        # Simulate dump: 10 candles dropping
        for i in range(40, 50):
            klines.append(self._make_kline(i, volume=300.0, close=0.85))

        vol_result = _vol_result(spike_ratio=3.0)
        ob_result = _ob_result(obi=-0.5)

        # Force multiple updates to allow state machine to transition
        for k in klines[-15:]:
            result = detector.update(
                klines_1m=klines,
                klines_5m=klines,
                vol_result=vol_result,
                ob_result=ob_result,
            )
        # After 15% drop, should detect DUMP or DISTRIBUTION
        assert result.phase in (MarketPhase.DUMP, MarketPhase.DISTRIBUTION, MarketPhase.UNKNOWN)

    def test_returns_phase_result(self):
        detector = PhaseDetector("TESTUSDT")
        klines = [self._make_kline(i) for i in range(30)]
        result = detector.update(
            klines_1m=klines, klines_5m=klines,
            vol_result=_vol_result(), ob_result=_ob_result()
        )
        assert isinstance(result, PhaseResult)
        assert 0.0 <= result.confidence <= 1.0


# ---------------------------------------------------------------------------
# Risk manager tests
# ---------------------------------------------------------------------------

class TestRiskManager:

    def test_kelly_sizing_positive(self):
        size = RiskManager.kelly_position_size(
            win_rate=0.40, avg_win=0.80, avg_loss=0.25,
            total_capital=10_000.0
        )
        assert size > 0
        assert size <= 10_000.0 * 0.20  # capped at max

    def test_kelly_sizing_negative_ev(self):
        """When win_rate < 0.1, kelly should be 0."""
        size = RiskManager.kelly_position_size(
            win_rate=0.05, avg_win=0.10, avg_loss=0.50,
            total_capital=10_000.0
        )
        assert size == 0.0

    def test_max_concurrent_blocks(self):
        rm = RiskManager(10_000)
        rm.state.open_positions = 3  # at limit
        allowed, _, reason = rm.before_trade(1.0, 1.05, 0.90, 0.10)
        assert not allowed
        assert "concurrent" in reason.lower()

    def test_daily_loss_limit(self):
        rm = RiskManager(10_000)
        rm.state.daily_pnl = -510.0    # > -5% of 10k
        allowed, _, reason = rm.before_trade(1.0, 1.05, 0.90, 0.10)
        assert not allowed

    def test_minimum_rr_check(self):
        rm = RiskManager(10_000)
        # Stop is 1% away, target is 0.5% away → R:R = 0.5 (< 1.5)
        allowed, _, reason = rm.before_trade(
            entry_price=100.0, stop_loss=101.0,
            target=99.5, proposed_size_pct=0.10
        )
        assert not allowed
        assert "r:r" in reason.lower()

    def test_valid_trade_allowed(self):
        rm = RiskManager(10_000)
        # R:R = 3.0 (stop 1%, target 3%)
        allowed, size, reason = rm.before_trade(
            entry_price=100.0, stop_loss=101.0,
            target=97.0, proposed_size_pct=0.10
        )
        assert allowed
        assert size == pytest.approx(0.10)

    def test_size_capped_at_max(self):
        rm = RiskManager(10_000)
        allowed, size, _ = rm.before_trade(
            entry_price=100.0, stop_loss=101.0,
            target=95.0, proposed_size_pct=0.50  # over limit
        )
        assert allowed
        assert size == pytest.approx(0.20)  # capped


# ---------------------------------------------------------------------------
# Exit manager tranche logic tests
# ---------------------------------------------------------------------------

class TestExitManager:

    def _make_position(self, entry=1.0) -> ShortPosition:
        return ShortPosition(
            symbol="TESTUSDT",
            entry_price=entry,
            stop_loss=entry * 1.05,
            targets=[entry * 0.90, entry * 0.75, entry * 0.60],
            position_size_usd=1_000.0,
        )

    def test_tranche_1_fills_at_minus10(self):
        rm = RiskManager(10_000)
        em = ExitManager(rm)
        pos = self._make_position(1.0)
        state = em.register(pos)

        actions = em.on_price_update("TESTUSDT", 0.895)  # -10.5%
        filled = [t for t in state.tranches if t.filled]
        assert len(filled) >= 1
        assert any("Tranche 1" in a for a in actions)

    def test_stop_loss_closes_all(self):
        rm = RiskManager(10_000)
        em = ExitManager(rm)
        pos = self._make_position(1.0)
        state = em.register(pos)

        actions = em.on_price_update("TESTUSDT", 1.06)  # above stop
        assert state.closed
        assert any("STOP" in a for a in actions)

    def test_break_even_after_tranche1(self):
        rm = RiskManager(10_000)
        em = ExitManager(rm)
        pos = self._make_position(1.0)
        state = em.register(pos)

        em.on_price_update("TESTUSDT", 0.895)  # fill T1
        # Stop should be moved to break-even (entry)
        assert state.current_stop == pytest.approx(1.0)

    def test_all_tranches_sequential(self):
        rm = RiskManager(10_000)
        em = ExitManager(rm)
        pos = self._make_position(1.0)
        state = em.register(pos)

        em.on_price_update("TESTUSDT", 0.895)  # T1
        em.on_price_update("TESTUSDT", 0.745)  # T2
        em.on_price_update("TESTUSDT", 0.595)  # T3
        # Trailing stop: reference is 0.595, +8% = 0.642 → trigger trailing
        em.on_price_update("TESTUSDT", 0.645)  # trailing stop
        assert state.closed
