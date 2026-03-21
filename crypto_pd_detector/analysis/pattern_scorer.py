"""
analysis/pattern_scorer.py — Aggregates all sub-analysis results into
a unified AnalysisResult with recommended action, entry/stop/targets,
and human-readable triggered signals list.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import config
from analysis.momentum_classifier import ClassificationResult, MovementType
from analysis.orderbook_analyzer import OrderBookAnalysisResult
from analysis.phase_detector import MarketPhase, PhaseResult
from analysis.volume_forensics import VolumeForensicsResult
from data.onchain import OnchainData
from data.social import SocialData

logger = logging.getLogger(__name__)


@dataclass
class AnalysisResult:
    symbol: str
    timestamp: datetime

    # Phase
    current_phase: MarketPhase
    phase_confidence: float

    # Classification
    movement_type: MovementType
    pd_score: float                      # -100 to +100

    # Sub-scores
    volume_forensics_score: float        # 0.0 - 1.0 (1.0 = highly suspicious)
    orderbook_score: float
    onchain_score: float
    social_score: float

    # Action
    recommended_action: str              # "WATCH" | "PREPARE_SHORT" | "SHORT_NOW" | "AVOID"
    entry_price: Optional[float] = None
    stop_loss: Optional[float] = None
    targets: Optional[list[float]] = None
    position_size_pct: Optional[float] = None

    # Reasoning
    triggered_signals: list[str] = field(default_factory=list)
    risk_reward: Optional[float] = None
    overall_confidence: float = 0.0
    volume_spike_ratio: float = 1.0      # raw spike_ratio from volume_forensics (for VOL column)


def score_pattern(
    symbol: str,
    current_price: float,
    phase_result: PhaseResult,
    class_result: ClassificationResult,
    vol_result: VolumeForensicsResult,
    ob_result: OrderBookAnalysisResult,
    social: SocialData,
    onchain: OnchainData,
) -> AnalysisResult:
    """Build the unified AnalysisResult from all sub-results."""

    # ------------------------------------------------------------------
    # Sub-scores
    # ------------------------------------------------------------------
    vol_score = vol_result.composite_score
    ob_score = ob_result.composite_score

    # On-chain score
    onchain_score = 0.0
    if onchain.data_available:
        if onchain.top10_wallet_pct and onchain.top10_wallet_pct > config.ONCHAIN_WALLET_CONCENTRATION_THRESHOLD:
            onchain_score += 0.5
        if onchain.dormant_wallets_moved > 0:
            onchain_score += min(0.5, onchain.dormant_wallets_moved * 0.1)
        if onchain.exchange_inflow_spike:
            onchain_score += 0.3
    onchain_score = min(1.0, onchain_score)

    # Social score
    social_score = 0.0
    if social.mention_spike_pct > config.IGNITION_SOCIAL_SPIKE_PCT:
        social_score += 0.5
    if social.telegram_signal_group_spike:
        social_score += 0.3
    if social.data_available and not social.verified_news_found:   # BUG-05: only penalise when data was actually fetched
        social_score += 0.2
    social_score = min(1.0, social_score)

    # ------------------------------------------------------------------
    # Overall confidence — adaptive weights (BUG-01)
    # Optional components only contribute when their data source is live.
    # Weights are normalised so they always sum to 1.0.
    # ------------------------------------------------------------------
    w_phase   = 0.33
    w_class   = 0.33
    w_vol     = 0.14
    w_ob      = 0.14
    w_onchain = 0.06 if onchain.data_available else 0.0
    w_social  = 0.06 if social.data_available  else 0.0
    w_total   = w_phase + w_class + w_vol + w_ob + w_onchain + w_social

    overall_confidence = float(
        (
            phase_result.confidence * w_phase
            + class_result.confidence * w_class
            + vol_score  * w_vol
            + ob_score   * w_ob
            + onchain_score * w_onchain
            + social_score  * w_social
        ) / w_total
    )

    # ------------------------------------------------------------------
    # Action and trade levels
    # ------------------------------------------------------------------
    action, entry, stop, targets, rr, size_pct = _determine_action(
        phase=phase_result.phase,
        movement=class_result.movement_type,
        pd_score=class_result.score,
        confidence=overall_confidence,
        current_price=current_price,
        ob_result=ob_result,
    )

    # ------------------------------------------------------------------
    # Aggregated triggered signals
    # ------------------------------------------------------------------
    all_signals: list[str] = []
    all_signals.extend(phase_result.signals_met)
    all_signals.extend(class_result.signals_fired)
    all_signals.extend(vol_result.triggered)
    all_signals.extend(ob_result.triggered)

    return AnalysisResult(
        symbol=symbol,
        timestamp=datetime.now(timezone.utc),
        current_phase=phase_result.phase,
        phase_confidence=phase_result.confidence,
        movement_type=class_result.movement_type,
        pd_score=float(max(-100.0, min(100.0, class_result.score))),
        volume_forensics_score=vol_score,
        orderbook_score=ob_score,
        onchain_score=onchain_score,
        social_score=social_score,
        recommended_action=action,
        entry_price=entry,
        stop_loss=stop,
        targets=targets,
        position_size_pct=size_pct,
        triggered_signals=all_signals,
        risk_reward=rr,
        overall_confidence=overall_confidence,
        volume_spike_ratio=vol_result.spike_ratio,
    )


def _kelly_size(win_prob: float, risk_reward: float) -> float:
    """
    Half-Kelly position size fraction.
    f* = (p*b - q) / b  where b=R:R, p=win_prob, q=1-p.
    Returns 0.0 when the bet has negative expected value.
    """
    p = max(0.0, min(1.0, win_prob))
    q = 1.0 - p
    b = risk_reward
    if b <= 0:
        return 0.0
    kelly = (p * b - q) / b
    if kelly <= 0:
        return 0.0
    return kelly * config.KELLY_SAFETY_FRACTION


def _determine_action(
    phase: MarketPhase,
    movement: MovementType,
    pd_score: float,
    confidence: float,
    current_price: float,
    ob_result: OrderBookAnalysisResult,
) -> tuple:
    """
    Returns (action, entry, stop, targets, risk_reward, size_pct).
    """
    if movement == MovementType.GENUINE_MOMENTUM:
        return ("AVOID", None, None, None, None, None)

    if movement == MovementType.PUMP_AND_DUMP and phase == MarketPhase.DUMP:
        if confidence >= config.ALERT_MIN_CONFIDENCE:
            entry = current_price
            stop = entry * (1 + config.SHORT_STOP_LOSS_PCT)
            t1 = entry * (1 - config.SHORT_TARGET_1_PCT)
            t2 = entry * (1 - config.SHORT_TARGET_2_PCT)
            t3 = entry * (1 - config.SHORT_TARGET_3_PCT)
            avg_target = (t1 + t2 + t3) / 3
            reward = (entry - avg_target) / entry
            risk = config.SHORT_STOP_LOSS_PCT
            rr = reward / risk if risk > 0 else 0.0
            if rr >= config.MIN_RISK_REWARD:
                # BUG-04: use half-Kelly sizing, capped at MAX_POSITION_SIZE_PCT
                size_pct = min(
                    config.MAX_POSITION_SIZE_PCT,
                    _kelly_size(win_prob=confidence, risk_reward=rr),
                )
                size_pct = max(size_pct, 0.01)  # floor at 1%
                return ("SHORT_NOW", entry, stop, [t1, t2, t3], rr, round(size_pct, 3))
            return ("WATCH", None, None, None, None, None)

    if movement == MovementType.PUMP_AND_DUMP and phase == MarketPhase.DISTRIBUTION:
        return ("PREPARE_SHORT", None, None, None, None, None)

    if movement == MovementType.PUMP_AND_DUMP and phase in (MarketPhase.PUMP, MarketPhase.IGNITION):
        return ("WATCH", None, None, None, None, None)

    # UNKNOWN pero con fase sospechosa y confianza razonable → alertar sin ejecutar
    if phase in (MarketPhase.DISTRIBUTION, MarketPhase.DUMP) and confidence >= 0.40:
        return ("WATCH_PD", None, None, None, None, None)

    return ("WATCH", None, None, None, None, None)
