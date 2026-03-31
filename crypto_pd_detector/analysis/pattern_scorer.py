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

    # Pre-pump enrichment (PrePumpPredictor)
    pre_pump_score:  float = 0.0         # 0-100
    pre_pump_label:  str   = "NORMAL"    # PRE-PUMP | WATCH | NORMAL
    cvd_divergence:  float = 0.0         # CVD divergence strength
    ask_drain_pct:   float = 0.0         # ask-side drain %

    # Post-pump enrichment (PostPumpAnalyzer)
    post_pump_wyckoff:      str   = "NONE"   # UTAD | SOW | LPSY | DISTRIBUTION | NONE
    post_pump_wyckoff_conf: float = 0.0
    post_pump_fib_support:  float = 0.0      # nearest Fibonacci support price
    post_pump_fib_ratio:    float = 0.0      # nearest Fibonacci ratio (e.g. 0.618)
    echo_bounce_prob:       float = 0.0      # probability of echo bounce [0-1]
    echo_bounce_target:     float = 0.0      # target price for echo1
    pump_move_pct:          float = 0.0      # total pump magnitude %


def score_pattern(
    symbol: str,
    current_price: float,
    phase_result: PhaseResult,
    class_result: ClassificationResult,
    vol_result: VolumeForensicsResult,
    ob_result: OrderBookAnalysisResult,
    social: SocialData,
    onchain: OnchainData,
    pre_pump_result=None,   # Optional[PrePumpResult]
    post_pump_result=None,  # Optional[PostPumpResult]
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
    # Pre-pump boost: early accumulation signals increase alert sensitivity
    # ------------------------------------------------------------------
    if pre_pump_result is not None and pre_pump_result.score >= 50:
        if phase_result.phase in (MarketPhase.ACCUMULATION, MarketPhase.IGNITION):
            # Proportional boost: score=50 → +0, score=100 → +0.15
            boost = (pre_pump_result.score - 50.0) / 50.0 * 0.15
            overall_confidence = min(1.0, overall_confidence + boost)

    # ------------------------------------------------------------------
    # Post-pump Wyckoff boost: UTAD/SOW improve SHORT confidence
    # ------------------------------------------------------------------
    if post_pump_result is not None and post_pump_result.has_data:
        wyckoff_phase = post_pump_result.wyckoff.detected
        if wyckoff_phase in ("UTAD", "SOW"):
            if phase_result.phase in (MarketPhase.DISTRIBUTION, MarketPhase.DUMP):
                overall_confidence = min(1.0, overall_confidence + 0.08)
        elif wyckoff_phase == "LPSY":
            # LPSY = last point of supply — best SHORT entry but before dump
            if phase_result.phase == MarketPhase.DISTRIBUTION:
                overall_confidence = min(1.0, overall_confidence + 0.05)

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

    # Pre-pump enrichment signals
    _pre_pump_score = 0.0
    _pre_pump_label = "NORMAL"
    _cvd_div = 0.0
    _ask_drain = 0.0
    if pre_pump_result is not None:
        _pre_pump_score = pre_pump_result.score
        _pre_pump_label = pre_pump_result.label
        _cvd_div   = pre_pump_result.cvd_divergence_strength
        _ask_drain = pre_pump_result.ask_drain_pct
        if pre_pump_result.score >= 50:
            all_signals.append(
                f"PRE_PUMP:{pre_pump_result.label}({pre_pump_result.score:.0f})"
            )
        if pre_pump_result.cvd_signal.active:
            all_signals.append(f"CVD_DIV:{pre_pump_result.cvd_signal.reason}")
        if pre_pump_result.ask_signal.active:
            all_signals.append(f"ASK_DRAIN:{pre_pump_result.ask_signal.reason}")

    # Post-pump enrichment signals
    _wyckoff      = "NONE"
    _wyckoff_conf = 0.0
    _fib_support  = 0.0
    _fib_ratio    = 0.0
    _echo_prob    = 0.0
    _echo_target  = 0.0
    _pump_move    = 0.0
    if post_pump_result is not None and post_pump_result.has_data:
        _wyckoff      = post_pump_result.wyckoff.detected
        _wyckoff_conf = post_pump_result.wyckoff.confidence
        _pump_move    = post_pump_result.pump_move_pct
        _echo_prob    = post_pump_result.echo.probability
        _echo_target  = post_pump_result.echo.target_echo1
        if post_pump_result.fibonacci is not None:
            _fib_ratio, _fib_support = post_pump_result.fibonacci.nearest_support
        if _wyckoff != "NONE":
            all_signals.append(f"WYCKOFF:{_wyckoff}(conf={_wyckoff_conf:.0%})")
        if post_pump_result.echo.label in ("PROBABLE", "CONFIRMADO"):
            all_signals.append(
                f"ECHO_BOUNCE:{post_pump_result.echo.label}({_echo_prob:.0%})"
            )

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
        # Pre-pump
        pre_pump_score  = _pre_pump_score,
        pre_pump_label  = _pre_pump_label,
        cvd_divergence  = _cvd_div,
        ask_drain_pct   = _ask_drain,
        # Post-pump
        post_pump_wyckoff      = _wyckoff,
        post_pump_wyckoff_conf = _wyckoff_conf,
        post_pump_fib_support  = _fib_support,
        post_pump_fib_ratio    = _fib_ratio,
        echo_bounce_prob       = _echo_prob,
        echo_bounce_target     = _echo_target,
        pump_move_pct          = _pump_move,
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
