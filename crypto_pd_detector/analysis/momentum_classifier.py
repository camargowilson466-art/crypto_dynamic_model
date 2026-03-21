"""
analysis/momentum_classifier.py — P&D vs Genuine Momentum classifier.

Aggregates weighted signals into a single score and classification.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import config
from analysis.orderbook_analyzer import OrderBookAnalysisResult
from analysis.phase_detector import MarketPhase, PhaseResult
from analysis.volume_forensics import VolumeForensicsResult
from data.onchain import OnchainData
from data.social import SocialData

logger = logging.getLogger(__name__)


class MovementType(Enum):
    PUMP_AND_DUMP = "pump_and_dump"
    GENUINE_MOMENTUM = "genuine_momentum"
    UNKNOWN = "unknown"
    SECTOR_ROTATION = "sector_rotation"


@dataclass
class ClassificationResult:
    movement_type: MovementType
    score: float                        # -100 to +100  (negative = P&D)
    confidence: float                   # 0.0 - 1.0
    signals_fired: list[str]
    genuine_score_contrib: float
    pd_score_contrib: float


def classify_movement(
    symbol: str,
    phase_result: PhaseResult,
    vol_result: VolumeForensicsResult,
    ob_result: OrderBookAnalysisResult,
    social: SocialData,
    onchain: OnchainData,
    market_cap_usd: Optional[float],
    btc_also_moving: bool = False,
    sector_also_moving: bool = False,
) -> ClassificationResult:
    """
    Aggregate all signals into a score in [-100, +100].
    Negative = P&D, Positive = Genuine.
    """
    score = 0.0
    fired: list[str] = []

    # -------------------------------------------------------------------
    # GENUINE signals (positive)
    # -------------------------------------------------------------------
    genuine_weights = config.GENUINE_SIGNALS

    if social.verified_news_found:
        score += genuine_weights["verifiable_news"]
        fired.append(f"✅ Verified news found (+{genuine_weights['verifiable_news']})")

    if social.exchange_listing:
        score += genuine_weights["exchange_listing"]
        fired.append(f"✅ Exchange listing detected (+{genuine_weights['exchange_listing']})")

    if sector_also_moving:
        score += genuine_weights["sector_correlation"]
        fired.append(f"✅ Sector correlation (+{genuine_weights['sector_correlation']})")

    if btc_also_moving:
        score += genuine_weights["btc_correlation"]
        fired.append(f"✅ BTC also moving (+{genuine_weights['btc_correlation']})")

    if vol_result.pre_pump_buildup is False and vol_result.spike_ratio < 5:
        # Gradual volume buildup (not sudden)
        score += genuine_weights["gradual_volume_buildup"]
        fired.append(f"✅ Gradual volume buildup (+{genuine_weights['gradual_volume_buildup']})")

    if market_cap_usd and market_cap_usd > 100_000_000:
        score += genuine_weights["large_market_cap"]
        fired.append(f"✅ Large market cap >${market_cap_usd/1e6:.0f}M (+{genuine_weights['large_market_cap']})")

    # BUG-10: was sector_also_moving (same trigger as sector_correlation → double-counted +35).
    # Changed to: large-cap + gradual volume (no spike) + no pre-pump buildup.
    if (
        market_cap_usd and market_cap_usd > 50_000_000
        and vol_result.spike_ratio < 10
        and not vol_result.pre_pump_buildup
    ):
        score += genuine_weights["consistent_buyer_profile"]
        fired.append(f"✅ Consistent buyer profile: large-cap gradual accumulation (+{genuine_weights['consistent_buyer_profile']})")

    genuine_contrib = max(0.0, score)

    # -------------------------------------------------------------------
    # P&D signals (negative)
    # -------------------------------------------------------------------
    pd_weights = config.PD_SIGNALS

    if vol_result.spike_ratio >= 30:
        score += pd_weights["volume_spike_30x"]
        fired.append(f"🚨 Volume spike {vol_result.spike_ratio:.0f}x ({pd_weights['volume_spike_30x']})")

    if onchain.top10_wallet_pct and onchain.top10_wallet_pct > 0.20:
        score += pd_weights["single_wallet_dominance"]
        fired.append(f"🚨 Top-10 wallets hold {onchain.top10_wallet_pct*100:.0f}% supply ({pd_weights['single_wallet_dominance']})")

    if not social.verified_news_found and social.data_available:
        score += pd_weights["no_verifiable_news"]
        fired.append(f"🚨 No verifiable news found ({pd_weights['no_verifiable_news']})")

    if market_cap_usd and market_cap_usd < 10_000_000:
        score += pd_weights["micro_cap"]
        fired.append(f"🚨 Micro-cap ${market_cap_usd/1e6:.1f}M ({pd_weights['micro_cap']})")

    if ob_result.spoof_score >= config.SPOOF_SCORE_THRESHOLD:
        score += pd_weights["spoofing_detected"]
        fired.append(f"🚨 Spoofing score {ob_result.spoof_score:.2f} ({pd_weights['spoofing_detected']})")

    if vol_result.pre_pump_buildup:
        score += pd_weights["pre_pump_wallet_movement"]
        fired.append(f"🚨 Pre-pump volume buildup detected ({pd_weights['pre_pump_wallet_movement']})")

    if social.telegram_signal_group_spike:
        score += pd_weights["telegram_signal_spike"]
        fired.append(f"🚨 Telegram signal group spike ({pd_weights['telegram_signal_spike']})")

    if vol_result.wash_trading_score >= config.WASH_TRADING_THRESHOLD:
        score += pd_weights["wash_trading_detected"]
        fired.append(f"🚨 Wash trading score {vol_result.wash_trading_score:.2f} ({pd_weights['wash_trading_detected']})")

    if phase_result.phase == MarketPhase.DUMP and phase_result.price_from_peak_pct < -0.10:
        score += pd_weights["rapid_price_reversal"]
        fired.append(f"🚨 Rapid price reversal {phase_result.price_from_peak_pct*100:.1f}% from peak ({pd_weights['rapid_price_reversal']})")

    pd_contrib = min(0.0, score - genuine_contrib)

    # -------------------------------------------------------------------
    # Sector rotation override
    # -------------------------------------------------------------------
    movement = _classify_score(score)

    if movement == MovementType.GENUINE_MOMENTUM and sector_also_moving and btc_also_moving:
        movement = MovementType.SECTOR_ROTATION

    # Confidence: how far from the classification boundary
    abs_score = abs(score)
    confidence = float(min(abs_score / 50.0, 1.0))

    return ClassificationResult(
        movement_type=movement,
        score=float(score),
        confidence=confidence,
        signals_fired=fired,
        genuine_score_contrib=genuine_contrib,
        pd_score_contrib=pd_contrib,
    )


def _classify_score(score: float) -> MovementType:
    if score > config.GENUINE_SCORE_THRESHOLD:
        return MovementType.GENUINE_MOMENTUM
    if score < config.PD_SCORE_THRESHOLD:
        return MovementType.PUMP_AND_DUMP
    return MovementType.UNKNOWN
