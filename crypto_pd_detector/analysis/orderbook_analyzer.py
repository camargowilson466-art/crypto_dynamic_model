"""
analysis/orderbook_analyzer.py — Order book microstructure analysis.

Detectors:
  a) Spoofing detector
  b) Bid wall detector
  c) Ask side liquidity drain
  d) Bid/Ask order book imbalance (OBI)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

import config
from data.fetcher import OrderBook

logger = logging.getLogger(__name__)


@dataclass
class WallInfo:
    detected: bool
    price_level: Optional[float] = None
    wall_qty: float = 0.0
    total_bid_qty: float = 0.0
    wall_pct: float = 0.0
    is_moving_up: bool = False           # wall price increased across snapshots
    disappeared_near_price: bool = False  # wall vanished when price approached it


@dataclass
class OrderBookAnalysisResult:
    spoof_score: float              # 0.0 - 1.0
    bid_wall: WallInfo
    ask_drain_rate: float           # asks consumed per snapshot (normalized, 10-snap window)
    obi: float                      # -1.0 to +1.0
    composite_score: float          # 0.0 (healthy) - 1.0 (highly suspicious)
    triggered: list[str] = field(default_factory=list)
    ask_drain_3snap: float = 0.0    # avg ask drain per snapshot over last 3 snapshots
    obi_consecutive_bullish: int = 0  # consecutive recent snapshots with OBI >= IGNITION_OBI_MIN


# ---------------------------------------------------------------------------
# a) Spoofing detector
# ---------------------------------------------------------------------------

def detect_spoofing(snapshots: Sequence[OrderBook]) -> float:
    """
    Compare consecutive order book snapshots.
    Large orders that appear and vanish within SPOOF_ORDER_LIFETIME_MS = spoofing.
    Returns spoof_score 0.0 to 1.0.
    """
    if len(snapshots) < 2:
        return 0.0

    spoof_events = 0
    total_large_orders_seen = 0
    lifetime_threshold_s = config.SPOOF_ORDER_LIFETIME_MS / 1_000.0

    # Build a dict of {price: qty} per snapshot and track appearances/disappearances
    prev_bids: dict[float, float] = {}
    prev_asks: dict[float, float] = {}
    large_order_first_seen: dict[tuple, float] = {}  # (side, price) -> first_seen_ts

    for snap in snapshots:
        curr_bids = {p: q for p, q in snap.bids}
        curr_asks = {p: q for p, q in snap.asks}
        ts = snap.timestamp

        # Identify "large" orders: qty > 1% of total side volume
        total_bid_vol = sum(curr_bids.values()) + 1e-9
        total_ask_vol = sum(curr_asks.values()) + 1e-9
        bid_threshold = total_bid_vol * 0.01
        ask_threshold = total_ask_vol * 0.01

        # Track new large orders appearing
        for price, qty in curr_bids.items():
            if qty > bid_threshold:
                key = ("bid", price)
                if key not in large_order_first_seen:
                    large_order_first_seen[key] = ts
                    total_large_orders_seen += 1

        for price, qty in curr_asks.items():
            if qty > ask_threshold:
                key = ("ask", price)
                if key not in large_order_first_seen:
                    large_order_first_seen[key] = ts
                    total_large_orders_seen += 1

        # Detect disappearances
        for key, first_ts in list(large_order_first_seen.items()):
            side, price = key
            current_dict = curr_bids if side == "bid" else curr_asks
            if price not in current_dict:
                lifetime = ts - first_ts
                if 0 < lifetime < lifetime_threshold_s:
                    spoof_events += 1
                del large_order_first_seen[key]

        prev_bids = curr_bids
        prev_asks = curr_asks

    if total_large_orders_seen == 0:
        return 0.0

    return float(np.clip(spoof_events / total_large_orders_seen, 0.0, 1.0))


# ---------------------------------------------------------------------------
# b) Bid wall detector
# ---------------------------------------------------------------------------

def detect_bid_walls(
    current_ob: OrderBook,
    ob_history: Sequence[OrderBook],
) -> WallInfo:
    """
    Detect bid walls: single order > BID_WALL_MIN_PCT of total bid liquidity.
    Tracks if wall moves up (bullish manipulation) or disappears near price (spoof).
    """
    if not current_ob.bids:
        return WallInfo(detected=False)

    total_bid_qty = sum(q for _, q in current_ob.bids) + 1e-9
    wall_threshold = total_bid_qty * config.BID_WALL_MIN_PCT

    # Find the largest single bid level
    max_price, max_qty = max(current_ob.bids, key=lambda x: x[1])
    wall_pct = max_qty / total_bid_qty

    if max_qty < wall_threshold:
        return WallInfo(detected=False)

    wall = WallInfo(
        detected=True,
        price_level=max_price,
        wall_qty=max_qty,
        total_bid_qty=total_bid_qty,
        wall_pct=wall_pct,
    )

    # Is the wall moving up across recent snapshots?
    if len(ob_history) >= 5:
        wall_prices = []
        for snap in list(ob_history)[-5:]:
            if snap.bids:
                snap_total = sum(q for _, q in snap.bids) + 1e-9
                snap_threshold = snap_total * config.BID_WALL_MIN_PCT
                snap_max_p, snap_max_q = max(snap.bids, key=lambda x: x[1])
                if snap_max_q >= snap_threshold:
                    wall_prices.append(snap_max_p)
        if len(wall_prices) >= 3:
            wall.is_moving_up = wall_prices[-1] > wall_prices[0]

    # Did wall disappear when price approached?
    if len(ob_history) >= 2:
        prev = ob_history[-2]
        curr_price = current_ob.bids[0][0] if current_ob.bids else 0
        if prev.bids:
            prev_total = sum(q for _, q in prev.bids) + 1e-9
            prev_max_p, prev_max_q = max(prev.bids, key=lambda x: x[1])
            if prev_max_q / prev_total >= config.BID_WALL_MIN_PCT:
                # Wall was there before; check if gone now and price is close
                curr_max_p, curr_max_q = max(current_ob.bids, key=lambda x: x[1])
                price_proximity = abs(curr_price - prev_max_p) / (prev_max_p + 1e-9)
                wall_gone = curr_max_q / total_bid_qty < config.BID_WALL_MIN_PCT * 0.5
                if wall_gone and price_proximity < 0.005:
                    wall.disappeared_near_price = True

    return wall


# ---------------------------------------------------------------------------
# c) Ask side liquidity drain
# ---------------------------------------------------------------------------

def ask_liquidity_drain(ob_history: Sequence[OrderBook], window: int = 10) -> float:
    """
    Measure rate at which ask liquidity is being absorbed.
    Returns drain_rate: 0.0 (no drain) to 1.0 (fast absorption).
    """
    snaps = list(ob_history)[-window:]
    if len(snaps) < 2:
        return 0.0

    drain_rates = []
    for i in range(1, len(snaps)):
        prev_ask_vol = sum(q for _, q in snaps[i - 1].asks) + 1e-9
        curr_ask_vol = sum(q for _, q in snaps[i].asks) + 1e-9
        drain = (prev_ask_vol - curr_ask_vol) / prev_ask_vol
        drain_rates.append(drain)

    avg_drain = float(np.mean(drain_rates))
    return float(np.clip(avg_drain, 0.0, 1.0))


# ---------------------------------------------------------------------------
# d) Order book imbalance
# ---------------------------------------------------------------------------

def order_book_imbalance(ob: OrderBook, levels: int = 10) -> float:
    """
    OBI = (bid_volume - ask_volume) / (bid_volume + ask_volume)
    Range: -1.0 (all asks) to +1.0 (all bids).
    """
    if not ob.bids or not ob.asks:
        return 0.0

    bid_vol = sum(q for _, q in ob.bids[:levels])
    ask_vol = sum(q for _, q in ob.asks[:levels])
    total = bid_vol + ask_vol
    if total == 0:
        return 0.0
    return float((bid_vol - ask_vol) / total)


# ---------------------------------------------------------------------------
# Composite analyser
# ---------------------------------------------------------------------------

def analyze_orderbook(
    current_ob: OrderBook,
    ob_history: Sequence[OrderBook],
) -> OrderBookAnalysisResult:
    triggered: list[str] = []

    spoof = detect_spoofing(list(ob_history)[-30:])
    if spoof >= config.SPOOF_SCORE_THRESHOLD:
        triggered.append(f"Spoofing detected (score {spoof:.2f})")

    wall = detect_bid_walls(current_ob, ob_history)
    if wall.detected:
        if wall.disappeared_near_price:
            triggered.append(f"Bid wall disappeared near price (spoof signal)")
        elif wall.is_moving_up:
            triggered.append(f"Bid wall moving up @ {wall.price_level:.6f} ({wall.wall_pct*100:.1f}% of liquidity)")

    drain = ask_liquidity_drain(ob_history)
    if drain > 0.3:
        triggered.append(f"Ask liquidity draining fast ({drain:.2f})")

    drain_3snap = ask_liquidity_drain(ob_history, window=3)

    obi = order_book_imbalance(current_ob)
    if obi >= config.OBI_STRONG_BUY:
        triggered.append(f"Strong buy-side OBI {obi:.2f}")
    elif obi <= config.OBI_STRONG_SELL:
        triggered.append(f"Strong sell-side OBI {obi:.2f}")

    # Consecutive snapshots with strong buy OBI (for IGNITION condition E)
    obi_consec = 0
    for snap in list(ob_history)[-config.IGNITION_OBI_CONSECUTIVE:]:
        if order_book_imbalance(snap) >= config.IGNITION_OBI_MIN:
            obi_consec += 1
        else:
            obi_consec = 0  # reset on first non-bullish snapshot

    # Composite suspicion score
    spoof_contrib = spoof * 0.4
    wall_contrib = 0.2 if wall.disappeared_near_price else (0.1 if wall.detected else 0.0)
    drain_contrib = drain * 0.2
    obi_contrib = max(0, -obi) * 0.2   # negative OBI is suspicious (distribution)

    composite = float(np.clip(spoof_contrib + wall_contrib + drain_contrib + obi_contrib, 0.0, 1.0))

    return OrderBookAnalysisResult(
        spoof_score=spoof,
        bid_wall=wall,
        ask_drain_rate=drain,
        obi=obi,
        composite_score=composite,
        triggered=triggered,
        ask_drain_3snap=drain_3snap,
        obi_consecutive_bullish=obi_consec,
    )
