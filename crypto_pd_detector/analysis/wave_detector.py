"""
wave_detector.py – Sprint 4
Secondary wave detector after a pump event.

Detects Elliott-style post-pump waves using local extrema, classifies
each wave leg, and estimates the next bounce target.

Dataclasses
-----------
WaveLeg         – single price leg (up or down)
WaveSequence    – ordered list of legs with overall classification
WaveDetector    – stateless analyzer, call detect()
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional
import statistics


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class WaveLeg:
    """A single price leg between two local extrema."""
    index_start: int
    index_end: int
    price_start: float
    price_end: float
    volume_avg: float
    direction: str          # "UP" | "DOWN"
    pct_move: float         # signed percentage

    @property
    def is_up(self) -> bool:
        return self.direction == "UP"

    @property
    def amplitude(self) -> float:
        return abs(self.pct_move)


@dataclass
class WaveSequence:
    """
    Classified sequence of post-pump wave legs.

    Patterns:
    ---------
    ABC_CORRECTION   – classic 3-leg A-down B-up C-down
    WAVE_5_EXTENSION – 5-leg impulsive continuation
    CHOPPY           – no clear structure
    INCOMPLETE       – not enough legs yet
    """
    legs: List[WaveLeg] = field(default_factory=list)
    pattern: str = "INCOMPLETE"          # ABC_CORRECTION | WAVE_5_EXTENSION | CHOPPY | INCOMPLETE
    current_leg_index: int = 0           # which leg we are in (0-based)
    next_bounce_target: Optional[float] = None   # estimated price for next bounce
    next_bounce_probability: float = 0.0
    confidence: float = 0.0              # 0-1
    description: str = ""

    @property
    def n_legs(self) -> int:
        return len(self.legs)

    @property
    def has_pattern(self) -> bool:
        return self.pattern not in ("INCOMPLETE", "CHOPPY")


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class WaveDetector:
    """
    Stateless post-pump wave detector.

    Usage
    -----
    result = WaveDetector.detect(
        closes=closes,        # list[float], most-recent last
        highs=highs,
        lows=lows,
        volumes=volumes,
        current_price=price,
        pump_high=pump_high,
        pump_low=pump_low,
    )
    """

    # Minimum % move to count a swing as a leg
    MIN_LEG_PCT: float = 0.8

    # Smoothing window for extrema detection
    SMOOTHING: int = 3

    # Minimum number of candles needed
    MIN_CANDLES: int = 10

    @classmethod
    def detect(
        cls,
        closes: List[float],
        highs: List[float],
        lows: List[float],
        volumes: List[float],
        current_price: float,
        pump_high: Optional[float] = None,
        pump_low: Optional[float] = None,
    ) -> WaveSequence:
        """
        Detect secondary wave structure in post-pump price action.

        Parameters
        ----------
        closes, highs, lows, volumes : price/volume arrays (same length), newest last
        current_price : latest traded price
        pump_high     : peak of the pump (swing_high used for Fibonacci anchor)
        pump_low      : ignition low of the pump

        Returns
        -------
        WaveSequence with legs, pattern, and next bounce estimate
        """
        n = len(closes)
        if n < cls.MIN_CANDLES or not closes:
            return WaveSequence(pattern="INCOMPLETE", description="Insufficient data")

        # Ensure consistent lengths
        highs = highs[:n]
        lows = lows[:n]
        volumes = volumes[:n]

        legs = cls._build_legs(closes, highs, lows, volumes)
        if not legs:
            return WaveSequence(pattern="INCOMPLETE", description="No swing legs detected")

        pattern, confidence = cls._classify_pattern(legs)
        current_leg = len(legs) - 1
        next_target, next_prob = cls._estimate_next_bounce(
            legs, current_price, pump_high, pump_low, pattern
        )
        description = cls._build_description(legs, pattern, next_target, next_prob)

        return WaveSequence(
            legs=legs,
            pattern=pattern,
            current_leg_index=current_leg,
            next_bounce_target=next_target,
            next_bounce_probability=next_prob,
            confidence=confidence,
            description=description,
        )

    @classmethod
    def detect_estimated(
        cls,
        current_price: float,
        pump_high: float,
        pump_low: float,
        price_from_peak_pct: float,   # how far % below pump_high we are now
    ) -> WaveSequence:
        """
        Lightweight estimation when full klines are unavailable.
        Uses only price_from_peak_pct to infer wave position.
        """
        if pump_high <= 0 or pump_low <= 0:
            return WaveSequence(pattern="INCOMPLETE", description="No pump reference prices")

        pump_move = pump_high - pump_low
        retrace = price_from_peak_pct / 100.0  # fraction below peak

        # Classify by retracement depth
        if retrace < 0.10:
            pattern = "INCOMPLETE"
            confidence = 0.2
            desc = f"Still near peak ({price_from_peak_pct:.1f}% below high) – too early"
            next_target = pump_high - 0.382 * pump_move
            next_prob = 0.50
        elif retrace < 0.30:
            pattern = "ABC_CORRECTION"
            confidence = 0.45
            desc = f"Shallow retracement ({price_from_peak_pct:.1f}%) – possible Wave A"
            next_target = current_price + 0.236 * pump_move  # B bounce
            next_prob = 0.55
        elif retrace < 0.55:
            pattern = "ABC_CORRECTION"
            confidence = 0.60
            desc = f"Mid retracement ({price_from_peak_pct:.1f}%) – likely Wave A complete, B bounce expected"
            next_target = current_price + 0.382 * pump_move
            next_prob = 0.65
        elif retrace < 0.75:
            pattern = "ABC_CORRECTION"
            confidence = 0.70
            desc = f"Deep retracement ({price_from_peak_pct:.1f}%) – Wave C or support zone"
            next_target = pump_low + 0.236 * pump_move
            next_prob = 0.55
        else:
            pattern = "CHOPPY"
            confidence = 0.30
            desc = f"Full retracement ({price_from_peak_pct:.1f}%) – pump fully reversed"
            next_target = None
            next_prob = 0.20

        legs: List[WaveLeg] = []
        return WaveSequence(
            legs=legs,
            pattern=pattern,
            current_leg_index=0,
            next_bounce_target=next_target,
            next_bounce_probability=next_prob,
            confidence=confidence,
            description=desc,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @classmethod
    def _smooth(cls, data: List[float], window: int) -> List[float]:
        """Simple moving average smoothing."""
        if window <= 1 or len(data) < window:
            return list(data)
        result = []
        for i in range(len(data)):
            start = max(0, i - window + 1)
            result.append(sum(data[start:i+1]) / (i - start + 1))
        return result

    @classmethod
    def _find_extrema(cls, data: List[float]) -> List[tuple]:
        """
        Return list of (index, price, kind) where kind is 'H' (high) or 'L' (low).
        Uses a simple alternating extrema scan.
        """
        n = len(data)
        if n < 3:
            return []

        extrema = []
        looking_for = None  # 'H' or 'L'

        for i in range(1, n - 1):
            is_local_high = data[i] >= data[i-1] and data[i] >= data[i+1]
            is_local_low  = data[i] <= data[i-1] and data[i] <= data[i+1]

            if is_local_high and is_local_low:
                continue  # flat, skip

            if is_local_high:
                if looking_for in (None, 'H'):
                    extrema.append((i, data[i], 'H'))
                    looking_for = 'L'
                elif extrema and extrema[-1][2] == 'H' and data[i] > extrema[-1][1]:
                    extrema[-1] = (i, data[i], 'H')  # replace with higher high

            if is_local_low:
                if looking_for in (None, 'L'):
                    extrema.append((i, data[i], 'L'))
                    looking_for = 'H'
                elif extrema and extrema[-1][2] == 'L' and data[i] < extrema[-1][1]:
                    extrema[-1] = (i, data[i], 'L')  # replace with lower low

        return extrema

    @classmethod
    def _build_legs(
        cls,
        closes: List[float],
        highs: List[float],
        lows: List[float],
        volumes: List[float],
    ) -> List[WaveLeg]:
        """Convert extrema into WaveLeg list, filtering small moves."""
        smoothed = cls._smooth(closes, cls.SMOOTHING)
        extrema = cls._find_extrema(smoothed)

        if len(extrema) < 2:
            return []

        legs: List[WaveLeg] = []
        for k in range(len(extrema) - 1):
            i_start, p_start, _ = extrema[k]
            i_end,   p_end,   _ = extrema[k + 1]

            if p_start <= 0:
                continue

            pct = (p_end - p_start) / p_start * 100.0
            if abs(pct) < cls.MIN_LEG_PCT:
                continue

            vol_slice = volumes[i_start:i_end + 1]
            vol_avg = statistics.mean(vol_slice) if vol_slice else 0.0

            legs.append(WaveLeg(
                index_start=i_start,
                index_end=i_end,
                price_start=closes[i_start] if i_start < len(closes) else p_start,
                price_end=closes[i_end] if i_end < len(closes) else p_end,
                volume_avg=vol_avg,
                direction="UP" if pct > 0 else "DOWN",
                pct_move=pct,
            ))

        return legs

    @classmethod
    def _classify_pattern(cls, legs: List[WaveLeg]) -> tuple:
        """
        Returns (pattern_name, confidence).

        ABC_CORRECTION   : DOWN-UP-DOWN with A > C amplitude, B < 61.8% of A
        WAVE_5_EXTENSION : 5 alternating legs starting DOWN, odd legs smaller
        CHOPPY           : otherwise
        INCOMPLETE       : < 2 legs
        """
        n = len(legs)

        if n < 2:
            return ("INCOMPLETE", 0.0)

        if n >= 3:
            a, b, c = legs[0], legs[1], legs[2]
            is_abc = (
                a.direction == "DOWN"
                and b.direction == "UP"
                and c.direction == "DOWN"
                and b.amplitude < a.amplitude * 0.65      # B retraces < 65% of A
                and c.amplitude >= a.amplitude * 0.50     # C at least 50% of A
            )
            if is_abc:
                conf = 0.55 + min(0.30, (a.amplitude + c.amplitude) / 20.0)
                return ("ABC_CORRECTION", round(conf, 2))

        if n >= 5:
            # 5-wave: alternating directions, waves 1,3,5 down; 2,4 up
            dirs = [leg.direction for leg in legs[:5]]
            expected = ["DOWN", "UP", "DOWN", "UP", "DOWN"]
            if dirs == expected:
                # Impulse waves (1,3,5) should be larger than corrections (2,4)
                amps = [legs[i].amplitude for i in range(5)]
                if amps[0] > amps[1] and amps[2] > amps[3]:
                    return ("WAVE_5_EXTENSION", 0.65)

        if n >= 2:
            # Check for simple alternation
            alternating = all(
                legs[i].direction != legs[i+1].direction
                for i in range(min(n-1, 4))
            )
            if alternating:
                return ("CHOPPY", 0.35)

        return ("CHOPPY", 0.20)

    @classmethod
    def _estimate_next_bounce(
        cls,
        legs: List[WaveLeg],
        current_price: float,
        pump_high: Optional[float],
        pump_low: Optional[float],
        pattern: str,
    ) -> tuple:
        """Returns (next_target_price, probability)."""
        if not legs:
            return (None, 0.0)

        last_leg = legs[-1]
        pump_move = (pump_high - pump_low) if (pump_high and pump_low and pump_high > pump_low) else 0.0

        if pattern == "ABC_CORRECTION":
            if len(legs) >= 3:
                # C wave complete → expect bounce from C low
                c_leg = legs[2]
                if c_leg.direction == "DOWN":
                    # Bounce target: 38.2% retracement of C leg
                    c_move = abs(c_leg.price_end - c_leg.price_start)
                    target = current_price + 0.382 * c_move
                    prob = 0.62
                    if pump_move > 0:
                        # Adjust if near a Fibonacci level of the full pump
                        fib_50 = pump_high - 0.500 * pump_move if pump_high else 0
                        if abs(current_price - fib_50) / max(current_price, 1) < 0.01:
                            prob = 0.72  # at 50% fib of pump → stronger bounce
                    return (target, prob)
            else:
                # A wave only → expect B bounce
                a_leg = legs[0]
                target = current_price + 0.382 * abs(a_leg.price_end - a_leg.price_start)
                return (target, 0.50)

        elif pattern == "WAVE_5_EXTENSION":
            if len(legs) >= 5:
                # After 5 waves down → reversal bounce
                total_down = sum(abs(legs[i].pct_move) for i in [0, 2, 4])
                bounce_pct = total_down * 0.382
                target = current_price * (1 + bounce_pct / 100.0)
                return (target, 0.58)
            else:
                # Mid 5-wave → next corrective up
                target = current_price + 0.236 * pump_move if pump_move > 0 else None
                return (target, 0.45)

        else:  # CHOPPY or INCOMPLETE
            if pump_move > 0 and pump_low:
                # Default: bounce toward 23.6% of pump from current
                target = current_price + 0.236 * pump_move
                return (target, 0.38)
            if last_leg.direction == "DOWN":
                target = current_price * 1.015  # 1.5% bounce
                return (target, 0.35)
            return (None, 0.0)

    @staticmethod
    def _build_description(
        legs: List[WaveLeg],
        pattern: str,
        next_target: Optional[float],
        next_prob: float,
    ) -> str:
        n = len(legs)
        leg_summary = " → ".join(
            f"{'↑' if l.is_up else '↓'}{abs(l.pct_move):.1f}%" for l in legs
        )

        pattern_labels = {
            "ABC_CORRECTION":   "Corrección ABC",
            "WAVE_5_EXTENSION": "Extensión 5 ondas",
            "CHOPPY":           "Movimiento irregular",
            "INCOMPLETE":       "Datos insuficientes",
        }
        label = pattern_labels.get(pattern, pattern)

        parts = [f"{label} ({n} tramos): {leg_summary}"]
        if next_target is not None:
            parts.append(f"Próximo rebote: ${next_target:.4f} (prob={next_prob:.0%})")
        return " | ".join(parts)


# ---------------------------------------------------------------------------
# Convenience function (mirrors pre_pump_predictor / post_pump_analyzer API)
# ---------------------------------------------------------------------------

def compute_wave_sequence(
    closes: List[float],
    highs: List[float],
    lows: List[float],
    volumes: List[float],
    current_price: float,
    pump_high: Optional[float] = None,
    pump_low: Optional[float] = None,
) -> WaveSequence:
    """
    Top-level helper matching the pattern used by PhaseDetector.

    Returns a WaveSequence with detected legs, pattern classification,
    and next bounce target.
    """
    return WaveDetector.detect(
        closes=closes,
        highs=highs,
        lows=lows,
        volumes=volumes,
        current_price=current_price,
        pump_high=pump_high,
        pump_low=pump_low,
    )
