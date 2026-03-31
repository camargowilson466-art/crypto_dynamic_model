"""
post_pump_analyzer.py — Análisis estructural POST-PUMP.

Detecta los patrones que aparecen DESPUÉS de que un pump termina:
  - Wyckoff Distribution (UTAD → SOW → LPSY → distribución confirmada)
  - Fibonacci Retracements (niveles clave de soporte/rebote)
  - VPVR simplificado (POC, VAH, VAL desde las velas disponibles)
  - Echo bounce probability (probabilidad y targets de rebote)

Funciona en dos modos:
  1. Completo: con klines de SymbolStore (máxima precisión)
  2. Estimado: solo con price_from_peak_pct + price_from_ignition_pct
     (para integración rápida cuando no hay klines disponibles)

Integración:
    from crypto_pd_detector.analysis.post_pump_analyzer import PostPumpAnalyzer
    analyzer = PostPumpAnalyzer()
    result = analyzer.analyze(symbol, klines_1m, current_price, phase_result)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional, Sequence, TYPE_CHECKING

if TYPE_CHECKING:
    from crypto_pd_detector.data.fetcher import Kline
    from crypto_pd_detector.analysis.phase_detector import PhaseResult


# ── Parámetros ────────────────────────────────────────────────────────────────
WYCKOFF_LOOKBACK        = 60    # velas para detectar UTAD/SOW/LPSY
VPVR_BINS               = 30    # bins de precio para el perfil de volumen
VPVR_VALUE_AREA_PCT     = 0.70  # 70% del volumen = área de valor
FIB_RATIOS              = [0.236, 0.382, 0.500, 0.618, 0.786]
ECHO1_FIBO_LOW          = 0.382  # primer rebote: entre 38.2% y 61.8% del retroceso
ECHO1_FIBO_HIGH         = 0.618
ECHO2_FIBO_LOW          = 0.236  # segundo rebote: entre 23.6% y 38.2%
ECHO2_FIBO_HIGH         = 0.382
UTAD_MARGIN_PCT         = 0.005  # UTAD: superación del high < 0.5% (falso breakout)
SOW_VOL_MULT            = 1.5    # SOW: volumen debe ser > 1.5x media
LPSY_VOL_MAX_MULT       = 0.8    # LPSY: volumen < 80% del SOW (debilidad)


@dataclass
class FibLevels:
    swing_low:  float
    swing_high: float
    levels: dict[float, float]      # {ratio → precio}
    current_price: float

    @property
    def nearest_support(self) -> tuple[float, float]:
        """Retorna (ratio, precio) del nivel Fibonacci más cercano por debajo."""
        below = {
            r: p for r, p in self.levels.items()
            if p < self.current_price
        }
        if not below:
            return (FIB_RATIOS[-1], self.levels.get(FIB_RATIOS[-1], 0.0))
        ratio = max(below, key=lambda r: below[r])
        return (ratio, below[ratio])

    @property
    def nearest_resistance(self) -> tuple[float, float]:
        """Retorna (ratio, precio) del nivel Fibonacci más cercano por encima."""
        above = {
            r: p for r, p in self.levels.items()
            if p > self.current_price
        }
        if not above:
            return (FIB_RATIOS[0], self.levels.get(FIB_RATIOS[0], 0.0))
        ratio = min(above, key=lambda r: above[r])
        return (ratio, above[ratio])


@dataclass
class WyckoffDistributionPhase:
    detected:   str   = "NONE"     # NONE | DISTRIBUTION | UTAD | SOW | LPSY
    confidence: float = 0.0
    reason:     str   = ""
    short_entry_quality: str = "NONE"   # NONE | GOOD | EXCELLENT


@dataclass
class VPVRProfile:
    poc:       float = 0.0   # Point of Control (precio con más volumen transaccionado)
    vah:       float = 0.0   # Value Area High  (límite superior del 70% del volumen)
    val:       float = 0.0   # Value Area Low   (límite inferior del 70% del volumen)
    available: bool  = False  # False si no había klines suficientes


@dataclass
class EchoBounce:
    probability:  float = 0.0   # 0-1
    target_echo1: float = 0.0   # target primer rebote (±0% si no calculable)
    target_echo2: float = 0.0   # target segundo rebote
    retracement_from_peak_pct: float = 0.0  # % caída desde el pico
    label: str = "NONE"         # NONE | PROBABLE | CONFIRMADO


@dataclass
class PostPumpResult:
    """Resultado completo del análisis post-pump para un símbolo."""
    symbol:   str
    has_data: bool = False   # False = no hay señales post-pump relevantes

    wyckoff:     WyckoffDistributionPhase = field(default_factory=WyckoffDistributionPhase)
    fibonacci:   Optional[FibLevels]      = None
    vpvr:        VPVRProfile              = field(default_factory=VPVRProfile)
    echo:        EchoBounce               = field(default_factory=EchoBounce)

    pump_move_pct:    float = 0.0   # % de la subida total desde acumulación hasta pico
    current_phase_str: str = "UNKNOWN"
    timestamp:        float = field(default_factory=time.time)


class PostPumpAnalyzer:
    """
    Analiza la estructura post-pump de un símbolo.

    Uso con klines:
        result = PostPumpAnalyzer().analyze(symbol, klines_1m, current_price, phase_result)

    Uso estimado (sin klines, solo con datos de phase_result):
        result = PostPumpAnalyzer().analyze_estimated(symbol, current_price, phase_result)
    """

    # ── Análisis completo con klines ─────────────────────────────────────────

    def analyze(
        self,
        symbol:        str,
        klines:        "Sequence[Kline]",
        current_price: float,
        phase_result:  "Optional[PhaseResult]" = None,
    ) -> PostPumpResult:
        """
        Análisis completo. Requiere al menos 20 klines.
        """
        result = PostPumpResult(symbol=symbol)

        if not klines or len(klines) < 20:
            return result

        closes  = [k.close  for k in klines]
        highs   = [k.high   for k in klines]
        lows    = [k.low    for k in klines]
        volumes = [k.volume for k in klines]

        # Identificar swing high (pico) y swing low reciente
        lookback = min(WYCKOFF_LOOKBACK, len(klines))
        recent_highs = highs[-lookback:]
        recent_lows  = lows[-lookback:]
        recent_vols  = volumes[-lookback:]
        recent_closes = closes[-lookback:]

        swing_high = max(recent_highs)
        swing_low  = min(recent_lows[:lookback//2])  # low antes del pico

        if swing_high <= swing_low or swing_high <= 0:
            return result

        pump_move_pct = (swing_high - swing_low) / swing_low * 100
        result.pump_move_pct = round(pump_move_pct, 2)

        # Solo analizar si hay un pump significativo (> 5%)
        if pump_move_pct < 5.0:
            return result

        result.has_data = True

        # ── Wyckoff Distribution ───────────────────────────────────────────
        result.wyckoff = self._detect_wyckoff(
            recent_closes, recent_highs, recent_lows, recent_vols, swing_high
        )

        # ── Fibonacci Retracements ────────────────────────────────────────
        result.fibonacci = self._compute_fibonacci(swing_low, swing_high, current_price)

        # ── VPVR ──────────────────────────────────────────────────────────
        result.vpvr = self._compute_vpvr(recent_closes, recent_highs, recent_lows, recent_vols)

        # ── Echo Bounce ───────────────────────────────────────────────────
        retracement_pct = (swing_high - current_price) / swing_high * 100
        result.echo = self._compute_echo(
            current_price   = current_price,
            swing_low       = swing_low,
            swing_high      = swing_high,
            retracement_pct = retracement_pct,
            wyckoff         = result.wyckoff,
            vpvr            = result.vpvr,
        )

        # ── Fase actual como string ───────────────────────────────────────
        if phase_result is not None:
            result.current_phase_str = phase_result.phase.name

        return result

    # ── Análisis estimado (solo con datos de PhaseResult) ────────────────────

    def analyze_estimated(
        self,
        symbol:                  str,
        current_price:           float,
        price_from_ignition_pct: float,
        price_from_peak_pct:     float,
        phase_name:              str = "UNKNOWN",
    ) -> PostPumpResult:
        """
        Análisis estimado cuando no hay klines disponibles.
        Usa los % de PhaseResult para estimar niveles Fibonacci.
        """
        result = PostPumpResult(symbol=symbol)
        result.current_phase_str = phase_name

        if phase_name not in ("DISTRIBUTION", "DUMP", "PUMP") or current_price <= 0:
            return result

        # Estimar swing_high y swing_low desde los porcentajes conocidos
        # price_from_peak_pct es negativo (caída desde el pico)
        # price_from_ignition_pct es el pump total desde ignición
        peak_drop = abs(price_from_peak_pct) / 100.0
        pump_total = max(price_from_ignition_pct, 5.0) / 100.0

        if peak_drop < 0.001:  # precio cerca del pico, aún no hay post-pump
            swing_high = current_price
        else:
            swing_high = current_price / (1 - peak_drop)

        swing_low = swing_high / (1 + pump_total)

        if swing_high <= swing_low:
            return result

        result.has_data = True
        result.pump_move_pct = round(pump_total * 100, 2)

        # Fibonacci estimado
        result.fibonacci = self._compute_fibonacci(swing_low, swing_high, current_price)

        # Echo estimado (sin Wyckoff ni VPVR — pesos reducidos)
        retracement_pct = peak_drop * 100
        result.echo = self._compute_echo(
            current_price   = current_price,
            swing_low       = swing_low,
            swing_high      = swing_high,
            retracement_pct = retracement_pct,
        )

        return result

    # ── Algoritmos internos ───────────────────────────────────────────────────

    @staticmethod
    def _detect_wyckoff(
        closes: list[float],
        highs:  list[float],
        lows:   list[float],
        vols:   list[float],
        swing_high: float,
    ) -> WyckoffDistributionPhase:
        """
        Detecta en qué etapa de la distribución Wyckoff se encuentra el activo.

        UTAD:  Precio supera ligeramente el swing_high con poco cuerpo luego revierte
        SOW:   Vela bajista fuerte con volumen alto (primer signo de debilidad)
        LPSY:  Rally débil después del SOW (bajo volumen, cierre < máximo previo)
        DISTRIBUTION: Estructura lateral en la parte alta con volumen decreciente
        """
        if len(closes) < 5:
            return WyckoffDistributionPhase()

        avg_vol = sum(vols) / max(len(vols), 1)
        n       = len(closes)

        # ── UTAD: falso breakout del swing_high ──────────────────────────────
        # El precio supera el pico por < UTAD_MARGIN_PCT% y luego cierra por debajo
        for i in range(max(0, n - 10), n):
            if highs[i] > swing_high and highs[i] < swing_high * (1 + UTAD_MARGIN_PCT * 2):
                if closes[i] < swing_high:
                    vol_ok = vols[i] < avg_vol * 1.5  # volumen no explosivo = trampa
                    confidence = 0.70 if vol_ok else 0.55
                    return WyckoffDistributionPhase(
                        detected="UTAD",
                        confidence=confidence,
                        reason=f"Falso breakout {swing_high:.4f} → cierre {closes[i]:.4f}",
                        short_entry_quality="EXCELLENT" if vol_ok else "GOOD",
                    )

        # ── SOW: primer signo de debilidad ────────────────────────────────────
        # Vela bajista con cuerpo > 1% y volumen > 1.5x media
        for i in range(max(0, n - 15), n):
            if closes[i] < highs[i] * 0.99:  # cuerpo bajista > 1%
                body_pct = (highs[i] - closes[i]) / highs[i]
                if body_pct > 0.01 and vols[i] > avg_vol * SOW_VOL_MULT:
                    # Verificar que fue cerca del swing_high
                    if highs[i] > swing_high * 0.95:
                        return WyckoffDistributionPhase(
                            detected="SOW",
                            confidence=0.65,
                            reason=f"Vela bajista {body_pct*100:.1f}% vol {vols[i]/avg_vol:.1f}x",
                            short_entry_quality="GOOD",
                        )

        # ── LPSY: último punto de suministro ─────────────────────────────────
        # Rally débil después de una caída, volumen bajo, cierre por debajo del pico
        if n >= 6:
            last_close = closes[-1]
            prev_high  = max(highs[-6:-1])
            last_vol   = vols[-1]
            sow_vol    = max(vols[-10:]) if n >= 10 else avg_vol

            if (last_close < swing_high * 0.98 and  # no recuperó el pico
                    last_close > closes[-4] and      # hay rally (sube vs 4 velas atrás)
                    last_vol < sow_vol * LPSY_VOL_MAX_MULT):  # volumen débil
                return WyckoffDistributionPhase(
                    detected="LPSY",
                    confidence=0.60,
                    reason=f"Rally débil vol {last_vol/avg_vol:.1f}x < pico {sow_vol/avg_vol:.1f}x",
                    short_entry_quality="GOOD",
                )

        # ── DISTRIBUTION: zona lateral en máximos con volumen decreciente ─────
        recent_range = max(highs[-10:]) - min(lows[-10:]) if n >= 10 else 0
        range_pct = recent_range / swing_high if swing_high > 0 else 1.0
        vol_trend = vols[-1] / avg_vol if avg_vol > 0 else 1.0
        if range_pct < 0.03 and vol_trend < 0.8 and closes[-1] > swing_high * 0.92:
            return WyckoffDistributionPhase(
                detected="DISTRIBUTION",
                confidence=0.50,
                reason=f"Rango {range_pct*100:.1f}% vol decreciente {vol_trend:.1f}x",
                short_entry_quality="NONE",
            )

        return WyckoffDistributionPhase()

    @staticmethod
    def _compute_fibonacci(
        swing_low:     float,
        swing_high:    float,
        current_price: float,
    ) -> FibLevels:
        """Calcula niveles Fibonacci de retroceso desde swing_low hasta swing_high."""
        move = swing_high - swing_low
        levels = {
            r: round(swing_high - r * move, 8)
            for r in FIB_RATIOS
        }
        return FibLevels(
            swing_low     = round(swing_low, 8),
            swing_high    = round(swing_high, 8),
            levels        = levels,
            current_price = current_price,
        )

    @staticmethod
    def _compute_vpvr(
        closes: list[float],
        highs:  list[float],
        lows:   list[float],
        vols:   list[float],
    ) -> VPVRProfile:
        """
        Calcula el perfil de volumen visible (VPVR simplificado).
        Binea el rango de precios y asigna el volumen de cada vela al bin correspondiente.
        """
        if not closes or not vols:
            return VPVRProfile()

        price_min = min(lows)
        price_max = max(highs)
        if price_max <= price_min:
            return VPVRProfile()

        bin_size = (price_max - price_min) / VPVR_BINS
        bins: list[float] = [0.0] * VPVR_BINS

        for i in range(len(closes)):
            # El volumen de la vela se asigna al bin del precio de cierre
            close_i = closes[i]
            idx = int((close_i - price_min) / bin_size)
            idx = max(0, min(VPVR_BINS - 1, idx))
            bins[idx] += vols[i]

        # POC = bin con mayor volumen
        poc_idx  = bins.index(max(bins))
        poc_price = price_min + (poc_idx + 0.5) * bin_size

        # VAH / VAL: área que contiene el VPVR_VALUE_AREA_PCT del volumen
        total_vol     = sum(bins)
        target_vol    = total_vol * VPVR_VALUE_AREA_PCT
        accumulated   = 0.0
        val_idx = poc_idx
        vah_idx = poc_idx

        # Expandir desde POC hacia arriba y abajo hasta capturar el 70%
        lo, hi = poc_idx, poc_idx
        accumulated = bins[poc_idx]
        while accumulated < target_vol:
            lo_candidate = bins[lo - 1] if lo > 0 else 0
            hi_candidate = bins[hi + 1] if hi < VPVR_BINS - 1 else 0
            if lo_candidate >= hi_candidate and lo > 0:
                lo -= 1
                accumulated += lo_candidate
            elif hi < VPVR_BINS - 1:
                hi += 1
                accumulated += hi_candidate
            else:
                break
        val_idx, vah_idx = lo, hi

        val_price = price_min + val_idx * bin_size
        vah_price = price_min + (vah_idx + 1) * bin_size

        return VPVRProfile(
            poc       = round(poc_price, 8),
            vah       = round(vah_price, 8),
            val       = round(val_price, 8),
            available = True,
        )

    @staticmethod
    def _compute_echo(
        current_price:   float,
        swing_low:       float,
        swing_high:      float,
        retracement_pct: float,
        wyckoff:         Optional[WyckoffDistributionPhase] = None,
        vpvr:            Optional[VPVRProfile] = None,
    ) -> EchoBounce:
        """
        Calcula la probabilidad y targets del primer y segundo rebote post-pump.

        Lógica:
        - Rebote 1 (echo1): 38.2%-61.8% del retroceso desde el pico (Fibonacci extension)
        - Rebote 2 (echo2): 23.6%-38.2% del retroceso (onda más débil)
        - Probabilidad se pondera según: profundidad del retroceso, Wyckoff, VPVR
        """
        echo = EchoBounce()
        echo.retracement_from_peak_pct = round(retracement_pct, 2)

        if swing_high <= swing_low or current_price <= 0:
            return echo

        pump_move = swing_high - swing_low

        # Targets de rebote — desde el punto actual hacia arriba
        echo.target_echo1 = round(current_price + ECHO1_FIBO_LOW * pump_move, 8)
        echo.target_echo2 = round(current_price + ECHO2_FIBO_LOW * pump_move, 8)

        # Probabilidad base según profundidad del retroceso
        # Sweet spot: retroceso entre 38.2% y 61.8% del pump → mayor rebote probable
        if 30 <= retracement_pct <= 65:
            prob = 0.60
        elif 65 < retracement_pct <= 80:
            prob = 0.45
        elif 80 < retracement_pct:
            prob = 0.30  # demasiado retroceso — posible cambio de tendencia
        elif 15 <= retracement_pct < 30:
            prob = 0.40  # muy poco retroceso — aún distribuye
        else:
            prob = 0.20

        # Bonus por Wyckoff: LPSY es el mejor punto de entrada a rebote
        if wyckoff and wyckoff.detected == "LPSY":
            prob = min(1.0, prob + 0.20)
        elif wyckoff and wyckoff.detected in ("SOW", "UTAD"):
            prob = max(0.0, prob - 0.10)  # aún en distribución, rebote prematuro

        # Bonus por VPVR: si el POC está entre current_price y echo1_target = rebote hacia POC
        if vpvr and vpvr.available:
            if current_price <= vpvr.poc <= echo.target_echo1:
                prob = min(1.0, prob + 0.10)
                echo.target_echo1 = vpvr.poc  # ajustar target al POC

        echo.probability = round(prob, 3)
        echo.label = (
            "CONFIRMADO" if prob >= 0.60 else
            "PROBABLE"   if prob >= 0.40 else
            "NONE"
        )
        return echo
