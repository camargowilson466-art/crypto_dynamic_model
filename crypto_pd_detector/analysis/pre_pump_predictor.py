"""
pre_pump_predictor.py — Motor de predicción pre-pump (T-15min a T=0).

Agrega 5 señales independientes en un score compuesto (0-100) que indica
la probabilidad de un pump en los próximos 5-15 minutos.

Las señales operan sobre datos ya disponibles en el SymbolStore:
  - CVD divergence        → tick_processor (tiempo real)
  - Ask-side drain        → tick_processor (tiempo real)
  - OI accumulation       → store.oi_history (REST cada 60s)
  - Liquidation fuel      → estimado desde OI + funding rate
  - Micro-cluster         → trades deque (tick-level)

Umbrales:
  pre_pump_score >= 65 → ALERTA: pump probable en 5-15 min
  pre_pump_score >= 50 → WATCH:  señales tempranas, monitorear
  pre_pump_score <  50 → NORMAL: sin señales pre-pump

Uso (desde Bot 2 — main.py):
    predictor = PrePumpPredictor()
    result    = predictor.analyze(symbol, store)
    if result.score >= 65:
        # disparar alerta pre-pump
        ...

Uso (desde Bot 1 — momentum_scanner.py, ligero, sin TickProcessor):
    result = PrePumpPredictor.analyze_rest_only(
        symbol, oi_change_pct, funding_rate, buy_ratio, vol_spike_ratio
    )
"""
from __future__ import annotations

import time
import logging
from dataclasses import dataclass, field
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from crypto_pd_detector.data.fetcher import SymbolStore

logger = logging.getLogger(__name__)


# ── Pesos de cada señal en el score compuesto ─────────────────────────────────
W_CVD_DIVERGENCE   = 0.30   # acumulación silenciosa (más confiable)
W_ASK_DRAIN        = 0.25   # libro de ventas vaciándose
W_OI_ACCUMULATION  = 0.20   # nuevas posiciones largas entrando
W_LIQ_FUEL         = 0.15   # liquidaciones en cadena disponibles como combustible
W_MICRO_CLUSTER    = 0.10   # compras institucionales en partes

# Umbrales de activación
SCORE_ALERT   = 65   # pump probable en 5-15 min
SCORE_WATCH   = 50   # señales tempranas — monitorear

# Parámetros de cada señal
OI_GROWTH_ALERT_PCT    = 5.0    # OI crece > 5% en 15 min con precio plano
OI_PRICE_FLAT_PCT      = 0.005  # precio se mueve < 0.5% para considerar "plano"
LIQ_FUNDING_NEUTRAL    = 0.0003 # funding neutro o negativo indica shorts acumulados
LIQ_OI_GROWTH_MIN      = 3.0   # OI mínimo de crecimiento para calcular combustible
MICRO_CLUSTER_WINDOW_S = 120    # ventana 2 min para detectar trades grandes
MICRO_CLUSTER_PERCENTILE = 0.95 # trades > P95 por tamaño = "grandes"
MICRO_CLUSTER_MIN_COUNT  = 3    # mínimo de trades grandes en la ventana


@dataclass
class SignalDetail:
    """Detalle de una señal individual."""
    name:    str
    active:  bool
    score:   float   # contribución parcial al score final (0-100)
    reason:  str = ""


@dataclass
class PrePumpResult:
    """
    Resultado del análisis pre-pump para un símbolo.
    """
    symbol:  str
    score:   float   # 0-100
    label:   str     # "PRE-PUMP" | "WATCH" | "NORMAL"

    # Detalle por señal
    cvd_signal:     SignalDetail = field(default_factory=lambda: SignalDetail("CVD", False, 0.0))
    ask_signal:     SignalDetail = field(default_factory=lambda: SignalDetail("ASK_DRAIN", False, 0.0))
    oi_signal:      SignalDetail = field(default_factory=lambda: SignalDetail("OI_ACCUM", False, 0.0))
    liq_signal:     SignalDetail = field(default_factory=lambda: SignalDetail("LIQ_FUEL", False, 0.0))
    cluster_signal: SignalDetail = field(default_factory=lambda: SignalDetail("MICRO_CLUSTER", False, 0.0))

    n_signals_active: int   = 0
    timestamp:        float = field(default_factory=time.time)

    # Campos auxiliares para el display
    cvd_divergence_strength: float = 0.0
    ask_drain_pct:           float = 0.0
    oi_change_pct:           float = 0.0


class PrePumpPredictor:
    """
    Calcula el score pre-pump para un símbolo usando datos del SymbolStore.

    Dos modos de uso:
    1. analyze(symbol, store)      → usa TickProcessor (datos tick reales)
    2. analyze_rest_only(...)      → usa solo métricas REST (para Bot 1)
    """

    # ── Modo completo (Bot 2 — con TickProcessor) ─────────────────────────────

    def analyze(self, symbol: str, store: "SymbolStore") -> PrePumpResult:
        """
        Análisis completo usando datos tick del SymbolStore.
        Requiere que store.tick_processor esté inicializado (Sprint 1).
        """
        result = PrePumpResult(symbol=symbol, score=0.0, label="NORMAL")

        # ── Señal 1: CVD Divergence ───────────────────────────────────────────
        if store.tick_processor is not None:
            try:
                tick_m = store.tick_processor.get_metrics()
                result.cvd_signal = self._score_cvd(tick_m)
                result.ask_signal = self._score_ask_drain(tick_m)
                result.cvd_divergence_strength = tick_m.cvd_divergence_strength
                result.ask_drain_pct = tick_m.ask_drain_pct
            except Exception as exc:
                logger.debug("PrePumpPredictor: tick_processor error %s — %s", symbol, exc)

        # ── Señal 3: OI Accumulation ──────────────────────────────────────────
        oi_change = _compute_oi_change(store)
        result.oi_signal   = self._score_oi_accumulation(oi_change, store)
        result.oi_change_pct = oi_change

        # ── Señal 4: Liquidation Fuel ─────────────────────────────────────────
        result.liq_signal  = self._score_liq_fuel(store)

        # ── Señal 5: Micro-cluster ────────────────────────────────────────────
        result.cluster_signal = self._score_micro_cluster(store)

        # ── Score compuesto ───────────────────────────────────────────────────
        result.score = (
            result.cvd_signal.score     * W_CVD_DIVERGENCE  +
            result.ask_signal.score     * W_ASK_DRAIN       +
            result.oi_signal.score      * W_OI_ACCUMULATION +
            result.liq_signal.score     * W_LIQ_FUEL        +
            result.cluster_signal.score * W_MICRO_CLUSTER
        )
        result.score = round(min(100.0, max(0.0, result.score)), 2)

        result.n_signals_active = sum(1 for s in [
            result.cvd_signal, result.ask_signal, result.oi_signal,
            result.liq_signal, result.cluster_signal,
        ] if s.active)

        result.label = _label(result.score)
        return result

    # ── Modo ligero (Bot 1 — solo REST, sin TickProcessor) ───────────────────

    @staticmethod
    def analyze_rest_only(
        symbol:          str,
        oi_change_pct:   float,
        funding_rate:    float,
        buy_ratio:       float,
        vol_spike_ratio: float,
        price_change_1h: float = 0.0,
    ) -> PrePumpResult:
        """
        Versión ligera que solo usa métricas REST disponibles en momentum_scanner.
        No requiere TickProcessor. Usado por Bot 1 para añadir pre_pump_score
        al ranking del scanner sin necesitar datos WebSocket.

        Args:
            oi_change_pct:   % cambio en Open Interest en ~15 min
            funding_rate:    tasa de financiamiento actual
            buy_ratio:       ratio compradores del order book (0-1)
            vol_spike_ratio: volumen actual / volumen base (ej: 3.5 = 3.5x)
            price_change_1h: variación de precio en 1h (para detectar "precio plano")
        """
        result = PrePumpResult(symbol=symbol, score=0.0, label="NORMAL")

        # OI accumulation — señal más confiable sin tick data
        price_flat = abs(price_change_1h) < OI_PRICE_FLAT_PCT * 100  # en % no decimal
        if oi_change_pct >= OI_GROWTH_ALERT_PCT and price_flat:
            oi_score = min(100.0, oi_change_pct / OI_GROWTH_ALERT_PCT * 70.0)
            result.oi_signal = SignalDetail(
                "OI_ACCUM", True, oi_score,
                f"OI +{oi_change_pct:.1f}% con precio plano ({price_change_1h:+.2f}%)",
            )
        elif oi_change_pct >= OI_GROWTH_ALERT_PCT * 0.5:
            oi_score = oi_change_pct / OI_GROWTH_ALERT_PCT * 40.0
            result.oi_signal = SignalDetail("OI_ACCUM", False, oi_score, f"OI +{oi_change_pct:.1f}%")
        result.oi_change_pct = oi_change_pct

        # Liquidation fuel: funding negativo/neutro + OI creciendo = shorts atrapados
        shorts_trapped = (funding_rate <= LIQ_FUNDING_NEUTRAL and oi_change_pct >= LIQ_OI_GROWTH_MIN)
        liq_score = 0.0
        if shorts_trapped:
            liq_score = min(100.0, (oi_change_pct / 10.0) * 80.0)
            result.liq_signal = SignalDetail(
                "LIQ_FUEL", True, liq_score,
                f"Funding {funding_rate:.4f}% + OI +{oi_change_pct:.1f}%",
            )

        # Buy pressure proxy (order book buy ratio)
        buy_score = 0.0
        if buy_ratio >= 0.65:
            buy_score = min(100.0, (buy_ratio - 0.65) / 0.20 * 80.0 + 20.0)
            result.cvd_signal = SignalDetail(
                "CVD", True, buy_score,
                f"Buy ratio {buy_ratio:.0%} (proxy CVD sin tick data)",
            )

        # Volume spike proxy (acumulación visible en velas)
        vol_score = 0.0
        if vol_spike_ratio >= 2.0 and price_flat:
            vol_score = min(100.0, (vol_spike_ratio / 3.5) * 70.0)
            result.cluster_signal = SignalDetail(
                "MICRO_CLUSTER", True, vol_score,
                f"Vol spike {vol_spike_ratio:.1f}x con precio plano",
            )

        # Score compuesto con pesos ajustados (sin ask_drain que requiere WebSocket)
        result.score = (
            result.cvd_signal.score     * 0.30 +
            result.oi_signal.score      * 0.30 +
            result.liq_signal.score     * 0.25 +
            result.cluster_signal.score * 0.15
        )
        result.score = round(min(100.0, max(0.0, result.score)), 2)

        result.n_signals_active = sum(1 for s in [
            result.cvd_signal, result.oi_signal, result.liq_signal, result.cluster_signal,
        ] if s.active)

        result.label = _label(result.score)
        return result

    # ── Scorers internos ──────────────────────────────────────────────────────

    @staticmethod
    def _score_cvd(tick_m: object) -> SignalDetail:
        if not tick_m.cvd_divergence:
            # Sin divergencia confirmada — dar score parcial por pendiente positiva
            partial = max(0.0, tick_m.cvd_slope * 200.0)  # pendiente → score 0-20
            return SignalDetail("CVD", False, min(20.0, partial), "Sin divergencia confirmada")

        score = 40.0 + tick_m.cvd_divergence_strength * 60.0  # 40-100
        reason = (
            f"CVD +{tick_m.cvd_slope*100:.1f}% diverge del precio "
            f"(fuerza {tick_m.cvd_divergence_strength:.2f})"
        )
        return SignalDetail("CVD", True, min(100.0, score), reason)

    @staticmethod
    def _score_ask_drain(tick_m: object) -> SignalDetail:
        drain = tick_m.ask_drain_pct
        if not tick_m.ask_drain_active:
            return SignalDetail("ASK_DRAIN", False, drain * 50.0, f"Drain parcial {drain:.0%}")

        score = 40.0 + drain * 60.0
        reason = f"Ask-side drenado {drain:.0%} monotónicamente"
        return SignalDetail("ASK_DRAIN", True, min(100.0, score), reason)

    @staticmethod
    def _score_oi_accumulation(oi_change_pct: float, store: "SymbolStore") -> SignalDetail:
        if oi_change_pct < OI_GROWTH_ALERT_PCT * 0.5:
            return SignalDetail("OI_ACCUM", False, 0.0, f"OI +{oi_change_pct:.1f}% (insuficiente)")

        # Verificar precio plano consultando las últimas klines
        price_flat = _is_price_flat(store)
        if oi_change_pct >= OI_GROWTH_ALERT_PCT and price_flat:
            score = min(100.0, 50.0 + oi_change_pct / OI_GROWTH_ALERT_PCT * 50.0)
            return SignalDetail(
                "OI_ACCUM", True, score,
                f"OI +{oi_change_pct:.1f}% con precio plano",
            )
        elif oi_change_pct >= OI_GROWTH_ALERT_PCT:
            return SignalDetail("OI_ACCUM", False, 35.0, f"OI +{oi_change_pct:.1f}% (precio no plano)")
        else:
            return SignalDetail("OI_ACCUM", False, 15.0, f"OI +{oi_change_pct:.1f}% parcial")

    @staticmethod
    def _score_liq_fuel(store: "SymbolStore") -> SignalDetail:
        fr = store.funding_rate or 0.0
        oi_vals = [v for _, v in store.oi_history] if store.oi_history else []

        if len(oi_vals) < 2:
            return SignalDetail("LIQ_FUEL", False, 0.0, "Sin historial OI")

        oi_change = (oi_vals[-1] - oi_vals[0]) / max(oi_vals[0], 1e-9) * 100

        # Combustible = shorts atrapados + OI creciendo
        shorts_trapped  = fr <= LIQ_FUNDING_NEUTRAL
        oi_growing      = oi_change >= LIQ_OI_GROWTH_MIN

        if shorts_trapped and oi_growing:
            score  = min(100.0, 50.0 + oi_change / 10.0 * 50.0)
            reason = f"Funding {fr:.4f}% ≤ neutro + OI +{oi_change:.1f}% → shorts atrapados"
            return SignalDetail("LIQ_FUEL", True, score, reason)
        elif oi_growing:
            return SignalDetail("LIQ_FUEL", False, 20.0, f"OI +{oi_change:.1f}% sin funding trap")
        else:
            return SignalDetail("LIQ_FUEL", False, 0.0, "Sin combustible de liquidaciones")

    @staticmethod
    def _score_micro_cluster(store: "SymbolStore") -> SignalDetail:
        if not store.trades:
            return SignalDetail("MICRO_CLUSTER", False, 0.0, "Sin trades")

        now    = time.time()
        cutoff = now - MICRO_CLUSTER_WINDOW_S
        recent = [t for t in store.trades if t.timestamp / 1000.0 >= cutoff]

        if len(recent) < 10:
            return SignalDetail("MICRO_CLUSTER", False, 0.0, "Insuficientes trades recientes")

        # Calcular P95 del tamaño de trades
        sizes = sorted(t.qty for t in recent)
        p95_idx   = max(0, int(len(sizes) * MICRO_CLUSTER_PERCENTILE) - 1)
        p95_size  = sizes[p95_idx]

        # Contar trades grandes del lado comprador
        large_buys = [
            t for t in recent
            if t.qty >= p95_size and not t.is_buyer_maker  # buy aggressor
        ]

        if len(large_buys) < MICRO_CLUSTER_MIN_COUNT:
            return SignalDetail(
                "MICRO_CLUSTER", False,
                len(large_buys) / MICRO_CLUSTER_MIN_COUNT * 20.0,
                f"Solo {len(large_buys)} trades grandes compradores (necesita {MICRO_CLUSTER_MIN_COUNT})",
            )

        score  = min(100.0, 40.0 + (len(large_buys) - MICRO_CLUSTER_MIN_COUNT) * 10.0)
        reason = f"{len(large_buys)} trades grandes compradores en {MICRO_CLUSTER_WINDOW_S}s"
        return SignalDetail("MICRO_CLUSTER", True, score, reason)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _compute_oi_change(store: "SymbolStore") -> float:
    """Calcula % cambio de OI en el historial disponible."""
    if not store.oi_history or len(store.oi_history) < 2:
        return 0.0
    vals = [v for _, v in store.oi_history]
    old  = vals[0]
    new  = vals[-1]
    if old < 1e-9:
        return 0.0
    return (new - old) / old * 100.0


def _is_price_flat(store: "SymbolStore") -> bool:
    """Retorna True si el precio se movió < 0.5% en las últimas klines disponibles."""
    klines = store.klines_1m
    if not klines or len(klines) < 3:
        return True  # sin datos = asumir plano (conservador)
    recent = list(klines)[-15:]  # últimas 15 velas de 1m = 15 min
    prices = [k.close for k in recent]
    if not prices or prices[0] < 1e-9:
        return True
    price_change = abs(prices[-1] - prices[0]) / prices[0]
    return price_change < OI_PRICE_FLAT_PCT


def _label(score: float) -> str:
    if score >= SCORE_ALERT:
        return "PRE-PUMP"
    if score >= SCORE_WATCH:
        return "WATCH"
    return "NORMAL"
