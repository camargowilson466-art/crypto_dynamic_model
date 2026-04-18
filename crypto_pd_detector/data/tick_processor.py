"""
tick_processor.py — Procesador de datos tick-level para detección pre-pump.

Calcula métricas en tiempo real a partir de los streams WebSocket ya existentes
en SymbolStore (trades deque + orderbook_history deque). No reemplaza nada —
enriquece los datos que fetcher.py ya acumula.

Métricas producidas:
  cvd              — Cumulative Volume Delta (compra - venta acumulado)
  cvd_slope        — Pendiente del CVD en la ventana reciente (divergencia)
  trade_flow_ratio — Ratio compra / (compra + venta) en ventana deslizante
  ask_drain_pct    — % de liquidez vendedora drenada cerca del precio actual
  spread_compression — Compresión del spread bid-ask (señal de acumulación)

Integración:
  - fetcher.py llama on_trade() en cada aggTrade recibido
  - fetcher.py llama on_orderbook() en cada snapshot de order book
  - pre_pump_predictor.py lee los resultados vía TickMetrics
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from crypto_pd_detector.data.fetcher import OrderBook, Trade


# ── Ventanas de análisis ──────────────────────────────────────────────────────
CVD_WINDOW_TRADES      = 500    # últimos N trades para el CVD rolling
FLOW_WINDOW_SECONDS    = 300    # ventana 5 min para trade flow ratio
ASK_DRAIN_DEPTH_PCT    = 0.005  # rango ±0.5% del mid-price para medir ask drain
ASK_DRAIN_SNAPSHOTS    = 10     # número de snapshots para calcular la variación
SPREAD_HISTORY_LEN     = 60     # últimos N book_tickers para spread trend
CVD_BASELINE_WINDOW    = 20     # número de puntos CVD para calcular la línea base
CVD_DIVERGENCE_THRESH  = 0.015  # CVD debe crecer ≥1.5% mientras precio plano


@dataclass
class TickMetrics:
    """
    Snapshot de métricas tick-level para un símbolo en un instante dado.
    Todos los campos son 0.0/False por defecto (sin datos = neutral).
    """
    symbol: str = ""

    # ── CVD ───────────────────────────────────────────────────────────────────
    cvd: float = 0.0                # valor actual del CVD (+ = presión compradora)
    cvd_slope: float = 0.0          # pendiente en ventana reciente (+ = acumulando)
    cvd_divergence: bool = False    # True si CVD sube mientras precio está plano
    cvd_divergence_strength: float = 0.0  # magnitud de la divergencia (0-1)

    # ── Trade flow ────────────────────────────────────────────────────────────
    trade_flow_ratio: float = 0.5   # 0=todo ventas, 1=todo compras, 0.5=neutro
    trade_flow_sustained: bool = False  # True si ratio > 0.65 por ≥3 ventanas

    # ── Ask-side drain ────────────────────────────────────────────────────────
    ask_drain_pct: float = 0.0      # % de liquidez vendedora drenada (0-1)
    ask_drain_active: bool = False   # True si drain > 30% sin movimiento de precio

    # ── Spread ────────────────────────────────────────────────────────────────
    spread_compression: float = 0.0  # reducción del spread (0=sin cambio, 1=colapsado)
    spread_tightening: bool = False  # True si spread se contrae progresivamente

    # ── Metadata ─────────────────────────────────────────────────────────────
    timestamp: float = field(default_factory=time.time)
    n_trades_analyzed: int = 0
    n_ob_snapshots: int = 0


class TickProcessor:
    """
    Procesador tick-level por símbolo.

    Uso en fetcher.py:
        processor = TickProcessor(symbol)
        # En cada trade recibido:
        processor.on_trade(trade)
        # En cada snapshot de OB:
        processor.on_orderbook(ob, mid_price)
        # Para leer las métricas actuales:
        metrics = processor.get_metrics()
    """

    def __init__(self, symbol: str):
        self.symbol = symbol

        # ── Historial de trades ───────────────────────────────────────────────
        self._buy_vol:  deque[tuple[float, float]] = deque()  # (timestamp, qty)
        self._sell_vol: deque[tuple[float, float]] = deque()  # (timestamp, qty)
        self._cvd: float = 0.0
        self._cvd_history: deque[tuple[float, float]] = deque(maxlen=CVD_WINDOW_TRADES)
        # (timestamp, price) para detectar divergencia precio-plano
        self._price_history: deque[tuple[float, float]] = deque(maxlen=CVD_WINDOW_TRADES)

        # ── Trade flow en ventanas de 60s ─────────────────────────────────────
        # Guardamos contadores por minuto: (ts_minuto, buy_count, sell_count)
        self._flow_windows: deque[tuple[float, float, float]] = deque(maxlen=10)
        self._flow_sustained_count: int = 0  # ventanas consecutivas con ratio > 0.65

        # ── Order book snapshots ──────────────────────────────────────────────
        # Guardamos (timestamp, ask_vol_near) para calcular drain
        self._ask_near_history: deque[tuple[float, float]] = deque(maxlen=ASK_DRAIN_SNAPSHOTS + 5)
        self._spread_history: deque[float] = deque(maxlen=SPREAD_HISTORY_LEN)

        # ── Ventana de 1 minuto para flow ─────────────────────────────────────
        self._cur_min_ts: float = 0.0
        self._cur_min_buy: float = 0.0
        self._cur_min_sell: float = 0.0

    # ── Ingesta de datos ──────────────────────────────────────────────────────

    def on_trade(self, trade: "Trade") -> None:
        """
        Llamar en cada aggTrade recibido por el WebSocket.
        is_buyer_maker=True  → el comprador era el maker → aggresor fue VENDEDOR
        is_buyer_maker=False → el vendedor era el maker → aggresor fue COMPRADOR
        """
        ts  = trade.timestamp / 1000.0  # ms → s
        qty = trade.qty

        if trade.is_buyer_maker:
            # Sell aggressor
            self._cvd -= qty
            self._sell_vol.append((ts, qty))
        else:
            # Buy aggressor
            self._cvd += qty
            self._buy_vol.append((ts, qty))

        self._cvd_history.append((ts, self._cvd))
        self._price_history.append((ts, trade.price))

        # Acumular en ventana de 1 minuto
        min_bucket = (ts // 60) * 60
        if min_bucket != self._cur_min_ts:
            if self._cur_min_ts > 0:
                self._flow_windows.append((
                    self._cur_min_ts,
                    self._cur_min_buy,
                    self._cur_min_sell,
                ))
            self._cur_min_ts   = min_bucket
            self._cur_min_buy  = 0.0
            self._cur_min_sell = 0.0

        if trade.is_buyer_maker:
            self._cur_min_sell += qty
        else:
            self._cur_min_buy += qty

    def on_orderbook(self, ob: "OrderBook", mid_price: float) -> None:
        """
        Llamar en cada snapshot de order book recibido.
        Calcula volumen de asks dentro del rango ±0.5% del mid_price.
        """
        if mid_price <= 0 or not ob.asks:
            return

        # Volumen vendedor dentro del rango relevante cerca del precio
        ask_near_limit = mid_price * (1 + ASK_DRAIN_DEPTH_PCT)
        ask_vol_near = sum(qty for price, qty in ob.asks if price <= ask_near_limit)
        self._ask_near_history.append((ob.timestamp, ask_vol_near))

        # Spread
        if ob.bids and ob.asks:
            best_bid = ob.bids[0][0]
            best_ask = ob.asks[0][0]
            if best_bid > 0 and best_ask > best_bid:
                spread_pct = (best_ask - best_bid) / mid_price
                self._spread_history.append(spread_pct)

    # ── Cálculo de métricas ───────────────────────────────────────────────────

    def get_metrics(self) -> TickMetrics:
        """Retorna el snapshot actual de todas las métricas tick-level."""
        m = TickMetrics(symbol=self.symbol)
        m.timestamp = time.time()

        m.cvd = self._cvd
        m.n_trades_analyzed = len(self._cvd_history)
        m.n_ob_snapshots    = len(self._ask_near_history)

        if m.n_trades_analyzed >= 5:
            m.cvd_slope, m.cvd_divergence, m.cvd_divergence_strength = (
                self._compute_cvd_divergence()
            )

        m.trade_flow_ratio, m.trade_flow_sustained = self._compute_flow()
        m.ask_drain_pct, m.ask_drain_active        = self._compute_ask_drain()
        m.spread_compression, m.spread_tightening  = self._compute_spread()

        return m

    # ── Helpers internos ──────────────────────────────────────────────────────

    def _compute_cvd_divergence(self) -> tuple[float, bool, float]:
        """
        Detecta divergencia CVD-precio:
        CVD sube (acumulación silenciosa) mientras precio se mueve < 0.3% en 10 min.

        Returns: (cvd_slope, is_diverging, strength 0-1)
        """
        if len(self._cvd_history) < CVD_BASELINE_WINDOW:
            return 0.0, False, 0.0

        recent = list(self._cvd_history)[-CVD_BASELINE_WINDOW:]
        prices = list(self._price_history)[-CVD_BASELINE_WINDOW:]

        if not recent or not prices:
            return 0.0, False, 0.0

        cvd_start  = recent[0][1]
        cvd_end    = recent[-1][1]
        price_start = prices[0][1]
        price_end   = prices[-1][1]

        if abs(cvd_start) < 1e-9:
            return 0.0, False, 0.0

        cvd_change_pct   = (cvd_end - cvd_start) / abs(cvd_start) if cvd_start != 0 else 0.0
        price_change_pct = abs(price_end - price_start) / price_start if price_start > 0 else 1.0

        # Pendiente CVD (positiva = acumulando)
        cvd_slope = cvd_change_pct

        # Divergencia: CVD crece ≥1.5% mientras precio se mueve < 0.3%
        is_diverging = (
            cvd_change_pct >= CVD_DIVERGENCE_THRESH
            and price_change_pct < 0.003
        )

        # Fuerza de la divergencia: cuanto más sube CVD vs precio, mayor fuerza
        if is_diverging and price_change_pct < 0.001:
            strength = min(cvd_change_pct / 0.10, 1.0)  # escala 0→10% CVD = 0→1
        elif is_diverging:
            strength = min(cvd_change_pct / 0.10, 1.0) * (1 - price_change_pct / 0.003)
        else:
            strength = 0.0

        return cvd_slope, is_diverging, max(0.0, strength)

    def _compute_flow(self) -> tuple[float, bool]:
        """
        Trade flow ratio en ventana de 5 minutos.
        Returns: (ratio 0-1, sustained bool)
        """
        now = time.time()
        cutoff = now - FLOW_WINDOW_SECONDS

        # Incluir ventana actual (aún no cerrada)
        windows = list(self._flow_windows)
        if self._cur_min_ts >= cutoff:
            windows.append((self._cur_min_ts, self._cur_min_buy, self._cur_min_sell))

        # Filtrar por ventana de tiempo
        windows = [(ts, b, s) for ts, b, s in windows if ts >= cutoff]

        if not windows:
            return 0.5, False

        total_buy  = sum(b for _, b, _ in windows)
        total_sell = sum(s for _, _, s in windows)
        total      = total_buy + total_sell

        if total < 1e-9:
            return 0.5, False

        ratio = total_buy / total

        # Sostenido: ratio > 0.65 en al menos 3 ventanas de 1 min consecutivas
        high_windows = sum(1 for _, b, s in windows if (b + s) > 0 and b / (b + s) >= 0.65)
        sustained = high_windows >= 3

        return ratio, sustained

    def _compute_ask_drain(self) -> tuple[float, bool]:
        """
        Mide el drenaje del lado vendedor cerca del precio.
        Compara el volumen ask actual con el máximo reciente.

        Returns: (drain_pct 0-1, is_active bool)
        """
        if len(self._ask_near_history) < 3:
            return 0.0, False

        recent = list(self._ask_near_history)[-ASK_DRAIN_SNAPSHOTS:]
        vols   = [v for _, v in recent]

        if not vols or max(vols) < 1e-9:
            return 0.0, False

        max_vol  = max(vols)
        last_vol = vols[-1]

        drain_pct = 1.0 - (last_vol / max_vol)
        drain_pct = max(0.0, min(1.0, drain_pct))

        # Activo si drenó > 30% y la tendencia es monotónicamente decreciente
        is_active = drain_pct >= 0.30 and all(
            vols[i] >= vols[i + 1] for i in range(len(vols) - 1)
        )

        return drain_pct, is_active

    def _compute_spread(self) -> tuple[float, bool]:
        """
        Mide compresión del spread bid-ask.
        Returns: (compression 0-1, tightening_trend bool)
        """
        if len(self._spread_history) < 5:
            return 0.0, False

        spreads = list(self._spread_history)
        baseline = sum(spreads[:len(spreads)//2]) / max(1, len(spreads)//2)
        recent   = sum(spreads[len(spreads)//2:]) / max(1, len(spreads) - len(spreads)//2)

        if baseline < 1e-9:
            return 0.0, False

        compression = max(0.0, 1.0 - recent / baseline)

        # Tendencia: últimas 5 muestras decrecientes
        last_5 = spreads[-5:]
        tightening = len(last_5) >= 5 and all(
            last_5[i] >= last_5[i + 1] for i in range(len(last_5) - 1)
        )

        return compression, tightening


# ── Función de conveniencia para calcular desde un SymbolStore ────────────────

def compute_tick_metrics(symbol: str, store: "object") -> TickMetrics:
    """
    Calcula las métricas tick-level directamente desde un SymbolStore existente,
    sin necesitar un TickProcessor instanciado previamente.

    Usa los deques `trades` y `orderbook_history` del store.
    Útil para análisis on-demand (no streaming).
    """
    proc = TickProcessor(symbol)

    if hasattr(store, "trades"):
        for trade in store.trades:
            proc.on_trade(trade)

    if hasattr(store, "orderbook_history") and hasattr(store, "book_ticker"):
        bt = store.book_ticker
        mid = ((bt.bid_price + bt.ask_price) / 2) if bt else 0.0
        if mid > 0:
            for ob in store.orderbook_history:
                proc.on_orderbook(ob, mid)

    return proc.get_metrics()
