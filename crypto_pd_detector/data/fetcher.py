"""
data/fetcher.py — Binance WebSocket + REST data layer.

Provides:
- Real-time kline, trade, order book, and bookTicker streams via WebSocket
- Historical OHLCV via REST
- Funding rate + open interest via Futures REST
- Dynamic watchlist: top-20 gainers refreshed every N minutes
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

import aiohttp
import requests
import websockets
from websockets.exceptions import ConnectionClosed

import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Kline:
    symbol: str
    interval: str
    open_time: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    close_time: int
    quote_volume: float
    num_trades: int
    is_closed: bool


@dataclass
class Trade:
    symbol: str
    trade_id: int
    price: float
    qty: float
    quote_qty: float
    timestamp: int          # ms
    is_buyer_maker: bool    # True = sell aggressor


@dataclass
class OrderBook:
    symbol: str
    bids: list[tuple[float, float]]   # [(price, qty), ...]  descending
    asks: list[tuple[float, float]]   # [(price, qty), ...]  ascending
    last_update_id: int
    timestamp: float = field(default_factory=time.time)


@dataclass
class BookTicker:
    symbol: str
    bid_price: float
    bid_qty: float
    ask_price: float
    ask_qty: float
    timestamp: float = field(default_factory=time.time)


# ---------------------------------------------------------------------------
# Per-symbol data store
# ---------------------------------------------------------------------------

class SymbolStore:
    """In-memory rolling store for one symbol."""

    def __init__(self, symbol: str, maxlen: int = 500):
        self.symbol = symbol
        self.klines_1m: deque[Kline] = deque(maxlen=maxlen)
        self.klines_5m: deque[Kline] = deque(maxlen=maxlen)
        self.trades: deque[Trade] = deque(maxlen=5_000)
        self.orderbook: Optional[OrderBook] = None
        self.orderbook_history: deque[OrderBook] = deque(maxlen=120)  # 60 s @ 500ms
        self.book_ticker: Optional[BookTicker] = None
        self.funding_rate: Optional[float] = None
        self.open_interest: Optional[float] = None
        self.oi_history: deque[tuple[float, float]] = deque(maxlen=60)  # (timestamp, oi_value) ~1h @ 1min

        # ── Tick-level processor (Sprint 1 — pre-pump detection) ─────────────
        try:
            from crypto_pd_detector.data.tick_processor import TickProcessor
            self.tick_processor: Optional[object] = TickProcessor(symbol)
        except Exception:
            self.tick_processor = None


# ---------------------------------------------------------------------------
# Main fetcher
# ---------------------------------------------------------------------------

class BinanceFetcher:
    """
    Manages all Binance data connections for the watchlist.

    Usage:
        fetcher = BinanceFetcher()
        await fetcher.start()
        # Access data via fetcher.stores[symbol]
        await fetcher.stop()
    """

    def __init__(self):
        self._watchlist: set[str] = set()
        self.stores: Dict[str, SymbolStore] = {}
        self._callbacks: list[Callable[[str, str, Any], None]] = []
        self._tasks: list[asyncio.Task] = []
        self._session: Optional[aiohttp.ClientSession] = None
        self._running = False
        self._ws_streams: Dict[str, websockets.WebSocketClientProtocol] = {}
        self._ws_current: Any = None   # referencia al WS activo (para forzar reconexión)
        self._sentinel_callbacks: list[Callable[[str, "OrderBook"], None]] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_callback(self, cb: Callable[[str, str, Any], None]) -> None:
        """Register callback(symbol, event_type, data) for new ticks."""
        self._callbacks.append(cb)

    def add_sentinel_callback(self, cb: Callable[[str, "OrderBook"], None]) -> None:
        """Register a sentinel callback fired on every orderbook snapshot (~100ms)."""
        self._sentinel_callbacks.append(cb)

    def inject_historical(self, seeded: "dict[str, dict[str, list]]") -> None:
        """
        Pre-carga datos históricos provistos externamente (ej: desde ccxt de Bot 1).
        Evita la dependencia del REST propio cuando aiohttp no puede llegar a Binance.

        seeded = {
            "BTCUSDT": {
                "1m": [[open_time, open, high, low, close, volume, close_time, ...], ...],
                "5m": [[...], ...]
            },
            ...
        }
        Formato compatible con la respuesta REST de Binance /api/v3/klines.
        """
        for symbol, intervals in seeded.items():
            sym = symbol.upper()
            if sym not in self.stores:
                self.stores[sym] = SymbolStore(sym)
                self._watchlist.add(sym)
            store = self.stores[sym]
            for interval, rows in intervals.items():
                target = store.klines_1m if interval == "1m" else store.klines_5m
                for row in rows:
                    try:
                        target.append(_parse_rest_kline(sym, interval, row))
                    except Exception:
                        pass
        logger.info(
            "inject_historical: pre-cargados %d símbolos desde Bot 1",
            len(seeded),
        )

    async def start(self) -> None:
        self._running = True
        self._session = aiohttp.ClientSession()
        # Seed watchlist with top gainers
        await self._refresh_top_gainers()
        # Historical data load
        await self._load_all_historical()
        # Start background tasks
        self._tasks = [
            asyncio.create_task(self._ws_manager()),
            asyncio.create_task(self._top_gainers_refresher()),
            asyncio.create_task(self._funding_rate_refresher()),
        ]
        logger.info("BinanceFetcher started. Watchlist: %s", sorted(self._watchlist))

    async def stop(self) -> None:
        self._running = False
        for t in self._tasks:
            t.cancel()
        for ws in self._ws_streams.values():
            await ws.close()
        if self._session:
            await self._session.close()
        logger.info("BinanceFetcher stopped.")

    def get_store(self, symbol: str) -> Optional[SymbolStore]:
        return self.stores.get(symbol.upper())

    # ------------------------------------------------------------------
    # Watchlist management
    # ------------------------------------------------------------------

    async def _refresh_top_gainers(self) -> None:
        symbols = await self._fetch_top_gainers()
        if not symbols:
            # Fallback: use default watchlist when API is unreachable
            symbols = config.DEFAULT_WATCHLIST
            logger.warning("API unreachable — using DEFAULT_WATCHLIST (%d symbols)", len(symbols))
        new = set(symbols) - self._watchlist
        if new:
            for s in new:
                self.stores[s] = SymbolStore(s)
            self._watchlist.update(new)
            logger.info("Watchlist updated. Added: %s", sorted(new))

    async def update_watchlist(self, symbols: list[str]) -> None:
        """
        Agrega símbolos externos (ej. ranking del Bot 1) a la watchlist.
        Carga datos históricos y fuerza reconexión del WebSocket para
        incluir los nuevos streams de inmediato.
        """
        new = {s.upper() for s in symbols} - self._watchlist
        if not new:
            return
        for s in new:
            self.stores[s] = SymbolStore(s)
        self._watchlist.update(new)
        logger.info("Watchlist externa actualizada. Agregados: %s", sorted(new))
        # Cargar histórico para los nuevos símbolos
        await asyncio.gather(
            *[self._load_historical(s) for s in new],
            return_exceptions=True,
        )
        # Forzar reconexión del WS para abrir streams de los nuevos símbolos
        if self._ws_current is not None:
            try:
                await self._ws_current.close()
            except Exception:
                pass

    async def _top_gainers_refresher(self) -> None:
        interval = config.TOP_GAINERS_REFRESH_MINUTES * 60
        while self._running:
            await asyncio.sleep(interval)
            try:
                await self._refresh_top_gainers()
            except Exception:
                logger.exception("Error refreshing top gainers")

    async def _fetch_top_gainers(self) -> list[str]:
        for base_url in (config.BINANCE_MARKET_REST, "https://api3.binance.com", "https://api4.binance.com"):
            url = f"{base_url}/api/v3/ticker/24hr"
            try:
                async with self._session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as r:
                    if r.status != 200:
                        continue
                    data: list[dict] = await r.json()
                    if data:
                        break
            except Exception:
                logger.debug("24hr ticker failed via %s", base_url)
                data = []
        else:
            # Fallback: requests síncrono
            logger.warning("aiohttp ticker endpoints unreachable — trying requests fallback")
            try:
                data = await asyncio.get_running_loop().run_in_executor(
                    None,
                    lambda: _fetch_tickers_sync(),
                )
            except Exception:
                data = []
            if not data:
                logger.warning("All ticker endpoints unreachable — will use DEFAULT_WATCHLIST")
                return []

        TOKEN_BLACKLIST = {
            "USDCUSDT", "BUSDUSDT", "TUSDUSDT", "USDPUSDT", "EURUSDT",
            "GBPUSDT", "DAIUSDT", "FRAXUSDT", "USTCUSDT", "WBTCUSDT",
            "WETHUSDT", "BTCSTUSDT", "ETHWUSDT",
        }

        candidates = []
        for item in data:
            sym = item.get("symbol", "")
            if not sym.endswith(config.QUOTE_ASSET):
                continue
            if sym in TOKEN_BLACKLIST:
                continue
            try:
                volume_usd = float(item["quoteVolume"])
                price_change_pct = float(item["priceChangePercent"])

                # Filtro micro-cap: volumen entre $300K y $10M
                if volume_usd < config.MIN_VOLUME_USD:
                    continue
                if volume_usd > config.MAX_VOLUME_USD:
                    continue

                # Token ya moviéndose (proxy de var1h usando 24h)
                if abs(price_change_pct) < config.MIN_PRICE_CHANGE_24H:
                    continue

                candidates.append((sym, price_change_pct, volume_usd))
            except (KeyError, ValueError):
                continue

        # Ordenar por price_change_pct descendente (mayor movimiento primero)
        candidates.sort(key=lambda x: x[1], reverse=True)

        selected = [sym for sym, _, _ in candidates[: config.MAX_WATCHLIST_SIZE]]

        # BUG-06: always include BTCUSDT as reference ticker (bypasses volume filter)
        if "BTCUSDT" not in selected:
            selected.append("BTCUSDT")
        logger.info(
            "Micro-cap watchlist: %d candidatos → %d seleccionados (vol $%.0fK–$%.0fK, var24h≥%.0f%%)",
            len(candidates),
            len(selected),
            config.MIN_VOLUME_USD / 1_000,
            config.MAX_VOLUME_USD / 1_000,
            config.MIN_PRICE_CHANGE_24H,
        )
        return selected

    # ------------------------------------------------------------------
    # Historical data
    # ------------------------------------------------------------------

    async def _load_all_historical(self) -> None:
        # Semáforo: máximo 5 requests simultáneos para evitar rate limit (429)
        sem = asyncio.Semaphore(5)

        async def _limited(s: str) -> None:
            async with sem:
                await self._load_historical(s)

        tasks = [_limited(s) for s in self._watchlist]
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _load_historical(self, symbol: str) -> None:
        for interval in ("1m", "5m"):
            klines = await self._fetch_klines(symbol, interval, limit=config.VOLUME_BASELINE_CANDLES)
            store = self.stores[symbol]
            target = store.klines_1m if interval == "1m" else store.klines_5m
            for k in klines:
                target.append(k)
        logger.debug("Historical data loaded for %s", symbol)

    async def _fetch_klines(self, symbol: str, interval: str, limit: int = 200) -> list[Kline]:
        # Try primary endpoint, fall back to api3.binance.com mirror
        for base_url in (config.BINANCE_MARKET_REST, "https://api3.binance.com", "https://api4.binance.com"):
            url = f"{base_url}/api/v3/klines"
            params = {"symbol": symbol, "interval": interval, "limit": limit}
            try:
                async with self._session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=10)) as r:
                    if r.status != 200:
                        continue
                    raw: list = await r.json()
                    if raw:
                        return [_parse_rest_kline(symbol, interval, row) for row in raw]
            except Exception:
                logger.debug("Klines fetch failed via %s for %s %s", base_url, symbol, interval)
        # Fallback: requests síncrono (funciona cuando aiohttp no alcanza Binance)
        loop = asyncio.get_running_loop()
        try:
            raw = await loop.run_in_executor(
                None,
                lambda: _fetch_klines_sync(symbol, interval, limit),
            )
            if raw:
                logger.info("Klines cargadas via requests para %s %s (%d velas)", symbol, interval, len(raw))
                return raw
        except Exception:
            pass
        logger.warning("All klines endpoints failed for %s %s — will rely on WS stream only", symbol, interval)
        return []

    # ------------------------------------------------------------------
    # WebSocket manager
    # ------------------------------------------------------------------

    async def _ws_manager(self) -> None:
        """Single combined stream for all watchlist symbols."""
        while self._running:
            try:
                await self._connect_combined_stream()
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("WebSocket error — reconnecting")
            if self._running:
                delay = config.WS_RECONNECT_INITIAL_DELAY
                logger.info("Reconnecting in %.1f s", delay)
                await asyncio.sleep(delay)

    async def _connect_combined_stream(self) -> None:
        streams = self._build_stream_list()
        if not streams:
            await asyncio.sleep(5)
            return

        stream_path = "/".join(streams)
        # Try primary WS, then alternative ports
        ws_candidates = [
            f"{config.BINANCE_MARKET_WS}/stream?streams={stream_path}",
            f"wss://stream.binance.com:443/stream?streams={stream_path}",
        ]
        uri = ws_candidates[0]
        logger.info("Connecting WebSocket to %d streams (%d symbols)", len(streams), len(self._watchlist))

        delay = config.WS_RECONNECT_INITIAL_DELAY
        async for ws in websockets.connect(uri, ping_interval=20, ping_timeout=10):
            self._ws_current = ws
            try:
                delay = config.WS_RECONNECT_INITIAL_DELAY  # reset on success
                async for raw in ws:
                    if not self._running:
                        return
                    try:
                        msg = json.loads(raw)
                        self._dispatch(msg.get("data", msg), msg.get("stream", ""))
                    except Exception:
                        logger.exception("Dispatch error")
            except ConnectionClosed:
                logger.warning("WebSocket closed, reconnecting in %.1f s", delay)
                await asyncio.sleep(delay)
                delay = min(delay * config.WS_RECONNECT_FACTOR, config.WS_RECONNECT_MAX_DELAY)
            except asyncio.CancelledError:
                return
            finally:
                self._ws_current = None

    def _build_stream_list(self) -> list[str]:
        streams = []
        for sym in self._watchlist:
            s = sym.lower()
            streams += [
                f"{s}@kline_1m",
                f"{s}@kline_5m",
                f"{s}@depth{config.ORDERBOOK_DEPTH_LEVELS}@{config.ORDERBOOK_UPDATE_MS}ms",
                f"{s}@aggTrade",
                f"{s}@bookTicker",
            ]
        return streams

    def _dispatch(self, data: dict, stream: str) -> None:
        if not data:
            return
        event = data.get("e", "")
        sym_raw = data.get("s", "")
        if not sym_raw:
            # bookTicker has no "e" field; depth20 stream has symbol only in stream name
            sym_raw = stream.split("@")[0]
        symbol = sym_raw.upper()
        store = self.stores.get(symbol)
        if store is None:
            return

        if event == "kline":
            kline = _parse_ws_kline(data)
            if kline.interval == "1m":
                _upsert_kline(store.klines_1m, kline)
            else:
                _upsert_kline(store.klines_5m, kline)
            self._fire(symbol, "kline", kline)

        elif event == "aggTrade":
            trade = Trade(
                symbol=symbol,
                trade_id=data["a"],
                price=float(data["p"]),
                qty=float(data["q"]),
                quote_qty=float(data["p"]) * float(data["q"]),
                timestamp=data["T"],
                is_buyer_maker=data["m"],
            )
            store.trades.append(trade)
            # ── Sprint 1: alimentar TickProcessor en tiempo real ──────────────
            if store.tick_processor is not None:
                try:
                    store.tick_processor.on_trade(trade)
                except Exception:
                    pass
            self._fire(symbol, "trade", trade)

        elif event == "depthUpdate" or "@depth" in stream:
            ob = _parse_depth(symbol, data)
            if ob:
                store.orderbook = ob
                store.orderbook_history.append(ob)
                # ── Sprint 1: alimentar TickProcessor con snapshot OB ─────────
                if store.tick_processor is not None:
                    try:
                        bt = store.book_ticker
                        mid = ((bt.bid_price + bt.ask_price) / 2) if bt else 0.0
                        if mid > 0:
                            store.tick_processor.on_orderbook(ob, mid)
                    except Exception:
                        pass
                self._fire(symbol, "orderbook", ob)
                for _cb in self._sentinel_callbacks:
                    try:
                        _cb(symbol, ob)
                    except Exception:
                        pass

        elif not event:  # bookTicker
            bt = BookTicker(
                symbol=symbol,
                bid_price=float(data.get("b", 0)),
                bid_qty=float(data.get("B", 0)),
                ask_price=float(data.get("a", 0)),
                ask_qty=float(data.get("A", 0)),
            )
            store.book_ticker = bt
            self._fire(symbol, "book_ticker", bt)

    def _fire(self, symbol: str, event_type: str, data: Any) -> None:
        for cb in self._callbacks:
            try:
                cb(symbol, event_type, data)
            except Exception:
                logger.exception("Callback error")

    # ------------------------------------------------------------------
    # Funding rate / OI refresher
    # ------------------------------------------------------------------

    async def _funding_rate_refresher(self) -> None:
        while self._running:
            await asyncio.sleep(60)
            for symbol in list(self._watchlist):
                try:
                    await self._fetch_funding_data(symbol)
                except Exception:
                    logger.debug("Funding rate fetch failed for %s", symbol)

    async def _fetch_funding_data(self, symbol: str) -> None:
        url = f"{config.BINANCE_FUTURES_REST}/fapi/v1/premiumIndex"
        params = {"symbol": symbol}
        data = None
        try:
            async with self._session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=5)) as r:
                if r.status == 200:
                    data = await r.json()
        except Exception:
            pass
        # Fallback: requests síncrono si aiohttp falla
        if data is None:
            try:
                data = await asyncio.get_running_loop().run_in_executor(
                    None,
                    lambda: _fetch_funding_sync(symbol),
                )
            except Exception:
                pass
        store = self.stores.get(symbol)
        if store and isinstance(data, dict):
            store.funding_rate = float(data.get("lastFundingRate", 0))

        # Open Interest — futures only; 400 for spot-only tokens, silently ignored
        oi_data = None
        try:
            oi_url = f"{config.BINANCE_FUTURES_REST}/fapi/v1/openInterest"
            async with self._session.get(
                oi_url, params={"symbol": symbol}, timeout=aiohttp.ClientTimeout(total=5)
            ) as r:
                if r.status == 200:
                    oi_data = await r.json()
        except Exception:
            pass
        if store and isinstance(oi_data, dict):
            oi_val = float(oi_data.get("openInterest", 0))
            if oi_val > 0:
                store.oi_history.append((time.time(), oi_val))

    # ------------------------------------------------------------------
    # Public REST helpers
    # ------------------------------------------------------------------

    async def fetch_market_cap(self, symbol: str) -> Optional[float]:
        """Approximate market cap from circulating supply × price (CoinGecko-free fallback)."""
        # Simple approximation: not all tokens have this on Binance REST
        return None


# ---------------------------------------------------------------------------
# Sync fallback para cuando aiohttp no alcanza Binance REST
# ---------------------------------------------------------------------------

def _fetch_tickers_sync() -> list[dict]:
    """Fallback síncrono para fetch_tickers cuando aiohttp no alcanza Binance."""
    urls = [
        "https://api.binance.com/api/v3/ticker/24hr",
        "https://api3.binance.com/api/v3/ticker/24hr",
        "https://api4.binance.com/api/v3/ticker/24hr",
    ]
    for url in urls:
        try:
            r = requests.get(url, timeout=10)
            if r.status_code == 200:
                data = r.json()
                if data:
                    return data
        except Exception:
            continue
    return []


def _fetch_funding_sync(symbol: str) -> dict:
    """Fallback síncrono para funding rate cuando aiohttp no alcanza Binance."""
    urls = [
        f"https://fapi.binance.com/fapi/v1/premiumIndex?symbol={symbol}",
    ]
    for url in urls:
        try:
            r = requests.get(url, timeout=5)
            if r.status_code == 200:
                data = r.json()
                if isinstance(data, dict):
                    return data
        except Exception:
            continue
    return {}


def _fetch_klines_sync(symbol: str, interval: str, limit: int) -> list[Kline]:
    """
    Descarga klines via requests (síncrono).
    Se ejecuta en un thread executor para no bloquear el event loop.
    Usado como fallback cuando aiohttp falla en la máquina local.
    """
    urls = [
        "https://api.binance.com/api/v3/klines",
        "https://api3.binance.com/api/v3/klines",
        "https://api4.binance.com/api/v3/klines",
    ]
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    for url in urls:
        try:
            r = requests.get(url, params=params, timeout=10)
            if r.status_code == 200:
                raw = r.json()
                if raw:
                    return [_parse_rest_kline(symbol, interval, row) for row in raw]
        except Exception:
            continue
    return []


# ---------------------------------------------------------------------------
# Parse helpers
# ---------------------------------------------------------------------------

def _parse_rest_kline(symbol: str, interval: str, row: list) -> Kline:
    return Kline(
        symbol=symbol,
        interval=interval,
        open_time=int(row[0]),
        open=float(row[1]),
        high=float(row[2]),
        low=float(row[3]),
        close=float(row[4]),
        volume=float(row[5]),
        close_time=int(row[6]),
        quote_volume=float(row[7]),
        num_trades=int(row[8]),
        is_closed=True,
    )


def _parse_ws_kline(data: dict) -> Kline:
    k = data["k"]
    return Kline(
        symbol=data["s"].upper(),
        interval=k["i"],
        open_time=k["t"],
        open=float(k["o"]),
        high=float(k["h"]),
        low=float(k["l"]),
        close=float(k["c"]),
        volume=float(k["v"]),
        close_time=k["T"],
        quote_volume=float(k["q"]),
        num_trades=k["n"],
        is_closed=k["x"],
    )


def _parse_depth(symbol: str, data: dict) -> Optional[OrderBook]:
    try:
        bids = [(float(p), float(q)) for p, q in data.get("bids", [])]
        asks = [(float(p), float(q)) for p, q in data.get("asks", [])]
        bids.sort(key=lambda x: x[0], reverse=True)
        asks.sort(key=lambda x: x[0])
        return OrderBook(
            symbol=symbol,
            bids=bids,
            asks=asks,
            last_update_id=data.get("lastUpdateId", data.get("u", 0)),
        )
    except Exception:
        return None


def _upsert_kline(store_deque: deque, kline: Kline) -> None:
    """Replace last candle if same open_time, else append."""
    if store_deque and store_deque[-1].open_time == kline.open_time:
        store_deque[-1] = kline
    else:
        store_deque.append(kline)
