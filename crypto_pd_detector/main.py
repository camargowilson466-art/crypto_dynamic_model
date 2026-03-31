"""
main.py — Orchestrator for the Crypto P&D Detector.

Architecture:
  - BinanceFetcher runs WebSocket + REST data ingestion
  - On each closed 1m candle, the full analysis pipeline is triggered
  - Results feed the dashboard, alerts, and execution layer
  - SQLite stores every analysis result for post-trade review
"""

from __future__ import annotations

import asyncio
import logging
import logging.handlers
import os
import sys
import time
from datetime import datetime, timezone

import aiohttp
import pandas as pd

import config
from analysis.momentum_classifier import classify_movement
from analysis.orderbook_analyzer import analyze_orderbook
from analysis.pattern_scorer import AnalysisResult, score_pattern
from analysis.phase_detector import MarketPhase, PhaseDetector
from analysis.volume_forensics import analyze_volume
from analysis.momentum_filter import run_momentum_filter
from analysis.pre_pump_predictor import PrePumpPredictor
from analysis.post_pump_analyzer import PostPumpAnalyzer
from data.fetcher import BinanceFetcher, Kline, OrderBook
from data.market_data import market_cache
from data.onchain import fetch_onchain
from data.social import SocialData, fetch_social, refresh_social_cache
from execution.exit_manager import ExitManager
from execution.risk_manager import RiskManager
from execution.short_executor import ShortExecutor, ShortPosition
from monitoring.alerts import send_pd_detected, send_short_opened, send_tranche_filled
from monitoring.dashboard import Dashboard
from scanner_bridge import scanner_bridge_loop

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging() -> None:
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    # File handler with rotation
    fh = logging.handlers.RotatingFileHandler(
        config.LOG_FILE,
        maxBytes=config.LOG_MAX_BYTES,
        backupCount=config.LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    ))

    root.addHandler(fh)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# SQLite persistence
# ---------------------------------------------------------------------------

async def init_db(path: str) -> None:
    import aiosqlite
    async with aiosqlite.connect(path) as db:
        await db.execute("""
            CREATE TABLE IF NOT EXISTS analysis_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                symbol TEXT,
                phase TEXT,
                movement_type TEXT,
                pd_score REAL,
                confidence REAL,
                action TEXT,
                entry_price REAL,
                stop_loss REAL,
                targets TEXT,
                triggered_signals TEXT,
                momentum_passed INTEGER,
                momentum_score REAL
            )
        """)
        # Migration: add momentum columns to existing DBs
        for col, col_type in [("momentum_passed", "INTEGER"), ("momentum_score", "REAL")]:
            try:
                await db.execute(f"ALTER TABLE analysis_log ADD COLUMN {col} {col_type}")
            except Exception:
                pass  # column already exists
        await db.execute("""
            CREATE TABLE IF NOT EXISTS trade_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                symbol TEXT,
                entry REAL,
                exit REAL,
                stop_loss REAL,
                pnl_usd REAL,
                reason TEXT
            )
        """)
        await db.commit()


async def log_trade_exit(
    path: str,
    symbol: str,
    entry: float,
    exit_price: float,
    pnl: float,
    reason: str,
    stop_loss: float = 0.0,
) -> None:
    import aiosqlite
    async with aiosqlite.connect(path) as db:
        await db.execute(
            "INSERT INTO trade_log (timestamp, symbol, entry, exit, stop_loss, pnl_usd, reason) "
            "VALUES (?,?,?,?,?,?,?)",
            (
                datetime.now(timezone.utc).isoformat(),
                symbol, entry, exit_price, stop_loss, pnl, reason,
            ),
        )
        await db.commit()


async def log_analysis(path: str, r: AnalysisResult, momentum_passed: bool = False, momentum_score: float = 0.0) -> None:
    import aiosqlite
    import json
    async with aiosqlite.connect(path) as db:
        await db.execute(
            """INSERT INTO analysis_log
               (timestamp, symbol, phase, movement_type, pd_score, confidence,
                action, entry_price, stop_loss, targets, triggered_signals,
                momentum_passed, momentum_score)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                r.timestamp.isoformat(),
                r.symbol,
                r.current_phase.name,
                r.movement_type.value,
                r.pd_score,
                r.overall_confidence,
                r.recommended_action,
                r.entry_price,
                r.stop_loss,
                json.dumps(r.targets) if r.targets else None,
                json.dumps(r.triggered_signals[:20]),
                int(momentum_passed),
                momentum_score,
            ),
        )
        await db.commit()


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

class Orchestrator:
    def __init__(self, capital: float = 10_000.0):
        self.fetcher = BinanceFetcher()
        self.risk = RiskManager(capital)
        self.short_exec: ShortExecutor | None = None   # set after session created
        self.exit_mgr = ExitManager(self.risk)
        self.dashboard = Dashboard()
        self._phase_detectors: dict[str, PhaseDetector] = {}
        self._session: aiohttp.ClientSession | None = None
        self._btc_price_ref: float = 0.0
        self._last_analyze: dict[str, float] = {}  # symbol → epoch of last _analyze() call
        # Pre-pump y post-pump analyzers (una instancia por Orchestrator, stateless)
        self._pre_pump_predictor = PrePumpPredictor()
        self._post_pump_analyzer = PostPumpAnalyzer()

    async def start(self) -> None:
        setup_logging()
        await init_db(config.DB_PATH)

        self._session = aiohttp.ClientSession()
        self.short_exec = ShortExecutor(self.risk, self._session)

        self.fetcher.add_callback(self._on_tick)
        self.fetcher.add_sentinel_callback(self._sentinel_check)
        await self.fetcher.start()

        # BUG-14: re-register positions that were open when bot last stopped
        await self._reconcile_positions()

        logger.info("Orchestrator started. Detection-only: %s, Testnet: %s",
                    config.DETECTION_ONLY, config.USE_TESTNET)

        # BUG-11: give WebSocket 3s to confirm subscriptions before first market data fetch.
        # stores dict is populated asynchronously; without this delay it would be empty.
        await asyncio.sleep(3)
        seed = list(self.fetcher.stores.keys()) or config.DEFAULT_WATCHLIST
        await market_cache.refresh(self._session, seed)
        await refresh_social_cache(self._session, seed)

        # Run dashboard and data ingestion concurrently
        await asyncio.gather(
            self.dashboard.start(),
            self._price_feed_loop(),
            self._market_data_loop(),
            self._social_data_loop(),
            scanner_bridge_loop(self.fetcher, interval_minutes=30),
        )

    async def stop(self) -> None:
        self.dashboard.stop()
        await self.fetcher.stop()
        if self._session:
            await self._session.close()

    # ------------------------------------------------------------------
    # Tick handler (called synchronously from fetcher callback)
    # ------------------------------------------------------------------

    def _on_tick(self, symbol: str, event_type: str, data) -> None:
        if event_type == "kline" and isinstance(data, Kline) and data.is_closed:
            self._last_analyze[symbol] = time.time()  # reset sentinel cooldown on kline close
            asyncio.create_task(self._analyze(symbol))

        # Update exit manager on every price tick
        if event_type in ("book_ticker", "kline"):
            price = getattr(data, "close", None) or getattr(data, "bid_price", None)
            if price:
                actions = self.exit_mgr.on_price_update(symbol, price)
                for act in actions:
                    self.dashboard.log_signal(act)
                    asyncio.create_task(self._handle_exit_action(symbol, act))

    async def _reconcile_positions(self) -> None:
        """
        BUG-14: Re-register any positions that were open when the bot last stopped.
        Reads trade_log rows where exit IS NULL and reconstructs ExitState so that
        the exit manager resumes monitoring them.
        """
        import aiosqlite
        try:
            async with aiosqlite.connect(config.DB_PATH) as db:
                async with db.execute(
                    "SELECT symbol, entry, stop_loss FROM trade_log WHERE exit IS NULL ORDER BY timestamp DESC"
                ) as cursor:
                    rows = await cursor.fetchall()
        except Exception:
            logger.debug("reconcile_positions: trade_log not readable yet")
            return

        if not rows:
            return

        # Deduplicate — keep only the most recent open position per symbol
        seen: set[str] = set()
        for row in rows:
            symbol, entry, stop = row[0], row[1], row[2] or 0.0
            if symbol in seen or not entry:
                continue
            seen.add(symbol)
            pos = ShortPosition(
                symbol=symbol,
                entry_price=float(entry),
                stop_loss=float(stop) if stop else float(entry) * (1 + config.SHORT_STOP_LOSS_PCT),
                targets=[],
                position_size_usd=self.risk.state.total_capital * config.MAX_POSITION_SIZE_PCT,
                order_id="RECOVERED_" + symbol,
            )
            if self.exit_mgr.get_state(symbol) is None:
                self.exit_mgr.register(pos)
                self.risk.on_position_opened()
                logger.info("[RECONCILE] Re-registered open position for %s @ %.6f", symbol, entry)

        if seen:
            logger.warning("Reconciled %d open position(s) from previous session: %s", len(seen), sorted(seen))

    async def _price_feed_loop(self) -> None:
        """Keep the event loop alive; actual work is done via callbacks."""
        while True:
            await asyncio.sleep(1)

    async def _market_data_loop(self) -> None:
        """Periodically refresh CoinGecko market cap and sector correlation data."""
        while True:
            await asyncio.sleep(60)   # check every minute; cache TTL controls actual refresh
            if self._session:
                await market_cache.refresh(
                    self._session, list(self.fetcher.stores.keys())
                )

    async def _social_data_loop(self) -> None:
        """Periodically refresh CryptoPanic news cache (or RSS fallback)."""
        while True:
            await asyncio.sleep(60)   # check every minute; cache TTL controls actual refresh
            if self._session:
                await refresh_social_cache(
                    self._session, list(self.fetcher.stores.keys())
                )

    # ------------------------------------------------------------------
    # Sentinel — ultralight anomaly detector (called every ~100ms per symbol)
    # ------------------------------------------------------------------

    def _sentinel_check(self, symbol: str, ob: OrderBook) -> None:
        """
        Called synchronously from _dispatch() on every orderbook snapshot (~100ms).
        Evaluates 3 float comparisons. Triggers _analyze() if any anomaly detected.

        Anti-spam: minimum 5s between sentinel-triggered analyses per symbol.
        Kline-close analyses (every 60s) are unaffected and always execute.
        """
        now = time.time()
        if now - self._last_analyze.get(symbol, 0.0) < 5.0:
            return  # cooldown active — skip

        store = self.fetcher.get_store(symbol)
        if store is None or len(store.orderbook_history) < 4:
            return  # not enough history yet

        snaps = list(store.orderbook_history)

        # Inline OBI: (bid_vol - ask_vol) / (bid_vol + ask_vol) over top 10 levels
        def _obi(s: OrderBook) -> float:
            bids = sum(q for _, q in s.bids[:10])
            asks = sum(q for _, q in s.asks[:10])
            total = bids + asks
            return (bids - asks) / total if total > 0 else 0.0

        # Condition 1 — OBI spike: buy pressure appearing in < 300ms
        obi_now  = _obi(snaps[-1])
        obi_3ago = _obi(snaps[-4])
        cond1 = abs(obi_now - obi_3ago) > 0.15

        # Condition 2 — Ask drain: asks swept > 8% in last 3 snapshots
        asks_now  = sum(q for _, q in snaps[-1].asks) + 1e-9
        asks_3ago = sum(q for _, q in snaps[-4].asks) + 1e-9
        cond2 = (asks_3ago - asks_now) / asks_3ago > 0.08

        # Condition 3 — Price velocity: > 0.5% move in last 5 seconds
        cond3 = False
        if snaps[-1].bids:
            price_now = snaps[-1].bids[0][0]
            cutoff    = now - 5.0
            for snap in reversed(snaps[:-1]):
                if snap.timestamp <= cutoff:
                    if snap.bids:
                        price_then = snap.bids[0][0]
                        cond3 = abs(price_now - price_then) / (price_then + 1e-9) > 0.005
                    break

        if cond1 or cond2 or cond3:
            self._last_analyze[symbol] = now
            logger.debug(
                "[SENTINEL] %s → analyze triggered (OBI_spike=%s ask_drain=%s vel=%s)",
                symbol, cond1, cond2, cond3,
            )
            asyncio.create_task(self._analyze(symbol))

    # ------------------------------------------------------------------
    # Analysis pipeline
    # ------------------------------------------------------------------

    async def _analyze(self, symbol: str) -> None:
        try:
            await self._analyze_inner(symbol)
        except Exception:
            logger.exception("[ANALYZE ERROR] %s", symbol)

    async def _analyze_inner(self, symbol: str) -> None:
        # BUG-06: BTCUSDT is a reference ticker only — skip full analysis pipeline
        if symbol == "BTCUSDT":
            return

        store = self.fetcher.get_store(symbol)
        if store is None or len(store.klines_1m) < 40:
            return

        klines_1m = list(store.klines_1m)
        klines_5m = list(store.klines_5m)
        trades = list(store.trades)
        ob = store.orderbook
        ob_history = list(store.orderbook_history)

        if not ob:
            return

        # Volume baseline
        avg_vol = sum(k.volume for k in klines_1m[:-1]) / max(len(klines_1m) - 1, 1)

        # Sub-analyses
        vol_result = analyze_volume(klines_1m, trades, avg_vol)
        ob_result = analyze_orderbook(ob, ob_history)

        # --- Momentum Filter ---
        df_1m = pd.DataFrame([{
            "open":   k.open,
            "high":   k.high,
            "low":    k.low,
            "close":  k.close,
            "volume": k.volume
        } for k in klines_1m])

        ob_dict = {"bids": ob.bids, "asks": ob.asks}

        if len(df_1m) >= 40:
            passed, score = run_momentum_filter(df_1m, ob_dict)
        else:
            passed, score = False, 0.0
        # --- Fin Momentum Filter ---

        # Social + on-chain (async, best-effort)
        social = await fetch_social(self._session, symbol)
        contract_info = await market_cache.get_contract_address(self._session, symbol)
        onchain = await fetch_onchain(self._session, symbol, contract_info)

        # Phase detection (stateful per symbol)
        # Limpiar detectores de símbolos que ya no están en la watchlist
        active = self.fetcher.stores.keys()
        stale = [s for s in self._phase_detectors if s not in active]
        for s in stale:
            del self._phase_detectors[s]

        if symbol not in self._phase_detectors:
            self._phase_detectors[symbol] = PhaseDetector(symbol)
        detector = self._phase_detectors[symbol]
        phase_result = detector.update(
            klines_1m=klines_1m,
            klines_5m=klines_5m,
            vol_result=vol_result,
            ob_result=ob_result,
            social_mention_spike_pct=social.mention_spike_pct,
            funding_rate=store.funding_rate or 0.0,
            oi_history=list(store.oi_history),
        )

        # ------------------------------------------------------------------
        # Pre-pump prediction (siempre, para todas las fases)
        # ------------------------------------------------------------------
        try:
            pre_pump_result = self._pre_pump_predictor.analyze(symbol, store)
            if pre_pump_result.score >= 50:
                logger.debug(
                    "[PRE-PUMP] %s score=%.0f label=%s signals=%d",
                    symbol, pre_pump_result.score,
                    pre_pump_result.label, pre_pump_result.n_signals_active,
                )
        except Exception as _pp_err:
            logger.debug("[PRE-PUMP] %s error: %s", symbol, _pp_err)
            pre_pump_result = None

        # ------------------------------------------------------------------
        # Post-pump analysis (solo en fases post-pump relevantes)
        # ------------------------------------------------------------------
        post_pump_result = None
        _post_pump_phases = (
            MarketPhase.PUMP,
            MarketPhase.DISTRIBUTION,
            MarketPhase.DUMP,
        )
        try:
            if phase_result.phase in _post_pump_phases and len(klines_1m) >= 20:
                post_pump_result = self._post_pump_analyzer.analyze(
                    symbol        = symbol,
                    klines        = klines_1m,
                    current_price = klines_1m[-1].close,
                    phase_result  = phase_result,
                )
                if post_pump_result.has_data and post_pump_result.wyckoff.detected != "NONE":
                    logger.debug(
                        "[POST-PUMP] %s wyckoff=%s conf=%.0f%% echo=%.0f%%",
                        symbol,
                        post_pump_result.wyckoff.detected,
                        post_pump_result.wyckoff.confidence * 100,
                        post_pump_result.echo.probability * 100,
                    )
            elif phase_result.price_from_peak_pct < -5.0:
                # Análisis estimado: precio ya bajó del pico pero sin klines suficientes
                post_pump_result = self._post_pump_analyzer.analyze_estimated(
                    symbol                  = symbol,
                    current_price           = klines_1m[-1].close,
                    price_from_ignition_pct = phase_result.price_from_ignition_pct,
                    price_from_peak_pct     = phase_result.price_from_peak_pct,
                    phase_name              = phase_result.phase.name,
                )
        except Exception as _ppa_err:
            logger.debug("[POST-PUMP] %s error: %s", symbol, _ppa_err)

        # Market context
        btc_store = self.fetcher.get_store("BTCUSDT")
        btc_moving = False
        if btc_store and btc_store.klines_5m:
            btc_ks = list(btc_store.klines_5m)[-3:]
            if btc_ks:
                btc_chg = abs(btc_ks[-1].close - btc_ks[0].close) / (btc_ks[0].close + 1e-9)
                btc_moving = btc_chg > 0.01  # BTC moved >1% in last 15 min

        # Market cap and sector data from CoinGecko cache
        market_cap_usd = market_cache.get_market_cap(symbol)
        sector_also_moving = market_cache.is_sector_moving(symbol)

        # Classification
        current_price = klines_1m[-1].close
        class_result = classify_movement(
            symbol=symbol,
            phase_result=phase_result,
            vol_result=vol_result,
            ob_result=ob_result,
            social=social,
            onchain=onchain,
            market_cap_usd=market_cap_usd,
            btc_also_moving=btc_moving,
            sector_also_moving=sector_also_moving,
        )

        # Final score
        result = score_pattern(
            symbol=symbol,
            current_price=current_price,
            phase_result=phase_result,
            class_result=class_result,
            vol_result=vol_result,
            ob_result=ob_result,
            social=social,
            onchain=onchain,
            pre_pump_result  = pre_pump_result,
            post_pump_result = post_pump_result,
        )

        # Update dashboard
        self.dashboard.update_result(result)

        # Log notable signals
        notable = (
            result.recommended_action not in ("WATCH", "AVOID")
            or result.overall_confidence > 0.35
            or result.pd_score < -20
            or result.current_phase in (MarketPhase.DISTRIBUTION, MarketPhase.DUMP)
        )
        if notable:
            sig_summary = " | ".join(result.triggered_signals[:3])
            self.dashboard.log_signal(
                f"{symbol} → {result.recommended_action} ({sig_summary}) "
                f"[momentum={'✓' if passed else '✗'} {score:.2f}]"
            )

        # Persist to DB
        asyncio.create_task(log_analysis(config.DB_PATH, result, passed, score))

        # Override: momentum_filter uses LONG signals (ATR compression, Gann slope up,
        # liquidity imbalance buy-side). These never fire during a DUMP — which is exactly
        # when we want to enter a short. Do not block SHORT entries with a LONG filter.
        if result.recommended_action in ("SHORT_NOW", "PREPARE_SHORT"):
            passed = True

        # Alerts for high-confidence P&D — BUG-07: include WATCH_PD and PREPARE_SHORT
        if (
            result.recommended_action in ("SHORT_NOW", "PREPARE_SHORT", "WATCH_PD")
            and result.overall_confidence >= config.ALERT_MIN_CONFIDENCE
        ):
            asyncio.create_task(send_pd_detected(self._session, result))

        # Execution
        if not config.DETECTION_ONLY and self.short_exec:
            if not passed:
                logger.info(
                    "Momentum filter blocked short for %s (score=%.2f)", symbol, score
                )
            else:
                pos = await self.short_exec.execute_short(result)
                if pos:
                    self.exit_mgr.register(pos)
                    self.dashboard.update_position(self.exit_mgr.get_state(symbol))
                    asyncio.create_task(send_short_opened(self._session, pos))
        elif config.DETECTION_ONLY and result.recommended_action == "SHORT_NOW":
            if not passed:
                logger.info(
                    "Momentum filter blocked short for %s (score=%.2f)", symbol, score
                )
            elif result.entry_price and result.stop_loss and result.targets:
                size_pct = result.position_size_pct or config.MAX_POSITION_SIZE_PCT * 0.5
                position_usd = self.risk.state.total_capital * size_pct
                sim_pos = ShortPosition(
                    symbol=result.symbol,
                    entry_price=result.entry_price,
                    stop_loss=result.stop_loss,
                    targets=result.targets,
                    position_size_usd=position_usd,
                    order_id="SIM_" + result.symbol,
                )
                if self.exit_mgr.get_state(result.symbol) is None:   # BUG-08
                    self.exit_mgr.register(sim_pos)
                    self.risk.on_position_opened()
                    self.dashboard.update_position(self.exit_mgr.get_state(result.symbol))
                logger.info("[SIMULATED] Short registered: %s @ %.6f | Size: $%.2f",
                            result.symbol, result.entry_price, position_usd)

    async def _handle_exit_action(self, symbol: str, action: str) -> None:
        """Handle alerts from exit manager (tranche fills, stops)."""
        state = self.exit_mgr.get_state(symbol)
        if state:
            self.dashboard.update_position(state)

            # BUG-03: send tranche alert when a tranche fills
            if "FILLED" in action and self._session:
                # Find the most recently filled tranche
                filled = [t for t in state.tranches if t.filled and t.fill_price is not None]
                if filled:
                    most_recent = max(filled, key=lambda t: t.fill_time or datetime.min)
                    asyncio.create_task(send_tranche_filled(
                        self._session,
                        symbol,
                        most_recent.index + 1,
                        most_recent.fill_price,
                        most_recent.pnl_usd,
                        state.total_pnl(),
                    ))

            if state.closed:
                self.dashboard.remove_position(symbol)
                # MISSING feature: write trade exit to DB
                pos = state.position
                last_filled = next(
                    (t for t in reversed(state.tranches) if t.filled and t.fill_price),
                    None,
                )
                exit_price = last_filled.fill_price if last_filled else pos.entry_price
                asyncio.create_task(log_trade_exit(
                    config.DB_PATH,
                    symbol,
                    pos.entry_price,
                    exit_price,
                    state.total_pnl(),
                    "CLOSED",
                    stop_loss=pos.stop_loss,
                ))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

async def main() -> None:
    capital = float(os.getenv("INITIAL_CAPITAL", "10000"))
    orch = Orchestrator(capital=capital)
    try:
        await orch.start()
    except KeyboardInterrupt:
        logger.info("Shutting down...")
    finally:
        await orch.stop()


if __name__ == "__main__":
    asyncio.run(main())
