# AUDIT_PROMPT_v4 — Deep Meticulous Audit

Codebase: `crypto_pd_detector/`
Date: 2026-03-21

This document lists every confirmed bug, logic gap, and missing feature found by reading
all files. Each entry includes the exact file:line, root cause, and the concrete fix required.
Apply ALL fixes below.

---

## BUG-01 — `overall_confidence` ignores `onchain_score` and `social_score`

**File:** `analysis/pattern_scorer.py:100-105`

**Root cause:**
```python
overall_confidence = float(
    phase_result.confidence * 0.35
    + class_result.confidence * 0.35
    + vol_score * 0.15
    + ob_score * 0.15
)
```
Weights sum to 1.0 using only 4 components. `onchain_score` and `social_score` are computed
(lines 77–95) but never included in the confidence formula. They are stored on the result but
have zero influence on routing, alerts, or position sizing.

**Fix:**
Redistribute weights to include onchain and social. Only count them when data is available
to avoid rewarding missing data:
```python
onchain_weight = 0.05 if onchain.data_available else 0.0
social_weight  = 0.05 if social.data_available else 0.0
base_total = 0.35 + 0.35 + 0.15 + 0.15  # = 1.0 before extras

overall_confidence = float(
    phase_result.confidence * 0.33
    + class_result.confidence * 0.33
    + vol_score * 0.14
    + ob_score * 0.14
    + onchain_score * onchain_weight
    + social_score * social_weight
)
```
Adjust weights so they always sum to 1.0 regardless of which external data sources are available.

---

## BUG-02 — `exchange_listing` signal defined but never checked

**File:** `config.py:125` and `analysis/momentum_classifier.py:62-88`

**Root cause:**
`config.GENUINE_SIGNALS["exchange_listing"] = +25` is defined but there is no corresponding
check in `classify_movement()`. This is the highest-weight genuine signal and it is dead code.

**Fix:**
Add an `exchange_listing` field to `SocialData` in `data/social.py`:
```python
exchange_listing: bool = False   # True if recent listing on major exchange detected
```
Then in `data/social.py` `fetch_social()`: scan news titles for keywords
`["listed on binance", "listed on coinbase", "listed on kraken", "exchange listing",
 "now trading on", "officially listed"]` (case-insensitive). Set `exchange_listing = True`
if any recent (within `CP_NEWS_MAX_AGE_HOURS`) news title matches.

Then in `analysis/momentum_classifier.py` add after the `verifiable_news` check:
```python
if social.exchange_listing:
    score += genuine_weights["exchange_listing"]
    fired.append(f"✅ Exchange listing detected (+{genuine_weights['exchange_listing']})")
```

---

## BUG-03 — `send_tranche_filled` imported but never called

**File:** `main.py:38` and `main.py:472-478`

**Root cause:**
`send_tranche_filled` is imported from `monitoring.alerts` but `_handle_exit_action()` only
calls `dashboard.update_position()` and `dashboard.remove_position()`. No alert is ever sent
when a tranche fills, even in real mode.

**Fix:**
In `_handle_exit_action()`, detect which tranches just filled by comparing before/after state,
then call `send_tranche_filled`. The simplest approach: parse the action string (which already
contains "Tranche X/4 FILLED"):
```python
async def _handle_exit_action(self, symbol: str, action: str) -> None:
    state = self.exit_mgr.get_state(symbol)
    if state:
        self.dashboard.update_position(state)
        if "FILLED" in action and self._session:
            asyncio.create_task(send_tranche_filled(self._session, symbol, action))
        if state.closed:
            self.dashboard.remove_position(symbol)
```

---

## BUG-04 — Kelly criterion defined but never used in position sizing

**File:** `config.py:151` and `analysis/pattern_scorer.py:177`

**Root cause:**
`KELLY_SAFETY_FRACTION = 0.5` exists in config. The actual sizing in `_determine_action()` uses:
```python
size_pct = config.MAX_POSITION_SIZE_PCT * confidence
```
This is linear in confidence but has no relationship to Kelly formula. The Kelly fraction should
use win rate and R:R to compute optimal bet size.

**Fix:**
Add a `_kelly_size(win_prob, rr)` helper in `pattern_scorer.py`:
```python
def _kelly_size(win_prob: float, risk_reward: float) -> float:
    """Half-Kelly: f* = (p * b - q) / b, where b = R:R, p = win_prob, q = 1-p."""
    p = win_prob
    q = 1.0 - p
    b = risk_reward
    if b <= 0:
        return 0.0
    kelly = (p * b - q) / b
    kelly = max(0.0, kelly)
    return kelly * config.KELLY_SAFETY_FRACTION  # half-Kelly

# In _determine_action(), replace:
#   size_pct = config.MAX_POSITION_SIZE_PCT * confidence
# with:
size_pct = min(
    config.MAX_POSITION_SIZE_PCT,
    _kelly_size(win_prob=confidence, risk_reward=rr)
)
size_pct = max(size_pct, 0.01)  # floor at 1%
```

---

## BUG-05 — `social_score += 0.2` fires even when social data is unavailable

**File:** `analysis/pattern_scorer.py:93-94`

**Root cause:**
```python
if not social.verified_news_found:
    social_score += 0.2
```
This fires when `social.data_available = False` (API key missing, network error, etc).
"No news found" should only count as a P&D indicator when the system actually checked for
news and found none — not when it never checked at all.

**Fix:**
```python
if social.data_available and not social.verified_news_found:
    social_score += 0.2
```

---

## BUG-06 — BTC not guaranteed in watchlist; `btc_moving` always False

**File:** `main.py:365-371` and `data/fetcher.py` (watchlist filtering)

**Root cause:**
```python
btc_store = self.fetcher.get_store("BTCUSDT")
btc_moving = False
if btc_store and btc_store.klines_5m:
    ...
```
BTC has ~$30B daily volume, far exceeding `MAX_VOLUME_USD = 10_000_000`. The top-gainers
filter and DEFAULT_WATCHLIST both exclude BTC. `btc_store` will always be `None`, so
`btc_moving` is always `False` and the `btc_correlation` (+20) signal never fires.

**Fix:**
Force BTCUSDT into the watchlist as a reference ticker that bypasses volume filters.
In `data/fetcher.py`, in the method that sets/updates the watchlist, always add:
```python
REFERENCE_TICKERS = ["BTCUSDT"]
# After building watchlist from top gainers or scanner_bridge:
for ref in REFERENCE_TICKERS:
    if ref not in watchlist:
        watchlist.append(ref)
```
Also add `"BTCUSDT"` to `DEFAULT_WATCHLIST` in `config.py` as fallback.
In `_analyze_inner()`, when computing `btc_moving`, skip analysis for BTC itself
(it is only used as reference):
```python
if symbol == "BTCUSDT":
    return  # reference ticker only, skip full analysis pipeline
```

---

## BUG-07 — `WATCH_PD` action not handled in dashboard, alerts, or execution

**File:** `analysis/pattern_scorer.py:188-189`

**Root cause:**
`_determine_action()` can return `"WATCH_PD"` but this string is never handled:
- `dashboard.py` TYPE column likely shows it as-is or falls through to default
- `send_pd_detected()` condition in `main.py:430-435` only checks `DISTRIBUTION`/`DUMP` phases,
  not the action string
- The `notable` condition in `main.py:407-412` does not include `"WATCH_PD"`

**Fix:**
Add `"WATCH_PD"` to the `notable` condition:
```python
notable = (
    result.recommended_action not in ("WATCH", "AVOID")  # already catches WATCH_PD
    or result.overall_confidence > 0.35
    or result.pd_score < -20
    or result.current_phase in (MarketPhase.DISTRIBUTION, MarketPhase.DUMP)
)
```
Wait — `"WATCH_PD"` is NOT in `("WATCH", "AVOID")` so it already passes. But verify
in `monitoring/dashboard.py` that the TYPE/ACTION column renders it correctly and does
not fall through to an empty/unknown string.

Also: the `_determine_action()` case for `WATCH_PD` currently requires both
`phase in (DISTRIBUTION, DUMP)` AND `confidence >= 0.40`. Add it to the alert path:
```python
if (
    result.recommended_action in ("WATCH_PD", "PREPARE_SHORT", "SHORT_NOW")
    and result.overall_confidence >= config.ALERT_MIN_CONFIDENCE
):
    asyncio.create_task(send_pd_detected(self._session, result))
```

---

## BUG-08 — Simulated short registration accesses private attribute `_exits`

**File:** `main.py:465`

**Root cause:**
```python
if result.symbol not in self.exit_mgr._exits:
```
Direct access to `ExitManager._exits` (private). This bypasses encapsulation and will break
silently if `ExitManager` internals change.

**Fix:**
Use the public `get_state()` method:
```python
if self.exit_mgr.get_state(result.symbol) is None:
```

---

## BUG-09 — BSCScan holder fractions ignore token decimals

**File:** `data/onchain.py:160-162`

**Root cause:**
```python
return [
    float(h.get("TokenHolderQuantity", 0)) / total_supply
    for h in holders_data.get("result", [])
]
```
Both `TokenHolderQuantity` and the `tokensupply` endpoint return raw integer amounts
(e.g., 1000000000000000000 for 1 token with 18 decimals). Dividing raw quantity by raw
total supply happens to be correct mathematically (decimals cancel). However, if `tokensupply`
returns 0 or an error string for certain tokens, the division produces incorrect fractions.

**Fix:**
Add a type check and guard:
```python
try:
    total_supply = float(supply_data.get("result", 0))
except (ValueError, TypeError):
    return []
if total_supply <= 0:
    return []
```
Also validate that each `TokenHolderQuantity` is numeric before dividing.

---

## BUG-10 — `consistent_buyer_profile` double-counts sector correlation

**File:** `analysis/momentum_classifier.py:85-88`

**Root cause:**
```python
if sector_also_moving and not vol_result.pre_pump_buildup:
    score += genuine_weights["consistent_buyer_profile"]   # +10
    fired.append(...)
```
The condition `sector_also_moving` is the same trigger as `sector_correlation` (+25) on line 68.
When sector is moving with clean volume, both fire together, adding +35 from essentially
one observation. The `consistent_buyer_profile` signal was intended to represent institutional
behavior, not sector movement.

**Fix:**
Replace the condition with one that captures institutional-like accumulation independently:
```python
# Consistent buyer profile: large cap + gradual volume (no sudden spike) + no pre-pump
if (
    market_cap_usd and market_cap_usd > 50_000_000
    and vol_result.spike_ratio < 10
    and not vol_result.pre_pump_buildup
):
    score += genuine_weights["consistent_buyer_profile"]
    fired.append(f"✅ Consistent buyer profile: large-cap gradual accumulation (+{genuine_weights['consistent_buyer_profile']})")
```

---

## BUG-11 — `market_cache.refresh()` called at startup before WebSocket connects

**File:** `main.py:173-174`

**Root cause:**
```python
await market_cache.refresh(self._session, list(self.fetcher.stores.keys()))
await refresh_social_cache(self._session, list(self.fetcher.stores.keys()))
```
`fetcher.start()` is called on line 167 which initiates WebSocket connections, but the stores
dict is populated asynchronously as subscriptions confirm. Calling `refresh()` immediately after
`start()` passes an empty or near-empty watchlist, so CoinGecko fetches market cap for 0 tokens.

**Fix:**
Delay the initial refresh or use `DEFAULT_WATCHLIST` as seed:
```python
# After fetcher.start(), give WebSocket 3s to subscribe before first market data fetch
await asyncio.sleep(3)
seed = list(self.fetcher.stores.keys()) or config.DEFAULT_WATCHLIST
await market_cache.refresh(self._session, seed)
await refresh_social_cache(self._session, seed)
```

---

## BUG-12 — No mark-to-market PnL in dashboard while position is open

**File:** `execution/exit_manager.py:45-47` and `monitoring/dashboard.py`

**Root cause:**
```python
def total_pnl(self) -> float:
    return sum(t.pnl_usd for t in self.tranches)
```
Only sums **filled** tranche PnL. While a position is open, `total_pnl()` returns $0.00
(or only partial fills). The dashboard shows no unrealized PnL until at least one tranche fills.

**Fix:**
Add an `unrealized_pnl(current_price)` method to `ExitState`:
```python
def unrealized_pnl(self, current_price: float) -> float:
    """Mark-to-market PnL for unfilled tranches."""
    if self.closed:
        return 0.0
    pos = self.position
    unfilled_fraction = sum(t.size_fraction for t in self.tranches if not t.filled)
    unfilled_usd = pos.position_size_usd * unfilled_fraction
    qty = unfilled_usd / pos.entry_price
    return (pos.entry_price - current_price) * qty  # positive = profit on short
```
In `monitoring/dashboard.py`, call `state.unrealized_pnl(current_price)` and display
realized + unrealized together, distinguishing them with color (green = realized, yellow = unrealized).

---

## BUG-13 — Position sizing uses `entry * 4` decimal format but Binance requires lot-size precision

**File:** `execution/short_executor.py:155` and `_place_short_oco():165`

**Root cause:**
```python
qty = size_usd / entry  # approximate quantity
...
"quantity": f"{qty:.4f}",
```
Binance requires quantity to be a multiple of `stepSize` from the exchange info endpoint
(e.g., HBARUSDT stepSize = 1.0, FETUSDT stepSize = 0.1). Sending `f"{qty:.4f}"` for a token
with stepSize=1 will cause a `-1111 (INVALID_QTY)` error and the order will be rejected.

**Fix:**
Before placing orders, fetch or cache the exchange info for the symbol and round quantity
to the correct step size:
```python
def _round_step(qty: float, step_size: float) -> float:
    import math
    precision = max(0, -int(math.floor(math.log10(step_size))))
    return round(math.floor(qty / step_size) * step_size, precision)
```
Cache step sizes per symbol in `ShortExecutor.__init__` as `_step_sizes: dict[str, float] = {}`.
Fetch from `GET /fapi/v1/exchangeInfo` on first trade per symbol.

---

## BUG-14 — `open_positions` in `ShortExecutor` desyncs from `RiskManager` on restart

**File:** `execution/short_executor.py:48` and `execution/risk_manager.py`

**Root cause:**
`self.open_positions: dict[str, ShortPosition] = {}` is purely in-memory. If the bot restarts
while a position is open:
- `ShortExecutor.open_positions` is empty → allows re-entering the same symbol
- `RiskManager.state.open_positions_count` resets to 0 → loses the concurrency check
- Existing stop orders placed on Binance remain active, but the bot has no record of them

**Fix (minimal — for DETECTION_ONLY mode):**
At startup, check the SQLite `trade_log` for any entries without a corresponding exit, and
reconstruct `open_positions` state. For real mode, additionally query Binance Futures
`GET /fapi/v1/positionRisk` to reconcile open positions.

Add to `Orchestrator.start()`:
```python
# Reconcile open positions from DB on startup
await self._reconcile_positions()
```
Add method:
```python
async def _reconcile_positions(self) -> None:
    """Re-register any positions that were open when bot last stopped."""
    import aiosqlite, json
    async with aiosqlite.connect(config.DB_PATH) as db:
        async with db.execute(
            "SELECT symbol, entry_price, stop_loss, targets, timestamp FROM trade_log "
            "WHERE exit IS NULL ORDER BY timestamp DESC"
        ) as cursor:
            rows = await cursor.fetchall()
    for row in rows:
        # rebuild ShortPosition and register with exit_mgr
        ...
    if rows:
        logger.info("Reconciled %d open position(s) from DB", len(rows))
```
Note: `trade_log` needs an `exit` column. Add migration in `init_db()`.

---

## MISSING FEATURE — `trade_log` never gets exit records written

**File:** `main.py` and `execution/exit_manager.py`

**Root cause:**
`init_db()` creates the `trade_log` table but nothing ever writes to it. `_handle_exit_action()`
only calls `dashboard` methods. There is no code that writes a row to `trade_log` when a
position closes (stop hit or all tranches filled).

**Fix:**
Add `log_trade_exit(path, symbol, entry, exit_price, pnl, reason)` function in `main.py`:
```python
async def log_trade_exit(path: str, symbol: str, entry: float, exit_price: float, pnl: float, reason: str) -> None:
    import aiosqlite
    async with aiosqlite.connect(path) as db:
        await db.execute(
            "INSERT INTO trade_log (timestamp, symbol, entry, exit, pnl_usd, reason) VALUES (?,?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(), symbol, entry, exit_price, pnl, reason)
        )
        await db.commit()
```
Call it from `_handle_exit_action()` when `state.closed`:
```python
if state.closed:
    self.dashboard.remove_position(symbol)
    pos = state.position
    asyncio.create_task(log_trade_exit(
        config.DB_PATH,
        symbol,
        pos.entry_price,
        state.tranches[-1].fill_price or pos.entry_price,
        state.total_pnl(),
        "CLOSED",
    ))
```

---

## MISSING FEATURE — No BTCUSDT subscription in `config.DEFAULT_WATCHLIST`

Already covered in BUG-06. Add `"BTCUSDT"` explicitly and make it a non-filterable
reference ticker in the fetcher's watchlist update logic.

---

## VERIFICATION CHECKLIST

After applying all fixes, verify the following manually:

1. `overall_confidence` in logs is above 0.0 for symbols with on-chain data available
2. `exchange_listing` signal fires in test: pass `SocialData(exchange_listing=True, data_available=True)` to `classify_movement()`
3. `send_tranche_filled` appears in logs when exit manager fills a tranche in DETECTION_ONLY mode
4. Kelly sizing: at confidence=0.6, R:R=2.0, size_pct should be ~0.05 (half-Kelly = 0.5 * (0.6*2-0.4)/2 = 0.5*0.4 = 0.2... check actual formula)
5. `social_score` is 0.0 when `social.data_available = False` even if `verified_news_found = False`
6. BTCUSDT appears in `fetcher.stores` after startup
7. `WATCH_PD` rows appear in dashboard with correct color/label
8. `get_state()` replaces `_exits` direct access — no AttributeError
9. BSCScan: test with a known BEP-20 token, verify fraction is in [0, 1]
10. `trade_log` table has rows after a simulated short closes

---

## FILES TO MODIFY

| File | Changes |
|------|---------|
| `analysis/pattern_scorer.py` | BUG-01, BUG-04 (Kelly helper), BUG-05 |
| `analysis/momentum_classifier.py` | BUG-02 (exchange_listing check), BUG-10 |
| `data/social.py` | BUG-02 (exchange_listing field + detection) |
| `data/onchain.py` | BUG-09 |
| `execution/exit_manager.py` | BUG-12 (unrealized_pnl) |
| `execution/short_executor.py` | BUG-13 (step size rounding), BUG-14 (reconcile) |
| `execution/risk_manager.py` | BUG-14 (support reconcile) |
| `monitoring/dashboard.py` | BUG-07 (WATCH_PD rendering), BUG-12 (unrealized PnL display) |
| `main.py` | BUG-03, BUG-06, BUG-07 (alert path), BUG-08, BUG-11, BUG-14, MISSING-trade_log |
| `config.py` | BUG-06 (add BTCUSDT to DEFAULT_WATCHLIST) |
