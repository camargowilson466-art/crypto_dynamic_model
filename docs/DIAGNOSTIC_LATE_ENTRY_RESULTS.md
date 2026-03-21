# AUDIT RESULTS — Late Entry (Longs & Shorts)
## Generated from DIAGNOSTIC_LATE_ENTRY.md
## Files read: live_mode.py, risk_engine.py, paper_trader.py, momentum_scanner.py

---

## CRITICAL FINDING (unlisted — discovered during audit)

### E0. `streak` IS NEVER SET IN `analyze_symbol` — ALL LONGS PERMANENTLY BLOCKED

```
[CRITICAL — NOT IN ORIGINAL PROMPT]
File: crypto_dynamic_model/scanner/momentum_scanner.py:1678-1722
```

`analyze_symbol` returns a dict with ~35 keys. `"streak"` is **not one of them**.

In `evaluate_entry` (risk_engine.py:276):
```python
streak = int(scanner_row.get("streak", 0))   # → always 0
```

In the MIN_STREAK check (risk_engine.py:298):
```python
if not is_jenkins_direct and streak < MIN_STREAK:   # 0 < 2 → True
    return self._reject(f"Streak {streak} < {MIN_STREAK} minimo")
```

**Result: every single LONG signal from `top20_rescan_thread` is rejected immediately
with "Streak 0 < 2 minimo". The bot has NEVER opened a long from the top20 rescan path.**

The only way a LONG entry is ever approved is via the `is_jenkins_direct` bypass:
```python
is_jenkins_direct = (
    fuerza_v    >= 2.5    # JENKINS_DIRECT_ENTRY_FUERZA
    and score   >= 25     # JENKINS_DIRECT_ENTRY_SCORE
    and not vol_decaying
    and mom_dir not in ("COLAPSANDO", "BAJANDO")
)
```
This requires Jenkins metrics (`fuerza_v`) from `calculate_jenkins_metrics()` inside
`analyze_symbol`. If `_JENKINS_AVAILABLE` is False (import failed), `jenkins=None` and
`fuerza_v = row.get("fuerza_v", 0.0)` → 0.0 → `is_jenkins_direct` is always False.

For SHORTS via `_route_reversal_shorts` (live_mode.py:187):
```python
short_row.setdefault("streak", MIN_STREAK)   # hardcoded to 2 → bypasses check
```
Shorts are force-approved for the streak check. Only longs are broken.

**Fix: In `update_top20`, carry forward streak from the previous row, OR track streak
in `LiveRankingState` as a separate `{symbol: int}` dict that persists across rescans
and increments when the same symbol has a qualifying signal two consecutive scans.**

---

## ROOT CAUSES — LONGS

### L1. First scan delayed 60 seconds

```
[CONFIRMED]
File: crypto_dynamic_model/scanner/live_mode.py:998
Code: stop_event.wait(timeout=TOP20_RESCAN_INTERVAL)   # TOP20_RESCAN_INTERVAL = 60
Delay: 60 seconds minimum before first long evaluation
Fix: Change to stop_event.wait(timeout=5) for the first iteration only, then use
     the full interval for subsequent iterations (use a first_run flag).
```

### L2. MIN_STREAK = 2 adds another full cycle

```
[CONFIRMED — but MOOT due to E0]
File: crypto_dynamic_model/trading/risk_engine.py:89, 298
Code:
  MIN_STREAK = 2
  if not is_jenkins_direct and streak < MIN_STREAK:
      return self._reject(f"Streak {streak} < {MIN_STREAK} minimo")
Delay: Would add +60s (one extra scan cycle) IF streak were tracked.
       Currently irrelevant because streak is always 0 (see E0).
Fix: Fix E0 first. Then MIN_STREAK=2 becomes meaningful. Optionally lower to 1
     for faster first entries if E0 is fixed.
```

### L3. Entry price stale by up to 60 seconds

```
[CONFIRMED]
File: crypto_dynamic_model/trading/risk_engine.py:361
      crypto_dynamic_model/scanner/momentum_scanner.py:1545, 1680
Code:
  # In analyze_symbol:
  current_price = float(metrics["price_arr"][-1])   # last candle close from OHLCV
  return {"price": current_price, ...}

  # In evaluate_entry:
  price = float(scanner_row.get("price", 0.0))       # same stale value
  levels = self._calculate_levels(price, atr, ...)   # SL/TP based on stale price

  # price_updater_thread updates s.ranking[row]["price"] every 5s
  # but does NOT call process_signal
Delay: Up to 60s (scan cycle duration). In fast markets, this means entry at a
       price that is already 2-5% away from current.
Fix: After process_signal approves an entry, fetch a fresh ticker price
     (exchange.fetch_ticker) and substitute it into eval_r["entry"] before
     constructing the Trade object. Or: pass the live price from s.ranking
     into the rescan loop using the price already updated by price_updater_thread.
```

### L4. MAX_VAR24H_LONG = 8.0 blocks fast movers

```
[CONFIRMED]
File: crypto_dynamic_model/trading/risk_engine.py:90, 312-313
Code:
  MAX_VAR24H_LONG = 8.0
  if direction == "LONG" and var_24h > MAX_VAR24H_LONG:
      return self._reject(f"var24h {var_24h:.1f}% > {MAX_VAR24H_LONG}% para LONG")
Delay: Structural. Combined with E0+L1+L2, a token pumping >8% in the first 2
       minutes will NEVER get a long entry.
Fix: Raise to 12.0 or 15.0 to allow entries on strong breakouts. Note that
     analyze_symbol already excludes var24h > VAR24H_EXCLUDE_THRESHOLD (default
     ~12%) at line 1530, so raising MAX_VAR24H_LONG to 12 closes the gap.
```

### L5. Blocking _fetch_df_1d calls after rescan, before process_signal

```
[CONFIRMED — serial, one call per symbol]
File: crypto_dynamic_model/scanner/live_mode.py:1041-1048
Code:
  for row in new_data[:20]:
      jens  = {"score": row.get("jens_score", 0.0)}
      df_1d = _fetch_df_1d(exchange, row["symbol"])   # blocking API call
      paper_trader.process_signal(row, jens, df=df_1d)
Delay: On cache miss (cold start or first 30 min per symbol): up to 500ms×20 = 10s
       serial delay before any process_signal call runs.
       After cache warms (30-min TTL): near-zero.
Fix: Parallelise _fetch_df_1d calls using ThreadPoolExecutor before the for-loop,
     or pre-warm the cache for all watched symbols at startup.
```

---

## ROOT CAUSES — SHORTS

### S1. Short evaluation only every 300 seconds

```
[CONFIRMED]
File: crypto_dynamic_model/scanner/live_mode.py:1128, 1160-1164
Code:
  stop_event.wait(timeout=FULL_RESCAN_INTERVAL)   # FULL_RESCAN_INTERVAL = 300
  ...
  if paper_trader is not None:
      _route_reversal_shorts(s, paper_trader, exchange)
Delay: First short evaluated at T+300s minimum. Subsequent shorts re-evaluated
       at most once every 5 minutes.
Fix: Move _route_reversal_shorts into top20_rescan_thread (60s cycle).
     Reversal candidates from s.ranking are already available there —
     no additional API calls needed, just add the MomDir + rev_score check.
```

### S2. Short entry price up to 5+ minutes stale

```
[CONFIRMED]
File: crypto_dynamic_model/scanner/live_mode.py:1147-1165
Code:
  # _collect_extremes_for_live runs AFTER _run_full_scan_silent (2-4 min)
  new_extremes = _collect_extremes_for_live(exchange, _active)
  ...
  s.reversal_extra = [r for r in new_extremes if ...]
  # Then immediately:
  _route_reversal_shorts(s, paper_trader, exchange)
  # short_row["price"] = price captured inside _collect_extremes_for_live
Delay: Price in short_row is from _collect_extremes_for_live ticker snapshot.
       The main ranking scan (_run_full_scan_silent) can take 2-4 minutes first.
       So the price can be 2-5 minutes stale by the time the entry is recorded.
Fix: In _route_reversal_shorts, fetch a fresh ticker price for each candidate
     before calling process_signal:
       live_price = exchange.fetch_ticker(sym).get("last", short_row["price"])
       short_row["price"] = live_price
     This adds ~1 API call per short candidate but ensures entry price is fresh.
```

### S3. Spot price used for futures entry

```
[CONFIRMED]
File: crypto_dynamic_model/scanner/live_mode.py:179-181
Code:
  short_row = dict(r)   # r comes from s.reversal_extra (spot ticker data)
  if sym.endswith("/USDT") and not sym.endswith("/USDT:USDT"):
      short_row["symbol"] = sym.replace("/USDT", "/USDT:USDT")
  # price stays as spot price — symbol converted to futures format
Delay: Not a timing delay, but a price error. During dumps, futures can trade
       at a discount to spot (negative basis). Entry price is wrong by 0.1-0.5%.
Fix: After converting symbol to /USDT:USDT format, fetch the futures price:
       fut_ticker = exchange.fetch_ticker(short_row["symbol"])
       short_row["price"] = float(fut_ticker.get("last", short_row["price"]))
```

### S4. MIN_VAR24H_SHORT = 8.0 is a late-confirmation filter by design

```
[CONFIRMED — by design]
File: crypto_dynamic_model/trading/risk_engine.py:91, 316-320
Code:
  MIN_VAR24H_SHORT = 8.0
  if direction == "SHORT":
      min_v24_short = MIN_VAR24H_SHORT_REVERSAL if is_reversal_sig else MIN_VAR24H_SHORT
      if var_24h < min_v24_short:
          return self._reject(f"var24h {var_24h:.1f}% < {min_v24_short:.1f}% para SHORT")
  # MIN_VAR24H_SHORT_REVERSAL = 5.0 for REVERSAL/EXHAUSTED signals
Delay: Structural — bot only confirms a short AFTER the pump has already reached
       5-8%. Combined with S1 (300s interval), the short entry is always late.
Fix: Lower MIN_VAR24H_SHORT_REVERSAL to 3.0 so early reversals qualify.
     Also move short routing to the 60s cycle (S1 fix) to act on the signal sooner.
```

### S5. reversal_extra only updated inside full_rescan_thread (300s)

```
[CONFIRMED]
File: crypto_dynamic_model/scanner/live_mode.py:1153-1158
Code:
  with s.lock:
      s.extreme_moves  = new_extremes
      s.reversal_extra = [
          r for r in new_extremes
          if r.get("mom_dir") not in ("ACELERANDO", "SUBIENDO", "?")
      ]
  # top20_rescan_thread NEVER writes to s.reversal_extra
Delay: Even if a token in the top 20 ranking shows reversal signals after
       a 60s rescan, no short is triggered until the next 300s cycle.
Fix: In top20_rescan_thread, after s.update_top20(new_data), call
     _route_reversal_shorts with s.ranking data (tokens with signal=EXHAUSTED,
     var_24h > MIN_VAR24H_SHORT_REVERSAL, mom_dir collapsing). This gives
     60s resolution for reversal shorts on already-watched tokens.
```

---

## ADDITIONAL AREAS

### A. process_signal runs AFTER all 20 symbols complete (serialized)

```
[CONFIRMED]
File: crypto_dynamic_model/scanner/live_mode.py:1010-1048
Code:
  new_data: list[dict] = []
  with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
      ...
      for future in as_completed(future_map):   # collects all futures first
          if result is not None:
              new_data.append(result)            # stored in list

  if new_data:
      s.update_top20(new_data)
      ...
      for row in new_data[:20]:                  # process_signal runs HERE
          df_1d = _fetch_df_1d(exchange, row["symbol"])
          paper_trader.process_signal(row, jens, df=df_1d)
Delay: The first completed symbol must wait for the last symbol (slowest API
       response). With 20 symbols and some timing out at ~5s, this can add
       5-10s before the first process_signal call.
Fix: Move process_signal inside the as_completed loop so fast results are
     evaluated immediately without waiting for the full batch.
```

### B. Paper trader duplicate-entry guard is per-session only

```
[CONFIRMED — no permanent block]
File: crypto_dynamic_model/trading/paper_trader.py:141-142
Code:
  if symbol in self.open:
      return {"opened": False, "reason": "Posicion ya abierta"}
  # Only blocks while the trade is in self.open (active position)
  # After trade closes (self.open.pop(symbol)), re-entry is allowed
Delay: None. Symbol can re-enter after exit. No stale blocking issue.
```

### C. Jenkins scan thread does NOT call process_signal

```
[CONFIRMED — display only]
File: crypto_dynamic_model/scanner/live_mode.py:1370-1422
Code:
  results = _result_holder[0]
  if results:
      with state.lock:
          state.jenkins_results   = results   # only writes to display state
          state.last_jenkins_scan = time.time()
  # process_signal is NEVER called from jenkins_scanner_thread
Delay: Jenkins scans 80 tokens every 30s and detects parabolic energy
       (fuerza_v >= 2.5) early — but this data is display-only.
       The bot never acts on Jenkins signals directly from this thread.
Fix: After writing state.jenkins_results, iterate results and call
     paper_trader.process_signal for any row with fuerza_v >= JENKINS_DIRECT_ENTRY_FUERZA
     and score >= JENKINS_DIRECT_ENTRY_SCORE. This would give 30s resolution
     for the is_jenkins_direct path instead of 60s.
```

### D. Ticker watcher thread does NOT call process_signal

```
[CONFIRMED — display only]
File: crypto_dynamic_model/scanner/live_mode.py:1191-1260
Code:
  new_alerts.append({"symbol": sym, ...})   # stored in s.ticker_alerts
  # process_signal is NEVER called from ticker_watcher_thread
Delay: Ticker watcher detects tokens moving >= 2% in 60s (TICKER_WATCH_DELTA_MIN),
       outside the top 20 ranking. These are exactly the early pump signals
       the bot should be entering — but no action is taken.
Fix: For alerts with delta_60s >= TICKER_WATCH_DELTA_PUMP (4%), fetch full
     analyze_symbol data and call process_signal. This gives the bot a
     mechanism to enter tokens that are not yet in the top 20 ranking.
```

### E. Streak counter does not exist in live mode (see E0 above)

```
[CONFIRMED — see Critical Finding E0]
File: crypto_dynamic_model/scanner/momentum_scanner.py:1678-1722
Code: analyze_symbol return dict has no "streak" key.
File: crypto_dynamic_model/scanner/live_mode.py:308-327 (update_top20)
Code: Only "_closes_buf" is preserved across rescans. streak not carried forward.
Delay: Every long signal is rejected with "Streak 0 < 2 minimo".
Fix: Add a streak_tracker dict to LiveRankingState:
       self._streak: dict[str, int] = {}
     In top20_rescan_thread, after getting new_data, for each row:
       if row["signal"] in QUALIFYING_SIGNALS:
           state._streak[sym] = state._streak.get(sym, 0) + 1
       else:
           state._streak[sym] = 0
       row["streak"] = state._streak[sym]
     This makes streak increment correctly across rescan cycles.
```

### F. _fetch_df_1d is serial in top20_rescan, not parallelized

```
[CONFIRMED]
File: crypto_dynamic_model/scanner/live_mode.py:1041-1048
Code:
  for row in new_data[:20]:          # sequential loop
      df_1d = _fetch_df_1d(...)      # blocking call inside loop
      paper_trader.process_signal(row, jens, df=df_1d)
Delay: Cold start: up to 500ms × 20 symbols = 10 seconds serial delay.
       Warm cache: near-zero (30-min TTL respected).
Fix: Pre-fetch all df_1d in parallel before the loop:
     from concurrent.futures import ThreadPoolExecutor, as_completed
     with ThreadPoolExecutor(max_workers=6) as ex:
         df_map = {sym: ex.submit(_fetch_df_1d, exchange, sym)
                   for sym in [r["symbol"] for r in new_data[:20]]}
     Then access df_map[sym].result() inside the process_signal loop.
```

---

## ANSWERS TO SPECIFIC QUESTIONS

### Q1. Earliest possible entry time from startup

**LONG:**
- With current code: NEVER from top20 path (streak always 0, E0)
- Via Jenkins direct: T+30s (jenkins_scanner_thread initial wait) + scan time (~10-20s) = T+50s
  — but only if fuerza_v >= 2.5 AND score >= 25 AND Jenkins import succeeds
- After fixing E0: T+60s (first scan) but streak=1, rejected. T+120s (second scan), streak=2, approved.
- After fixing E0 + L1 (fast first scan): T+5s first scan, T+65s second scan (still needs 2 cycles)
- After fixing E0 + L1 + MIN_STREAK=1: T+5s absolute minimum

**SHORT:**
- T+300s minimum (full_rescan_thread initial wait + scan duration of 2-4 min)
- In practice T+420-600s after the first full scan completes and _collect_extremes runs
- After S1 fix (route in top20): T+60s

### Q2. Price staleness at entry time

**LONG:** Up to 60 seconds. `scanner_row["price"]` = last OHLCV candle close from
`analyze_symbol`. The price_updater_thread refreshes s.ranking["price"] every 5s but
this fresh price is NOT passed into process_signal.

**SHORT:** Up to 5+ minutes. `short_row["price"]` = spot ticker snapshot from
`_collect_extremes_for_live`, which runs after _run_full_scan_silent (2-4 min).

### Q3. Does price_updater_thread feed into evaluate_entry?

**No.** `price_updater_thread` calls `paper_trader.update_all(prices, ...)` which
updates SL/TP/trailing for EXISTING open positions only. It never calls
`paper_trader.process_signal()`. The fresh 5s prices exist in `s.ranking[row]["price"]`
but are not used for entry evaluation.

### Q4. Any fast path bypassing 60s/300s cycles?

- **Jenkins direct via top20**: `is_jenkins_direct` bypasses `MIN_STREAK` check, but
  the entry still waits for `top20_rescan_thread` (60s interval)
- **Jenkins scanner thread**: scans every 30s but does NOT call process_signal (see C)
- **Ticker watcher**: detects moves every 60s but does NOT call process_signal (see D)
- **Conclusion**: No effective fast path exists today. The Jenkins scanner thread is
  the closest thing but is display-only.

### Q5. Token pumps 15% in 3 minutes — what happens?

Scenario: token starts at 0% var24h, pumps 15% in 3 minutes.

Timeline:
- T=0: live mode starts, initial ranking loaded
- T+60s: top20 rescan #1 — token visible, var24h=15% > MAX_VAR24H_LONG (8%) → LONG rejected.
  Also streak=0 → would be rejected anyway (E0).
- T+300s+: full rescan runs. Token has var24h=15%, mom_dir probably COLAPSANDO by now.
  _collect_extremes_for_live captures it. _route_reversal_shorts called.
  var24h=15% > MIN_VAR24H_SHORT (8%) → SHORT approved IF rev_score >= REV_SCORE_MIN (35)
  Entry price: ~15% below the peak (the dump has already begun or completed)

**Answer: (d) for the long — the bot misses the LONG entirely.**
**Answer: (c) for the short — entered at T+300-600s, well into the dump.**

In practice, if the dump is fast (< 5 min), the short entry may also arrive after
the dump is 70-80% complete.

### Q6. Does is_jenkins_direct bypass MIN_STREAK?

**Yes.**
```python
# risk_engine.py:298
if not is_jenkins_direct and streak < MIN_STREAK:
    return self._reject(f"Streak {streak} < {MIN_STREAK} minimo")
```

Conditions for `is_jenkins_direct`:
```python
fuerza_v    >= 2.5   # JENKINS_DIRECT_ENTRY_FUERZA
and score   >= 25    # JENKINS_DIRECT_ENTRY_SCORE (much lower than normal ~40+)
and not vol_decaying
and mom_dir not in ("COLAPSANDO", "BAJANDO")
```

`fuerza_v` comes from `calculate_jenkins_metrics(df, symbol)` inside `analyze_symbol`.
This is calculated every 60s (top20 rescan cycle). Jenkins inner thread scans every
30s but does NOT write fuerza_v back to s.ranking, so the 60s cycle is the bottleneck.

**The only true fast path would be:** make `jenkins_scanner_thread` call
`paper_trader.process_signal` for tokens with `fuerza_v >= 2.5`, giving 30s resolution.

---

## PRIORITIZED FIX LIST (by delay reduction impact)

| Priority | Fix | Delay Removed | Effort |
|----------|-----|---------------|--------|
| 1 | **E0: Add streak tracker to LiveRankingState** — without this, ALL long entries from top20 path are permanently rejected. This is the blocking bug. | Infinite (unlocks longs) | Medium |
| 2 | **S1+S5: Move _route_reversal_shorts into top20_rescan_thread** — reduces short latency from 300s to 60s | -240s for shorts | Low |
| 3 | **C: Make jenkins_scanner_thread call process_signal** — gives 30s fast path for Jenkins direct entries | -30s for longs | Low |
| 4 | **L1: Remove initial wait in top20_rescan_thread** — use stop_event.wait(5) on first iteration | -55s for first long scan | Trivial |
| 5 | **S2+S3: Fetch fresh futures price before short entry** — prevents entering at 5-min-old spot price | Price error | Low |
| 6 | **L3: Use live price from s.ranking for entry** — pass s.ranking[sym]["price"] (refreshed every 5s) into process_signal instead of scan-time price | Up to -60s price staleness | Low |
| 7 | **A: Move process_signal inside as_completed loop** — first result acted on immediately instead of waiting for slowest symbol | -5-10s serialization | Trivial |
| 8 | **F: Parallelize _fetch_df_1d** — remove cold-start 10s serial bottleneck | -10s cold start | Low |
| 9 | **D: Ticker watcher → process_signal for PUMP alerts** — early entry for tokens not yet in top 20 | Early detection | Medium |
| 10 | **L4: Raise MAX_VAR24H_LONG to 12.0** — allow entries on strong breakouts up to 12% | Unlocks more longs | Trivial |
