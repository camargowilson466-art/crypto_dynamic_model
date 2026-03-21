# DIAGNOSTIC PROMPT — Late Entry (Longs & Shorts)
## crypto_dynamic_model / main_unified.py

---

## TASK

Perform an exhaustive audit of `main_unified.py` and the supporting modules it imports to
determine **exactly why the bot enters long and short positions late** — i.e., after the
optimal entry window has already passed.

Working directory: `C:\Users\camar\Documents\Bots\Antes del Momentum\bot ecuacion\crypto_dynamic_model`

---

## KNOWN ARCHITECTURE (read these files first)

```
crypto_dynamic_model/
  main_unified.py                          # entrypoint — starts Bot 1 + Bot 2
  crypto_dynamic_model/
    scanner/
      live_mode.py                         # Thread 1/2/3/4 + _route_reversal_shorts
      momentum_scanner.py                  # analyze_symbol, score_to_signal
    trading/
      paper_trader.py                      # process_signal -> evaluate_entry
      risk_engine.py                       # evaluate_entry, all entry filters
```

---

## KNOWN LATENCY SOURCES (already confirmed — verify each one exists, measure the delay)

### LONGS — routed in `top20_rescan_thread` (live_mode.py)

**L1. First scan delayed 60 seconds**
- `top20_rescan_thread` starts with `stop_event.wait(timeout=TOP20_RESCAN_INTERVAL)`
- `TOP20_RESCAN_INTERVAL = 60` seconds
- Effect: zero long signals evaluated before T+60s after startup

**L2. MIN_STREAK = 2 adds another full scan cycle**
- Defined in `risk_engine.py`: `MIN_STREAK = 2`
- A signal must appear in 2+ consecutive scans before `evaluate_entry` approves it
- Scan 1 (T+60s) sets streak=1, rejected. Scan 2 (T+120s) sets streak=2, approved.
- Effect: minimum 120 seconds from startup to first long entry

**L3. Entry price is stale by up to 60 seconds**
- `evaluate_entry` reads `price = float(scanner_row.get("price", 0.0))` (risk_engine.py line ~361)
- `scanner_row["price"]` was captured by `analyze_symbol` during the rescan
- The rescan takes time (parallel ThreadPoolExecutor with MAX_WORKERS threads scanning 20 symbols)
- `price_updater_thread` updates prices every 5s but **does NOT call process_signal**
- Effect: by the time the entry order is simulated, the price used is up to 60s old

**L4. MAX_VAR24H_LONG = 8.0 blocks fast-moving tokens**
- Defined in `risk_engine.py`: `MAX_VAR24H_LONG = 8.0`
- Tokens already up >8% in 24h are rejected for LONG
- Combined with L2 (120s minimum): during that 120s window, a fast pump can push var_24h
  past 8%, permanently blocking entry on the best opportunities

**L5. Blocking API call per symbol before process_signal**
- In `top20_rescan_thread` (live_mode.py line ~1045):
  `df_1d = _fetch_df_1d(exchange, row["symbol"])` is called before `process_signal`
- `_fetch_df_1d` has a 30-minute TTL cache, but on cold start (first 30 min) it issues
  a blocking `exchange.fetch_ohlcv(symbol, "1d", limit=50)` for every symbol sequentially
- Effect: serial API calls can add 1-3 seconds of latency per symbol before entry is evaluated

---

### SHORTS — routed in `_route_reversal_shorts` (live_mode.py)

**S1. Short evaluation runs only every FULL_RESCAN_INTERVAL = 300 seconds**
- `_route_reversal_shorts` is called inside `full_rescan_thread`
- `full_rescan_thread` starts with `stop_event.wait(timeout=FULL_RESCAN_INTERVAL)`
- `FULL_RESCAN_INTERVAL = 300` seconds (5 minutes)
- Effect: first short signal is evaluated no earlier than T+300s; subsequent signals
  are only re-evaluated every 5 minutes

**S2. Entry price for shorts is from scan start — up to 5+ minutes stale**
- `_route_reversal_shorts` reads prices from `s.reversal_extra` and `s.ranking`
- `s.reversal_extra` is populated by `_collect_extremes_for_live`, which runs BEFORE
  `_route_reversal_shorts` in the same `full_rescan_thread` loop iteration
- But `_run_full_scan_silent` (the main ranking rescan) runs FIRST and can take 2-4 minutes
  for 146 symbols with parallel workers
- Effect: by the time `_route_reversal_shorts` uses `short_row["price"]`, that price
  was captured 2-5 minutes ago

**S3. Spot price used for futures entry**
- `s.reversal_extra` comes from `_collect_extremes_for_live` which uses spot ticker data
- The short is placed on futures format (`/USDT:USDT`)
- During a violent dump, futures price can diverge significantly from spot (basis spread)
- Effect: entry price in `evaluate_entry` does not match actual futures execution price

**S4. MIN_VAR24H_SHORT = 8.0 is a late confirmation by design**
- Defined in `risk_engine.py`: `MIN_VAR24H_SHORT = 8.0`
- A short is only approved after the token has already pumped ≥8% in 24h
- For REVERSAL signals: `MIN_VAR24H_SHORT_REVERSAL = 5.0` (slightly better but still late)
- Effect: the bot only enters the short AFTER the pump is well underway — it never
  catches the peak, only the aftermath

**S5. reversal_extra only updated inside full_rescan_thread**
- `s.reversal_extra` is ONLY set inside `full_rescan_thread` (line ~1155)
- `top20_rescan_thread` (every 60s) does NOT call `_route_reversal_shorts`
- Effect: even if a token in the top 20 shows reversal signals, no short is considered
  until the next full rescan 5 minutes later

---

## WHAT TO INVESTIGATE

For each root cause above, verify:
1. **Does the code match exactly?** Find the line numbers and paste the relevant snippets.
2. **What is the actual delay in seconds** between when the signal is detectable vs when
   `process_signal` is called?
3. **Is the price used for entry the live price or a stale cached price?**
   Trace from `analyze_symbol` return value → `scanner_row` → `evaluate_entry` → `entry`.
4. **Is there a fast path that bypasses the delay?** Check Jenkins direct entry
   (`is_jenkins_direct`), ticker_watcher_thread, and any other code paths that call
   `process_signal`.

---

## ADDITIONAL AREAS TO CHECK (may reveal latency not yet documented)

### A. ThreadPoolExecutor serialization in top20_rescan
- `top20_rescan_thread` uses `as_completed(future_map)` — results are collected as they
  arrive, but `process_signal` is called AFTER the loop completes (all 20 done)
- This means the fastest-arriving result must wait for the slowest symbol to be scanned
  before any entry is evaluated
- Check: does `process_signal` run inside the futures loop or after it?

### B. Paper trader duplicate-entry guard
- `paper_trader.py`: check if there is a set or dict tracking `already_entered` symbols
- If yes: once a symbol is entered and then exits, can it re-enter? Or is it blocked?

### C. Jenkins scan thread (`jenkins_scan_interval = 30s`)
- `JENKINS_SCAN_INTERVAL = 30` seconds — faster than top20_rescan
- Does it also call `process_signal`? If yes, it may provide a faster long entry path
- If it does NOT call `process_signal`, it is a missed optimization

### D. Ticker watcher thread (every 60s)
- `ticker_watcher_thread` detects tokens moving ≥ TICKER_WATCH_DELTA_MIN in 60s
- Does it trigger `process_signal` for early detection?
- If not, these alerts are display-only and represent a missed early entry signal

### E. Streak persistence across rescans
- How is `streak` incremented? Is it stored in `s.ranking` and carried over between
  `top20_rescan_thread` cycles?
- What happens when a symbol leaves the top 20 for one scan and returns? Does its streak
  reset to 0?
- A streak reset would delay re-entry by another full cycle

### F. `_fetch_df_1d` timing
- In `_route_reversal_shorts`, the comment says: "No llamar _fetch_df_1d aquí — evita
  20+ API calls secuenciales" (df=None is passed intentionally)
- But in `top20_rescan_thread`, `_fetch_df_1d` IS called per symbol
- Measure: how many symbols pass through the rescan loop? Is the call parallelized or serial?
- If serial: with 20 symbols × ~500ms per API call = up to 10 seconds of extra latency

---

## SPECIFIC QUESTIONS TO ANSWER

1. What is the **earliest possible time** (in seconds from startup) that:
   - A LONG entry can be approved and recorded?
   - A SHORT entry can be approved and recorded?

2. What is the **price staleness** (in seconds) of the entry price used in `evaluate_entry`
   for both LONGs and SHORTs?

3. Does the `price_updater_thread` price ever feed into `evaluate_entry`? If not, why?

4. Is there any mechanism to detect a pump/dump in progress and fast-track entry, bypassing
   the 60s/300s cycle times?

5. If a token pumps 15% in 3 minutes (a micro-cap pump-and-dump), which of these happens:
   - a) The bot enters a LONG at T+60s (streak=1, blocked by MIN_STREAK)
   - b) The bot enters a LONG at T+120s (streak=2, but MAX_VAR24H already exceeded)
   - c) The bot enters a SHORT at T+300s (after the dump is well underway)
   - d) The bot misses the move entirely

6. Does `is_jenkins_direct` bypass MIN_STREAK? If yes, what conditions must be met?
   Can these conditions be detected faster than the 60s rescan cycle?

---

## EXPECTED OUTPUT

For each root cause (L1–L5, S1–S5) and each additional area (A–F):

```
[CONFIRMED/NOT_FOUND/DIFFERENT]
File: <path>:<line>
Code: <relevant snippet>
Delay: <X seconds>
Fix: <proposed fix in 1-3 sentences>
```

Then write a prioritized fix list ordered by impact (largest delay reduction first).

---

## FILES TO READ (in order)

1. `crypto_dynamic_model/scanner/live_mode.py` — full file
2. `crypto_dynamic_model/trading/risk_engine.py` — full file
3. `crypto_dynamic_model/trading/paper_trader.py` — full file
4. `crypto_dynamic_model/scanner/momentum_scanner.py` — `analyze_symbol` function
5. `main_unified.py` — Bot 1 integration with Bot 2 (SharedPDState, thread startup)
