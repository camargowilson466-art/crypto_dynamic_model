# DIAGNOSTIC_PD_PANEL — P&D Panel Doesn't Update or Load

File: `main_unified.py` + `crypto_dynamic_model/scanner/live_mode.py`
Date: 2026-03-21

---

## ARCHITECTURE RECAP (to understand the failure chain)

```
main_unified.py (main thread)
  └─ Bot 1 scanner loop → run_live_display(shared_pd=shared)
       └─ live_mode.py display loop (1 FPS)
            └─ view == 2: sys.modules["__main__"].build_pd_panel(shared_pd)
                               ↑ reads SharedPDState._results

pd-detector thread (daemon)
  └─ run_pd_detector_thread(shared)
       └─ asyncio.run(_main())
            ├─ fetcher.start() → WebSocket subscription
            ├─ _on_tick() → fires only on CLOSED 1m candles
            │    └─ _analyze(symbol) → writes to shared._results
            └─ _watchlist_sync_loop() → syncs Bot 1 symbols every 30s
```

---

## ROOT CAUSE 1 — Panel is EMPTY for 1+ minutes after startup (timing gap)

**File:** `main_unified.py:344-346`

```python
def _on_tick(symbol: str, event_type: str, data: Any) -> None:
    if event_type == "kline" and isinstance(data, Kline) and data.is_closed:
        asyncio.create_task(_analyze(symbol))
```

`inject_historical()` pre-loads 200 candles into each SymbolStore but does NOT fire
`_on_tick`. Analysis only runs when a LIVE 1m candle closes via WebSocket.

**Timeline on startup:**
- t=0s : seeded klines injected (200 candles per symbol)
- t=0s : fetcher.start() begins — WebSocket connecting
- t=~5s : WebSocket subscriptions confirmed
- t=~60s : FIRST live 1m candle closes → `_on_tick` fires → `_analyze()` runs
- t=~60s+ : `shared._results` first populated

**Consequence:** For the first ~60 seconds, `shared._results` is empty regardless
of seeded klines. The panel renders:
```
[dim]  Monitoreando N tokens via WebSocket 1m[/dim]
[dim]  Esperando velas cerradas — sin señales aún[/dim]
```

**Fix:** Trigger `_analyze()` immediately for all symbols that have enough seeded klines,
without waiting for a live candle:
```python
# After inject_historical(), run initial analysis for all seeded symbols
if seeded:
    fetcher.inject_historical(seeded)
    async def _run_initial_analysis():
        await asyncio.sleep(2)   # wait for fetcher.start() to complete
        for sym in list(fetcher.stores.keys()):
            store = fetcher.get_store(sym)
            if store and len(store.klines_1m) >= 30:
                asyncio.create_task(_analyze(sym))
    asyncio.create_task(_run_initial_analysis())
```

---

## ROOT CAUSE 2 — Panel stays empty even after analysis runs (filter too strict)

**File:** `main_unified.py:433-437`

```python
for r in results[:8]:
    action = getattr(r, "recommended_action", "WATCH")
    conf   = getattr(r, "overall_confidence", 0.0)
    if action == "WATCH" and conf < 0.50:
        continue
```

After the AUDIT_PROMPT_v4 fix, `overall_confidence` uses adaptive weights:
- With no social/onchain data: weights sum to 0.94 (phase×0.33 + class×0.33 + vol×0.14 + ob×0.14)
- A token needs BOTH high phase_confidence AND high class_result.confidence to reach 0.50
- `class_result.confidence = abs(score) / 50.0` — a score of ±25 gives 50% confidence
- `phase_result.confidence` for UNKNOWN phase is typically 0.1–0.2

In practice: tokens in UNKNOWN phase with score near 0 have confidence ~0.10–0.25.
**Nothing passes the 0.50 threshold until a real P&D is in progress.**

**Fix:** Lower the filter threshold and add a fallback that always shows at least the
top 5 results by `pd_score` when nothing passes the 0.50 threshold:
```python
# First pass: show notable signals
for r in results[:8]:
    action = getattr(r, "recommended_action", "WATCH")
    conf   = getattr(r, "overall_confidence", 0.0)
    if action == "WATCH" and conf < 0.30:   # lower from 0.50 to 0.30
        continue
    # ... render row ...

# Fallback: if nothing passed, show top 5 by pd_score anyway
if not lines:
    for r in sorted(results, key=lambda x: getattr(x, "pd_score", 0))[:5]:
        # render all, no confidence filter
```

---

## ROOT CAUSE 3 — `build_pd_panel` found via fragile `sys.modules["__main__"]` lookup

**File:** `live_mode.py:1638-1644`

```python
_mu = sys.modules.get("__main__")
if _mu and hasattr(_mu, "build_pd_panel"):
    _pd_panel = _mu.build_pd_panel(shared_pd)
```

This works when running `main_unified.py` directly. BUT:
- If the user runs via a wrapper script, IDE debugger, or `python -m`, the `__main__`
  module may not be `main_unified.py`.
- Any exception in `build_pd_panel` is silently swallowed by the bare `except Exception: pass`.
  The panel falls back to the placeholder with no indication of what went wrong.

**How to verify this is the issue:**
Add a temporary `print` or `logger.error` inside the `except` block in live_mode.py:
```python
except Exception as e:
    import traceback
    print(f"\n[P&D PANEL ERROR] {e}")
    traceback.print_exc()
```
Run the bot and watch the output when navigating to view 2.

**Fix:** Pass `build_pd_panel` as a callable instead of doing the `sys.modules` lookup:
```python
# In run_live_display signature:
build_pd_panel_fn: "callable | None" = None,

# Call site in main_unified.py:
from main_unified import build_pd_panel
run_live_display(
    ...,
    shared_pd=shared,
    build_pd_panel_fn=build_pd_panel,
)

# In the display loop:
elif view == 2:
    _pd_panel = None
    if shared_pd is not None and build_pd_panel_fn is not None:
        try:
            _pd_panel = build_pd_panel_fn(shared_pd)
        except Exception as e:
            logger.error("build_pd_panel error: %s", e)
```

---

## ROOT CAUSE 4 — `_isolate_bot2_imports()` corrupts global `sys.path` for all threads

**File:** `main_unified.py:199-205`

```python
def _isolate_bot2_imports() -> dict:
    saved: dict[str, Any] = {}
    for key in list(sys.modules.keys()):
        if any(key == pkg or key.startswith(pkg + ".") for pkg in _CONFLICT_PACKAGES):
            saved[key] = sys.modules.pop(key)
    if CPD in sys.path:
        sys.path.remove(CPD)
    sys.path.insert(0, CPD)    # ← modifies GLOBAL sys.path for ALL threads
    return saved
```

`_CONFLICT_PACKAGES = ("analysis", "data", "execution", "monitoring", "config")`

After the daemon thread calls this:
1. `sys.path[0]` becomes CPD for all threads
2. All `config`, `data`, `analysis` etc. modules are removed from `sys.modules`

**If any CDM code later does a lazy import** (e.g., `import config` inside a function),
it will reimport from CPD's `config.py` instead of CDM's. This can cause:
- `AttributeError` (CPD's config has different keys)
- Wrong values silently (e.g., CPD's `MAX_WATCHLIST_SIZE=50` vs CDM's value)

**How to verify:** Add a print after `_isolate_bot2_imports()` in the daemon thread:
```python
_isolate_bot2_imports()
print(f"[PD THREAD] sys.path[0] = {sys.path[0]}")  # should be CPD
print(f"[PD THREAD] 'config' in sys.modules = {'config' in sys.modules}")
```

**Fix:** Restore `sys.path` after the thread finishes, or use a lock so
`_isolate_bot2_imports` is only active during Bot 2's import phase:
```python
_import_lock = threading.Lock()

def _isolate_bot2_imports() -> dict:
    with _import_lock:
        # ... existing code ...
        # Then immediately import all Bot 2 modules
        # ... restore sys.path after imports ...
        sys.path.remove(CPD)
        sys.path.insert(1, CPD)  # put it back at index 1, not 0
```

---

## ROOT CAUSE 5 — Bot 2 thread crashes silently, status set to "🔴 Desconectado"

**File:** `main_unified.py:375-378`

```python
try:
    asyncio.run(_main())
except Exception:
    shared.set_status("🔴 Desconectado")
```

If Bot 2 crashes during startup (import error, missing attribute, network failure),
the panel shows `pd_status = "🔴 Desconectado"` but nothing else. The user sees
the placeholder "[dim] Sincronizando watchlist con Bot 1...[/dim]" with the red status.

**Likely crash causes after AUDIT_PROMPT_v3/v4 changes:**
- `from data.social import SocialData, fetch_social, refresh_social_cache` — but
  `main_unified.py:237` only imports `fetch_social`. After v3/v4, `fetch_social()`
  now returns a `SocialData` with `exchange_listing` field — this is fine.
- `from data.onchain import OnchainData` — `main_unified.py:235` still imports this
  directly. After v4, `onchain.py` was modified. The import should still work.
- **NEW**: `classify_movement()` now calls `social.exchange_listing` (BUG-02 fix).
  In `main_unified.py:315-325`, it passes `onchain=onchain` where
  `onchain = OnchainData(symbol=symbol)` — this is a stub with all defaults.
  `social` is from `fetch_social()` which now includes `exchange_listing=False`.
  This should work.

**How to verify:** Add `traceback.print_exc()` in the except block:
```python
except Exception as e:
    import traceback
    traceback.print_exc()
    shared.set_status(f"🔴 Error: {e}")
```

---

## ROOT CAUSE 6 — `_watchlist_sync_loop` takes 30s for first sync

**File:** `main_unified.py:355-367`

```python
async def _watchlist_sync_loop() -> None:
    while shared.running:
        try:
            watchlist, dirty = shared.get_watchlist()
            if dirty and watchlist:
                await fetcher.update_watchlist(watchlist)
        except Exception:
            pass
        await asyncio.sleep(30)   # ← 30 second wait between syncs
```

Bot 2's fetcher starts with its own `_refresh_top_gainers()` result (different from
Bot 1's top-gainer ranking). `shared._watchlist_dirty` is set to True when Bot 1
calls `shared.update_watchlist()` (line 1531 in live_mode.py), but that happens
at the start of `run_live_display`, which is after the 2s sleep for the pd_thread.

**Sequence:**
- t=0s   : pd_thread starts
- t=2s   : live_display starts → `shared.update_watchlist(symbols_init)` called
- t=2s   : `_watchlist_dirty = True`
- t=0-30s: `_watchlist_sync_loop` sleeping
- t=30s  : first sync happens → `fetcher.update_watchlist(bot1_symbols)` called
- t=30s+ : WebSocket subscribes to Bot 1's symbols
- t=~90s : first candle closes for these symbols → analysis runs

**Fix:** Check `dirty` immediately at loop start (run once before the first sleep):
```python
async def _watchlist_sync_loop() -> None:
    while shared.running:
        try:
            watchlist, dirty = shared.get_watchlist()
            if dirty and watchlist:
                await fetcher.update_watchlist(watchlist)
        except Exception:
            pass
        await asyncio.sleep(30)
```
This is the existing code — the issue is that the loop STARTS with the sleep at
the END. Change to sleep at start (or shorten to 5s for the first check):
```python
async def _watchlist_sync_loop() -> None:
    await asyncio.sleep(5)   # brief initial wait for Bot 1 to populate
    while shared.running:
        try:
            watchlist, dirty = shared.get_watchlist()
            if dirty and watchlist:
                await fetcher.update_watchlist(watchlist)
        except Exception:
            pass
        await asyncio.sleep(30)
```

---

## ROOT CAUSE 7 — `"WATCH_PD"` missing from `_ACTION_COLOR` in `build_pd_panel`

**File:** `main_unified.py:418-423`

```python
_ACTION_COLOR = {
    "SHORT_NOW":     "bold bright_red",
    "PREPARE_SHORT": "bold yellow",
    "WATCH":         "cyan",
    "AVOID":         "dim",
}
```

After AUDIT_PROMPT_v4 fix (BUG-07), `_determine_action()` can now return `"WATCH_PD"`.
This string is not in `_ACTION_COLOR` → `color = _ACTION_COLOR.get(action, "dim")`
→ renders as dim text even for suspicious tokens. Not a crash but visually wrong.

**Fix:** Add `"WATCH_PD"` to the dict:
```python
"WATCH_PD":      "bold orange3",
```

---

## STEP-BY-STEP DIAGNOSTIC — HOW TO PINPOINT THE EXACT FAILURE

Run `main_unified.py` with these temporary debug changes to isolate which root cause
is active:

### Step 1 — Confirm Bot 2 thread is alive and not crashing

In `main_unified.py`, change line 376:
```python
except Exception:
    shared.set_status("🔴 Desconectado")
```
to:
```python
except Exception as _e:
    import traceback
    traceback.print_exc()
    shared.set_status(f"🔴 Error: {type(_e).__name__}: {_e}")
```
Expected: if Bot 2 crashes on import or startup, you'll see the full traceback before
the live display launches.

### Step 2 — Confirm `build_pd_panel` is being called

In `live_mode.py`, change lines 1639-1644:
```python
try:
    _mu = sys.modules.get("__main__")
    if _mu and hasattr(_mu, "build_pd_panel"):
        _pd_panel = _mu.build_pd_panel(shared_pd)
except Exception:
    pass
```
to:
```python
try:
    _mu = sys.modules.get("__main__")
    if _mu is None:
        print("[PD PANEL] __main__ not found in sys.modules")
    elif not hasattr(_mu, "build_pd_panel"):
        print(f"[PD PANEL] __main__ has no build_pd_panel. Keys: {[k for k in dir(_mu) if 'pd' in k.lower()]}")
    else:
        _pd_panel = _mu.build_pd_panel(shared_pd)
except Exception as e:
    import traceback
    print(f"[PD PANEL ERROR] {e}")
    traceback.print_exc()
```

### Step 3 — Confirm analysis is running and writing to shared

Add to `main_unified.py` inside `_analyze()` after `shared.write_result(result)`:
```python
logger.info(
    "[UNIFIED ANALYZE] %s → phase=%s conf=%.2f action=%s results_total=%d",
    symbol,
    getattr(result, "current_phase", "?").name,
    getattr(result, "overall_confidence", 0.0),
    getattr(result, "recommended_action", "?"),
    len(shared._results),
)
```
Expected: you should see these lines appearing in `pd_detector.log` within ~60 seconds.

### Step 4 — Confirm `_results` are reaching `build_pd_panel`

Add at the start of `build_pd_panel()`:
```python
results = shared.get_results()
print(f"[BUILD_PD_PANEL] {len(results)} results, status={shared.get_status()}")
```

### Step 5 — Check the filter threshold

Add after the filter:
```python
if action == "WATCH" and conf < 0.50:
    print(f"[FILTER] {r.symbol} filtered: action={action} conf={conf:.2f}")
    continue
```

---

## SUMMARY TABLE — CAUSE AND EXPECTED FIX

| # | Root Cause | File:Line | Symptom | Fix |
|---|-----------|-----------|---------|-----|
| RC-1 | Seeded klines don't trigger `_on_tick` | main_unified.py:344 | Empty panel for 1+ min | Trigger `_analyze()` after inject_historical |
| RC-2 | `conf < 0.50` filter too strict | main_unified.py:436 | Panel always empty even with data | Lower to 0.30, add fallback top-5 |
| RC-3 | `sys.modules["__main__"]` fragile lookup | live_mode.py:1640 | Panel shows placeholder silently | Pass `build_pd_panel` as argument |
| RC-4 | `_isolate_bot2_imports` corrupts global `sys.path` | main_unified.py:203 | CDM lazy imports break silently | Restore sys.path after Bot 2 imports |
| RC-5 | Thread crash swallowed silently | main_unified.py:376 | Red status, no details | Add `traceback.print_exc()` |
| RC-6 | `_watchlist_sync_loop` 30s initial delay | main_unified.py:367 | Wrong symbols monitored for 30s | Add 5s initial sleep before loop |
| RC-7 | `"WATCH_PD"` missing from `_ACTION_COLOR` | main_unified.py:418 | WATCH_PD renders as dim | Add entry to dict |

**Most likely active cause based on the code:** RC-1 + RC-2 together.
The panel renders empty because (1) there are no results yet (no closed candles),
and (2) even when results arrive, the 0.50 confidence filter removes all of them.
Start the diagnostic from Step 3 to confirm.
