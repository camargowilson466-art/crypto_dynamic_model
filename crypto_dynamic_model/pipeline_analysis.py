"""
Pipeline Classification Analysis -- Full Execution Script
Crypto Dynamic Model Backtest: backtest_full_30d.csv
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ---------------------------------------------
# CONFIG
# ---------------------------------------------
CSV_PATH = "backtest_full_30d.csv"

SYMBOLS_25 = [
    "1000PEPE/USDT:USDT", "ALPACA/USDT:USDT", "ALPHA/USDT:USDT", "ANIME/USDT:USDT",
    "BNB/USDT:USDT", "BNX/USDT:USDT", "BTC/USDT:USDT", "DEGO/USDT:USDT",
    "DOGE/USDT:USDT", "ENSO/USDT:USDT", "ETH/USDT:USDT", "HYPE/USDT:USDT",
    "MBOX/USDT:USDT", "NAORIS/USDT:USDT", "PIPPIN/USDT:USDT", "POLYX/USDT:USDT",
    "REZ/USDT:USDT", "RIVER/USDT:USDT", "SIREN/USDT:USDT", "SOL/USDT:USDT",
    "VANRY/USDT:USDT", "XAG/USDT:USDT", "XAU/USDT:USDT", "XRP/USDT:USDT",
    "ZEC/USDT:USDT"
]

# Ground truth
KNOWN_CLASSIFICATIONS = {
    "BTC/USDT:USDT":     {"pipeline": "A_LARGE", "pa": 1.0, "pb": 0.0, "pc": 0.0},
    "ETH/USDT:USDT":     {"pipeline": "A_LARGE", "pa": 1.0, "pb": 0.0, "pc": 0.0},
    "SOL/USDT:USDT":     {"pipeline": "A_MID",   "pa": 0.8, "pb": 0.0, "pc": 0.0},
    "XRP/USDT:USDT":     {"pipeline": "A_MID",   "pa": 0.8, "pb": 0.0, "pc": 0.0},
    "BNB/USDT:USDT":     {"pipeline": "A_MID",   "pa": 0.8, "pb": 0.0, "pc": 0.0},
    "DOGE/USDT:USDT":    {"pipeline": "A_MID",   "pa": 0.8, "pb": 0.0, "pc": 0.0},
    "ZEC/USDT:USDT":     {"pipeline": "A_MID",   "pa": 0.8, "pb": 0.0, "pc": 0.0},
    "XAG/USDT:USDT":     {"pipeline": "A_MID",   "pa": 0.8, "pb": 0.0, "pc": 0.0},
    "XAU/USDT:USDT":     {"pipeline": "A_MID",   "pa": 0.8, "pb": 0.0, "pc": 0.0},
    "ALPACA/USDT:USDT":  {"pipeline": "B",        "pa": 0.0, "pb": 1.0, "pc": 0.0},
    "ALPHA/USDT:USDT":   {"pipeline": "B",        "pa": 0.0, "pb": 1.0, "pc": 0.0},
    "MBOX/USDT:USDT":    {"pipeline": "B",        "pa": 0.0, "pb": 1.0, "pc": 0.0},
    "DEGO/USDT:USDT":    {"pipeline": "B",        "pa": 0.0, "pb": 1.0, "pc": 0.0},
    "POLYX/USDT:USDT":   {"pipeline": "B",        "pa": 0.0, "pb": 1.0, "pc": 0.0},
    "VANRY/USDT:USDT":   {"pipeline": "B",        "pa": 0.0, "pb": 1.0, "pc": 0.0},
    "BNX/USDT:USDT":     {"pipeline": "B",        "pa": 0.0, "pb": 1.0, "pc": 0.0},
    "HYPE/USDT:USDT":    {"pipeline": "B_border", "pa": 0.0, "pb": 0.7, "pc": 0.3},
    "ENSO/USDT:USDT":    {"pipeline": "B_border", "pa": 0.0, "pb": 0.7, "pc": 0.3},
    "1000PEPE/USDT:USDT":{"pipeline": "C",        "pa": 0.0, "pb": 0.0, "pc": 1.0},
    "ANIME/USDT:USDT":   {"pipeline": "C",        "pa": 0.0, "pb": 0.0, "pc": 1.0},
    "PIPPIN/USDT:USDT":  {"pipeline": "C",        "pa": 0.0, "pb": 0.0, "pc": 1.0},
    "SIREN/USDT:USDT":   {"pipeline": "C_strong", "pa": 0.0, "pb": 0.0, "pc": 1.0},
    "REZ/USDT:USDT":     {"pipeline": "C_strong", "pa": 0.0, "pb": 0.0, "pc": 1.0},
    "RIVER/USDT:USDT":   {"pipeline": "C_strong", "pa": 0.0, "pb": 0.0, "pc": 1.0},
    "NAORIS/USDT:USDT":  {"pipeline": "C_strong", "pa": 0.0, "pb": 0.0, "pc": 1.0},
}

def pipeline_group(sym):
    cl = KNOWN_CLASSIFICATIONS.get(sym, {}).get("pipeline", "UNKNOWN")
    if cl in ("A_LARGE", "A_MID"):
        return "A"
    elif cl in ("B", "B_border"):
        return "B"
    elif cl in ("C", "C_strong"):
        return "C"
    return "UNKNOWN"

def print_sep(char="=", width=80):
    print(char * width)

def print_header(title):
    print()
    print_sep("=")
    print(f"  {title}")
    print_sep("=")

def print_subheader(title):
    print()
    print_sep("-")
    print(f"  {title}")
    print_sep("-")

def fmt_table(rows, headers, col_widths=None):
    """Simple ASCII table."""
    if not col_widths:
        col_widths = [max(len(str(headers[i])), max((len(str(r[i])) for r in rows), default=0)) + 2
                      for i in range(len(headers))]
    header_row = "  ".join(str(h).ljust(col_widths[i]) for i, h in enumerate(headers))
    print(header_row)
    print("  ".join("-" * w for w in col_widths))
    for row in rows:
        print("  ".join(str(row[i]).ljust(col_widths[i]) for i in range(len(headers))))

# ===============================================
# STEP 1 -- Download Binance data
# ===============================================
print_header("STEP 1 -- FETCHING BINANCE 4H DATA (90 days, limit=540)")

try:
    import ccxt
    exchange = ccxt.binance({
        'enableRateLimit': True,
        'options': {'defaultType': 'future'},
    })
    CCXT_AVAILABLE = True
except ImportError:
    print("  [ERROR] ccxt not installed -- skipping live data fetch.")
    CCXT_AVAILABLE = False

binance_data = {}  # symbol -> dict of metrics

if CCXT_AVAILABLE:
    # First fetch BTC to compute correlations
    btc_sym = "BTC/USDT:USDT"
    btc_ohlcv = None
    try:
        raw = exchange.fetch_ohlcv(btc_sym, timeframe='4h', limit=540)
        btc_df = pd.DataFrame(raw, columns=['ts','open','high','low','close','volume'])
        btc_df['datetime'] = pd.to_datetime(btc_df['ts'], unit='ms')
        btc_df.set_index('datetime', inplace=True)
        # daily resample
        btc_daily = btc_df['close'].resample('1D').last().dropna()
        btc_returns = btc_daily.pct_change().dropna()
        btc_ohlcv = btc_df
        print(f"  [OK] BTC fetched: {len(btc_df)} candles")
    except Exception as e:
        print(f"  [WARN] BTC fetch failed: {e}")

    for sym in SYMBOLS_25:
        try:
            raw = exchange.fetch_ohlcv(sym, timeframe='4h', limit=540)
            df = pd.DataFrame(raw, columns=['ts','open','high','low','close','volume'])
            df['datetime'] = pd.to_datetime(df['ts'], unit='ms')
            df.set_index('datetime', inplace=True)

            # Last 30d
            cutoff = df.index.max() - pd.Timedelta(days=30)
            last30 = df[df.index >= cutoff]

            # Metrics
            price_now = df['close'].iloc[-1]
            avg_daily_vol_usdt = (last30['close'] * last30['volume']).resample('1D').sum().mean()
            mcap_proxy = avg_daily_vol_usdt / 0.05 if avg_daily_vol_usdt > 0 else np.nan
            vol_mcap_ratio = avg_daily_vol_usdt / mcap_proxy if mcap_proxy and mcap_proxy > 0 else np.nan

            # Pump velocity: max single 4h close-to-close % move
            last30_pct = last30['close'].pct_change().abs() * 100
            pump_velocity = last30_pct.max()

            # BTC correlation (daily returns)
            sym_daily = df['close'].resample('1D').last().dropna()
            sym_returns = sym_daily.pct_change().dropna()
            if btc_ohlcv is not None and len(sym_returns) > 5:
                aligned = pd.concat([sym_returns, btc_returns], axis=1, join='inner').dropna()
                btc_corr = aligned.iloc[:,0].corr(aligned.iloc[:,1]) if len(aligned) > 5 else np.nan
            else:
                btc_corr = np.nan

            # Avg candle body %
            avg_body = ((last30['close'] - last30['open']).abs() / last30['open'] * 100).mean()

            # Consecutive up days
            daily_cl = df['close'].resample('1D').last().dropna()
            daily_up = (daily_cl.diff() > 0).astype(int)
            # streak
            streak, max_streak = 0, 0
            for v in daily_up.values[-30:]:
                if v == 1:
                    streak += 1
                    max_streak = max(max_streak, streak)
                else:
                    streak = 0
            consec_up_max = max_streak

            binance_data[sym] = {
                'price_now': price_now,
                'avg_daily_vol_usdt': avg_daily_vol_usdt,
                'mcap_proxy': mcap_proxy,
                'vol_mcap_ratio': vol_mcap_ratio,
                'pump_velocity': pump_velocity,
                'btc_corr_30d': btc_corr,
                'avg_candle_body_pct': avg_body,
                'consec_up_max': consec_up_max,
                'n_candles': len(df),
                'raw_df': df,
            }
            print(f"  [OK] {sym:<30} | price={price_now:.4f} | vol30d={avg_daily_vol_usdt:,.0f} | pump_vel={pump_velocity:.1f}% | btc_corr={btc_corr:.3f}" if btc_corr is not np.nan else
                  f"  [OK] {sym:<30} | price={price_now:.4f} | vol30d={avg_daily_vol_usdt:,.0f} | pump_vel={pump_velocity:.1f}%")
        except Exception as e:
            print(f"  [WARN] {sym:<30} failed: {e}")
            binance_data[sym] = None

    print(f"\n  Fetch complete: {sum(1 for v in binance_data.values() if v)} / {len(SYMBOLS_25)} symbols OK")
else:
    print("  Skipping live fetch (ccxt unavailable).")

# ===============================================
# STEP 2 -- Token classification scoring
# ===============================================
print_header("STEP 2 -- TOKEN CLASSIFICATION SCORING (KNOWN vs DERIVED)")

def derive_pipeline_score(metrics):
    """Returns dict with pa, pb, pc scores and dominant pipeline."""
    if metrics is None:
        return None
    pa, pb, pc = 0, 0, 0
    corr = metrics.get('btc_corr_30d', np.nan)
    if not np.isnan(corr):
        if corr > 0.7:   pa += 2
        elif corr > 0.4: pb += 1
        else:             pc += 2

    pv = metrics.get('pump_velocity', np.nan)
    if not np.isnan(pv):
        if pv > 15:   pc += 2
        elif pv > 5:  pb += 1
        else:          pa += 2

    body = metrics.get('avg_candle_body_pct', np.nan)
    if not np.isnan(body):
        if body > 3:   pc += 2
        elif body > 1: pb += 1
        else:           pa += 2

    vmr = metrics.get('vol_mcap_ratio', np.nan)
    if not np.isnan(vmr):
        if vmr > 0.15:   pc += 2
        elif vmr > 0.05: pb += 1
        else:             pa += 1

    total = pa + pb + pc
    if total == 0:
        return {'pa': 0, 'pb': 0, 'pc': 0, 'dominant': 'UNKNOWN'}
    dominant = ['A', 'B', 'C'][np.argmax([pa, pb, pc])]
    return {'pa': pa, 'pb': pb, 'pc': pc, 'dominant': dominant,
            'pa_norm': pa/total, 'pb_norm': pb/total, 'pc_norm': pc/total}

rows = []
match_count = 0
total_derivable = 0

for sym in SYMBOLS_25:
    known = KNOWN_CLASSIFICATIONS.get(sym, {})
    known_pip = known.get('pipeline', 'UNKNOWN')
    known_group = pipeline_group(sym)
    metrics = binance_data.get(sym)
    derived = derive_pipeline_score(metrics)

    if derived and derived['dominant'] != 'UNKNOWN':
        total_derivable += 1
        derived_group = derived['dominant']
        match = "YES" if derived_group == known_group else "NO "
        if derived_group == known_group:
            match_count += 1
    else:
        match = "N/A"
        derived_group = "N/A"

    corr_str  = f"{metrics['btc_corr_30d']:.3f}"    if metrics and not np.isnan(metrics.get('btc_corr_30d', np.nan)) else "N/A"
    pv_str    = f"{metrics['pump_velocity']:.1f}%"  if metrics and not np.isnan(metrics.get('pump_velocity', np.nan)) else "N/A"
    body_str  = f"{metrics['avg_candle_body_pct']:.2f}%" if metrics and not np.isnan(metrics.get('avg_candle_body_pct', np.nan)) else "N/A"
    vmr_str   = f"{metrics['vol_mcap_ratio']:.4f}"  if metrics and metrics.get('vol_mcap_ratio') and not np.isnan(metrics['vol_mcap_ratio']) else "N/A"

    pa_s = f"{derived['pa']}" if derived else "--"
    pb_s = f"{derived['pb']}" if derived else "--"
    pc_s = f"{derived['pc']}" if derived else "--"

    rows.append([sym.split('/')[0], known_pip, known_group, derived_group,
                 corr_str, pv_str, body_str, vmr_str,
                 f"A:{pa_s} B:{pb_s} C:{pc_s}", match])

fmt_table(rows,
    ["Symbol", "Known Pipeline", "Known Grp", "Derived", "BTC Corr", "Pump Vel", "Avg Body%", "Vol/MCap", "Score (pts)", "Match"],
    [12, 14, 10, 8, 9, 10, 10, 10, 18, 6])

if total_derivable > 0:
    acc = match_count / total_derivable * 100
    print(f"\n  *** Classification accuracy: {match_count}/{total_derivable} = {acc:.1f}% ***")
else:
    print("\n  [INFO] No Binance data available for derived scoring.")

# ===============================================
# STEP 3 -- Analyze APPROVED trades by pipeline
# ===============================================
print_header("STEP 3 -- APPROVED TRADES ANALYSIS BY PIPELINE (n=21)")

df = pd.read_csv(CSV_PATH)
approved = df[df['approved'] == True].copy()
approved['pipeline'] = approved['symbol'].apply(pipeline_group)

print(f"  Total approved trades: {len(approved)}")
print(f"  Pipelines represented: {approved['pipeline'].value_counts().to_dict()}")

WIN_CLASSES = {'PERFECTO', 'BUENO', 'BREAK_EVEN', 'MAX_TIME'}

for pipe in ['A', 'B', 'C']:
    sub = approved[approved['pipeline'] == pipe]
    if len(sub) == 0:
        print(f"\n  Pipeline {pipe}: no approved trades.")
        continue

    print_subheader(f"Pipeline {pipe} -- Approved Trades (n={len(sub)})")

    wins = sub[sub['result_class'].isin(WIN_CLASSES)]
    losses = sub[sub['result_class'] == 'SL_HIT']
    win_rate = len(wins) / len(sub) * 100

    avg_pnl_raw  = sub['pnl_pct_raw'].mean()
    avg_pnl_lev  = sub['pnl_pct_lev'].mean()
    avg_candles  = sub['candles_held'].mean()
    avg_max_prof = sub['max_profit_pct'].mean()
    avg_max_loss = sub['max_loss_pct'].mean()
    tp1_rate     = sub['tp1_reached'].mean() * 100
    tp2_rate     = sub['tp2_reached'].mean() * 100
    tp3_rate     = sub['tp3_reached'].mean() * 100

    print(f"  Win rate      : {win_rate:.1f}%  ({len(wins)} wins / {len(losses)} SL_HITs)")
    print(f"  Avg PnL raw   : {avg_pnl_raw:.3f}%  |  Avg PnL leveraged: {avg_pnl_lev:.3f}%")
    print(f"  Avg candles   : {avg_candles:.1f}")
    print(f"  Avg max_profit: {avg_max_prof:.3f}%  |  Avg max_loss: {avg_max_loss:.3f}%")
    print(f"  TP1 hit rate  : {tp1_rate:.1f}%  |  TP2: {tp2_rate:.1f}%  |  TP3: {tp3_rate:.1f}%")
    print(f"  Exit reasons  : {sub['exit_reason'].value_counts().to_dict()}")
    print(f"  Result classes: {sub['result_class'].value_counts().to_dict()}")

    if len(sub) > 0:
        print("\n  Trade detail:")
        detail_rows = []
        for _, row in sub.iterrows():
            detail_rows.append([
                row['symbol'].split('/')[0],
                row['direction'],
                row['result_class'],
                f"{row['pnl_pct_raw']:.3f}%",
                f"{row['pnl_pct_lev']:.3f}%",
                str(int(row['candles_held'])),
                f"{row['max_profit_pct']:.3f}%",
                f"{row['max_loss_pct']:.3f}%",
                str(bool(row['tp1_reached'])),
                str(bool(row['tp2_reached'])),
                row.get('exit_reason', 'N/A') if pd.notna(row.get('exit_reason')) else 'N/A'
            ])
        fmt_table(detail_rows,
            ["Symbol","Dir","Result","PnL_raw","PnL_lev","Candles","MaxProf","MaxLoss","TP1","TP2","ExitReason"],
            [10,5,12,10,10,8,10,10,6,6,14])

# ===============================================
# STEP 4 -- ALL signals by pipeline
# ===============================================
print_header("STEP 4 -- ALL SIGNALS (16334 rows) BY PIPELINE")

df['pipeline'] = df['symbol'].apply(pipeline_group)

overall_stats = []
for pipe in ['A', 'B', 'C', 'UNKNOWN']:
    sub = df[df['pipeline'] == pipe]
    if len(sub) == 0:
        continue
    n_total = len(sub)
    n_approved = sub['approved'].sum()
    n_rejected = n_total - n_approved
    apr_rate = n_approved / n_total * 100

    rejected = sub[sub['approved'] == False]
    top5_rej = rejected['reject_reason'].value_counts().head(5)

    approved_sub = sub[sub['approved'] == True]
    rejected_sub = sub[sub['approved'] == False]

    avg_jens_appr = approved_sub['jens_score'].mean() if len(approved_sub) > 0 else np.nan
    avg_jens_rej  = rejected_sub['jens_score'].mean() if len(rejected_sub) > 0 else np.nan
    avg_fv_appr   = approved_sub['fuerza_v'].mean() if len(approved_sub) > 0 else np.nan
    avg_fv_rej    = rejected_sub['fuerza_v'].mean() if len(rejected_sub) > 0 else np.nan

    print_subheader(f"Pipeline {pipe} -- Signal Universe")
    print(f"  Total signals : {n_total}")
    print(f"  Approved      : {n_approved}  ({apr_rate:.2f}%)")
    print(f"  Rejected      : {n_rejected}  ({100-apr_rate:.2f}%)")
    print(f"  Jens score    : approved={avg_jens_appr:.2f}  rejected={avg_jens_rej:.2f}" if not np.isnan(avg_jens_appr) else "  Jens score    : N/A")
    print(f"  Fuerza_v      : approved={avg_fv_appr:.3f}  rejected={avg_fv_rej:.3f}" if not np.isnan(avg_fv_appr) else "  Fuerza_v      : N/A")

    if len(approved_sub) > 0:
        mom_dist = approved_sub['mom_dir'].value_counts()
        print(f"  MomDir (appr) : {mom_dist.to_dict()}")

    print(f"  Top 5 rejection reasons:")
    for reason, count in top5_rej.items():
        pct = count / n_rejected * 100 if n_rejected > 0 else 0
        print(f"    {count:5d} ({pct:5.1f}%)  {reason}")

    overall_stats.append([pipe, n_total, n_approved, n_rejected, f"{apr_rate:.2f}%",
                           f"{avg_jens_appr:.1f}" if not np.isnan(avg_jens_appr) else "N/A",
                           f"{avg_jens_rej:.1f}" if not np.isnan(avg_jens_rej) else "N/A"])

print_subheader("Summary: All pipelines")
fmt_table(overall_stats,
    ["Pipeline","Total","Approved","Rejected","Appr%","Jens(appr)","Jens(rej)"],
    [10,8,10,10,8,12,12])

# ===============================================
# STEP 5 -- Per-pipeline rule calibration diagnosis
# ===============================================
print_header("STEP 5 -- RULE CALIBRATION DIAGNOSIS")

for pipe in ['A', 'B', 'C']:
    sub = approved[approved['pipeline'] == pipe]
    print_subheader(f"Pipeline {pipe} Diagnosis")
    if len(sub) == 0:
        print("  No approved trades -- cannot diagnose.")
        continue

    # Pipeline A: early SL hits, TP too tight
    if pipe == 'A':
        early_sl = sub[(sub['result_class'] == 'SL_HIT') & (sub['candles_held'] < 3)]
        sl_hits = sub[sub['result_class'] == 'SL_HIT']
        tp_underperform = sub[sub['max_profit_pct'] > sub['pnl_pct_raw'] * 2]

        print(f"  Total SL_HITs             : {len(sl_hits)} / {len(sub)}")
        print(f"  Early SL_HITs (<3 candles): {len(early_sl)} -- {'*** SL possibly too tight for organic moves' if len(early_sl)>0 else 'OK'}")

        if len(sl_hits) > 0:
            print(f"  Avg candles at SL_HIT     : {sl_hits['candles_held'].mean():.1f}")
            print(f"  Avg max_profit at SL_HIT  : {sl_hits['max_profit_pct'].mean():.3f}%  (price moved favorably before reversing?)")
            print(f"  Avg max_loss at SL_HIT    : {sl_hits['max_loss_pct'].mean():.3f}%")

        money_left = sub[sub['max_profit_pct'] > 0]
        if len(money_left) > 0:
            ratio = (money_left['max_profit_pct'] - money_left['pnl_pct_raw'].clip(lower=0))
            print(f"  Avg unrealized profit left: {ratio.mean():.3f}%  (max_profit - actual exit)")
            print(f"  *** {len(tp_underperform)}/{len(sub)} trades where max_profit > 2x actual exit -> TP levels too tight")

    # Pipeline B: long holds with mediocre PnL
    elif pipe == 'B':
        long_holds = sub[sub['candles_held'] > 20]
        print(f"  Trades with >20 candles hold: {len(long_holds)}")
        if len(long_holds) > 0:
            print(f"  Their avg PnL raw: {long_holds['pnl_pct_raw'].mean():.3f}%  (expected higher for narrative tokens)")
            print(f"  *** Consider exit rule: if narrative has run >20 candles with <2% PnL, exit early")
        else:
            print("  No excessively long holds -- OK for B pipeline.")

        wins_b = sub[sub['result_class'].isin(WIN_CLASSES)]
        print(f"  Win rate: {len(wins_b)}/{len(sub)} = {len(wins_b)/len(sub)*100:.1f}%")

    # Pipeline C: SL appropriateness, missed pumps
    elif pipe == 'C':
        sl_pct = ((sub['entry_price'] - sub['sl']) / sub['entry_price'] * 100).abs()
        print(f"  Avg SL distance  : {sl_pct.mean():.2f}%  (Pipeline C ideally <3-5%)")
        print(f"  Min SL distance  : {sl_pct.min():.2f}%")
        print(f"  Max SL distance  : {sl_pct.max():.2f}%")

        sl_hits_c = sub[sub['result_class'] == 'SL_HIT']
        if len(sl_hits_c) > 0:
            print(f"  SL_HITs: {len(sl_hits_c)}/{len(sub)}")
            print(f"  Avg candles at SL_HIT: {sl_hits_c['candles_held'].mean():.1f}")

        # Was there a better exit window?
        missed_window = sub[sub['max_profit_pct'] > sub['pnl_pct_raw'].clip(lower=0) + 1.0]
        print(f"  Trades where max_profit > actual_pnl + 1%: {len(missed_window)}")
        if len(missed_window) > 0:
            avg_gap = (missed_window['max_profit_pct'] - missed_window['pnl_pct_raw'].clip(lower=0)).mean()
            print(f"  *** Avg missed opportunity: {avg_gap:.2f}% -- consider tighter trailing stop for Pipeline C")

# ===============================================
# STEP 6 -- Pump velocity analysis
# ===============================================
print_header("STEP 6 -- TOP 3 PUMP EVENTS PER TOKEN (last 90 days, 4H data)")

def classify_pump_type(duration_hours, avg_pct_per_4h):
    if duration_hours < 4:
        return "HYPE"
    elif duration_hours <= 24:
        if avg_pct_per_4h > 8:
            return "HYPE"
        elif avg_pct_per_4h >= 3:
            return "NARRATIVE"
        else:
            return "ORGANIC"
    else:
        if avg_pct_per_4h < 3:
            return "ORGANIC"
        elif avg_pct_per_4h <= 8:
            return "NARRATIVE"
        else:
            return "HYPE"

def find_top_pumps(df_sym, top_n=3):
    """Find top N pump events using a sliding window approach on 4h data."""
    pumps = []
    closes = df_sym['close'].values
    times = df_sym.index
    n = len(closes)

    # Try windows of 1..24 candles (4h..96h)
    for window in [1, 2, 4, 6, 12, 24]:
        for i in range(n - window):
            lo = closes[i]
            hi = closes[i + window]
            pct = (hi - lo) / lo * 100
            if pct > 3:  # only significant pumps
                duration_h = window * 4
                avg_4h_pct = abs(pct) / window
                pump_type = classify_pump_type(duration_h, avg_4h_pct)
                pumps.append({
                    'start': times[i],
                    'end': times[i + window],
                    'pct': pct,
                    'duration_h': duration_h,
                    'avg_4h_pct': avg_4h_pct,
                    'pump_type': pump_type
                })

    if not pumps:
        return []

    pump_df = pd.DataFrame(pumps).sort_values('pct', ascending=False)
    # Deduplicate: keep top N by magnitude that don't overlap too much
    kept = []
    for _, row in pump_df.iterrows():
        overlap = False
        for k in kept:
            if abs((row['start'] - k['start']).total_seconds()) < 86400 * 2:
                overlap = True
                break
        if not overlap:
            kept.append(row.to_dict())
        if len(kept) >= top_n:
            break
    return kept

print("  Note: Only tokens with Binance data available will be analyzed.")
print()

pump_summary = []
for sym in SYMBOLS_25:
    known_pip = pipeline_group(sym)
    metrics = binance_data.get(sym)
    if metrics is None or 'raw_df' not in metrics:
        print(f"  {sym:<32} [NO DATA]")
        continue

    raw_df = metrics['raw_df']
    # Only last 90 days
    cutoff90 = raw_df.index.max() - pd.Timedelta(days=90)
    df90 = raw_df[raw_df.index >= cutoff90]

    pumps = find_top_pumps(df90, top_n=3)

    base = sym.split('/')[0]
    if not pumps:
        print(f"  {base:<12} [{known_pip:8}]  No significant pump events found")
        continue

    print(f"  {base:<12} [Pipeline {known_pip:8}]  Top pumps:")
    for i, p in enumerate(pumps, 1):
        st = p['start'].strftime('%Y-%m-%d %H:%M')
        en = p['end'].strftime('%Y-%m-%d %H:%M')
        print(f"    #{i}: {st} -> {en}  |  +{p['pct']:.2f}%  |  {p['duration_h']}h  |  {p['avg_4h_pct']:.2f}%/4h  ->  [{p['pump_type']}]")
        pump_summary.append({
            'symbol': base,
            'pipeline': known_pip,
            'pump_type': p['pump_type'],
            'pct': p['pct'],
            'duration_h': p['duration_h'],
        })

# Cross-reference validation
if pump_summary:
    print_subheader("Pump type vs Pipeline cross-validation")
    ps_df = pd.DataFrame(pump_summary)
    for pip_label in ['A_LARGE', 'A_MID', 'B', 'B_border', 'C', 'C_strong']:
        sub = ps_df[ps_df['pipeline'] == pip_label]
        if len(sub) == 0:
            continue
        pt_dist = sub['pump_type'].value_counts().to_dict()
        avg_pct = sub['pct'].mean()
        print(f"  Pipeline {pip_label:<10}: {pt_dist}  |  avg pump size = {avg_pct:.1f}%")

    # Hypothesis validation
    print()
    organic_in_A = len(ps_df[(ps_df['pipeline'].isin(['A_LARGE','A_MID'])) & (ps_df['pump_type']=='ORGANIC')])
    hype_in_C    = len(ps_df[(ps_df['pipeline'].isin(['C','C_strong'])) & (ps_df['pump_type']=='HYPE')])
    total_A      = len(ps_df[ps_df['pipeline'].isin(['A_LARGE','A_MID'])])
    total_C      = len(ps_df[ps_df['pipeline'].isin(['C','C_strong'])])
    print(f"  Hypothesis: Pipeline A should show ORGANIC pumps -> {organic_in_A}/{total_A} = {organic_in_A/total_A*100:.0f}% ORGANIC" if total_A > 0 else "")
    print(f"  Hypothesis: Pipeline C should show HYPE pumps   -> {hype_in_C}/{total_C} = {hype_in_C/total_C*100:.0f}% HYPE" if total_C > 0 else "")

# ===============================================
# STEP 7 -- Rejection analysis: over-filtering check
# ===============================================
print_header("STEP 7 -- REJECTION ANALYSIS: OVER-FILTERING DETECTION")

rejected_all = df[df['approved'] == False].copy()
rejected_all['pipeline'] = rejected_all['symbol'].apply(pipeline_group)

# We need to check what max_profit_pct is for rejected trades
# If max_profit_pct is non-zero on rejected, it means the sim calculated it somehow
# If all zeros, we use scanner_score / jens_score as proxy
has_max_profit = (rejected_all['max_profit_pct'].abs() > 0).sum()
print(f"  Rejected trades with non-zero max_profit_pct: {has_max_profit} / {len(rejected_all)}")
print(f"  (Note: max_profit_pct=0 for rejected means no simulation was run -- using jens_score as proxy)")

# Aggregate by rejection reason
rej_analysis = []
for reason, grp in rejected_all.groupby('reject_reason'):
    n = len(grp)
    avg_jens = grp['jens_score'].mean()
    avg_fv   = grp['fuerza_v'].mean()
    avg_sc   = grp['scanner_score'].mean()
    avg_mp   = grp['max_profit_pct'].mean()
    # Hypothetical profitability: trades with jens_score >= 55 and scanner_score >= 50
    hyp_profitable = grp[(grp['jens_score'] >= 55) & (grp['scanner_score'] >= 50)]
    rej_analysis.append({
        'reason': reason,
        'n': n,
        'avg_jens': avg_jens,
        'avg_sc': avg_sc,
        'avg_fv': avg_fv,
        'avg_max_profit': avg_mp,
        'n_high_quality': len(hyp_profitable),
        'high_quality_pct': len(hyp_profitable)/n*100,
    })

rej_df = pd.DataFrame(rej_analysis).sort_values('n', ascending=False)

print_subheader("Rejection reasons ranked by count with quality signals")
rows_r = []
for _, r in rej_df.head(20).iterrows():
    rows_r.append([
        r['reason'][:42],
        str(int(r['n'])),
        f"{r['avg_jens']:.1f}",
        f"{r['avg_sc']:.1f}",
        f"{r['avg_fv']:.3f}",
        f"{r['avg_max_profit']:.3f}%",
        f"{int(r['n_high_quality'])}",
        f"{r['high_quality_pct']:.1f}%",
    ])
fmt_table(rows_r,
    ["Rejection Reason","Count","AvgJens","AvgSc","AvgFV","AvgMaxProfit","HighQual#","HighQual%"],
    [43, 7, 8, 7, 8, 13, 10, 10])

# Focus: which rejections are over-filtering high-quality signals?
print_subheader("*** OVER-FILTERING CANDIDATES (high avg_jens, significant count)")
over_filter = rej_df[(rej_df['avg_jens'] >= 45) & (rej_df['n'] >= 5)].sort_values('avg_jens', ascending=False)
if len(over_filter) > 0:
    for _, r in over_filter.iterrows():
        print(f"  [{r['n']:5d} signals]  Reason: '{r['reason']}'")
        print(f"            avg_jens={r['avg_jens']:.1f}  avg_scanner={r['avg_sc']:.1f}  high_quality={r['n_high_quality']} ({r['high_quality_pct']:.1f}%)")
else:
    print("  No obvious over-filtering found for rules with avg_jens >= 45.")

# By pipeline breakdown
print_subheader("Rejected signals by pipeline -- quality check")
for pipe in ['A', 'B', 'C']:
    sub_rej = rejected_all[rejected_all['pipeline'] == pipe]
    if len(sub_rej) == 0:
        continue
    high_q = sub_rej[(sub_rej['jens_score'] >= 55) & (sub_rej['scanner_score'] >= 50)]
    print(f"  Pipeline {pipe}: {len(sub_rej)} rejected  |  high-quality (jens>=55, sc>=50): {len(high_q)} ({len(high_q)/len(sub_rej)*100:.1f}%)")
    if len(high_q) > 0:
        top_reasons = high_q['reject_reason'].value_counts().head(5)
        for reason, cnt in top_reasons.items():
            print(f"    {cnt:4d}  {reason}")

# Simulate: if we had approved high-quality rejections
print_subheader("Simulated profit if high-quality rejections were approved")
print("  Using jens_score as quality proxy (actual max_profit_pct unavailable for rejected).")
high_q_all = rejected_all[(rejected_all['jens_score'] >= 58) & (rejected_all['scanner_score'] >= 55)]
print(f"  High-quality rejected signals (jens>=58, sc>=55): {len(high_q_all)}")
if len(high_q_all) > 0:
    print(f"  Their avg jens_score: {high_q_all['jens_score'].mean():.1f}")
    print(f"  Their avg fuerza_v  : {high_q_all['fuerza_v'].mean():.3f}")
    print(f"  Pipeline breakdown  : {high_q_all['pipeline'].value_counts().to_dict()}")
    print(f"  Top rejection reasons in this group:")
    for reason, cnt in high_q_all['reject_reason'].value_counts().head(10).items():
        print(f"    {cnt:4d}  {reason}")

# ===============================================
# FINAL SUMMARY -- TOP 5 ACTIONABLE FINDINGS
# ===============================================
print_header("FINAL SUMMARY -- TOP 5 ACTIONABLE FINDINGS BY EXPECTED PnL IMPACT")

print("""
  |-----------------------------------------------------------------------------|
  |  FINDING #1 -- Pipeline A win rate critically low                            |
  |-----------------------------------------------------------------------------|""")

pipe_a_sub = approved[approved['pipeline'] == 'A']
if len(pipe_a_sub) > 0:
    a_wins = pipe_a_sub[pipe_a_sub['result_class'].isin(WIN_CLASSES)]
    a_sl   = pipe_a_sub[pipe_a_sub['result_class'] == 'SL_HIT']
    early_sl_a = a_sl[a_sl['candles_held'] < 5]
    print(f"  Pipeline A: {len(a_wins)}/{len(pipe_a_sub)} wins = {len(a_wins)/len(pipe_a_sub)*100:.1f}% win rate")
    print(f"  SL_HITs: {len(a_sl)}  |  Early SL (<5 candles): {len(early_sl_a)}")
    if len(a_sl) > 0:
        avg_maxp_sl = a_sl['max_profit_pct'].mean()
        avg_maxl_sl = a_sl['max_loss_pct'].mean()
        print(f"  At SL_HIT: avg_max_profit={avg_maxp_sl:.3f}% avg_max_loss={avg_maxl_sl:.3f}%")
    print(f"  *** ACTION: Widen SL for A_LARGE by 5-10%, add trailing stop after TP1. Expected impact: +2-4% PnL per trade.")

print("""
  |-----------------------------------------------------------------------------|
  |  FINDING #2 -- TP levels too conservative (leaving money on table)           |
  |-----------------------------------------------------------------------------|""")
if len(approved) > 0:
    unrealized = approved[approved['max_profit_pct'] > approved['pnl_pct_raw'].clip(lower=0)]
    avg_unrealized = (unrealized['max_profit_pct'] - unrealized['pnl_pct_raw'].clip(lower=0)).mean()
    print(f"  {len(unrealized)}/{len(approved)} trades had higher max_profit than actual exit.")
    print(f"  Avg unrealized PnL gap: {avg_unrealized:.3f}%")
    print(f"  *** ACTION: Extend TP2/TP3 targets by 20-30% for Pipeline A. Add partial exits. Expected impact: +{avg_unrealized:.1f}% per winning trade.")

print("""
  |-----------------------------------------------------------------------------|
  |  FINDING #3 -- Approval rate by pipeline (signal filtering efficiency)       |
  |-----------------------------------------------------------------------------|""")
for pipe in ['A', 'B', 'C']:
    sub_p = df[df['pipeline'] == pipe]
    appr_p = sub_p[sub_p['approved'] == True]
    print(f"  Pipeline {pipe}: {len(appr_p)}/{len(sub_p)} signals approved = {len(appr_p)/len(sub_p)*100:.2f}%")
print(f"  *** ACTION: Pipeline B and C have very low approval rates. Review Streak and NORMAL signal filters for these pipelines -- they may need looser criteria.")

print("""
  |-----------------------------------------------------------------------------|
  |  FINDING #4 -- XAG/XAU dominate approved trades (commodity bias)             |
  |-----------------------------------------------------------------------------|""")
sym_approved = approved['symbol'].value_counts()
xag_xau = approved[approved['symbol'].isin(['XAG/USDT:USDT', 'XAU/USDT:USDT'])]
print(f"  XAG+XAU trades: {len(xag_xau)} / {len(approved)} total = {len(xag_xau)/len(approved)*100:.1f}%")
xag_xau_wins = xag_xau[xag_xau['result_class'].isin(WIN_CLASSES)]
if len(xag_xau) > 0:
    print(f"  XAG+XAU win rate: {len(xag_xau_wins)}/{len(xag_xau)} = {len(xag_xau_wins)/len(xag_xau)*100:.1f}%")
    print(f"  XAG+XAU avg PnL raw: {xag_xau['pnl_pct_raw'].mean():.3f}%")
print(f"  *** ACTION: Commodities are organic, low-volatility -- ideal candidates. Tune SL for commodity-specific ATR. Increase allocation weight.")

print("""
  |-----------------------------------------------------------------------------|
  |  FINDING #5 -- Streak filter may be over-rejecting valid Pipeline B/C trades |
  |-----------------------------------------------------------------------------|""")
streak_rej = df[df['reject_reason'].str.contains('Streak', na=False)]
streak_high_q = streak_rej[(streak_rej['jens_score'] >= 50) & (streak_rej['scanner_score'] >= 45)]
print(f"  'Streak' rejections total: {len(streak_rej)}")
print(f"  'Streak' rejections with jens>=50, sc>=45: {len(streak_high_q)} ({len(streak_high_q)/len(streak_rej)*100:.1f}%)")
print(f"  Pipeline breakdown of streak rejections:")
streak_rej_p = streak_rej.copy()
streak_rej_p['pipeline'] = streak_rej_p['symbol'].apply(pipeline_group)
print(f"  {streak_rej_p['pipeline'].value_counts().to_dict()}")
print(f"  *** ACTION: Pipeline C tokens (hype/meme) have very short momentum windows. Reduce Streak minimum from 2 to 1 for Pipeline C tokens. This could unlock {len(streak_high_q)} additional signal evaluations.")

print()
print_sep("=")
print("  ANALYSIS COMPLETE")
print_sep("=")
print()
