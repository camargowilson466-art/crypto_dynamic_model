"""
config.py — All constants, thresholds, and API keys.
No magic numbers anywhere else in the codebase.
"""

import os
from dotenv import load_dotenv

_HERE = os.path.dirname(os.path.abspath(__file__))

load_dotenv()

# ---------------------------------------------------------------------------
# Exchange connectivity
# ---------------------------------------------------------------------------
BINANCE_API_KEY: str = os.getenv("BINANCE_API_KEY", "")
BINANCE_SECRET: str = os.getenv("BINANCE_SECRET", "")
USE_TESTNET: bool = os.getenv("USE_TESTNET", "false").lower() == "true"

BINANCE_WS_BASE = (
    "wss://testnet.binance.vision/ws"
    if USE_TESTNET
    else "wss://stream.binance.com:9443/ws"
)
# Orders go to testnet or mainnet depending on USE_TESTNET
BINANCE_REST_BASE = (
    "https://testnet.binance.vision"
    if USE_TESTNET
    else "https://api.binance.com"
)
# Market data (top gainers, klines, tickers) ALWAYS from mainnet
# Testnet does not expose real market data endpoints
BINANCE_MARKET_REST = "https://api.binance.com"
BINANCE_MARKET_WS = "wss://stream.binance.com:9443"
BINANCE_FUTURES_REST = (
    "https://testnet.binancefuture.com"
    if USE_TESTNET
    else "https://fapi.binance.com"
)

# ---------------------------------------------------------------------------
# Watchlist
# ---------------------------------------------------------------------------
TOP_GAINERS_REFRESH_MINUTES: int = 5
MAX_WATCHLIST_SIZE: int = 50
MIN_VOLUME_USD: float = 300_000        # Micro-cap mínimo ($300K diario)
MAX_VOLUME_USD: float = 10_000_000     # Micro-cap máximo ($10M diario)
MIN_PRICE_CHANGE_24H: float = 5.0      # Token ya moviéndose (≥5% en 24h)
QUOTE_ASSET: str = "USDT"

# Fallback — solo cuando API es inalcanzable
# ADVERTENCIA: estos son large-caps, no micro-caps
# Reemplazar con tokens micro-cap reales si hay corte de API frecuente
# NOTA: FTTUSDT eliminado (FTX token delistado de Binance)
DEFAULT_WATCHLIST: list = [
    "HBARUSDT", "FETUSDT", "IOTAUSDT", "ZILUSDT", "ONTUSDT",
    "CTKUSDT", "BNTUSDT", "STMXUSDT", "LRCUSDT", "CKBUSDT",
    "MDTUSDT", "VOXELUSDT", "MBLUSDT", "FORTHUSDT", "ALPACAUSDT",
    "WINGUSDT", "OAXUSDT", "TLMUSDT", "CELRUSDT", "SFPUSDT",
    "BTCUSDT",   # BUG-06: reference ticker for btc_correlation signal
]

# ---------------------------------------------------------------------------
# WebSocket streams
# ---------------------------------------------------------------------------
WS_RECONNECT_INITIAL_DELAY: float = 1.0   # seconds
WS_RECONNECT_MAX_DELAY: float = 60.0      # seconds
WS_RECONNECT_FACTOR: float = 2.0
ORDERBOOK_DEPTH_LEVELS: int = 20
ORDERBOOK_UPDATE_MS: int = 100

# ---------------------------------------------------------------------------
# Volume forensics thresholds
# ---------------------------------------------------------------------------
VOLUME_SPIKE_SUSPICIOUS: float = 10.0    # x times 20-day average
VOLUME_SPIKE_HIGH_ALERT: float = 30.0    # x times 20-day average
VOLUME_BASELINE_CANDLES: int = 200       # candles used for baseline average
PRE_PUMP_LOOKBACK_HOURS: int = 48        # hours to look back for pre-pump buildup
PRE_PUMP_RECENT_HOURS: int = 6           # recent window for comparison
WASH_TRADING_THRESHOLD: float = 0.6      # score above this = wash trading
WASH_TRADING_WINDOW_SECONDS: int = 60    # window to detect circular trades

# ---------------------------------------------------------------------------
# Order book analysis thresholds
# ---------------------------------------------------------------------------
SPOOF_SCORE_THRESHOLD: float = 0.7       # above = spoofing detected
SPOOF_ORDER_LIFETIME_MS: int = 5_000     # order must vanish within 5 seconds
SPOOF_SNAPSHOT_INTERVAL_MS: int = 500    # compare OB every 500ms
BID_WALL_MIN_PCT: float = 0.03           # single order > 3% total bid liquidity
ASK_DRAIN_WINDOW: int = 10               # snapshots to measure drain rate
OBI_STRONG_BUY: float = 0.7             # OBI above = strong buy pressure
OBI_STRONG_SELL: float = -0.3            # OBI below = strong sell pressure
OBI_SHIFT_CANDLES: int = 2               # candles to detect OBI shift

# ---------------------------------------------------------------------------
# Phase detector thresholds
# ---------------------------------------------------------------------------
ACCUMULATION_ATR_PCT: float = 0.015      # ATR < 1.5% for tight range
ACCUMULATION_VOLUME_MIN_X: float = 2.0   # Volume at least 2x baseline
ACCUMULATION_VOLUME_MAX_X: float = 5.0   # Volume at most 5x baseline
ACCUMULATION_WALLET_CONCENTRATION: float = 0.35  # top-10 wallets > 35% supply
IGNITION_VOLUME_SPIKE_X: float = 10.0   # Volume >10x in single 1m candle
IGNITION_SOCIAL_SPIKE_PCT: float = 300.0  # social mentions +300% in 30 min (kept for reference)
# Mathematical IGNITION thresholds — no external data required
IGNITION_ASK_DRAIN_3SNAP: float = 0.13   # avg ask absorption per snapshot over 3 snaps (≈35% total)
IGNITION_PRICE_VEL_MULT: float = 3.0     # current 1m velocity must be ≥ 3× last-10-candle mean
IGNITION_OBI_MIN: float = 0.70           # minimum OBI for sustained buy pressure (alineado con OBI_STRONG_BUY)
IGNITION_OBI_CONSECUTIVE: int = 3        # consecutive snapshots with OBI ≥ IGNITION_OBI_MIN
PUMP_MIN_GAIN_PCT: float = 0.30          # price up >30% from ignition
RSI_OVERBOUGHT: float = 85.0             # RSI > 85 on 5m = overbought
DISTRIBUTION_OBI_PEAK: float = 0.7      # OBI was this high
DISTRIBUTION_OBI_DROP: float = 0.3      # OBI drops below this in 2 candles
DUMP_PRICE_DROP_PCT: float = 0.08        # price drops >8% from recent peak
DUMP_CONSECUTIVE_SELL_CANDLES: int = 3   # sell vol > buy vol for N candles
PHASE_LOOKBACK_HOURS: int = 4            # lookback for phase detection

# ---------------------------------------------------------------------------
# Momentum classifier weights
# ---------------------------------------------------------------------------
GENUINE_SIGNALS: dict = {
    "verifiable_news": +30,
    "sector_correlation": +25,
    "btc_correlation": +20,
    "gradual_volume_buildup": +20,
    "large_market_cap": +15,
    "exchange_listing": +25,
    "consistent_buyer_profile": +10,
}

PD_SIGNALS: dict = {
    "volume_spike_30x": -30,
    "single_wallet_dominance": -25,
    "no_verifiable_news": -20,
    "micro_cap": -20,
    "spoofing_detected": -25,
    "pre_pump_wallet_movement": -30,
    "telegram_signal_spike": -20,
    "wash_trading_detected": -25,
    "rapid_price_reversal": -35,
}

GENUINE_SCORE_THRESHOLD: float = 40.0
PD_SCORE_THRESHOLD: float = -30.0

# ---------------------------------------------------------------------------
# Risk management
# ---------------------------------------------------------------------------
MAX_POSITION_SIZE_PCT: float = 0.20      # max 20% of capital per trade
DAILY_LOSS_LIMIT_PCT: float = 0.05       # stop trading if -5% on the day
MAX_CONCURRENT_POSITIONS: int = 3
MIN_RISK_REWARD: float = 1.5
KELLY_SAFETY_FRACTION: float = 0.5       # half-Kelly

# ---------------------------------------------------------------------------
# Short execution thresholds
# ---------------------------------------------------------------------------
PRICE_DROP_SHORT_ENTRY: float = 0.08     # 8% drop from peak to confirm dump
SHORT_STOP_LOSS_PCT: float = 0.05        # 5% above entry
SHORT_TARGET_1_PCT: float = 0.10         # -10% first target
SHORT_TARGET_2_PCT: float = 0.25         # -25% second target
SHORT_TARGET_3_PCT: float = 0.40         # -40% third target
SHORT_TRAILING_PCT: float = 0.08         # 8% trailing for final tranche
SHORT_FUNDING_RATE_MIN: float = 0.0      # funding must be positive

# ---------------------------------------------------------------------------
# Exit manager
# ---------------------------------------------------------------------------
TRANCHE_SIZE: float = 0.25               # 25% per tranche

# ---------------------------------------------------------------------------
# Technical indicators
# ---------------------------------------------------------------------------
RSI_PERIOD: int = 14
ATR_PERIOD: int = 14
BB_PERIOD: int = 20
BB_STD: float = 2.0
EMA_FAST: int = 9
EMA_SLOW: int = 21

# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------
TELEGRAM_BOT_TOKEN: str = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID: str = os.getenv("TELEGRAM_CHAT_ID", "")
DISCORD_WEBHOOK_URL: str = os.getenv("DISCORD_WEBHOOK_URL", "")
ALERT_MIN_CONFIDENCE: float = 0.50       # only alert above 50% confidence

# ---------------------------------------------------------------------------
# CryptoPanic (news verification)
# ---------------------------------------------------------------------------
CRYPTOPANIC_API_KEY: str = os.getenv("CRYPTOPANIC_API_KEY", "")
CP_REFRESH_SECONDS: int = 300            # refresh news cache every 5 minutes
CP_NEWS_MAX_AGE_HOURS: int = 6           # only count news published in last 6 hours

# ---------------------------------------------------------------------------
# CoinGecko (market cap + sector correlation)
# ---------------------------------------------------------------------------
COINGECKO_API_KEY: str = os.getenv("COINGECKO_API_KEY", "")   # optional demo key
MARKET_DATA_REFRESH_SECONDS: int = 3600   # refresh market cap every 1 hour
SECTOR_MIN_TOKENS_MOVING: int = 3         # min tokens moving in same direction → sector move
SECTOR_MOVE_PCT: float = 5.0              # % move in 24h to count as "moving"

# ---------------------------------------------------------------------------
# On-chain
# ---------------------------------------------------------------------------
ETHERSCAN_API_KEY: str = os.getenv("ETHERSCAN_API_KEY", "")
BSCSCAN_API_KEY: str = os.getenv("BSCSCAN_API_KEY", "")
ONCHAIN_WALLET_CONCENTRATION_THRESHOLD: float = 0.35

# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------
DB_PATH: str = os.path.join(_HERE, "pd_detector.db")
LOG_FILE: str = os.path.join(_HERE, "pd_detector.log")
LOG_MAX_BYTES: int = 10 * 1024 * 1024   # 10 MB
LOG_BACKUP_COUNT: int = 5

# ---------------------------------------------------------------------------
# Dashboard refresh
# ---------------------------------------------------------------------------
DASHBOARD_REFRESH_SECONDS: float = 1.0

# ---------------------------------------------------------------------------
# Detection-only mode (no order execution)
# ---------------------------------------------------------------------------
DETECTION_ONLY: bool = os.getenv("DETECTION_ONLY", "true").lower() == "true"
