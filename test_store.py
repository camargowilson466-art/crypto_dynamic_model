# Guardar como test_store.py en la raíz del proyecto y correr:
# python test_store.py

import sys
sys.path.insert(0, "crypto_dynamic_model")

from data.binance_connector import connect
from data.market_store import get_store
from scanner.momentum_scanner import _fetch_ohlcv

exchange = connect()
store = get_store()

# Probar con 5 símbolos representativos
test_syms = [
    "QTUM/USDT:USDT",
    "BTC/USDT:USDT",
    "SOL/USDT:USDT",
    "MON/USDT:USDT",
    "ETH/USDT:USDT",
]

for sym in test_syms:
    sym_clean = (sym
                 .replace("/USDT:USDT", "USDT")
                 .replace("/USDT", "USDT"))
    df = store.get_klines(sym_clean, "15m", dias=30)
    status = f"OK {len(df)}v" if df is not None else "None"
    print(f"[STORE_TEST] {sym} → {sym_clean} → {status}")
