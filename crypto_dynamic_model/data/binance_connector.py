import ccxt

def connect():
    exchange = ccxt.binance({
        "enableRateLimit": True,
        "options": {
            "defaultType": "future",    # futuros perpetuos USDT-M
        },
    })
    return exchange


def validate_symbol(exchange, symbol: str) -> bool:
    """
    Verifica que el par exista en Binance.
    Carga los mercados (se cachea automaticamente en ccxt).
    """
    try:
        markets = exchange.load_markets()
        return symbol in markets
    except Exception:
        return False