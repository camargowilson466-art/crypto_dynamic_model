"""
liquidity.py
================================================================
Estimacion de la liquidez del mercado desde el order book.

estimate_liquidity        — top 20 niveles (version original)
estimate_liquidity_depth  — rango ±1% del precio (version mejorada)
"""


def estimate_liquidity(orderbook: dict) -> float:
    """
    Estima la liquidez sumando los top-20 niveles de bids y asks.
    Metodo original — rapido pero puede incluir ordenes alejadas.
    """
    bids = orderbook["bids"]
    asks = orderbook["asks"]

    bid_liquidity = sum(price * volume for price, volume in bids[:20])
    ask_liquidity = sum(price * volume for price, volume in asks[:20])

    return bid_liquidity + ask_liquidity


def estimate_liquidity_depth(orderbook: dict,
                              mid_price: float,
                              pct:       float = 0.01) -> float:
    """
    Estima la liquidez efectiva usando solo ordenes dentro del
    rango [mid_price*(1-pct), mid_price*(1+pct)].

    pct=0.01  →  ±1% del precio actual (defecto)

    Representa mejor la profundidad real ejecutable del mercado.
    Cae a estimate_liquidity como fallback si el rango no captura
    ninguna orden (spread muy amplio).
    """
    bids  = orderbook["bids"]
    asks  = orderbook["asks"]
    lower = mid_price * (1.0 - pct)
    upper = mid_price * (1.0 + pct)

    bid_liq = sum(p * v for p, v in bids if p >= lower)
    ask_liq = sum(p * v for p, v in asks if p <= upper)
    total   = bid_liq + ask_liq

    # Fallback si el rango es demasiado estrecho
    if total == 0.0:
        return estimate_liquidity(orderbook)
    return total
