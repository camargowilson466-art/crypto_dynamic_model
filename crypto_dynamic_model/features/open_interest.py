import requests
import pandas as pd


def get_open_interest(symbol) -> float:
    """Retorna el open interest actual del par en Binance Futures."""
    url    = "https://fapi.binance.com/fapi/v1/openInterest"
    params = {"symbol": symbol.replace("/", "")}
    r      = requests.get(url, params=params, timeout=10)
    data   = r.json()
    if "openInterest" not in data:
        return 0.0
    return float(data["openInterest"])


def get_open_interest_history(symbol, period="1h", limit=500):
    """
    Retorna el historial de open interest desde Binance Futures.

    Endpoint: GET /futures/data/openInterestHist
    Periodos validos: 5m 15m 30m 1h 2h 4h 6h 12h 1d

    Retorna un DataFrame con columnas:
      timestamp, sumOpenInterest, sumOpenInterestValue
    o None si el simbolo no tiene datos futures.
    """
    url = "https://fapi.binance.com/futures/data/openInterestHist"
    params = {
        "symbol": symbol.replace("/", ""),
        "period": period,
        "limit":  limit,
    }
    try:
        r    = requests.get(url, params=params, timeout=10)
        data = r.json()
        if not isinstance(data, list) or len(data) == 0:
            return None
        df = pd.DataFrame(data)
        df["sumOpenInterest"]      = df["sumOpenInterest"].astype(float)
        df["sumOpenInterestValue"] = df["sumOpenInterestValue"].astype(float)
        df["timestamp"]            = pd.to_datetime(
            df["timestamp"].astype("int64"), unit="ms"
        )
        return df.sort_values("timestamp").reset_index(drop=True)
    except Exception:
        return None