"""
trading/binance_backtester.py
=============================
Backtester unificado con walk-forward optimization.

PRINCIPIO FUNDAMENTAL:
    El bot aprende EXCLUSIVAMENTE de datos históricos de Binance.
    Nunca de paper_trades.csv ni de ningún archivo interno.
    Los reinicios del bot no contaminan nada porque la fuente
    de verdad es Binance — permanente e inmutable.

Flujo:
    Binance histórico (120d)
        → Scanner replay (sin look-ahead)
        → Walk-forward (train ~60d / val 30d / paso 30d)
        → Entrenamiento (pesos + Markov + Kelly + HMM)
        → Validación (rechaza overfitting)
        → calibration.json actualizado (atómico)

Uso:
    from trading.binance_backtester import run_backtest
    result = run_backtest()
"""

from __future__ import annotations

import json
import os
import pickle
import statistics
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import requests

# ─── Constantes ────────────────────────────────────────────────────────────────

BASE_URL   = "https://fapi.binance.com"
# Ruta absoluta: trading/ → crypto_dynamic_model/ → calibration.json
CALIB_FILE = str(Path(__file__).parent.parent / "calibration.json")

# Claves que el calibrador NUNCA debe sobrescribir (configuración manual)
_CLAVES_PROTEGIDAS = [
    "ode_config", "ews_config", "entrada_diferida",
    "TP1_ATR_MULT", "TP2_ATR_MULT", "TP3_ATR_MULT",
    "bear_filter", "SL_ATR_MULT",
    "SCORE_ACCUMULATION", "SCORE_MIN_OPEN",
]

_CALIB_MIN_INTERVAL_H = 1
_CPD_15M = 96    # candles per day @ 15m
_CPD_1H  = 24    # candles per day @ 1h

_BLACKLIST = frozenset({
    "USDC", "BUSD", "TUSD", "FDUSD", "DAI",
    "USDP", "LUSD", "FRAX", "USDD", "USDT",
})

# Pesos por defecto si calibration.json no existe
_DEFAULT_PESOS = {"M": 0.30, "V": 0.25, "A": 0.20, "E": 0.15, "MA": 0.10}

# Umbrales de señal (espejo exacto de momentum_scanner.py)
_SCORE_HIGH_PUMP    = 60.0
_SCORE_MOMENTUM     = 45.0
_SCORE_ACCUMULATION = 30.0

# MomDir thresholds (momentum_scanner.py:MOM_DIR_ACCEL_STRONG/SOFT)
_MOM_ACCEL_STRONG = 0.5
_MOM_ACCEL_SOFT   = 0.1

# Mínimo n de transiciones para guardar cadena de Markov
_MARKOV_MIN_N = 30

# ─── Caché local ──────────────────────────────────────────────────────────────

CACHE_DIR = Path("data/backtester_cache")

# TTL en segundos por tipo de datos
CACHE_TTL: dict[str, int] = {
    "universe":    2 * 3600,   #  2h
    "ohlcv_15m":   6 * 3600,   #  6h
    "ohlcv_1h":   12 * 3600,   # 12h
    "taker_ratio": 4 * 3600,   #  4h
    "funding":     8 * 3600,   #  8h
    "oi":          4 * 3600,   #  4h
}


def _cache_path(tipo: str, key: str) -> Path:
    """Ruta del archivo de caché para un tipo y clave dados."""
    safe_key = key.replace("/", "_").replace(":", "_")
    return CACHE_DIR / f"{tipo}__{safe_key}.json"


def _cache_read(tipo: str, key: str):
    """
    Lee la caché si existe y no ha expirado.
    Devuelve los datos cacheados o None si miss/expirado.
    """
    path = _cache_path(tipo, key)
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as f:
            entry = json.load(f)
        ttl = CACHE_TTL.get(tipo, 3600)
        age = time.time() - entry["ts"]
        if age > ttl:
            path.unlink(missing_ok=True)
            return None
        return entry["data"]
    except Exception:
        return None


def _cache_write(tipo: str, key: str, data) -> None:
    """Escribe datos en la caché con timestamp actual."""
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = _cache_path(tipo, key)
        tmp  = path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"ts": time.time(), "data": data}, f)
        tmp.replace(path)
    except Exception:
        pass


def _cache_invalidate() -> None:
    """Elimina archivos de caché expirados (limpieza automática al inicio)."""
    if not CACHE_DIR.exists():
        return
    now = time.time()
    removed = 0
    for p in CACHE_DIR.glob("*.json"):
        try:
            with open(p, encoding="utf-8") as f:
                entry = json.load(f)
            tipo = p.stem.split("__")[0]
            ttl  = CACHE_TTL.get(tipo, 3600)
            if now - entry["ts"] > ttl:
                p.unlink(missing_ok=True)
                removed += 1
        except Exception:
            p.unlink(missing_ok=True)
            removed += 1
    if removed:
        print(f"[BT] Cache: {removed} archivos expirados eliminados")


# ══════════════════════════════════════════════════════════════════════════════
# CAPA 1 — Datos (Binance API — siempre dinámica, nunca hardcodeada)
# ══════════════════════════════════════════════════════════════════════════════

def _get_universe(top_n: int = 100, vol_minimo: float = 1_000_000) -> list[str]:
    """
    Top N pares de Binance Futures por volumen 24h.
    Mismo filtro que binance_calibrator: precio, vol mínimo, blacklist.
    Cache TTL: 2h.
    """
    cache_key = f"universe_{top_n}"
    cached = _cache_read("universe", cache_key)
    if cached is not None:
        print(f"[BT] Universo: {len(cached)} pares (cache)")
        return cached

    try:
        r = requests.get(f"{BASE_URL}/fapi/v1/ticker/24hr", timeout=15)
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        print(f"[BT] Error obteniendo universo: {e}")
        return []

    pares = []
    for t in data:
        symbol = t.get("symbol", "")
        if not symbol.endswith("USDT"):
            continue
        base = symbol[:-4]
        if base in _BLACKLIST:
            continue
        try:
            precio  = float(t.get("lastPrice",   0) or 0)
            vol_24h = float(t.get("quoteVolume", 0) or 0)
        except (ValueError, TypeError):
            continue
        if precio < 0.0005 or precio > 50_000:
            continue
        if vol_24h < vol_minimo:
            continue
        pares.append((symbol, vol_24h))

    pares.sort(key=lambda x: x[1], reverse=True)
    result = [p[0] for p in pares[:top_n]]
    print(f"[BT] Universo: {len(result)} pares desde Binance")
    _cache_write("universe", cache_key, result)
    return result


def _get_ohlcv(symbol: str, interval: str = "15m", dias: int = 120) -> list:
    """
    OHLCV histórico con paginación automática.
    dias=120 para scanner 15m, dias=180 para HMM 1h.
    Intenta MarketStore local primero (instantáneo).
    Fallback: caché JSON → descarga directa de Binance.
    Cache TTL: 6h (15m) / 12h (1h).
    """
    # ── Intentar desde MarketStore (instantáneo desde disco) ─────────────
    try:
        from data.market_store import get_store as _gs
        import numpy as _np
        _df = _gs().get_klines(symbol, interval, dias=dias)
        if _df is not None and len(_df) >= 50:
            _reset = _df.reset_index()
            # .timestamp() da segundos float → *1000 = ms (funciona en cualquier pandas)
            _ts_ms = _reset["ts"].apply(lambda t: int(t.timestamp() * 1000)).values
            _data  = _reset[["open", "high", "low", "close", "volume"]].values
            return [[int(_ts_ms[_i])] + list(_data[_i])
                    for _i in range(len(_ts_ms))]
    except Exception:
        pass

    # ── Fallback: caché JSON ──────────────────────────────────────────────
    tipo_cache = f"ohlcv_{interval}"
    cache_key  = f"{symbol}_{dias}d"
    cached = _cache_read(tipo_cache, cache_key)
    if cached is not None:
        return cached

    cpd    = _CPD_15M if interval == "15m" else _CPD_1H
    target = dias * cpd
    limit  = 1500
    klines = []

    end_ts = None   # None = ahora (Binance devuelve las más recientes)

    while len(klines) < target:
        params: dict = {"symbol": symbol, "interval": interval, "limit": limit}
        if end_ts is not None:
            params["endTime"] = end_ts

        for attempt in range(3):
            try:
                r = requests.get(f"{BASE_URL}/fapi/v1/klines", params=params, timeout=15)
                if r.status_code == 429:
                    time.sleep(2 ** attempt)
                    continue
                if r.status_code != 200:
                    return klines[::-1]   # devolver lo que tenemos
                batch = r.json()
                break
            except Exception:
                time.sleep(2 ** attempt)
        else:
            break   # 3 intentos fallidos

        if not batch:
            break

        klines = batch + klines           # prepend (orden cronológico)
        end_ts = int(batch[0][0]) - 1    # retroceder antes de la primera vela descargada

        if len(batch) < limit:
            break   # no hay más datos disponibles

    result = klines[-target:] if len(klines) > target else klines
    if result:
        _cache_write(tipo_cache, cache_key, result)
    return result


def _get_taker_ratio(symbol: str, period: str = "5m", limit: int = 500) -> dict:
    """Retorna {timestamp_ms: bs_ratio}. Límite ~41h en 5m. Cache TTL: 4h."""
    cached = _cache_read("taker_ratio", symbol)
    if cached is not None:
        # JSON keys son strings; convertir a int
        return {int(k): v for k, v in cached.items()}

    try:
        r = requests.get(f"{BASE_URL}/futures/data/takerlongshortRatio", params={
            "symbol": symbol, "period": period, "limit": limit,
        }, timeout=15)
        if r.status_code != 200:
            return {}
        result: dict[int, float] = {}
        for d in r.json():
            try:
                buy_vol  = float(d.get("buyVol",  0) or 0)
                sell_vol = float(d.get("sellVol", 0) or 0)
                total    = buy_vol + sell_vol
                ratio    = buy_vol / total if total > 1e-9 else 0.5
                result[int(d["timestamp"])] = ratio
            except (KeyError, ValueError, TypeError):
                pass
        if result:
            _cache_write("taker_ratio", symbol, result)
        return result
    except Exception:
        return {}


def _get_funding(symbol: str, limit: int = 1000) -> dict:
    """Retorna {timestamp_ms: funding_rate}. Para HMM. Cache TTL: 8h."""
    cached = _cache_read("funding", symbol)
    if cached is not None:
        return {int(k): v for k, v in cached.items()}

    try:
        r = requests.get(f"{BASE_URL}/fapi/v1/fundingRate", params={
            "symbol": symbol, "limit": limit,
        }, timeout=15)
        if r.status_code != 200:
            return {}
        result: dict[int, float] = {}
        for d in r.json():
            try:
                result[int(d["fundingTime"])] = float(d.get("fundingRate", 0) or 0)
            except (KeyError, ValueError, TypeError):
                pass
        if result:
            _cache_write("funding", symbol, result)
        return result
    except Exception:
        return {}


def _get_oi(symbol: str, period: str = "1h", limit: int = 500) -> dict:
    """Retorna {timestamp_ms: oi_change_pct}. Para HMM. Cache TTL: 4h."""
    cached = _cache_read("oi", symbol)
    if cached is not None:
        return {int(k): v for k, v in cached.items()}

    try:
        r = requests.get(f"{BASE_URL}/futures/data/openInterestHist", params={
            "symbol": symbol, "period": period, "limit": limit,
        }, timeout=15)
        if r.status_code != 200:
            return {}
        hist = r.json()
        result: dict[int, float] = {}
        for j in range(1, len(hist)):
            try:
                ts  = int(hist[j]["timestamp"])
                oi  = float(hist[j].get("sumOpenInterest", 0) or 0)
                oi0 = float(hist[j - 1].get("sumOpenInterest", 1) or 1)
                result[ts] = (oi - oi0) / oi0 * 100 if oi0 > 0 else 0.0
            except (KeyError, ValueError, TypeError):
                pass
        if result:
            _cache_write("oi", symbol, result)
        return result
    except Exception:
        return {}


# ══════════════════════════════════════════════════════════════════════════════
# CAPA 2 — Scanner replay (CRÍTICO: sin look-ahead, fórmulas idénticas)
# ══════════════════════════════════════════════════════════════════════════════

def _atr_series(highs: list, lows: list, closes: list, window: int = 14) -> list[float]:
    """ATR-14 (Wilder 1978). Idéntico al cálculo de risk_engine.py / momentum_scanner.py."""
    tr = []
    for j in range(1, len(closes)):
        tr.append(max(
            highs[j] - lows[j],
            abs(highs[j] - closes[j - 1]),
            abs(lows[j]  - closes[j - 1]),
        ))
    # rolling mean window
    atr = []
    for j in range(len(tr)):
        start = max(0, j - window + 1)
        atr.append(sum(tr[start: j + 1]) / (j - start + 1))
    return atr


def _ema(arr: list[float], span: int = 3) -> list[float]:
    """EMA con alpha = 2/(span+1)."""
    if not arr:
        return []
    alpha  = 2.0 / (span + 1)
    result = [arr[0]]
    for v in arr[1:]:
        result.append(alpha * v + (1 - alpha) * result[-1])
    return result


def _precompute_indicators(klines: list) -> dict:
    """
    Pre-computa todos los indicadores sobre el array completo de klines.
    Transforma el inner loop de O(n²) a O(n).

    Todos los indicadores son backward-looking (sin look-ahead):
    - atr[i]       = ATR-14 usando solo klines[0..i]
    - vol_m20[i]   = media volumen últimas 20 velas
    - atr_m20[i]   = media ATR últimas 20 velas
    - atr_dur[i]   = velas consecutivas con ATR < atr_m20*0.70
    - dZ_s[i]      = EMA-3 de dZ/dt usando solo klines[0..i]
    - dZ_m20[i]    = media dZ_s últimas 20 velas
    - dZ_std20[i]  = σ dZ_s últimas 20 velas
    - ma5/18/99[i] = medias móviles rolling
    """
    n       = len(klines)
    closes  = np.array([float(k[4]) for k in klines])
    highs   = np.array([float(k[2]) for k in klines])
    lows    = np.array([float(k[3]) for k in klines])
    volumes = np.array([float(k[5]) for k in klines])

    # ── ATR-14 rolling ────────────────────────────────────────────────────────
    hl = highs[1:] - lows[1:]
    hc = np.abs(highs[1:] - closes[:-1])
    lc = np.abs(lows[1:]  - closes[:-1])
    tr = np.concatenate([[0.0], np.maximum(hl, np.maximum(hc, lc))])
    cs_tr = np.cumsum(tr)
    atr = np.zeros(n)
    for j in range(n):
        s       = max(0, j - 13)
        atr[j]  = (cs_tr[j] - (cs_tr[s - 1] if s > 0 else 0.0)) / (j - s + 1)

    # ── Rolling mean-20 helpers ───────────────────────────────────────────────
    def _rmean(arr: np.ndarray, w: int) -> np.ndarray:
        cs = np.concatenate([[0.0], np.cumsum(arr)])
        idx = np.arange(n)
        s   = np.maximum(0, idx - w + 1)
        return (cs[idx + 1] - cs[s]) / (idx - s + 1)

    vol_m20 = _rmean(volumes, 20)
    atr_m20 = _rmean(atr,     20)

    # ── ATR duration (velas consecutivas con ATR < umbral) ───────────────────
    atr_dur = np.zeros(n, dtype=np.int32)
    for j in range(1, n):
        umbral = atr_m20[j] * 0.70
        dur    = 0
        for k in range(j, max(j - 30, -1), -1):
            if atr[k] < umbral:
                dur += 1
            else:
                break
        atr_dur[j] = dur

    # ── Z series y dZdt ───────────────────────────────────────────────────────
    A_series = closes * volumes
    # eta[i] = sum(A[max(0,i-95):i+1]) / 24  (ventana 96 velas = 24h en 15m)
    cs_A   = np.concatenate([[0.0], np.cumsum(A_series)])
    idx    = np.arange(n)
    s96    = np.maximum(0, idx - 95)
    A_sum  = cs_A[idx + 1] - cs_A[s96]
    eta    = np.maximum(A_sum / 24.0, 1.0)
    Z      = A_series / eta

    # dZ/dt: diferencia hacia atrás (sin look-ahead) — dZ[0]=0
    dZdt = np.zeros(n)
    dZdt[1:] = Z[1:] - Z[:-1]

    # EMA-3 de dZdt
    alpha  = 0.5   # 2 / (3 + 1)
    dZ_s   = np.zeros(n)
    dZ_s[0] = dZdt[0]
    for j in range(1, n):
        dZ_s[j] = alpha * dZdt[j] + (1.0 - alpha) * dZ_s[j - 1]

    # Rolling mean-20 y σ-20 de dZ_s
    dZ_m20  = _rmean(dZ_s, 20)
    # σ = sqrt(E[x²] - E[x]²)
    dZ2_m20 = _rmean(dZ_s ** 2, 20)
    dZ_std20 = np.sqrt(np.maximum(dZ2_m20 - dZ_m20 ** 2, 0.0))
    dZ_std20 = np.maximum(dZ_std20, 1e-9)

    # ── MA rolling ────────────────────────────────────────────────────────────
    ma5  = _rmean(closes,  5)
    ma18 = _rmean(closes, 18)
    ma99 = _rmean(closes, 99)

    return {
        "closes":   closes,
        "volumes":  volumes,
        "atr":      atr,
        "atr_m20":  atr_m20,
        "atr_dur":  atr_dur,
        "vol_m20":  vol_m20,
        "dZ_s":     dZ_s,
        "dZ_m20":   dZ_m20,
        "dZ_std20": dZ_std20,
        "ma5":      ma5,
        "ma18":     ma18,
        "ma99":     ma99,
    }


def _replay_scanner(klines: list, i: int, taker_map: dict,
                    precomp: Optional[dict] = None) -> Optional[dict]:
    """
    Replica el scanner exacto sobre el punto histórico i.
    USA SOLO klines[0:i+1] — NUNCA datos de i+1 en adelante.

    Si se pasa precomp (de _precompute_indicators), usa lookups O(1).
    Sin precomp hace el cálculo original O(n) — mantenido para compatibilidad.

    Fórmulas idénticas a compute_scanner_score() en momentum_scanner.py.
    """
    if i < 50:
        return None

    if precomp is not None:
        # ── RUTA OPTIMIZADA: O(1) lookups ─────────────────────────────────────
        closes  = precomp["closes"]
        volumes = precomp["volumes"]

        if i < 1 or closes[i - 1] == 0:
            return None

        # M: Momentum
        mom_pct = (closes[i] - closes[i - 1]) / closes[i - 1] * 100.0
        M = min(50.0 + mom_pct * 12.5, 100.0) if mom_pct >= 0 \
            else max(50.0 + mom_pct * 5.0, 0.0)

        # V: Volume ratio
        vol_mean = precomp["vol_m20"][i]
        ratio_v  = volumes[i] / vol_mean if vol_mean > 1e-12 else 0.0
        V = min(max((ratio_v - 1.0) * 100.0, 0.0), 100.0)

        # A: ATR compression (intensidad + duración)
        atr_last = precomp["atr"][i]
        atr_mean = precomp["atr_m20"][i]
        if atr_mean > 1e-12:
            compression = max((atr_mean - atr_last) / atr_mean, 0.0)
            atr_intens  = min(compression * 200.0, 100.0)
            dur         = int(precomp["atr_dur"][i])
            if   dur < 4:  dur_score = 0.0
            elif dur < 8:  dur_score = 25.0
            elif dur < 16: dur_score = 60.0
            elif dur < 30: dur_score = 85.0
            else:          dur_score = 100.0
            A = atr_intens * 0.60 + dur_score * 0.40
        else:
            A = 0.0

        # E: Energy score
        dZdt_last = precomp["dZ_s"][i]
        dZdt_mean = precomp["dZ_m20"][i]
        dZdt_std  = precomp["dZ_std20"][i]
        if dZdt_std > 1e-12:
            sigmas = (dZdt_last - dZdt_mean) / dZdt_std
            E = float(min(max(sigmas / 3.0 * 100.0, 0.0), 100.0))
        else:
            E = 50.0 if dZdt_last > dZdt_mean else 0.0

        # MA: Alineación MA5 > MA18 > MA99
        cur  = closes[i]
        ma5  = precomp["ma5"][i]
        ma18 = precomp["ma18"][i]
        ma99 = precomp["ma99"][i]
        if   cur > ma5 > ma18 > ma99: MA = 100.0
        elif cur > ma18 > ma99:       MA = 60.0
        elif cur > ma99:              MA = 30.0
        else:                         MA = 0.0

        # Score
        score = (M * _DEFAULT_PESOS["M"] + V * _DEFAULT_PESOS["V"]
                 + A * _DEFAULT_PESOS["A"] + E * _DEFAULT_PESOS["E"]
                 + MA * _DEFAULT_PESOS["MA"])

        # MomDir
        n_mom = 8
        if (i >= n_mom * 2
                and closes[i - n_mom] != 0
                and closes[i - n_mom * 2] != 0):
            mom_recent = (closes[i]         - closes[i - n_mom])     / closes[i - n_mom]     * 100.0
            mom_prev   = (closes[i - n_mom] - closes[i - n_mom * 2]) / closes[i - n_mom * 2] * 100.0
            accel      = mom_recent - mom_prev
            if   accel >  _MOM_ACCEL_STRONG: mom_dir = "ACELERANDO"
            elif accel >  _MOM_ACCEL_SOFT:   mom_dir = "SUBIENDO"
            elif accel > -_MOM_ACCEL_SOFT:   mom_dir = "LATERAL"
            elif accel > -_MOM_ACCEL_STRONG: mom_dir = "BAJANDO"
            else:                            mom_dir = "COLAPSANDO"
        else:
            mom_dir = "NEUTRAL"

        ts_vela  = int(klines[i][0])
        bs_ratio = taker_map.get(ts_vela, 0.50)

        if score < _SCORE_ACCUMULATION or bs_ratio < 0.45:
            return None
        if mom_dir in ("BAJANDO", "COLAPSANDO"):
            return None

        signal_type = ("HIGH_PROB_PUMP" if score >= _SCORE_HIGH_PUMP
                       else "MOMENTUM_BUILD" if score >= _SCORE_MOMENTUM
                       else "ACCUMULATION")

        return {
            "score":       round(score, 2),
            "M":           round(M, 2),
            "V":           round(V, 2),
            "A":           round(A, 2),
            "E":           round(E, 2),
            "MA":          round(MA, 2),
            "signal_type": signal_type,
            "mom_dir":     mom_dir,
            "bs_ratio":    bs_ratio,
            "atr_last":    atr_last,
            "atr_pct":     atr_last / closes[i] * 100 if closes[i] > 0 else 0.0,
            "hora_utc":    datetime.utcfromtimestamp(ts_vela / 1000).hour,
            "ts":          ts_vela,
        }

    # ── RUTA ORIGINAL: O(n) — sin precomp (fallback) ──────────────────────────
    window = klines[: i + 1]
    cierres   = [float(k[4]) for k in window]
    volumenes = [float(k[5]) for k in window]
    altos     = [float(k[2]) for k in window]
    bajos     = [float(k[3]) for k in window]

    n = len(cierres)

    if len(cierres) < 2 or cierres[-2] == 0:
        return None
    mom_pct = (cierres[-1] - cierres[-2]) / cierres[-2] * 100.0
    M = min(50.0 + mom_pct * 12.5, 100.0) if mom_pct >= 0 \
        else max(50.0 + mom_pct * 5.0, 0.0)

    vol_mean = sum(volumenes[-20:]) / min(20, n)
    ratio_v  = volumenes[-1] / vol_mean if vol_mean > 1e-12 else 0.0
    V = min(max((ratio_v - 1.0) * 100.0, 0.0), 100.0)

    atr_arr  = _atr_series(altos, bajos, cierres)
    atr_last = atr_arr[-1] if atr_arr else 0.0
    atr_mean = sum(atr_arr[-20:]) / min(20, len(atr_arr)) if atr_arr else 1e-9

    if atr_mean > 1e-12:
        compression = max((atr_mean - atr_last) / atr_mean, 0.0)
        atr_intens  = min(compression * 200.0, 100.0)
        umbral = atr_mean * 0.70
        duracion = 0
        for v in reversed(atr_arr):
            if v < umbral: duracion += 1
            else:          break
        dur_score = (0.0 if duracion < 4 else 25.0 if duracion < 8
                     else 60.0 if duracion < 16 else 85.0 if duracion < 30 else 100.0)
        A = atr_intens * 0.60 + dur_score * 0.40
    else:
        A = 0.0

    window_24h = min(96, n)
    vol_24h_usdt = sum(cierres[-window_24h + j] * volumenes[-window_24h + j]
                       for j in range(window_24h))
    eta      = max(vol_24h_usdt / 24.0, 1.0)
    A_series = [c * v for c, v in zip(cierres, volumenes)]
    Z_series = [a / eta for a in A_series]
    if len(Z_series) >= 3:
        dZdt = [0.0] * len(Z_series)
        dZdt[0]  = Z_series[1] - Z_series[0]
        dZdt[-1] = Z_series[-1] - Z_series[-2]
        for j in range(1, len(Z_series) - 1):
            dZdt[j] = (Z_series[j + 1] - Z_series[j - 1]) / 2.0
    else:
        dZdt = [0.0] * len(Z_series)
    dZdt_smooth = _ema(dZdt, span=3)
    w20         = min(20, len(dZdt_smooth))
    dZdt_window = dZdt_smooth[-w20:]
    dZdt_last   = dZdt_smooth[-1]
    dZdt_mean   = sum(dZdt_window) / w20
    dZdt_std    = statistics.stdev(dZdt_window) if w20 > 1 else 1e-9
    if dZdt_std > 1e-12:
        E = float(min(max((dZdt_last - dZdt_mean) / dZdt_std / 3.0 * 100.0, 0.0), 100.0))
    else:
        E = 50.0 if dZdt_last > dZdt_mean else 0.0

    if n < 5:
        MA = 0.0
    else:
        ma5  = sum(cierres[-5:])          / 5
        ma18 = sum(cierres[-min(18,n):])  / min(18, n)
        ma99 = sum(cierres[-min(99,n):])  / min(99, n)
        cur  = cierres[-1]
        MA = (100.0 if cur > ma5 > ma18 > ma99
              else 60.0 if cur > ma18 > ma99
              else 30.0 if cur > ma99 else 0.0)

    score = (M * _DEFAULT_PESOS["M"] + V * _DEFAULT_PESOS["V"]
             + A * _DEFAULT_PESOS["A"] + E * _DEFAULT_PESOS["E"]
             + MA * _DEFAULT_PESOS["MA"])

    n_mom = 8
    if n >= n_mom * 2 and cierres[-n_mom] != 0 and cierres[-n_mom * 2] != 0:
        mom_recent = (cierres[-1]     - cierres[-n_mom])     / cierres[-n_mom]     * 100.0
        mom_prev   = (cierres[-n_mom] - cierres[-n_mom * 2]) / cierres[-n_mom * 2] * 100.0
        accel      = mom_recent - mom_prev
        if   accel >  _MOM_ACCEL_STRONG: mom_dir = "ACELERANDO"
        elif accel >  _MOM_ACCEL_SOFT:   mom_dir = "SUBIENDO"
        elif accel > -_MOM_ACCEL_SOFT:   mom_dir = "LATERAL"
        elif accel > -_MOM_ACCEL_STRONG: mom_dir = "BAJANDO"
        else:                            mom_dir = "COLAPSANDO"
    else:
        mom_dir = "NEUTRAL"

    ts_vela  = int(klines[i][0])
    bs_ratio = taker_map.get(ts_vela, 0.50)

    if score < _SCORE_ACCUMULATION or bs_ratio < 0.45:
        return None
    if mom_dir in ("BAJANDO", "COLAPSANDO"):
        return None

    signal_type = ("HIGH_PROB_PUMP" if score >= _SCORE_HIGH_PUMP
                   else "MOMENTUM_BUILD" if score >= _SCORE_MOMENTUM
                   else "ACCUMULATION")

    return {
        "score":       round(score, 2),
        "M":           round(M, 2),
        "V":           round(V, 2),
        "A":           round(A, 2),
        "E":           round(E, 2),
        "MA":          round(MA, 2),
        "signal_type": signal_type,
        "mom_dir":     mom_dir,
        "bs_ratio":    bs_ratio,
        "atr_last":    atr_last,
        "atr_pct":     atr_last / cierres[-1] * 100 if cierres[-1] > 0 else 0.0,
        "hora_utc":    datetime.utcfromtimestamp(ts_vela / 1000).hour,
        "ts":          ts_vela,
    }


def _simulate_result(
    klines: list,
    i_entry: int,
    sl_mult: float = 1.5,
    tp1_mult: float = 2.5,
    max_velas: int = 48,
    leverage: int = 1,
) -> tuple[str, float, int]:
    """
    Simula el resultado mirando SOLO velas futuras (i_entry+1 en adelante).
    max_velas=48 = 4 horas en velas de 15m (MAX_HOLD_HOURS_LONG).

    Retorna (exit_reason, pnl_pct, velas_hasta_cierre).
    exit_reason: "TP1" | "SL" | "TIMEOUT"
    pnl_pct escala con leverage y descuenta fees (Binance 0.1% round-trip × leverage).
    """
    precio_entrada = float(klines[i_entry][4])
    # ATR calculado desde la ventana PASADA (sin look-ahead)
    window_atr = klines[max(0, i_entry - 14): i_entry + 1]
    highs  = [float(k[2]) for k in window_atr]
    lows   = [float(k[3]) for k in window_atr]
    closes = [float(k[4]) for k in window_atr]
    if len(closes) > 1:
        atr_vals = [max(highs[j]-lows[j], abs(highs[j]-closes[j-1]), abs(lows[j]-closes[j-1]))
                    for j in range(1, len(closes))]
        atr = sum(atr_vals) / len(atr_vals)
    else:
        atr = precio_entrada * 0.01

    tp1 = precio_entrada + atr * tp1_mult
    sl  = precio_entrada - atr * sl_mult

    # PnL base (% de precio) escalado por leverage; fees reales 2026-04-04
    # Antes: 0.1% × leverage (sobreestimaba 2.5×)
    # Ahora: taker 0.040%×2 + slippage 0.030%×2 = 0.14% round-trip × leverage
    _FEE_ROUNDTRIP_PCT = 0.14        # 0.14% = (0.040 + 0.030)×2 lados
    _fee_pct      = _FEE_ROUNDTRIP_PCT * leverage
    pnl_tp1 = ((tp1 - precio_entrada) / precio_entrada * 100 * leverage - _fee_pct
               if precio_entrada > 0 else 0.0)
    pnl_sl  = ((sl  - precio_entrada) / precio_entrada * 100 * leverage - _fee_pct
               if precio_entrada > 0 else 0.0)

    for j in range(i_entry + 1, min(i_entry + max_velas + 1, len(klines))):
        alto = float(klines[j][2])
        bajo = float(klines[j][3])
        if alto >= tp1:
            return "TP1", pnl_tp1, j - i_entry
        if bajo <= sl:
            return "SL", pnl_sl, j - i_entry

    return "TIMEOUT", -_fee_pct, max_velas


# ══════════════════════════════════════════════════════════════════════════════
# CAPA 3 — Walk-Forward Engine
# ══════════════════════════════════════════════════════════════════════════════

def _split_windows(
    dias_total: int = 120,
    dias_train: int = 90,    # ventana total (train_real + val)
    dias_val:   int = 30,
    paso:       int = 30,
) -> list[dict]:
    """
    Divide el historial en ventanas deslizantes.

    dias_train=90 → ventana completa de 90 días (60 train real + 30 val).
    El train real = dias_train - dias_val = 60 días.
    paso=30 → la ventana avanza 30 días en cada ciclo.

    Con dias_total=120, dias_train=90, dias_val=30, paso=30:
      Ciclo 1: train [0, 60d), val [60d, 90d)
      Ciclo 2: train [30d, 90d), val [90d, 120d) ← más reciente con datos completos
    """
    train_real = dias_train - dias_val   # días reales de entrenamiento (sin solapamiento)
    windows    = []
    start_dia  = 0
    ciclo      = 1

    while True:
        train_inicio_d = start_dia
        train_fin_d    = start_dia + train_real
        val_inicio_d   = train_fin_d
        val_fin_d      = train_fin_d + dias_val

        if val_fin_d > dias_total:
            break

        windows.append({
            "ciclo":        ciclo,
            "train_inicio": train_inicio_d * _CPD_15M,
            "train_fin":    train_fin_d    * _CPD_15M,
            "val_inicio":   val_inicio_d   * _CPD_15M,
            "val_fin":      val_fin_d      * _CPD_15M,
        })
        start_dia += paso
        ciclo     += 1

    return windows


def _check_overfit(
    train_wr: float,
    val_wr:   float,
    train_exp: float,
    val_exp:   float,
    n_trades_val: int,
    umbral_wr: float = 0.20,
) -> tuple[bool, str]:
    """
    Rechaza parámetros si hay overfitting.

    Criterios de rechazo:
    1. val_wr < train_wr × (1 - umbral_wr)  → WR cae >20% en validación
    2. val_exp < 0                           → expectancy negativa out-of-sample
    3. n_trades_val < 10                     → insuficientes trades para concluir
    """
    if n_trades_val < 10:
        return False, f"n_val={n_trades_val} < 10 (insuficiente)"
    if val_wr < train_wr * (1 - umbral_wr):
        return False, (
            f"WR cae {(train_wr-val_wr)/train_wr*100:.1f}% "
            f"(train={train_wr:.2%} val={val_wr:.2%})"
        )
    if val_exp < 0:
        return False, f"val_expectancy={val_exp:.4f} < 0"
    return True, "ok"


def _metricas(trades: list) -> dict:
    """Calcula win_rate, rr, expectancy sobre una lista de trades."""
    if not trades:
        return {"win_rate": 0.0, "rr": 0.0, "expectancy": -1.0, "n": 0}
    n      = len(trades)
    wins   = [t for t in trades if t["ganado"]]
    losses = [t for t in trades if not t["ganado"]]
    win_rate  = len(wins) / n
    avg_win   = sum(t["pnl_pct"] for t in wins)   / len(wins)   if wins   else 0.01
    avg_loss  = sum(t["pnl_pct"] for t in losses) / len(losses) if losses else -0.01
    rr        = avg_win / abs(avg_loss) if avg_loss else 1.0
    expectancy = win_rate * avg_win + (1 - win_rate) * avg_loss
    return {"win_rate": win_rate, "rr": rr, "expectancy": expectancy, "n": n}


def _run_cycle(
    trades_train: list,
    trades_val:   list,
    klines_1h_map: dict,
    funding_map:  dict,
    oi_map:       dict,
    hmm_enabled:  bool = True,
) -> dict:
    """
    Corre un ciclo completo de walk-forward:
    1. Entrena sobre trades_train
    2. Valida sobre trades_val
    3. Retorna métricas + parámetros entrenados
    """
    train_m = _metricas(trades_train)
    val_m   = _metricas(trades_val)

    ok, razon = _check_overfit(
        train_m["win_rate"], val_m["win_rate"],
        train_m["expectancy"], val_m["expectancy"],
        val_m["n"],
    )

    pesos   = _train_weights(trades_train)
    markov  = _train_markov(trades_train)
    kelly_s = _train_kelly(trades_train)

    hmm_ok = False
    if hmm_enabled and klines_1h_map:
        hmm_ok, _ = _train_hmm(klines_1h_map, funding_map, oi_map)

    return {
        "train":           train_m,
        "val":             val_m,
        "params":          {"pesos": pesos, "markov": markov, "kelly_por_señal": kelly_s},
        "hmm_ok":          hmm_ok,
        "overfit":         not ok,
        "overfit_razon":   razon,
    }


# ══════════════════════════════════════════════════════════════════════════════
# CAPA 4 — Entrenamiento de teorías
# ══════════════════════════════════════════════════════════════════════════════

def _train_weights(trades: list) -> dict:
    """
    Calibra los pesos M/V/A/E/MA por correlación de Pearson (ganado ~ componente).
    Suavizado 70/30 con pesos anteriores de calibration.json.
    """
    if not trades:
        return dict(_DEFAULT_PESOS)

    n = len(trades)
    pesos_raw: dict[str, float] = {}

    for comp in ("M", "V", "A", "E", "MA"):
        scores  = [t.get(comp, 50.0)    for t in trades]
        ganados = [float(t["ganado"])   for t in trades]
        try:
            med_s = sum(scores) / n
            med_g = sum(ganados) / n
            cov   = sum((s - med_s) * (g - med_g) for s, g in zip(scores, ganados))
            std_s = statistics.stdev(scores)  if n > 1 else 1e-9
            std_g = statistics.stdev(ganados) if n > 1 else 1e-9
            corr  = cov / (n * (std_s or 1e-9) * (std_g or 1e-9))
            pesos_raw[comp] = max(0.01, corr)
        except Exception:
            pesos_raw[comp] = _DEFAULT_PESOS[comp]

    total = sum(pesos_raw.values())
    pesos_nuevos = {k: v / total for k, v in pesos_raw.items()}

    # Suavizado 70% nuevo / 30% anterior
    pesos_ant = _DEFAULT_PESOS
    try:
        if os.path.exists(CALIB_FILE):
            with open(CALIB_FILE, encoding="utf-8") as f:
                _c = json.load(f)
            p = _c.get("pesos_score") or _c.get("pesos", {})
            if all(k in p for k in ("M", "V", "A", "E", "MA")):
                pesos_ant = p
    except Exception:
        pass

    pesos_blend = {
        k: round(0.70 * pesos_nuevos.get(k, 0.20) + 0.30 * pesos_ant.get(k, 0.20), 4)
        for k in ("M", "V", "A", "E", "MA")
    }
    total2 = sum(pesos_blend.values())
    return {k: round(v / total2, 4) for k, v in pesos_blend.items()}


def _train_markov(trades: list) -> dict:
    """
    Construye matriz de transición WIN/LOSS por par.
    Solo guarda si n_transiciones >= _MARKOV_MIN_N.
    Keys en formato "SOLUSDT" (sin /USDT).

    Retorna:
    {
      "SOLUSDT": {"WW": 0.51, "WL": 0.49, "LW": 0.45, "LL": 0.55, "n": 234},
      ...
    }
    """
    # Agrupar por símbolo en orden cronológico
    por_sym: dict[str, list] = defaultdict(list)
    for t in sorted(trades, key=lambda x: x.get("ts", 0)):
        sym = t.get("symbol", "")
        sym_clean = sym.replace("/USDT:USDT", "").replace("/USDT", "").replace("USDT", "") + "USDT"
        por_sym[sym_clean].append(1 if t["ganado"] else 0)

    markov: dict[str, dict] = {}
    for sym, seq in por_sym.items():
        if len(seq) < 2:
            continue
        WW = WL = LW = LL = 0
        for j in range(len(seq) - 1):
            prev, nxt = seq[j], seq[j + 1]
            if   prev == 1 and nxt == 1: WW += 1
            elif prev == 1 and nxt == 0: WL += 1
            elif prev == 0 and nxt == 1: LW += 1
            else:                        LL += 1

        n_tr = WW + WL + LW + LL
        if n_tr < _MARKOV_MIN_N:
            continue

        markov[sym] = {
            "WW": round(WW / (WW + WL) if (WW + WL) > 0 else 0.5, 3),
            "WL": round(WL / (WW + WL) if (WW + WL) > 0 else 0.5, 3),
            "LW": round(LW / (LW + LL) if (LW + LL) > 0 else 0.5, 3),
            "LL": round(LL / (LW + LL) if (LW + LL) > 0 else 0.5, 3),
            "n":  n_tr,
        }

    return markov


def _train_kelly(trades: list) -> dict:
    """
    Kelly Bayesiano por tipo de señal.

    Para cada signal_type con n >= 30:
      α_post = 3 + n_wins  (prior Beta(3,3))
      β_post = 3 + n_losses
      p_star = α_post / (α_post + β_post)
      b      = avg_win_pct / abs(avg_loss_pct)
      f_kelly = (b × p_star - (1 - p_star)) / b
      f_final = clamp(f_kelly × 0.25, 0.005, 0.05)

    Retorna:
    {
      "HIGH_PROB_PUMP": {"f": 0.064, "WR": 0.52, "RR": 1.82, "n": 485},
      ...
    }
    """
    por_tipo: dict[str, list] = defaultdict(list)
    for t in trades:
        por_tipo[t.get("signal_type", "ACCUMULATION")].append(t)

    result: dict[str, dict] = {}
    for sig_type, ts in por_tipo.items():
        n = len(ts)
        if n < 30:
            continue
        wins   = [t for t in ts if t["ganado"]]
        losses = [t for t in ts if not t["ganado"]]

        n_wins = len(wins)
        alpha_post = 3 + n_wins
        beta_post  = 3 + (n - n_wins)
        p_star     = alpha_post / (alpha_post + beta_post)
        q_star     = 1.0 - p_star

        avg_win  = sum(t["pnl_pct"] for t in wins)   / n_wins         if wins   else 0.01
        avg_loss = sum(t["pnl_pct"] for t in losses) / len(losses)     if losses else -0.01
        b        = avg_win / abs(avg_loss) if abs(avg_loss) > 1e-9 else 1.0

        f_kelly = (b * p_star - q_star) / b if b > 0 else 0.0
        f_qk    = max(0.005, min(0.05, f_kelly * 0.25))

        result[sig_type] = {
            "f":   round(f_qk, 5),
            "WR":  round(p_star, 3),
            "RR":  round(b, 3),
            "n":   n,
        }

    return result


def _train_hmm(
    klines_1h_map: dict,
    funding_map:   dict,
    oi_map:        dict,
    n_states: int = 3,
) -> tuple[bool, Optional[str]]:
    """
    Entrena HMM con algoritmo Baum-Welch.
    Solo corre si hmmlearn está instalado.

    Features por vela 1h (5 dimensiones):
      [retorno_1h, vol_ratio_20, atr_ratio_50, funding_rate, oi_change_pct]

    3 estados ocultos: 0=BULL_TRENDING, 1=LATERAL, 2=BEAR
    """
    try:
        from hmmlearn import hmm as hmmlearn_hmm
    except ImportError:
        print("[HMM] hmmlearn no instalado — saltando entrenamiento HMM")
        return False, None

    try:
        all_rows: list[list[float]] = []

        # Construir feature matrix concatenando todos los símbolos
        for symbol, klines in klines_1h_map.items():
            if len(klines) < 50:
                continue
            cierres   = [float(k[4]) for k in klines]
            volumenes = [float(k[5]) for k in klines]
            altos     = [float(k[2]) for k in klines]
            bajos     = [float(k[3]) for k in klines]

            atr_arr = _atr_series(altos, bajos, cierres)
            vol_mean_20  = [sum(volumenes[max(0, j-20):j+1]) / min(20, j+1) for j in range(len(volumenes))]
            atr_mean_50  = [sum(atr_arr[max(0, j-50):j+1]) / min(50, j+1) for j in range(len(atr_arr))]

            f_map = funding_map.get(symbol, {})
            o_map = oi_map.get(symbol, {})

            for j in range(1, len(cierres)):
                if cierres[j - 1] == 0:
                    continue
                ret_1h       = (cierres[j] - cierres[j - 1]) / cierres[j - 1]
                vol_ratio    = volumenes[j] / (vol_mean_20[j] or 1e-9)
                atr_ratio    = (atr_arr[j] if j < len(atr_arr) else 0) / (atr_mean_50[j] if j < len(atr_mean_50) else 1)
                ts_k         = int(klines[j][0])
                funding      = f_map.get(ts_k, 0.0)
                oi_chg       = o_map.get(ts_k, 0.0)
                all_rows.append([ret_1h, vol_ratio, atr_ratio, funding, oi_chg])

        if len(all_rows) < n_states * 10:
            return False, None

        X = np.array(all_rows, dtype=float)

        # Normalizar a media=0, std=1
        means = X.mean(axis=0)
        stds  = X.std(axis=0)
        stds[stds < 1e-9] = 1.0
        X_norm = (X - means) / stds

        model = hmmlearn_hmm.GaussianHMM(
            n_components=n_states,
            covariance_type="diag",
            n_iter=100,
            random_state=42,
        )
        model.fit(X_norm)

        # Guardar modelo + parámetros de normalización
        pkl_path = os.path.join("data", "regime_detector.pkl")
        os.makedirs("data", exist_ok=True)
        with open(pkl_path, "wb") as f:
            pickle.dump({"model": model, "means": means, "stds": stds}, f)

        log_lik = model.score(X_norm)
        print(f"[HMM] Modelo entrenado — log-likelihood={log_lik:.2f} estados={n_states}")
        return True, pkl_path

    except Exception as e:
        print(f"[HMM] Error entrenando HMM: {e}")
        return False, None


# ══════════════════════════════════════════════════════════════════════════════
# CAPA 5 — Validación
# ══════════════════════════════════════════════════════════════════════════════

def _validate_params(
    train_metrics: dict,
    val_metrics:   dict,
    modulos_requeridos: int = 2,
) -> tuple[bool, list[str]]:
    """
    Valida que los parámetros no tienen overfitting.

    Criterio global: si >= modulos_requeridos módulos fallan → rechazar todo.
    Retorna (aprobado, lista_de_módulos_fallidos).
    """
    fallidos: list[str] = []

    # pesos: WR no cae más del 20%
    ok_wr, razon_wr = _check_overfit(
        train_metrics["win_rate"], val_metrics["win_rate"],
        train_metrics["expectancy"], val_metrics["expectancy"],
        val_metrics["n"],
    )
    if not ok_wr:
        fallidos.append(f"pesos ({razon_wr})")

    # kelly: expectancy positiva en validación
    if val_metrics["expectancy"] < 0:
        fallidos.append(f"kelly (val_expectancy={val_metrics['expectancy']:.4f})")

    aprobado = len(fallidos) < modulos_requeridos
    return aprobado, fallidos


# ══════════════════════════════════════════════════════════════════════════════
# CAPA 6 — Output (merge atómico con calibration.json)
# ══════════════════════════════════════════════════════════════════════════════

def _save_calibration(
    params:     dict,
    ciclo_info: dict,
    ruta: str = CALIB_FILE,
) -> None:
    """
    Merge con calibration.json existente.
    NUNCA sobreescribe campos no listados.
    Escritura atómica: archivo temporal + os.replace().

    Campos que actualiza:
      actualizado_en, fuente, n_trades_simulados
      pesos_score (suavizado 70/30)
      pesos (alias para momentum_scanner.py)
      kelly_por_señal
      markov
      win_rate, rr_real, kelly_fraction (global — backward compat)
      mejores_horas_utc, peores_horas_utc, pnl_por_hora
      walk_forward
    """
    existente: dict = {}
    if os.path.exists(ruta):
        try:
            with open(ruta, encoding="utf-8") as f:
                existente = json.load(f)
        except Exception:
            pass

    nuevos = {
        "actualizado_en":     datetime.utcnow().isoformat(),
        "fuente":             "binance_backtester_walk_forward",
        "n_trades_simulados": ciclo_info.get("n_trades_total", 0),
        "pesos_score":        params.get("pesos", _DEFAULT_PESOS),
        "pesos":              params.get("pesos", _DEFAULT_PESOS),
        "kelly_por_señal":    params.get("kelly_por_señal", {}),
        "markov":             params.get("markov", {}),
        "win_rate":           round(ciclo_info.get("win_rate", 0.0), 4),
        "rr_real":            round(ciclo_info.get("rr", 0.0), 4),
        "kelly_fraction":     round(ciclo_info.get("kelly_fraction", 0.02), 4),
        "leverage_optimo":    ciclo_info.get("leverage_optimo", 1),
        "expectancy":         round(ciclo_info.get("expectancy", 0.0), 4),
        "mejores_horas_utc":  ciclo_info.get("mejores_horas", []),
        "peores_horas_utc":   ciclo_info.get("peores_horas", []),
        "pnl_por_hora":       ciclo_info.get("pnl_por_hora", {}),
        "walk_forward": {
            "ciclos_totales":    ciclo_info.get("ciclos_totales", 0),
            "ciclos_aprobados":  ciclo_info.get("ciclos_aprobados", 0),
            "train_dias":        ciclo_info.get("train_dias", 0),
            "val_dias":          ciclo_info.get("val_dias", 0),
            "overfit_rechazados": ciclo_info.get("overfit_rechazados", 0),
        },
    }

    merged = {**existente, **nuevos}

    # Garantía explícita: claves protegidas del existente nunca se pierden
    for _k in _CLAVES_PROTEGIDAS:
        if _k in existente and _k not in nuevos:
            merged[_k] = existente[_k]

    try:
        os.makedirs(os.path.dirname(os.path.abspath(ruta)) or ".", exist_ok=True)
        tmp = ruta + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(merged, f, indent=2, ensure_ascii=False)
        os.replace(tmp, ruta)
        print(f"[BT] calibration.json actualizado (atómico)")
    except Exception as e:
        print(f"[BT] Error guardando calibration.json: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# FUNCIÓN PÚBLICA PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

def run_backtest(
    top_n:           int   = 100,
    dias_total:      int   = 120,
    dias_train:      int   = 90,
    dias_val:        int   = 30,
    paso:            int   = 30,
    hmm_enabled:     bool  = True,
    forzar:          bool  = False,
    forzar_descarga: bool  = False,
    calib_path:      str   = CALIB_FILE,
) -> dict:
    """
    Función pública única. Orquesta las 6 capas.

    forzar_descarga=True: borra toda la caché antes de descargar.
    Nunca lanza excepciones hacia afuera — captura todo y retorna error en el dict.
    """
    global CALIB_FILE
    CALIB_FILE = calib_path

    # Gestión de caché
    if forzar_descarga and CACHE_DIR.exists():
        for _p in CACHE_DIR.glob("*.json"):
            _p.unlink(missing_ok=True)
        print("[BT] Cache: limpieza forzada completa")
    else:
        _cache_invalidate()

    try:
        # 1. Verificar si calibration.json es reciente
        if not forzar and os.path.exists(calib_path):
            try:
                with open(calib_path, encoding="utf-8") as f:
                    _c = json.load(f)
                ts_str  = _c.get("actualizado_en") or _c.get("ts", "2000-01-01")
                ts_clean = ts_str.split("+")[0].split("Z")[0]
                ts_calib = datetime.fromisoformat(ts_clean)
                if datetime.utcnow() - ts_calib < timedelta(hours=_CALIB_MIN_INTERVAL_H):
                    print(f"[BT] calibration.json reciente ({ts_calib.strftime('%H:%M')}) — skip")
                    with open(calib_path, encoding="utf-8") as f:
                        return {"ok": True, "skipped": True, **json.load(f)}
            except Exception:
                pass

        print(f"[BT] Iniciando walk-forward backtest ({dias_total}d, top {top_n} pares)...")

        # 2. Descargar universo
        simbolos = _get_universe(top_n=top_n)
        if not simbolos:
            return {"ok": False, "error": "No se pudo obtener universo de Binance"}

        # 3. Descargar OHLCV y simular señales para cada par
        todos_los_trades: list[dict] = []
        klines_1h_map:    dict       = {}
        funding_map:      dict       = {}
        oi_map:           dict       = {}

        for idx, sym in enumerate(simbolos, 1):
            try:
                print(f"[BT] {idx}/{len(simbolos)} {sym}", end="\r", flush=True)

                klines_15m = _get_ohlcv(sym, interval="15m", dias=dias_total + 30)
                taker_map  = _get_taker_ratio(sym, period="5m", limit=500)

                if len(klines_15m) < 60:
                    continue

                # Pre-computar indicadores una vez — O(n) en lugar de O(n²)
                _precomp = _precompute_indicators(klines_15m)

                for i in range(50, len(klines_15m) - 50):
                    señal = _replay_scanner(klines_15m, i, taker_map, precomp=_precomp)
                    if señal is None:
                        continue

                    # Leverage real: igual que el cap aplicado en risk_engine (max 2x)
                    try:
                        import json as _jbt
                        with open(calib_path, encoding="utf-8") as _fbt:
                            _lev_bt = int(_jbt.load(_fbt).get("leverage_optimo", 1))
                    except Exception:
                        _lev_bt = 1
                    _leverage_sim = min(_lev_bt * 2, 2)
                    resultado, pnl_pct, duracion = _simulate_result(
                        klines_15m, i, leverage=_leverage_sim
                    )
                    todos_los_trades.append({
                        "symbol":      sym,
                        "ganado":      1 if resultado == "TP1" else 0,
                        "pnl_pct":     pnl_pct,
                        "resultado":   resultado,
                        "duracion":    duracion,
                        "hora_utc":    señal["hora_utc"],
                        "signal_type": señal["signal_type"],
                        "M":           señal["M"],
                        "V":           señal["V"],
                        "A":           señal["A"],
                        "E":           señal["E"],
                        "MA":          señal["MA"],
                        "ts":          señal["ts"],
                        # Índice de vela para filtrado por ventana
                        "_i":          i,
                        "_n_klines":   len(klines_15m),
                    })

                # Datos 1h para HMM (solo primeros 20 pares para no saturar la API)
                if hmm_enabled and idx <= 20:
                    klines_1h = _get_ohlcv(sym, interval="1h", dias=180)
                    if len(klines_1h) >= 50:
                        klines_1h_map[sym] = klines_1h
                    funding_map[sym] = _get_funding(sym)
                    oi_map[sym]      = _get_oi(sym)
                    time.sleep(0.1)

                time.sleep(0.05)   # respetar rate limits Binance

            except Exception as e:
                print(f"\n[BT] {sym}: {type(e).__name__} — skip")
                continue

        print()  # nueva línea tras el \r

        if not todos_los_trades:
            return {"ok": False, "error": "Sin datos suficientes para calibrar"}

        n_total = len(todos_los_trades)
        print(f"[BT] {n_total} trades simulados sobre {len(simbolos)} pares")

        # 4. Walk-forward
        windows = _split_windows(dias_total, dias_train, dias_val, paso)
        if not windows:
            return {"ok": False, "error": "No hay suficiente historial para walk-forward"}

        print(f"[BT] Walk-forward: {len(windows)} ciclos")

        ciclos_aprobados     = 0
        overfit_rechazados   = 0
        ultimo_params_buenos = None
        ultimo_ciclo_info    = None

        for w in windows:
            # Filtrar trades por ventana usando índice de vela proporcional
            # Todos los trades tienen _i / _n_klines como fracción temporal [0,1]
            train_frac_ini = w["train_inicio"] / (dias_total * _CPD_15M)
            train_frac_fin = w["train_fin"]    / (dias_total * _CPD_15M)
            val_frac_ini   = w["val_inicio"]   / (dias_total * _CPD_15M)
            val_frac_fin   = w["val_fin"]      / (dias_total * _CPD_15M)

            trades_train = [
                t for t in todos_los_trades
                if train_frac_ini <= t["_i"] / t["_n_klines"] < train_frac_fin
            ]
            trades_val = [
                t for t in todos_los_trades
                if val_frac_ini <= t["_i"] / t["_n_klines"] < val_frac_fin
            ]

            if len(trades_train) < 30 or len(trades_val) < 10:
                print(f"[BT]   Ciclo {w['ciclo']}: skip (train={len(trades_train)} val={len(trades_val)})")
                continue

            ciclo_result = _run_cycle(
                trades_train, trades_val,
                klines_1h_map, funding_map, oi_map,
                hmm_enabled=hmm_enabled,
            )

            aprobado, fallidos = _validate_params(
                ciclo_result["train"], ciclo_result["val"]
            )

            print(
                f"[BT]   Ciclo {w['ciclo']}: "
                f"train WR={ciclo_result['train']['win_rate']:.1%} "
                f"val WR={ciclo_result['val']['win_rate']:.1%} "
                f"{'OK' if aprobado else 'OVERFIT: ' + ', '.join(fallidos)}"
            )

            if aprobado:
                ciclos_aprobados += 1
                ultimo_params_buenos = ciclo_result["params"]
                ultimo_ciclo_info    = ciclo_result
            else:
                overfit_rechazados += 1

        # 5. Si ningún ciclo superó validación → conservar calibration.json anterior
        if ultimo_params_buenos is None:
            print("[BT] TODOS los ciclos fallaron validación — calibration.json no modificado")
            return {
                "ok":                  False,
                "error":               "Overfitting detectado en todos los ciclos",
                "ciclos_totales":      len(windows),
                "ciclos_aprobados":    0,
                "overfit_rechazados":  overfit_rechazados,
                "overfitting_detectado": True,
                "hmm_entrenado":       False,
            }

        # 6. Calcular métricas globales del último ciclo aprobado
        val_m = ultimo_ciclo_info["val"]
        win_rate = val_m["win_rate"]
        rr_real  = val_m["rr"]
        expectancy = val_m["expectancy"]
        n_trades   = val_m["n"]

        # Kelly fraction global (Quarter-Kelly)
        if win_rate > 0 and rr_real > 0:
            kf_full = win_rate - (1 - win_rate) / rr_real
            kelly_f = max(0.01, min(0.25, kf_full * 0.25))
        else:
            kelly_f = 0.02

        leverage = 3 if kelly_f >= 0.10 else (2 if kelly_f >= 0.05 else 1)

        # PnL por hora UTC (de TODOS los trades simulados — mayor muestra)
        por_hora: dict = defaultdict(list)
        for t in todos_los_trades:
            por_hora[t["hora_utc"]].append(t["pnl_pct"])
        pnl_por_hora = {
            h: round(sum(v) / len(v), 4)
            for h, v in por_hora.items()
            if len(v) >= 5
        }
        mejores_horas = sorted(pnl_por_hora, key=pnl_por_hora.get, reverse=True)[:8]  # type: ignore[arg-type]
        peores_horas  = sorted(pnl_por_hora, key=pnl_por_hora.get)[:4]               # type: ignore[arg-type]

        ciclo_info_save = {
            "n_trades_total":   n_total,
            "win_rate":         win_rate,
            "rr":               rr_real,
            "expectancy":       expectancy,
            "kelly_fraction":   kelly_f,
            "leverage_optimo":  leverage,
            "mejores_horas":    [str(h) for h in mejores_horas],
            "peores_horas":     [str(h) for h in peores_horas],
            "pnl_por_hora":     {str(k): v for k, v in pnl_por_hora.items()},
            "ciclos_totales":   len(windows),
            "ciclos_aprobados": ciclos_aprobados,
            "overfit_rechazados": overfit_rechazados,
            "train_dias":       dias_train - dias_val,
            "val_dias":         dias_val,
        }

        # 7. Guardar calibration.json (atómico)
        _save_calibration(ultimo_params_buenos, ciclo_info_save, ruta=calib_path)

        print(
            f"[BT] Completado — WR={win_rate:.1%} RR={rr_real:.2f}x "
            f"Kelly={kelly_f:.3f} Lev={leverage}x "
            f"({ciclos_aprobados}/{len(windows)} ciclos aprobados)"
        )

        return {
            "ok":                  True,
            "ciclos_totales":      len(windows),
            "ciclos_aprobados":    ciclos_aprobados,
            "overfit_rechazados":  overfit_rechazados,
            "win_rate":            round(win_rate, 4),
            "rr_real":             round(rr_real, 4),
            "expectancy":          round(expectancy, 4),
            "n_trades":            n_trades,
            "overfitting_detectado": overfit_rechazados > 0,
            "hmm_entrenado":       any(c.get("hmm_ok") for c in [ultimo_ciclo_info] if c),
            "error":               None,
        }

    except Exception as e:
        import traceback
        return {
            "ok":    False,
            "error": f"{type(e).__name__}: {e}",
            "trace": traceback.format_exc(),
        }


# ══════════════════════════════════════════════════════════════════════════════
# ALIAS DE COMPATIBILIDAD — Thread 8 de live_mode.py llama calibrar_desde_binance()
# ══════════════════════════════════════════════════════════════════════════════

def calibrar_desde_binance(
    exchange=None,
    dias:            int  = 7,
    top_n:           int  = 100,
    forzar:          bool = False,
    forzar_descarga: bool = False,
) -> dict:
    """
    Alias de compatibilidad con binance_calibrator.py.
    El parámetro 'exchange' se ignora — el backtester usa requests directamente.
    'dias' se mapea a dias_total=max(dias*3, 90).
    """
    dias_total = max(dias * 3, 90)
    run_backtest(
        top_n=top_n,
        dias_total=dias_total,
        forzar=forzar,
        forzar_descarga=forzar_descarga,
    )
    try:
        with open(CALIB_FILE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


# ══════════════════════════════════════════════════════════════════════════════
# TEST / EJECUCIÓN DIRECTA
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys

    print("=" * 70)
    print("  BINANCE BACKTESTER — Walk-Forward Optimization")
    print("=" * 70)

    forzar = "--forzar" in sys.argv
    top_n  = 20 if "--rapido" in sys.argv else 100

    result = run_backtest(
        top_n=top_n,
        dias_total=120,
        dias_train=90,
        dias_val=30,
        paso=30,
        hmm_enabled=True,
        forzar=forzar,
    )

    print()
    print("─" * 70)
    print("  RESUMEN:")
    print(f"    OK:                  {result.get('ok')}")
    print(f"    Ciclos totales:      {result.get('ciclos_totales')}")
    print(f"    Ciclos aprobados:    {result.get('ciclos_aprobados')}")
    print(f"    Overfit rechazados:  {result.get('overfit_rechazados')}")
    print(f"    Win Rate:            {result.get('win_rate', 0):.1%}")
    print(f"    RR real:             {result.get('rr_real', 0):.2f}x")
    print(f"    Expectancy:          {result.get('expectancy', 0):+.4f}")
    print(f"    N trades (val):      {result.get('n_trades')}")
    print(f"    HMM entrenado:       {result.get('hmm_entrenado')}")
    if result.get("error"):
        print(f"    Error:               {result['error']}")
    print("─" * 70)
