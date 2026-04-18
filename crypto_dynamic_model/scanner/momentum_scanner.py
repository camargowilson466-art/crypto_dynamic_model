"""
momentum_scanner.py
================================================================
Scanner cuantitativo de altcoins en fase de acumulacion previa
a momentum parabolico.

Flujo:
  1. exchangeInfo → filtrar solo pares TRADING activos  (FIX 1)
  2. fetch_tickers() → filtrar USDT, vol, precio        (FIX 6)
  3. Ordenar por volumen 24h, tomar top N
  4. Scan PARALELO con ThreadPoolExecutor               (FIX 5)
       - ATR-14, Momentum, Z(t) = A(t)/eta, dZ/dt
       - Penalizaciones var_1h, no-accum                (FIX 2,3,7)
  5. Score ponderado 4 componentes (0-100)
  6. Ranking + watchlist + historial CSV + resumen

Score = WEIGHT_E * EnergyScore
      + WEIGHT_M * MomentumScore
      + WEIGHT_A * ATRComprScore
      + WEIGHT_V * VolumeScore
      + WEIGHT_MA * MAAlignScore   (v5.2)

Senales: HIGH PROB PUMP | MOMENTUM BUILD | ACCUMULATION
         LATE ENTRY ⚡ (ya en movimiento) | EXHAUSTED ❌ | NORMAL
================================================================
"""

import csv
import datetime
import logging
import os
import re
import threading
import time as _time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

# FIX 3: Suprimir warnings de glifos no-ASCII en matplotlib (ej: 币安人生)
warnings.filterwarnings(
    "ignore",
    message="Glyph.*missing from font",
    category=UserWarning,
)

import numpy  as np
import pandas as pd
import requests

log = logging.getLogger("momentum_scanner")


# ── CONFIGURACION AJUSTABLE ──────────────────────────────────────
MIN_VOLUME_USDT    = 1_000_000
TOP_N_SYMBOLS      = 200
# LIMPIEZA v1e — SCORE_HIGH_PUMP y SCORE_MOMENTUM eliminados (constantes muertas;
# score_to_signal() usa _score_high_pump y _score_momentum — variables dinámicas)
SCORE_ACCUMULATION = 25  # FIX umbral ACCUM — 2026-04-03: 30→25, max FLAT=27.1 (synthetic_test T1)

# MEJORA 3: Umbrales dinámicos por fase de mercado (BTC vs MA200)
SCORE_HIGH_PUMP_BULL = 60   # umbral HIGH PUMP en mercado alcista (conservador)
SCORE_HIGH_PUMP_BEAR = 48   # umbral HIGH PUMP en mercado bajista/lateral (permisivo)
SCORE_MOMENTUM_BULL  = 45   # umbral MOMENTUM BUILD en alcista
SCORE_MOMENTUM_BEAR  = 38   # umbral MOMENTUM BUILD en bajista
BTC_MA200_WINDOW     = 200  # velas diarias para calcular MA200 de BTC
STABLE_PRICE_MIN   = 0.995
STABLE_PRICE_MAX   = 1.005
STABLE_CHANGE_MAX  = 0.5
DEBUG_SCORING      = False


# ── MEJORAS v5 ───────────────────────────────────────────────────
# LIMPIEZA v1e — WEIGHT_E/M/A/V/MA eliminados (nunca leídos en producción;
# _get_pesos_calibrados() siempre obtiene pesos reales desde calibration.json)


# LIMPIEZA v1b — cache con TTL 60s: antes se abría calibration.json en cada
# símbolo escaneado (200+ lecturas de disco/ciclo → ahora máximo 1/minuto)
_pesos_cache: dict = {"data": None, "ts": 0.0}

# PERF calib cache — 2026-04-04: cache compartido para ode/ews/diferida.
# _compute_ode_metrics, _compute_ews_metrics y _gestionar_entrada_diferida
# abrían calibration.json en CADA tick×par (430k+ lecturas en BT de 90d×50p).
# Con TTL 60s → máximo 1 lectura por minuto independientemente del volumen.
_calib_full_cache: dict = {"data": None, "ts": 0.0}


def _get_calib_full() -> dict:
    """Cache compartido de calibration.json completo (TTL 60s)."""
    import json as _json, os as _os
    if _time.time() - _calib_full_cache["ts"] < 60.0 and _calib_full_cache["data"] is not None:
        return _calib_full_cache["data"]
    try:
        _here  = _os.path.dirname(_os.path.abspath(__file__))
        _path  = _os.path.join(_here, "..", "calibration.json")
        if _os.path.exists(_path):
            with open(_path, encoding="utf-8") as _f:
                _data = _json.load(_f)
            _calib_full_cache["data"] = _data
            _calib_full_cache["ts"]   = _time.time()
            return _data
    except Exception:
        pass
    return _calib_full_cache["data"] or {}


def _get_pesos_calibrados() -> dict:
    """
    Mejora E: Lee calibration.json y retorna los pesos actualizados.
    LIMPIEZA v1b: resultado cacheado 60 s — de 200+ lecturas/ciclo a 1/minuto.
    Fallback a defaults embebidos si el archivo no existe o está corrupto.
    """
    import json as _json
    import os   as _os
    _DEFAULTS = {"M": 0.30, "V": 0.25, "A": 0.20, "E": 0.15, "MA": 0.10}
    # FIX G* umbrales prod — 2026-04-03: usar ruta absoluta para calibration.json
    _here  = _os.path.dirname(_os.path.abspath(__file__))
    _CALIB = _os.path.join(_here, "..", "calibration.json")

    # Fast path: datos frescos en caché
    if _time.time() - _pesos_cache["ts"] < 60.0 and _pesos_cache["data"]:
        return _pesos_cache["data"]

    # Lectura de disco (máximo 1 vez por minuto)
    try:
        if _os.path.exists(_CALIB):
            with open(_CALIB, encoding="utf-8") as _f:
                _data = _json.load(_f)
            _p = _data.get("pesos", {})
            if all(k in _p for k in ("M", "V", "A", "E", "MA")):
                _pesos_cache["data"] = _p
                _pesos_cache["ts"]   = _time.time()
                return _p
    except Exception:
        pass

    return _DEFAULTS
WATCHLIST_ACCUM_MIN = 70
SHOW_VAR_1H         = True
SHOW_WATCHLIST      = True
SHOW_SESSION_SUMMARY= True

# ── CONFIG v5.1 ──────────────────────────────────────────────────
# FIX 2: Penalizacion / exclusion por caida en 1h
VAR1H_EXCLUDE_THRESHOLD = -3.0   # Si cae > 3% en 1h → excluir del ranking
VAR1H_PENALTY_THRESHOLD = -1.5   # Si cae > 1.5% en 1h → penalizar score
VAR1H_PENALTY_FACTOR    = 0.60   # Factor de penalizacion (x0.60 = -40%)

# FIX 3: Token ya en pump → LATE ENTRY
VAR1H_ALREADY_PUMPING   = 4.0    # Si ya subio > 4% en 1h → LATE ENTRY ⚡
LATE_ENTRY_PENALTY      = 0.70   # Factor de penalizacion para LATE ENTRY (x0.70)

# FIX 6: Filtros de precio
MIN_PRICE_FILTER        = 0.0005  # Excluir tokens con precio < $0.0005
MAX_PRICE_FILTER        = 50_000  # Excluir tokens con precio > $50,000 (BTC)

# PROBLEMA 7: Penalizacion HIGH PUMP sin acumulacion
NO_ACCUM_PENALTY        = 0.80   # Score *= 0.80 si HIGH PUMP y A%=0

# ── CONFIG v5.2 — SCORING PREDICTIVO ────────────────────────────
# Problema 1 (sesion anterior): Requisitos mínimos para HIGH PROB PUMP
MIN_MOMENTUM_FOR_HIGH_PUMP  = 30
MIN_ATR_OR_ENERGY_FOR_HIGH  = 20

# Problema 3 (sesion anterior): Penalizacion momentum alto sin ATR
HIGH_MOM_NO_ATR_M_THRESHOLD = 80
HIGH_MOM_NO_ATR_A_THRESHOLD = 15
HIGH_MOM_NO_ATR_PENALTY     = 0.85

# FIX PREDICTIVO 1: Variacion 24h — penalizar pump ya ocurrido
VAR24H_LATE_THRESHOLD    = 5.0    # > 5% en 24h → penalizar
VAR24H_LATE_PENALTY      = 0.75   # x0.75 al score
VAR24H_EXCLUDE_THRESHOLD = 12.0   # > 12% en 24h → excluir del ranking

# FIX PREDICTIVO 2: Orderbook Buy/Sell ratio
BS_BONUS_THRESHOLD   = 0.55  # buyers > 55% → bonificar
BS_PENALTY_THRESHOLD = 0.45  # buyers < 45% → penalizar
BS_BONUS_FACTOR      = 1.10  # +10% score
BS_PENALTY_FACTOR    = 0.85  # -15% score
OB_DEPTH_SCAN        = 20    # niveles del OB en scanner (ligero)

# FIX PREDICTIVO 3: Deteccion de muros de venta
WALL_DETECTION_RANGE = 0.02   # buscar muros dentro del +2% del precio actual
WALL_SIZE_THRESHOLD  = 10.0   # muro = ask con vol > 10x el promedio
WALL_SCORE_PENALTY   = 0.80   # -20% score si hay muro

# FIX PREDICTIVO 5: Señal EXHAUSTED
EXHAUSTED_VAR24H_MIN = 8.0    # var24h > 8% ...
EXHAUSTED_BS_MAX     = 0.45   # ... y buyers < 45% ...
EXHAUSTED_SCORE_MIN  = 45     # ... y score >= 45 → EXHAUSTED ❌

SHOW_VAR_24H         = True   # Mostrar columna Var24h% en ranking

# ── CONFIG v5.3 — MOMENTUM DIRECTION + REVERSAL DETECTOR ────────
# NUEVA FUNC 1: Direccion del momentum (d²P/dt²)
MOM_DIR_PERIODS      = 8     # velas para cada ventana de momentum (8×15m = 2h)
MOM_DIR_ACCEL_STRONG = 0.5   # umbral aceleracion fuerte (↑↑ / ↓↓)
MOM_DIR_ACCEL_SOFT   = 0.1   # umbral aceleracion suave  (↑  / ↓)

# NUEVA FUNC 2: Detector de reversiones
REVERSAL_VAR24H_MIN       = 8.0   # pump minimo en 24h para considerar
REVERSAL_ACCEL_MAX        = -0.1  # aceleracion maxima (debe ser negativa)
REVERSAL_BS_MAX           = 0.42  # ratio comprador maximo
REVERSAL_VOL_DECAY        = 0.75  # volumen debe caer al menos 25%
REVERSAL_WALL_RANGE       = 0.02  # buscar muro en 2% superior
REVERSAL_WALL_MULT        = 10.0  # muro = 10x vol promedio OB
REVERSAL_MIN_CONDITIONS     = 5   # condiciones para ALTA PROB (max 5)
REVERSAL_WATCH_CONDITIONS   = 4   # condiciones para WATCHLIST
REVERSAL_MONITOR_CONDITIONS = 3   # condiciones para MONITORING (alerta temprana)
SHOW_REVERSAL_BOX         = True  # mostrar cuadro de reversiones

# ── CONFIG REVERSIONES v2 ─────────────────────────────────────
# FIX BUG 1: Umbrales de score por magnitud (reemplaza n_cond × 20)
REVERSAL_HIGH_PROB          = 70   # >= 70 → ALTA PROBABILIDAD
REVERSAL_MODERATE           = 50   # >= 50 → MODERADA
REVERSAL_SCORE_SHOW_MIN         = 35   # < 35  → no mostrar en panel
REVERSAL_MIN_CONDITIONS_TO_SHOW = 3    # FIX 2: mínimo de condiciones cumplidas para mostrar
# FIX BUG 2: Solo MomDir bajista/lateral puede ser reversión
REVERSAL_VALID_MOM_DIRS     = ["BAJANDO", "COLAPSANDO", "LATERAL"]
REVERSAL_INVALID_MOM_DIRS   = ["ACELERANDO", "SUBIENDO"]
REVERSAL_MOM_URGENCY        = {
    "COLAPSANDO": "🔴 URGENTE",    # caída fuerte — actuar rápido
    "BAJANDO":    "🟡 ACTIVA",     # caída moderada — confirmar
    "LATERAL":    "⚪ TEMPRANA",   # aún lateral — esperar
    "NEUTRAL":    "⚪ TEMPRANA",
}

# FIX REVERSAL SCAN: Scan dedicado para tokens excluidos del flujo LONG
# Los tokens con var24h > 12% son invisibles para el scan LONG pero
# son exactamente los candidatos más valiosos para el detector de reversiones.
REVERSAL_SCAN_LIMIT    = 50    # top N por var24h para scan de reversiones
REVERSAL_SCAN_WORKERS  = 6     # workers paralelos (reutiliza pool)
REVERSAL_EXTREME_VAR24H = 20.0  # var24h > 20% → etiqueta EXTREMO en panel
DEBUG_REVERSAL         = True   # FIX BUG R3: imprime excluidos al final del panel

# EXTREME MOVES: sección informativa para tokens con pump excesivo
EXTREME_VAR24H_MIN  = 12.0   # umbral para considerar extremo (= VAR24H_EXCLUDE_THRESHOLD)
EXTREME_MAX_SHOW    = 10     # máximo de tokens a mostrar
SHOW_EXTREME_MOVES  = True   # mostrar sección entre reversiones y watchlist

# FIX 5: Paralelizacion
MAX_WORKERS             = 6      # Hilos paralelos (Binance tolera ~10 req/s)

# PROBLEMA 8: Historial
HISTORY_FILE            = "scan_history.csv"
SHOW_STREAK             = True   # Mostrar racha de apariciones consecutivas
# ─────────────────────────────────────────────────────────────────

# ── I1: ATR compression con duración (Mejora I1) ────────────────
# El componente A ahora combina intensidad (60%) y duración (40%).
# Umbral de compresión: ATR_actual < 70% del ATR medio histórico.
ATR_COMPRESS_RATIO      = 0.70   # threshold de compresión (ATR < 70% del medio)
ATR_COMPRESS_INTENS_W   = 0.60   # peso de la intensidad en el componente A final
ATR_COMPRESS_DURA_W     = 0.40   # peso de la duración en el componente A final

# I2: Piso mínimo de modificadores
# Si el score base era alto, los modificadores no pueden bajar más del 40%.
PISO_RELATIVO_SCORE     = 0.60   # score_final >= score_base * 0.60
PISO_SCORE_BASE_MIN     = 65.0   # solo aplica si score_base >= 65


# ----------------------------------------------------------------
#  CONFIGURACION INTERNA
# ----------------------------------------------------------------

_STABLE_BASES = {
    "USDC", "BUSD", "TUSD", "FDUSD", "DAI",  "USDP",  "PAX",
    "USD1", "EUR",  "USDD", "FRAX",  "LUSD", "GUSD",  "USDJ",
    "USDE", "PYUSD", "USDCE", "EURC", "AEUR", "CEUR",
}

_LEVERAGE_SUBSTRINGS = {
    "UP", "DOWN", "BULL", "BEAR",
    "2L",  "2S",  "3L",   "3S",
}

_EXCLUDE_EXACT = {
    "USDCUSDT", "BUSDUSDT", "TUSDUSDT", "FDUSDUSDT",
    "USDTUSDT", "BTCDOMUSDT", "DEFIUSDT", "ALTUSDT",
    "USD1USDT", "EURUSDT",
}

# FIX 1: URLs de Binance Futures
_BINANCE_EXCHANGE_INFO_URL = "https://fapi.binance.com/fapi/v1/exchangeInfo"  # Futuros perpetuos
_FAPI_OI_URL               = "https://fapi.binance.com/fapi/v1/openInterest"
_FAPI_FUNDING_URL          = "https://fapi.binance.com/fapi/v1/premiumIndex"

# ── SHORTS SQUEEZE v5.4 ──────────────────────────────────────────
# Señal: buyers bajos + precio sube + OI cae → shorts atrapados
SHORT_SQUEEZE_BS_MAX  = 0.40   # buy_ratio < 40% (muchos vendedores)
SHORT_SQUEEZE_OI_DROP = -3.0   # OI cambia < -3% (shorts cerrando)

# Codigos ANSI para colores en terminal
_ANSI_GREEN  = "\033[92m"
_ANSI_RED    = "\033[91m"
_ANSI_YELLOW = "\033[93m"
_ANSI_CYAN   = "\033[96m"
_ANSI_RESET  = "\033[0m"


# ----------------------------------------------------------------
#  FIX 1 — SIMBOLOS ACTIVOS (exchangeInfo cache)
# ----------------------------------------------------------------

# MEJORA 3: variables dinámicas de umbral (ajustadas por run_scanner según fase BTC)
# Inicializadas con valores BULL (= comportamiento actual por defecto)
_score_high_pump: float = SCORE_HIGH_PUMP_BULL
_score_momentum:  float = SCORE_MOMENTUM_BULL
_current_market_phase: str = "BULL"  # FIX1: accesible desde risk_engine para Gate 7

# FIX entrada_diferida — 2026-04-03: señales ACCUMULATION en espera del gap T-2
# Estructura: {symbol: {tick_deteccion, tick_entrada, score_deteccion, ...}}
# Módulo-level (thread-safe para lecturas; ThreadPoolExecutor no escribe aquí —
# solo run_scanner() lo consulta en el hilo principal tras collect de futures).
_señales_pendientes: dict = {}
_GAP_VELAS_DIFERIDA: int  = 8   # ticks entre detección y entrada (T-10 → T-2)


def get_market_phase(exchange) -> str:
    """
    MEJORA 3: Detecta la fase del mercado usando BTC/USDT vs MA200 diaria.
    Retorna "BULL" si BTC está por encima de su MA200, "BEAR" si está por debajo.
    Fallback: "BULL" si la llamada falla (comportamiento conservador).
    """
    try:
        ohlcv = exchange.fetch_ohlcv("BTC/USDT", timeframe="1d", limit=BTC_MA200_WINDOW + 5)
        if len(ohlcv) < BTC_MA200_WINDOW:
            return "BULL"
        closes  = np.array([c[4] for c in ohlcv], dtype=float)
        ma200   = closes[-BTC_MA200_WINDOW:].mean()
        current = closes[-1]
        return "BULL" if current >= ma200 else "BEAR"
    except Exception as exc:
        log.warning("MEJORA 3: No se pudo obtener fase de mercado: %s — usando BULL", exc)
        return "BULL"


def get_active_symbols() -> set[str]:
    """
    FIX 1: Descarga GET /api/v3/exchangeInfo UNA SOLA VEZ al inicio
    del scan y retorna el conjunto de simbolos USDT en estado TRADING
    con spot trading habilitado.

    Este filtro elimina tokens renombrados (FTM→S), delistados (LUNA,
    FTT, TOMO) y pares en proceso de cierre que Binance aun devuelve
    en fetch_tickers pero con datos poco fiables.

    Retorna set vacio si la llamada falla → el filtro se omite
    (comportamiento degradado gracioso, no fallo critico).
    """
    try:
        r = requests.get(_BINANCE_EXCHANGE_INFO_URL, timeout=10)
        r.raise_for_status()
        data = r.json()
        active = {
            s["symbol"]
            for s in data.get("symbols", [])
            if s["status"]        == "TRADING"
            and s["quoteAsset"]   == "USDT"
            and s.get("contractType", "") == "PERPETUAL"
        }
        return active
    except Exception as exc:
        log.warning("FIX 1: No se pudo obtener exchangeInfo: %s — filtro omitido", exc)
        return set()


# ----------------------------------------------------------------
#  PASO 1 — OBTENER PARES USDT FILTRADOS Y SUS VOLUMENES
# ----------------------------------------------------------------

def get_usdt_symbols(
    exchange,
    min_vol_usdt:   float      = MIN_VOLUME_USDT,
    top_n:          int        = TOP_N_SYMBOLS,
    active_symbols: set | None = None,
) -> tuple[list[tuple[str, float, float]], list[tuple[str, float, float]]]:
    """
    Descarga todos los tickers en una sola llamada y retorna DOS listas:

    1. seleccionados   — (symbol, vol_24h, var_24h) para el scan LONG
       (top_n por volumen, filtros estándar)
    2. reversal_cands  — (symbol, vol_24h, var_24h) para el scan REVERSAL
       (tokens con var_24h >= REVERSAL_VAR24H_MIN, top REVERSAL_SCAN_LIMIT por var24h)
       Incluye tokens con var_24h > VAR24H_EXCLUDE_THRESHOLD que el scan LONG
       excluye, pero que son candidatos valiosos para el detector de reversiones.

    # FIX REVERSAL SCAN: Los dos flujos usan el MISMO batch de tickers (0 requests extra).

    Filtros base (aplican a ambas listas):
      - Solo pares /USDT
      - FIX 1: Solo pares en estado TRADING (active_symbols)
      - Excluye tokens apalancados y stablecoins
      - FIX 6: Precio entre MIN_PRICE_FILTER y MAX_PRICE_FILTER
      - Variacion 24h >= STABLE_CHANGE_MAX
      - Volumen >= min_vol_usdt
    """
    print("  [1/3] Cargando tickers del mercado...", end="", flush=True)

    try:
        tickers = exchange.fetch_tickers(params={"type": "future"})
    except Exception as exc:
        log.warning("Error cargando tickers: %s", exc)
        print(" ERROR")
        return [], []

    print(f" OK -- {len(tickers)} simbolos recibidos")

    resultado:       list[tuple[str, float, float]] = []
    reversal_lista:  list[tuple[str, float, float]] = []   # FIX REVERSAL SCAN
    n_inactive = 0   # FIX 1: contador de excluidos por inactivo
    n_price    = 0   # FIX 6: contador de excluidos por precio

    for sym, ticker in tickers.items():
        # Futuros perpetuos USDT-M: formato BTC/USDT:USDT
        # También acepta BTC/USDT para compatibilidad con tests/mocks
        if not (sym.endswith(":USDT") or sym.endswith("/USDT")):
            continue

        base = sym.split("/")[0]

        if (base + "USDT") in _EXCLUDE_EXACT:
            continue

        if base in _STABLE_BASES:
            continue

        if any(tok in base for tok in _LEVERAGE_SUBSTRINGS):
            continue

        # FIX 3: Excluir símbolos con caracteres no-ASCII (chino, japonés, etc.)
        # Evita warnings "Glyph missing from font" en matplotlib
        if not re.match(r'^[A-Z0-9]+$', base):
            continue

        # FIX 1: Verificar que el par este en estado TRADING activo
        # Cachear active_symbols UNA VEZ en run_scanner y pasarlo aqui
        # evita 152 llamadas a exchangeInfo (una sola al inicio del scan)
        if active_symbols and (base + "USDT") not in active_symbols:
            n_inactive += 1
            continue

        last_price = float(ticker.get("last") or ticker.get("close") or 0)

        if last_price > 0 and STABLE_PRICE_MIN <= last_price <= STABLE_PRICE_MAX:
            continue

        # FIX 6: Filtrar tokens de precio extremo (dust tokens y BTC)
        if last_price < MIN_PRICE_FILTER:
            n_price += 1
            continue
        if MAX_PRICE_FILTER > 0 and last_price > MAX_PRICE_FILTER:
            n_price += 1
            continue

        change_pct = abs(float(ticker.get("percentage") or 0))
        if change_pct < STABLE_CHANGE_MAX:
            continue

        vol_usd = float(ticker.get("quoteVolume") or 0)
        if vol_usd == 0 and last_price > 0:
            base_vol = float(ticker.get("baseVolume") or 0)
            vol_usd  = base_vol * last_price

        if vol_usd < min_vol_usdt:
            continue

        # FIX PREDICTIVO 1: Capturar variacion 24h del ticker para penalizaciones
        var_24h = float(ticker.get("percentage") or 0)

        resultado.append((sym, vol_usd, var_24h))

        # FIX REVERSAL SCAN: Capturar candidatos a reversión desde el mismo batch
        # Incluye tokens con var24h >= REVERSAL_VAR24H_MIN sin importar si son
        # demasiado altos para el scan LONG. Un símbolo puede estar en ambas listas.
        if var_24h >= REVERSAL_VAR24H_MIN:  # FIX BUG R2: sin abs() — solo pumps positivos
            reversal_lista.append((sym, vol_usd, var_24h))

    resultado.sort(key=lambda x: x[1], reverse=True)
    seleccionados = resultado[:top_n]

    # FIX REVERSAL SCAN: Ordenar por var24h DESC y limitar a REVERSAL_SCAN_LIMIT
    reversal_lista.sort(key=lambda x: abs(x[2]), reverse=True)
    reversal_cands = reversal_lista[:REVERSAL_SCAN_LIMIT]

    # FIX 1: Log de cuantos fueron excluidos por estar inactivos/delistados
    if n_inactive > 0:
        print(f"  Simbolos excluidos (inactivos/delistados): {n_inactive}")
    # FIX 6: Log de excluidos por precio
    if n_price > 0:
        print(f"  Simbolos excluidos (precio fuera de rango): {n_price}")

    print(f"  [2/3] Pares elegibles activos : {len(resultado)}")
    print(f"        A escanear (LONG)        : {len(seleccionados)}"
          f"  (top {top_n} por volumen 24h)")
    print(f"        A escanear (REVERSAL)    : {len(reversal_cands)}"
          f"  (var24h >= {REVERSAL_VAR24H_MIN:.0f}%, top {REVERSAL_SCAN_LIMIT} por magnitud)")

    return seleccionados, reversal_cands


# ----------------------------------------------------------------
#  PASO 2 — DESCARGA DE DATOS POR SIMBOLO (con retry)
# ----------------------------------------------------------------

def _fetch_ohlcv(exchange, symbol: str, limit: int = 200) -> pd.DataFrame | None:
    """
    FIX 5: Descarga OHLCV 15m con retry automatico en caso de rate limit.
    Backoff exponencial: 1s, 2s, 4s entre intentos.
    Lee del MarketStore local primero si hay datos suficientes.
    Fallback al exchange (ccxt) si el store no tiene datos.
    """
    # ── Intentar desde MarketStore (instantáneo desde disco) ─────────────
    try:
        import sys as _sys
        from pathlib import Path as _Path
        _root = str(_Path(__file__).resolve().parent.parent)
        if _root not in _sys.path:
            _sys.path.insert(0, _root)
        from data.market_store import get_store as _get_store
        _sym = (symbol
                .replace("/USDT:USDT", "USDT")
                .replace("/USDT", "USDT")
                .replace("/", "")
                .upper())
        _df = _get_store().get_klines(_sym, "15m", dias=30)
        if _df is not None and len(_df) >= 50:
            return _df.tail(limit).copy()
    except Exception:
        pass  # fallback silencioso

    # ── Fallback: exchange ccxt ───────────────────────────────────────────
    for attempt in range(3):
        try:
            raw = exchange.fetch_ohlcv(symbol, timeframe="15m", limit=limit)
            if not raw or len(raw) < 30:
                return None
            df = pd.DataFrame(
                raw,
                columns=["timestamp", "open", "high", "low", "close", "volume"],
            )
            return df
        except Exception as exc:
            msg = str(exc).lower()
            if "429" in msg or "rate limit" in msg or "too many" in msg:
                wait = 2 ** attempt   # 1s, 2s, 4s
                log.warning("Rate limit en %s — esperando %.0fs (intento %d/3)",
                            symbol, wait, attempt + 1)
                _time.sleep(wait)
            else:
                return None   # Error no relacionado con rate limit
    return None


def _fetch_oi(symbol: str) -> float:
    """
    FIX 5: Obtiene el open interest actual con retry en rate limit.
    Retorna 0.0 si el par no tiene contrato perpetuo o falla.
    """
    for attempt in range(3):
        try:
            r = requests.get(
                _FAPI_OI_URL,
                params={"symbol": symbol.split("/")[0] + "USDT"},  # BTC/USDT:USDT → BTCUSDT
                timeout=4,
            )
            if r.status_code == 429:
                _time.sleep(2 ** attempt)
                continue
            return float(r.json().get("openInterest", 0))
        except Exception:
            return 0.0
    return 0.0


# ----------------------------------------------------------------
#  FIX PREDICTIVO 2/3 — ORDERBOOK: BUY/SELL RATIO + MUROS
# ----------------------------------------------------------------

def get_futures_metrics(symbol: str) -> dict:
    """
    v5.4: Obtiene funding rate actual y OI para detectar SHORT SQUEEZE.
    Retorna {"funding_rate": float, "oi": float, "oi_prev": float}
    donde oi_prev es el OI de hace 1h (del historial fapi).
    """
    base_sym = symbol.replace("/", "").replace(":USDT", "")
    result = {"funding_rate": 0.0, "oi": 0.0, "oi_change_pct": 0.0}
    try:
        r = requests.get(
            _FAPI_FUNDING_URL,
            params={"symbol": base_sym},
            timeout=4,
        )
        if r.ok:
            data = r.json()
            result["funding_rate"] = float(data.get("lastFundingRate", 0.0)) * 100
    except Exception:
        pass
    try:
        r = requests.get(
            _FAPI_OI_URL,
            params={"symbol": base_sym},
            timeout=4,
        )
        if r.ok:
            result["oi"] = float(r.json().get("openInterest", 0.0))
    except Exception:
        pass
    try:
        r = requests.get(
            "https://fapi.binance.com/fapi/v1/openInterestHist",
            params={"symbol": base_sym, "period": "1h", "limit": 2},
            timeout=4,
        )
        if r.ok:
            hist = r.json()
            if len(hist) >= 2:
                oi_now  = float(hist[-1].get("sumOpenInterest", 0))
                oi_prev = float(hist[-2].get("sumOpenInterest", 1))
                if oi_prev > 0:
                    result["oi_change_pct"] = (oi_now - oi_prev) / oi_prev * 100
    except Exception:
        pass
    return result


def is_short_squeeze(
    buy_ratio:     float,
    oi_change_pct: float,
    mom_dir:       str,
    var_1h:        float,
) -> bool:
    """
    v5.4: Detecta SHORT SQUEEZE en futuros.
    Condiciones:
      1. buy_ratio < SHORT_SQUEEZE_BS_MAX  (muchos vendedores)
      2. oi_change_pct < SHORT_SQUEEZE_OI_DROP  (OI cayendo = shorts cerrando)
      3. mom_dir en alza (ACELERANDO o SUBIENDO)
      4. var_1h > 0 (precio subiendo ahora)
    """
    return (
        buy_ratio     <= SHORT_SQUEEZE_BS_MAX
        and oi_change_pct <= SHORT_SQUEEZE_OI_DROP
        and mom_dir    in ("ACELERANDO", "SUBIENDO")
        and var_1h     > 0.0
    )


def _fetch_orderbook_data(
    exchange,
    symbol:        str,
    current_price: float,
) -> tuple[float, bool, float, float]:
    """
    FIX PREDICTIVO 2/3: Una sola llamada al orderbook devuelve:
      - buy_ratio  (0.0-1.0)  fraccion compradora en top OB_DEPTH_SCAN niveles
      - has_wall   (bool)     True si hay muro de venta dentro del +2% del precio
      - wall_size  (float)    volumen del muro (0 si no hay)
      - wall_price (float)    precio del muro (0 si no hay)  — NUEVA FUNC 2

    Usa depth=50 para tener suficientes niveles en la deteccion de muros
    sin sobrecargar la API. Integrado en el ThreadPoolExecutor existente.
    """
    try:
        ob   = exchange.fetch_order_book(symbol, limit=50)
        bids = ob.get("bids", [])
        asks = ob.get("asks", [])

        # FIX PREDICTIVO 2: Buy/Sell ratio (top OB_DEPTH_SCAN niveles)
        bid_vol = sum(float(b[1]) for b in bids[:OB_DEPTH_SCAN])
        ask_vol = sum(float(a[1]) for a in asks[:OB_DEPTH_SCAN])
        total   = bid_vol + ask_vol
        buy_ratio = bid_vol / total if total > 0 else 0.5

        # FIX PREDICTIVO 3: Detectar muro de venta cerca del precio
        nearby_asks = [
            (float(a[0]), float(a[1])) for a in asks[:50]
            if float(a[0]) <= current_price * (1.0 + WALL_DETECTION_RANGE)
        ]
        has_wall   = False
        wall_size  = 0.0
        wall_price = 0.0
        if nearby_asks:
            top20_ask_vols = [float(a[1]) for a in asks[:20]]
            avg_ask_vol    = sum(top20_ask_vols) / max(len(top20_ask_vols), 1)
            max_ask        = max(nearby_asks, key=lambda x: x[1])
            if avg_ask_vol > 0 and max_ask[1] > avg_ask_vol * WALL_SIZE_THRESHOLD:
                has_wall   = True
                wall_size  = max_ask[1]
                wall_price = max_ask[0]  # NUEVA FUNC 2: precio exacto del muro

        return buy_ratio, has_wall, wall_size, wall_price

    except Exception:
        return 0.5, False, 0.0, 0.0


# ----------------------------------------------------------------
#  FIX PREDICTIVO 4 — ALINEACION DE MEDIAS MOVILES
# ----------------------------------------------------------------

def _ma_alignment_score(closes: np.ndarray) -> float:
    """
    FIX PREDICTIVO 4: Calcula score de alineacion alcista MA5>MA18>MA99.

    Alineacion perfecta (precio > MA5 > MA18 > MA99) = 100
    Alineacion parcial  (precio > MA18 > MA99)        =  60
    Sobre MA larga      (precio > MA99)               =  30
    Sin alineacion                                    =   0

    Requiere al menos 5 velas. Si hay menos de 18 o 99 se usa el promedio
    disponible (comportamiento degradado gracioso).
    """
    n = len(closes)
    if n < 5:
        return 0.0
    ma5  = float(np.mean(closes[-5:]))
    ma18 = float(np.mean(closes[-min(18, n):]))
    ma99 = float(np.mean(closes[-min(99, n):]))
    cur  = float(closes[-1])

    if cur > ma5 > ma18 > ma99:
        return 100.0
    elif cur > ma18 > ma99:
        return 60.0
    elif cur > ma99:
        return 30.0
    return 0.0


# ----------------------------------------------------------------
#  NUEVA FUNC 1 — DIRECCION DEL MOMENTUM (d²P/dt²)
# ----------------------------------------------------------------

# Colores ANSI por direccion del momentum
_MOM_DIR_COLORS = {
    "ACELERANDO": "\033[92m",   # verde brillante
    "SUBIENDO":   "\033[32m",   # verde
    "LATERAL":    "\033[33m",   # amarillo
    "BAJANDO":    "\033[31m",   # rojo
    "COLAPSANDO": "\033[91m",   # rojo brillante
    "NEUTRAL":    "\033[0m",
}

def get_momentum_direction(
    closes: np.ndarray,
    n: int = MOM_DIR_PERIODS,
) -> tuple[str, float, str]:
    """
    NUEVA FUNC 1: Calcula la segunda derivada del precio (d²P/dt²)
    comparando el momentum reciente contra el momentum anterior.

    Retorna (direccion, aceleracion, simbolo_visual):
      - direccion:  'ACELERANDO' | 'SUBIENDO' | 'LATERAL' | 'BAJANDO' | 'COLAPSANDO'
      - aceleracion: float — diferencia de momentum (pct points)
      - simbolo_visual: '↑↑' | '↑' | '→' | '↓' | '↓↓'

    Requiere al menos 2*n velas. Si no hay suficientes → 'NEUTRAL', 0.0, '→'.
    Costo de requests = 0 (usa datos OHLCV ya descargados).
    """
    if len(closes) < n * 2:
        return "NEUTRAL", 0.0, "→"

    # Momentum reciente: ultimas n velas
    if closes[-n] != 0:
        mom_recent = (closes[-1] - closes[-n]) / closes[-n] * 100.0
    else:
        return "NEUTRAL", 0.0, "→"

    # Momentum anterior: n velas antes
    if closes[-n * 2] != 0:
        mom_prev = (closes[-n] - closes[-n * 2]) / closes[-n * 2] * 100.0
    else:
        return "NEUTRAL", 0.0, "→"

    # Aceleracion = cambio en el momentum (segunda derivada discreta)
    acceleration = mom_recent - mom_prev

    if acceleration > MOM_DIR_ACCEL_STRONG:
        return "ACELERANDO", acceleration, "↑↑"
    elif acceleration > MOM_DIR_ACCEL_SOFT:
        return "SUBIENDO",   acceleration, "↑"
    elif acceleration > -MOM_DIR_ACCEL_SOFT:
        return "LATERAL",    acceleration, "→"
    elif acceleration > -MOM_DIR_ACCEL_STRONG:
        return "BAJANDO",    acceleration, "↓"
    else:
        return "COLAPSANDO", acceleration, "↓↓"


# ----------------------------------------------------------------
#  NUEVA FUNC 2 — DETECTOR DE REVERSIONES
# ----------------------------------------------------------------

def _is_volume_decaying(volumes: np.ndarray) -> tuple[bool, float]:
    """
    NUEVA FUNC 2: True si el volumen de las ultimas 3 velas cayó
    mas del 25% respecto al volumen del pump (3 velas anteriores).

    Detecta agotamiento de volumen — indicador clasico de fin de pump.
    Costo de requests = 0 (usa datos OHLCV ya descargados).

    # FIX BUG 1: Retorna (bool, float) donde float = vol_reciente / vol_pump
    # para calcular score de magnitud en _calculate_reversal_score().
    """
    pump_w    = 3
    compare_w = 6
    if len(volumes) < pump_w + compare_w:
        return False, 1.0
    vol_recent = float(np.mean(volumes[-pump_w:]))
    vol_pump   = float(np.mean(volumes[-pump_w - compare_w:-pump_w]))
    if vol_pump <= 0:
        return False, 1.0
    ratio = vol_recent / vol_pump
    return ratio < REVERSAL_VOL_DECAY, float(ratio)


# ----------------------------------------------------------------
#  JENKINS PARABÓLICA v5.4 — Fuerza volumétrica + VPVR POC
# ----------------------------------------------------------------
try:
    from analysis.jenkins_parabolic import (
        calculate_jenkins_metrics,
        get_vpvr_poc_4h,
        run_jenkins_scan,
        JenkinsResult,
        JENKINS_FUERZA_MIN,
        JENKINS_FUERZA_FUERTE,
    )
    _JENKINS_AVAILABLE = True
except ImportError:
    _JENKINS_AVAILABLE = False
    def calculate_jenkins_metrics(df, symbol, lev_max=20): return None  # type: ignore
    def get_vpvr_poc_4h(exchange, symbol): return None                  # type: ignore
    def run_jenkins_scan(exchange, **kw): return []                     # type: ignore
    JENKINS_FUERZA_MIN    = 1.10
    JENKINS_FUERZA_FUERTE = 2.50


# ----------------------------------------------------------------
#  ENHANCED v5.4 — DETECCION PARABOLICA + JENS SCORE
# ----------------------------------------------------------------
try:
    from analysis.parabola_detector import (
        detect_parabola,
        classify_parabola,
        is_parabolic_inicio,
        is_parabolic_collapse,
    )
    from analysis.jens_score import (
        calculate_jens_score,
        JENS_MIN_SCORE,
    )
    _ENHANCED_AVAILABLE = True
except ImportError:
    _ENHANCED_AVAILABLE = False
    def detect_parabola(price_arr, window=20): return 0.0
    def classify_parabola(curv): return ("NEUTRAL", "-", "\033[0m")
    def is_parabolic_inicio(*a, **kw): return False
    def is_parabolic_collapse(*a, **kw): return False
    def calculate_jens_score(*a, **kw):
        return {"score": 0.0, "quality": "C", "confirmed": False,
                "rr_ratio": 0.0, "components": {}, "summary": []}
    JENS_MIN_SCORE = 55.0


def _check_reversal_candidate(r: dict) -> tuple[bool, bool, int, list[bool]]:
    """
    NUEVA FUNC 2: Evalua las 5 condiciones de confluencia de reversion.

    Retorna:
      - is_high_prob  (bool)   — las 5 condiciones cumplidas
      - is_watchlist  (bool)   — exactamente 4 condiciones cumplidas
      - n_conditions  (int)    — cuantas condiciones se cumplen (0-5)
      - cond_flags    (list)   — [cond1, cond2, cond3, cond4, cond5]

    No activa con menos de REVERSAL_WATCH_CONDITIONS cumplidas.
    """
    cond1 = r.get("var_24h",      0.0)   >  REVERSAL_VAR24H_MIN
    cond2 = r.get("acceleration", 0.0)   <  REVERSAL_ACCEL_MAX
    cond3 = r.get("buy_ratio",    0.5)   <  REVERSAL_BS_MAX
    cond4 = r.get("vol_decaying", False) is True
    cond5 = r.get("has_wall",     False) is True

    flags = [cond1, cond2, cond3, cond4, cond5]
    n     = sum(flags)

    return (n >= REVERSAL_MIN_CONDITIONS,
            n == REVERSAL_WATCH_CONDITIONS,
            n,
            flags)


def _calculate_reversal_levels(
    current_price:    float,
    pump_start_price: float,
    wall_price:       float,
) -> dict:
    """
    NUEVA FUNC 2: Calcula niveles de entrada, stop loss y objetivos
    para operativa de reversion (short en futuros).

    Retrocesos de Fibonacci 38.2% y 61.8% desde el pump.
    Los niveles son REFERENCIALES — siempre confirmar con vela bajista.
    """
    pump_range = current_price - pump_start_price
    # Stop: ligeramente sobre el muro de venta (si existe) o sobre el precio
    sl_ref     = wall_price if wall_price > current_price else current_price * 1.005

    return {
        "entry_high": current_price,
        "entry_low":  current_price * 0.9985,
        "stop_loss":  sl_ref * 1.005,
        "target_1":   current_price - pump_range * 0.382,
        "target_2":   current_price - pump_range * 0.618,
        "target_full": max(pump_start_price * 1.02, current_price * 0.90),
    }


def _calculate_reversal_score(r: dict) -> int:
    """
    # FIX BUG 1: Score de reversión 0-100 basado en MAGNITUD de cada condición.
    Reemplaza el simplista n_cond × 20 que producía scores idénticos para
    cualquier combinación de 3, 4 o 5 condiciones.
    """
    score = 0

    # Condición 1 — Var24h (0-25 puntos): cuanto más haya subido, más probable la reversión
    var24h = r.get("var_24h", 0.0)
    if var24h >= 15:
        score += 25
    elif var24h >= 12:
        score += 20
    elif var24h >= 8:
        score += 15
    elif var24h >= 5:
        score += 8

    # Condición 2 — Aceleración negativa (0-25 puntos): cuanto más negativa, mayor urgencia
    acceleration = r.get("acceleration", 0.0)
    if acceleration <= -1.0:
        score += 25
    elif acceleration <= -0.5:
        score += 20
    elif acceleration <= -0.2:
        score += 15
    elif acceleration <= -0.1:
        score += 8

    # Condición 3 — BS ratio: presión vendedora (0-20 puntos)
    buy_ratio = r.get("buy_ratio", 0.5)
    if buy_ratio <= 0.30:
        score += 20
    elif buy_ratio <= 0.35:
        score += 16
    elif buy_ratio <= 0.38:
        score += 12
    elif buy_ratio <= 0.42:
        score += 6

    # Condición 4 — Decaimiento de volumen (0-15 puntos)
    vol_decay       = r.get("vol_decaying", False)
    vol_decay_ratio = r.get("vol_decay_ratio", 1.0)
    if vol_decay:
        if vol_decay_ratio <= 0.40:
            score += 15
        elif vol_decay_ratio <= 0.55:
            score += 12
        elif vol_decay_ratio <= 0.70:
            score += 8
        else:
            score += 5

    # Condición 5 — Muro de venta (0-15 puntos)
    # wall_size ya supera 10x avg cuando has_wall=True; usamos magnitud absoluta
    has_wall  = r.get("has_wall", False)
    wall_size = r.get("wall_size", 0.0)
    if has_wall:
        if wall_size >= 50_000_000:
            score += 15
        elif wall_size >= 10_000_000:
            score += 12
        elif wall_size >= 1_000_000:
            score += 8
        else:
            score += 5

    return min(100, max(0, score))


def _print_reversal_box(
    results:        list[dict],
    reversal_extra: list[dict] | None = None,
) -> None:
    """
    NUEVA FUNC 2: Imprime el cuadro de zonas de posible reversion.

    # FIX REVERSAL SCAN: Acepta reversal_extra — resultados del scan dedicado
    para tokens con var24h > VAR24H_EXCLUDE_THRESHOLD (ej: REZ +31.6%).
    Estos se fusionan con los resultados del scan LONG (sin duplicados).

    Si no hay candidatos, no imprime nada (no muestra cuadro vacio).
    Aparece DESPUES del ranking y ANTES de la watchlist de acumulacion.

    ⚠ Disclaimer incluido — niveles son referenciales, no asesoramiento.
    """
    if not SHOW_REVERSAL_BOX:
        return

    # FIX REVERSAL SCAN: Fusionar resultados sin duplicados
    # Los tokens del scan LONG ya incluyen los que pasaron el filtro normal
    # Los de reversal_extra son los que el scan LONG habría ignorado (var24h > 12%)
    all_results = list(results)
    if reversal_extra:
        long_syms = {r["symbol"] for r in results}
        for r in reversal_extra:
            if r["symbol"] not in long_syms:
                all_results.append(r)

    candidatos = []
    debug_excluidos = []  # FIX BUG R3: para línea diagnóstica al final
    for r in all_results:
        sym = r.get("symbol", "?")
        # FIX BUG 2: Excluir tokens con MomDir subiendo — no son reversiones
        mom_dir = r.get("mom_dir", "NEUTRAL")
        if mom_dir in REVERSAL_INVALID_MOM_DIRS:
            debug_excluidos.append(f"{sym}(MomDir↑)")  # FIX BUG R3
            continue

        # FIX 2: Excluir tokens con var_24h negativa o cero
        # Un token que cayó no es un pump que va a revertir
        if r.get("var_24h", 0.0) <= 0:
            debug_excluidos.append(f"{sym}(var24h_negativa)")
            continue

        # FIX BUG 1: Score por magnitud en lugar de n_cond × 20
        rev_score = _calculate_reversal_score(r)
        if rev_score < REVERSAL_SCORE_SHOW_MIN:
            debug_excluidos.append(f"{sym}(score<{REVERSAL_SCORE_SHOW_MIN})")  # FIX BUG R3
            continue

        # Mantener flags para detalles de condiciones (BUG 3)
        is_high, is_watch, n_cond, flags = _check_reversal_candidate(r)

        # FIX 2: Solo mostrar si cumple mínimo REVERSAL_MIN_CONDITIONS_TO_SHOW de 5
        if n_cond < REVERSAL_MIN_CONDITIONS_TO_SHOW:
            debug_excluidos.append(f"{sym}(conds:{n_cond}<{REVERSAL_MIN_CONDITIONS_TO_SHOW})")
            continue

        candidatos.append((r, rev_score, n_cond, flags))

    if not candidatos:
        # FIX BUG R3: mostrar debug incluso cuando no hay candidatos
        if DEBUG_REVERSAL and debug_excluidos:
            print(f"  [debug reversal] Sin candidatos. Excluidos: {', '.join(debug_excluidos)}")
        return

    # Ordenar por score DESC
    candidatos.sort(key=lambda x: x[1], reverse=True)

    sep_d = "═" * 68
    sep_s = "─" * 68
    sep_m = "╠" + "═" * 67

    print(f"\n╔{sep_d[1:]}")
    print(f"  {_ANSI_RED}🔴 ZONAS DE POSIBLE REVERSION — Agotamiento de Pump Detectado{_ANSI_RESET}")
    print(f"  ⚠  Solo para operativa en FUTUROS (short). No entrar long.")
    print(f"  ⚠  Confirmar senal con vela de cierre bajista antes de entrar.")
    print(f"{sep_m}")

    # Tabla resumen — FIX BUG 1: score diferenciado / FIX BUG 2: sin ↑ en MomDir
    print(
        f"  {'Symbol':<14}  {'Precio':>9}  {'Var24h%':>7}  {'L/S%':>4}"
        f"  {'MomDir':>6}  {'Score':>9}  {'Conds':>5}  Estado"
    )
    print(f"  {sep_s}")

    for r, rev_score, n_cond, flags in candidatos:
        mom_dir = r.get("mom_dir", "NEUTRAL")
        mom_sym = r.get("mom_dir_sym", "→")
        bs_pct  = f"{r.get('buy_ratio', 0.5)*100:.0f}%"
        var24   = r.get("var_24h", 0.0)
        urgency = REVERSAL_MOM_URGENCY.get(mom_dir, "⚪ TEMPRANA")

        # FIX BUG 1: clasificar por score numérico, no por n_cond
        if rev_score >= REVERSAL_HIGH_PROB:
            col, label = _ANSI_RED,    "ALTA PROB"
        elif rev_score >= REVERSAL_MODERATE:
            col, label = _ANSI_YELLOW, "MODERADA"
        else:
            col, label = _ANSI_CYAN,   "MONITORING"

        print(
            f"  {r['symbol']:<14}  {r['price']:>9.4f}  "
            f"{_ANSI_YELLOW}{var24:>+6.1f}%{_ANSI_RESET}  "
            f"{_ANSI_RED}{bs_pct:>4}{_ANSI_RESET}  "
            f"{mom_sym:>6}  "
            f"{col}{rev_score:>3}/100{_ANSI_RESET}  "
            f"{n_cond}/5  "
            f"{urgency}  {col}{label}{_ANSI_RESET}"
        )

    print(f"{sep_m}")
    print(f"  Detalle por simbolo:")
    print()

    for r, rev_score, n_cond, flags in candidatos:
        cond1, cond2, cond3, cond4, cond5 = flags
        accel           = r.get("acceleration", 0.0)
        mom_dir         = r.get("mom_dir",       "NEUTRAL")
        mom_sym         = r.get("mom_dir_sym",   "→")
        wall_price      = r.get("wall_price",    0.0)
        wall_size       = r.get("wall_size",     0.0)
        buy_ratio       = r.get("buy_ratio",     0.5)
        buy_pct         = buy_ratio * 100.0
        var24           = r.get("var_24h",       0.0)
        vol_decaying    = r.get("vol_decaying",  False)
        vol_decay_ratio = r.get("vol_decay_ratio", 1.0)
        price           = r["price"]
        urgency         = REVERSAL_MOM_URGENCY.get(mom_dir, "⚪ TEMPRANA")

        if rev_score >= REVERSAL_HIGH_PROB:
            col, label = _ANSI_RED,    "ALTA PROB. REVERSION"
        elif rev_score >= REVERSAL_MODERATE:
            col, label = _ANSI_YELLOW, "MODERADA (esperar confirmacion)"
        else:
            col, label = _ANSI_CYAN,   "MONITORING (señal incompleta, vigilar)"

        print(
            f"  {col}{r['symbol']}{_ANSI_RESET}  — "
            f"Score: {col}{rev_score}/100{_ANSI_RESET}  "
            f"({n_cond}/5 condiciones)  →  {urgency}  {col}{label}{_ANSI_RESET}"
        )

        # FIX BUG 3: mostrar valor real de cada condición con ícono de estado
        ic = lambda ok: "✅" if ok else "❌"

        # Cond 1 — Pump
        pump_ok  = var24 >= REVERSAL_VAR24H_MIN
        pump_val = f"{var24:+.1f}%"  # FIX 1: formato correcto — evita +-3.3% en valores negativos
        pump_gap = f"(mín {REVERSAL_VAR24H_MIN:.0f}%)" if not pump_ok else "(pump confirmado)"
        print(f"    {ic(pump_ok)} Pump   : {pump_val:>7}  {pump_gap}")

        # Cond 2 — Aceleración
        acel_ok  = accel < REVERSAL_ACCEL_MAX
        acel_val = f"{accel:+.2f}"
        acel_gap = f"(mín {REVERSAL_ACCEL_MAX:.1f})" if not acel_ok else f"(dir: {mom_sym})"
        print(f"    {ic(acel_ok)} Acel   : {acel_val:>7}  {acel_gap}")

        # Cond 3 — BS ratio
        bs_ok  = buy_ratio <= REVERSAL_BS_MAX
        bs_val = f"{buy_pct:.0f}% compradores"
        bs_gap = f"(mín {REVERSAL_BS_MAX*100:.0f}%)" if not bs_ok else f"({100-buy_pct:.0f}% vendedores)"
        print(f"    {ic(bs_ok)} BS     : {buy_pct:>6.0f}%  {bs_gap}")

        # Cond 4 — Volumen
        vol_val = f"ratio {vol_decay_ratio:.2f}" if vol_decay_ratio < 1.5 else "sin dato"
        vol_gap = f"(cayendo — {vol_decay_ratio*100:.0f}% del vol pump)" if vol_decaying else "sostenido (no confirmado)"
        print(f"    {ic(vol_decaying)} Vol    : {vol_val:>9}  {vol_gap}")

        # Cond 5 — Muro
        if cond5 and wall_price > 0:
            wall_m    = wall_size / 1_000_000 if wall_size >= 1_000_000 else wall_size / 1_000
            wall_unit = "M" if wall_size >= 1_000_000 else "K"
            print(f"    {ic(cond5)} Muro   : ${wall_price:.4f}  ({wall_m:.1f}{wall_unit} — resistencia fuerte)")
        else:
            print(f"    {ic(cond5)} Muro   :      —   no detectado")

        # Qué falta para llegar a ALTA PROB (FIX BUG 3)
        missing_labels = []
        if not pump_ok:    missing_labels.append(f"Pump({pump_val})")
        if not acel_ok:    missing_labels.append(f"Acel({acel_val})")
        if not bs_ok:      missing_labels.append(f"BS({buy_pct:.0f}%)")
        if not vol_decaying: missing_labels.append("Vol(sostenido)")
        if not cond5:      missing_labels.append("Muro(no detectado)")

        if missing_labels:
            print(f"    →  faltó: {', '.join(missing_labels)}")

        # Niveles de entrada solo para ALTA PROB
        if rev_score >= REVERSAL_HIGH_PROB:
            pump_start = r.get("pump_start_price", price * 0.92)
            levels     = _calculate_reversal_levels(price, pump_start, wall_price)
            print(f"    →  Zona entrada short    : ${levels['entry_low']:.4f} – ${levels['entry_high']:.4f}")
            print(f"    →  Stop Loss referencial : ${levels['stop_loss']:.4f}  (sobre el muro)")
            print(f"    →  Objetivo 1            : ${levels['target_1']:.4f}  (retroceso 38.2%)")
            print(f"    →  Objetivo 2            : ${levels['target_2']:.4f}  (retroceso 61.8%)")
        print()

    # Mensaje de cierre según situación general
    n_high = sum(1 for _, s, _, _ in candidatos if s >= REVERSAL_HIGH_PROB)
    if n_high == 0:
        print(f"  → Ninguna alcanza ALTA PROB todavía — seguir monitoreando")
    else:
        print(f"  → {n_high} token(s) en ALTA PROB — confirmar con vela bajista antes de entrar")
    print()

    # FIX BUG R3: línea de diagnóstico — tokens evaluados pero excluidos del panel
    if DEBUG_REVERSAL and debug_excluidos:
        print(f"  [debug] Excluidos del panel reversal: {', '.join(debug_excluidos)}")

    print(f"{sep_m}")
    print(f"  {_ANSI_YELLOW}ADVERTENCIA: Este cuadro es informativo. No es asesoramiento")
    print(f"  financiero. Operar siempre con gestion de riesgo estricta.{_ANSI_RESET}")
    print(f"╚{sep_d[1:]}")


# ----------------------------------------------------------------
#  EXTREME MOVES — SECCIÓN INFORMATIVA (CRYPTO ANALYZER v5.3)
# ----------------------------------------------------------------

# EXTREME MOVES: mapeo Rich color → ANSI para _print_extreme_moves_panel
_EXTREME_RICH_TO_ANSI: dict[str, str] = {
    "bright_red": _ANSI_RED,
    "yellow":     _ANSI_YELLOW,
    "white":      _ANSI_RESET,
    "orange1":    "\033[38;5;208m",   # naranja real (256-color)
    "dim":        "\033[2m",
}


def classify_extreme(row: dict) -> tuple[str, str]:
    """
    # EXTREME MOVES: Clasifica el movimiento y retorna (etiqueta, rich_color).

    Reglas por MomDir:
      ACELERANDO → PARABOLIC PUMP  🚀 (bright_red)
      SUBIENDO   → PUMP EN CURSO   ⚡ (yellow)
      LATERAL    → PLATEAU         ⏸  (white)
      BAJANDO    → AGOTAMIENTO     ↘  (orange1)
      COLAPSANDO → VER REVERSIONES 🔴 (bright_red)
      ?          → SIN DATOS       ❓ (dim)

    Si var24h >= 25% se añade ' 💥EXTREMO' al label.
    Retorna (label, rich_color_name) — compatible con Rich markup y con
    _EXTREME_RICH_TO_ANSI para salida de terminal ANSI.
    """
    var24h  = row.get("var24h", 0.0)
    mom_dir = row.get("mom_dir", "?")

    extreme_tag = " 💥EXTREMO" if var24h >= 25 else ""

    _classifications: dict[str, tuple[str, str]] = {
        "ACELERANDO": (f"🚀 PARABOLIC PUMP{extreme_tag}",   "bright_red"),
        "SUBIENDO":   (f"⚡ PUMP EN CURSO{extreme_tag}",    "yellow"),
        "LATERAL":    (f"⏸  PLATEAU{extreme_tag}",          "white"),
        "BAJANDO":    (f"↘  AGOTAMIENTO{extreme_tag}",      "orange1"),
        "COLAPSANDO": (f"🔴 VER REVERSIONES{extreme_tag}",  "bright_red"),
        "?":          ("❓ SIN DATOS",                       "dim"),
    }
    return _classifications.get(mom_dir, ("DESCONOCIDO", "white"))


def collect_extreme_moves(
    reversal_extra: list[dict],
    results:        list[dict],
) -> list[dict]:
    """
    # EXTREME MOVES: Extrae tokens con var24h >= EXTREME_VAR24H_MIN.
    0 requests extra — usa datos ya calculados por los scans LONG y REVERSAL.

    Fuentes (sin duplicados):
      1. reversal_extra — tokens con var24h > VAR24H_EXCLUDE_THRESHOLD (scan REVERSAL).
         Son exactamente los tokens excluidos del ranking por pump excesivo.
      2. results        — scan LONG. En el borde del umbral (var24h exactamente 12%)
         algún token podría aparecer aquí también.

    Retorna lista ordenada por var24h DESC, máx EXTREME_MAX_SHOW elementos.
    """
    seen: set[str] = set()
    extremes: list[dict] = []

    for source in (reversal_extra or [], results):
        for r in source:
            sym     = r.get("symbol", "")
            var_24h = r.get("var_24h", 0.0)
            if var_24h < EXTREME_VAR24H_MIN or sym in seen:
                continue
            seen.add(sym)
            extremes.append({
                "symbol":  sym,
                "price":   r.get("price",       0.0),
                "var24h":  var_24h,
                "var1h":   r.get("var_1h",       0.0),
                "volume":  r.get("vol_24h",      0.0),
                "mom_dir": r.get("mom_dir",      "?"),
                "mom_sym": r.get("mom_dir_sym",  "?"),
            })

    extremes.sort(key=lambda x: x["var24h"], reverse=True)
    return extremes[:EXTREME_MAX_SHOW]


def fetch_mom_dir_for_extremes(
    exchange,
    extremes: list[dict],
) -> list[dict]:
    """
    # FIX 1: Descarga las últimas 35 velas en 1h para cada token extremo
    y calcula MomDir en paralelo (max 4 workers).

    Rellena row['mom_dir'] y row['mom_sym'] solo si aún son '?'.
    Si una descarga falla → mantiene '?' sin propagar el error.
    Costo: len(extremes) requests × 1 — se llama solo si hay tokens con '?'.
    """
    to_fetch = [r for r in extremes if r.get("mom_dir") == "?"]
    if not to_fetch:
        return extremes

    def _fetch_one(row: dict) -> dict:
        try:
            df = _fetch_ohlcv(exchange, row["symbol"], limit=35)
            if df is not None and len(df) >= 10:
                closes = df["close"].values.astype(float)
                mom_dir, _accel, mom_sym = get_momentum_direction(closes)
                row["mom_dir"] = mom_dir
                row["mom_sym"] = mom_sym
        except Exception:
            pass   # FIX 1: mantener '?' si falla — nunca crashear
        return row

    with ThreadPoolExecutor(max_workers=4) as ex:  # FIX 1
        list(ex.map(_fetch_one, to_fetch))

    return extremes   # modificado in-place


def _print_extreme_moves_panel(extremes: list[dict]) -> None:
    """
    # EXTREME MOVES: Imprime la sección de movimientos extremos con ANSI.

    Aparece solo si hay al menos 1 token con var24h >= EXTREME_VAR24H_MIN.
    Si la lista está vacía → no imprime nada (panel nunca aparece vacío).

    Posición en el output:
      [ranking principal]        ← no toca
      [panel de reversiones]     ← no toca
      [EXTREME MOVES]            ← esta función
      [watchlist de acumulación] ← no toca
      [resumen de sesión]        ← no toca
    """
    if not extremes:
        return

    sep_d = "═" * 68
    sep_s = "─" * 68
    sep_m = "╠" + "═" * 67

    print(f"\n╔{sep_d[1:]}")
    print(
        f"  {_ANSI_YELLOW}⚡ MOVIMIENTOS EXTREMOS  "
        f"(var24h > {EXTREME_VAR24H_MIN:.0f}%) — Solo contexto. "
        f"No entrar long.{_ANSI_RESET}"
    )
    print(f"  ⚠  Tokens excluidos del ranking por pump excesivo.")
    print(f"  ⚠  No entrar long. Los que muestran VER REVERSIONES aparecen en el panel rojo.")
    print(f"{sep_m}")

    # Cabecera de tabla
    print(
        f"  {'#':>2}  {'Symbol':<12}  {'Precio':>12}  "
        f"{'Var1h%':>7}  {'Var24h%':>8}  {'Dir':>3}  Estado"
    )
    print(f"  {sep_s}")

    for i, row in enumerate(extremes, 1):
        label, rich_color  = classify_extreme(row)
        ansi_color         = _EXTREME_RICH_TO_ANSI.get(rich_color, _ANSI_RESET)

        # Precio con número apropiado de decimales
        p = row["price"]
        if   p >= 1.0:     price_str = f"${p:.4f}"
        elif p >= 0.001:   price_str = f"${p:.6f}"
        else:              price_str = f"${p:.8f}"

        # Var1h con color
        var1h_col = _ANSI_GREEN if row["var1h"] >= 0 else _ANSI_RED
        var1h_str = f"{row['var1h']:>+6.1f}%"

        print(
            f"  {i:>2}  "
            f"{row['symbol'].replace('/USDT', ''):<12}  "
            f"{price_str:>12}  "
            f"{var1h_col}{var1h_str}{_ANSI_RESET}  "
            f"{_ANSI_YELLOW}{row['var24h']:>+7.1f}%{_ANSI_RESET}  "
            f"{row['mom_sym']:>3}  "
            f"{ansi_color}{label}{_ANSI_RESET}"
        )

    print(f"{sep_m}")

    # Nota cruzada con el panel de reversiones
    n_rev = sum(1 for r in extremes if r["mom_dir"] == "COLAPSANDO")
    if n_rev:
        print(
            f"  → {n_rev} token(s) con MomDir ↓↓ — "
            f"aparecen en el panel de reversiones de arriba"
        )

    print(f"  {_ANSI_YELLOW}ADVERTENCIA: Este cuadro es informativo. No es asesoramiento")
    print(f"  financiero. No entrar long en tokens con pump excesivo.{_ANSI_RESET}")
    print(f"╚{sep_d[1:]}")


# ----------------------------------------------------------------
#  PASO 3 — CALCULAR INDICADORES
# ----------------------------------------------------------------

def _atr(df: pd.DataFrame, period: int = 14) -> np.ndarray:
    # PERF numpy rewrite — 2026-04-04: elimina pandas Series/concat/rolling (~0.6ms ganados)
    high  = df["high"].values.astype(float)
    low   = df["low"].values.astype(float)
    close = df["close"].values.astype(float)
    n = len(high)
    hl = high - low
    hc = np.abs(high[1:] - close[:-1])
    lc = np.abs(low[1:]  - close[:-1])
    tr = np.empty(n, dtype=float)
    tr[0] = hl[0]
    tr[1:] = np.maximum(np.maximum(hl[1:], hc), lc)
    # Rolling mean via prefix-sum (O(n), cero overhead de pandas)
    result = np.zeros(n, dtype=float)
    if n >= period:
        cs = np.concatenate(([0.0], np.cumsum(tr)))
        result[period - 1:] = (cs[period:] - cs[:n - period + 1]) / period
    return result


def _compute_metrics(
    df:        pd.DataFrame,
    oi:        float,
    vol_24h:   float,
    window:    int = 20,
) -> dict:
    """
    Calcula todas las variables del scanner a partir de OHLCV + OI.
    Z(t) = A(t) / eta  |  dZ/dt suavizado con EMA-3.
    """
    price = df["close"].values.astype(float)
    vol   = df["volume"].values.astype(float)

    atr_arr  = _atr(df)
    atr_last = float(atr_arr[-1])
    # PERF numpy — 2026-04-04: rolling last-value → np.mean sobre slice
    _wa = min(window, len(atr_arr))
    atr_mean = float(np.mean(atr_arr[-_wa:])) if _wa >= 3 else atr_last

    # PERF numpy — 2026-04-04: pct_change().iloc[-1] → aritmética directa
    mom = float((price[-1] - price[-2]) / price[-2]) if len(price) >= 2 and price[-2] != 0 else 0.0

    # Variacion 1h (cierre actual vs cierre hace 1 vela)
    if len(price) >= 2 and price[-2] != 0:
        var_1h = (price[-1] - price[-2]) / price[-2] * 100.0
    else:
        var_1h = 0.0

    eta = (vol_24h / 24.0) if vol_24h > 0 else float(price[-1] * vol[-1])
    eta = max(eta, 1.0)

    # FIX 4: Siempre usar price*vol como proxy dinámico.
    # Usar np.full(oi) hace Z_series FLAT → dZdt≈0 → E%≈0 → gráficos planos.
    # OI es un escalar estático, no una serie temporal candle-by-candle.
    A_series = price * vol
    Z_series = A_series / eta
    Z_last   = float(Z_series[-1])

    dZdt        = np.gradient(Z_series)
    # PERF numpy EWM — 2026-04-04: pandas ewm(3) → bucle recursivo (α=0.5, span=3)
    # adjust=False: y[i] = α·x[i] + (1-α)·y[i-1]
    _alpha = 0.5  # 2/(3+1)
    dZdt_smooth = np.empty_like(dZdt)
    dZdt_smooth[0] = dZdt[0]
    for _i in range(1, len(dZdt)):
        dZdt_smooth[_i] = _alpha * dZdt[_i] + (1.0 - _alpha) * dZdt_smooth[_i - 1]
    dZdt_last   = float(dZdt_smooth[-1])
    # PERF numpy — rolling last-value → np.mean/std sobre slice (ddof=1 para igualar pandas)
    _wd = min(window, len(dZdt_smooth))
    dZdt_mean = float(np.mean(dZdt_smooth[-_wd:])) if _wd >= 3 else 0.0
    dZdt_std  = float(np.std( dZdt_smooth[-_wd:], ddof=1)) if _wd >= 3 else 0.0

    vol_last = float(vol[-1])
    # PERF numpy — 2026-04-04: rolling last-value → np.mean sobre slice
    _wv = min(window, len(vol))
    vol_mean = float(np.mean(vol[-_wv:])) if _wv >= 3 else vol_last

    # FIX PREDICTIVO 4: Score de alineacion de MAs (calculado sobre los cierres)
    ma_score = _ma_alignment_score(price)

    # NUEVA FUNC 1: Direccion del momentum (d²P/dt²) — costo 0 requests
    mom_dir, acceleration, mom_dir_sym = get_momentum_direction(price, n=MOM_DIR_PERIODS)

    # NUEVA FUNC 2: Decaimiento de volumen — costo 0 requests
    # FIX BUG 1: desempaquetar (bool, ratio) para score de magnitud
    vol_decaying, vol_decay_ratio = _is_volume_decaying(vol)

    # NUEVA FUNC 2: Precio de inicio del pump (para calcular niveles de reversion)
    # Se aproxima al precio 2*N velas atras (inicio de la ventana de momentum)
    pump_start_idx   = max(0, len(price) - MOM_DIR_PERIODS * 2)
    pump_start_price = float(price[pump_start_idx])

    # ENHANCED: Curvatura parabólica (sin requests adicionales)
    curv         = detect_parabola(price)    if _ENHANCED_AVAILABLE else 0.0
    _parab       = classify_parabola(curv)   if _ENHANCED_AVAILABLE else ("NEUTRAL", "-", "")
    parab_label  = _parab[0] if isinstance(_parab, tuple) else _parab

    return {
        "price_arr":        price,
        "Z_series":         Z_series,
        "dZdt_smooth":      dZdt_smooth,
        "Z_last":           Z_last,
        "dZdt_last":        dZdt_last,
        "dZdt_mean":        dZdt_mean,
        "dZdt_std":         dZdt_std,
        "atr_last":         atr_last,
        "atr_mean":         atr_mean,
        "mom":              mom,
        "vol_last":         vol_last,
        "vol_mean":         vol_mean,
        "eta":              eta,
        "oi":               oi,
        "var_1h":           var_1h,
        "ma_score":         ma_score,
        "mom_dir":          mom_dir,           # NUEVA FUNC 1
        "acceleration":     acceleration,      # NUEVA FUNC 1 / 2
        "mom_dir_sym":      mom_dir_sym,       # NUEVA FUNC 1
        "vol_decaying":     vol_decaying,      # NUEVA FUNC 2
        "vol_decay_ratio":  vol_decay_ratio,   # FIX BUG 1: ratio para score magnitud
        "pump_start_price": pump_start_price,  # NUEVA FUNC 2
        "curv":             curv,              # ENHANCED
        "parab_label":      parab_label,       # ENHANCED
        "atr_arr":          atr_arr,           # I1: array completo para duración de compresión
    }


# ══════════════════════════════════════════════════════
# NORMALIZACIÓN UNIVERSAL — PENDIENTE
# ══════════════════════════════════════════════════════
# 4 intentos fallidos (2026-04-04 / 2026-04-05):
#
# v1: escala estimada por par → rompió VVV (−3.12%)
# v2: sigma_ratio = sigma_actual/sigma_hist
#     → CV=0.88 varianza infinita (cociente log-normal)
# v3: G*_norm = G*_raw / p90(historial)
#     → ratio_norm=0.96× (correcto) pero inestable
#     en primeras 200 velas (warmup)
# v4: NormalizadorUniversal con medianas
#     → ratio_sigma=1.01× (correcto) pero
#     los umbrales no son transferibles entre
#     Modo RAW y Modo NORM — escala incompatible
#
# CAUSA RAÍZ DEFINITIVA:
#   No se puede mezclar señales RAW con umbrales NORM.
#   El sistema debe ser 100% RAW O 100% NORM desde
#   la primera vela — no hay transición gradual posible.
#
# SOLUCIÓN CORRECTA (pendiente implementación):
#   Opción A — Pre-calentar con datos históricos:
#     Antes del backtest, calcular las medianas de
#     referencia usando TODOS los datos del MarketStore.
#     En la vela 1 ya tiene historial completo.
#     No hay período de warmup.
#
#   Opción B — Normalización offline:
#     Normalizar TODO el dataset antes de correr
#     el backtest. Los datos de entrada ya vienen
#     normalizados. El bot solo ve variables [0, ~3].
#
#   Opción C — Umbrales adaptativos:
#     Los umbrales G_star_min/weak/strong se adaptan
#     automáticamente a la escala actual del par.
#     En Modo RAW: umbral = 0.005
#     En Modo NORM: umbral = 0.005 × (G_raw_tipico/G_norm_tipico)
#     → misma selectividad en ambas escalas
#
# PRÓXIMO PASO:
#   Implementar Opción A (pre-calentamiento con
#   datos históricos del MarketStore).
#   NO activar hasta verificar con token sintético.
# ══════════════════════════════════════════════════════

def _compute_G_star_norm_PENDIENTE(  # DESACTIVADO — rollback 2026-04-05
    price_arr : "np.ndarray",
    atr_arr   : "np.ndarray",
    vol_last  : float = 1.0,
    vol_mean  : float = 1.0,
    N_corto   : int   = 20,
    N_hist    : int   = 200,
    gamma     : float = 1.20,
) -> dict:
    """
    FIX G* normalizado — 2026-04-05:
    G* adimensional normalizado por el historial del propio par.
    Hace que G* sea comparable entre pares sin importar precio/volatilidad absoluta.

    Componentes:
      σ_actual  = atr_last / atr_mean  (ventana corta N_corto)
      σ_hist    = media de (atr/atr_mean) sobre ventana histórica N_hist
      sigma_ratio = σ_actual / σ_hist

      C0_actual = (dZdt_last - mean_corto) / std_corto
      C0_hist   = media de |C0| sobre ventana histórica N_hist
      C0_ratio  = max(C0_actual, 0) / max(C0_hist, 1e-9)

      m0 = slope de mínimos / precio  (estructura higher/lower lows, ventana corta)
      R0 = RSI(14) / 100

      G_raw_long  = gamma × sigma_ratio × C0_ratio × max(m0, 0) × R0
      G_norm_long = G_raw_long / max(P70_hist, 1e-9)   (percentil 70 histórico)

    Requiere len(price_arr) >= N_hist + N_corto y len(atr_arr) >= N_hist.
    """
    import numpy as _np

    _VACIO = {
        "G_norm_long":   0.0,
        "G_norm_short":  0.0,
        "G_raw_long":    0.0,
        "G_raw_short":   0.0,
        "sigma_ratio":   0.0,
        "C0_ratio":      0.0,
        "P70_hist":      0.0,
        "sigma_actual":  0.0,
        "sigma_hist":    0.0,
        "suficientes_datos": False,
    }

    n_p   = len(price_arr)
    n_atr = len(atr_arr)
    _MIN_LEN = N_hist + N_corto

    if n_p < _MIN_LEN or n_atr < N_hist:
        return _VACIO

    try:
        # ── VENTANA CORTA: indicadores actuales ────────────────────────
        _p_corto  = price_arr[-N_corto:]
        _atr_corto = atr_arr[-N_corto:]

        # σ_actual = atr_last / atr_mean  (squeeze ratio)
        _atr_mean_c = _np.mean(_atr_corto)
        if _atr_mean_c < 1e-12:
            return _VACIO
        sigma_actual = _atr_corto[-1] / _atr_mean_c

        # C0_actual: retornos como proxy de dZdt
        _rets_c  = _np.diff(_p_corto) / _np.maximum(_p_corto[:-1], 1e-12)
        _mean_rc = _np.mean(_rets_c)
        _std_rc  = _np.std(_rets_c)
        C0_actual = (_rets_c[-1] - _mean_rc) / max(_std_rc, 1e-9) if _std_rc > 1e-12 else 0.0

        # m0: slope de mínimos / precio  (higher/lower lows)
        _half    = N_corto // 2
        _p_h1    = _p_corto[:_half]
        _p_h2    = _p_corto[_half:]
        _min_h1  = _np.min(_p_h1)
        _min_h2  = _np.min(_p_h2)
        _p_ref   = _p_corto[-1]
        m0       = (_min_h2 - _min_h1) / max(_p_ref, 1e-12)

        # R0: RSI(14) normalizado
        _N_RSI   = 14
        _p_rsi   = price_arr[-(_N_RSI + 1):]
        _rsi_ret = _np.diff(_p_rsi)
        _gains   = _np.where(_rsi_ret > 0, _rsi_ret, 0.0)
        _losses  = _np.where(_rsi_ret < 0, -_rsi_ret, 0.0)
        _avg_g   = _np.mean(_gains) if len(_gains) > 0 else 0.0
        _avg_l   = _np.mean(_losses) if len(_losses) > 0 else 1e-9
        _rs      = _avg_g / max(_avg_l, 1e-9)
        R0       = (100.0 - 100.0 / (1.0 + _rs)) / 100.0

        # ── VENTANA HISTÓRICA: baseline del par ────────────────────────
        _p_hist   = price_arr[-_MIN_LEN:-N_corto]   # N_hist barras históricas
        _atr_hist = atr_arr[-N_hist:-N_corto] if n_atr >= _MIN_LEN else atr_arr[:N_hist]

        # σ_hist: media de squeeze ratio histórico
        _sigma_vals = []
        _step_h = max(N_corto // 2, 1)
        for _i in range(0, len(_atr_hist) - N_corto, _step_h):
            _blk    = _atr_hist[_i:_i + N_corto]
            _bm     = _np.mean(_blk)
            if _bm > 1e-12:
                _sigma_vals.append(_blk[-1] / _bm)
        sigma_hist = _np.mean(_sigma_vals) if _sigma_vals else 1.0

        # C0_hist: media de |C0| histórico
        _c0_vals = []
        _p_hist_all = price_arr[-_MIN_LEN:]
        for _i in range(0, len(_p_hist_all) - N_corto - 1, _step_h):
            _blk_p  = _p_hist_all[_i:_i + N_corto]
            _rets_b = _np.diff(_blk_p) / _np.maximum(_blk_p[:-1], 1e-12)
            _std_b  = _np.std(_rets_b)
            if _std_b > 1e-12:
                _c0_v   = (_rets_b[-1] - _np.mean(_rets_b)) / _std_b
                _c0_vals.append(abs(_c0_v))
        C0_hist = _np.mean(_c0_vals) if _c0_vals else 1.0

        # ── RATIOS: normalización adimensional ─────────────────────────
        sigma_ratio = sigma_actual / max(sigma_hist, 1e-9)
        C0_ratio    = max(C0_actual, 0.0) / max(C0_hist, 1e-9)
        C0_ratio_s  = max(-C0_actual, 0.0) / max(C0_hist, 1e-9)   # SHORT

        # ── G* RAW: fórmula ODE ────────────────────────────────────────
        G_raw_long  = gamma * sigma_ratio * C0_ratio  * max(m0, 0.0) * R0
        G_raw_short = gamma * sigma_ratio * C0_ratio_s * max(-m0, 0.0) * (1.0 - R0)

        # ── P70 HISTÓRICO: percentil 70 de G* raw en historia ──────────
        _g_hist_vals = []
        for _i in range(0, len(_p_hist_all) - N_corto - _N_RSI - 2, _step_h):
            _blk_p2 = _p_hist_all[_i:_i + N_corto]
            _blk_a2 = atr_arr[max(0, _i - N_hist):_i + N_corto]
            if len(_blk_p2) < N_corto or len(_blk_a2) < 2:
                continue
            _bm2    = _np.mean(_blk_a2[-N_corto:])
            if _bm2 < 1e-12:
                continue
            _sr2    = _blk_a2[-1] / _bm2
            _rets2  = _np.diff(_blk_p2) / _np.maximum(_blk_p2[:-1], 1e-12)
            _std2   = _np.std(_rets2)
            if _std2 < 1e-12:
                continue
            _c2     = max((_rets2[-1] - _np.mean(_rets2)) / _std2, 0.0) / max(C0_hist, 1e-9)
            _min1   = _np.min(_blk_p2[:N_corto//2])
            _min2   = _np.min(_blk_p2[N_corto//2:])
            _m2     = max((_min2 - _min1) / max(_blk_p2[-1], 1e-12), 0.0)
            # simplified R0 for historical
            _rp2    = _p_hist_all[max(0, _i - _N_RSI):_i + N_corto]
            _rd2    = _np.diff(_rp2)
            _avg_g2 = _np.mean(_np.where(_rd2 > 0, _rd2, 0.0)) if len(_rd2) > 0 else 0.0
            _avg_l2 = _np.mean(_np.where(_rd2 < 0, -_rd2, 0.0)) if len(_rd2) > 0 else 1e-9
            _rs2    = _avg_g2 / max(_avg_l2, 1e-9)
            _r2     = (100.0 - 100.0 / (1.0 + _rs2)) / 100.0
            _g_hist_vals.append(gamma * _sr2 * _c2 * _m2 * _r2)

        P70_hist = float(_np.percentile(_g_hist_vals, 70)) if len(_g_hist_vals) >= 5 else 0.0

        # ── G* NORMALIZADO ─────────────────────────────────────────────
        # FIX G*_norm → gates — 2026-04-05:
        # Si P70≈0 (sin baseline histórico real, e.g. historia plana), usar G_raw
        # directamente. Misma escala que Modo 1 → los umbrales siguen siendo válidos.
        # En producción con historia activa, P70>0 → G_norm = G_raw/P70 (adimensional).
        if P70_hist < 1e-6:
            G_norm_long  = G_raw_long    # sin baseline → raw pasa directo
            G_norm_short = G_raw_short
        else:
            G_norm_long  = G_raw_long  / P70_hist
            G_norm_short = G_raw_short / P70_hist

        return {
            "G_norm_long":   float(G_norm_long),
            "G_norm_short":  float(G_norm_short),
            "G_raw_long":    float(G_raw_long),
            "G_raw_short":   float(G_raw_short),
            "sigma_ratio":   float(sigma_ratio),
            "C0_ratio":      float(C0_ratio),
            "P70_hist":      float(P70_hist),
            "sigma_actual":  float(sigma_actual),
            "sigma_hist":    float(sigma_hist),
            "suficientes_datos": True,
        }
    except Exception:
        return _VACIO


# ══════════════════════════════════════════════════════════════════════════════
# G*_norm v3 — normalización por percentil_90 rolling
# FIX G*_norm v3 — 2026-04-05
# ══════════════════════════════════════════════════════════════════════════════

def _compute_G_star_norm_v3(
    G_raw_history : list,
    G_raw_actual  : float,
    N_warmup      : int   = 500,
    percentil     : float = 90.0,
) -> dict:
    """
    G*_norm v3 — normalización por percentil_90 rolling.

    Arquitectura estable (FIX G*_norm v3 — 2026-04-05):
      G*_norm = G*_raw / percentil_90(historial_G*_raw, ventana=N_warmup)

    Propiedades matemáticas:
      - Acotado en [0, ~2] por construcción (escala natural del percentil)
      - No depende de atr_last/atr_mean directamente (sin cociente log-normal)
      - CV del p90 ~ 0.07 con N=500 (vs CV=0.88 de sigma_ratio — 12x más estable)
      - Comparable entre pares: ratio_norm(VVV/PAXG) ~ 0.96 vs ratio_raw ~ 14x
      - Requiere historial de N_warmup valores de G*_raw del mismo par

    Verificado en PASO 0 (diag_paso0.py — 2026-04-05):
      Enfoque A: ratio_norm = 0.956 con mismo momentum relativo
      Enfoque B: ratio_norm = 1.59 cuando ambos pares activos
    """
    import numpy as _np

    _VACIO_V3 = {
        "G_norm":            0.0,
        "p90":               0.0,
        "G_raw":             float(G_raw_actual),
        "suficientes_datos": False,
        "n_historia":        len(G_raw_history),
        "n_positivos":       0,
        "motivo":            "",
    }

    if len(G_raw_history) < N_warmup:
        _VACIO_V3["motivo"] = f"Solo {len(G_raw_history)}/{N_warmup} valores en historial"
        return _VACIO_V3

    hist_positivo = [g for g in G_raw_history[-N_warmup:] if g > 0]

    if len(hist_positivo) < 50:
        _VACIO_V3["n_positivos"] = len(hist_positivo)
        _VACIO_V3["motivo"] = f"Solo {len(hist_positivo)}/50 valores positivos en historial"
        return _VACIO_V3

    p90 = float(_np.percentile(hist_positivo, percentil))

    if p90 < 1e-9:
        _VACIO_V3["n_positivos"] = len(hist_positivo)
        _VACIO_V3["motivo"] = "p90 ~ 0 — historial plano"
        return _VACIO_V3

    G_norm = float(G_raw_actual) / p90

    return {
        "G_norm":            round(G_norm,       6),
        "p90":               round(p90,          8),
        "G_raw":             round(G_raw_actual, 8),
        "suficientes_datos": True,
        "n_historia":        len(G_raw_history),
        "n_positivos":       len(hist_positivo),
        "motivo":            "",
    }


# ----------------------------------------------------------------
#  PASO 4b — ODE: ENERGÍA INTERNA DEL SISTEMA (G*)
# ----------------------------------------------------------------

def _compute_ode_metrics(
    metrics:      dict,
    symbol:       str   = "",
    normalizador: "NormalizadorUniversal | None" = None,
) -> dict:
    """
    FIX normalizacion universal — 2026-04-05: G* con Modo RAW / Modo NORM.

    Modo RAW (n < N_MIN o sin symbol/normalizador):
      G*(LONG)  = γ × σ₀ × C₀⁺ × m₀⁺ × R₀ / τ   (comportamiento original)
      Componentes:
        σ₀ = atr_last / atr_mean         (squeeze ratio — rel. a ventana 20)
        C₀ = (dZdt_last - mean) / std    (energia normalizada ≈ CVD proxy)
        m₀ = slope de minimos / precio   (higher/lower lows)
        R₀ = RSI(14) / 100

    Modo NORM (n >= N_MIN y symbol provisto):
      G*(LONG)  = γ × sigma_norm × max(C0_norm, 0) × max(mom_norm, 0) × vol_norm
      Variables adimensionales (mediana 500 velas del propio par):
        sigma_norm = sigma_actual / mediana(sigma_hist)
        C0_norm    = (atr_antiguo - atr_reciente) / atr_antiguo (ratio compresion)
        mom_norm   = m0_actual / mediana(|m0_hist|)   ← FIX clave para PAXG
        vol_norm   = vol_actual / mediana(vol_hist)
      Mismo umbral para TODOS los pares. PAXG y VVV son comparables.

    Retrocompatible: callers sin symbol/normalizador usan Modo RAW sin cambio.
    """
    import numpy as _np
    import os as _os
    import json as _json

    # ── Leer config de calibration.json (con defaults robustos) ──────────────
    # Modo RAW: umbrales originales
    _G_MIN    = 0.03
    _G_WEAK   = 0.08
    _G_STRONG = 0.15
    _SZ_WEAK  = 0.30
    _SZ_MED   = 0.60
    _GAMMA    = 1.20
    _TAU      = 0.30
    # ROLLBACK 2026-04-05: force_raw_norm global — siempre Modo RAW
    _force_raw_global = True  # default seguro: siempre RAW
    try:
        # PERF calib cache — 2026-04-04: usar cache compartido (TTL 60s)
        _calib = _get_calib_full()
        _cfg = _calib.get("ode_config", {})
        if _cfg.get("enabled", True):
            _G_MIN    = float(_cfg.get("G_star_min",    _G_MIN))
            _G_WEAK   = float(_cfg.get("G_star_weak",   _G_WEAK))
            _G_STRONG = float(_cfg.get("G_star_strong", _G_STRONG))
            _SZ_WEAK  = float(_cfg.get("sizing_weak",   _SZ_WEAK))
            _SZ_MED   = float(_cfg.get("sizing_medium", _SZ_MED))
        _force_raw_global = bool(_calib.get("force_raw_norm", True))
        # Override por par: ode_config_por_par[symbol].force_raw_norm
        # Permite activar NORM par a par mientras otros siguen en RAW.
        if symbol:
            _sym_key = symbol.replace("/", "").upper()  # "VVV/USDT" → "VVVUSDT"
            _par_frn = _calib.get("ode_config_por_par", {}) \
                             .get(_sym_key, {}) \
                             .get("force_raw_norm")
            if _par_frn is not None:
                _force_raw_global = bool(_par_frn)
    except Exception:
        pass

    _NEUTRAL = {
        "ode_sigma": 1.0, "ode_C0": 0.0, "ode_m0": 0.0, "ode_R0": 0.5,
        "ode_G_long": 0.0, "ode_G_short": 0.0,
        "ode_dG_long": 0.0, "ode_dG_short": 0.0,
        "ode_sizing_long": 1.0, "ode_sizing_short": 1.0,  # 1.0 = sin filtro
    }

    price_arr = metrics.get("price_arr")
    if price_arr is None or len(price_arr) < 15:
        return _NEUTRAL

    # ── σ₀: squeeze ratio ────────────────────────────────────────────────────
    atr_last = float(metrics.get("atr_last", 1.0))
    atr_mean = float(metrics.get("atr_mean", 1.0))
    sigma_0  = float(_np.clip(atr_last / (atr_mean + 1e-9), 0.1, 5.0))

    # ── C₀: energía normalizada (proxy CVD) ──────────────────────────────────
    dZdt_last = float(metrics.get("dZdt_last", 0.0))
    dZdt_mean = float(metrics.get("dZdt_mean", 0.0))
    dZdt_std  = float(metrics.get("dZdt_std",  1.0))
    C_0 = float(_np.clip((dZdt_last - dZdt_mean) / (dZdt_std + 1e-9), -5.0, 5.0))

    # ── m₀: slope de mínimos (estructura higher/lower lows) ──────────────────
    prices_10  = _np.array(price_arr[-10:], dtype=float)
    n10        = len(prices_10)
    roll_min   = _np.array([prices_10[max(0, i - 2):i + 1].min() for i in range(n10)])
    y_min      = roll_min[-8:] if len(roll_min) >= 8 else roll_min
    x_min      = _np.arange(len(y_min), dtype=float)
    if len(x_min) >= 2:
        slope = _np.polyfit(x_min, y_min, 1)[0]
        m_0   = float(_np.clip(slope / (float(price_arr[-1]) + 1e-9), -0.01, 0.01))
    else:
        m_0 = 0.0

    # ── R₀: RSI(14) normalizado ───────────────────────────────────────────────
    diffs  = _np.diff(_np.array(price_arr[-15:], dtype=float))
    gains  = _np.where(diffs > 0, diffs, 0.0)
    losses = _np.where(diffs < 0, -diffs, 0.0)
    RS     = gains.mean() / (losses.mean() + 1e-9)
    R_0    = float(_np.clip((100.0 - 100.0 / (1.0 + RS)) / 100.0, 0.01, 0.99))

    # ── Normalizacion universal — FIX 2026-04-05 ─────────────────────────────
    # Variables extra para el normalizador
    atr_pct = atr_last / (float(price_arr[-1]) + 1e-9) if len(price_arr) else 0.0
    vol_last = float(metrics.get("vol_last", 0.0))
    vol_mean = float(metrics.get("vol_mean", 1.0))

    _modo_norm = False
    _norm_vars: dict = {}

    if symbol and normalizador is not None and not _force_raw_global:
        try:
            # Actualizar historial del par con los valores actuales
            normalizador.actualizar(
                symbol  = symbol,
                sigma   = sigma_0,    # atr_last/atr_mean ya es ratio adimensional
                atr_pct = atr_pct,
                vol     = vol_last,
                mom     = m_0,
            )
            # Intentar normalizacion si hay historial suficiente
            if normalizador.tiene_historial(symbol):
                # Calcular atr_reciente y atr_antiguo para C0_norm
                atr_arr = metrics.get("atr_arr")
                if atr_arr is not None and len(atr_arr) >= 14:
                    _atr_reciente = float(_np.mean(atr_arr[-7:]))
                    _atr_antiguo  = float(_np.mean(atr_arr[-14:-7]))
                else:
                    _atr_reciente = atr_last
                    _atr_antiguo  = atr_mean

                _norm_vars = normalizador.normalizar(
                    symbol       = symbol,
                    sigma        = sigma_0,
                    atr_pct      = atr_pct,
                    vol          = vol_last,
                    mom          = m_0,
                    atr_reciente = _atr_reciente,
                    atr_antiguo  = _atr_antiguo,
                )
                _modo_norm = _norm_vars.get("normalizado", False)
        except Exception:
            _modo_norm = False
    elif symbol and normalizador is not None and _force_raw_global:
        # force_raw_norm=true global: acumular historial pero NO activar NORM
        # (permite calibración futura sin contaminar la señal actual)
        try:
            normalizador.actualizar(
                symbol  = symbol,
                sigma   = sigma_0,
                atr_pct = atr_pct,
                vol     = vol_last,
                mom     = m_0,
            )
        except Exception:
            pass

    # ── G* LONG / SHORT ───────────────────────────────────────────────────────
    if _modo_norm:
        # Modo NORM: variables adimensionales del par
        # Umbrales de calibration.json: G_norm_min=0.30, G_norm_weak=1.00, etc.
        _sn  = float(_norm_vars.get("sigma_norm", sigma_0))
        _c0n = float(_norm_vars.get("C0_norm",    0.0))
        _mn  = float(_norm_vars.get("mom_norm",   m_0))
        _vn  = float(_norm_vars.get("vol_norm",   1.0))

        C_long        = max(_c0n,  0.0)
        C_short       = max(-_c0n, 0.0)
        m_long_n      = max(_mn,  0.0)
        m_short_n     = max(-_mn, 0.0)

        dG_long  = _GAMMA * _sn * C_long  * m_long_n  * _vn
        dG_short = _GAMMA * _sn * C_short * m_short_n * _vn
        G_star_long  = dG_long   # sin /TAU — escala adimensional
        G_star_short = dG_short
    else:
        # Modo RAW: formula original (retrocompatible)
        C_long        = max(C_0, 0.0)
        m_long        = max(m_0, 0.0)
        dG_long       = _GAMMA * sigma_0 * C_long  * m_long  * R_0
        G_star_long   = dG_long / _TAU

        C_short       = max(-C_0, 0.0)
        m_short       = max(-m_0, 0.0)
        R_short       = 1.0 - R_0
        dG_short      = _GAMMA * sigma_0 * C_short * m_short * R_short
        G_star_short  = dG_short / _TAU

    # ── Sizing table — Opción A activa 2026-04-05 ─────────────────────────────
    # Modo NORM: umbral RAW como proxy (G*_norm >> G*_raw → casi siempre 1.0).
    # Calibrar umbrales NORM específicos una vez que VVV NORM PnL > 0% confirmado.
    # Modo RAW: umbrales forenses calibrados (G_star_min=0.005).
    _g_min_eff    = _G_MIN
    _g_weak_eff   = _G_WEAK
    _g_strong_eff = _G_STRONG

    def _sizing(g: float) -> float:
        if g < _g_min_eff:    return 0.0
        if g < _g_weak_eff:   return _SZ_WEAK
        if g < _g_strong_eff: return _SZ_MED
        return 1.0

    # ── Variables para SL/TP dinamico (sl_tp_engine.py) ──────────────────────
    # Modo NORM: valores reales del normalizador
    # Modo RAW:  proxies equivalentes para compatibilidad
    if _modo_norm:
        _sltp_sigma_norm = float(_norm_vars.get("sigma_norm", sigma_0))
        _sltp_atr_norm   = float(_norm_vars.get("atr_norm",   1.0))
        _sltp_atr_ref    = float(_norm_vars.get("atr_ref",    atr_pct))  # decimal
    else:
        # RAW: sigma ya es relativo (atr/atr_mean), atr_norm=1.0 (sin escala extra)
        _sltp_sigma_norm = sigma_0
        _sltp_atr_norm   = 1.0
        _sltp_atr_ref    = atr_pct    # atr_last/price — mismo decimal que NORM

    return {
        "ode_sigma":        round(sigma_0,           4),
        "ode_C0":           round(C_0,               4),
        "ode_m0":           round(m_0,               8),
        "ode_R0":           round(R_0,               4),
        "ode_G_long":       round(G_star_long,       6),
        "ode_G_short":      round(G_star_short,      6),
        "ode_dG_long":      round(dG_long,           6),
        "ode_dG_short":     round(dG_short,          6),
        "ode_sizing_long":  _sizing(G_star_long),
        "ode_sizing_short": _sizing(G_star_short),
        "ode_modo_norm":    _modo_norm,              # log: True=NORM, False=RAW
        # Inputs para compute_sl_tp_dinamico()
        "ode_sigma_norm":   round(_sltp_sigma_norm,  4),
        "ode_atr_norm":     round(_sltp_atr_norm,    4),
        "ode_atr_ref":      round(_sltp_atr_ref,     8),  # decimal (0.005 = 0.5%)
    }


# ── EWS — Early Warning Signals de bifurcación (FIX EWS — 2026-04-03) ────────

def _compute_ews_metrics(metrics: dict) -> dict:
    """
    Calcula los Early Warning Signals (EWS) de bifurcación silla-nodo.
    Estas señales son consecuencias matemáticas necesarias de la teoría de
    sistemas dinámicos — no heurísticos — y ocurren ANTES de toda bifurcación.

    Forma normal de la bifurcación: dP/dt = μ(t) + P²
      μ > 0 → equilibrio estable (acumulación)
      μ → 0 → vecindad pre-pump     ← ENTRADA AQUÍ
      μ < 0 → no hay equilibrio → pump

    Los 3 EWS garantizados por la teoría:
      1. Critical Slowing Down (AR1):    autocorrelación lag-1 → 1
      2. Aumento de Varianza (VarRatio): var a corto / var a largo → ∞
      3. Asimetría Positiva (Skewness):  distribución de retornos → positiva

    La función Φ(t) combina EWS + ODE en una probabilidad pre-pump [0,1].
    Pesos iniciales (se calibran con regresión logística tras primer backtest).

    Retorna dict con claves ews_*.
    """
    import numpy as _np
    import os as _os
    import json as _json

    _NEUTRAL = {
        "ews_AR1": 0.0, "ews_VarRatio": 1.0,
        "ews_Skewness": 0.0, "ews_Phi": 0.0,
        "ews_dPhi_dt": 0.0, "ews_signal": "NEUTRAL",
    }

    price_arr = metrics.get("price_arr")
    if price_arr is None or len(price_arr) < 22:
        return _NEUTRAL

    # Leer config de calibration.json (thresholds ajustables)
    _PHI_PREPUMP = 0.65
    _PHI_WATCH   = 0.55
    _GANANCIA    = 4.0
    try:
        # PERF calib cache — 2026-04-04: usar cache compartido (TTL 60s)
        _cfg = _get_calib_full().get("ews_config", {})
        if _cfg.get("enabled", True):
            _PHI_PREPUMP = float(_cfg.get("phi_prepump",       _PHI_PREPUMP))
            _PHI_WATCH   = float(_cfg.get("phi_watch",         _PHI_WATCH))
            _GANANCIA    = float(_cfg.get("ganancia_sigmoide",  _GANANCIA))
    except Exception:
        pass

    # ── Retornos logarítmicos ──────────────────────────────────────────────────
    retornos = _np.diff(_np.log(_np.array(price_arr, dtype=float) + 1e-10))

    # ── EWS 1: AR1 — Critical Slowing Down ────────────────────────────────────
    # Autocorrelación lag-1 sobre últimas 20 velas.
    # AR1 → 1 significa que el sistema pierde resiliencia antes de la bifurcación.
    ret_20 = retornos[-20:]
    if ret_20.std() > 0:
        AR1 = float(_np.corrcoef(ret_20[:-1], ret_20[1:])[0, 1])
        AR1 = float(_np.clip(AR1, -1.0, 1.0))
    else:
        AR1 = 0.0

    # ── EWS 2: VarRatio — Aumento de Varianza ────────────────────────────────
    # La varianza crece antes de la bifurcación (amplificación de fluctuaciones).
    std_5  = retornos[-5:].std()
    std_20 = retornos[-20:].std()
    VarRatio = float(_np.clip(std_5 / (std_20 + 1e-10), 0.0, 10.0))

    # ── EWS 3: Skewness — Asimetría Pre-pump ──────────────────────────────────
    # Retornos se sesgan positivamente antes del pump (cola derecha se alarga).
    ret_10 = retornos[-10:]
    if len(ret_10) >= 3 and ret_10.std() > 0:
        mu_r  = ret_10.mean()
        sig_r = ret_10.std()
        Skewness = float(_np.clip(_np.mean(((ret_10 - mu_r) / sig_r) ** 3), -5.0, 5.0))
    else:
        Skewness = 0.0

    # ── Función Φ(t) — Probabilidad Pre-pump ──────────────────────────────────
    # Variables ODE ya calculadas en _compute_ode_metrics()
    C_0     = float(metrics.get("ode_C0",      0.0))
    sigma_0 = float(metrics.get("ode_sigma",   1.0))
    m_0     = float(metrics.get("ode_m0",      0.0)) * 1000   # escalar a [−10, 10]
    dG_dt   = float(metrics.get("ode_dG_long", 0.0)) * 100    # escalar a [0, ~5]

    # Normalizar todo al rango [0, 1]
    AR1_norm   = float(_np.clip((AR1 + 1.0) / 2.0,     0.0, 1.0))  # [-1,1] → [0,1]
    Var_norm   = float(_np.clip(VarRatio / 3.0,         0.0, 1.0))  # [0,3]  → [0,1]
    Skew_norm  = float(_np.clip((Skewness + 5.0) / 10.0, 0.0, 1.0)) # [-5,5] → [0,1]
    sigma_norm = float(_np.clip(1.0 - sigma_0,          0.0, 1.0))  # σ<1 = comprimido
    C0_norm    = float(_np.clip((C_0 + 5.0) / 10.0,    0.0, 1.0))  # [-5,5] → [0,1]
    m0_norm    = float(_np.clip((m_0 + 5.0) / 10.0,    0.0, 1.0))  # normalizado
    dG_norm    = float(_np.clip(dG_dt / 10.0,           0.0, 1.0))  # aceleración

    # Pesos iniciales — se calibran con regresión logística después del primer backtest
    z = (0.20 * AR1_norm    +   # critical slowing down — señal principal
         0.15 * Var_norm    +   # aumento de varianza
         0.10 * Skew_norm   +   # asimetría — señal complementaria
         0.15 * sigma_norm  +   # compresión de volatilidad
         0.20 * C0_norm     +   # presión compradora (CVD proxy)
         0.10 * m0_norm     +   # estructura de mínimos
         0.10 * dG_norm)        # aceleración del gatillo ODE

    # Sigmoide centrada en 0.5 con ganancia configurable
    Phi = float(1.0 / (1.0 + _np.exp(-_GANANCIA * (z - 0.5))))

    # ── dΦ/dt — proxy con aceleración del precio ──────────────────────────────
    aceleracion = float(metrics.get("acceleration", 0.0))
    dPhi_dt = float(_np.sign(aceleracion) * min(abs(aceleracion), 1.0))

    # ── Clasificación ─────────────────────────────────────────────────────────
    if Phi > _PHI_PREPUMP and dPhi_dt > 0:
        ews_signal = "PREPUMP"
    elif Phi > _PHI_WATCH:
        ews_signal = "WATCH"
    else:
        ews_signal = "NEUTRAL"

    return {
        "ews_AR1":      round(AR1,      4),
        "ews_VarRatio": round(VarRatio, 4),
        "ews_Skewness": round(Skewness, 4),
        "ews_Phi":      round(Phi,      4),
        "ews_dPhi_dt":  round(dPhi_dt,  4),
        "ews_signal":   ews_signal,
    }


# ----------------------------------------------------------------
#  PASO 4 — SCORE CUANTITATIVO
# ----------------------------------------------------------------

def compute_scanner_score(
    dZdt_last: float, dZdt_mean: float, dZdt_std: float,
    atr_last:  float, atr_mean:  float,
    mom_last:  float,
    vol_last:  float, vol_mean:  float,
    ma_score:  float = 0.0,
    symbol:    str   = "",
    atr_arr:   "np.ndarray | None" = None,   # I1: array ATR para duración
) -> tuple[float, dict]:
    """
    Score ponderado 0-100.
    FIX PREDICTIVO 4: Score = WEIGHT_E*E + WEIGHT_M*M + WEIGHT_A*A + WEIGHT_V*V + WEIGHT_MA*MA
    I1: Componente A combina intensidad (60%) y duración de compresión (40%).
    """
    if dZdt_std > 1e-12:
        sigmas       = (dZdt_last - dZdt_mean) / dZdt_std
        energy_score = float(min(max(sigmas / 3.0 * 100.0, 0.0), 100.0))
    else:
        energy_score = 50.0 if dZdt_last > dZdt_mean else 0.0

    mom_pct = mom_last * 100.0
    if mom_pct >= 0:
        momentum_score = float(min(50.0 + mom_pct * 12.5, 100.0))
    else:
        momentum_score = float(max(50.0 + mom_pct * 5.0, 0.0))

    if atr_mean > 1e-12:
        compression         = max((atr_mean - atr_last) / atr_mean, 0.0)
        atr_intens_score    = float(min(compression * 200.0, 100.0))

        # I1: Duración de compresión — contar velas consecutivas donde ATR < umbral
        if atr_arr is not None and len(atr_arr) >= 4:
            umbral_compress = atr_mean * ATR_COMPRESS_RATIO
            # Contar desde el final hacia atrás cuántas velas cumplen ATR < umbral
            duracion = 0
            for _v in reversed(atr_arr):
                if _v < umbral_compress:
                    duracion += 1
                else:
                    break
            # Tabla de duración → score
            if   duracion < 4:  dur_score = 0.0
            elif duracion < 8:  dur_score = 25.0
            elif duracion < 16: dur_score = 60.0
            elif duracion < 30: dur_score = 85.0
            else:               dur_score = 100.0
            # Blend: intensidad 60% + duración 40%
            atr_comp_score = float(
                atr_intens_score * ATR_COMPRESS_INTENS_W +
                dur_score        * ATR_COMPRESS_DURA_W
            )
        else:
            atr_comp_score = atr_intens_score
    else:
        atr_comp_score = 0.0

    if vol_mean > 1e-12:
        ratio        = vol_last / vol_mean
        volume_score = float(min(max((ratio - 1.0) * 100.0, 0.0), 100.0))
    else:
        volume_score = 0.0

    if DEBUG_SCORING:
        _s = f"{(dZdt_last-dZdt_mean)/dZdt_std:+.2f}σ" if dZdt_std > 1e-12 else "std≈0"
        _vr = vol_last / vol_mean if vol_mean > 1e-12 else 0.0
        print(
            f"\n  [DEBUG] {symbol or '?':>16} | "
            f"dZdt={dZdt_last:+.4f} mean={dZdt_mean:+.4f} std={dZdt_std:.4f} ({_s})\n"
            f"  {'':>18} mom={mom_pct:+.4f}%  atr_last={atr_last:.6f}  "
            f"atr_mean={atr_mean:.6f}  vol_ratio={_vr:.2f}x\n"
            f"  {'':>18} E={energy_score:5.1f} M={momentum_score:5.1f} "
            f"A={atr_comp_score:5.1f} V={volume_score:5.1f} MA={ma_score:5.1f}"
        )

    # Mejora E: Usar pesos calibrados si calibration.json está disponible
    _pesos = _get_pesos_calibrados()
    total = (
        _pesos["E"]  * energy_score   +
        _pesos["M"]  * momentum_score +
        _pesos["A"]  * atr_comp_score +
        _pesos["V"]  * volume_score   +
        _pesos["MA"] * ma_score
    )

    return float(total), {
        "energy":   energy_score,
        "momentum": momentum_score,
        "atr_comp": atr_comp_score,
        "volume":   volume_score,
        "ma_align": ma_score,
    }


def score_to_signal(score: float) -> str:
    # MEJORA 3: usa umbrales dinámicos ajustados por fase de mercado (BULL/BEAR)
    if score >= _score_high_pump:
        return "HIGH PROB PUMP"
    elif score >= _score_momentum:
        return "MOMENTUM BUILD"
    elif score >= SCORE_ACCUMULATION:
        return "ACCUMULATION"
    return "NORMAL"


# ----------------------------------------------------------------
#  ANALISIS COMPLETO DE UN SIMBOLO
# ----------------------------------------------------------------

def _gestionar_entrada_diferida(
    symbol:       str,
    tick_actual:  int,
    score:        float,
    signal:       str,
    metrics:      dict,
) -> tuple:
    """
    FIX entrada_diferida — 2026-04-03: gestiona el mecanismo de entrada en T-2.

    Cuando se detecta ACCUMULATION:
      → guarda la señal como pendiente (no entra ahora)
      → espera _GAP_VELAS_DIFERIDA ticks
      → en tick_entrada verifica si el setup sigue válido
      → si sí: retorna ("PREPUMP_DIFERIDO", True)
      → si no: cancela y retorna (signal_original, False)

    Retorna:
      (signal_final, es_diferida)
      signal_final=None → todavía en espera (no procesar este tick)
    """
    global _señales_pendientes

    # ACTIVADO BT11 — 2026-04-04: verificar flag enabled en calibration.json.
    # Si enabled=false → pasar señal sin modificar (módulo desactivado).
    # Fallback False: si calibration.json no existe o no tiene la clave, no diferir.
    try:
        # PERF calib cache — 2026-04-04: usar cache compartido (TTL 60s)
        _diferida_enabled = _get_calib_full().get(
            "entrada_diferida", {}
        ).get("enabled", False)
    except Exception:
        _diferida_enabled = False
    if not _diferida_enabled:
        return signal, False   # módulo desactivado → pasar sin modificar

    precio_actual = float(metrics.get("price_arr", [0.0])[-1])

    # ── Señal pendiente para este símbolo ─────────────────────────────────────
    if symbol in _señales_pendientes:
        pendiente = _señales_pendientes[symbol]

        if tick_actual >= pendiente["tick_entrada"]:
            # Momento de verificar si el setup sigue válido

            # C1: señal sigue siendo operable (no explosionó ya)
            señal_valida = signal in ("ACCUMULATION", "MOMENTUM BUILD")

            # C2: precio no cayó más del 3% desde la detección (señal falsa)
            precio_detec = pendiente["precio_deteccion"]
            caida_pct    = (precio_detec - precio_actual) / (precio_detec + 1e-10)
            no_cayó      = caida_pct < 0.03

            # C3: pump no ocurrió ya (HIGH PROB PUMP = llegamos tarde)
            no_explotó   = "HIGH PROB PUMP" not in signal

            if señal_valida and no_cayó and no_explotó:
                del _señales_pendientes[symbol]
                # FIX dirección — 2026-04-04: retornar señal original operable
                # ("ACCUMULATION" o "MOMENTUM BUILD") en lugar de "PREPUMP_DIFERIDO".
                # _determine_direction() no reconoce "PREPUMP_DIFERIDO" → rechazaba todo.
                # es_diferida=True preserva el contexto para sizing reducido en RiskEngine.
                return signal, True
            else:
                razon = []
                if not señal_valida: razon.append(f"señal cambió→{signal}")
                if not no_cayó:      razon.append(f"cayó {caida_pct*100:.1f}%")
                if not no_explotó:   razon.append("pump ya ocurrió")
                log.debug("[DIFERIDA] %s cancelada: %s", symbol, ", ".join(razon))
                del _señales_pendientes[symbol]
                return signal, False
        else:
            # Todavía en el gap de espera — no generar señal este tick
            return None, False

    # ── Nueva señal ACCUMULATION → registrar como pendiente ───────────────────
    if signal == "ACCUMULATION":
        G_star = float(metrics.get("ode_G_long", 0.0))
        _señales_pendientes[symbol] = {
            "tick_deteccion":   tick_actual,
            "tick_entrada":     tick_actual + _GAP_VELAS_DIFERIDA,
            "score_deteccion":  score,
            "signal_deteccion": signal,
            "G_star_deteccion": G_star,
            "precio_deteccion": precio_actual,
        }
        log.debug(
            "[DIFERIDA] %s registrada: tick %d → entrada tick %d",
            symbol, tick_actual, tick_actual + _GAP_VELAS_DIFERIDA,
        )
        return None, False   # esperar el gap

    # ── Señales normales (no ACCUMULATION, sin pendiente) pasan sin cambio ────
    return signal, False


def analyze_symbol(
    exchange,
    symbol:        str,
    vol_24h:       float,
    var_24h:       float = 0.0,
    window:        int   = 20,
    reversal_mode: bool  = False,
) -> dict | None:
    """
    Descarga datos y calcula score para un simbolo.
    Penalizaciones en orden:
      1. Exclusion si var_1h < VAR1H_EXCLUDE_THRESHOLD          (FIX 2)
      2. FIX PREDICTIVO 1: Exclusion si var_24h > 12%  [omitida si reversal_mode]
      3. NO_ACCUM_PENALTY si HIGH PUMP y A%=0                   (FIX 7)
      4. Penalizacion si var_1h en [-3, -1.5)                   (FIX 2)
      5. FIX PREDICTIVO 1: Penalizacion si var_24h en [5, 12)
      6. FIX PREDICTIVO 2: Bonus/penalizacion por B/S ratio OB
      7. FIX PREDICTIVO 3: Penalizacion si hay muro de venta
      8. LATE ENTRY si var_1h > VAR1H_ALREADY_PUMPING           (FIX 3)
      9. FIX PREDICTIVO 5: Señal EXHAUSTED si pump agotado

    reversal_mode=True: omite la exclusion por var_24h > VAR24H_EXCLUDE_THRESHOLD
    para que tokens con pump fuerte lleguen al detector de reversiones.
    # FIX REVERSAL SCAN: separar flujo LONG del flujo REVERSAL.

    Retorna dict o None si datos insuficientes / excluido.
    """
    # FIX PREDICTIVO 1: Exclusion temprana por pump ya ocurrido (sin request)
    # FIX REVERSAL SCAN: omitir en reversal_mode — estos tokens son los candidatos
    if not reversal_mode and var_24h > VAR24H_EXCLUDE_THRESHOLD:
        return None

    df = _fetch_ohlcv(exchange, symbol, limit=200)
    if df is None:
        return None

    # LIMPIEZA v1a — fut_metrics adelantado para eliminar _fetch_oi().
    # _fetch_oi hacía 200 requests API duplicados por ciclo de scan; el OI ya
    # está disponible en get_futures_metrics() que se ejecuta de todos modos.
    fut_metrics = get_futures_metrics(symbol)
    oi          = fut_metrics.get("oi", 0.0)
    metrics     = _compute_metrics(df, oi, vol_24h, window=window)
    # FIX norm universal — 2026-04-05: scanner live usa singleton global
    try:
        from scanner.normalizer import get_normalizador_global as _get_norm
        metrics.update(_compute_ode_metrics(
            metrics,
            symbol       = symbol,
            normalizador = _get_norm(),
        ))
    except Exception:
        metrics.update(_compute_ode_metrics(metrics))  # fallback RAW
    metrics.update(_compute_ews_metrics(metrics))  # FIX EWS — 2026-04-03: señales precursoras de bifurcación
    var_1h  = metrics["var_1h"]

    # FIX 2: Exclusion temprana por caida pronunciada en 1h
    if var_1h < VAR1H_EXCLUDE_THRESHOLD:
        return None

    current_price = float(metrics["price_arr"][-1])

    # FIX PREDICTIVO 2/3: Obtener ratio B/S y detectar muros en una sola llamada
    # NUEVA FUNC 2: ahora también retorna wall_price para calcular niveles
    _ob_buy_ratio, has_wall, wall_size, wall_price = _fetch_orderbook_data(
        exchange, symbol, current_price
    )

    # C1: Reemplazar orderbook buy_ratio por taker volume real (Mejora C1)
    # El taker ratio mide ejecuciones reales, no intenciones del OB.
    # Fallback automático a 0.50 (neutro) si el endpoint no responde.
    try:
        from scanner.bs_taker import get_bs_ratio_combinado as _get_bs_taker
        buy_ratio = _get_bs_taker(symbol)
        log.debug("[BS_TAKER] %s → taker_ratio=%.3f (ob_ratio=%.3f)", symbol, buy_ratio, _ob_buy_ratio)
    except Exception as _bse:
        log.debug("[BS_TAKER] %s fallback ob: %s", symbol, _bse)
        buy_ratio = _ob_buy_ratio

    # v5.4: Métricas de futuros — fut_metrics cargado arriba (LIMPIEZA v1a)
    funding_rate   = fut_metrics["funding_rate"]
    oi_change_pct  = fut_metrics["oi_change_pct"]

    score, components = compute_scanner_score(
        dZdt_last = metrics["dZdt_last"],
        dZdt_mean = metrics["dZdt_mean"],
        dZdt_std  = metrics["dZdt_std"],
        atr_last  = metrics["atr_last"],
        atr_mean  = metrics["atr_mean"],
        mom_last  = metrics["mom"],
        vol_last  = metrics["vol_last"],
        vol_mean  = metrics["vol_mean"],
        ma_score  = metrics["ma_score"],
        symbol    = symbol,
        atr_arr   = metrics.get("atr_arr"),   # I1: duración de compresión
    )

    # ── LIMPIEZA v2 — Sistema de deméritos aditivos ──────────────────────────
    # ANTES: 7 multiplicadores en cadena (×0.60×0.75×0.80...) + PISO I2
    #   → T-2 score=42 + var_1h=-1.6% → 42×0.60=25.2 → NORMAL → rechazado
    #   → T=0 score=68 + PISO activa → min=40.8 → ACCUMULATION → entra tarde
    # AHORA: resta de puntos fijos — sin composición exponencial, sin PISO.
    demeritos    = 0
    demerit_log  = []

    # [−8] Caída moderada en 1h: señal de debilidad activa
    if var_1h < VAR1H_PENALTY_THRESHOLD:                                # < −1.5%
        demeritos += 8
        demerit_log.append(f"var1h({var_1h:.1f}%,−8)")

    # [−6] Pump tardío: movimiento de 24h ya ejecutado, momentum residual
    var24h_penalized = False
    if var_24h > VAR24H_LATE_THRESHOLD:                                 # > 5%
        demeritos += 6
        demerit_log.append(f"var24h_tarde({var_24h:.1f}%,−6)")
        var24h_penalized = True

    # [−5] HIGH PUMP sin compresión ATR previa (sin acumulación detectada)
    no_accum_penalized = False
    if score >= _score_high_pump and components["atr_comp"] < 1.0:
        demeritos += 5
        demerit_log.append("sin_acum(−5)")
        no_accum_penalized = True

    # [+3 / −4] Presión compradora (bonus aditivo, no multiplicativo)
    if buy_ratio >= BS_BONUS_THRESHOLD:                                 # > 55%
        demeritos -= 3
        demerit_log.append(f"bs_bonus({buy_ratio:.2f},+3)")
    elif buy_ratio <= BS_PENALTY_THRESHOLD:                             # < 45%
        demeritos += 4
        demerit_log.append(f"bs_bajo({buy_ratio:.2f},−4)")

    # [−5] Muro de venta en el +2% — bloquea continuación del movimiento
    if has_wall:
        demeritos += 5
        demerit_log.append("muro(−5)")

    # [−4] Momentum alto sin compresión ATR: señal falsa de aceleración
    high_mom_no_atr = False
    if (components["momentum"] > HIGH_MOM_NO_ATR_M_THRESHOLD and
            components["atr_comp"] < HIGH_MOM_NO_ATR_A_THRESHOLD):
        demeritos += 4
        demerit_log.append("high_mom_no_atr(−4)")
        high_mom_no_atr = True

    # Aplicar deméritos — rango [0, 100] con cap explícito (cubre el caso del bs_bonus)
    score = float(min(100.0, max(0.0, score - demeritos)))

    # Señal desde score con deméritos aplicados
    signal = score_to_signal(score)

    # Degradar HIGH PUMP sin base sólida (momentum o energía insuficiente)
    if signal == "HIGH PROB PUMP":
        m_pct = components["momentum"]
        a_pct = components["atr_comp"]
        e_pct = components["energy"]
        if (m_pct < MIN_MOMENTUM_FOR_HIGH_PUMP or
                (a_pct < MIN_ATR_OR_ENERGY_FOR_HIGH and e_pct < MIN_ATR_OR_ENERGY_FOR_HIGH)):
            signal = "MOMENTUM BUILD"

    # Degradar HIGH PUMP si var24h muy negativa (caída diaria activa = no pump válido)
    if signal == "HIGH PROB PUMP" and var_24h < -8.0:
        signal = "MOMENTUM BUILD"

    # [−10] LATE ENTRY: token ya en movimiento — aplica DESPUÉS de los deméritos base
    # Se mantiene como ajuste independiente para preservar la señal visual "LATE ENTRY ⚡"
    late_entry = var_1h > VAR1H_ALREADY_PUMPING
    if late_entry:
        score = float(max(0.0, score - 10))
        signal = "LATE ENTRY ⚡"
    # ─────────────────────────────────────────────────────────────────────────

    # FIX PREDICTIVO 5: Señal EXHAUSTED — pump ocurrido + presion vendedora
    # Score suficiente para sonar alcista pero el movimiento ya se agoto.
    # Se evalua DESPUES de todos los penalizadores para que el score
    # ya refleje las penalizaciones antes de comparar con EXHAUSTED_SCORE_MIN.
    if (not late_entry and
            var_24h  >= EXHAUSTED_VAR24H_MIN and
            buy_ratio <= EXHAUSTED_BS_MAX     and
            score     >= EXHAUSTED_SCORE_MIN):
        signal = "EXHAUSTED ❌"

    # v5.4: SHORT SQUEEZE — señal exclusiva de futuros
    # Prioridad alta: sobreescribe señales bajistas, no las alcistas
    if is_short_squeeze(buy_ratio, oi_change_pct, metrics["mom_dir"], var_1h):
        if signal not in ("HIGH PROB PUMP", "LATE ENTRY ⚡"):
            signal = "SHORT SQUEEZE 🔵"

    signal_notes = []
    if has_wall:
        signal_notes.append("WALL⛔")

    # ENHANCED: Jens Score — confirmación multi-indicador
    if _ENHANCED_AVAILABLE:
        _jens_result = calculate_jens_score(df, metrics["atr_last"])
        jens_score   = _jens_result["score"]
    else:
        jens_score = 0.0

    # JENKINS v5.4: Fuerza parabólica — usa df ya descargado (0 requests extra)
    jenkins     = None
    jenkins_sym = "→"
    if _JENKINS_AVAILABLE:
        try:
            jenkins = calculate_jenkins_metrics(df, symbol)
            if jenkins:
                if jenkins.fuerza_v >= JENKINS_FUERZA_FUERTE:
                    jenkins_sym = "🚀"
                elif jenkins.fuerza_v >= JENKINS_FUERZA_MIN:
                    jenkins_sym = "⚡"
                # Upgrade de señal si Jenkins confirma parabólica fuerte
                if jenkins.is_parabolic and jenkins.fuerza_v >= JENKINS_FUERZA_FUERTE:
                    if signal in ("HIGH PROB PUMP", "MOMENTUM BUILD"):
                        signal = signal + " 🚀"
                    elif signal == "ACCUMULATION":
                        signal = "PARABÓLICA INMINENTE 🚀"
        except Exception:
            pass

    # PTC NEW — actualizar cache de precios/señales para BasketManager
    try:
        update_price_cache(symbol, current_price)
        update_signal_cache(symbol, signal)
        update_score_cache(symbol, score)
        update_atr_cache(symbol, metrics["atr_last"])
    except Exception:
        pass  # nunca crashear el scan por el cache

    # ── Sprint 2: Score pre-pump (señales 5-15 min ANTES del movimiento) ─────
    pre_pump_score = 0.0
    pre_pump_label = "NORMAL"
    try:
        from crypto_pd_detector.analysis.pre_pump_predictor import PrePumpPredictor
        _pp = PrePumpPredictor.analyze_rest_only(
            symbol          = symbol,
            oi_change_pct   = oi_change_pct,
            funding_rate    = funding_rate,
            buy_ratio       = buy_ratio,
            vol_spike_ratio = metrics["vol_last"] / max(metrics["vol_mean"], 1e-9),
            price_change_1h = var_1h,
        )
        pre_pump_score = _pp.score
        pre_pump_label = _pp.label
        # Upgrade de señal si el predictor detecta acumulación silenciosa
        # y la señal actual no es ya una alerta fuerte
        if _pp.label == "PRE-PUMP" and signal in ("ACCUMULATION", "NORMAL", "MOMENTUM BUILD"):
            signal = "PRE-PUMP DETECTADO 🔮"
    except Exception:
        pass  # el predictor es opcional — nunca romper el scan

    return {
        "symbol":             symbol,
        "price":              current_price,
        "score":              score,
        "signal":             signal,
        "signal_notes":       signal_notes,       # FIX PREDICTIVO 3: WALL⛔
        "components":         components,
        "no_accum_penalized": no_accum_penalized,
        "high_mom_no_atr":    high_mom_no_atr,
        "var24h_penalized":   var24h_penalized,   # FIX PREDICTIVO 1: flag
        "buy_ratio":          buy_ratio,           # FIX PREDICTIVO 2: para columna L/S%
        "funding_rate":       funding_rate,        # v5.4: tasa de financiamiento (%)
        "oi_change_pct":      oi_change_pct,       # v5.4: cambio OI 1h (%)
        "has_wall":           has_wall,            # FIX PREDICTIVO 3: flag
        "wall_size":          wall_size,           # NUEVA FUNC 2: volumen del muro
        "wall_price":         wall_price,          # NUEVA FUNC 2: precio del muro
        "mom_dir":            metrics["mom_dir"],          # NUEVA FUNC 1
        "mom_dir_sym":        metrics["mom_dir_sym"],      # NUEVA FUNC 1
        "acceleration":       metrics["acceleration"],     # NUEVA FUNC 1 / 2
        "vol_decaying":       metrics["vol_decaying"],     # NUEVA FUNC 2
        "vol_decay_ratio":    metrics["vol_decay_ratio"],  # FIX BUG 1
        "pump_start_price":   metrics["pump_start_price"], # NUEVA FUNC 2
        "oi":                 metrics["oi"],
        "Z_last":             metrics["Z_last"],
        "dZdt_last":          metrics["dZdt_last"],
        "atr_last":           metrics["atr_last"],
        "atr_mean":           metrics["atr_mean"],
        "mom":                metrics["mom"],
        "vol_last":           metrics["vol_last"],
        "vol_mean":           metrics["vol_mean"],
        "vol_24h":            vol_24h,
        "var_1h":             var_1h,
        "var_24h":            var_24h,             # FIX PREDICTIVO 1: para columna
        "price_arr":          metrics["price_arr"],
        "Z_series":           metrics["Z_series"],
        "dZdt_smooth":        metrics["dZdt_smooth"],
        "curv":               metrics.get("curv",        0.0),    # ENHANCED
        "parab_label":        metrics.get("parab_label", "NEUTRAL"),  # ENHANCED
        "jens_score":         jens_score,                              # ENHANCED
        # JENKINS v5.4
        "jenkins":            jenkins,
        "jenkins_score":      round(jenkins.score_jenkins, 6) if jenkins else 0.0,
        "fuerza_v":           round(jenkins.fuerza_v, 2)      if jenkins else 0.0,
        "poc_4h":             round(jenkins.poc_4h, 8)         if jenkins else 0.0,
        "lev_sug":            jenkins.lev_sug                  if jenkins else 3,
        "jenkins_sym":        jenkins_sym,
        # Sprint 2: pre-pump prediction
        "pre_pump_score":     pre_pump_score,
        "pre_pump_label":     pre_pump_label,
        # FIX ODE — 2026-04-03: G* energía interna pre-pump
        "ode_G_long":         metrics.get("ode_G_long",       0.0),
        "ode_G_short":        metrics.get("ode_G_short",      0.0),
        "ode_sizing_long":    metrics.get("ode_sizing_long",  1.0),
        "ode_sizing_short":   metrics.get("ode_sizing_short", 1.0),
        "ode_C0":             metrics.get("ode_C0",           0.0),
        "ode_sigma":          metrics.get("ode_sigma",        1.0),
        "ode_R0":             metrics.get("ode_R0",           0.5),
        # FIX EWS — 2026-04-03: Early Warning Signals de bifurcación
        "ews_AR1":            metrics.get("ews_AR1",      0.0),
        "ews_VarRatio":       metrics.get("ews_VarRatio", 1.0),
        "ews_Skewness":       metrics.get("ews_Skewness", 0.0),
        "ews_Phi":            metrics.get("ews_Phi",      0.0),
        "ews_dPhi_dt":        metrics.get("ews_dPhi_dt",  0.0),
        "ews_signal":         metrics.get("ews_signal",   "NEUTRAL"),
    }

# ----------------------------------------------------------------
#  FIX REVERSAL SCAN — SCAN DEDICADO PARA CANDIDATOS A REVERSION
# ----------------------------------------------------------------

def _run_reversal_scan(
    exchange,
    reversal_list: list[tuple[str, float, float]],
) -> list[dict]:
    """
    # FIX REVERSAL SCAN: Escanea en paralelo tokens con var24h alta para el
    detector de reversiones, sin generar señales LONG.

    Reutiliza analyze_symbol(reversal_mode=True) para:
    - Saltar la exclusion por var_24h > VAR24H_EXCLUDE_THRESHOLD
    - Calcular todas las métricas necesarias (acceleration, vol_decaying,
      buy_ratio, has_wall, etc.) que _print_reversal_box usa

    Los tokens del flujo LONG que también sean candidatos a reversión
    (var_24h >= REVERSAL_VAR24H_MIN) no se re-escanean — se usan desde
    el resultado principal para evitar requests duplicados.

    Retorna lista de dicts con todos los campos del resultado de analyze_symbol.
    Solo tokens con var_24h > VAR24H_EXCLUDE_THRESHOLD (los que el scan LONG
    habría rechazado) necesitan ser escaneados aquí.
    """
    if not reversal_list:
        return []

    # Solo escanear tokens que el scan LONG habría excluido
    # (los que pasaron el filtro ya están en results del scan principal)
    to_scan = [
        (sym, vol, v24)
        for sym, vol, v24 in reversal_list
        if v24 > VAR24H_EXCLUDE_THRESHOLD
    ]
    if not to_scan:
        return []

    reversal_results: list[dict] = []

    with ThreadPoolExecutor(max_workers=REVERSAL_SCAN_WORKERS) as executor:
        futures = {
            executor.submit(
                analyze_symbol, exchange, sym, vol, v24, 20, True  # reversal_mode=True
            ): sym
            for sym, vol, v24 in to_scan
        }
        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception as exc:
                log.debug("Reversal scan error en %s: %s", futures[future], exc)
                result = None
            if result is not None:
                reversal_results.append(result)

    return reversal_results


# ----------------------------------------------------------------
#  SCANNER PRINCIPAL
# ----------------------------------------------------------------

def run_scanner(
    exchange,
    top_n:        int   = TOP_N_SYMBOLS,
    min_vol_usdt: float = MIN_VOLUME_USDT,
    show_top:     int   = 20,
    plot:         bool  = False,
) -> list[dict]:
    """
    Ejecuta el scanner completo.
    FIX 1: Filtra pares inactivos con exchangeInfo al inicio.
    FIX 5: Scan paralelo con ThreadPoolExecutor (MAX_WORKERS hilos).
    """
    global _score_high_pump, _score_momentum, _current_market_phase

    sep  = "=" * 62
    sep2 = "-" * 62

    print(f"\n{sep}")
    print(f"  ALTCOIN MOMENTUM SCANNER  v5.2  (scoring predictivo)")
    print(f"  Top {top_n} altcoins -- min vol $"
          f"{min_vol_usdt/1_000_000:.0f}M -- timeframe 15m")
    print(sep)

    _scan_start = _time.perf_counter()
    scan_ts     = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")

    # MEJORA 3: Detectar fase de mercado y ajustar umbrales dinámicamente
    print("  Detectando fase de mercado (BTC MA200)...", end="", flush=True)
    _market_phase = get_market_phase(exchange)
    _current_market_phase = _market_phase  # FIX1: actualizar global para risk_engine Gate 7
    if _market_phase == "BULL":
        _score_high_pump = SCORE_HIGH_PUMP_BULL
        _score_momentum  = SCORE_MOMENTUM_BULL
        _phase_tag = f"[BULL 🐂]  HIGH={_score_high_pump}  MOM={_score_momentum}"
    else:
        _score_high_pump = SCORE_HIGH_PUMP_BEAR
        _score_momentum  = SCORE_MOMENTUM_BEAR
        _phase_tag = f"[BEAR/LATERAL 🐻]  HIGH={_score_high_pump}  MOM={_score_momentum}"
    print(f" {_phase_tag}")

    # FIX 1: Obtener pares activos UNA SOLA VEZ (cache para todo el scan)
    # Evita llamar exchangeInfo 152 veces — solo 1 llamada al inicio.
    print("  Verificando pares activos en Binance...", end="", flush=True)
    active_syms = get_active_symbols()
    if active_syms:
        print(f" OK — {len(active_syms)} pares USDT activos")
    else:
        print(" WARN — filtro de activos omitido")

    # 1. Obtener pares filtrados
    # FIX REVERSAL SCAN: get_usdt_symbols ahora retorna (long_list, reversal_list)
    sym_vol_list, reversal_ticker_list = get_usdt_symbols(
        exchange, min_vol_usdt, top_n, active_syms
    )
    if not sym_vol_list:
        print("  No se encontraron simbolos validos.")
        return []

    total = len(sym_vol_list)

    # FIX 5: Scan PARALELO con ThreadPoolExecutor
    # Antes: 152 simbolos × ~0.8s = ~123s (secuencial con sleep 0.05s)
    # Ahora: 152 simbolos / 6 workers × ~0.8s = ~20s (paralelo)
    # Los futures se procesan con as_completed → progreso en tiempo real.
    print(f"\n  [3/3] Escaneando {total} simbolos"
          f" ({MAX_WORKERS} hilos paralelos)...")
    print(sep2)

    results: list[dict] = []
    done_count = 0

    def _tick(sym: str) -> None:
        """Actualiza la barra de progreso. Llamado desde el hilo principal."""
        nonlocal done_count
        done_count += 1
        pct    = done_count / total * 100
        filled = int(pct / 100 * 22)
        bar    = "[" + "#" * filled + "." * (22 - filled) + "]"
        print(
            f"\r  {bar} {pct:>5.1f}%  {done_count:>3}/{total}  {sym:<16}",
            end="", flush=True,
        )

    # FIX REVERSAL SCAN: Lanzar el scan de reversiones en background mientras
    # corre el scan LONG → tiempo total no aumenta.
    # JENKINS: lanzar también en background (2 workers independientes)
    reversal_future_holder: list = []
    reversal_executor  = ThreadPoolExecutor(max_workers=2)
    reversal_bg_future = reversal_executor.submit(
        _run_reversal_scan, exchange, reversal_ticker_list
    )
    jenkins_bg_future  = reversal_executor.submit(
        _run_jenkins_scan, exchange, 20
    ) if _JENKINS_AVAILABLE else None

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # FIX PREDICTIVO 1: pasar var_24h al analisis (ya disponible del ticker)
        futures = {
            executor.submit(analyze_symbol, exchange, sym, vol, v24): sym
            for sym, vol, v24 in sym_vol_list
        }
        # as_completed itera en orden de finalizacion real (no insertion order)
        # Todos los _tick() se llaman desde el hilo principal → sin locks necesarios
        for future in as_completed(futures):
            sym = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                log.debug("Error escaneando %s: %s", sym, exc)
                result = None
            if result is not None:
                # FIX entrada_diferida — 2026-04-03: gestionar señales pendientes
                # Se ejecuta en el hilo principal (post-future) → sin race conditions.
                # tick_actual = len(results) es una aproximación ordinal por ciclo de scan.
                _sym_store = result.get("symbol", sym).replace("/USDT", "").replace("USDT", "") + "USDT"
                _tick_now  = len(results)
                _sig_final, _es_dif = _gestionar_entrada_diferida(
                    symbol      = _sym_store,
                    tick_actual = _tick_now,
                    score       = result.get("score",  0.0),
                    signal      = result.get("signal", ""),
                    metrics     = result,
                )
                if _sig_final is None:
                    # Señal en espera del gap — no añadir al ranking este ciclo
                    _tick(sym)
                    continue
                result["signal"]      = _sig_final
                result["es_diferida"] = _es_dif
                results.append(result)
            _tick(sym)

    # Recoger resultados del scan de reversiones y Jenkins
    try:
        reversal_extra = reversal_bg_future.result(timeout=60)
    except Exception as exc:
        log.warning("Reversal scan background error: %s", exc)
        reversal_extra = []

    jenkins_results: list = []
    if jenkins_bg_future is not None:
        try:
            jenkins_results = jenkins_bg_future.result(timeout=60)
        except Exception as exc:
            log.warning("Jenkins scan background error: %s", exc)
    reversal_executor.shutdown(wait=False)

    elapsed = _time.perf_counter() - _scan_start
    print(f"\r  {'[' + '#'*22 + ']':26} 100.0%  {total}/{total}"
          f"  Scan completo  ({elapsed:.1f}s)     ")
    if reversal_extra:
        print(f"  Reversal scan  : {len(reversal_extra)} nuevos candidatos"
              f"  (var24h > {VAR24H_EXCLUDE_THRESHOLD:.0f}%)")
    if jenkins_results:
        n_fuertes = sum(1 for r in jenkins_results if r.fuerza_v >= JENKINS_FUERZA_FUERTE)
        print(f"  Jenkins scan   : {len(jenkins_results)} senales"
              f"  ({n_fuertes} fuerte)")

    # Ordenar por score DESC
    results.sort(key=lambda x: x["score"], reverse=True)

    # PROBLEMA 8: Cargar racha de apariciones del historial previo
    streaks = load_streaks_from_history() if SHOW_STREAK else {}

    # Imprimir ranking
    _print_ranking(results, show_top=show_top, streaks=streaks)

    # NUEVA FUNC 2 + FIX REVERSAL SCAN: Cuadro de reversiones con candidatos extra
    if SHOW_REVERSAL_BOX:
        _print_reversal_box(results, reversal_extra=reversal_extra)

    # EXTREME MOVES: sección informativa — datos ya calculados + MomDir ligero
    if SHOW_EXTREME_MOVES:
        extreme_moves = collect_extreme_moves(reversal_extra, results)
        fetch_mom_dir_for_extremes(exchange, extreme_moves)  # FIX 1: rellena '?'
        _print_extreme_moves_panel(extreme_moves)

    # MEJORA 4: Watchlist
    if SHOW_WATCHLIST:
        _print_watchlist(results)

    # MEJORA 5 / PROBLEMA 8: Resumen de sesion
    if SHOW_SESSION_SUMMARY:
        _print_session_summary(
            results,
            n_scanned=total,
            elapsed_sec=elapsed,
            n_reversal_scanned=len(reversal_ticker_list),
        )

    # PROBLEMA 8: Guardar scan en historial CSV (DESPUES de imprimir)
    save_scan_to_history(results, scan_ts)

    # Visualizacion
    if plot and results:
        _plot_scanner(results[:show_top], top_z=10)

    # FIX REVERSAL LIVE: retornar tambien reversal_extra para el live mode
    # JENKINS: retornar jenkins_results para inicializar panel desde primer scan
    return results, reversal_extra, jenkins_results


# ----------------------------------------------------------------
#  JENKINS SCAN — escaneo autónomo de fuerza parabólica
# ----------------------------------------------------------------

def _run_jenkins_scan(exchange, top_n: int = 20) -> list:
    """
    Replica el escaneo Jenkins V25: top 180 pares por volumen,
    calcula fuerza volumétrica en paralelo.
    Corre como Future en background — no bloquea el scan principal.
    Retorna top_n JenkinsResult por score_jenkins descendente.
    """
    if not _JENKINS_AVAILABLE:
        return []
    try:
        tickers = exchange.fetch_tickers()
        pares   = sorted(
            [s for s in tickers if ":USDT" in s or s.endswith("/USDT")],
            key=lambda x: float(tickers[x].get("quoteVolume") or 0),
            reverse=True,
        )[:180]

        def _fetch_one(sym):
            try:
                ohlcv = exchange.fetch_ohlcv(sym, timeframe="15m", limit=40)
                if not ohlcv or len(ohlcv) < 8:
                    return None
                df = pd.DataFrame(
                    ohlcv, columns=["ts","open","high","low","close","volume"]
                )
                for col in ["open","high","low","close","volume"]:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
                df = df.dropna()
                if len(df) < 8:
                    return None
                r = calculate_jenkins_metrics(df, sym)
                return r if (r and r.fuerza_v >= JENKINS_FUERZA_MIN) else None
            except Exception:
                return None

        results = []
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures_j = {pool.submit(_fetch_one, s): s for s in pares}
            for fut in as_completed(futures_j):
                r = fut.result()
                if r is not None:
                    results.append(r)

        results.sort(key=lambda x: x.score_jenkins, reverse=True)
        return results[:top_n]
    except Exception:
        return []


# ----------------------------------------------------------------
#  HELPERS DE FORMATO
# ----------------------------------------------------------------

def _fmt_var1h(var_1h: float) -> str:
    """Formatea Var1h% con color ANSI. Pre-padea para mantener alineamiento."""
    num   = f"{var_1h:+.1f}%"
    pad   = f"{num:>7}"
    color = _ANSI_GREEN if var_1h >= 0 else _ANSI_RED
    return f"{color}{pad}{_ANSI_RESET}"


def _fmt_var24h(var_24h: float) -> str:
    """FIX PREDICTIVO 1: Formatea Var24h% con color ANSI."""
    num   = f"{var_24h:+.1f}%"
    pad   = f"{num:>7}"
    if var_24h >= VAR24H_EXCLUDE_THRESHOLD:
        color = _ANSI_RED
    elif var_24h >= VAR24H_LATE_THRESHOLD:
        color = _ANSI_YELLOW
    else:
        color = _ANSI_GREEN if var_24h >= 0 else _ANSI_RED
    return f"{color}{pad}{_ANSI_RESET}"


def _fmt_bs(buy_ratio: float) -> str:
    """FIX PREDICTIVO 2: Formatea Buy% con color ANSI."""
    pct   = buy_ratio * 100.0
    num   = f"{pct:.0f}%"
    pad   = f"{num:>4}"
    color = _ANSI_GREEN if buy_ratio >= BS_BONUS_THRESHOLD else (
            _ANSI_RED   if buy_ratio <= BS_PENALTY_THRESHOLD else _ANSI_RESET)
    return f"{color}{pad}{_ANSI_RESET}"


def _has_no_accum(r: dict) -> bool:
    """
    FIX 7: True si el activo tuvo penalizacion por HIGH PUMP sin acumulacion.
    Usa el flag almacenado en el dict (no re-evalua condicion) para que el ⚠
    se muestre incluso si el score penalizado ya no clasifica como HIGH PUMP.
    """
    return r.get("no_accum_penalized", False)


# ----------------------------------------------------------------
#  RANKING IMPRESO
# ----------------------------------------------------------------

def _print_ranking(
    results:  list[dict],
    show_top: int          = 20,
    streaks:  dict         = None,
) -> None:
    """
    Imprime el ranking top N.
    MEJORA 1:           Columna Var1h% con colores ANSI.
    FIX PREDICTIVO 1:   Columna Var24h% con color segun umbral.
    FIX PREDICTIVO 2:   Columna L/S% (buy ratio del orderbook).
    FIX PREDICTIVO 3:   Nota WALL⛔ junto a la señal.
    FIX PREDICTIVO 5:   Señal EXHAUSTED ❌ en rojo.
    FIX 3:              Muestra LATE ENTRY ⚡ en verde.
    FIX 7:              Muestra ⚠ para HIGH PUMP sin acumulacion.
    PROBLEMA 8:         Columna de racha (Stk) si hay historial.
    NUEVA FUNC 1:       Columna MomDir con simbolo visual y color ANSI.
    """
    if streaks is None:
        streaks = {}

    has_streaks = bool(streaks)

    # Ancho del separador segun columnas activas
    base_w = 84
    extra  = (9 if SHOW_VAR_1H  else 0)
    extra += (9 if SHOW_VAR_24H else 0)
    extra += 6    # columna L/S%
    extra += 7    # NUEVA FUNC 1: columna MomDir (2 chars + espacios)
    extra += 13   # ENHANCED: columnas Jens% (6) + Curv (7)
    extra += (5 if has_streaks else 0)
    sep    = "=" * (base_w + extra)
    sep2   = "-" * (base_w + extra)

    print(f"\n{sep}")
    print(f"  ALTCOIN MOMENTUM SCANNER -- RANKING  (v5.3)")
    print(sep)

    # Cabecera
    var1h_hdr  = f"  {'Var1h%':>7}"  if SHOW_VAR_1H  else ""
    var24h_hdr = f"  {'Var24h%':>7}" if SHOW_VAR_24H else ""
    stk_hdr    = f"  {'Stk':>3}"     if has_streaks   else ""
    print(
        f"  {'#':>4}  {'Symbol':<14}  {'Precio':>12}"
        f"{var1h_hdr}{var24h_hdr}  {'L/S%':>4}{stk_hdr}"
        f"  {'Score':>6}  {'Senial':<26}  {'MomDir':>6}"
        f"  {'E%':>5} {'M%':>5} {'A%':>5} {'V%':>5} {'MA%':>5}"
        f" {'Jens':>5} {'Curv':>6}"
    )
    print(sep2)

    for i, r in enumerate(results[:show_top], 1):
        c = r["components"]

        # Columna Var1h%
        var1h_col  = f"  {_fmt_var1h(r.get('var_1h', 0.0))}"  if SHOW_VAR_1H  else ""
        # FIX PREDICTIVO 1: Columna Var24h%
        var24h_col = f"  {_fmt_var24h(r.get('var_24h', 0.0))}" if SHOW_VAR_24H else ""
        # FIX PREDICTIVO 2: Columna L/S%
        bs_col = f"  {_fmt_bs(r.get('buy_ratio', 0.5))}"

        # Columna Streak
        stk = streaks.get(r["symbol"], 0)
        stk_col = (f"  {_ANSI_YELLOW}{stk:>3}{_ANSI_RESET}" if stk >= 2
                   else f"  {'  -':>3}") if has_streaks else ""

        # NUEVA FUNC 1: Columna MomDir con color ANSI
        mom_dir     = r.get("mom_dir",     "NEUTRAL")
        mom_dir_sym = r.get("mom_dir_sym", "→")
        mom_color   = _MOM_DIR_COLORS.get(mom_dir, "\033[0m")
        mom_col     = f"  {mom_color}{mom_dir_sym:>2}{_ANSI_RESET}"

        # Senal con flags — orden de prioridad visual:
        # EXHAUSTED > LATE ENTRY > HIGH PUMP sin acum > resto
        raw_signal = r["signal"]
        notes_str  = (" " + " ".join(r.get("signal_notes", []))) if r.get("signal_notes") else ""

        if "EXHAUSTED" in raw_signal:
            display_sig = f"{_ANSI_RED}{raw_signal}{notes_str}{_ANSI_RESET}"
            vis_len = len(raw_signal) + len(notes_str)
        elif _has_no_accum(r):
            display_sig = f"{_ANSI_YELLOW}{raw_signal} ⚠{notes_str}{_ANSI_RESET}"
            vis_len = len(raw_signal) + 2 + len(notes_str)
        elif "LATE ENTRY" in raw_signal:
            display_sig = f"{_ANSI_GREEN}{raw_signal}{notes_str}{_ANSI_RESET}"
            vis_len = len(raw_signal) + len(notes_str)
        elif r.get("signal_notes"):
            display_sig = f"{_ANSI_YELLOW}{raw_signal}{notes_str}{_ANSI_RESET}"
            vis_len = len(raw_signal) + len(notes_str)
        else:
            display_sig = raw_signal
            vis_len = len(raw_signal)

        sig_padding = " " * max(0, 26 - vis_len)

        flag = f" {_ANSI_YELLOW}***{_ANSI_RESET}" if r["score"] >= _score_high_pump else "    "

        print(
            f"  {i:>4}  {r['symbol']:<14}  {r['price']:>12.4f}"
            f"{var1h_col}{var24h_col}{bs_col}{stk_col}"
            f"  {r['score']:>6.1f}  {display_sig}{sig_padding}{mom_col}"
            f"  {c['energy']:>4.0f}% {c['momentum']:>4.0f}%"
            f" {c['atr_comp']:>4.0f}% {c['volume']:>4.0f}%"
            f" {c.get('ma_align', 0):>4.0f}%"
            f" {r.get('jens_score', 0.0):>4.0f}%"
            f" {r.get('curv', 0.0):>+6.2f}"
            f"  {flag}"
        )

    print(sep2)

    # Conteos desde TODOS los resultados
    n_hp         = sum(1 for r in results if r["score"] >= _score_high_pump and "LATE" not in r["signal"] and "EXHAUSTED" not in r["signal"])
    n_hp_noaccum = sum(1 for r in results if _has_no_accum(r))
    n_mb         = sum(1 for r in results if _score_momentum     <= r["score"] < _score_high_pump and "LATE" not in r["signal"] and "EXHAUSTED" not in r["signal"])
    n_ac         = sum(1 for r in results if SCORE_ACCUMULATION <= r["score"] < _score_momentum  and "LATE" not in r["signal"] and "EXHAUSTED" not in r["signal"])
    n_le         = sum(1 for r in results if "LATE ENTRY" in r.get("signal", ""))
    n_ex         = sum(1 for r in results if "EXHAUSTED"  in r.get("signal", ""))
    n_wall       = sum(1 for r in results if r.get("has_wall", False))

    hp_str = f"{n_hp:>3}"
    if n_hp_noaccum > 0:
        hp_str += f"  {_ANSI_YELLOW}({n_hp_noaccum} sin acum ⚠){_ANSI_RESET}"

    le_str = f"  |  {_ANSI_GREEN}LATE: {n_le:>2}{_ANSI_RESET}" if n_le > 0 else ""
    ex_str = f"  |  {_ANSI_RED}EXHAUSTED: {n_ex:>2}{_ANSI_RESET}" if n_ex > 0 else ""
    wl_str = f"  |  {_ANSI_YELLOW}WALLS: {n_wall:>2}{_ANSI_RESET}" if n_wall > 0 else ""

    print(
        f"  HIGH PROB PUMP: {hp_str}  |  "
        f"MOMENTUM BUILD: {n_mb:>3}  |  "
        f"ACCUMULATION: {n_ac:>3}"
        f"{le_str}{ex_str}{wl_str}"
    )
    print(sep)


# ----------------------------------------------------------------
#  WATCHLIST DE CANDIDATOS
# ----------------------------------------------------------------

def _print_watchlist(results: list[dict]) -> None:
    """
    Muestra activos en ACCUMULATION con A% >= WATCHLIST_ACCUM_MIN.
    Candidatos para el proximo scan.
    """
    if not SHOW_WATCHLIST:
        return

    candidatos = [
        r for r in results
        if r["signal"] == "ACCUMULATION"
        and r["components"]["atr_comp"] >= WATCHLIST_ACCUM_MIN
    ]
    if not candidatos:
        return

    candidatos.sort(key=lambda r: r["components"]["atr_comp"], reverse=True)
    sep = "═" * 56

    print(f"\n{sep}")
    print(f"  WATCHLIST — Proximos candidatos a pump  (A% >= {WATCHLIST_ACCUM_MIN}%)")
    print(sep)

    for r in candidatos:
        a   = r["components"]["atr_comp"]
        col = _ANSI_GREEN if a >= 90 else (_ANSI_YELLOW if a >= 75 else _ANSI_RESET)
        print(
            f"  {r['symbol']:<14}  "
            f"A%={col}{a:>3.0f}%{_ANSI_RESET}   "
            f"Score={r['score']:>5.1f}   "
            f"Precio: ${r['price']:.4f}"
        )

    print(sep)
    print(f"  Monitorear estos {len(candidatos)} pares en el proximo scan")
    print(sep)


# ----------------------------------------------------------------
#  RESUMEN DE SESION
# ----------------------------------------------------------------

def _print_session_summary(
    results:            list[dict],
    n_scanned:          int,
    elapsed_sec:        float,
    n_reversal_scanned: int = 0,
) -> None:
    """Resumen estadistico al final del output."""
    if not SHOW_SESSION_SUMMARY or not results:
        return

    now_utc   = datetime.datetime.utcnow()
    ts_str    = now_utc.strftime("%Y-%m-%d  %H:%M:%S")
    scores    = [r["score"] for r in results]
    score_avg = sum(scores) / len(scores)
    best      = max(results, key=lambda r: r["score"])
    worst     = min(results, key=lambda r: r["score"])

    n_hp = sum(1 for r in results if r["score"] >= _score_high_pump and "LATE" not in r["signal"] and "EXHAUSTED" not in r["signal"])
    n_mb = sum(1 for r in results if _score_momentum     <= r["score"] < _score_high_pump and "LATE" not in r["signal"] and "EXHAUSTED" not in r["signal"])
    n_ac = sum(1 for r in results if SCORE_ACCUMULATION <= r["score"] < _score_momentum  and "LATE" not in r["signal"] and "EXHAUSTED" not in r["signal"])
    n_le = sum(1 for r in results if "LATE ENTRY"    in r.get("signal", ""))
    n_ex = sum(1 for r in results if "EXHAUSTED"     in r.get("signal", ""))
    n_sq = sum(1 for r in results if "SHORT SQUEEZE" in r.get("signal", ""))

    # v5.4: Estadísticas de futuros
    funding_rates = [r.get("funding_rate", 0.0) for r in results if r.get("funding_rate") != 0.0]
    avg_funding   = sum(funding_rates) / len(funding_rates) if funding_rates else 0.0
    total_oi      = sum(r.get("oi", 0.0) for r in results)

    sep = "═" * 56
    print(f"\n{sep}")
    print(f"  RESUMEN DE SESION  (v5.4 FUTUROS + short squeeze)")
    print(sep)
    print(f"  Fecha/Hora      : {ts_str}  UTC")
    # FIX REVERSAL SCAN: mostrar ambos contadores
    print(f"  Scan LONG       : {n_scanned:>4} simbolos  (var24h <= {VAR24H_EXCLUDE_THRESHOLD:.0f}%)")
    if n_reversal_scanned > 0:
        print(f"  Scan REVERSAL   : {n_reversal_scanned:>4} simbolos  (var24h >= {REVERSAL_VAR24H_MIN:.0f}%)  [paralelo]")
    print(f"  Duracion scan   : {elapsed_sec:.1f} segundos")
    print(f"  Score promedio  : {score_avg:.1f}")
    print(
        f"  Score maximo    : "
        f"{_ANSI_GREEN}{best['score']:.1f}{_ANSI_RESET}"
        f"  ({best['symbol']})"
    )
    print(f"  Score minimo    : {worst['score']:.1f}  ({worst['symbol']})")
    le_part = f" + {n_le} LATE"      if n_le > 0 else ""
    ex_part = f" + {n_ex} EXHAUSTED" if n_ex > 0 else ""
    sq_part = f" + {n_sq} SQUEEZE"   if n_sq > 0 else ""
    print(
        f"  Senales activas : {n_hp + n_mb + n_ac + n_le + n_sq}"
        f"  ({n_hp} HIGH + {n_mb} MOMENTUM + {n_ac} ACCUM{le_part}{ex_part}{sq_part})"
    )
    print(f"  Funding prom    : {avg_funding:+.4f}%  |  OI total: {total_oi/1e6:.1f}M")
    print(sep)


# ----------------------------------------------------------------
#  PROBLEMA 8 — HISTORIAL CSV
# ----------------------------------------------------------------

def save_scan_to_history(results: list[dict], timestamp: str | None = None) -> None:
    """
    PROBLEMA 8: Guarda los resultados del scan actual en un CSV acumulativo.
    Permite rastrear rachas de aparicion por simbolo entre scans.

    Columnas: timestamp, symbol, price, var_1h, score, signal,
              e_pct, m_pct, a_pct, v_pct
    """
    if not results:
        return

    if timestamp is None:
        timestamp = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")

    file_exists = os.path.isfile(HISTORY_FILE)

    try:
        with open(HISTORY_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow([
                    "timestamp", "symbol", "price", "var_1h", "var_24h",
                    "buy_ratio", "score", "signal",
                    "e_pct", "m_pct", "a_pct", "v_pct", "ma_pct",
                ])
            for r in results:
                c = r["components"]
                writer.writerow([
                    timestamp,
                    r["symbol"],
                    round(r["price"], 6),
                    round(r.get("var_1h",    0.0), 2),
                    round(r.get("var_24h",   0.0), 2),
                    round(r.get("buy_ratio", 0.5), 3),
                    round(r["score"], 1),
                    r["signal"],
                    round(c["energy"],           0),
                    round(c["momentum"],         0),
                    round(c["atr_comp"],         0),
                    round(c["volume"],           0),
                    round(c.get("ma_align", 0),  0),
                ])
    except Exception as exc:
        log.warning("No se pudo guardar historial: %s", exc)


def load_streaks_from_history() -> dict[str, int]:
    """
    PROBLEMA 8: Carga el historial CSV y calcula la racha de apariciones
    consecutivas de cada simbolo con senal activa (score >= SCORE_ACCUMULATION).

    Algoritmo O(N) con indice en memoria:
      1. Leer CSV completo
      2. Indexar {symbol: {timestamp: score}}
      3. Para cada simbolo, contar timestamps consecutivos mas recientes
         con score activo

    Retorna {symbol: streak} solo para simbolos con streak >= 2.
    """
    if not os.path.isfile(HISTORY_FILE):
        return {}

    try:
        rows = []
        with open(HISTORY_FILE, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)
    except Exception as exc:
        log.warning("No se pudo leer historial: %s", exc)
        return {}

    if not rows:
        return {}

    # Indexar {symbol: {timestamp: score}} — O(N)
    index: dict[str, dict[str, float]] = {}
    for r in rows:
        sym = r.get("symbol", "")
        ts  = r.get("timestamp", "")
        try:
            sc = float(r.get("score", 0))
        except ValueError:
            sc = 0.0
        if sym:
            index.setdefault(sym, {})[ts] = sc

    # Timestamps unicos, mas recientes primero
    timestamps = sorted(
        set(r.get("timestamp", "") for r in rows),
        reverse=True,
    )

    # Calcular racha para cada simbolo — O(symbols × timestamps)
    streaks: dict[str, int] = {}
    for sym, ts_scores in index.items():
        streak = 0
        for ts in timestamps:
            sc = ts_scores.get(ts, None)
            if sc is None:
                break   # simbolo no apareció en este scan → racha se corta
            if sc >= SCORE_ACCUMULATION:
                streak += 1
            else:
                break   # señal inactiva → racha se corta

        if streak >= 2:   # solo mostrar si aparece al menos 2 veces
            streaks[sym] = streak

    return streaks


# ----------------------------------------------------------------
#  VISUALIZACION
# ----------------------------------------------------------------

def _plot_scanner(results: list[dict], top_z: int = 10) -> None:
    """
    Fig 1 — Barras apiladas de score por simbolo.
    Fig 2 — Scatter ATR vs Mom, ranking top10, Z(t), dZ/dt.
    """
    import matplotlib.pyplot   as plt
    import matplotlib.gridspec as gridspec

    # P5: Ordenar por score descendente para Fig 1
    sorted_results = sorted(results, key=lambda r: r["score"], reverse=True)

    n      = len(sorted_results)
    names  = [r["symbol"].split("/")[0] for r in sorted_results]
    scores = [r["score"] for r in sorted_results]

    e_part  = [r["components"]["energy"]              * WEIGHT_E  for r in sorted_results]
    m_part  = [r["components"]["momentum"]            * WEIGHT_M  for r in sorted_results]
    a_part  = [r["components"]["atr_comp"]            * WEIGHT_A  for r in sorted_results]
    v_part  = [r["components"]["volume"]              * WEIGHT_V  for r in sorted_results]
    ma_part = [r["components"].get("ma_align", 0.0)  * WEIGHT_MA for r in sorted_results]

    # Flags de advertencia de calidad (borde rojo en Fig 1)
    warn_flags = [
        r.get("no_accum_penalized", False) or
        r.get("high_mom_no_atr",    False) or
        r.get("var24h_penalized",   False) or
        r.get("has_wall",           False)
        for r in sorted_results
    ]
    # Flag especial EXHAUSTED (borde naranja)
    exhaust_flags = ["EXHAUSTED" in r.get("signal", "") for r in sorted_results]

    # ── Fig 1: Barras apiladas ────────────────────────────────────
    fig1, ax = plt.subplots(figsize=(max(14, n * 0.55), 6))
    fig1.suptitle("Altcoin Momentum Scanner -- Score por Simbolo  (v5.2 predictivo)",
                  fontsize=13, fontweight="bold")

    x = list(range(n))
    ax.bar(x, e_part,  label=f"Energy ({WEIGHT_E*100:.0f}%)",    color="#cc44ff", edgecolor="none")
    bot_e = e_part
    ax.bar(x, m_part,  label=f"Momentum ({WEIGHT_M*100:.0f}%)",  color="#44aaff", edgecolor="none", bottom=bot_e)
    bot_em = [e + m for e, m in zip(bot_e, m_part)]
    ax.bar(x, a_part,  label=f"ATR Comp ({WEIGHT_A*100:.0f}%)",  color="#ffcc44", edgecolor="none", bottom=bot_em)
    bot_ema = [b + a for b, a in zip(bot_em, a_part)]
    ax.bar(x, v_part,  label=f"Volume ({WEIGHT_V*100:.0f}%)",    color="#44ff88", edgecolor="none", bottom=bot_ema)
    bot_emav = [b + v for b, v in zip(bot_ema, v_part)]
    # FIX PREDICTIVO 4: Segmento MA en la barra
    ax.bar(x, ma_part, label=f"MA Align ({WEIGHT_MA*100:.0f}%)", color="#ff8844", edgecolor="none", bottom=bot_emav)

    # Borde rojo para barras con advertencia, naranja para EXHAUSTED
    total_heights = [e + m + a + v + ma for e, m, a, v, ma in zip(bot_e, m_part, a_part, v_part, ma_part)]
    for xi, (warn, exh, h) in enumerate(zip(warn_flags, exhaust_flags, total_heights)):
        if exh:
            ax.bar(xi, h, color="none", edgecolor="darkorange", linewidth=2.0)
        elif warn:
            ax.bar(xi, h, color="none", edgecolor="red", linewidth=1.5)

    ax.axhline(_score_high_pump,    color="red",    lw=1.0, ls="--", alpha=0.75,
               label=f"{_score_high_pump} -- HIGH PUMP")
    ax.axhline(_score_momentum,     color="orange", lw=0.8, ls="--", alpha=0.75,
               label=f"{_score_momentum} -- MOM BUILD")
    ax.axhline(SCORE_ACCUMULATION, color="yellow", lw=0.8, ls=":",  alpha=0.65,
               label=f"{SCORE_ACCUMULATION} -- ACCUMULATION")

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Score (0-100)")
    ax.set_ylim(0, 115)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.18)

    _SIG_ABBREV = {
        "HIGH PROB PUMP": "HP",
        "MOMENTUM BUILD": "MB",
        "ACCUMULATION":   "AC",
        "LATE ENTRY ⚡":  "LE",
        "EXHAUSTED ❌":   "EX",
        "NORMAL":         "",
    }
    for xi, r in enumerate(sorted_results):
        s   = r["score"]
        sig = _SIG_ABBREV.get(r["signal"], "")
        lbl = f"{s:.0f}" if not sig else f"{s:.0f}\n{sig}"
        col = ("red"        if r["signal"] == "HIGH PROB PUMP" else
               "darkorange" if "EXHAUSTED" in r["signal"]      else "white")
        ax.text(xi, s + 1.2, lbl, ha="center", va="bottom",
                fontsize=6.5, fontweight="bold", color=col)

    fig1.tight_layout(rect=[0, 0, 1, 0.95])

    # ── Fig 2: Panel de series ────────────────────────────────────
    top  = results[:min(top_z, n)]
    fig2 = plt.figure(figsize=(15, 10))
    fig2.suptitle("Altcoin Momentum Scanner -- Analisis de Series",
                  fontsize=13, fontweight="bold")
    gs = gridspec.GridSpec(2, 2, figure=fig2, hspace=0.40, wspace=0.30)

    # Scatter ATR vs Momentum
    ax_sc  = fig2.add_subplot(gs[0, 0])
    e_vals = [r["components"]["energy"]   for r in results]
    m_vals = [r["components"]["momentum"] for r in results]
    a_vals = [r["components"]["atr_comp"] for r in results]
    sizes  = [max(e * 2, 20) for e in e_vals]
    sc     = ax_sc.scatter(a_vals, m_vals, c=scores, cmap="plasma",
                           s=sizes, alpha=0.85, edgecolors="none")
    for i, r in enumerate(results):
        if r["score"] >= _score_momentum:
            lbl = r["symbol"].split("/")[0]
            color = "red" if r.get("high_mom_no_atr", False) else "white"
            prefix = "⚠ " if r.get("high_mom_no_atr", False) else ""
            ax_sc.annotate(f"{prefix}{lbl}",
                           (a_vals[i], m_vals[i]), fontsize=6,
                           ha="center", va="bottom", color=color)
    plt.colorbar(sc, ax=ax_sc, label="Score total")
    ax_sc.axvline(50, color="yellow", lw=0.7, ls="--", alpha=0.5)
    ax_sc.axhline(50, color="yellow", lw=0.7, ls="--", alpha=0.5)
    ax_sc.set_xlabel("ATR Compression Score")
    ax_sc.set_ylabel("Momentum Score")
    ax_sc.set_title("Momentum vs Compresion ATR\n(tamano = energia)")
    ax_sc.grid(alpha=0.15)

    # Ranking horizontal top 10
    ax_rank     = fig2.add_subplot(gs[0, 1])
    top10       = results[:min(10, n)]
    t10_names   = [r["symbol"].split("/")[0] for r in reversed(top10)]
    t10_scores  = [r["score"] for r in reversed(top10)]
    colors_bar  = [
        "#ff3333" if s >= _score_high_pump    else
        "#ff8800" if s >= _score_momentum     else
        "#ffcc00" if s >= SCORE_ACCUMULATION else "#44aa44"
        for s in t10_scores
    ]
    bars = ax_rank.barh(t10_names, t10_scores, color=colors_bar, edgecolor="none")
    ax_rank.axvline(_score_high_pump,    color="red",    lw=0.8, ls="--", alpha=0.6)
    ax_rank.axvline(_score_momentum,     color="orange", lw=0.8, ls="--", alpha=0.6)
    ax_rank.axvline(SCORE_ACCUMULATION, color="yellow", lw=0.8, ls="--", alpha=0.6)
    for bar, s in zip(bars, t10_scores):
        ax_rank.text(s + 0.5, bar.get_y() + bar.get_height() / 2,
                     f"{s:.1f}", va="center", fontsize=8)
    ax_rank.set_xlabel("Score")
    ax_rank.set_title("Top 10 -- Score total")
    ax_rank.set_xlim(0, 105)
    ax_rank.grid(axis="x", alpha=0.15)

    # Z(t) y dZ/dt top N
    cmap_colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(top)))
    ax_z  = fig2.add_subplot(gs[1, 0])
    ax_dz = fig2.add_subplot(gs[1, 1])
    for color, r in zip(cmap_colors, top):
        lbl = r["symbol"].split("/")[0]
        ax_z.plot(r["Z_series"],    color=color, lw=0.85, label=lbl, alpha=0.90)
        ax_dz.plot(r["dZdt_smooth"], color=color, lw=0.85, label=lbl, alpha=0.90)
    ax_z.set_title(f"Z(t) = A(t)/eta  --  Top {len(top)}")
    ax_z.set_ylabel("Energia Z")
    ax_z.set_xlabel("Velas (1h)")
    ax_z.legend(fontsize=6, loc="upper left", ncol=2, framealpha=0.3)
    ax_z.grid(alpha=0.12)
    ax_dz.axhline(0, color="white", lw=0.5, ls=":")
    ax_dz.set_title(f"dZ/dt (EMA-3)  --  Top {len(top)}")
    ax_dz.set_ylabel("Velocidad de acumulacion")
    ax_dz.set_xlabel("Velas (1h)")
    ax_dz.legend(fontsize=6, loc="upper left", ncol=2, framealpha=0.3)
    ax_dz.grid(alpha=0.12)

    fig2.subplots_adjust(top=0.93)
    plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# PTC NEW — Caché de precios y señales para BasketManager
# Actualizado en cada ciclo de scan, NUNCA genera llamadas de red al leerlo.
# Seguro para llamar dentro de locks del BasketManager.
# ══════════════════════════════════════════════════════════════════════════════

_ultimo_precio_por_token : dict = {}   # {symbol: float}
_ultimo_signal_por_token : dict = {}   # {symbol: str}
_ultimo_score_por_token  : dict = {}   # {symbol: float}
_ultimo_atr_por_token    : dict = {}   # {symbol: float}


def update_price_cache(symbol: str, precio: float) -> None:
    """Llamar en cada iteracion del scan para mantener el cache fresco."""
    _ultimo_precio_por_token[symbol] = precio


def update_signal_cache(symbol: str, signal_type: str) -> None:
    _ultimo_signal_por_token[symbol] = signal_type


def update_score_cache(symbol: str, score: float) -> None:
    _ultimo_score_por_token[symbol] = score


def update_atr_cache(symbol: str, atr: float) -> None:
    _ultimo_atr_por_token[symbol] = atr


def get_last_price(symbol: str) -> float:
    """
    Devuelve el ultimo precio conocido del cache del scanner.
    No hace llamadas de red — el scanner actualiza el cache cada ~60s.
    Seguro para llamar dentro de locks.
    Lanza KeyError si el simbolo nunca fue escaneado.
    """
    if symbol not in _ultimo_precio_por_token:
        raise KeyError(f"Precio no disponible para {symbol} — token no escaneado aun")
    return _ultimo_precio_por_token[symbol]


def get_current_signal_type(symbol: str):
    """Devuelve el tipo de senal mas reciente conocido para el token."""
    return _ultimo_signal_por_token.get(symbol)


def get_current_score(symbol: str):
    """Devuelve el score mas reciente del token. None si no disponible."""
    return _ultimo_score_por_token.get(symbol)


def get_last_atr(symbol: str) -> float:
    """
    Devuelve el ultimo ATR conocido del cache.
    Fallback: 2% del precio si no hay ATR en cache.
    """
    if symbol in _ultimo_atr_por_token and _ultimo_atr_por_token[symbol] > 0:
        return _ultimo_atr_por_token[symbol]
    precio = _ultimo_precio_por_token.get(symbol, 0)
    return precio * 0.02 if precio > 0 else 0.0
