"""
historical_bootstrap.py — Bootstrap histórico para el sistema de calibración (Mejora E)
========================================================================================
Descarga 90 días de velas de Binance Futures y simula el comportamiento del scanner
sobre cada punto histórico para generar miles de trades simulados ANTES de que el bot
opere con dinero real.

Al finalizar llama automáticamente a Calibrator().ejecutar() y genera calibration.json.

REGLA CRÍTICA — NO LOOK-AHEAD:
  calcular_scores_historicos(klines, i) nunca accede a klines[i+1] ni posterior.
  Cualquier violación invalida el bootstrap completo.

Uso:
  python historical_bootstrap.py
  python historical_bootstrap.py --simbolos BTCUSDT,ETHUSDT --dias 60 --score_min 40
"""

import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import requests

# Asegurar que el paquete crypto_dynamic_model es importable
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
_INNER = os.path.join(_HERE, "crypto_dynamic_model")
if _INNER not in sys.path:
    sys.path.insert(0, _INNER)

logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt= "%H:%M:%S",
)
log = logging.getLogger("bootstrap")

# ── Configuración ─────────────────────────────────────────────────────────────

BASE_URL         = "https://fapi.binance.com"
TRADES_LOG_JSONL = "trades_log.jsonl"

INTERVAL       = "5m"
DIAS_DEFAULT   = 90
SCORE_MIN_DEF  = 45
VELAS_MIN      = 50     # mínimo de velas históricas antes de empezar a evaluar
MAX_VELAS_HOLD = 36     # 36 × 5m = 3 horas (equivale a MAX_HOLD_HOURS_LONG=10h con margen)
TP_MULT        = 1.5    # × ATR para TP1 simulado
SL_MULT        = 1.5    # × ATR para SL simulado
RATE_LIMIT_S   = 0.10   # pausa entre llamadas API
MAX_WORKERS    = 3      # workers paralelos para múltiples símbolos

# ── Universo dinámico ─────────────────────────────────────────────────────────

def obtener_universo_bootstrap(
    top_n:      int   = 100,
    vol_minimo: float = 1_000_000,
) -> list:
    """
    Obtiene dinámicamente los top N pares de Binance Futures por volumen 24h.
    Aplica los mismos filtros de precio y stablecoins que el scanner real.

    Por qué NO usar una lista fija de 15 tokens:
    - Los large caps (BTC/ETH) tienen comportamiento correlacionado y suave.
    - El bot opera principalmente mid/small caps con spikes explosivos.
    - Calibrar solo con large caps sesga los pesos hacia momentum débil.
    - Se necesitan ≥50-80 tokens de distintas categorías para que los pesos
      aprendidos sean representativos del universo real del bot.
    top_n=100 genera ~15,000-25,000 trades simulados — suficiente para calcular
    correlaciones estadísticamente confiables por componente.
    """
    blacklist = {
        "USDC", "BUSD", "TUSD", "FDUSD", "DAI",
        "USDP", "LUSD", "FRAX", "USDD", "USDT",
    }

    try:
        resp = requests.get(
            f"{BASE_URL}/fapi/v1/ticker/24hr",
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        log.error("[BS] obtener_universo_bootstrap: fallo al descargar tickers: %s", e)
        raise

    pares = []
    for t in data:
        symbol  = t.get("symbol", "")
        if not symbol.endswith("USDT"):
            continue
        base = symbol[:-4]
        if base in blacklist:
            continue
        try:
            precio  = float(t["lastPrice"])
            vol_24h = float(t["quoteVolume"])
        except (KeyError, ValueError):
            continue
        if precio < 0.0005 or precio > 50_000:
            continue
        if vol_24h < vol_minimo:
            continue
        pares.append((symbol, vol_24h))

    pares.sort(key=lambda x: x[1], reverse=True)
    resultado = [p[0] for p in pares[:top_n]]

    # Guardar lista usada para poder reproducir el bootstrap idénticamente
    _out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "bootstrap_symbols_used.json")
    try:
        with open(_out, "w", encoding="utf-8") as f:
            json.dump({
                "ts":      datetime.now(timezone.utc).isoformat(),
                "top_n":   top_n,
                "n_real":  len(resultado),
                "symbols": resultado,
            }, f, indent=2)
    except Exception as e:
        log.warning("[BS] No se pudo guardar bootstrap_symbols_used.json: %s", e)

    log.info("[BS] Universo dinámico: %d pares obtenidos (top %d por vol 24h)",
             len(resultado), top_n)
    return resultado


# ── Descarga de datos ─────────────────────────────────────────────────────────

def descargar_klines(symbol: str, interval: str = INTERVAL, dias: int = DIAS_DEFAULT) -> list:
    """
    Descarga velas históricas paginando hasta cubrir los N días completos.
    Respeta rate limits: sleep(RATE_LIMIT_S) entre llamadas.
    Retorna lista de [open_time, open, high, low, close, volume, ...].
    """
    ms_por_vela = {
        "1m": 60_000, "3m": 180_000, "5m": 300_000,
        "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000,
    }.get(interval, 300_000)

    ahora_ms    = int(datetime.now(timezone.utc).timestamp() * 1000)
    inicio_ms   = ahora_ms - dias * 24 * 3_600_000
    velas       = []
    start_time  = inicio_ms

    while start_time < ahora_ms:
        try:
            resp = requests.get(
                f"{BASE_URL}/fapi/v1/klines",
                params={
                    "symbol":    symbol,
                    "interval":  interval,
                    "startTime": start_time,
                    "limit":     1500,
                },
                timeout=10,
            )
            resp.raise_for_status()
            batch = resp.json()
        except Exception as e:
            log.warning("[BS] %s klines error: %s", symbol, e)
            break

        if not batch:
            break

        velas.extend(batch)
        last_open = batch[-1][0]
        start_time = last_open + ms_por_vela

        time.sleep(RATE_LIMIT_S)

        if len(batch) < 1500:
            break   # ya llegamos al final

    log.info("[BS] %s: %d velas descargadas (%sd)", symbol, len(velas), dias)
    return velas


def descargar_taker_ratio(symbol: str, period: str = "5m") -> dict:
    """
    Descarga historial de taker buy/sell ratio.
    Endpoint: GET /futures/data/takerlongshortRatio
    Limitación: solo cubre ~500 períodos (~41h en 5m).
    Retorna dict {timestamp_ms: bs_ratio}.
    """
    try:
        resp = requests.get(
            f"{BASE_URL}/futures/data/takerlongshortRatio",
            params={"symbol": symbol, "period": period, "limit": 500},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        result = {}
        for d in data:
            ts  = int(d.get("timestamp", d.get("time", 0)))
            buy = float(d.get("buyVol",  d.get("buySellRatio", 0.5)))
            sel = float(d.get("sellVol", 0.0))
            if sel > 0:
                result[ts] = round(buy / (buy + sel), 4)
            else:
                # Si solo viene buySellRatio: bs = ratio / (ratio + 1)
                r = float(d.get("buySellRatio", 1.0))
                result[ts] = round(r / (r + 1), 4)
        time.sleep(RATE_LIMIT_S)
        return result
    except Exception as e:
        log.debug("[BS] %s taker_ratio error: %s", symbol, e)
        return {}


# ── Scoring histórico ─────────────────────────────────────────────────────────

def _atr_simple(closes: list, highs: list, lows: list, period: int = 14) -> list:
    """ATR-14 simple sin pandas para el bootstrap."""
    tr_values = []
    for i in range(len(closes)):
        h = highs[i]
        l = lows[i]
        c_prev = closes[i - 1] if i > 0 else closes[i]
        tr = max(h - l, abs(h - c_prev), abs(l - c_prev))
        tr_values.append(tr)
    # Media móvil simple del TR
    atr = []
    for i in range(len(tr_values)):
        start = max(0, i - period + 1)
        atr.append(sum(tr_values[start:i + 1]) / (i - start + 1))
    return atr


def calcular_scores_historicos(klines: list, i: int, taker_map: dict) -> "dict | None":
    """
    Replica el cálculo del scanner sobre el punto histórico i.
    CRÍTICO: usa SOLO klines[0:i+1] — nunca datos del futuro (no look-ahead).
    Retorna None si no hay suficiente historial (i < VELAS_MIN).
    """
    if i < VELAS_MIN:
        return None

    window = klines[:i + 1]
    closes = [float(k[4]) for k in window]
    highs  = [float(k[2]) for k in window]
    lows   = [float(k[3]) for k in window]
    vols   = [float(k[5]) for k in window]

    atr_vals = _atr_simple(closes, highs, lows, period=14)
    atr_last = atr_vals[-1]
    atr_mean = sum(atr_vals[-20:]) / min(20, len(atr_vals))

    # Compresión ATR (intensidad)
    if atr_mean > 1e-12:
        compression = max((atr_mean - atr_last) / atr_mean, 0.0)
        score_A = min(compression * 200.0, 100.0)
    else:
        score_A = 0.0

    # Momentum (última vela vs anterior)
    mom = (closes[-1] - closes[-2]) / closes[-2] if closes[-2] > 0 else 0.0
    mom_pct = mom * 100.0
    if mom_pct >= 0:
        score_M = min(50.0 + mom_pct * 12.5, 100.0)
    else:
        score_M = max(50.0 + mom_pct * 5.0, 0.0)

    # Volumen
    vol_last = vols[-1]
    vol_mean = sum(vols[-20:]) / min(20, len(vols))
    if vol_mean > 1e-12:
        score_V = min(max((vol_last / vol_mean - 1.0) * 100.0, 0.0), 100.0)
    else:
        score_V = 0.0

    # Energía (variación de Z = price * vol normalizado)
    A_series   = [c * v for c, v in zip(closes[-21:], vols[-21:])]
    if len(A_series) >= 3:
        diffs    = [A_series[j] - A_series[j-1] for j in range(1, len(A_series))]
        dz_last  = diffs[-1]
        dz_mean  = sum(diffs) / len(diffs)
        dz_std   = (sum((x - dz_mean) ** 2 for x in diffs) / len(diffs)) ** 0.5
        if dz_std > 1e-12:
            sigmas  = (dz_last - dz_mean) / dz_std
            score_E = min(max(sigmas / 3.0 * 100.0, 0.0), 100.0)
        else:
            score_E = 50.0 if dz_last > dz_mean else 0.0
    else:
        score_E = 0.0

    score_MA = 0.0  # MA alignment — simplificado para el bootstrap

    # Score total con pesos por defecto (el calibrador los ajustará)
    score = (
        0.30 * score_M +
        0.25 * score_V +
        0.20 * score_A +
        0.15 * score_E +
        0.10 * score_MA
    )

    # BS ratio del taker map (fallback neutro si no disponible)
    ts_vela   = int(klines[i][0])
    bs_ratio  = taker_map.get(ts_vela, 0.50)
    fallback  = ts_vela not in taker_map

    # Variación 1h y 24h
    n_1h  = 12   # 12 × 5m = 1h
    n_24h = 288  # 288 × 5m = 24h
    var_1h  = (closes[-1] - closes[-n_1h])  / closes[-n_1h]  * 100 if len(closes) > n_1h  else 0.0
    var_24h = (closes[-1] - closes[-n_24h]) / closes[-n_24h] * 100 if len(closes) > n_24h else 0.0

    return {
        "score":    round(score,   2),
        "score_M":  round(score_M, 2),
        "score_V":  round(score_V, 2),
        "score_A":  round(score_A, 2),
        "score_E":  round(score_E, 2),
        "score_MA": round(score_MA, 2),
        "bs_ratio": bs_ratio,
        "bs_fallback": fallback,
        "atr_last": atr_last,
        "atr_mean": atr_mean,
        "atr_ratio": atr_last / closes[-1] if closes[-1] > 0 else 0.0,
        "price":    closes[-1],
        "var_1h":   round(var_1h,  3),
        "var_24h":  round(var_24h, 3),
        "hora_utc": datetime.fromtimestamp(ts_vela / 1000, tz=timezone.utc).hour,
    }


# ── Simulación de resultado ───────────────────────────────────────────────────

def simular_resultado(
    klines:    list,
    i_entrada: int,
    tp_mult:   float = TP_MULT,
    sl_mult:   float = SL_MULT,
    max_velas: int   = MAX_VELAS_HOLD,
) -> tuple[str, float, int]:
    """
    Avanza velas desde i_entrada y determina qué ocurrió primero: TP1, SL o TIMEOUT.
    Retorna (resultado: str, pnl_pct: float, velas_hasta_cierre: int).
    No look-ahead: solo accede a klines[i_entrada+1:i_entrada+max_velas+1].
    """
    precio_entrada = float(klines[i_entrada][4])   # close de la vela de entrada
    closes_hist    = [float(klines[j][4]) for j in range(max(0, i_entrada - 14), i_entrada + 1)]
    highs_hist     = [float(klines[j][2]) for j in range(max(0, i_entrada - 14), i_entrada + 1)]
    lows_hist      = [float(klines[j][3]) for j in range(max(0, i_entrada - 14), i_entrada + 1)]

    atr_vals  = _atr_simple(closes_hist, highs_hist, lows_hist, period=14)
    atr_entry = atr_vals[-1] if atr_vals else precio_entrada * 0.02

    tp_precio = precio_entrada + atr_entry * tp_mult
    sl_precio = precio_entrada - atr_entry * sl_mult

    for v in range(1, max_velas + 1):
        idx = i_entrada + v
        if idx >= len(klines):
            return ("TIMEOUT", 0.0, v)

        high  = float(klines[idx][2])
        low   = float(klines[idx][3])

        if high >= tp_precio:
            pnl_pct = (tp_precio - precio_entrada) / precio_entrada * 100
            return ("TP1", round(pnl_pct, 3), v)
        if low <= sl_precio:
            pnl_pct = (sl_precio - precio_entrada) / precio_entrada * 100
            return ("SL", round(pnl_pct, 3), v)

    return ("TIMEOUT", 0.0, max_velas)


# ── Pipeline principal ────────────────────────────────────────────────────────

def _procesar_simbolo(
    symbol:    str,
    dias:      int,
    score_min: float,
) -> tuple[int, int, int]:
    """
    Procesa un símbolo completo: descarga, simula y loggea.
    Retorna (n_trades, n_tp, n_sl).
    """
    from trading.trade_logger import log_trade_event

    klines = descargar_klines(symbol, interval=INTERVAL, dias=dias)
    if len(klines) < VELAS_MIN + MAX_VELAS_HOLD:
        log.warning("[BS] %s: klines insuficientes (%d)", symbol, len(klines))
        return 0, 0, 0

    taker_map  = descargar_taker_ratio(symbol, period="5m")
    fallback_n = 0
    n_trades = n_tp = n_sl = 0

    for i in range(VELAS_MIN, len(klines) - MAX_VELAS_HOLD):
        scores = calcular_scores_historicos(klines, i, taker_map)
        if scores is None:
            continue

        if scores.get("bs_fallback"):
            fallback_n += 1

        score     = scores["score"]
        bs_ratio  = scores["bs_ratio"]
        var_24h   = scores["var_24h"]

        # Filtros de entrada (replicar lógica del scanner)
        if score < score_min:
            continue
        if bs_ratio < 0.45:
            continue
        if var_24h > 12.0:
            continue

        # Simular resultado
        resultado, pnl_pct, velas = simular_resultado(klines, i)
        n_trades += 1
        if resultado == "TP1":  n_tp += 1
        elif resultado == "SL": n_sl += 1

        trade_id = f"{symbol}_{i}"

        log_trade_event("OPEN", {
            "id":              trade_id,
            "symbol":          symbol + "/USDT",
            "side":            "LONG",
            "score":           scores["score"],
            "score_M":         scores["score_M"],
            "score_V":         scores["score_V"],
            "score_A":         scores["score_A"],
            "score_E":         scores["score_E"],
            "score_MA":        scores["score_MA"],
            "bs_ratio":        bs_ratio,
            "atr_ratio":       scores["atr_ratio"],
            "p_tp1_estimada":  0.0,   # no calculada en bootstrap (sin acceso al risk engine)
            "mom_dir":         "NEUTRAL",
            "btc_phase":       "",
            "hora_utc":        scores["hora_utc"],
        }, fuente="historico")

        log_trade_event("CLOSE", {
            "id":          trade_id,
            "symbol":      symbol + "/USDT",
            "resultado":   resultado,
            "pnl_usdt":    round(pnl_pct * 10, 4),   # estimación: 1% = $10 sobre $1000
            "duracion_seg": velas * 300,               # 5m × velas
        }, fuente="historico")

    pct_fallback = fallback_n / max(1, len(klines)) * 100
    log.info(
        "[BS] %s: %d señales → %d TP1 / %d SL  (fallback bs=%.0f%%)",
        symbol, n_trades, n_tp, n_sl, pct_fallback,
    )
    return n_trades, n_tp, n_sl


def ejecutar_bootstrap(
    simbolos:  list  = None,
    dias:      int   = DIAS_DEFAULT,
    score_min: float = SCORE_MIN_DEF,
) -> None:
    """
    Pipeline principal del bootstrap.
    1. Para cada símbolo: descargar + simular + loggear
    2. Al terminar: llamar a Calibrator().ejecutar()
    3. Imprimir resumen
    """
    from calibrator import Calibrator

    if simbolos is None:
        simbolos = obtener_universo_bootstrap(top_n=100, vol_minimo=1_000_000)

    # Limpiar log anterior si existe (bootstrap = inicio limpio)
    if os.path.exists(TRADES_LOG_JSONL):
        bak = TRADES_LOG_JSONL + ".bak"
        if os.path.exists(bak):
            os.remove(bak)
        os.rename(TRADES_LOG_JSONL, bak)
        log.info("[BS] trades_log.jsonl anterior → .bak")

    total_trades = total_tp = total_sl = 0

    # Procesar símbolos con paralelismo limitado
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {
            pool.submit(_procesar_simbolo, sym.replace("USDT", "").upper() + "USDT",
                        dias, score_min): sym
            for sym in simbolos
        }
        for fut in as_completed(futures):
            sym = futures[fut]
            try:
                n, tp, sl = fut.result()
                total_trades += n
                total_tp     += tp
                total_sl     += sl
            except Exception as e:
                log.error("[BS] %s fallo: %s — continuando", sym, e)

    log.info("[BS] ─── Resumen ──────────────────────────────────────")
    log.info("[BS] Trades simulados: %d", total_trades)
    if total_trades > 0:
        wr = total_tp / total_trades * 100
        log.info("[BS] Win rate:  %.1f%%  (%d TP1 / %d SL / %d TIMEOUT)",
                 wr, total_tp, total_sl, total_trades - total_tp - total_sl)

    # Análisis por hora UTC (distribución)
    hora_dist: dict[int, int] = {}
    try:
        with open(TRADES_LOG_JSONL, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line.strip())
                if rec.get("event") == "OPEN":
                    h = rec.get("hora_utc", -1)
                    hora_dist[h] = hora_dist.get(h, 0) + 1
        log.info("[BS] Distribución por hora UTC: %s",
                 dict(sorted(hora_dist.items())))
    except Exception:
        pass

    # Calibrar
    if total_trades >= 100:
        log.info("[BS] Llamando al Calibrator...")
        result = Calibrator().ejecutar()
        if result:
            log.info("[BS] calibration.json generado. Pesos: %s", result["pesos"])
            log.info("[BS] El bot puede arrancar ahora.")
        else:
            log.warning("[BS] Calibración falló — verificar trades_log.jsonl")
    else:
        log.warning("[BS] Menos de 100 trades simulados — calibration.json NO generado")
        log.warning("[BS] Añadir más símbolos o reducir score_min")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bootstrap histórico de calibración")
    parser.add_argument("--simbolos", type=str, default=None,
                        help="Lista separada por comas, ej: BTCUSDT,ETHUSDT")
    parser.add_argument("--dias",      type=int,   default=DIAS_DEFAULT)
    parser.add_argument("--score_min", type=float, default=SCORE_MIN_DEF)
    args = parser.parse_args()

    if args.simbolos:
        simbolos = [s.strip().upper() for s in args.simbolos.split(",") if s.strip()]
    else:
        simbolos = None   # ejecutar_bootstrap() llamará a obtener_universo_bootstrap()

    print("[Bootstrap] Iniciando descarga de historial de Binance...")
    if simbolos:
        print(f"[Bootstrap] Símbolos (manual): {simbolos}")
    else:
        print("[Bootstrap] Símbolos: universo dinámico top-100 por volumen 24h")
    print(f"[Bootstrap] Días: {args.dias} | Score mínimo: {args.score_min}")
    print()

    ejecutar_bootstrap(simbolos=simbolos, dias=args.dias, score_min=args.score_min)
