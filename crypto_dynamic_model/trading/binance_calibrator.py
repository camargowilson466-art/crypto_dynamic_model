"""
binance_calibrator.py — Fuente de verdad única para calibración del bot.

PRINCIPIO FUNDAMENTAL:
    El bot SIEMPRE se calibra con datos históricos de Binance.
    Nunca con paper_trades.csv ni ningún archivo interno.
    Si el bot se reinicia con posiciones abiertas, la calibración
    no se contamina porque no depende del estado interno del bot.

Cuándo se ejecuta:
    1. Al arrancar el bot (bootstrap inicial o si calibration.json es antiguo)
    2. Cada 6 horas en background (recalibración continua)
    3. Nunca en respuesta a eventos internos del bot

Salida: calibration.json actualizado con pesos, kelly_fraction,
        leverage_optimo, win_rate, mejores/peores horas.
"""

import json
import os
import time
import statistics
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Optional

import requests

# ─── Constantes ──────────────────────────────────────────────────────────────

BASE_URL   = "https://fapi.binance.com"
CALIB_FILE = "calibration.json"

# Tiempo mínimo entre recalibraciones (1 hora) para evitar spam de API
_CALIB_MIN_INTERVAL_H = 1

# Blacklist de stablecoins/tokens que no deben entrar al universo
_BLACKLIST = frozenset({
    "USDC", "BUSD", "TUSD", "FDUSD", "DAI",
    "USDP", "LUSD", "FRAX", "USDD", "USDT",
})


# ─── Universe discovery ───────────────────────────────────────────────────────

def _get_universe(top_n: int = 100, vol_minimo: float = 1_000_000) -> list:
    """
    Obtiene los top N pares de Binance Futures por volumen 24h.
    NUNCA usar lista hardcodeada — siempre dinámica desde Binance.
    """
    try:
        r = requests.get(f"{BASE_URL}/fapi/v1/ticker/24hr", timeout=15)
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        print(f"[CALIB] Error obteniendo universo: {e}")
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
            precio  = float(t.get("lastPrice", 0) or 0)
            vol_24h = float(t.get("quoteVolume", 0) or 0)
        except (ValueError, TypeError):
            continue
        if precio < 0.0005 or precio > 50_000:
            continue
        if vol_24h < vol_minimo:
            continue
        pares.append((symbol, vol_24h))

    pares.sort(key=lambda x: x[1], reverse=True)
    resultado = [p[0] for p in pares[:top_n]]
    print(f"[CALIB] Universo: {len(resultado)} pares obtenidos de Binance")
    return resultado


# ─── Data downloaders ─────────────────────────────────────────────────────────

def _descargar_klines(symbol: str, interval: str = "5m",
                      limit: int = 1000) -> list:
    """Descarga velas históricas. Sin look-ahead garantizado por timestamp."""
    try:
        r = requests.get(f"{BASE_URL}/fapi/v1/klines", params={
            "symbol": symbol, "interval": interval, "limit": limit,
        }, timeout=15)
        if r.status_code != 200:
            return []
        return r.json()
    except Exception:
        return []


def _descargar_taker_ratio(symbol: str, period: str = "5m",
                            limit: int = 500) -> dict:
    """
    Descarga historial de taker buy/sell volume ratio.
    Endpoint: /futures/data/takerBuySellVol
    Retorna {timestamp_ms: bs_ratio} para lookup rápido.
    Puntos sin dato → bs_ratio=0.50 (neutro).
    """
    try:
        r = requests.get(f"{BASE_URL}/futures/data/takerBuySellVol", params={
            "symbol": symbol, "period": period, "limit": limit,
        }, timeout=15)
        if r.status_code != 200:
            return {}
        result = {}
        for d in r.json():
            try:
                buy_vol  = float(d.get("buyVol",  0) or 0)
                sell_vol = float(d.get("sellVol", 0) or 0)
                total    = buy_vol + sell_vol
                ratio    = buy_vol / total if total > 1e-9 else 0.5
                result[int(d["timestamp"])] = ratio
            except (KeyError, ValueError, TypeError):
                pass
        return result
    except Exception:
        return {}


# ─── Signal detector (no look-ahead) ──────────────────────────────────────────

def _simular_señal(klines: list, i: int, taker_map: dict) -> Optional[dict]:
    """
    Replica el cálculo del scanner sobre el punto histórico i.
    CRÍTICO: usa SOLO klines[0:i+1] — NUNCA datos futuros.
    Retorna None si no hay suficiente historial o no hay señal.
    """
    if i < 50:
        return None

    cierres   = [float(k[4]) for k in klines[:i + 1]]
    volumenes = [float(k[5]) for k in klines[:i + 1]]
    altos     = [float(k[2]) for k in klines[:i + 1]]
    bajos     = [float(k[3]) for k in klines[:i + 1]]

    # ATR
    atrs        = [altos[j] - bajos[j] for j in range(len(cierres))]
    atr_actual  = sum(atrs[-14:]) / 14
    atr_prom    = sum(atrs[-50:]) / 50
    atr_ratio   = atr_actual / (atr_prom + 1e-9)

    # Momentum (M)
    ret_5  = (cierres[-1] - cierres[-6])  / (cierres[-6]  + 1e-9)
    ret_15 = (cierres[-1] - cierres[-16]) / (cierres[-16] + 1e-9)
    M = min(100.0, max(0.0, (abs(ret_5) * 0.5 + abs(ret_15) * 0.5) * 2000))

    # Volume (V)
    vol_prom = sum(volumenes[-20:]) / 20
    V = min(100.0, (volumenes[-1] / (vol_prom + 1e-9)) * 30)

    # ATR compression (A) — intensidad + duración
    if   atr_ratio < 0.20: a1 = 100.0
    elif atr_ratio < 0.40: a1 = 85.0
    elif atr_ratio < 0.60: a1 = 65.0
    elif atr_ratio < 0.80: a1 = 30.0
    else:                   a1 = 0.0

    umbral   = atr_prom * 0.70
    duracion = sum(1 for atr in reversed(atrs[-50:]) if atr < umbral)
    if   duracion >= 30: a2 = 100.0
    elif duracion >= 16: a2 = 85.0
    elif duracion >= 8:  a2 = 60.0
    elif duracion >= 4:  a2 = 25.0
    else:                a2 = 0.0
    A = a1 * 0.60 + a2 * 0.40

    # Energy (E)
    E = min(100.0, abs(ret_5) * 5000)

    # MA alignment (MA)
    ma20 = sum(cierres[-20:]) / 20
    ma50 = sum(cierres[-50:]) / 50
    MA   = 90.0 if cierres[-1] > ma20 > ma50 else 30.0

    # Score base (pesos por defecto — se actualizan en cada calibración)
    score = M * 0.30 + V * 0.25 + A * 0.20 + E * 0.15 + MA * 0.10

    # bs_ratio del taker map
    ts_vela  = int(klines[i][0])
    bs_ratio = taker_map.get(ts_vela, 0.50)

    # Solo señales con score suficiente y bs_ratio alcista
    if score < 35 or bs_ratio < 0.45:
        return None

    return {
        "score": score, "M": M, "V": V, "A": A, "E": E, "MA": MA,
        "bs_ratio": bs_ratio, "atr_ratio": atr_ratio,
        "hora_utc": datetime.utcfromtimestamp(ts_vela / 1000).hour,
        "ts": ts_vela,
    }


def _simular_resultado(klines: list, i_entrada: int,
                       sl_mult: float = 1.5, tp1_mult: float = 2.5,
                       max_velas: int = 48) -> tuple:
    """
    Simula el resultado del trade mirando velas FUTURAS al punto i_entrada.
    Retorna (resultado, pnl_estimado_en_atr, velas_hasta_cierre).
    max_velas=48 = 4 horas en velas de 5m.
    """
    precio_entrada = float(klines[i_entrada][4])
    window = klines[max(0, i_entrada - 14): i_entrada + 1]
    atrs = [float(k[2]) - float(k[3]) for k in window]
    atr  = sum(atrs) / len(atrs) if atrs else precio_entrada * 0.01

    tp1 = precio_entrada + atr * tp1_mult
    sl  = precio_entrada - atr * sl_mult

    for j in range(i_entrada + 1, min(i_entrada + max_velas, len(klines))):
        alto = float(klines[j][2])
        bajo = float(klines[j][3])
        if alto >= tp1:
            return "TP1",     atr * tp1_mult,    j - i_entrada
        if bajo <= sl:
            return "SL",   -(atr * sl_mult),   j - i_entrada

    return "TIMEOUT", 0.0, max_velas


# ─── Main calibration function ────────────────────────────────────────────────

def calibrar_desde_binance(
    exchange=None,
    dias: int = 7,
    top_n: int = 100,
    forzar: bool = False,
) -> dict:
    """
    Función principal. Descarga histórico de Binance y calibra el bot.

    Llámala:
    - Al arrancar el bot (siempre)
    - Cada 6 horas en background
    - NUNCA en respuesta a cierre de trades internos

    Args:
        exchange: objeto ccxt (no usado — placeholder para compatibilidad)
        dias:     días de histórico a descargar
        top_n:    número de pares del universo
        forzar:   si True, recalibra aunque calibration.json sea reciente
    """
    # No recalibrar si calibration.json tiene menos de N horas de antigüedad
    if not forzar and os.path.exists(CALIB_FILE):
        try:
            with open(CALIB_FILE, encoding="utf-8") as f:
                calib_existente = json.load(f)
            ts_str = (calib_existente.get("actualizado_en")
                      or calib_existente.get("ts", "2000-01-01"))
            # Normalizar timestamp (puede ser "2026-03-30T03:29:29.006478+00:00" o ISO)
            ts_clean = ts_str.split("+")[0].split("Z")[0]
            ts_calib = datetime.fromisoformat(ts_clean)
            if datetime.utcnow() - ts_calib < timedelta(hours=_CALIB_MIN_INTERVAL_H):
                print(f"[CALIB] calibration.json reciente ({ts_calib.strftime('%H:%M')}) — skip")
                return calib_existente
        except Exception:
            pass

    print(f"[CALIB] Iniciando calibración desde Binance ({dias}d, top {top_n} pares)...")
    simbolos = _get_universe(top_n=top_n)
    if not simbolos:
        print("[CALIB] Error: no se pudo obtener universo de Binance")
        # Retornar existente si hay
        if os.path.exists(CALIB_FILE):
            try:
                with open(CALIB_FILE, encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    # Acumuladores
    trades_sim:   list = []
    total_señales = 0

    for sym in simbolos:
        try:
            klines    = _descargar_klines(sym, interval="5m",
                                          limit=int(dias * 288))
            taker_map = _descargar_taker_ratio(sym, period="5m", limit=500)

            if len(klines) < 60:
                continue

            for i in range(50, len(klines) - 50):
                señal = _simular_señal(klines, i, taker_map)
                if señal is None:
                    continue

                total_señales += 1
                resultado, pnl, duracion = _simular_resultado(klines, i)

                trades_sim.append({
                    "symbol":    sym,
                    "ganado":    1 if resultado == "TP1" else 0,
                    "pnl":       pnl,
                    "resultado": resultado,
                    "duracion":  duracion,
                    "hora_utc":  señal["hora_utc"],
                    "score_M":   señal["M"],
                    "score_V":   señal["V"],
                    "score_A":   señal["A"],
                    "score_E":   señal["E"],
                    "score_MA":  señal["MA"],
                    "bs_ratio":  señal["bs_ratio"],
                    "ts":        señal["ts"],
                })

            time.sleep(0.08)   # respetar rate limits Binance

        except Exception as e:
            print(f"[CALIB] {sym}: {type(e).__name__} — skip")
            continue

    if not trades_sim:
        print("[CALIB] Sin datos suficientes para calibrar")
        if os.path.exists(CALIB_FILE):
            try:
                with open(CALIB_FILE, encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    print(f"[CALIB] {len(trades_sim)} trades simulados de {total_señales} señales")

    # ── Calcular métricas ────────────────────────────────────────────────────

    n      = len(trades_sim)
    wins   = [t for t in trades_sim if t["ganado"]]
    losses = [t for t in trades_sim if not t["ganado"]]

    win_rate  = len(wins) / n if n else 0.5
    avg_win   = sum(t["pnl"] for t in wins)   / len(wins)   if wins   else 0.01
    avg_loss  = sum(t["pnl"] for t in losses) / len(losses) if losses else -0.01
    rr_real   = avg_win / abs(avg_loss) if avg_loss else 1.0
    expectancy = win_rate * avg_win + (1 - win_rate) * avg_loss

    # Pesos por correlación de Pearson (componente vs ganado)
    pesos_raw = {}
    for comp in ("M", "V", "A", "E", "MA"):
        scores  = [t[f"score_{comp}"] for t in trades_sim]
        ganados = [float(t["ganado"])  for t in trades_sim]
        try:
            media_s = statistics.mean(scores)
            media_g = statistics.mean(ganados)
            cov = sum((s - media_s) * (g - media_g)
                      for s, g in zip(scores, ganados))
            std_s = statistics.stdev(scores)
            std_g = statistics.stdev(ganados)
            corr  = cov / (n * (std_s or 1) * (std_g or 1))
            pesos_raw[comp] = max(0.01, corr)
        except Exception:
            pesos_raw[comp] = 0.20

    total_peso = sum(pesos_raw.values())
    pesos_score = {k: round(v / total_peso, 4) for k, v in pesos_raw.items()}

    # PnL medio por hora UTC
    por_hora: dict = defaultdict(list)
    for t in trades_sim:
        por_hora[t["hora_utc"]].append(t["pnl"])

    pnl_por_hora = {
        h: round(sum(v) / len(v), 4)
        for h, v in por_hora.items()
        if len(v) >= 5
    }
    mejores_horas = sorted(pnl_por_hora, key=pnl_por_hora.get, reverse=True)[:8]
    peores_horas  = sorted(pnl_por_hora, key=pnl_por_hora.get)[:4]

    # Kelly fraction (Quarter-Kelly)
    if win_rate > 0 and rr_real > 0:
        kelly_full = win_rate - (1 - win_rate) / rr_real
        kelly_f    = max(0.01, min(0.25, kelly_full * 0.25))
    else:
        kelly_f = 0.03

    # Leverage óptimo
    if kelly_f >= 0.10:
        leverage = 3
    elif kelly_f >= 0.05:
        leverage = 2
    else:
        leverage = 1

    # ── Construir resultado ──────────────────────────────────────────────────

    nuevo = {
        "actualizado_en":     datetime.utcnow().isoformat(),
        "fuente":             f"binance_historico_{dias}d",
        "n_pares":            len(simbolos),
        "n_trades_simulados": n,
        "n_señales":          total_señales,
        "win_rate":           round(win_rate, 4),
        "rr_real":            round(rr_real, 4),
        "avg_win":            round(avg_win, 4),
        "avg_loss":           round(avg_loss, 4),
        "expectancy":         round(expectancy, 4),
        "kelly_fraction":     round(kelly_f, 4),
        "leverage_optimo":    leverage,
        "pesos_score":        pesos_score,
        "mejores_horas_utc":  mejores_horas,
        "peores_horas_utc":   peores_horas,
        "pnl_por_hora":       pnl_por_hora,
    }

    # ── Merge con calibration.json existente (preservar markov, pesos bootstrap) ──

    existente: dict = {}
    if os.path.exists(CALIB_FILE):
        try:
            with open(CALIB_FILE, encoding="utf-8") as f:
                existente = json.load(f)
        except Exception:
            pass

    merged = {**existente, **nuevo}
    # Backward-compat: también escribir "pesos" para que momentum_scanner.py
    # lea los pesos actualizados (usa la clave "pesos", no "pesos_score")
    merged["pesos"] = pesos_score

    try:
        os.makedirs(os.path.dirname(os.path.abspath(CALIB_FILE)) or ".", exist_ok=True)
        with open(CALIB_FILE, "w", encoding="utf-8") as f:
            json.dump(merged, f, indent=2)
    except Exception as e:
        print(f"[CALIB] Error guardando calibration.json: {e}")
        return merged

    print(f"[CALIB] calibration.json actualizado")
    print(f"[CALIB]    WR={win_rate:.1%}  RR={rr_real:.2f}x  "
          f"Kelly={kelly_f:.3f}  Lev={leverage}x")
    print(f"[CALIB]    Expectancy={expectancy:+.4f}/trade")

    return merged
