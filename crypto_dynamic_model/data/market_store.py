"""
data/market_store.py
====================
Historial incremental de mercado compartido entre bot y backtester.

PRINCIPIO:
    Primera ejecución → descarga completa de 180 días.
    Ejecuciones siguientes → solo descarga velas nuevas desde
    el último timestamp guardado.

    El bot live y el backtester LEEN de aquí.
    Solo market_store ESCRIBE aquí.

Uso:
    from data.market_store import get_store
    store = get_store()

    # Al arrancar (descarga incremental automática):
    store.update_all(top_n=100)

    # Leer datos (instantáneo desde disco):
    df = store.get_klines("BTCUSDT", "15m", dias=90)

    # En background cada hora:
    store.start_background_updater(interval_s=3600)
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# ── Configuración ──────────────────────────────────────────────────────────────

_HERE         = Path(__file__).parent   # FIX2: ruta absoluta, independiente del CWD
STORE_DIR     = _HERE / "market_data"
KLINES_DIR    = STORE_DIR / "klines"
TAKER_DIR     = STORE_DIR / "taker"
FUNDING_DIR   = STORE_DIR / "funding"
OI_DIR        = STORE_DIR / "oi"
UNIVERSE_FILE = STORE_DIR / "universe.json"
LAST_UPD_FILE = STORE_DIR / "last_update.json"

BASE_URL      = "https://fapi.binance.com"
BASE_URL_SPOT = "https://api.binance.com"
MAX_DIAS      = 180       # ventana deslizante máxima (live)
VELA_LIMIT    = 1500      # máximo por llamada Binance
RATE_SLEEP    = 0.08      # segundos entre llamadas (respeta rate limit)

# Símbolos con historial extendido (backtest largo desde SPOT).
# Clave: símbolo store, valor: días máximos a retener.
# _merge_and_save usa este valor en vez de MAX_DIAS para estos pares.
EXTENDED_DIAS: dict[str, int] = {
    "PAXGUSDT": 2200,
}

BLACKLIST = frozenset({
    "USDC", "BUSD", "TUSD", "FDUSD", "DAI",
    "USDP", "LUSD", "FRAX", "USDD", "USDT",
})

TIMEFRAMES = ["15m", "1h"]   # 15m para scanner, 1h para HMM


# ── MarketStore ────────────────────────────────────────────────────────────────

class MarketStore:

    def __init__(self) -> None:
        for d in [KLINES_DIR, TAKER_DIR, FUNDING_DIR, OI_DIR]:
            d.mkdir(parents=True, exist_ok=True)
        self._lock        = threading.RLock()
        self._last_update = self._load_last_update()
        self._stop_event  = threading.Event()

    # ── Lectura pública ────────────────────────────────────────────────────────

    def get_klines(self, symbol: str, timeframe: str = "15m",
                   dias: int = 90) -> pd.DataFrame | None:
        """
        Retorna DataFrame con velas históricas del símbolo.
        Lee desde disco — instantáneo.

        Índice: DatetimeIndex UTC
        Columnas: open, high, low, close, volume (float)

        Retorna None si el archivo no existe o tiene < 30 filas.
        """
        path = KLINES_DIR / f"{symbol}_{timeframe}.parquet"
        try:
            if not path.exists():
                return None
            df = pd.read_parquet(path)
            cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=dias)
            df = df[df.index >= cutoff]
            return df if len(df) >= 30 else None
        except Exception as e:
            print(f"[STORE] Error leyendo {symbol} {timeframe}: {e}")
            return None

    def get_universe(self) -> list[str]:
        """Retorna la lista de pares del universo actual (TTL: 2h)."""
        try:
            if UNIVERSE_FILE.exists():
                with open(UNIVERSE_FILE, encoding="utf-8") as f:
                    data = json.load(f)
                if time.time() - data.get("ts", 0) < 7200:
                    return data.get("symbols", [])
        except Exception:
            pass
        return []

    def get_taker(self, symbol: str, dias: int = 90) -> pd.DataFrame | None:
        """Retorna DataFrame con buy/sell ratio histórico."""
        return self._read_parquet_dias(TAKER_DIR / f"{symbol}_taker.parquet", dias)

    def get_funding(self, symbol: str, dias: int = 90) -> pd.DataFrame | None:
        """Retorna DataFrame con funding rate histórico."""
        return self._read_parquet_dias(FUNDING_DIR / f"{symbol}_funding.parquet", dias)

    def get_oi(self, symbol: str, dias: int = 90) -> pd.DataFrame | None:
        """Retorna DataFrame con open interest histórico."""
        return self._read_parquet_dias(OI_DIR / f"{symbol}_oi.parquet", dias)

    def _read_parquet_dias(self, path: Path, dias: int) -> pd.DataFrame | None:
        try:
            if not path.exists():
                return None
            df = pd.read_parquet(path)
            cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=dias)
            filtered = df[df.index >= cutoff]
            return filtered if not filtered.empty else None
        except Exception:
            return None

    # ── Actualización incremental ──────────────────────────────────────────────

    def update_all(self, top_n: int = 100, verbose: bool = True) -> dict:
        """
        Actualización incremental completa.

        Primera vez: descarga completa 180d (15-45 min).
        Ejecuciones siguientes: solo velas nuevas (10-30 s).
        """
        t0 = time.time()
        resumen = {
            "pares_ok": 0, "pares_error": 0,
            "velas_nuevas": 0, "primera_vez": False,
        }

        simbolos = self._update_universe(top_n)
        if not simbolos:
            return {**resumen, "error": "No se pudo obtener universo"}

        primera_vez = not any(
            (KLINES_DIR / f"{s}_15m.parquet").exists()
            for s in simbolos[:5]
        )
        resumen["primera_vez"] = primera_vez

        if primera_vez and verbose:
            print(f"[STORE] Primera vez — descarga completa de {len(simbolos)} pares ({MAX_DIAS}d)")
            print(f"[STORE] Tiempo estimado: 15-45 minutos")
        elif verbose:
            print(f"[STORE] Actualizacion incremental de {len(simbolos)} pares...")

        for i, sym in enumerate(simbolos):
            try:
                n_nuevas = self._update_symbol(sym)
                resumen["velas_nuevas"] += n_nuevas
                resumen["pares_ok"] += 1
                if verbose and (i + 1) % 10 == 0:
                    pct = (i + 1) / len(simbolos) * 100
                    print(f"[STORE] {i+1}/{len(simbolos)} ({pct:.0f}%) "
                          f"— {resumen['velas_nuevas']} velas nuevas")
            except Exception as e:
                resumen["pares_error"] += 1
                if verbose:
                    print(f"[STORE] {sym}: error — {e}")
            time.sleep(RATE_SLEEP)

        self._save_last_update()

        elapsed = time.time() - t0
        if verbose:
            print(f"[STORE] Actualizacion completa en {elapsed:.1f}s "
                  f"— {resumen['velas_nuevas']} velas nuevas, "
                  f"{resumen['pares_ok']} OK, {resumen['pares_error']} errores")
        return resumen

    def _update_symbol(self, symbol: str) -> int:
        """Actualización incremental de un par. Retorna nº de velas nuevas."""
        total_nuevas = 0
        sym_max_dias = EXTENDED_DIAS.get(symbol, MAX_DIAS)

        for tf in TIMEFRAMES:
            path     = KLINES_DIR / f"{symbol}_{tf}.parquet"
            ultimo_ts = self._get_last_ts(symbol, tf)

            if ultimo_ts is None:
                # Primera vez: descarga completa
                klines = self._download_klines(symbol, tf, dias=sym_max_dias)
            else:
                # Incremental: desde último timestamp + 1 intervalo
                since_ms     = int(ultimo_ts.timestamp() * 1000)
                intervalo_ms = self._tf_to_ms(tf)
                if time.time() * 1000 - since_ms < intervalo_ms * 2:
                    continue   # nada nuevo aún
                klines = self._download_klines(symbol, tf, since_ms=since_ms + intervalo_ms)

            if not klines:
                continue

            df_nuevo = self._klines_to_df(klines)
            if df_nuevo.empty:
                continue

            # Descartar la última vela (aún no cerrada)
            df_nuevo = df_nuevo.iloc[:-1]
            if df_nuevo.empty:
                continue

            with self._lock:
                df_final = self._merge_and_save(path, df_nuevo, max_dias=sym_max_dias)
            total_nuevas += len(df_nuevo)

        # Actualizar taker/funding/OI cada 4h
        if time.time() - self._last_update.get(f"{symbol}_taker", 0) > 4 * 3600:
            self._update_taker(symbol)
            self._update_funding(symbol)
            self._update_oi(symbol)
            self._last_update[f"{symbol}_taker"] = time.time()

        return total_nuevas

    def _download_klines(self, symbol: str, interval: str,
                          since_ms: int | None = None,
                          dias: int | None = None) -> list:
        """
        Descarga velas de Binance con paginación automática hacia adelante.
        Usa since_ms para incremental o dias para descarga completa.
        """
        if dias is not None:
            start_ms = int((time.time() - dias * 86400) * 1000)
        else:
            start_ms = since_ms

        end_ms     = int(time.time() * 1000)
        current_ms = start_ms
        all_klines: list = []

        while current_ms < end_ms:
            try:
                r = requests.get(
                    f"{BASE_URL}/fapi/v1/klines",
                    params={
                        "symbol":    symbol,
                        "interval":  interval,
                        "startTime": current_ms,
                        "limit":     VELA_LIMIT,
                    },
                    timeout=10,
                )
                if r.status_code == 429:
                    time.sleep(2)
                    continue
                if r.status_code != 200:
                    break
                batch = r.json()
                if not batch:
                    break
                all_klines.extend(batch)
                last_ts      = batch[-1][0]
                current_ms   = last_ts + self._tf_to_ms(interval)
                if len(batch) < VELA_LIMIT:
                    break
                time.sleep(0.05)
            except Exception as e:
                print(f"[STORE] Error descargando {symbol} {interval}: {e}")
                time.sleep(1)
                break

        return all_klines

    def _klines_to_df(self, klines: list) -> pd.DataFrame:
        """Convierte respuesta raw de Binance a DataFrame limpio."""
        if not klines:
            return pd.DataFrame()
        df = pd.DataFrame(klines, columns=[
            "ts", "open", "high", "low", "close", "volume",
            "close_time", "quote_vol", "n_trades",
            "taker_buy_vol", "taker_buy_quote_vol", "ignore",
        ])
        df = df[["ts", "open", "high", "low", "close", "volume"]]
        df[["open", "high", "low", "close", "volume"]] = \
            df[["open", "high", "low", "close", "volume"]].astype(float)
        df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
        df.set_index("ts", inplace=True)
        df.sort_index(inplace=True)
        df = df[~df.index.duplicated(keep="last")]
        return df

    def _merge_and_save(self, path: Path,
                         df_nuevo: pd.DataFrame,
                         max_dias: int = MAX_DIAS) -> pd.DataFrame:
        """
        Fusiona df_nuevo con datos existentes y guarda.
        Mantiene solo los últimos *max_dias* días.
        Escritura atómica con archivo .tmp.
        """
        if path.exists():
            try:
                df_existente = pd.read_parquet(path)
                df_final     = pd.concat([df_existente, df_nuevo])
            except Exception:
                df_final = df_nuevo
        else:
            df_final = df_nuevo

        df_final = df_final[~df_final.index.duplicated(keep="last")]
        df_final.sort_index(inplace=True)

        cutoff   = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=max_dias)
        df_final = df_final[df_final.index >= cutoff]

        tmp = path.with_suffix(".tmp")
        df_final.to_parquet(tmp, compression="snappy")
        tmp.replace(path)
        return df_final

    # ── Taker / Funding / OI ──────────────────────────────────────────────────

    def _update_taker(self, symbol: str) -> None:
        """
        Descarga buy/sell taker ratio histórico.
        Endpoint: /futures/data/takerlongshortRatio
        Response: [{buySellRatio, buyVol, sellVol, timestamp}, ...]
        """
        try:
            r = requests.get(
                f"{BASE_URL}/futures/data/takerlongshortRatio",
                params={"symbol": symbol, "period": "5m", "limit": 500},
                timeout=10,
            )
            if r.status_code != 200:
                return
            rows = []
            for d in r.json():
                try:
                    buy_vol  = float(d.get("buyVol",  0) or 0)
                    sell_vol = float(d.get("sellVol", 0) or 0)
                    total    = buy_vol + sell_vol
                    rows.append({
                        "ts":       pd.Timestamp(int(d["timestamp"]), unit="ms", tz="UTC"),
                        "bs_ratio": buy_vol / total if total > 1e-9 else 0.5,
                    })
                except (KeyError, ValueError, TypeError):
                    pass
            if not rows:
                return
            df = pd.DataFrame(rows).set_index("ts").sort_index()
            self._merge_and_save_simple(TAKER_DIR / f"{symbol}_taker.parquet", df)
        except Exception:
            pass

    def _update_funding(self, symbol: str) -> None:
        """Descarga funding rate histórico."""
        try:
            r = requests.get(
                f"{BASE_URL}/fapi/v1/fundingRate",
                params={"symbol": symbol, "limit": 200},
                timeout=10,
            )
            if r.status_code != 200:
                return
            rows = [
                {
                    "ts":           pd.Timestamp(int(d["fundingTime"]), unit="ms", tz="UTC"),
                    "funding_rate": float(d.get("fundingRate", 0) or 0),
                }
                for d in r.json()
            ]
            if not rows:
                return
            df = pd.DataFrame(rows).set_index("ts").sort_index()
            self._merge_and_save_simple(FUNDING_DIR / f"{symbol}_funding.parquet", df)
        except Exception:
            pass

    def _update_oi(self, symbol: str) -> None:
        """Descarga open interest histórico."""
        try:
            r = requests.get(
                f"{BASE_URL}/futures/data/openInterestHist",
                params={"symbol": symbol, "period": "1h", "limit": 200},
                timeout=10,
            )
            if r.status_code != 200:
                return
            rows = [
                {
                    "ts": pd.Timestamp(int(d["timestamp"]), unit="ms", tz="UTC"),
                    "oi": float(d.get("sumOpenInterest", 0) or 0),
                }
                for d in r.json()
            ]
            if not rows:
                return
            df = pd.DataFrame(rows).set_index("ts").sort_index()
            df["oi_change_pct"] = df["oi"].pct_change().fillna(0) * 100
            self._merge_and_save_simple(OI_DIR / f"{symbol}_oi.parquet", df)
        except Exception:
            pass

    def _merge_and_save_simple(self, path: Path,
                                df_nuevo: pd.DataFrame) -> None:
        """Merge simple (sin ventana deslizante) para datos pequeños."""
        if path.exists():
            try:
                df_prev  = pd.read_parquet(path)
                df_nuevo = pd.concat([df_prev, df_nuevo])
            except Exception:
                pass
        df_nuevo = df_nuevo[~df_nuevo.index.duplicated(keep="last")]
        df_nuevo.sort_index(inplace=True)
        tmp = path.with_suffix(".tmp")
        df_nuevo.to_parquet(tmp, compression="snappy")
        tmp.replace(path)

    # ── Universo ──────────────────────────────────────────────────────────────

    def _update_universe(self, top_n: int) -> list[str]:
        """Actualiza y persiste la lista de pares del universo."""
        try:
            r = requests.get(f"{BASE_URL}/fapi/v1/ticker/24hr", timeout=10)
            if r.status_code != 200:
                return self.get_universe()

            pares = []
            for t in r.json():
                sym = t.get("symbol", "")
                if not sym.endswith("USDT"):
                    continue
                if sym[:-4] in BLACKLIST:
                    continue
                try:
                    precio  = float(t.get("lastPrice",   0) or 0)
                    vol_24h = float(t.get("quoteVolume", 0) or 0)
                except (ValueError, TypeError):
                    continue
                if precio < 0.0005 or precio > 5_000_000:
                    continue
                if vol_24h < 1_000_000:
                    continue
                pares.append((sym, vol_24h))

            pares.sort(key=lambda x: -x[1])
            simbolos = [p[0] for p in pares[:top_n]]

            tmp = UNIVERSE_FILE.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"ts": time.time(), "symbols": simbolos}, f)
            tmp.replace(UNIVERSE_FILE)
            return simbolos

        except Exception as e:
            print(f"[STORE] Error actualizando universo: {e}")
            return self.get_universe()

    # ── Background updater ────────────────────────────────────────────────────

    def start_background_updater(self, interval_s: int = 3600,
                                  top_n: int = 100) -> threading.Thread:
        """
        Lanza un thread daemon que actualiza el historial cada interval_s segundos.
        Retorna el thread.
        """
        def _updater() -> None:
            while not self._stop_event.is_set():
                self._stop_event.wait(timeout=interval_s)
                if self._stop_event.is_set():
                    break
                try:
                    print("[STORE] Actualizacion horaria automatica...")
                    self.update_all(top_n=top_n, verbose=False)
                except Exception as e:
                    print(f"[STORE] Error en actualizacion background: {e}")

        t = threading.Thread(target=_updater,
                             name="market-store-updater", daemon=True)
        t.start()
        print(f"[STORE] Updater background iniciado (cada {interval_s // 3600}h)")
        return t

    def stop_background_updater(self) -> None:
        """Detiene el thread de actualización background."""
        self._stop_event.set()

    # ── Helpers internos ──────────────────────────────────────────────────────

    def _get_last_ts(self, symbol: str, tf: str) -> pd.Timestamp | None:
        """Retorna el timestamp de la última vela guardada.
        Si hay menos de 60 días de historial retorna None para forzar
        descarga completa (evita parquets incompletos de tests)."""
        path = KLINES_DIR / f"{symbol}_{tf}.parquet"
        try:
            if not path.exists():
                return None
            df = pd.read_parquet(path)
            if df.empty:
                return None
            # Si el historial cubre menos de 60 días, forzar re-descarga completa
            min_start = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=60)
            if df.index[0] > min_start:
                return None   # muy poco historial — re-descargar 180d completo
            return df.index[-1]
        except Exception:
            return None

    @staticmethod
    def _tf_to_ms(tf: str) -> int:
        """Convierte timeframe string a milisegundos."""
        return {
            "1m":  60_000,   "3m":   180_000,  "5m":   300_000,
            "15m": 900_000,  "30m": 1_800_000,
            "1h":  3_600_000, "4h": 14_400_000, "1d": 86_400_000,
        }.get(tf, 900_000)

    def _load_last_update(self) -> dict:
        try:
            if LAST_UPD_FILE.exists():
                with open(LAST_UPD_FILE, encoding="utf-8") as f:
                    return json.load(f)
        except Exception:
            pass
        return {}

    def _save_last_update(self) -> None:
        try:
            tmp = LAST_UPD_FILE.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self._last_update, f)
            tmp.replace(LAST_UPD_FILE)
        except Exception:
            pass

    # ── Descarga extendida desde SPOT API ────────────────────────────────────

    def download_spot_extended(
        self,
        symbol      : str,
        interval    : str  = "15m",
        desde_str   : str  = "2020-08-01T00:00:00Z",
        verbose     : bool = True,
    ) -> pd.DataFrame:
        """
        Descarga historial completo de un par desde Binance SPOT API.

        Usa el endpoint público /api/v3/klines (sin auth).
        Guarda en el parquet estándar con max_dias extendido.
        Retorna el DataFrame completo guardado.
        """
        SPOT_LIMIT = 1000    # Binance SPOT max es 1000 (Futures es 1500)
        start_ms   = int(pd.Timestamp(desde_str, tz="UTC").timestamp() * 1000)
        end_ms     = int(time.time() * 1000)
        current_ms = start_ms
        all_klines: list = []
        tf_ms      = self._tf_to_ms(interval)

        if verbose:
            print(f"[STORE] Descargando {symbol} SPOT {interval} "
                  f"desde {desde_str}...")

        while current_ms < end_ms:
            try:
                r = requests.get(
                    f"{BASE_URL_SPOT}/api/v3/klines",
                    params={
                        "symbol":    symbol,
                        "interval":  interval,
                        "startTime": current_ms,
                        "limit":     SPOT_LIMIT,
                    },
                    timeout=15,
                )
                if r.status_code == 429:
                    if verbose:
                        print("  Rate limit — esperando 5s...")
                    time.sleep(5)
                    continue
                if r.status_code != 200:
                    if verbose:
                        print(f"  HTTP {r.status_code} — abortando")
                    break
                batch = r.json()
                if not batch:
                    break

                all_klines.extend(batch)
                current_ms = batch[-1][0] + tf_ms

                if verbose and len(all_klines) % 10_000 < SPOT_LIMIT:
                    n = len(all_klines)
                    dias = n * 15 / 60 / 24 if interval == "15m" else n
                    print(f"  {n:>8,} velas ({dias:>7.1f} días)...")

                if len(batch) < SPOT_LIMIT:
                    break
                time.sleep(RATE_SLEEP)

            except requests.exceptions.RequestException as e:
                if verbose:
                    print(f"  Error de red: {e} — reintentando en 3s...")
                time.sleep(3)
                continue

        if not all_klines:
            if verbose:
                print(f"  Sin datos SPOT para {symbol}")
            return pd.DataFrame()

        df = self._klines_to_df(all_klines)
        # Descartar última vela (posiblemente no cerrada)
        df = df.iloc[:-1]

        if df.empty:
            return pd.DataFrame()

        # Guardar con max_dias extendido
        max_dias = EXTENDED_DIAS.get(symbol, MAX_DIAS)
        path     = KLINES_DIR / f"{symbol}_{interval}.parquet"
        with self._lock:
            self._merge_and_save(path, df, max_dias=max_dias)

        if verbose:
            dias_total = len(df) * 15 / 60 / 24 if interval == "15m" else len(df)
            print(f"  Guardado: {len(df):,} velas ({dias_total:.1f} días)")
            print(f"  Desde: {df.index[0]}")
            print(f"  Hasta: {df.index[-1]}")

        return df

    def status(self) -> dict:
        """Retorna estado actual del store para diagnóstico."""
        pares = self.get_universe()
        archivos_15m = list(KLINES_DIR.glob("*_15m.parquet"))
        archivos_1h  = list(KLINES_DIR.glob("*_1h.parquet"))
        tamaño_mb = sum(
            f.stat().st_size for f in STORE_DIR.rglob("*.parquet")
        ) / 1_048_576
        return {
            "pares_universo": len(pares),
            "archivos_15m":   len(archivos_15m),
            "archivos_1h":    len(archivos_1h),
            "tamanio_mb":     round(tamaño_mb, 1),
            "max_dias":       MAX_DIAS,
            "extended":       dict(EXTENDED_DIAS),
        }


# ── Singleton global ──────────────────────────────────────────────────────────
# Bot y backtester importan get_store() — misma instancia en el mismo proceso.

_store_instance: MarketStore | None = None


def get_store() -> MarketStore:
    """Retorna la instancia singleton del MarketStore."""
    global _store_instance
    if _store_instance is None:
        _store_instance = MarketStore()
    return _store_instance
