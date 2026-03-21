"""
downloader.py — Download Once, Analyze Many Times
==================================================
Descarga historial OHLCV de Binance y lo guarda en disco.
El backtest posterior lee de disco → sin internet → 5 min.

Formato:
  Parquet  si pyarrow está instalado  (más rápido, más pequeño)
  CSV gzip como fallback              (funciona siempre)

Estructura en disco:
  data/history/
  ├── BTC_USDT_4320v_1h.parquet   (o .csv.gz)
  ├── ETH_USDT_4320v_1h.parquet
  └── manifest.json

Uso:
  python trading/downloader.py                     # 200 símbolos × 180 días
  python trading/downloader.py --symbols 50
  python trading/downloader.py --days 90
  python trading/downloader.py --update            # solo los que ya existen
  python trading/downloader.py --symbol MBOX
  python trading/downloader.py --list
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

# UTF-8 en consola Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
from datetime import datetime, timezone
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from data.binance_connector import connect
from scanner.momentum_scanner import _fetch_ohlcv

# ── Constantes ────────────────────────────────────────────────────────────────
DL_SYMBOLS_DEFAULT = 200
DL_DAYS_DEFAULT    = 30
DL_CANDLES         = DL_DAYS_DEFAULT * 24 * 4   # 2880 velas (30d × 96 velas/día en 15m)
DL_TIMEFRAME       = "15m"
DL_BATCH_SIZE      = 20
DL_BATCH_DELAY_S   = 3
DL_RETRY_MAX       = 3

# Directorio de datos — relativo al root del proyecto
_HERE       = os.path.dirname(os.path.abspath(__file__))
_PROJECT    = os.path.dirname(_HERE)
HISTORY_DIR = os.path.join(_PROJECT, "data", "history")

# Detección de pyarrow
try:
    import pyarrow  # noqa: F401
    _PARQUET_OK = True
except ImportError:
    _PARQUET_OK = False


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS DE NOMBRE DE ARCHIVO
# ══════════════════════════════════════════════════════════════════════════════

def _sym_to_filename(symbol: str, candles: int) -> str:
    """'BTC/USDT:USDT' → 'BTC_USDT_4320v_1h'  (sin extensión)."""
    safe = symbol.replace("/", "_").replace(":", "_").replace(".", "_")
    # quitar doble _USDT_USDT → _USDT
    safe = safe.replace("_USDT_USDT", "_USDT")
    return f"{safe}_{candles}v_{DL_TIMEFRAME}"


def _filename_to_sym(stem: str) -> str:
    """Reconstruye el símbolo desde el stem del archivo."""
    # Quitar sufijo  _4320v_1h
    parts = stem.rsplit("_", 2)
    base  = parts[0] if len(parts) == 3 else stem
    # BTC_USDT → BTC/USDT:USDT
    idx = base.find("_USDT")
    if idx == -1:
        return base
    coin = base[:idx]
    return f"{coin}/USDT:USDT"


def _filepath(symbol: str, candles: int) -> str:
    stem = _sym_to_filename(symbol, candles)
    ext  = ".parquet" if _PARQUET_OK else ".csv.gz"
    return os.path.join(HISTORY_DIR, stem + ext)


def _exists(symbol: str, candles: int) -> bool:
    """True si ya hay datos en disco para este símbolo."""
    p = _filepath(symbol, candles)
    # Probar ambas extensiones por si cambió pyarrow
    return os.path.isfile(p) or \
           os.path.isfile(p.replace(".parquet", ".csv.gz")) or \
           os.path.isfile(p.replace(".csv.gz", ".parquet"))


# ══════════════════════════════════════════════════════════════════════════════
# MANIFEST
# ══════════════════════════════════════════════════════════════════════════════

def _manifest_path() -> str:
    return os.path.join(HISTORY_DIR, "manifest.json")


def _load_manifest() -> dict:
    mp = _manifest_path()
    if os.path.isfile(mp):
        try:
            with open(mp, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"symbols": {}, "created_at": None, "updated_at": None}


def _save_manifest(manifest: dict) -> None:
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    if manifest["created_at"] is None:
        manifest["created_at"] = manifest["updated_at"]
    os.makedirs(HISTORY_DIR, exist_ok=True)
    with open(_manifest_path(), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)


# ══════════════════════════════════════════════════════════════════════════════
# GUARDAR / LEER
# ══════════════════════════════════════════════════════════════════════════════

def _save_df(df: pd.DataFrame, symbol: str, candles: int) -> str:
    """Guarda el DataFrame en disco. Retorna la ruta."""
    os.makedirs(HISTORY_DIR, exist_ok=True)
    path = _filepath(symbol, candles)
    if _PARQUET_OK:
        df.to_parquet(path, index=True)
    else:
        df.to_csv(path, index=True, compression="gzip")
    return path


def load_from_disk(symbol: str, candles: int) -> Optional[pd.DataFrame]:
    """
    Carga datos desde disco.
    Prueba parquet primero, luego csv.gz.
    Retorna None si no existen datos.
    """
    stem = _sym_to_filename(symbol, candles)
    for ext in (".parquet", ".csv.gz"):
        path = os.path.join(HISTORY_DIR, stem + ext)
        if os.path.isfile(path):
            try:
                if ext == ".parquet":
                    return pd.read_parquet(path)
                else:
                    return pd.read_csv(path, index_col=0,
                                       compression="gzip", parse_dates=True)
            except Exception:
                pass
    return None


# ══════════════════════════════════════════════════════════════════════════════
# DESCARGA DE UN SÍMBOLO
# ══════════════════════════════════════════════════════════════════════════════

def download_symbol(
    exchange,
    symbol  : str,
    candles : int = DL_CANDLES,
    retries : int = DL_RETRY_MAX,
) -> Optional[pd.DataFrame]:
    """
    Descarga historial OHLCV para un símbolo y lo guarda en disco.
    Retorna el DataFrame o None si falla.
    """
    for attempt in range(1, retries + 1):
        try:
            df = _fetch_ohlcv(exchange, symbol, limit=candles)
            if df is None or len(df) < 30:
                return None
            _save_df(df, symbol, candles)
            return df
        except KeyboardInterrupt:
            raise
        except Exception as e:
            if attempt < retries:
                time.sleep(2 ** attempt)   # backoff: 2s, 4s
            else:
                raise e
    return None


# ══════════════════════════════════════════════════════════════════════════════
# DESCARGA MASIVA
# ══════════════════════════════════════════════════════════════════════════════

def _get_top_symbols(exchange, n: int) -> list[str]:
    """Top N futuros USDT por volumen 24h."""
    try:
        tickers = exchange.fetch_tickers(params={"type": "future"})
        usdt = {
            s: t for s, t in tickers.items()
            if "USDT" in s and float(t.get("quoteVolume") or 0) > 500_000
        }
        return [
            s for s, _ in sorted(
                usdt.items(),
                key=lambda x: float(x[1].get("quoteVolume") or 0),
                reverse=True,
            )[:n]
        ]
    except Exception as e:
        print(f"  ⚠️  Error obteniendo tickers: {e}")
        return []


def _extra_symbols() -> list[str]:
    return [
        "VANRY/USDT:USDT", "MBOX/USDT:USDT", "DEGO/USDT:USDT",
        "ANIME/USDT:USDT", "REZ/USDT:USDT",
    ]


def download_all(
    n_symbols    : int  = DL_SYMBOLS_DEFAULT,
    days         : int  = DL_DAYS_DEFAULT,
    skip_existing: bool = True,
    update_only  : bool = False,
) -> None:
    """
    Descarga masiva de historial.
    skip_existing=True → no re-descarga lo que ya está en disco.
    update_only=True   → solo descarga símbolos ya presentes en disco.
    """
    candles = days * 24 * 4   # 15m: 4 velas por hora

    print(f"\n  ╔══════════════════════════════════════════════════╗")
    print(f"  ║     DOWNLOADER — Download Once, Analyze Many    ║")
    print(f"  ╚══════════════════════════════════════════════════╝")
    print(f"  Formato : {'Parquet' if _PARQUET_OK else 'CSV gzip'}")
    print(f"  Destino : {HISTORY_DIR}")
    print(f"  {days} días × 96 velas/día (15m) = {candles} velas/símbolo\n")

    exchange = connect()

    if update_only:
        symbols = get_symbols_from_disk()
        if not symbols:
            print("  ⚠️  No hay datos en disco para actualizar.")
            return
        print(f"  Modo UPDATE — {len(symbols)} símbolos en disco\n")
    else:
        print("  Obteniendo lista de símbolos...", end="", flush=True)
        symbols = _get_top_symbols(exchange, n_symbols)
        for s in _extra_symbols():
            if s not in symbols:
                symbols.append(s)
        print(f" {len(symbols)} símbolos\n")

    manifest = _load_manifest()
    ok = err = skip = 0
    t0 = time.time()

    for i, sym in enumerate(symbols, 1):
        label = sym.replace("/USDT:USDT", "").replace("/USDT", "")

        if skip_existing and _exists(sym, candles):
            skip += 1
            print(f"  [{i:>3}/{len(symbols)}] {label:<12} 💾 ya existe")
            continue

        print(f"  [{i:>3}/{len(symbols)}] {label:<12}", end=" ", flush=True)
        try:
            df = download_symbol(exchange, sym, candles)
            if df is not None:
                manifest["symbols"][sym] = {
                    "candles"   : len(df),
                    "days"      : days,
                    "timeframe" : DL_TIMEFRAME,
                    "file"      : os.path.basename(_filepath(sym, candles)),
                    "downloaded": datetime.now(timezone.utc).isoformat(),
                }
                _save_manifest(manifest)
                ok += 1
                print(f"✅ {len(df)} velas")
            else:
                err += 1
                print("⚠️  datos insuficientes")
        except KeyboardInterrupt:
            print(f"\n  Interrumpido en {sym}")
            break
        except Exception as e:
            err += 1
            print(f"❌ {str(e)[:60]}")

        # Pausa entre batches
        if i % DL_BATCH_SIZE == 0 and i < len(symbols):
            elapsed = time.time() - t0
            remaining = (elapsed / i) * (len(symbols) - i)
            print(f"\n  Pausa {DL_BATCH_DELAY_S}s... "
                  f"(~{remaining/60:.0f} min restantes)\n")
            time.sleep(DL_BATCH_DELAY_S)

    elapsed = time.time() - t0
    print(f"\n  {'─'*50}")
    print(f"  ✅ Descargados : {ok}")
    print(f"  💾 Ya existían : {skip}")
    print(f"  ❌ Errores     : {err}")
    print(f"  ⏱  Tiempo      : {elapsed/60:.1f} min")
    print(f"  📁 Directorio  : {HISTORY_DIR}\n")


# ══════════════════════════════════════════════════════════════════════════════
# UTILIDADES DE CONSULTA
# ══════════════════════════════════════════════════════════════════════════════

def get_symbols_from_disk() -> list[str]:
    """Lista de símbolos disponibles en disco."""
    if not os.path.isdir(HISTORY_DIR):
        return []
    syms = []
    for fn in sorted(os.listdir(HISTORY_DIR)):
        if fn.endswith((".parquet", ".csv.gz")) and fn != "manifest.json":
            stem = fn.replace(".parquet", "").replace(".csv.gz", "")
            sym  = _filename_to_sym(stem)
            syms.append(sym)
    return syms


def list_downloaded() -> None:
    """Muestra los símbolos descargados con su info."""
    manifest = _load_manifest()
    syms     = get_symbols_from_disk()

    if not syms:
        print("\n  ⚠️  No hay datos en disco.")
        print(f"  Ejecuta: python trading/downloader.py --symbols 50\n")
        return

    print(f"\n  📁 Datos en disco: {HISTORY_DIR}")
    print(f"  {'─'*60}")
    print(f"  {'Símbolo':<20} {'Velas':>6} {'Días':>5} {'Descargado'}")
    print(f"  {'─'*60}")

    total_mb = 0.0
    for sym in syms:
        info = manifest.get("symbols", {}).get(sym, {})
        velas   = info.get("candles", "?")
        dias    = info.get("days", "?")
        fecha   = info.get("downloaded", "?")[:10] if info.get("downloaded") else "?"
        # tamaño del archivo
        fp = _filepath(sym, velas if isinstance(velas, int) else 4320)
        size_mb = os.path.getsize(fp) / 1024 / 1024 if os.path.isfile(fp) else 0.0
        total_mb += size_mb
        label = sym.replace("/USDT:USDT", "")
        print(f"  {label:<20} {velas:>6} {str(dias):>5}  {fecha}  ({size_mb:.1f}MB)")

    print(f"  {'─'*60}")
    print(f"  Total: {len(syms)} símbolos  |  {total_mb:.1f} MB en disco\n")

    if manifest.get("updated_at"):
        print(f"  Última actualización: {manifest['updated_at'][:19]}\n")


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Downloader — Descarga historial OHLCV a disco"
    )
    parser.add_argument(
        "--symbols", type=int, default=DL_SYMBOLS_DEFAULT,
        help=f"Top N símbolos (default: {DL_SYMBOLS_DEFAULT})",
    )
    parser.add_argument(
        "--days", type=int, default=DL_DAYS_DEFAULT,
        help=f"Días de historial (default: {DL_DAYS_DEFAULT})",
    )
    parser.add_argument(
        "--symbol", type=str, default=None,
        help="Símbolo específico (ej: MBOX o MBOX/USDT:USDT)",
    )
    parser.add_argument(
        "--update", action="store_true",
        help="Solo re-descargar los símbolos ya presentes en disco",
    )
    parser.add_argument(
        "--list", action="store_true",
        help="Mostrar los símbolos descargados en disco",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Forzar re-descarga aunque ya existan los datos",
    )
    args = parser.parse_args()

    if args.list:
        list_downloaded()
        sys.exit(0)

    if args.symbol:
        sym = args.symbol.upper()
        if "/" not in sym:
            sym = sym + "/USDT:USDT"
        candles = args.days * 24 * 4   # 15m: 4 velas por hora
        print(f"\n  Descargando {sym}  ({candles} velas @ 15m)...")
        ex = connect()
        try:
            df = download_symbol(ex, sym, candles)
            if df is not None:
                print(f"  ✅ {len(df)} velas guardadas → {_filepath(sym, candles)}")
                m = _load_manifest()
                m["symbols"][sym] = {
                    "candles"   : len(df),
                    "days"      : args.days,
                    "timeframe" : DL_TIMEFRAME,
                    "file"      : os.path.basename(_filepath(sym, candles)),
                    "downloaded": datetime.now(timezone.utc).isoformat(),
                }
                _save_manifest(m)
            else:
                print("  ❌ Sin datos suficientes")
        except Exception as e:
            print(f"  ❌ Error: {e}")
        sys.exit(0)

    download_all(
        n_symbols    = args.symbols,
        days         = args.days,
        skip_existing= not args.force,
        update_only  = args.update,
    )
