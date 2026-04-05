"""
run_single_pair.py
==================
Script de conveniencia para ejecutar el backtest histórico con UN solo par
(o una lista pequeña), útil para validar antes de escalar por la secuencia
de Fibonacci: 1→2→3→5→8→13→21→34→55 pares.

Uso rápido:
    # Desde la carpeta outer crypto_dynamic_model/
    python crypto_dynamic_model/run_single_pair.py

    # Con par y opciones personalizadas
    python crypto_dynamic_model/run_single_pair.py --symbols PAXGUSDT --dias 90
    python crypto_dynamic_model/run_single_pair.py --symbols PAXGUSDT,XAGUSDT --dias 60

    # Usar niveles Fibonacci predefinidos
    python crypto_dynamic_model/run_single_pair.py --nivel 5 --dias 90
    python crypto_dynamic_model/run_single_pair.py --nivel 8 --dias 90

Criterios de aprobación Fibonacci (dinámicos):
    RR     ≥ 1.43×                    (siempre)
    Trades ≥ 20                       (siempre)
    Expect ≥ $0.00                    (siempre)
    PnL    ≥ 0%                       (siempre)
    WR     ≥ (1/(1+RR)) × 1.20       (dinámico según RR real)

Ejemplos WR mínimo:
    RR=1.43 → break-even 41.1% → WR_min=49.3%
    RR=2.15 → break-even 31.7% → WR_min=38.0%
    RR=3.00 → break-even 25.0% → WR_min=30.0%

El script guarda fibonacci_tracking.json automáticamente.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Forzar UTF-8 en terminales Windows (cp1252 no soporta caracteres de caja)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ── Path setup ──────────────────────────────────────────────────────────────────
_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from scanner.historical_mode import main_historico

# ── Secuencia Fibonacci — pares seleccionados por WW (calibration.json, n≥500) ──
FIBONACCI_LEVELS: dict[int, list[str]] = {
    1: ["PAXGUSDT"],                                        # WW=0.706, n=1706
    2: ["PAXGUSDT", "XAGUSDT"],                             # +WW=0.708, n=1105
    3: ["PAXGUSDT", "XAGUSDT", "VVVUSDT"],                  # +WW=0.708, n=1276
    5: ["PAXGUSDT", "XAGUSDT", "VVVUSDT",
        "ALGOUSDT", "EPTUSDT"],                             # +WW≥0.68
    8: ["PAXGUSDT", "XAGUSDT", "VVVUSDT",
        "ALGOUSDT", "EPTUSDT",
        "PIPPINUSDT",                                       # WW=0.729, n=1353
        "ADAUSDT",                                          # WW=0.676, n=1033
        "HBARUSDT"],                                        # WW=0.676, n=1120
    13: ["PAXGUSDT", "XAGUSDT", "VVVUSDT",
         "ALGOUSDT", "EPTUSDT",
         "PIPPINUSDT", "ADAUSDT", "HBARUSDT",
         "AIOTUSDT",                                        # WW=0.658, n=1063
         "DOTUSDT",                                         # WW=0.669, n=1038
         "GALAUSDT",                                        # WW=0.675, n=1039
         "CRVUSDT",                                         # WW=0.679, n=1189
         "HYPEUSDT"],                                       # WW=0.623, n=1099
    21: None,   # se define después de aprobar nivel 13
}


def verificar_disponibilidad(symbols: list[str]) -> list[str]:
    """Comprueba qué pares están disponibles (universe.json o parquets en disco)."""
    try:
        from data.market_store import get_store, KLINES_DIR
        store   = get_store()
        universo = set(store.get_universe())

        # Fallback: si universe.json expiró (TTL 2h), leer parquets directamente
        if not universo and KLINES_DIR.exists():
            universo = {
                f.stem.replace("_15m", "")
                for f in KLINES_DIR.glob("*_15m.parquet")
            }

        disponibles = [s for s in symbols if s in universo]
        faltantes   = [s for s in symbols if s not in universo]
        if faltantes:
            print(f"\n  AVISO: Estos pares NO tienen parquet en disco: {faltantes}")
            print(f"  Solo se simulará con: {disponibles}\n")
        return disponibles
    except Exception as exc:
        print(f"  No se pudo verificar el MarketStore: {exc}")
        return symbols


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backtest histórico de par único (validación Fibonacci)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--symbols", type=str, default="PAXGUSDT",
        help="Pares separados por coma (def: PAXGUSDT)"
    )
    parser.add_argument(
        "--dias", type=int, default=90,
        help="Días a simular (def: 90)"
    )
    parser.add_argument(
        "--capital", type=float, default=1000.0,
        help="Capital inicial USDT (def: 1000)"
    )
    parser.add_argument(
        "--display_cada", type=int, default=50,
        help="Imprimir progreso cada N ticks (def: 50, menor=más verboso)"
    )
    niveles_disponibles = [n for n, v in FIBONACCI_LEVELS.items() if v is not None]
    parser.add_argument(
        "--nivel", type=int, default=None,
        choices=niveles_disponibles,
        help=f"Usar secuencia Fibonacci predefinida ({'/'.join(str(n) for n in niveles_disponibles)})"
    )
    parser.add_argument(
        "--verificar", action="store_true",
        help="Verificar disponibilidad de pares en MarketStore antes de simular"
    )
    args = parser.parse_args()

    # Determinar lista de símbolos
    if args.nivel is not None:
        symbols = FIBONACCI_LEVELS.get(args.nivel)
        if not symbols:
            print(f"ERROR: Nivel {args.nivel} no tiene pares definidos aún.")
            sys.exit(1)
        print(f"\n  Secuencia Fibonacci Nivel {args.nivel} ({len(symbols)} pares): {symbols}")
    else:
        symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]

    if not symbols:
        print("ERROR: No se especificaron símbolos válidos.")
        sys.exit(1)

    # Verificar disponibilidad si se solicitó
    if args.verificar:
        symbols = verificar_disponibilidad(symbols)
        if not symbols:
            print("ERROR: Ningún par disponible en el MarketStore.")
            sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  BACKTEST FIBONACCI — {len(symbols)} par(es)")
    print(f"  Símbolos : {', '.join(symbols)}")
    print(f"  Días     : {args.dias}")
    print(f"  Capital  : ${args.capital:,.2f}")
    print(f"{'='*60}\n")

    result = main_historico(
        dias           = args.dias,
        top_n          = len(symbols),
        capital        = args.capital,
        display_cada   = args.display_cada,
        symbols_filter = symbols,
    )

    # Resumen final
    if result:
        print(f"\n{'='*60}")
        print(f"  RESULTADO: PnL={result.get('pnl_pct', 0):.2f}%  "
              f"WR={result.get('win_rate', 0):.1f}%  "
              f"Trades={result.get('trades', 0)}")
        fib = result.get("fibonacci")
        if fib is not None:
            fib_ok = fib.get("aprobado", False)
            estado = "APRUEBA" if fib_ok else "NO APRUEBA"
            sig    = fib.get("siguiente_nivel", "?")
            print(f"  FIBONACCI: {estado} → {'escalar a ' + str(sig) + ' pares' if fib_ok else 'revisar parámetros'}")
        print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
