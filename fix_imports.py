#!/usr/bin/env python3
"""
fix_imports.py
==============
Actualiza todas las referencias a rutas de archivos que cambian
después de ejecutar reorganizar_proyecto.py

Ejecutar desde: .../bot ecuacion/crypto_dynamic_model/
    python fix_imports.py

Modo dry-run (solo muestra cambios sin aplicarlos):
    python fix_imports.py --dry-run
"""

import re
import pathlib
import sys
from datetime import datetime

ROOT     = pathlib.Path(__file__).parent.resolve()
PKG      = ROOT / "crypto_dynamic_model"
DRY_RUN  = "--dry-run" in sys.argv

CAMBIOS_APLICADOS = []
CAMBIOS_PENDIENTES = []


def patch_file(ruta_rel: str, sustituciones: list[tuple[str, str, str]]):
    """
    Aplica sustituciones regex a un archivo.
    sustituciones: lista de (patron, reemplazo, descripcion)
    """
    ruta = ROOT / ruta_rel
    if not ruta.exists():
        print(f"  ⚠  No existe: {ruta_rel}")
        return

    original = ruta.read_text(encoding="utf-8", errors="replace")
    modificado = original
    cambios_en_archivo = []

    for patron, reemplazo, desc in sustituciones:
        nuevo = re.sub(patron, reemplazo, modificado)
        if nuevo != modificado:
            cambios_en_archivo.append(desc)
            modificado = nuevo

    if cambios_en_archivo:
        if DRY_RUN:
            print(f"  [DRY] {ruta_rel}:")
            for c in cambios_en_archivo:
                print(f"        → {c}")
            CAMBIOS_PENDIENTES.extend([(ruta_rel, c) for c in cambios_en_archivo])
        else:
            # Backup del archivo original
            bak = ruta.with_suffix(ruta.suffix + ".bak_imports")
            bak.write_text(original, encoding="utf-8")
            ruta.write_text(modificado, encoding="utf-8")
            print(f"  ✓  {ruta_rel} ({len(cambios_en_archivo)} cambios)")
            for c in cambios_en_archivo:
                print(f"     → {c}")
            CAMBIOS_APLICADOS.extend([(ruta_rel, c) for c in cambios_en_archivo])
    else:
        print(f"  -  {ruta_rel} (sin cambios necesarios)")


# ─────────────────────────────────────────────────────────────────────────────
# REGLAS DE SUSTITUCIÓN
# ─────────────────────────────────────────────────────────────────────────────

# El cambio MÁS CRÍTICO: calibration.json → config/calibration.json
# Afecta: momentum_scanner.py, risk_engine.py, paper_trader.py,
#         historical_mode.py, calibrator.py, synthetic_test.py, main.py, main_unified.py

PATRON_CALIB_OPEN = (
    r'open\s*\(\s*["\']calibration\.json["\']\s*\)',
    'open("config/calibration.json")',
    'open("calibration.json") → open("config/calibration.json")'
)

PATRON_CALIB_PATH = (
    r'["\']calibration\.json["\']',
    '"config/calibration.json"',
    '"calibration.json" → "config/calibration.json"'
)

# paper_trades.csv → results/trades/paper_trades.csv
PATRON_PAPER_TRADES = (
    r'["\']paper_trades\.csv["\']',
    '"results/trades/paper_trades.csv"',
    '"paper_trades.csv" → "results/trades/paper_trades.csv"'
)

# trades_log.jsonl → results/trades/trades_log.jsonl
PATRON_TRADES_LOG = (
    r'["\']trades_log\.jsonl["\']',
    '"results/trades/trades_log.jsonl"',
    '"trades_log.jsonl" → "results/trades/trades_log.jsonl"'
)

# scan_history.csv → data/scan_history/scan_history.csv
PATRON_SCAN_HIST = (
    r'["\']scan_history\.csv["\']',
    '"data/scan_history/scan_history.csv"',
    '"scan_history.csv" → "data/scan_history/scan_history.csv"'
)

# basket_state.json → data/basket_state.json (ya estaba en data/)
# session_config.json → data/session_config.json (ya estaba en data/)

# synthetic_test.py si se referencia desde main_unified.py
PATRON_SYNTH_TEST = (
    r'["\']synthetic_test\.py["\']',
    '"crypto_dynamic_model/tests/synthetic_test.py"',
    '"synthetic_test.py" → "crypto_dynamic_model/tests/synthetic_test.py"'
)

# ─────────────────────────────────────────────────────────────────────────────
# ARCHIVOS A PARCHEAR
# ─────────────────────────────────────────────────────────────────────────────

def parchear_todos():
    print("\n[IMPORTS] Actualizando referencias a rutas de archivos...\n")

    # ── main_unified.py (raíz outer) ──────────────────────────────────────────
    patch_file("main_unified.py", [
        PATRON_CALIB_OPEN,
        PATRON_PAPER_TRADES,
        PATRON_TRADES_LOG,
        PATRON_SCAN_HIST,
        PATRON_SYNTH_TEST,
    ])

    # ── main.py (inner pkg) ───────────────────────────────────────────────────
    patch_file("crypto_dynamic_model/main.py", [
        PATRON_CALIB_OPEN,
        PATRON_PAPER_TRADES,
        PATRON_TRADES_LOG,
        PATRON_SCAN_HIST,
        PATRON_SYNTH_TEST,
    ])

    # ── scanner/momentum_scanner.py ───────────────────────────────────────────
    patch_file("crypto_dynamic_model/scanner/momentum_scanner.py", [
        PATRON_CALIB_OPEN,
        PATRON_CALIB_PATH,
        PATRON_SCAN_HIST,
    ])

    # ── scanner/historical_mode.py ────────────────────────────────────────────
    patch_file("crypto_dynamic_model/scanner/historical_mode.py", [
        PATRON_CALIB_OPEN,
        PATRON_CALIB_PATH,
        PATRON_SCAN_HIST,
    ])

    # ── scanner/live_mode.py ──────────────────────────────────────────────────
    patch_file("crypto_dynamic_model/scanner/live_mode.py", [
        PATRON_CALIB_OPEN,
        PATRON_CALIB_PATH,
        PATRON_PAPER_TRADES,
        PATRON_TRADES_LOG,
        PATRON_SCAN_HIST,
    ])

    # ── trading/risk_engine.py ────────────────────────────────────────────────
    patch_file("crypto_dynamic_model/trading/risk_engine.py", [
        PATRON_CALIB_OPEN,
        PATRON_CALIB_PATH,
    ])

    # ── trading/paper_trader.py ───────────────────────────────────────────────
    patch_file("crypto_dynamic_model/trading/paper_trader.py", [
        PATRON_CALIB_OPEN,
        PATRON_CALIB_PATH,
        PATRON_PAPER_TRADES,
        PATRON_TRADES_LOG,
    ])

    # ── trading/trade_logger.py ───────────────────────────────────────────────
    patch_file("crypto_dynamic_model/trading/trade_logger.py", [
        PATRON_PAPER_TRADES,
        PATRON_TRADES_LOG,
    ])

    # ── trading/backtester.py ─────────────────────────────────────────────────
    patch_file("crypto_dynamic_model/trading/backtester.py", [
        PATRON_CALIB_OPEN,
        PATRON_CALIB_PATH,
        PATRON_PAPER_TRADES,
    ])

    # ── trading/backtest_full.py ──────────────────────────────────────────────
    patch_file("crypto_dynamic_model/trading/backtest_full.py", [
        PATRON_CALIB_OPEN,
        PATRON_CALIB_PATH,
        PATRON_PAPER_TRADES,
    ])

    # ── trading/binance_backtester.py ─────────────────────────────────────────
    patch_file("crypto_dynamic_model/trading/binance_backtester.py", [
        PATRON_CALIB_OPEN,
        PATRON_CALIB_PATH,
    ])

    # ── trading/binance_calibrator.py ─────────────────────────────────────────
    patch_file("crypto_dynamic_model/trading/binance_calibrator.py", [
        PATRON_CALIB_OPEN,
        PATRON_CALIB_PATH,
    ])

    # ── trading/stats_engine.py ───────────────────────────────────────────────
    patch_file("crypto_dynamic_model/trading/stats_engine.py", [
        PATRON_CALIB_OPEN,
        PATRON_CALIB_PATH,
        PATRON_PAPER_TRADES,
    ])

    # ── trading/kelly_optimizer.py ────────────────────────────────────────────
    patch_file("crypto_dynamic_model/trading/kelly_optimizer.py", [
        PATRON_CALIB_OPEN,
        PATRON_CALIB_PATH,
    ])

    # ── trading/leverage_optimizer.py ────────────────────────────────────────
    patch_file("crypto_dynamic_model/trading/leverage_optimizer.py", [
        PATRON_CALIB_OPEN,
        PATRON_CALIB_PATH,
    ])

    # ── trading/macro_filter.py ───────────────────────────────────────────────
    patch_file("crypto_dynamic_model/trading/macro_filter.py", [
        PATRON_CALIB_OPEN,
        PATRON_CALIB_PATH,
    ])

    # ── trading/harvest_cycle.py ──────────────────────────────────────────────
    patch_file("crypto_dynamic_model/trading/harvest_cycle.py", [
        PATRON_CALIB_OPEN,
        PATRON_CALIB_PATH,
    ])

    # ── config/calibrator.py (movido desde raíz) ──────────────────────────────
    patch_file("config/calibrator.py", [
        (
            r'["\']calibration\.json["\']',
            '"config/calibration.json"',
            '"calibration.json" → "config/calibration.json" en calibrator.py'
        ),
        (
            r'["\']calibration_backup_',
            '"config/calibration_backup/calibration_backup_',
            'ruta de backup → config/calibration_backup/'
        ),
    ])

    # ── tests/synthetic_test.py ───────────────────────────────────────────────
    patch_file("crypto_dynamic_model/tests/synthetic_test.py", [
        PATRON_CALIB_OPEN,
        PATRON_CALIB_PATH,
        (
            r'["\']calibration_backup_',
            '"config/calibration_backup/calibration_backup_',
            'backup path en synthetic_test → config/calibration_backup/'
        ),
        PATRON_PAPER_TRADES,
        PATRON_SCAN_HIST,
    ])

    # ── run_backtest_full.py (si existe) ─────────────────────────────────────
    patch_file("crypto_dynamic_model/run_backtest_full.py", [
        PATRON_CALIB_OPEN,
        PATRON_CALIB_PATH,
        PATRON_PAPER_TRADES,
    ])

    # ── analysis/jenkins_parabolic.py ────────────────────────────────────────
    patch_file("crypto_dynamic_model/analysis/jenkins_parabolic.py", [
        PATRON_CALIB_OPEN,
        PATRON_CALIB_PATH,
    ])

    # ── analysis/jens_score.py ────────────────────────────────────────────────
    patch_file("crypto_dynamic_model/analysis/jens_score.py", [
        PATRON_CALIB_OPEN,
        PATRON_CALIB_PATH,
    ])

    # ── training/* ────────────────────────────────────────────────────────────
    for train_py in (ROOT / "crypto_dynamic_model" / "training").glob("*.py"):
        patch_file(f"crypto_dynamic_model/training/{train_py.name}", [
            PATRON_CALIB_OPEN,
            PATRON_CALIB_PATH,
        ])

    # ── historical_bootstrap.py (movido a scanner/) ───────────────────────────
    patch_file("crypto_dynamic_model/scanner/historical_bootstrap.py", [
        PATRON_CALIB_OPEN,
        PATRON_CALIB_PATH,
        PATRON_PAPER_TRADES,
        PATRON_SCAN_HIST,
    ])


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    modo = "DRY-RUN (sin cambios)" if DRY_RUN else "APLICANDO CAMBIOS"
    print("=" * 60)
    print(f"  FIX IMPORTS — {modo}")
    print("=" * 60)

    if not DRY_RUN:
        print("\nATENCION: Se crearan archivos .bak_imports para cada archivo modificado.")
        ok = input("¿Continuar? [s/N]: ").strip().lower()
        if ok != "s":
            print("Cancelado.")
            sys.exit(0)

    parchear_todos()

    print("\n" + "=" * 60)
    if DRY_RUN:
        print(f"TOTAL: {len(CAMBIOS_PENDIENTES)} cambios pendientes (modo dry-run)")
        print("Ejecuta sin --dry-run para aplicarlos.")
    else:
        print(f"TOTAL: {len(CAMBIOS_APLICADOS)} cambios aplicados")
        print("Archivos .bak_imports creados como respaldo.")
        print("\nSIGUIENTE PASO:")
        print("  python crypto_dynamic_model/tests/synthetic_test.py")
        print("  → debe dar 13/15 PASS")
    print("=" * 60)
