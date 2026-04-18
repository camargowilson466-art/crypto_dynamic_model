#!/usr/bin/env python3
"""
reorganizar_proyecto.py
=======================
Ejecutar UNA SOLA VEZ desde la carpeta del proyecto:
    cd "...bot ecuacion/crypto_dynamic_model"
    python reorganizar_proyecto.py

Crea un backup completo antes de mover cualquier cosa.
NO elimina archivos — los candidatos a eliminar se listan pero no se borran.
"""

import os
import shutil
import pathlib
import glob
from datetime import datetime

# ─────────────────────────────────────────────────────────────────────────────
# RAIZ DEL PROYECTO
# Debe ejecutarse desde: .../bot ecuacion/crypto_dynamic_model/
# ─────────────────────────────────────────────────────────────────────────────
ROOT = pathlib.Path(__file__).parent.resolve()
PKG  = ROOT / "crypto_dynamic_model"   # paquete Python interno

BACKUP_DIR = ROOT / f"_backup_reorganizacion_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

MOVIMIENTOS_OK  = []
MOVIMIENTOS_ERR = []
CANDIDATOS_BORRAR = []


# ─────────────────────────────────────────────────────────────────────────────
# UTILIDADES
# ─────────────────────────────────────────────────────────────────────────────

def backup_completo():
    print(f"\n[1/6] Creando backup en {BACKUP_DIR.name}/...")
    shutil.copytree(
        ROOT, BACKUP_DIR,
        ignore=shutil.ignore_patterns(
            "__pycache__", "*.pyc", "*.pyo",
            "_backup_*",
            # excluir carpetas de datos grandes del backup
            "backtester_cache", "pipeline_b_cache", "market_data"
        )
    )
    print(f"      Backup creado ✓  ({BACKUP_DIR})")


def crear_estructura():
    print("\n[2/6] Creando estructura de carpetas...")
    carpetas = [
        "config",
        "config/calibration_backup",
        "data",
        "data/market_data",
        "data/scan_history",
        "results",
        "results/simulation_results",
        "results/trades",
        "results/reports",
        "logs",
        "docs",
        # El paquete Python ya tiene sus subcarpetas; solo asegurar estas:
        "crypto_dynamic_model/scanner",
        "crypto_dynamic_model/trading",
        "crypto_dynamic_model/model",
        "crypto_dynamic_model/tests",
        "crypto_dynamic_model/analysis",
        "crypto_dynamic_model/features",
        "crypto_dynamic_model/training",
        "crypto_dynamic_model/visualization",
        "crypto_dynamic_model/data",
    ]
    for c in carpetas:
        p = ROOT / c
        p.mkdir(parents=True, exist_ok=True)
        # Crear __init__.py para paquetes Python
        if c.startswith("crypto_dynamic_model/") and not (p / "__init__.py").exists():
            (p / "__init__.py").write_text("", encoding="utf-8")
    print(f"      {len(carpetas)} carpetas aseguradas ✓")


def mover(origen_rel, destino_rel, descripcion=""):
    """Mueve un archivo relativo a ROOT. Reporta resultado."""
    origen   = ROOT / origen_rel
    destino  = ROOT / destino_rel

    if not origen.exists():
        MOVIMIENTOS_ERR.append(f"NO EXISTE: {origen_rel}")
        print(f"  ⚠  NO EXISTE: {origen_rel}")
        return False

    # Si destino es directorio, añadir nombre de archivo
    if destino.is_dir() or (not destino.suffix and not destino.exists() and
                             destino_rel.endswith("/")):
        destino = destino / origen.name

    if destino.exists():
        MOVIMIENTOS_ERR.append(f"YA EXISTE EN DESTINO: {destino_rel}")
        print(f"  ⚠  YA EXISTE: {destino_rel} — omitido")
        return False

    destino.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(origen), str(destino))
    msg = f"  ✓  {origen_rel}  →  {destino_rel}"
    if descripcion:
        msg += f"  [{descripcion}]"
    MOVIMIENTOS_OK.append(msg)
    print(msg)
    return True


def mover_glob(patron_rel, destino_dir_rel, descripcion=""):
    """Mueve todos los archivos que coincidan con el patron glob."""
    patron  = str(ROOT / patron_rel)
    destino = ROOT / destino_dir_rel
    destino.mkdir(parents=True, exist_ok=True)
    archivos = glob.glob(patron)
    if not archivos:
        print(f"  ⚠  Sin coincidencias para: {patron_rel}")
        return
    for arch in archivos:
        p = pathlib.Path(arch)
        dest_file = destino / p.name
        if dest_file.exists():
            MOVIMIENTOS_ERR.append(f"YA EXISTE: {destino_dir_rel}/{p.name}")
            continue
        shutil.move(arch, str(dest_file))
        MOVIMIENTOS_OK.append(f"  ✓  {p.name}  →  {destino_dir_rel}/")
    print(f"  ✓  {len(archivos)} archivos → {destino_dir_rel}/  [{descripcion}]")


def registrar_candidato(ruta_rel, motivo):
    CANDIDATOS_BORRAR.append((str(ruta_rel), motivo))


# ─────────────────────────────────────────────────────────────────────────────
# PASO 1 — ARCHIVOS SUELTOS EN LA RAÍZ OUTER (crypto_dynamic_model/)
# ─────────────────────────────────────────────────────────────────────────────

def mover_raiz_outer():
    print("\n[3/6] Moviendo archivos sueltos de la raíz outer...")

    # ── CONFIG ────────────────────────────────────────────────────────────────
    # calibration.json OUTER (13 KB) = producción — es el que usa main_unified.py
    mover("calibration.json",
          "config/calibration.json",
          "config PRODUCCION outer")

    mover("calibration_backup_20260331_073657.json",
          "config/calibration_backup/calibration_backup_20260331_073657.json",
          "backup config outer")

    # ── SCRIPTS UTILITARIOS ───────────────────────────────────────────────────
    mover("calibrator.py",
          "config/calibrator.py",
          "script de calibracion manual")

    mover("populate_store.py",
          "crypto_dynamic_model/data/populate_store.py",
          "utilidad de datos")

    mover("test_store.py",
          "crypto_dynamic_model/tests/test_store.py",
          "test del market store")

    mover("historical_bootstrap.py",
          "crypto_dynamic_model/scanner/historical_bootstrap.py",
          "bootstrap historico")

    # ── DATOS / RESULTADOS ────────────────────────────────────────────────────
    mover("scan_history.csv",
          "data/scan_history/scan_history_outer.csv",
          "historial de scans outer")

    mover("paper_trades.csv",
          "results/trades/paper_trades_outer.csv",
          "trades paper trading outer (PRODUCCION)")

    mover("trades_log.jsonl",
          "results/trades/trades_log_outer.jsonl",
          "log JSONL outer (PRODUCCION - 82MB)")

    mover("backtest_full_90d.csv",
          "results/simulation_results/backtest_full_90d_outer.csv",
          "backtest 90d outer")

    # ── LOGS ──────────────────────────────────────────────────────────────────
    mover("bootstrap_run.log",
          "logs/bootstrap_run.log",
          "log bootstrap")

    mover("bootstrap_symbols_used.json",
          "data/bootstrap_symbols_used.json",
          "universo de simbolos usado en bootstrap")

    # ── DOCS ──────────────────────────────────────────────────────────────────
    for md_file in [
        "AUDIT_PROMPT.md",
        "DIAGNOSTIC_LATE_ENTRY.md",
        "DIAGNOSTIC_LATE_ENTRY_RESULTS.md",
        "DIAGNOSTIC_PD_PANEL.md",
        "DIAGNOSTIC_REVERSAL_EXECUTION.md",
        "DIAGNOSTIC_REVERSAL_EXECUTION_RESULTS.md",
        "PAPER_TRADING_PROMPT.md",
    ]:
        mover(md_file, f"docs/{md_file}", "doc")

    mover("Diagnostico profundo [3] paper trading.txt",
          "docs/Diagnostico_profundo_paper_trading.txt",
          "doc diagnostico")

    # ── CANDIDATOS A BORRAR (outer) ───────────────────────────────────────────
    registrar_candidato("paper_trades.csv.bak",
                        "Backup del CSV — existe version actual en results/trades/")
    registrar_candidato("trades_log.jsonl.bak",
                        "Backup del JSONL — archivo enorme (860 KB comprimido)")


# ─────────────────────────────────────────────────────────────────────────────
# PASO 2 — ARCHIVOS SUELTOS EN EL PAQUETE INNER (crypto_dynamic_model/cdm/)
# ─────────────────────────────────────────────────────────────────────────────

def mover_pkg_inner():
    print("\n[4/6] Moviendo archivos del paquete inner...")

    base = "crypto_dynamic_model"

    # ── CONFIG (inner) ────────────────────────────────────────────────────────
    # calibration.json INNER (5 KB) — usado por main.py
    # Se mueve a config/calibration_inner.json para distinguirlo
    mover(f"{base}/calibration.json",
          "config/calibration_inner.json",
          "config DEV inner — revisar si es subset del outer")

    mover(f"{base}/calibration_backup_20260403_121756.json",
          "config/calibration_backup/calibration_backup_20260403_121756.json",
          "backup config inner")

    # ── TESTS ────────────────────────────────────────────────────────────────
    mover(f"{base}/diagnostico_paper_trader.py",
          f"{base}/tests/diagnostico_paper_trader.py",
          "test/diagnostico")

    mover(f"{base}/diagnostico_rechazos.py",
          f"{base}/tests/diagnostico_rechazos.py",
          "test/diagnostico")

    mover(f"{base}/test_market_store.py",
          f"{base}/tests/test_market_store.py",
          "test market store")

    # synthetic_test.py ya esta en el root del inner — mover a tests/
    mover(f"{base}/synthetic_test.py",
          f"{base}/tests/synthetic_test.py",
          "suite de 15 tests — CRITICO")

    # ── ANALYSIS ─────────────────────────────────────────────────────────────
    mover(f"{base}/pipeline_analysis.py",
          f"{base}/analysis/pipeline_analysis.py",
          "analisis de pipeline")

    # ── RESULTADOS ───────────────────────────────────────────────────────────
    for csv_file in [
        "backtest_full_30d.csv",
        "backtest_full_90d.csv",
        "backtest_results.csv",
        "backtest_unified_14d.csv",
    ]:
        mover(f"{base}/{csv_file}",
              f"results/simulation_results/{csv_file}",
              "resultado backtest inner")

    mover(f"{base}/paper_trades.csv",
          "results/trades/paper_trades_inner.csv",
          "trades paper trading inner")

    mover(f"{base}/trades_log.jsonl",
          "results/trades/trades_log_inner.jsonl",
          "log JSONL inner")

    # ── CANDIDATOS A BORRAR (inner) ───────────────────────────────────────────
    registrar_candidato(f"{base}/paper_trades.csv.bak",
                        "Backup del CSV inner — existe version actual en results/trades/")

    registrar_candidato(f"{base}/scan_history_backup_corrupted.csv",
                        "Archivo marcado explicitamente como CORRUPTED — no tiene valor")


# ─────────────────────────────────────────────────────────────────────────────
# PASO 3 — SIMULATION_RESULTS (raíz del outer project)
# ─────────────────────────────────────────────────────────────────────────────

def mover_simulation_results():
    print("\n[5/6] Consolidando simulation_results y synth CSVs...")

    sim_src = ROOT / "simulation_results"
    sim_dst = ROOT / "results" / "simulation_results"
    sim_dst.mkdir(parents=True, exist_ok=True)

    if not sim_src.exists():
        print("  ⚠  simulation_results/ no encontrado — omitido")
        return

    movidos = 0
    for f in sim_src.iterdir():
        if f.is_file():
            dest = sim_dst / f.name
            if not dest.exists():
                shutil.move(str(f), str(dest))
                movidos += 1

    print(f"  ✓  {movidos} archivos CSV → results/simulation_results/")

    # Si la carpeta queda vacía, registrar como candidato a borrar
    restantes = list(sim_src.iterdir())
    if not restantes:
        registrar_candidato("simulation_results/",
                            "Carpeta vaciada — se puede eliminar")
    else:
        print(f"  ⚠  simulation_results/ aun tiene {len(restantes)} archivos — revisar")


# ─────────────────────────────────────────────────────────────────────────────
# PASO 4 — SYNTH CSVs MASIVOS EN simulation_results
# Son archivos temporales del synthetic_test.py con nombres tipo synth_XXXX.csv
# ─────────────────────────────────────────────────────────────────────────────

def identificar_synth_csv():
    """No mueve, solo registra como candidatos a borrar los synth_ temporales."""
    sim_dst = ROOT / "results" / "simulation_results"
    synth_files = list(sim_dst.glob("synth_*.csv")) + list(sim_dst.glob("synth_cb_*.csv"))
    if synth_files:
        total_kb = sum(f.stat().st_size for f in synth_files) / 1024
        registrar_candidato(
            f"results/simulation_results/synth_*.csv  ({len(synth_files)} archivos, {total_kb:.0f} KB)",
            "Archivos temporales generados por synthetic_test.py — son regenerables"
        )


# ─────────────────────────────────────────────────────────────────────────────
# REPORTE FINAL
# ─────────────────────────────────────────────────────────────────────────────

def reporte():
    print("\n" + "="*70)
    print("REPORTE FINAL")
    print("="*70)
    print(f"\nMovimientos exitosos : {len(MOVIMIENTOS_OK)}")
    print(f"Errores/omitidos     : {len(MOVIMIENTOS_ERR)}")

    if MOVIMIENTOS_ERR:
        print("\nERRORES:")
        for e in MOVIMIENTOS_ERR:
            print(f"  {e}")

    print(f"\nCandidatos a ELIMINAR ({len(CANDIDATOS_BORRAR)}) — NO eliminados automaticamente:")
    print("  (Revisar manualmente y ejecutar: python reorganizar_proyecto.py --limpiar)")
    for ruta, motivo in CANDIDATOS_BORRAR:
        print(f"  • {ruta}")
        print(f"    → {motivo}")

    print(f"\nBackup disponible en: {BACKUP_DIR}")
    print("\nPROXIMOS PASOS:")
    print("  1. python fix_imports.py                    # actualizar rutas de config/")
    print("  2. python crypto_dynamic_model/tests/synthetic_test.py  # verificar 13/15")
    print("  3. Revisar y eliminar candidatos manualmente")
    print("="*70)


# ─────────────────────────────────────────────────────────────────────────────
# LIMPIEZA (ejecutar con --limpiar SOLO si se ha verificado que todo funciona)
# ─────────────────────────────────────────────────────────────────────────────

def limpiar_candidatos():
    """Elimina los archivos candidatos. Requiere confirmación explícita."""
    print("\n⚠  MODO LIMPIEZA — Esto eliminará archivos permanentemente")
    print("   Asegúrate de que el backup existe y los tests pasan primero.")
    confirmar = input("¿Confirmar eliminación? Escribe exactamente 'ELIMINAR': ").strip()
    if confirmar != "ELIMINAR":
        print("Cancelado.")
        return

    archivos_a_borrar = [
        ROOT / "paper_trades.csv.bak",
        ROOT / "trades_log.jsonl.bak",
        ROOT / "crypto_dynamic_model" / "paper_trades.csv.bak",
        ROOT / "crypto_dynamic_model" / "scan_history_backup_corrupted.csv",
    ]

    for f in archivos_a_borrar:
        if f.exists():
            f.unlink()
            print(f"  ✗  Eliminado: {f.relative_to(ROOT)}")
        else:
            print(f"  ⚠  No existe (ya eliminado?): {f.relative_to(ROOT)}")

    # synth_ CSVs temporales
    sim_dir = ROOT / "results" / "simulation_results"
    synth = list(sim_dir.glob("synth_*.csv")) + list(sim_dir.glob("synth_cb_*.csv"))
    for f in synth:
        f.unlink()
    if synth:
        print(f"  ✗  Eliminados {len(synth)} archivos synth_*.csv temporales")

    print("\nLimpieza completada.")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if "--limpiar" in sys.argv:
        limpiar_candidatos()
        sys.exit(0)

    print("=" * 70)
    print("  REORGANIZACION DEL PROYECTO — crypto_dynamic_model")
    print("=" * 70)
    print(f"\nDirectorio raiz : {ROOT}")
    print(f"Paquete Python  : {PKG}")
    print("\nEste script:")
    print("  1. Crea un backup completo (sin __pycache__ ni datos grandes)")
    print("  2. Crea la estructura de carpetas objetivo")
    print("  3. Mueve los archivos a su ubicacion correcta")
    print("  4. NO elimina ningun archivo (solo lista candidatos)")
    print()

    confirmar = input("¿Continuar? [s/N]: ").strip().lower()
    if confirmar != "s":
        print("Cancelado.")
        sys.exit(0)

    backup_completo()
    crear_estructura()
    mover_raiz_outer()
    mover_pkg_inner()
    mover_simulation_results()
    identificar_synth_csv()
    reporte()
