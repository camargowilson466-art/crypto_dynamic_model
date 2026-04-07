"""
monitor_paxg.py
===============
Ejecuta el dashboard PAXG sobre el CSV mas reciente.

Uso:
    python monitor_paxg.py
    python monitor_paxg.py --csv simulation_results/sim_20260407_001152.csv

FIX monitor sistema dual PAXG — 2026-04-07
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from monitoring.paxg_monitor import PaxgMonitor


def main() -> None:
    parser = argparse.ArgumentParser(description="PAXG Monitor Dashboard")
    parser.add_argument("--csv", type=str, default=None, help="CSV path (default: latest)")
    parser.add_argument("--json", action="store_true", help="Export JSON report")
    args = parser.parse_args()

    # Encontrar CSV
    if args.csv:
        csv_path = Path(args.csv)
    else:
        csv_dir = Path(_ROOT).parent / "simulation_results"
        if not csv_dir.exists():
            csv_dir = Path(_ROOT) / "simulation_results"
        csvs = sorted(csv_dir.glob("sim_*.csv")) if csv_dir.exists() else []
        if not csvs:
            print("No hay CSVs en simulation_results/")
            sys.exit(1)
        csv_path = csvs[-1]

    cal_path = Path(_ROOT) / "calibration.json"

    print(f"CSV: {csv_path.name}\n")

    monitor = PaxgMonitor(csv_path, cal_path)
    monitor.imprimir_dashboard()

    if args.json:
        log_dir = Path(_ROOT).parent / "monitoring_logs"
        log_dir.mkdir(exist_ok=True)
        reporte = monitor.reporte_completo()
        ts = reporte["timestamp"].replace(":", "-")[:19]
        out_path = log_dir / f"paxg_report_{ts}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(reporte, f, indent=2, ensure_ascii=False)
        print(f"\nReporte guardado: {out_path}")


if __name__ == "__main__":
    main()
