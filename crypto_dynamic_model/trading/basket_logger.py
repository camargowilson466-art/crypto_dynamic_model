"""
basket_logger.py — Log CSV de ciclos del basket (Pool A)
=========================================================
Cada fila es un basket completo: apertura, cierre, PnL neto, fees, slippage.
"""

import csv
import os
from datetime import datetime

BASKETS_CSV = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "..", "data", "baskets.csv"
)

FIELDS = [
    "timestamp_open", "timestamp_close", "n_posiciones",
    "n_longs", "n_shorts", "tokens",
    "capital_desplegado", "exposicion_efectiva",
    "peak_pnl", "final_pnl_bruto",
    "fees_apertura", "fees_cierre",
    "slippage_apertura", "slippage_cierre",
    "fees_total", "slippage_total",
    "pnl_neto", "exit_reason", "duracion_segundos", "pool",
]


def init_csv() -> None:
    os.makedirs(os.path.dirname(BASKETS_CSV), exist_ok=True)
    if not os.path.exists(BASKETS_CSV):
        with open(BASKETS_CSV, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()


def log_ciclo(
    timestamp_open:     datetime,
    timestamp_close:    datetime,
    posiciones:         list,
    capital_desplegado: float,
    exposicion_efectiva: float,
    peak_pnl:           float,
    final_pnl_bruto:    float,
    fees_apertura:      float,
    fees_cierre:        float,
    slippage_apertura:  float,
    slippage_cierre:    float,
    pnl_neto:           float,
    exit_reason:        str,
    pool:               str = "A",
) -> None:
    init_csv()
    duracion = (timestamp_close - timestamp_open).total_seconds()
    row = {
        "timestamp_open":      timestamp_open.isoformat(),
        "timestamp_close":     timestamp_close.isoformat(),
        "n_posiciones":        len(posiciones),
        "n_longs":             sum(1 for p in posiciones if getattr(p, "direction", "") == "LONG"),
        "n_shorts":            sum(1 for p in posiciones if getattr(p, "direction", "") == "SHORT"),
        "tokens":              "|".join(getattr(p, "symbol", "?") for p in posiciones),
        "capital_desplegado":  round(capital_desplegado, 4),
        "exposicion_efectiva": round(exposicion_efectiva, 4),
        "peak_pnl":            round(peak_pnl, 4),
        "final_pnl_bruto":     round(final_pnl_bruto, 4),
        "fees_apertura":       round(fees_apertura, 4),
        "fees_cierre":         round(fees_cierre, 4),
        "slippage_apertura":   round(slippage_apertura, 4),
        "slippage_cierre":     round(slippage_cierre, 4),
        "fees_total":          round(fees_apertura + fees_cierre, 4),
        "slippage_total":      round(slippage_apertura + slippage_cierre, 4),
        "pnl_neto":            round(pnl_neto, 4),
        "exit_reason":         exit_reason,
        "duracion_segundos":   round(duracion, 1),
        "pool":                pool,
    }
    try:
        with open(BASKETS_CSV, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writerow(row)
    except Exception:
        pass  # no interrumpir el flujo por error de disco
