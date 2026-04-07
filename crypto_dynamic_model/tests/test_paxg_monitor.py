"""
TEST 25 — Monitor post-trade sistema dual PAXG

FIX monitor sistema dual PAXG — 2026-04-07
"""
from __future__ import annotations

import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from monitoring.paxg_monitor import PaxgMonitor


def _make_csv(trades: list[dict]) -> Path:
    df = pd.DataFrame(trades)
    path = Path(tempfile.mktemp(suffix=".csv"))
    df.to_csv(path, index=False)
    return path


def test_25a_metricas_por_tier():
    """Metricas por tier calculadas correctamente."""
    trades = []
    for i in range(30):
        tier = "premium" if i % 3 == 0 else "base"
        ganador = i % 4 != 0  # 75% WR
        pnl = 1.5 if ganador else -1.0
        trades.append({
            "symbol": "PAXG/USDT", "tier": tier,
            "risk_factor": 1.5 if tier == "premium" else 1.0,
            "pnl_usdt": pnl, "event": "CLOSE",
            "timestamp_utc": f"2026-01-{i+1:02d} 12:00:00",
        })

    csv = _make_csv(trades)
    try:
        m = PaxgMonitor(csv)
        tiers = m.metricas_por_tier()
        assert tiers["TOTAL"]["n"] == 30, f"Total={tiers['TOTAL']['n']}"
        assert tiers["premium"]["n"] == 10, f"Premium={tiers['premium']['n']}"
        assert tiers["base"]["n"] == 20, f"Base={tiers['base']['n']}"
        print("  [PASS] Metricas por tier correctas")
    finally:
        csv.unlink(missing_ok=True)


def test_25b_alertas_sistema_sano():
    """Sin alertas criticas en sistema sano (75% WR)."""
    trades = [
        {"symbol": "PAXG/USDT", "tier": "base",
         "pnl_usdt": 1.5 if i % 4 != 0 else -1.0,
         "event": "CLOSE",
         "timestamp_utc": f"2026-01-{i+1:02d} 12:00:00"}
        for i in range(20)
    ]
    csv = _make_csv(trades)
    try:
        m = PaxgMonitor(csv)
        alertas = m.verificar_alertas()
        codigos = [a["codigo"] for a in alertas]
        assert "BASE_FALLA" not in codigos
        assert "PREMIUM_DEGRADA" not in codigos
        print("  [PASS] Sin alertas en sistema sano")
    finally:
        csv.unlink(missing_ok=True)


def test_25c_losing_streak():
    """Losing streak detectado correctamente."""
    trades = [
        {"symbol": "PAXG/USDT", "tier": "base",
         "pnl_usdt": 1.5, "event": "CLOSE",
         "timestamp_utc": f"2026-01-{i+1:02d} 12:00:00"}
        for i in range(10)
    ] + [
        {"symbol": "PAXG/USDT", "tier": "base",
         "pnl_usdt": -1.0, "event": "CLOSE",
         "timestamp_utc": f"2026-02-{i+1:02d} 12:00:00"}
        for i in range(5)
    ]
    csv = _make_csv(trades)
    try:
        m = PaxgMonitor(csv)
        s = m.losing_streaks()
        assert s["current_streak"] == 5, f"Current={s['current_streak']}"
        assert s["max_streak"] == 5, f"Max={s['max_streak']}"
        alertas = m.verificar_alertas()
        assert any(a["codigo"] == "LOSING_STREAK" for a in alertas)
        print("  [PASS] Losing streak y alerta correctos")
    finally:
        csv.unlink(missing_ok=True)


def test_25d_escalado_no_listo():
    """Criterio de escalado no listo con N_premium < 30."""
    trades = [
        {"symbol": "PAXG/USDT",
         "tier": "premium" if i % 5 == 0 else "base",
         "pnl_usdt": 1.5, "event": "CLOSE",
         "timestamp_utc": f"2026-01-{i+1:02d} 12:00:00"}
        for i in range(25)
    ]
    csv = _make_csv(trades)
    try:
        m = PaxgMonitor(csv)
        esc = m.criterio_escalado()
        assert not esc["listo"], "N_premium < 30 debe ser no listo"
        assert not esc["n_ok"]
        print("  [PASS] Escalado no listo con N<30")
    finally:
        csv.unlink(missing_ok=True)


def test_25e_base_falla_alerta():
    """Alerta BASE_FALLA cuando E_base < 0.20."""
    # 30% WR con RR=1.5 -> E_norm negativo
    trades = [
        {"symbol": "PAXG/USDT", "tier": "base",
         "pnl_usdt": 1.5 if i % 10 < 3 else -1.0,
         "event": "CLOSE",
         "timestamp_utc": f"2026-01-{i+1:02d} 12:00:00"}
        for i in range(20)
    ]
    csv = _make_csv(trades)
    try:
        m = PaxgMonitor(csv)
        tiers = m.metricas_por_tier()
        alertas = m.verificar_alertas()
        codigos = [a["codigo"] for a in alertas]
        # WR=30% RR=1.5 -> E_norm < 0 -> BASE_FALLA
        assert "BASE_FALLA" in codigos, f"Alertas: {codigos}, E_base={tiers['base'].get('enorm')}"
        print("  [PASS] Alerta BASE_FALLA activa")
    finally:
        csv.unlink(missing_ok=True)


def test_25f_premium_ratio():
    """Premium ratio calculado correctamente."""
    trades = [
        {"symbol": "PAXG/USDT",
         "tier": "premium" if i < 4 else "base",
         "pnl_usdt": 1.0, "event": "CLOSE",
         "timestamp_utc": f"2026-01-{i+1:02d} 12:00:00"}
        for i in range(20)
    ]
    csv = _make_csv(trades)
    try:
        m = PaxgMonitor(csv)
        assert m.premium_ratio() == 0.2, f"Ratio={m.premium_ratio()}"
        print("  [PASS] Premium ratio = 0.2")
    finally:
        csv.unlink(missing_ok=True)


def test_25g_metricas_basicas_n_bajo():
    """Metricas basicas con N=2 premium (E_norm no disponible)."""
    trades = [
        {"symbol": "PAXG/USDT", "tier": "premium",
         "pnl_usdt": 0.63, "event": "CLOSE",
         "timestamp_utc": "2026-04-01 10:00:00"},
        {"symbol": "PAXG/USDT", "tier": "premium",
         "pnl_usdt": 0.41, "event": "CLOSE",
         "timestamp_utc": "2026-04-02 10:00:00"},
    ]
    csv = _make_csv(trades)
    try:
        m = PaxgMonitor(csv)
        tiers = m.metricas_por_tier()
        prem = tiers["premium"]
        assert prem["enorm"] is None, "E_norm debe ser None con N=2"
        b = prem["basico"]
        assert b["n"] == 2 and b["wins"] == 2 and b["losses"] == 0
        assert "positiva" in b["direccion"]
        print(f"  [PASS] Metricas N bajo: {b['direccion']}")
    finally:
        csv.unlink(missing_ok=True)


def test_25h_alerta_temprana_premium():
    """Alerta temprana WR<40% con N=8 premium."""
    trades = [
        {"symbol": "PAXG/USDT", "tier": "premium",
         "pnl_usdt": 1.0 if i < 3 else -1.0,
         "event": "CLOSE",
         "timestamp_utc": f"2026-04-{i+1:02d} 10:00:00"}
        for i in range(8)
    ]
    csv = _make_csv(trades)
    try:
        m = PaxgMonitor(csv)
        alertas = m.verificar_alertas()
        codigos = [a["codigo"] for a in alertas]
        assert "PREMIUM_DETERIORA_TEMPRANO" in codigos, f"Alertas: {codigos}"
        print("  [PASS] Alerta temprana WR<40%")
    finally:
        csv.unlink(missing_ok=True)


def test_25i_days_since_last_trade():
    """days_since_last_trade calcula correctamente."""
    from datetime import timedelta
    ayer = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
    trades = [
        {"symbol": "PAXG/USDT", "tier": "base",
         "pnl_usdt": 0.5, "event": "CLOSE",
         "timestamp_utc": ayer},
    ]
    csv = _make_csv(trades)
    try:
        m = PaxgMonitor(csv)
        days = m.days_since_last_trade()
        assert days is not None and 0.8 < days < 2.0, f"days={days}"
        print(f"  [PASS] days_since_last_trade={days:.1f}d")
    finally:
        csv.unlink(missing_ok=True)


if __name__ == "__main__":
    print("\n  TEST 25 -- Monitor post-trade sistema dual\n")
    test_25a_metricas_por_tier()
    test_25b_alertas_sistema_sano()
    test_25c_losing_streak()
    test_25d_escalado_no_listo()
    test_25e_base_falla_alerta()
    test_25f_premium_ratio()
    test_25g_metricas_basicas_n_bajo()
    test_25h_alerta_temprana_premium()
    test_25i_days_since_last_trade()
    print("\n  TEST 25 PASS (9/9)")
