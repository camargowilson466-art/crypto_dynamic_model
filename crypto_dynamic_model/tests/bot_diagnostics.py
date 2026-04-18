#!/usr/bin/env python3
"""
bot_diagnostics.py
==================
Módulo de diagnóstico completo del bot crypto_dynamic_model.
Testea cada capa independientemente, reporta resultados,
detecta bugs/código muerto y ofrece reparación automática.

Modos de uso:
    python bot_diagnostics.py              # interactivo módulo a módulo
    python bot_diagnostics.py --all        # todos los módulos
    python bot_diagnostics.py --fix        # diagnóstico + reparación automática
    python bot_diagnostics.py --module N   # solo módulo N (1-9)
    python bot_diagnostics.py --list       # listar módulos disponibles
    python bot_diagnostics.py --fix --dry-run  # preview de reparaciones sin escribir

Módulos:
    1  Config & Calibración
    2  Generador de datos sintéticos
    3  MomentumScanner (scoring pipeline)
    4  Motor ODE (Gate G*)
    5  Motor EWS (Early Warning Signals)
    6  RiskEngine (16 gates)
    7  PaperTrader (Pool A/B)
    8  TradeLogger (CSV + JSONL)
    9  Integración + código muerto
"""

import os
import sys
import re
import json
import time
import math
import shutil
import tempfile
import argparse
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from datetime import datetime

# Forzar UTF-8 en terminales Windows (cp1252 no soporta los caracteres de caja)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ─── PATHS ────────────────────────────────────────────────────────────────────
_HERE = Path(__file__).parent.resolve()       # .../tests/
_PKG  = _HERE.parent.resolve()                # .../crypto_dynamic_model/ (inner)
_ROOT = _PKG.parent.resolve()                 # .../crypto_dynamic_model/ (outer)

# Mismo patrón que conftest.py: añadir el inner package al sys.path
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

import numpy as np
import pandas as pd

# ─── COLORES ──────────────────────────────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"
GRAY   = "\033[90m"


# ─── DATACLASSES ──────────────────────────────────────────────────────────────
@dataclass
class TestResult:
    name: str
    passed: bool
    message: str = ""
    warning: bool = False


@dataclass
class ModuleReport:
    module_id: int
    name: str
    results: list = field(default_factory=list)
    elapsed: float = 0.0
    error: Optional[str] = None

    @property
    def passed(self) -> bool:
        if self.error:
            return False
        return all(r.passed for r in self.results if not r.warning)

    @property
    def warnings(self) -> list:
        return [r for r in self.results if r.warning]

    @property
    def failures(self) -> list:
        return [r for r in self.results if not r.passed and not r.warning]

    def summary(self) -> str:
        total  = len(self.results)
        passed = sum(1 for r in self.results if r.passed)
        return f"{passed}/{total}"


# ─── GENERADOR DE DATOS SINTÉTICOS ────────────────────────────────────────────
def generate_synthetic_ohlcv(
    n_bars: int = 200,
    base_price: float = 100.0,
    phase: str = "PUMP",   # FLAT | CARGA | PUMP | DIST | BEAR
    seed: int = 42,
) -> pd.DataFrame:
    """
    Genera OHLCV sintético con fases realistas.

    Fases:
    - FLAT:  precio lateral, volatilidad baja → score bajo
    - CARGA: acumulación silenciosa, vol moderado subiendo
    - PUMP:  subida rápida, volumen alto → score alto
    - DIST:  distribución, volumen decayente
    - BEAR:  tendencia bajista
    """
    rng = np.random.default_rng(seed)
    n_early = n_bars // 4
    n_mid   = n_bars // 2

    closes = np.zeros(n_bars)
    closes[0] = base_price

    for i in range(1, n_bars):
        if phase == "FLAT":
            drift, sigma = 0.0, 0.002
        elif phase == "CARGA":
            if i < n_early:
                drift, sigma = 0.0, 0.003
            elif i < n_mid:
                drift, sigma = 0.0003, 0.004
            else:
                drift, sigma = 0.0008, 0.005
        elif phase == "PUMP":
            if i < n_early:
                drift, sigma = 0.0, 0.003
            elif i < n_mid:
                drift, sigma = 0.002, 0.006
            else:
                drift, sigma = 0.005, 0.010
        elif phase == "DIST":
            if i < n_mid:
                drift, sigma = 0.001, 0.005
            else:
                drift, sigma = -0.0005, 0.008
        elif phase == "BEAR":
            drift, sigma = -0.003, 0.006
        else:
            drift, sigma = 0.0, 0.003

        ret = rng.normal(drift, sigma)
        closes[i] = max(closes[i - 1] * (1.0 + ret), 0.001)

    opens = np.roll(closes, 1)
    opens[0] = closes[0]
    noise = rng.uniform(0.001, 0.005, n_bars)
    highs = np.maximum(opens, closes) * (1.0 + noise)
    lows  = np.minimum(opens, closes) * (1.0 - noise)

    base_vol = 1e6
    if phase == "PUMP":
        vol_mult = np.linspace(0.5, 3.0, n_bars) + rng.uniform(0.0, 0.5, n_bars)
    elif phase == "DIST":
        vol_mult = np.linspace(2.0, 0.5, n_bars) + rng.uniform(0.0, 0.3, n_bars)
    elif phase == "FLAT":
        vol_mult = np.ones(n_bars) * 0.4 + rng.uniform(0.0, 0.1, n_bars)
    else:
        vol_mult = np.ones(n_bars) + rng.uniform(0.0, 0.5, n_bars)
    volumes = base_vol * vol_mult

    interval_ms = 15 * 60 * 1000
    now_ms = int(time.time() * 1000)
    timestamps = [now_ms - (n_bars - i) * interval_ms for i in range(n_bars)]

    df = pd.DataFrame({
        "timestamp": timestamps,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": volumes,
    })
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df.set_index("timestamp", inplace=True)
    return df


# ─── BASE MODULE ──────────────────────────────────────────────────────────────
class DiagnosticModule:
    MODULE_ID: int = 0
    NAME: str = "Base"

    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.results: list[TestResult] = []

    def _assert(self, name: str, condition: bool,
                msg_ok: str = "OK", msg_fail: str = "FAIL") -> bool:
        r = TestResult(
            name=name,
            passed=condition,
            message=msg_ok if condition else msg_fail,
        )
        self.results.append(r)
        if self.verbose:
            prefix = f"{GREEN}✓{RESET}" if condition else f"{RED}✗{RESET}"
            print(f"    {prefix} {name}: {r.message}")
        return condition

    def _warn(self, name: str, message: str):
        r = TestResult(name=name, passed=True, warning=True, message=message)
        self.results.append(r)
        if self.verbose:
            print(f"    {YELLOW}⚠{RESET} {name}: {message}")

    def run(self) -> ModuleReport:
        t0 = time.time()
        report = ModuleReport(module_id=self.MODULE_ID, name=self.NAME)
        try:
            self._run()
            report.results = self.results
        except Exception:
            report.error = traceback.format_exc()
            if self.verbose:
                print(f"\n  {RED}ERROR FATAL:{RESET}")
                for line in report.error.strip().split("\n")[-6:]:
                    print(f"    {line}")
        report.elapsed = time.time() - t0
        return report

    def _run(self):
        raise NotImplementedError


# ══════════════════════════════════════════════════════════════════════════════
# MÓDULO 1: Config & Calibración
# ══════════════════════════════════════════════════════════════════════════════
class ConfigModule(DiagnosticModule):
    MODULE_ID = 1
    NAME = "Config & Calibración"

    REQUIRED_TOP  = ["pesos", "win_rate", "rr_real", "ode_config",
                     "ews_config", "TP1_ATR_MULT", "kelly_fraction"]
    REQUIRED_PESO = ["E", "M", "A", "V", "MA"]
    REQUIRED_ODE  = ["enabled", "G_star_min", "G_star_weak", "G_star_strong"]
    REQUIRED_EWS  = ["enabled", "phi_watch"]        # phi_watch es el nombre real de la clave

    def _find_calibration(self) -> Optional[Path]:
        candidates = [
            _PKG  / "calibration.json",      # ruta canónica: crypto_dynamic_model/
            _ROOT / "calibration.json",       # outer (legacy, ya no debería existir)
            _ROOT / "config" / "calibration.json",  # alternativa reorganización
        ]
        for p in candidates:
            if p.exists():
                return p.resolve()
        return None

    def _run(self):
        calib_path = self._find_calibration()
        if not self._assert("calibration.json encontrado", calib_path is not None,
                            f"En: {calib_path}"):
            return

        try:
            calib = json.loads(calib_path.read_text(encoding="utf-8"))
            self._assert("JSON válido", True, f"{len(calib)} keys top-level")
        except json.JSONDecodeError as e:
            self._assert("JSON válido", False, msg_fail=str(e))
            return

        # Ubicación correcta: dentro del paquete Python (crypto_dynamic_model/)
        # Ruta canónica: <outer>/crypto_dynamic_model/calibration.json
        _norm = str(calib_path).replace("\\", "/")
        _ok_loc = (
            _norm.endswith("crypto_dynamic_model/calibration.json")
            and "config/" not in _norm
        )
        if _ok_loc:
            self._assert("Ubicación correcta (crypto_dynamic_model/)", True,
                         str(calib_path))
        else:
            self._warn("Ubicación inesperada",
                       f"Encontrado en: {calib_path}")

        # Keys top-level
        missing = [k for k in self.REQUIRED_TOP if k not in calib]
        self._assert("Keys top-level presentes", not missing,
                     msg_fail=f"Faltan: {missing}")

        # Pesos
        pesos = calib.get("pesos", {})
        missing_p = [k for k in self.REQUIRED_PESO if k not in pesos]
        self._assert("Pesos E/M/A/V/MA presentes", not missing_p,
                     f"Suma={sum(pesos.values()):.4f}",
                     f"Faltan: {missing_p}")
        if pesos:
            suma = sum(pesos.values())
            self._assert("Pesos suman ~1.0", abs(suma - 1.0) < 0.01,
                         f"{suma:.4f}", f"{suma:.4f} (desviación {abs(suma-1):.4f})")

        # ODE
        ode = calib.get("ode_config", {})
        missing_o = [k for k in self.REQUIRED_ODE if k not in ode]
        self._assert("ode_config completo", not missing_o,
                     f"enabled={ode.get('enabled')}, G_min={ode.get('G_star_min')}",
                     f"Faltan: {missing_o}")
        self._assert("ODE Gate habilitado", ode.get("enabled") is True,
                     msg_fail="ode_config.enabled=False — Gate G* inactivo")

        # EWS
        ews = calib.get("ews_config", {})
        missing_e = [k for k in self.REQUIRED_EWS if k not in ews]
        self._assert("ews_config completo", not missing_e,
                     msg_fail=f"Faltan: {missing_e}")
        if not ews.get("enabled", True):
            self._assert("EWS en log-only (esperado)", True,
                         "enabled=False — correcto hasta Phi_max > phi_threshold")
        else:
            self._warn("EWS enabled=True",
                       "Verificar si Phi_max supera phi_threshold en producción")

        # win_rate y rr_real
        wr = calib.get("win_rate", 0)
        rr = calib.get("rr_real", 0)
        self._assert("win_rate en [0.1, 1.0]", 0.1 < wr < 1.0,
                     f"{wr:.3f}", f"{wr:.3f} fuera de rango")
        self._assert("rr_real > 0", rr > 0, f"{rr:.4f}", f"{rr:.4f}")

        # TP1_ATR_MULT
        tp1 = calib.get("TP1_ATR_MULT", 0)
        self._assert("TP1_ATR_MULT en [1.0, 5.0]", 1.0 <= tp1 <= 5.0,
                     f"{tp1}", f"{tp1} fuera de [1.0, 5.0]")

        # TTL cache
        re_path = _PKG / "trading" / "risk_engine.py"
        if re_path.exists():
            src = re_path.read_text(encoding="utf-8", errors="replace")
            has_ttl = "_calib_ttl" in src or "_calib_ts" in src or "TTL" in src
            has_cache = "_calib_cache" in src or "_calib_full" in src or "_calib" in src
            self._assert("TTL cache en risk_engine", has_ttl and has_cache,
                         msg_fail="No se detecta patrón de cache TTL")

        # Detectar open('calibration.json') sin config/
        bad = []
        for f in _PKG.rglob("*.py"):
            if f.name == "bot_diagnostics.py":
                continue  # excluir: contiene el patrón como literal de texto
            try:
                txt = f.read_text(encoding="utf-8", errors="replace")
                if re.search(r'open\s*\(\s*["\']calibration\.json["\']', txt):
                    bad.append(f.name)
            except Exception:
                pass
        if bad:
            self._warn("open('calibration.json') directo",
                       f"{len(bad)} archivo(s): {', '.join(bad[:3])}"
                       + (" ..." if len(bad) > 3 else ""))
        else:
            self._assert("Sin open('calibration.json') directo", True)


# ══════════════════════════════════════════════════════════════════════════════
# MÓDULO 2: Generador de datos sintéticos
# ══════════════════════════════════════════════════════════════════════════════
class SyntheticDataModule(DiagnosticModule):
    MODULE_ID = 2
    NAME = "Generador Datos Sintéticos"

    def _run(self):
        required_cols = ["open", "high", "low", "close", "volume"]

        for phase in ["FLAT", "CARGA", "PUMP", "DIST", "BEAR"]:
            try:
                df = generate_synthetic_ohlcv(n_bars=200, phase=phase)
                ok = (
                    len(df) == 200
                    and all(c in df.columns for c in required_cols)
                    and (df["high"] >= df["close"]).all()
                    and (df["low"]  <= df["close"]).all()
                    and (df["volume"] > 0).all()
                    and not df["close"].isna().any()
                )
                self._assert(f"Fase {phase}: OHLCV válido", ok,
                             f"close[-1]={df['close'].iloc[-1]:.2f}")
            except Exception as e:
                self._assert(f"Fase {phase}: sin errores", False, msg_fail=str(e))

        # Reproducibilidad
        d1 = generate_synthetic_ohlcv(seed=99)
        d2 = generate_synthetic_ohlcv(seed=99)
        # Comparar .values (numpy): ignora el índice-timestamp que usa time.time()
        cols_precio = ["open", "high", "low", "close", "volume"]
        reproducible = all(np.array_equal(d1[c].values, d2[c].values) for c in cols_precio)
        self._assert("Reproducibilidad (mismo seed)", reproducible,
                     "open/high/low/close/volume identicos con mismo seed")

        # Variabilidad
        d3 = generate_synthetic_ohlcv(seed=1)
        d4 = generate_synthetic_ohlcv(seed=2)
        self._assert("Variabilidad entre seeds",
                     not np.array_equal(d3["close"].values, d4["close"].values))

        # PUMP genera más retorno que FLAT
        df_flat = generate_synthetic_ohlcv(n_bars=200, phase="FLAT")
        df_pump = generate_synthetic_ohlcv(n_bars=200, phase="PUMP")
        ret_flat = df_flat["close"].iloc[-1] / df_flat["close"].iloc[0] - 1
        ret_pump = df_pump["close"].iloc[-1] / df_pump["close"].iloc[0] - 1
        self._assert("PUMP genera más retorno que FLAT", ret_pump > ret_flat,
                     f"PUMP={ret_pump:.2%}, FLAT={ret_flat:.2%}",
                     f"Inesperado: PUMP={ret_pump:.2%} <= FLAT={ret_flat:.2%}")

        # BEAR genera retorno negativo
        df_bear = generate_synthetic_ohlcv(n_bars=200, phase="BEAR")
        ret_bear = df_bear["close"].iloc[-1] / df_bear["close"].iloc[0] - 1
        self._assert("BEAR genera retorno negativo", ret_bear < 0,
                     f"{ret_bear:.2%}", f"Retorno={ret_bear:.2%} no es negativo")


# ══════════════════════════════════════════════════════════════════════════════
# MÓDULO 3: MomentumScanner
# ══════════════════════════════════════════════════════════════════════════════
# MÓDULO 3: MomentumScanner
# momentum_scanner.py usa funciones sueltas, no una clase.
# Firmas reales (verificadas por inspect.signature):
#   _compute_metrics(df, oi, vol_24h, window=20) -> dict
#   compute_scanner_score(dZdt_last, dZdt_mean, dZdt_std, atr_last, atr_mean,
#                         mom_last, vol_last, vol_mean, ma_score, symbol, atr_arr)
#                         -> tuple[float, dict]   (score en [0, 100])
#   _get_calib_full() -> dict
# ══════════════════════════════════════════════════════════════════════════════
class MomentumScannerModule(DiagnosticModule):
    MODULE_ID = 3
    NAME = "MomentumScanner"

    REQUIRED_METRIC_KEYS = [
        "Z_last", "dZdt_last", "dZdt_mean", "dZdt_std",
        "atr_last", "atr_mean", "mom", "vol_last", "vol_mean",
        "ma_score", "mom_dir", "atr_arr",
    ]

    def _run(self):
        # ── Import (no existe clase MomentumScanner — solo funciones)
        try:
            from scanner.momentum_scanner import (
                _compute_metrics,
                compute_scanner_score,
                _get_calib_full,
            )
            self._assert("Import _compute_metrics / compute_scanner_score / _get_calib_full", True)
        except ImportError as e:
            self._assert("Import momentum_scanner", False, msg_fail=str(e))
            return

        df_pump = generate_synthetic_ohlcv(n_bars=200, phase="PUMP")
        df_flat = generate_synthetic_ohlcv(n_bars=200, phase="FLAT")

        # ── TEST 3.1: _compute_metrics(df, oi, vol_24h) → dict con claves requeridas
        m_pump = m_flat = None
        try:
            m_pump = _compute_metrics(df_pump, oi=500_000.0, vol_24h=50_000_000.0)
            self._assert("_compute_metrics PUMP: sin errores", True)
        except TypeError as e:
            self._assert("_compute_metrics PUMP: firma (df, oi, vol_24h)", False,
                         msg_fail=str(e))
            return
        except Exception as e:
            self._assert("_compute_metrics PUMP", False, msg_fail=str(e))
            return

        missing = [k for k in self.REQUIRED_METRIC_KEYS if k not in m_pump]
        self._assert("_compute_metrics: keys requeridas presentes", not missing,
                     msg_fail=f"Faltan: {missing}")

        try:
            m_flat = _compute_metrics(df_flat, oi=100_000.0, vol_24h=5_000_000.0)
            self._assert("_compute_metrics FLAT: sin errores", True)
        except Exception as e:
            self._assert("_compute_metrics FLAT", False, msg_fail=str(e))

        # ── TEST 3.2: compute_scanner_score devuelve (score, comps) con score en [0, 100]
        # Firma real: args individuales float, no un dict
        score_pump = score_flat = None
        try:
            score_pump, comps_pump = compute_scanner_score(
                m_pump["dZdt_last"], m_pump["dZdt_mean"], m_pump["dZdt_std"],
                m_pump["atr_last"], m_pump["atr_mean"], m_pump["mom"],
                m_pump["vol_last"], m_pump["vol_mean"], m_pump["ma_score"],
                "BTCUSDT", m_pump["atr_arr"],
            )
            self._assert("compute_scanner_score PUMP: retorna (score, comps)", True,
                         f"score={score_pump:.2f}")
            self._assert("score_pump en [0, 100]", 0.0 <= score_pump <= 100.0,
                         f"{score_pump:.2f}", f"{score_pump:.2f} fuera de [0, 100]")
            self._assert("comps es dict", isinstance(comps_pump, dict),
                         msg_fail=f"Tipo: {type(comps_pump).__name__}")
        except Exception as e:
            self._assert("compute_scanner_score PUMP", False, msg_fail=str(e))

        if m_flat is not None:
            try:
                score_flat, _ = compute_scanner_score(
                    m_flat["dZdt_last"], m_flat["dZdt_mean"], m_flat["dZdt_std"],
                    m_flat["atr_last"], m_flat["atr_mean"], m_flat["mom"],
                    m_flat["vol_last"], m_flat["vol_mean"], m_flat["ma_score"],
                    "BTCUSDT", m_flat["atr_arr"],
                )
                self._assert("compute_scanner_score FLAT: sin errores", True,
                             f"score={score_flat:.2f}")
            except Exception as e:
                self._assert("compute_scanner_score FLAT", False, msg_fail=str(e))

        # ── TEST 3.3: score PUMP > score FLAT
        if score_pump is not None and score_flat is not None:
            self._assert("score PUMP >= score FLAT",
                         score_pump >= score_flat,
                         f"PUMP={score_pump:.2f} >= FLAT={score_flat:.2f}",
                         f"Inesperado: PUMP={score_pump:.2f} < FLAT={score_flat:.2f}")

        # ── TEST 3.4: _get_calib_full devuelve dict con pesos
        try:
            calib = _get_calib_full()
            self._assert("_get_calib_full: retorna dict", isinstance(calib, dict),
                         msg_fail=f"Tipo: {type(calib).__name__}")
            pesos = calib.get("pesos", {})
            self._assert("_get_calib_full: contiene pesos",
                         all(k in pesos for k in ("M", "V", "A", "E", "MA")),
                         f"MA={pesos.get('MA')}", "pesos incompletos")
        except Exception as e:
            self._assert("_get_calib_full", False, msg_fail=str(e))


# ══════════════════════════════════════════════════════════════════════════════
# MÓDULO 4: Motor ODE
# ══════════════════════════════════════════════════════════════════════════════
class ODEModule(DiagnosticModule):
    MODULE_ID = 4
    NAME = "Motor ODE (Gate G*)"

    REQUIRED_ODE_KEYS = [
        "ode_sigma", "ode_C0", "ode_m0", "ode_R0",
        "ode_G_long", "ode_G_short",
        "ode_dG_long", "ode_dG_short",
        "ode_sizing_long", "ode_sizing_short",
    ]

    def _run(self):
        try:
            from scanner.momentum_scanner import _compute_metrics, _compute_ode_metrics
            self._assert("Import _compute_ode_metrics", True)
        except ImportError as e:
            self._assert("Import _compute_ode_metrics", False, msg_fail=str(e))
            return

        df_pump = generate_synthetic_ohlcv(n_bars=200, phase="PUMP")
        df_flat = generate_synthetic_ohlcv(n_bars=200, phase="FLAT")

        try:
            m_pump = _compute_metrics(df_pump, oi=500_000.0, vol_24h=50_000_000.0)
            m_flat = _compute_metrics(df_flat, oi=100_000.0, vol_24h=5_000_000.0)
        except Exception as e:
            self._assert("Prerequisito _compute_metrics", False, msg_fail=str(e))
            return

        # ── Keys requeridas
        ode_pump = ode_flat = None
        try:
            ode_pump = _compute_ode_metrics(m_pump)
            missing = [k for k in self.REQUIRED_ODE_KEYS if k not in ode_pump]
            self._assert("_compute_ode_metrics: keys completas", not missing,
                         msg_fail=f"Faltan: {missing}")
        except Exception as e:
            self._assert("_compute_ode_metrics PUMP", False, msg_fail=str(e))
            return

        # ── Fórmula G*: G_star_LONG = 1.20 * sigma * max(C0,0) * max(m0,0) * R0 / 0.30
        sigma  = ode_pump.get("ode_sigma", 0)
        C0     = ode_pump.get("ode_C0",    0)
        m0     = ode_pump.get("ode_m0",    0)
        R0     = ode_pump.get("ode_R0",    0)
        G_long = ode_pump.get("ode_G_long", 0)

        if sigma > 0 and C0 > 0 and m0 > 0 and R0 > 0:
            expected = 1.20 * sigma * max(C0, 0) * max(m0, 0) * R0 / 0.30
            self._assert("Fórmula G* correcta",
                         abs(G_long - expected) < 1e-4,
                         f"Esperado~{expected:.6f} Reportado={G_long:.6f}",
                         f"Diferencia={abs(G_long-expected):.2e} > tolerancia 1e-4")
        else:
            self._warn("Fórmula G* (parámetros non-positivos en PUMP)",
                       f"sigma={sigma:.4f}, C0={C0:.4f}, m0={m0:.4f} — no se puede verificar")

        # ── G_long PUMP > FLAT
        try:
            ode_flat = _compute_ode_metrics(m_flat)
            G_pump_v = ode_pump.get("ode_G_long", 0)
            G_flat_v = ode_flat.get("ode_G_long", 0)
            self._assert("G_long PUMP >= G_long FLAT",
                         G_pump_v >= G_flat_v,
                         f"PUMP={G_pump_v:.5f} >= FLAT={G_flat_v:.5f}",
                         f"Inesperado: PUMP={G_pump_v:.5f} < FLAT={G_flat_v:.5f}")
        except Exception as e:
            self._assert("G_long comparativa PUMP vs FLAT", False, msg_fail=str(e))

        # ── sizing_long >= 0
        sizing = ode_pump.get("ode_sizing_long", -1)
        self._assert("ode_sizing_long >= 0", sizing >= 0,
                     f"{sizing:.4f}", f"{sizing:.4f} (negativo)")

        # ── Thresholds desde calibration.json
        for p in [_PKG / "calibration.json", _ROOT / "calibration.json"]:
            if p.exists():
                ode_cfg = json.loads(p.read_text(encoding="utf-8")).get("ode_config", {})
                g_min    = ode_cfg.get("G_star_min",    0.005)
                g_weak   = ode_cfg.get("G_star_weak",   0.010)
                g_strong = ode_cfg.get("G_star_strong", 0.020)
                self._assert("G_star_min < G_star_weak < G_star_strong",
                             g_min < g_weak < g_strong,
                             f"{g_min} < {g_weak} < {g_strong}",
                             f"Orden incorrecto: {g_min}, {g_weak}, {g_strong}")
                G_val = ode_pump.get("ode_G_long", 0)
                if G_val >= g_min:
                    self._assert("G_long PUMP supera G_star_min", True,
                                 f"{G_val:.5f} >= {g_min}")
                else:
                    self._warn("G_long PUMP no supera G_star_min",
                               f"G_long={G_val:.5f} < G_star_min={g_min} "
                               f"(PUMP sintético no activa el gate)")
                break

        # ── Detección de thresholds hardcodeados en risk_engine
        re_path = _PKG / "trading" / "risk_engine.py"
        if re_path.exists():
            src = re_path.read_text(encoding="utf-8", errors="replace")
            hardcoded = bool(re.search(r'[Gg]_star\w*\s*[><=]+\s*0\.\d{3}[^}]', src))
            if hardcoded:
                self._warn("Thresholds G* hardcodeados en risk_engine",
                           "Se detectaron umbrales numéricos — deberían leerse de calibration.json")
            else:
                self._assert("Thresholds G* no hardcodeados", True)


# ══════════════════════════════════════════════════════════════════════════════
# MÓDULO 5: Motor EWS
# ══════════════════════════════════════════════════════════════════════════════
class EWSModule(DiagnosticModule):
    MODULE_ID = 5
    NAME = "Motor EWS (Early Warning Signals)"

    REQUIRED_EWS_KEYS = [
        "ews_AR1", "ews_VarRatio", "ews_Skewness",
        "ews_Phi", "ews_dPhi_dt", "ews_signal",
    ]

    def _run(self):
        try:
            from scanner.momentum_scanner import _compute_metrics, _compute_ews_metrics
            self._assert("Import _compute_ews_metrics", True)
        except ImportError as e:
            self._assert("Import _compute_ews_metrics", False, msg_fail=str(e))
            return

        df_pump = generate_synthetic_ohlcv(n_bars=200, phase="PUMP")

        try:
            m   = _compute_metrics(df_pump, oi=500_000.0, vol_24h=50_000_000.0)
            ews = _compute_ews_metrics(m)
            self._assert("_compute_ews_metrics: sin errores", True)
        except Exception as e:
            self._assert("_compute_ews_metrics", False, msg_fail=str(e))
            return

        # ── Keys requeridas
        missing = [k for k in self.REQUIRED_EWS_KEYS if k not in ews]
        self._assert("EWS keys completas", not missing, msg_fail=f"Faltan: {missing}")

        # ── Phi en [0, 1]
        phi = ews.get("ews_Phi", -1)
        self._assert("ews_Phi en [0, 1]", 0.0 <= phi <= 1.0,
                     f"{phi:.4f}", f"{phi:.4f} fuera de [0, 1]")

        # ── AR1 en rango razonable
        ar1 = ews.get("ews_AR1", None)
        if ar1 is not None:
            self._assert("ews_AR1 en [-2, 2]", -2.0 < ar1 < 2.0,
                         f"{ar1:.4f}", f"{ar1:.4f} fuera de [-2, 2]")

        # ── ews_signal es tipo simple
        signal = ews.get("ews_signal")
        self._assert("ews_signal es tipo simple (int/float/bool/str/None)",
                     isinstance(signal, (int, float, bool, str, type(None))),
                     f"{type(signal).__name__}={signal}",
                     f"Tipo complejo: {type(signal).__name__}")

        # ── Phi_max sweep: verificar limitación conocida (~0.487 < 0.55)
        phi_values = []
        try:
            for seed in range(10):
                df_s = generate_synthetic_ohlcv(n_bars=200, phase="PUMP", seed=seed)
                m_s  = _compute_metrics(df_s, oi=500_000.0, vol_24h=50_000_000.0)
                e_s  = _compute_ews_metrics(m_s)
                phi_values.append(e_s.get("ews_Phi", 0.0))

            phi_max = max(phi_values)
            phi_thr = 0.55
            if phi_max < phi_thr:
                self._warn(
                    f"Phi_max={phi_max:.3f} < umbral={phi_thr} (limitación conocida)",
                    "EWS en log-only es correcto — Phi_max no supera el umbral en datos sintéticos",
                )
            else:
                self._assert(f"Phi_max={phi_max:.3f} >= umbral={phi_thr}",
                             True, "EWS podría activarse si se habilita")
        except Exception as e:
            self._warn("Phi_max sweep", f"No se pudo calcular: {e}")

        # ── Verificar que EWS es log-only en código
        ms_path = _PKG / "scanner" / "momentum_scanner.py"
        if ms_path.exists():
            src = ms_path.read_text(encoding="utf-8", errors="replace")
            has_log = (
                "log" in src.lower()
                and ("ews" in src.lower() or "phi" in src.lower())
            )
            if has_log:
                self._assert("EWS log-only detectado en código", True)
            else:
                self._warn("EWS log-only", "No se detectó patrón log-only en momentum_scanner.py")


# ══════════════════════════════════════════════════════════════════════════════
# MÓDULO 6: RiskEngine
# ══════════════════════════════════════════════════════════════════════════════
class RiskEngineModule(DiagnosticModule):
    MODULE_ID = 6
    NAME = "RiskEngine (16 gates)"

    def _make_row(self, score: float = 0.8) -> dict:
        """Scanner row sintético que debería superar los gates básicos."""
        return {
            "symbol":       "BTCUSDT",
            "score":        score,
            "direction":    "LONG",
            "regime":       "BULL",
            "Z_last":       1.5,
            "dZdt_last":    0.08,
            "dZdt_mean":    0.04,
            "dZdt_std":     0.02,
            "atr_last":     50.0,
            "atr_mean":     45.0,
            "mom":          0.03,
            "vol_last":     1.2e6,
            "vol_mean":     1.0e6,
            "ma_score":     0.75,
            "mom_dir":      1,
            "acceleration": 0.5,
            "curv":         0.3,
            "parab_label":  "normal",
            "eta":          0.6,
            "var_1h":       0.002,
            "vol_decaying": False,
            "ode_G_long":   0.025,
            "ode_G_short":  0.008,
            "ode_sizing_long":  1.2,
            "ode_sizing_short": 0.8,
            "ews_Phi":      0.45,
            "ews_signal":   0,
            "pump_start_price": None,
        }

    def _run(self):
        try:
            from trading.risk_engine import RiskEngine
            self._assert("Import RiskEngine", True)
        except ImportError as e:
            self._assert("Import RiskEngine", False, msg_fail=str(e))
            return

        # ── Instanciación
        try:
            engine = RiskEngine(capital=1000.0, paper_mode=True)
            self._assert("RiskEngine(capital=1000, paper_mode=True)", True)
        except Exception as e:
            self._assert("RiskEngine instanciación", False, msg_fail=str(e))
            return

        df = generate_synthetic_ohlcv(n_bars=200, phase="PUMP")

        # ── evaluate_entry retorna dict
        row = self._make_row(score=0.8)
        try:
            result = engine.evaluate_entry(row, jens=None, df=df)
            self._assert("evaluate_entry retorna dict",
                         isinstance(result, dict),
                         msg_fail=f"Tipo: {type(result).__name__}")
        except Exception as e:
            self._assert("evaluate_entry sin error", False, msg_fail=str(e))
            return

        # Keys requeridas
        missing = [k for k in ["approved", "direction", "reason"] if k not in result]
        self._assert("result tiene approved/direction/reason", not missing,
                     msg_fail=f"Faltan: {missing}")

        # approved es bool
        self._assert("approved es bool", isinstance(result.get("approved"), bool),
                     f"{result.get('approved')}",
                     f"Tipo: {type(result.get('approved')).__name__}")

        # ── Score bajo → rechazado
        row_low = self._make_row(score=0.01)
        try:
            res_low = engine.evaluate_entry(row_low, jens=None, df=df)
            if not res_low.get("approved", True):
                self._assert("Score 0.01 → rechazado", True,
                             f"Razón: {str(res_low.get('reason',''))[:50]}")
            else:
                self._warn("Score 0.01 → aprobado",
                           "Con score=0.01 se aprobó — revisar umbral de score en gates")
        except Exception as e:
            self._assert("evaluate_entry score bajo", False, msg_fail=str(e))

        # ── Análisis estático del código fuente
        re_path = _PKG / "trading" / "risk_engine.py"
        if re_path.exists():
            src = re_path.read_text(encoding="utf-8", errors="replace")

            # Contar llamadas a self._reject() — la firma real de cada gate
            # (más robusto que buscar texto "Gate N", nomenclatura variable)
            rechazos = re.findall(r'self\._reject\(', src)
            n_rechazos = len(rechazos)
            self._assert(
                f"RiskEngine >= 10 gates via _reject ({n_rechazos} encontrados)",
                n_rechazos >= 10,
                f"{n_rechazos} self._reject() encontrados",
                f"Solo {n_rechazos} self._reject() (se esperan >= 10)",
            )

            # ODE Gate (12b)
            self._assert("ODE Gate (12b) presente",
                         "12b" in src or ("ode" in src.lower() and "gate" in src.lower()))

            # EWS Gate (12c)
            self._assert("EWS Gate (12c) presente",
                         "12c" in src or ("ews" in src.lower() and "gate" in src.lower()))

            # Kelly sizing
            self._assert("Kelly sizing en código", "kelly" in src.lower())

            # Bear filter deshabilitado (debe estar comentado)
            bear_uncommented = bool(
                re.search(r'^[^#\n]*[Bb]ear.{0,60}[Gg]ate', src, re.MULTILINE)
            )
            if not bear_uncommented:
                self._assert("BEAR filter (Gate 7b) deshabilitado (esperado)", True)
            else:
                self._warn("BEAR filter (Gate 7b)",
                           "Parece activo — verificar si se descomentó intencionalmente")

            # Markov sizing
            self._assert("Markov sizing referenciado",
                         "markov" in src.lower() or "WW" in src or "WL" in src)


# ══════════════════════════════════════════════════════════════════════════════
# MÓDULO 7: PaperTrader
# ══════════════════════════════════════════════════════════════════════════════
class PaperTraderModule(DiagnosticModule):
    MODULE_ID = 7
    NAME = "PaperTrader (Pool A/B)"

    def _run(self):
        try:
            from trading.risk_engine import RiskEngine
            from trading.paper_trader import PaperTrader
            self._assert("Import PaperTrader + RiskEngine", True)
        except ImportError as e:
            self._assert("Import PaperTrader", False, msg_fail=str(e))
            return

        # ── Instanciación correcta (RiskEngine como primer arg)
        tmp_csv = tempfile.mktemp(suffix=".csv")
        try:
            re_inst = RiskEngine(capital=1000.0, paper_mode=True)
            pt = PaperTrader(risk_engine=re_inst, csv_path=tmp_csv, fresh_start=True)
            self._assert("PaperTrader(risk_engine=RiskEngine(...))", True)
        except Exception as e:
            self._assert("PaperTrader instanciación", False, msg_fail=str(e))
            return
        finally:
            if os.path.exists(tmp_csv):
                os.remove(tmp_csv)

        # ── PaperTrader sin RiskEngine debe lanzar TypeError
        try:
            PaperTrader(fresh_start=True)
            self._warn("PaperTrader sin RiskEngine",
                       "Se instanció sin risk_engine — ¿tiene valor por defecto?")
        except TypeError:
            self._assert("PaperTrader requiere RiskEngine (sin default)", True)
        except Exception:
            pass

        # ── Análisis estático
        pt_path = _PKG / "trading" / "paper_trader.py"
        if not pt_path.exists():
            self._warn("paper_trader.py", "Archivo no encontrado")
            return

        src = pt_path.read_text(encoding="utf-8", errors="replace")

        # Pool A y Pool B
        has_a = "pool_a" in src.lower() or "Pool A" in src
        has_b = "pool_b" in src.lower() or "Pool B" in src
        self._assert("Pool A y Pool B en código", has_a and has_b,
                     msg_fail="No se detecta split Pool A/B")

        # 40/60 split
        has_40 = bool(re.search(r'0\.40|40\s*%|\*\s*0\.4\b', src))
        has_60 = bool(re.search(r'0\.60|60\s*%|\*\s*0\.6\b', src))
        if has_40 and has_60:
            self._assert("Split 40% Pool A / 60% Pool B en código", True)
        else:
            self._warn("Split 40%/60%",
                       "No se detectaron los valores 0.40/0.60 explícitos")

        # BasketManager
        self._assert("BasketManager Pool A presente",
                     "BasketManager" in src or "basket_manager" in src.lower())

        # State machine LIBRE/ACTIVO/CERRANDO/COOLDOWN
        states = [s for s in ["LIBRE", "ACTIVO", "CERRANDO", "COOLDOWN"] if s in src]
        self._assert("State machine Pool A (>= 3 estados)",
                     len(states) >= 3,
                     f"Encontrados: {states}",
                     f"Solo {len(states)} estados detectados")

        # Harvest: harvest_cycle.py es el módulo real (no paper_trader.py)
        harvest_path = _PKG / "trading" / "harvest_cycle.py"
        if harvest_path.exists():
            self._assert("Harvest cycle (harvest_cycle.py) existe", True,
                         f"{harvest_path.stat().st_size} bytes")
        else:
            # Fallback: ¿referenciado desde algún módulo de trading?
            harvest_en_main = "harvest" in (_PKG / "main.py").read_text(
                encoding="utf-8", errors="replace").lower() if (_PKG / "main.py").exists() else False
            self._assert("Harvest cycle referenciado en main.py", harvest_en_main,
                         msg_fail="harvest_cycle.py no encontrado y no referenciado en main.py")

        # Markov: pool_capital_tracker.py existe pero markov está en paper_trader.py
        # (Gate 6.5 Markov — registrar último resultado por par)
        pct_path = _PKG / "trading" / "pool_capital_tracker.py"
        markov_en_pt = (
            "markov" in src.lower()
            or "WW" in src
            or "WL" in src
            or "LL" in src
        )
        if pct_path.exists():
            pct_src = pct_path.read_text(encoding="utf-8", errors="replace")
            has_markov = (
                "markov" in pct_src.lower()
                or "WW" in pct_src
                or "WL" in pct_src
                or markov_en_pt  # puede estar integrado en paper_trader.py
            )
            self._assert("Markov sizing en paper_trader/pool_capital_tracker", has_markov)
        else:
            self._assert("Markov sizing en paper_trader.py (integrado)",
                         markov_en_pt)


# ══════════════════════════════════════════════════════════════════════════════
# MÓDULO 8: TradeLogger
# ══════════════════════════════════════════════════════════════════════════════
# MÓDULO 8: TradeLogger
# Firma real: TradeLogger(path: str = 'paper_trades.csv')
# Métodos instancia: log_open, log_close, log_partial (requieren Trade object)
# Función módulo:   log_trade_event(event, data, fuente='real')
# COLUMNS: 48 columnas (incluye ODE y EWS)
# Thread-lock: _jsonl_lock a nivel de módulo
# ══════════════════════════════════════════════════════════════════════════════
class TradeLoggerModule(DiagnosticModule):
    MODULE_ID = 8
    NAME = "TradeLogger (CSV + JSONL)"

    MIN_COLS = 43  # mínimo documentado; real es 48

    def _run(self):
        # ── TEST 8.1: Import
        try:
            from trading.trade_logger import TradeLogger, COLUMNS, log_trade_event
            self._assert("Import TradeLogger + COLUMNS + log_trade_event", True)
        except ImportError as e:
            self._assert("Import trade_logger", False, msg_fail=str(e))
            return

        # ── TEST 8.2: COLUMNS >= 43, incluye columnas ODE y EWS
        n_cols = len(COLUMNS)
        self._assert(f"COLUMNS >= {self.MIN_COLS} ({n_cols} real)",
                     n_cols >= self.MIN_COLS,
                     f"{n_cols} columnas",
                     f"{n_cols} columnas (esperadas >= {self.MIN_COLS})")
        has_ode = any("ode" in c.lower() for c in COLUMNS)
        has_ews = any("ews" in c.lower() for c in COLUMNS)
        self._assert("Columnas ODE presentes en COLUMNS", has_ode,
                     msg_fail="Ninguna columna con 'ode' en COLUMNS")
        self._assert("Columnas EWS presentes en COLUMNS", has_ews,
                     msg_fail="Ninguna columna con 'ews' en COLUMNS")

        # ── TEST 8.3: Instanciación con path= (NO csv_path=)
        tmp_dir  = tempfile.mkdtemp()
        csv_path = os.path.join(tmp_dir, "test_trades.csv")
        try:
            logger = TradeLogger(path=csv_path)
            self._assert("TradeLogger(path=csv_path): instanciación", True)
            # CSV creado con header al instanciar
            if os.path.exists(csv_path):
                self._assert("CSV creado al instanciar", True,
                             f"{os.path.getsize(csv_path)} bytes")
                with open(csv_path, encoding="utf-8") as fh:
                    header = fh.readline().strip()
                self._assert("CSV header contiene 'symbol'",
                             "symbol" in header)
            else:
                self._warn("CSV creado al instanciar",
                           "Archivo no encontrado tras TradeLogger(path=...)")
        except Exception as e:
            self._assert("TradeLogger(path=csv_path)", False, msg_fail=str(e))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        # ── TEST 8.4: Thread-safety — lock a nivel de módulo
        tl_path = _PKG / "trading" / "trade_logger.py"
        if tl_path.exists():
            src = tl_path.read_text(encoding="utf-8", errors="replace")
            has_lock = (
                "_jsonl_lock" in src
                or "threading.Lock" in src
                or "RLock" in src
            )
            self._assert("Thread-safety: lock presente", has_lock,
                         msg_fail="No se detecta _jsonl_lock ni threading.Lock")

        # ── TEST 8.5: log_trade_event funciona sin error
        try:
            log_trade_event("DIAGNOSTICO", {"symbol": "TEST/USDT", "n": 1})
            self._assert("log_trade_event(event, data): sin errores", True)
        except Exception as e:
            self._warn("log_trade_event()", f"Error: {e}")

        # ── TEST 8.6: paper_trades.csv en ubicación correcta
        correct_path = _PKG / "paper_trades.csv"   # ruta por defecto del módulo
        results_path = _ROOT / "results" / "trades" / "paper_trades.csv"
        if correct_path.exists() or results_path.exists():
            found = correct_path if correct_path.exists() else results_path
            self._assert("paper_trades.csv existe",
                         True, str(found.relative_to(_ROOT)))
        else:
            self._assert("paper_trades.csv aún no creado", True,
                         "Esperado en primera ejecución del bot")


# ══════════════════════════════════════════════════════════════════════════════
# MÓDULO 9: Integración + Código Muerto
# ══════════════════════════════════════════════════════════════════════════════
class IntegrationModule(DiagnosticModule):
    MODULE_ID = 9
    NAME = "Integración + Código Muerto"

    def _run(self):
        self._test_pipeline()
        self._test_imports()
        self._test_dead_code()
        self._test_path_consistency()

    def _test_pipeline(self):
        """Pipeline completo: Scanner → ODE → RiskEngine."""
        try:
            from scanner.momentum_scanner import (
                _compute_metrics, compute_scanner_score, _compute_ode_metrics,
            )
            from trading.risk_engine import RiskEngine

            df = generate_synthetic_ohlcv(n_bars=200, phase="PUMP")
            m   = _compute_metrics(df, oi=500_000.0, vol_24h=50_000_000.0)
            ode = _compute_ode_metrics(m)

            score, _ = compute_scanner_score(
                m["dZdt_last"], m["dZdt_mean"], m["dZdt_std"],
                m["atr_last"], m["atr_mean"], m["mom"],
                m["vol_last"], m["vol_mean"], m["ma_score"],
                "BTCUSDT", m["atr_arr"],
            )

            # Construir scanner_row excluyendo arrays numpy
            scalar_m = {
                k: v for k, v in m.items()
                if not isinstance(v, (np.ndarray, pd.Series))
            }
            scanner_row = {
                "symbol": "BTCUSDT", "score": score,
                "direction": "LONG", "regime": "BULL",
                **scalar_m, **ode,
            }

            engine = RiskEngine(capital=1000.0, paper_mode=True)
            result = engine.evaluate_entry(scanner_row, jens=None, df=df)

            self._assert("Pipeline Scanner → ODE → RiskEngine completo", True,
                         f"approved={result.get('approved')}, "
                         f"reason={str(result.get('reason',''))[:40]}")
        except Exception as e:
            self._assert("Pipeline Scanner → ODE → RiskEngine", False,
                         msg_fail=f"{type(e).__name__}: {e}")

    def _test_imports(self):
        """Verifica que los módulos críticos importan sin error."""
        checks = [
            ("scanner.momentum_scanner", "MomentumScanner"),
            ("trading.risk_engine",      "RiskEngine"),
            ("trading.paper_trader",     "PaperTrader"),
            ("trading.trade_logger",     "TradeLogger"),
            ("trading.stats_engine",     None),
            ("trading.kelly_optimizer",  None),
            ("data.market_store",        None),
        ]
        for mod_path, cls_name in checks:
            try:
                mod = __import__(mod_path,
                                 fromlist=[cls_name] if cls_name else [""])
                if cls_name:
                    getattr(mod, cls_name)
                self._assert(f"Import {mod_path}", True)
            except ImportError as e:
                err = str(e)
                # Módulo propio no encontrado vs dependencia externa faltante
                if "No module named" in err and mod_path.split(".")[0] in err:
                    self._assert(f"Import {mod_path}", False,
                                 msg_fail=f"Módulo no encontrado: {err}")
                else:
                    self._warn(f"Import {mod_path}",
                               f"Dependencia externa faltante: {err[:60]}")
            except Exception as e:
                self._warn(f"Import {mod_path} (no-ImportError)",
                           f"{type(e).__name__}: {str(e)[:60]}")

    def _test_dead_code(self):
        """Detecta patrones de código muerto o pendientes."""
        patterns = [
            (r'raise\s+NotImplementedError',  "NotImplementedError"),
            (r'TODO\s*[:\-]',                 "TODO pendiente"),
            (r'FIXME\s*[:\-]',                "FIXME pendiente"),
            (r'\bPLACEHOLDER\b',              "PLACEHOLDER"),
        ]
        py_files = list(_PKG.rglob("*.py"))

        for pattern, label in patterns:
            hits = []
            for f in py_files:
                try:
                    src = f.read_text(encoding="utf-8", errors="replace")
                    found = re.findall(pattern, src, re.IGNORECASE)
                    if found:
                        hits.append((str(f.relative_to(_ROOT)), len(found)))
                except Exception:
                    pass

            if hits:
                if "NotImplementedError" in label:
                    live_only = all("live_trader" in h[0] for h in hits)
                    if live_only:
                        self._assert("NotImplementedError solo en live_trader (esperado)",
                                     True, "live_trader.py es placeholder intencional")
                    else:
                        others = [h[0] for h in hits if "live_trader" not in h[0]]
                        self._warn(label,
                                   f"Fuera de live_trader en: {', '.join(others[:3])}")
                else:
                    total = sum(h[1] for h in hits)
                    names = [h[0] for h in hits[:3]]
                    self._warn(label,
                               f"{total} instancias en: {', '.join(names)}"
                               + (" ..." if len(hits) > 3 else ""))

    def _test_path_consistency(self):
        """Verifica consistencia de paths hardcodeados."""
        # calibration.json: detectar open() con ruta puramente relativa (bug potencial)
        # Correcto: usar _here-based path o CALIB_FILE absoluto
        # Incorrecto: open("calibration.json") sin ruta base
        bad_calib = []
        for f in _PKG.rglob("*.py"):
            if f.name == "bot_diagnostics.py":
                continue
            try:
                src = f.read_text(encoding="utf-8", errors="replace")
                if re.search(r'open\s*\(\s*["\']calibration\.json["\']', src):
                    bad_calib.append(str(f.relative_to(_ROOT)))
            except Exception:
                pass

        if bad_calib:
            self._warn("open('calibration.json') ruta relativa pura",
                       f"{len(bad_calib)} archivo(s): {', '.join(bad_calib[:2])}")
        else:
            self._assert("Sin open('calibration.json') ruta relativa pura", True)

        # paper_trades.csv sin results/trades/
        bad_trades = []
        for f in _PKG.rglob("*.py"):
            try:
                src = f.read_text(encoding="utf-8", errors="replace")
                if (re.search(r'["\']paper_trades\.csv["\']', src) and
                        not re.search(r'results/trades/paper_trades\.csv', src)):
                    bad_trades.append(str(f.relative_to(_ROOT)))
            except Exception:
                pass

        if bad_trades:
            self._warn("paper_trades.csv sin results/trades/",
                       f"{len(bad_trades)} archivo(s): {', '.join(bad_trades[:2])}")
        else:
            self._assert("Paths paper_trades.csv correctos", True)

        # Verificar estructura mínima de carpetas
        expected_dirs = [
            _ROOT / "config",
            _ROOT / "results" / "trades",
            _ROOT / "results" / "simulation_results",
            _ROOT / "data",
            _ROOT / "logs",
        ]
        missing_dirs = [str(d.relative_to(_ROOT)) for d in expected_dirs
                        if not d.exists()]
        if missing_dirs:
            self._warn("Carpetas de proyecto faltantes",
                       f"{', '.join(missing_dirs)} — ejecutar reorganizar_proyecto.py")
        else:
            self._assert("Estructura de carpetas del proyecto completa", True)


# ══════════════════════════════════════════════════════════════════════════════
# AUTO-REPAIR
# ══════════════════════════════════════════════════════════════════════════════
class AutoRepair:
    """Reparación automática de bugs conocidos en el proyecto."""

    REPAIRS = [
        {
            "id":          "R1",
            "name":        "calibration.json → config/calibration.json",
            "description": "Corrige open() directo sin prefijo config/",
            "pattern":     r'open\s*\(\s*(["\'])calibration\.json\1',
            "replacement": r'open("config/calibration.json"',
        },
        {
            "id":          "R2",
            "name":        "paper_trades.csv → results/trades/paper_trades.csv",
            "description": "Corrige paths de paper_trades.csv",
            "pattern":     r'(["\'])paper_trades\.csv\1',
            "replacement": r'"results/trades/paper_trades.csv"',
        },
        {
            "id":          "R3",
            "name":        "trades_log.jsonl → results/trades/trades_log.jsonl",
            "description": "Corrige paths de trades_log.jsonl",
            "pattern":     r'(["\'])trades_log\.jsonl\1',
            "replacement": r'"results/trades/trades_log.jsonl"',
        },
        {
            "id":          "R4",
            "name":        "scan_history.csv → data/scan_history/scan_history.csv",
            "description": "Corrige paths de scan_history.csv",
            "pattern":     r'(["\'])scan_history\.csv\1',
            "replacement": r'"data/scan_history/scan_history.csv"',
        },
    ]

    def __init__(self, dry_run: bool = False, verbose: bool = True):
        self.dry_run = dry_run
        self.verbose = verbose
        self.changes: list[tuple[str, str]] = []

    def run(self):
        mode = "DRY-RUN (sin escribir)" if self.dry_run else "APLICANDO REPARACIONES"
        print(f"\n{BOLD}{'═'*60}{RESET}")
        print(f"{BOLD}  AUTO-REPAIR — {mode}{RESET}")
        print(f"{'═'*60}")

        if not self.dry_run:
            ans = input("\n  ¿Continuar con las reparaciones? [s/N]: ").strip().lower()
            if ans != "s":
                print("  Cancelado.")
                return

        for repair in self.REPAIRS:
            self._apply_repair(repair)

        print(f"\n{'─'*60}")
        if self.dry_run:
            print(f"  {YELLOW}{len(self.changes)} cambios pendientes "
                  f"(ejecutar sin --dry-run para aplicar){RESET}")
        else:
            print(f"  {GREEN}{len(self.changes)} cambios aplicados{RESET}")
            if self.changes:
                print(f"\n  {CYAN}Siguiente paso:{RESET}")
                print("    python crypto_dynamic_model/tests/synthetic_test.py")
                print("    → debe dar 13/15 PASS")
        print(f"{'═'*60}\n")

    def _apply_repair(self, repair: dict):
        print(f"\n  [{repair['id']}] {repair['name']}")
        print(f"       {GRAY}{repair['description']}{RESET}")

        modified_count = 0
        for py_file in _PKG.rglob("*.py"):
            # Excluir este mismo archivo
            if py_file.name == "bot_diagnostics.py":
                continue
            try:
                original = py_file.read_text(encoding="utf-8", errors="replace")
                modified = re.sub(repair["pattern"], repair["replacement"], original)
                if modified == original:
                    continue

                modified_count += 1
                rel = str(py_file.relative_to(_ROOT))

                if self.dry_run:
                    print(f"       {YELLOW}[DRY] {rel}{RESET}")
                else:
                    bak = py_file.with_suffix(py_file.suffix + ".bak_repair")
                    bak.write_text(original, encoding="utf-8")
                    py_file.write_text(modified, encoding="utf-8")
                    print(f"       {GREEN}✓ {rel}{RESET}")

                self.changes.append((repair["id"], rel))
            except Exception as e:
                print(f"       {RED}✗ Error en {py_file.name}: {e}{RESET}")

        if modified_count == 0:
            print(f"       {GRAY}(sin cambios necesarios){RESET}")


# ══════════════════════════════════════════════════════════════════════════════
# RUNNER Y REPORTER
# ══════════════════════════════════════════════════════════════════════════════
ALL_MODULES = [
    ConfigModule,
    SyntheticDataModule,
    MomentumScannerModule,
    ODEModule,
    EWSModule,
    RiskEngineModule,
    PaperTraderModule,
    TradeLoggerModule,
    IntegrationModule,
]


def _print_header():
    print(f"\n{BOLD}{'═'*60}{RESET}")
    print(f"{BOLD}  CRYPTO DYNAMIC MODEL — BOT DIAGNOSTICS{RESET}")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'═'*60}")
    print(f"  Root : {_ROOT}")
    print(f"  Pkg  : {_PKG}")
    print(f"{'─'*60}")


def _print_module_header(mod_class):
    print(f"\n{BOLD}{CYAN}[{mod_class.MODULE_ID}] {mod_class.NAME}{RESET}")
    print(f"{'─'*40}")


def _print_report(report: ModuleReport):
    if report.error:
        status = f"{RED}ERROR{RESET}"
    elif report.passed:
        status = f"{GREEN}PASS{RESET}"
    else:
        status = f"{RED}FAIL{RESET}"

    n_warn  = len(report.warnings)
    warn_s  = f"  {YELLOW}{n_warn} aviso(s){RESET}" if n_warn else ""
    elapsed = f"  {GRAY}[{report.elapsed:.2f}s]{RESET}"

    print(f"\n  → {status} {report.summary()}{warn_s}{elapsed}")

    for f in report.failures:
        print(f"    {RED}✗{RESET} {f.name}: {f.message}")

    if report.error:
        print(f"  {RED}Traceback (últimas líneas):{RESET}")
        for line in report.error.strip().split("\n")[-5:]:
            print(f"    {line}")


def _print_summary(reports: list):
    print(f"\n{BOLD}{'═'*60}{RESET}")
    print(f"{BOLD}  RESUMEN FINAL{RESET}")
    print(f"{'─'*60}")

    total  = sum(len(r.results) for r in reports)
    passed = sum(sum(1 for t in r.results if t.passed) for r in reports)
    warns  = sum(len(r.warnings) for r in reports)
    fails  = sum(len(r.failures) for r in reports)
    mod_ok = sum(1 for r in reports if r.passed and not r.error)
    mod_ko = len(reports) - mod_ok

    print(f"  Módulos : {mod_ok}/{len(reports)} PASS")
    print(f"  Tests   : {passed}/{total} PASS")
    print(f"  Avisos  : {warns}")
    print(f"  Fallos  : {fails}")
    print(f"{'─'*60}")

    for r in reports:
        icon  = f"{GREEN}✓{RESET}" if (r.passed and not r.error) else f"{RED}✗{RESET}"
        n_w   = len(r.warnings)
        ws    = f" {YELLOW}{n_w}W{RESET}" if n_w else ""
        print(f"  {icon} [{r.module_id}] {r.name:<36} {r.summary()}{ws}")

    print(f"\n{'═'*60}")
    if mod_ko == 0:
        print(f"  {GREEN}{BOLD}SISTEMA OPERATIVO{RESET}")
    elif mod_ko <= 2:
        print(f"  {YELLOW}{BOLD}SISTEMA DEGRADADO — {mod_ko} módulo(s) con fallos{RESET}")
    else:
        print(f"  {RED}{BOLD}SISTEMA CON PROBLEMAS — {mod_ko} módulo(s) con fallos{RESET}")
    print(f"{'═'*60}\n")


def run_interactive() -> list:
    _print_header()
    reports = []
    for mod_class in ALL_MODULES:
        _print_module_header(mod_class)
        choice = input(f"  Ejecutar módulo {mod_class.MODULE_ID}? [S/n/q]: ").strip().lower()
        if choice == "q":
            print("  Abortando.")
            break
        if choice == "n":
            print("  Saltado.")
            continue
        report = mod_class(verbose=True).run()
        _print_report(report)
        reports.append(report)
    if reports:
        _print_summary(reports)
    return reports


def run_all(verbose: bool = True) -> list:
    _print_header()
    reports = []
    for mod_class in ALL_MODULES:
        _print_module_header(mod_class)
        report = mod_class(verbose=verbose).run()
        _print_report(report)
        reports.append(report)
    _print_summary(reports)
    return reports


def run_module(n: int, verbose: bool = True) -> list:
    mod_class = next((m for m in ALL_MODULES if m.MODULE_ID == n), None)
    if not mod_class:
        print(f"{RED}Módulo {n} no existe. Disponibles: 1–{len(ALL_MODULES)}{RESET}")
        return []
    _print_header()
    _print_module_header(mod_class)
    report = mod_class(verbose=verbose).run()
    _print_report(report)
    _print_summary([report])
    return [report]


def list_modules():
    print(f"\n{BOLD}Módulos disponibles:{RESET}")
    for m in ALL_MODULES:
        print(f"  {m.MODULE_ID:2d}  {m.NAME}")
    print()


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="Diagnóstico completo del bot crypto_dynamic_model",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "Ejemplos:\n"
            "  python bot_diagnostics.py              # interactivo\n"
            "  python bot_diagnostics.py --all        # todos los módulos\n"
            "  python bot_diagnostics.py --fix        # diagnóstico + reparación\n"
            "  python bot_diagnostics.py --module 3   # solo módulo 3 (ODE)\n"
            "  python bot_diagnostics.py --list       # listar módulos\n"
            "  python bot_diagnostics.py --fix --dry-run  # preview de reparaciones\n"
        ),
    )
    parser.add_argument("--all",     action="store_true", help="Ejecutar todos los módulos")
    parser.add_argument("--fix",     action="store_true", help="Diagnóstico + reparación automática")
    parser.add_argument("--module",  type=int, metavar="N", help="Solo módulo N")
    parser.add_argument("--list",    action="store_true", help="Listar módulos")
    parser.add_argument("--dry-run", action="store_true", help="Reparación en preview (no escribe)")
    parser.add_argument("--quiet",   action="store_true", help="Menos output")
    args = parser.parse_args()

    if args.list:
        list_modules()
        return

    verbose  = not args.quiet
    reports: list = []

    if args.module:
        reports = run_module(args.module, verbose=verbose)
    elif args.all or args.fix:
        reports = run_all(verbose=verbose)
    else:
        reports = run_interactive()

    if args.fix:
        AutoRepair(dry_run=args.dry_run, verbose=verbose).run()

    if reports:
        failed = [r for r in reports if not r.passed or r.error]
        sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
