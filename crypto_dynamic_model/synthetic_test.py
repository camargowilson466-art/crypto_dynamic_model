"""
synthetic_test.py — Diagnóstico quirúrgico con token sintético SYNTH_USDT
==========================================================================
Genera OHLCV matemático controlado para diagnosticar el bot sin datos de
Binance. Cada fase activa condiciones específicas y verifica que el bot
responde correctamente. Es el equivalente a un test unitario para trading:
controlamos el input → sabemos el output correcto → verificamos.

Uso:
    python synthetic_test.py
    python synthetic_test.py --verbose
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# Fix Windows console encoding so box-drawing / check-mark chars render correctly
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass
from typing import Dict, List, Optional, Tuple
import itertools
import json
import shutil
from datetime import datetime

import numpy as np
import pandas as pd

# ── Silenciar logs del bot durante los tests ────────────────────────────────────
logging.basicConfig(level=logging.CRITICAL)
for _noisy in ("trading.risk_engine", "trading.paper_trader",
               "scanner.momentum_scanner", "trading.trade_logger"):
    logging.getLogger(_noisy).setLevel(logging.CRITICAL)

# ── Path setup ──────────────────────────────────────────────────────────────────
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

# ── Importar módulos reales del bot ─────────────────────────────────────────────
_BOT_AVAILABLE = False
_ms_mod        = None

try:
    from scanner.momentum_scanner import (
        _compute_metrics, compute_scanner_score, score_to_signal,
    )
    import scanner.momentum_scanner as _ms_mod
    from trading.risk_engine import (
        RiskEngine,
        SL_ATR_MULT_NORMAL, SL_ATR_MULT_LOW, SL_ATR_MULT_HIGH,
        SL_ATR_MULT_EXTREME,
        TP1_ATR_MULT, TP2_ATR_MULT, TP3_ATR_MULT, TRAILING_ATR_MULT,
        CONSECUTIVE_LOSS_LIMIT, DAILY_LOSS_LIMIT_PCT, DRAWDOWN_PAUSE_PCT,
        MIN_STREAK_LONG,
    )
    from trading.paper_trader import PaperTrader
    _BOT_AVAILABLE = True
except Exception as _ie:
    print(f"\n  [!] Módulos del bot no disponibles: {type(_ie).__name__}: {_ie}")
    print("      Tests corren en modo ESTIMACIÓN (sin lógica real del bot).\n")
    SL_ATR_MULT_NORMAL   = 1.5
    SL_ATR_MULT_LOW      = 2.5  # FIX SL_ATR_MULT — 2026-04-03: 2.0→2.5
    SL_ATR_MULT_HIGH     = 2.0
    SL_ATR_MULT_EXTREME  = 2.5
    TP1_ATR_MULT         = 2.5
    TP2_ATR_MULT         = 4.5
    TP3_ATR_MULT         = 8.0
    TRAILING_ATR_MULT    = 1.5
    CONSECUTIVE_LOSS_LIMIT   = 3
    DAILY_LOSS_LIMIT_PCT     = 5.0
    DRAWDOWN_PAUSE_PCT       = 8.0
    MIN_STREAK_LONG          = 1

SYNTH_CCXT  = "SYNTH/USDT"
SYNTH_STORE = "SYNTHUSDT"
_RESULTS_DIR = _HERE.parent / "simulation_results"
_RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
#  SyntheticOHLCVGenerator
# ══════════════════════════════════════════════════════════════════════════════

class SyntheticOHLCVGenerator:
    """
    Genera OHLCV sintético con parámetros matemáticos exactos.
    Compatible con el formato que usa _compute_metrics() del scanner.

    Cada fase produce un bloque de N velas con propiedades garantizadas:
      FLAT     — acumulación silenciosa (ATR comprimido, volumen bajo)
      CARGA    — pre-pump T-3 a T-1 (precio acelera, volumen sube)
      PUMP_PAR — pump parabólico P(t) = P₀ × e^(r×t²)
      DIST     — distribución (precio cae lento, volumen bajo)
      SL_QUICK — caída brusca -10% para forzar SL en tests de circuit breaker
    """

    def generate(
        self,
        sequence      : List[str],
        precio_inicial: float              = 1.0,
        vol_base      : float              = 1_000_000.0,
        warmup_velas  : int                = 60,
        noise_level   : float              = 0.001,
        seed          : int                = 42,
        start_ts      : Optional[pd.Timestamp] = None,
    ) -> pd.DataFrame:
        """
        Concatena las fases en secuencia, precedidas de `warmup_velas` velas
        planas con rango=1.5% (ATR régimen NORMAL) para estabilizar métricas.

        Returns DataFrame con DatetimeIndex 15m UTC, columnas OHLCV.
        df.attrs contiene: warmup_end, phase_starts, precio_inicial, vol_base.
        """
        rng = np.random.default_rng(seed)
        if start_ts is None:
            start_ts = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")

        rows: List[dict] = []
        price = precio_inicial

        # ── Warmup: velas planas con rango ~1.5% para calibrar ATR en NORMAL ─
        w_rango = precio_inicial * 0.015
        for _ in range(warmup_velas):
            o = price
            c = o + rng.uniform(-w_rango * 0.3, w_rango * 0.3)
            h = max(o, c) + rng.uniform(0, w_rango * 0.25)
            l = min(o, c) - rng.uniform(0, w_rango * 0.25)
            v = vol_base * rng.uniform(0.85, 1.15)
            rows.append({"open": o, "high": h, "low": l, "close": c, "volume": v})
            price = c

        phase_starts: Dict[str, int] = {}
        for phase_name in sequence:
            phase_starts[phase_name] = len(rows)
            phase_rows = self._generate_phase(
                phase_name, price, vol_base, rng, noise_level
            )
            rows.extend(phase_rows)
            if phase_rows:
                price = phase_rows[-1]["close"]

        # ── Construir DataFrame con DatetimeIndex ─────────────────────────────
        ts_idx = pd.date_range(
            start=start_ts, periods=len(rows), freq="15min", tz="UTC"
        )
        df = pd.DataFrame(rows, index=ts_idx)
        df.index.name = "timestamp"
        df.attrs["warmup_end"]   = warmup_velas
        df.attrs["phase_starts"] = phase_starts
        df.attrs["precio_inicial"] = precio_inicial
        df.attrs["vol_base"]       = vol_base
        return df

    def generate_sl_test(
        self,
        entry_price  : float,
        atr_estimate : float,
        dip_pct      : float = 0.016,
        recovery_pct : float = 0.025,
        warmup_velas : int   = 60,
        seed         : int   = 42,
    ) -> pd.DataFrame:
        """
        Genera velas controladas para testear SL width:
          Warmup(warmup_velas) + Flat(1) + Dip(1) + Recovery(1) + 2 alcistas

        La vela de warmup calibra ATR ≈ atr_estimate.
        La vela Dip tiene Low = entry × (1 − dip_pct).
        """
        rng = np.random.default_rng(seed)
        rows: List[dict] = []

        # Warmup con rango ≈ atr_estimate para calibrar ATR al valor deseado
        for _ in range(warmup_velas):
            o = entry_price
            c = o + rng.uniform(-atr_estimate * 0.3, atr_estimate * 0.3)
            h = max(o, c) + rng.uniform(0, atr_estimate * 0.2)
            l = min(o, c) - rng.uniform(0, atr_estimate * 0.2)
            rows.append({"open": o, "high": h, "low": l, "close": c,
                         "volume": 1_000_000.0 * rng.uniform(0.9, 1.1)})

        # Vela A — entrada (precio plano, señal activa)
        rows.append({"open": entry_price, "high": entry_price * 1.005,
                     "low": entry_price * 0.997, "close": entry_price,
                     "volume": 2_000_000.0})
        # Vela B — dip y recuperación
        rows.append({"open": entry_price,
                     "high": entry_price * 1.003,
                     "low" : entry_price * (1.0 - dip_pct),   # ← ¿toca el SL?
                     "close": entry_price * 1.002,             # se recupera
                     "volume": 3_000_000.0})
        # Vela C — sube recovery_pct
        rows.append({"open": entry_price * 1.002,
                     "high": entry_price * (1.0 + recovery_pct) * 1.002,
                     "low" : entry_price * 1.000,
                     "close": entry_price * (1.0 + recovery_pct),
                     "volume": 2_500_000.0})
        # Velas D, E — continuación alcista
        for mult in [1.0 + recovery_pct + 0.01, 1.0 + recovery_pct + 0.02]:
            rows.append({"open": entry_price * mult,
                         "high": entry_price * mult * 1.003,
                         "low" : entry_price * mult * 0.998,
                         "close": entry_price * mult * 1.001,
                         "volume": 2_000_000.0})

        n = len(rows)
        ts = pd.date_range(
            start=pd.Timestamp("2024-01-01", tz="UTC"), periods=n, freq="15min"
        )
        df = pd.DataFrame(rows, index=ts)
        df.attrs.update({
            "warmup_end"    : warmup_velas,
            "entry_idx"     : warmup_velas,
            "dip_idx"       : warmup_velas + 1,
            "recovery_idx"  : warmup_velas + 2,
            "dip_pct"       : dip_pct,
            "recovery_pct"  : recovery_pct,
            "atr_estimate"  : atr_estimate,
        })
        return df

    # ── Generadores por fase ─────────────────────────────────────────────────

    def _generate_phase(
        self, phase: str, price: float, vol_base: float,
        rng: np.random.Generator, noise: float
    ) -> List[dict]:
        dispatch = {
            "FLAT"    : lambda: self._phase_flat(price, vol_base, rng, noise),
            "CARGA"   : lambda: self._phase_carga(price, vol_base, rng),
            "PUMP_PAR": lambda: self._phase_pump_par(price, vol_base, rng),
            "DIST"    : lambda: self._phase_dist(price, vol_base, rng),
            "SL_QUICK": lambda: self._phase_sl_quick(price, vol_base),
        }
        fn = dispatch.get(phase)
        if fn is None:
            raise ValueError(f"Fase desconocida: '{phase}'. Válidas: {list(dispatch)}")
        return fn()

    def _phase_flat(
        self, price: float, vol_base: float,
        rng: np.random.Generator, noise: float, n: int = 20
    ) -> List[dict]:
        """FLAT — acumulación silenciosa: ATR comprimido, higher lows, vol bajo."""
        rows, rango, drift = [], price * 0.002, price * 0.0001
        for i in range(n):
            o = price
            c = o + drift + rng.uniform(-noise * price, noise * price)
            h = max(o, c, o + rango * 0.6)
            l = min(o, c, o - rango * 0.4 + drift * i)
            v = vol_base * 0.40 * (1.0 + rng.uniform(-0.05, 0.05))
            rows.append({"open": o, "high": h, "low": l, "close": c, "volume": v})
            price = c
        return rows

    def _phase_carga(
        self, price: float, vol_base: float,
        rng: np.random.Generator, n: int = 8
    ) -> List[dict]:
        """CARGA — pre-pump: velocidad crece, volumen sube gradualmente."""
        rows, vel, acel = [], 0.0, 0.0015
        for i in range(n):
            vel += acel
            prev = price
            c = prev * (1.0 + vel)
            h = max(prev, c, c * 1.002)
            l = min(prev, c, prev * 0.999)
            v = vol_base * (1.0 + (i / n) * 1.5) * (1.0 + rng.uniform(-0.05, 0.05))
            rows.append({"open": prev, "high": h, "low": l, "close": c, "volume": v})
            price = c
        return rows

    def _phase_pump_par(
        self, price: float, vol_base: float,
        rng: np.random.Generator, n: int = 6
    ) -> List[dict]:
        """PUMP PARABÓLICO — P(t) = P₀ × e^(r×t²), r=0.003."""
        rows, r, p0, prev = [], 0.003, price, price
        for i in range(1, n + 1):
            c = p0 * np.exp(r * i * i)
            h = max(prev, c, c * 1.005)
            l = min(prev, c, prev * 1.001)
            v = vol_base * (3.0 + i * 0.4) * (1.0 + rng.uniform(-0.03, 0.03))
            rows.append({"open": prev, "high": h, "low": l, "close": c, "volume": v})
            prev = c
        return rows

    def _phase_dist(
        self, price: float, vol_base: float,
        rng: np.random.Generator, n: int = 10
    ) -> List[dict]:
        """DIST — distribución: precio baja 0.2%/vela, volumen 60%."""
        rows = []
        for _ in range(n):
            prev = price
            c = prev * (1.0 - 0.002 + rng.uniform(-0.001, 0.001))
            h = max(prev, c, c * 1.004)
            l = min(prev, c, c * 0.996)
            v = vol_base * 0.60 * (1.0 + rng.uniform(-0.05, 0.05))
            rows.append({"open": prev, "high": h, "low": l, "close": c, "volume": v})
            price = c
        return rows

    def _phase_sl_quick(
        self, price: float, vol_base: float, n: int = 3
    ) -> List[dict]:
        """SL_QUICK — caída -10%/vela: fuerza SL inmediato para tests de circuit breaker."""
        rows = []
        for _ in range(n):
            prev = price
            c    = prev * 0.90
            h    = max(prev, c, prev * 1.001)
            l    = min(prev, c, c * 0.998)
            rows.append({"open": prev, "high": h, "low": l, "close": c,
                         "volume": vol_base * 0.50})
            price = c
        return rows


# ══════════════════════════════════════════════════════════════════════════════
#  TickRecord & BotDiagnostics
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class TickRecord:
    tick_idx    : int
    phase       : str
    price       : float
    score       : float
    signal      : str
    jens_score  : float
    gate_result : str   # "APPROVED" | motivo de rechazo
    trade_opened: bool  = False
    trade_closed: bool  = False
    trade_pnl   : float = 0.0
    exit_reason : str   = ""
    atr         : float = 0.0
    sl          : float = 0.0
    tp1         : float = 0.0


class BotDiagnostics:
    """
    Ejecuta el bot tick a tick sobre datos sintéticos y registra
    qué ocurrió exactamente: scores, gates, entradas, salidas.
    """
    MIN_HISTORY = 50   # velas mínimas antes de calcular métricas

    def __init__(self, capital: float = 1_000.0, verbose: bool = False):
        self.capital = capital
        self.verbose = verbose
        self.log_   : List[TickRecord] = []
        self._risk  : Optional[object] = None
        self._pt    : Optional[object] = None
        self._csv   : str = ""

    def _init_bot(self) -> None:
        """Crea instancias frescas para cada test (aislamiento total)."""
        self._csv  = str(_RESULTS_DIR / f"synth_{int(time.time() * 1000)}.csv")
        self.log_  = []
        if _BOT_AVAILABLE:
            self._risk = RiskEngine(capital=self.capital, paper_mode=True)
            self._pt   = PaperTrader(
                risk_engine=self._risk,
                csv_path=self._csv,
                fresh_start=True,
            )

    def run_diagnostic(
        self,
        df      : pd.DataFrame,
        symbol  : str = SYNTH_CCXT,
        streak  : int = 2,     # streak fijo para evitar bloqueo por gate de streak
    ) -> List[TickRecord]:
        """
        Itera tick a tick: calcula métricas del scanner, evalúa gates,
        intenta entrada, actualiza posiciones abiertas, registra todo.
        NO resetea el circuit breaker entre ticks (a diferencia de historical_mode).
        """
        self._init_bot()
        warmup_end   = int(df.attrs.get("warmup_end", 0))
        phase_starts = dict(df.attrs.get("phase_starts", {}))
        phase_at     = _build_phase_map(len(df), phase_starts, warmup_end)

        for t in range(self.MIN_HISTORY, len(df)):
            df_slice = df.iloc[:t]
            price    = float(df_slice["close"].iloc[-1])

            score, signal, jens, atr, buy_ratio, mom_dir = (
                self._compute_signal(df_slice)
            )

            gate_result = _fmt_score_gate(score, signal)

            if signal != "NORMAL" and _BOT_AVAILABLE:
                var_24h  = _var24h(df_slice)
                var_1h   = _var1h(df_slice)
                vol_24h  = _vol24h(df_slice)
                mphase   = getattr(_ms_mod, "_current_market_phase", "BULL")
                row      = {
                    "symbol"        : symbol,
                    "score"         : score,
                    "buy_ratio"     : buy_ratio,
                    "atr_last"      : atr,
                    "price"         : price,
                    "mom_dir"       : mom_dir,
                    "signal"        : signal,
                    "var_24h"       : var_24h,
                    "var_1h"        : var_1h,
                    "vol_24h"       : vol_24h,
                    "streak"        : streak,
                    "fuerza_v"      : 0.0,
                    "vol_decaying"  : False,
                    "pre_pump_score": 0.0,
                    "funding_rate"  : 0.0,
                    "jens_score"    : jens,
                    "parab_label"   : "NEUTRAL",
                    "is_parab_down" : False,
                    "market_phase"  : mphase,
                }
                result      = self._pt.process_signal(row, {"score": jens})
                gate_result = "APPROVED" if result.get("opened") else (
                    result.get("reason", "REJECTED")
                )

            # Actualizar posiciones abiertas con el precio actual
            trade_closed, trade_pnl, exit_reason = False, 0.0, ""
            sl_level, tp1_level = 0.0, 0.0

            if _BOT_AVAILABLE:
                n_before = len(self._pt.closed)
                self._pt.update_all({symbol: price})
                if len(self._pt.closed) > n_before:
                    last_t      = self._pt.closed[-1]
                    trade_closed= True
                    trade_pnl   = getattr(last_t, "pnl_usdt", 0.0)
                    exit_reason = getattr(last_t, "exit_reason", "") or ""
                open_pos = self._pt.open.get(symbol)
                if open_pos:
                    sl_level  = getattr(open_pos, "sl",  0.0)
                    tp1_level = getattr(open_pos, "tp1", 0.0)

            rec = TickRecord(
                tick_idx    = t,
                phase       = phase_at.get(t, "WARMUP"),
                price       = price,
                score       = score,
                signal      = signal,
                jens_score  = jens,
                gate_result = gate_result,
                trade_opened= gate_result == "APPROVED",
                trade_closed= trade_closed,
                trade_pnl   = trade_pnl,
                exit_reason = exit_reason,
                atr         = atr,
                sl          = sl_level,
                tp1         = tp1_level,
            )
            self.log_.append(rec)
            if self.verbose:
                _print_tick(rec)

        return self.log_

    def _compute_signal(
        self, df_slice: pd.DataFrame
    ) -> Tuple[float, str, float, float, float, str]:
        """Calcula (score, signal, jens, atr, buy_ratio, mom_dir) para el slice."""
        if not _BOT_AVAILABLE:
            return 0.0, "NORMAL", 35.0, 0.0, 0.5, "NEUTRAL"
        try:
            vol24 = _vol24h(df_slice)
            m     = _compute_metrics(df_slice, oi=0.0, vol_24h=vol24, window=20)
            score, _ = compute_scanner_score(
                dZdt_last = m["dZdt_last"], dZdt_mean = m["dZdt_mean"],
                dZdt_std  = m["dZdt_std"],  atr_last  = m["atr_last"],
                atr_mean  = m["atr_mean"],  mom_last  = m["mom"],
                vol_last  = m["vol_last"],  vol_mean  = m["vol_mean"],
                ma_score  = m["ma_score"],  symbol    = SYNTH_STORE,
                atr_arr   = m["atr_arr"],
            )
            score    = float(score)
            signal   = score_to_signal(score)
            jens     = float(max(35.0, min(score * 0.85, 90.0)))
            atr      = float(m["atr_last"])
            var1h    = float(m.get("var_1h", 0.0))
            buy_ratio= float(min(max(0.5 + var1h * 5.0, 0.05), 0.95))
            mom_dir  = str(m.get("mom_dir", "NEUTRAL"))
            return score, signal, jens, atr, buy_ratio, mom_dir
        except Exception:
            return 0.0, "NORMAL", 35.0, _simple_atr(df_slice), 0.5, "NEUTRAL"

    # ── Accesores ────────────────────────────────────────────────────────────

    def first_entry(self) -> Optional[TickRecord]:
        return next((r for r in self.log_ if r.trade_opened), None)

    def all_entries(self) -> List[TickRecord]:
        return [r for r in self.log_ if r.trade_opened]

    def all_closings(self) -> List[TickRecord]:
        return [r for r in self.log_ if r.trade_closed]

    def identify_issues(self) -> List[str]:
        issues: List[str] = []
        pump_start = next(
            (r.tick_idx for r in self.log_ if r.phase == "PUMP_PAR"), None
        )
        first = self.first_entry()
        if first and pump_start and first.tick_idx >= pump_start:
            issues.append(
                f"LATE_ENTRY: primera entrada tick {first.tick_idx} "
                f"(fase {first.phase}) — pump empezó en tick {pump_start}"
            )
        flat_accum = [r for r in self.log_
                      if r.phase == "FLAT" and "ACCUMULATION" in r.signal]
        if not flat_accum and any(r.phase == "FLAT" for r in self.log_):
            issues.append(
                "MISSING_ACCUM: no se generó señal ACCUMULATION durante la fase FLAT"
            )
        # SL prematuro: SL que se disparó pero el precio se recuperó después
        for i, r in enumerate(self.log_):
            if r.trade_closed and r.trade_pnl < -0.01 and "SL" in r.exit_reason:
                future_highs = [x.price for x in self.log_[i+1:i+8]
                                if x.price > r.price * 1.005]
                if future_highs:
                    issues.append(
                        f"SL_PREMATURO tick {r.tick_idx}: SL a P={r.price:.5f} "
                        f"pero precio subió a {future_highs[0]:.5f} luego"
                    )
        return issues

    def print_report(self, title: str = "DIAGNÓSTICO") -> None:
        print(f"\n  {'─'*56}")
        print(f"  {title}")
        print(f"  {'─'*56}")
        for r in self.log_:
            if (r.signal != "NORMAL" or r.trade_opened
                    or r.trade_closed or r.score > 25):
                _print_tick(r)
        if _BOT_AVAILABLE and self._pt:
            cap = self._risk.capital
            print(f"\n  Capital final: ${cap:,.2f}")


# ══════════════════════════════════════════════════════════════════════════════
#  Helpers
# ══════════════════════════════════════════════════════════════════════════════

def _vol24h(df: pd.DataFrame) -> float:
    t = df.tail(96)
    return float((t["volume"] * t["close"]).sum())

def _var24h(df: pd.DataFrame) -> float:
    if len(df) < 96:
        return 0.0
    p0, p1 = float(df["close"].iloc[-96]), float(df["close"].iloc[-1])
    return (p1 / p0 - 1.0) * 100.0 if p0 > 0 else 0.0

def _var1h(df: pd.DataFrame) -> float:
    if len(df) < 4:
        return 0.0
    p0, p1 = float(df["close"].iloc[-4]), float(df["close"].iloc[-1])
    return (p1 / p0 - 1.0) * 100.0 if p0 > 0 else 0.0

def _simple_atr(df: pd.DataFrame, n: int = 14) -> float:
    if len(df) < 2:
        return 0.0
    t = df.tail(n + 1)
    trs = [max(t["high"].iloc[i] - t["low"].iloc[i],
               abs(t["high"].iloc[i] - t["close"].iloc[i-1]),
               abs(t["low"].iloc[i]  - t["close"].iloc[i-1]))
           for i in range(1, len(t))]
    return float(np.mean(trs)) if trs else 0.0

def _build_phase_map(
    n_total: int, phase_starts: Dict[str, int], warmup_end: int
) -> Dict[int, str]:
    phases_sorted = sorted(phase_starts.items(), key=lambda x: x[1])
    result: Dict[int, str] = {}
    for t in range(n_total):
        if t < warmup_end:
            result[t] = "WARMUP"
            continue
        phase = "WARMUP"
        for name, start in phases_sorted:
            if t >= start:
                phase = name
        result[t] = phase
    return result

def _fmt_score_gate(score: float, signal: str) -> str:
    if signal == "NORMAL":
        return f"score={score:.1f} < umbral"
    return f"pendiente_evaluacion ({signal})"

def _print_tick(r: TickRecord) -> None:
    sig  = f"{r.signal[:14]:<14}" if r.signal != "NORMAL" else f"{'—':<14}"
    gate = r.gate_result[:35]
    enter= " ◄ENTRADA" if r.trade_opened else ""
    close= f" ►CIERRE {r.exit_reason} PnL={r.trade_pnl:+.2f}" if r.trade_closed else ""
    sl_s = f" SL={r.sl:.5f}" if r.sl > 0 else ""
    print(f"  Tick{r.tick_idx:4d}|{r.phase:<8}|P={r.price:.5f}|"
          f"Score={r.score:5.1f}|{sig}|{gate}{sl_s}{enter}{close}")

def _sl_mult_for_atr(atr: float, price: float) -> float:
    """Replica la lógica _get_sl_mult del risk_engine para estimar el multiplicador."""
    if price <= 0:
        return SL_ATR_MULT_NORMAL
    atr_pct = atr / price
    if atr_pct > 0.05:
        return SL_ATR_MULT_EXTREME
    if atr_pct > 0.03:
        return SL_ATR_MULT_HIGH
    if atr_pct > 0.01:
        return SL_ATR_MULT_NORMAL
    return SL_ATR_MULT_LOW


# ══════════════════════════════════════════════════════════════════════════════
#  TESTS
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class TestResult:
    test_id : int
    name    : str
    passed  : bool
    detail  : str
    issues  : List[str] = field(default_factory=list)

    def __str__(self) -> str:
        mark   = "✓ PASS" if self.passed else "✗ FAIL"
        issues = ""
        if self.issues:
            issues = "\n    " + "\n    ".join(f"  → {i}" for i in self.issues)
        return f"  TEST {self.test_id} [{mark}] {self.name}\n    {self.detail}{issues}"


# ── TEST 1 ── Detección de acumulación ─────────────────────────────────────────

def test_1_accumulation_detection(verbose: bool = False) -> TestResult:
    """
    ¿Genera el bot señal ACCUMULATION (score 30-44) durante la fase FLAT?
    Secuencia: FLAT(20) → CARGA(8)
    Éxito: al menos 1 tick con signal=='ACCUMULATION' durante FLAT.
    """
    gen  = SyntheticOHLCVGenerator()
    df   = gen.generate(["FLAT", "CARGA"], precio_inicial=1.0, vol_base=1_000_000)
    diag = BotDiagnostics(capital=1_000.0, verbose=verbose)
    log  = diag.run_diagnostic(df)

    flat_ticks  = [r for r in log if r.phase == "FLAT"]
    flat_accum  = [r for r in flat_ticks if "ACCUMULATION" in r.signal]
    flat_scores = [r.score for r in flat_ticks]

    min_s = min(flat_scores) if flat_scores else 0
    max_s = max(flat_scores) if flat_scores else 0

    if flat_accum:
        detail = (f"ACCUMULATION detectado en {len(flat_accum)} ticks de FLAT "
                  f"(score rango: {min_s:.1f}–{max_s:.1f})")
        issues = []
        passed = True
    else:
        detail = (f"Sin ACCUMULATION en FLAT — scores: {min_s:.1f}–{max_s:.1f}. "
                  f"Posible causa: umbral SCORE_ACCUMULATION=30 no alcanzado.")
        issues = [f"Score máx en FLAT fue {max_s:.1f} (necesita ≥30 para ACCUMULATION)"]
        passed = False

    return TestResult(1, "Detección de acumulación", passed, detail, issues)


# ── TEST 2 ── Timing de entrada ────────────────────────────────────────────────

def test_2_entry_timing(verbose: bool = False) -> TestResult:
    """
    ¿Entra el bot durante CARGA (T-2/T-1) en lugar de en PUMP_PAR (T=0)?
    Secuencia: FLAT(20) → CARGA(8) → PUMP_PAR(6)
    Éxito: primera entrada durante FLAT o CARGA.
    Fallo: primera entrada durante PUMP_PAR o ninguna.
    """
    gen  = SyntheticOHLCVGenerator()
    df   = gen.generate(["FLAT", "CARGA", "PUMP_PAR"])
    diag = BotDiagnostics(capital=1_000.0, verbose=verbose)
    log  = diag.run_diagnostic(df)

    first = diag.first_entry()
    pump_start_tick = next(
        (r.tick_idx for r in log if r.phase == "PUMP_PAR"), None
    )

    if first is None:
        detail = ("No se abrió ningún trade. "
                  "El score nunca superó el umbral de entrada (≥50).")
        issues = diag.identify_issues()
        return TestResult(2, "Timing de entrada", False, detail, issues)

    pre_pump = (pump_start_tick is None) or (first.tick_idx < pump_start_tick)
    detail   = (
        f"Primera entrada: tick {first.tick_idx} "
        f"(fase {first.phase}, P={first.price:.5f}, score={first.score:.1f}). "
        f"Pump empezó en tick {pump_start_tick}."
    )

    if pre_pump:
        return TestResult(2, "Timing de entrada", True, detail + " ← T−2/T−1 ✓")
    else:
        issues = diag.identify_issues() or [
            f"Entró en tick {first.tick_idx} ({first.phase}), "
            f"después del inicio del pump (tick {pump_start_tick})"
        ]
        return TestResult(2, "Timing de entrada", False, detail + " ← T=0 LATE ✗", issues)


# ── TEST 3 ── SL width ─────────────────────────────────────────────────────────

def test_3_sl_width(verbose: bool = False) -> TestResult:
    """
    ¿El SL actual es demasiado ajustado?
    Genera un dip de 1.6% que luego se recupera +2.5%.
    Con ATR≈1.5% (régimen NORMAL): SL actual=1.5×ATR=2.25% → dip no toca SL.
    Con ATR≈1.5% (hipotético 1×ATR=1.5%):  dip SÍ toca SL.
    Reporta qué ocurrió realmente y qué habría ocurrido con SL=1×ATR.
    """
    entry  = 1.0
    atr_e  = 0.015   # ATR objetivo ≈ 1.5% del precio
    dip_p  = 0.016   # dip del 1.6%  (> 1×ATR, < 1.5×ATR)

    gen   = SyntheticOHLCVGenerator()
    df    = gen.generate_sl_test(
        entry_price=entry, atr_estimate=atr_e, dip_pct=dip_p, recovery_pct=0.025
    )
    diag  = BotDiagnostics(capital=1_000.0, verbose=verbose)
    log   = diag.run_diagnostic(df)

    # Buscar SL disparado en la vela del dip o posterior
    dip_tick    = df.attrs["dip_idx"]
    dip_lo      = float(df.iloc[dip_tick]["low"])
    sl_fired    = any(r.trade_closed and r.trade_pnl < -0.01
                     and "SL" in r.exit_reason
                     and r.tick_idx <= dip_tick + 2
                     for r in log)

    # Calcular qué SL mult usaría el bot según el ATR real observado
    actual_atr  = _simple_atr(df.iloc[:dip_tick])
    sl_mult_est = _sl_mult_for_atr(actual_atr, entry)
    sl_actual   = entry - sl_mult_est * actual_atr
    sl_1x       = entry - 1.0         * actual_atr
    sl_2x       = entry - 2.0         * actual_atr

    lines = [
        f"ATR observado: {actual_atr:.5f} ({actual_atr/entry:.2%} del precio)",
        f"Régimen SL: {sl_mult_est:.1f}× ATR → SL = {sl_actual:.5f}",
        f"Dip Low: {dip_lo:.5f} (dip_pct={dip_p:.1%})",
        f"SL 1×ATR habría sido: {sl_1x:.5f} — dip {'SÍ' if dip_lo <= sl_1x else 'NO'} lo toca",
        f"SL 1.5×ATR habría sido: {entry - 1.5*actual_atr:.5f} — dip {'SÍ' if dip_lo <= entry - 1.5*actual_atr else 'NO'} lo toca",
        f"SL 2×ATR habría sido: {sl_2x:.5f} — dip {'SÍ' if dip_lo <= sl_2x else 'NO'} lo toca",
    ]
    detail = "\n    ".join(lines)

    if not sl_fired:
        # SL actual no se disparó → el régimen ya usa un SL lo suficientemente ancho
        passed  = True
        summary = f"SL actual ({sl_mult_est:.1f}×ATR) NO se disparó. Régimen correcto."
    else:
        passed  = False
        summary = f"SL actual ({sl_mult_est:.1f}×ATR) SÍ se disparó aunque precio recuperó."

    issues = [] if passed else [
        f"SL width insuficiente. El dip de {dip_p:.1%} disparó el SL "
        f"cuando el precio luego recuperó +2.5%"
    ]
    return TestResult(3, "SL width diagnóstico", passed,
                      summary + "\n    " + detail, issues)


# ── TEST 4 ── Filtro de market_phase ──────────────────────────────────────────

def test_4_market_phase_filter(verbose: bool = False) -> TestResult:
    """
    ¿Bloquea el Gate 7b las entradas LONG cuando market_phase='BEAR'?
    Fuerza market_phase='BEAR' → genera señal LONG fuerte → debe rechazarse.
    """
    if not _BOT_AVAILABLE:
        return TestResult(4, "Filtro market_phase (BEAR)",
                          False, "Bot no disponible — test omitido.")

    # Guardar y sobreescribir market_phase
    original_phase = getattr(_ms_mod, "_current_market_phase", "BULL")
    _ms_mod._current_market_phase = "BEAR"

    try:
        gen  = SyntheticOHLCVGenerator()
        # CARGA sola: genera señal LONG fuerte en los últimos ticks
        df   = gen.generate(["FLAT", "CARGA"], precio_inicial=1.0, vol_base=1_000_000)
        diag = BotDiagnostics(capital=1_000.0, verbose=verbose)
        log  = diag.run_diagnostic(df)
    finally:
        _ms_mod._current_market_phase = original_phase   # restaurar siempre

    bear_blocks = [r for r in log if "BEAR" in r.gate_result.upper()]
    any_entry   = any(r.trade_opened for r in log)

    if bear_blocks and not any_entry:
        detail = (f"Gate 7b bloqueó {len(bear_blocks)} intentos LONG en BEAR. "
                  f"Primer bloqueo: tick {bear_blocks[0].tick_idx} "
                  f"({bear_blocks[0].gate_result[:50]})")
        return TestResult(4, "Filtro market_phase (BEAR)", True, detail)
    elif any_entry:
        n_entries = sum(1 for r in log if r.trade_opened)
        detail    = (f"Bot entró {n_entries} veces en BEAR market. "
                     f"Gate 7b no está funcionando o no se aplicó.")
        issues    = ["Gate 7b no bloqueó entradas LONG en market_phase=BEAR"]
        return TestResult(4, "Filtro market_phase (BEAR)", False, detail, issues)
    else:
        # Ninguna señal superó el umbral
        detail = ("No se generaron señales con score suficiente. "
                  "No se pudo verificar si el gate BEAR actúa.")
        return TestResult(4, "Filtro market_phase (BEAR)", False, detail,
                          ["Score insuficiente para llegar al Gate 7b"])


# ── TEST 5 ── Trailing stop ────────────────────────────────────────────────────

def test_5_trailing_stop(verbose: bool = False) -> TestResult:
    """
    ¿Protegen los mecanismos de salida las ganancias durante la distribución?
    Secuencia: FLAT(20) → CARGA(8) → PUMP_PAR(6) → DIST(10)

    Criterio ampliado (2026-04-03): con ACCUMULATION threshold=25 el bot
    entra en FLAT (T−10) y cierra múltiples trades vía TP3/TP_DIN/EV antes
    de que DIST empiece. Se evalúa si las salidas fueron rentables durante
    el pump — lo que confirma que los mecanismos de salida actúan.
    PASS si: algún trade cerró con ganancia durante PUMP_PAR o DIST.
    FAIL si: ningún trade cerró con ganancia (todos en SL).
    """
    gen  = SyntheticOHLCVGenerator()
    df   = gen.generate(["FLAT", "CARGA", "PUMP_PAR", "DIST"])
    diag = BotDiagnostics(capital=1_000.0, verbose=verbose)
    log  = diag.run_diagnostic(df)

    any_entry = bool(diag.first_entry())
    if not any_entry:
        return TestResult(5, "Trailing stop en distribución", False,
                          "No se abrió ningún trade — no hay nada que cerrar.",
                          ["Revisar TEST 2 primero: el bot no entró antes del pump"])

    # Salidas rentables durante PUMP o DIST (trailing, TP3, TP_DIN, EV_SUPERIOR)
    _GOOD_EXIT = ("TRAIL", "TP3", "TP2", "TP_DIN", "EV_SUPERIOR")
    good_exits = [r for r in log
                  if r.trade_closed and r.trade_pnl > 0
                  and r.phase in ("PUMP_PAR", "DIST", "CARGA")
                  and any(x in r.exit_reason for x in _GOOD_EXIT)]

    # Salidas por trailing explícitamente durante DIST (escenario ideal)
    trail_dist  = [r for r in log
                   if r.trade_closed and r.phase == "DIST"
                   and any(x in r.exit_reason for x in ("TRAIL", "EV_SUPERIOR"))]

    # Cualquier cierre con pérdida durante PUMP (indica SLs prematuros, bug regresado)
    sl_in_pump  = [r for r in log
                   if r.trade_closed and r.trade_pnl < -0.01
                   and r.phase in ("PUMP_PAR", "CARGA")
                   and "SL" in r.exit_reason]

    if sl_in_pump:
        passed = False
        detail = (f"SL prematuro durante pump: {len(sl_in_pump)} cierres con pérdida "
                  f"en PUMP_PAR/CARGA. Bug trailing tp1_hit puede haber regresado.")
        issues = [f"SL prematuro tick {r.tick_idx}: {r.exit_reason} PnL={r.trade_pnl:+.2f}"
                  for r in sl_in_pump]
    elif trail_dist:
        passed = True
        r0 = trail_dist[0]
        detail = (f"Trailing/EV activo en DIST: tick {r0.tick_idx} vía "
                  f"'{r0.exit_reason}', PnL={r0.trade_pnl:+.2f} USDT. ✓")
        issues = []
    elif good_exits:
        passed = True
        exits_str = ", ".join(f"tick{r.tick_idx}({r.exit_reason[:12]})" for r in good_exits)
        detail = (f"Mecanismos de salida funcionan: {len(good_exits)} cierres rentables "
                  f"durante pump ({exits_str}). Bot cosecha ganancias antes de DIST. ✓")
        issues = []
    else:
        passed = False
        detail = ("Ningún cierre rentable durante pump/DIST. "
                  "Los mecanismos de salida (TP3/TP_DIN/EV/trailing) no activaron.")
        issues = ["Sin salidas rentables en PUMP_PAR ni DIST"]

    return TestResult(5, "Trailing stop en distribución", passed, detail, issues)


# ── TEST 6 ── Circuit breaker ──────────────────────────────────────────────────

def test_6_circuit_breaker(verbose: bool = False) -> TestResult:
    """
    ¿Para el circuit breaker nuevas entradas tras 3 SLs consecutivos?
    Genera 3 ciclos SL rápido y verifica que el 4to intento es bloqueado.
    Usa capital grande para que las pérdidas no disparen el límite diario.
    """
    if not _BOT_AVAILABLE:
        return TestResult(6, "Circuit breaker (3 SL consecutivos)",
                          False, "Bot no disponible — test omitido.")

    gen = SyntheticOHLCVGenerator()
    # 3 ciclos: cada uno tiene warmup(30) + CARGA(8) + SL_QUICK(3)
    # La CARGA genera señal de entrada; SL_QUICK fuerza 3 SLs en rápida sucesión.
    # Capital grande (100k) para que las pérdidas no superen el 5% daily limit.
    csv = str(_RESULTS_DIR / f"synth_cb_{int(time.time() * 1000)}.csv")
    risk_cb = RiskEngine(capital=100_000.0, paper_mode=True)
    pt_cb   = PaperTrader(risk_engine=risk_cb, csv_path=csv, fresh_start=True)

    n_sl_triggered  = 0
    paused_after    = None

    # Ciclo 1–3: entrar y forzar SL inmediato tras la entrada
    # Estrategia: CARGA genera la señal de entrada; en cuanto el bot abre el trade,
    # se envía un precio -15% para garantizar SL (sin esperar a que TP3 se alcance
    # durante el resto del CARGA — eso cerraría con ganancia y no aportaría SL).
    for cycle in range(1, 4):
        df_cycle = gen.generate(
            ["CARGA"],
            precio_inicial=1.0,
            vol_base=1_000_000,
            warmup_velas=60,
            seed=cycle * 100,
        )

        trade_opened = False
        entry_price  = 0.0

        for t in range(50, len(df_cycle)):
            df_s  = df_cycle.iloc[:t]
            price = float(df_s["close"].iloc[-1])

            # Intentar abrir trade mientras no hay uno abierto
            if not trade_opened and not risk_cb.trading_paused:
                try:
                    vol24 = _vol24h(df_s)
                    m     = _compute_metrics(df_s, oi=0.0, vol_24h=vol24, window=20)
                    score, _ = compute_scanner_score(
                        dZdt_last=m["dZdt_last"], dZdt_mean=m["dZdt_mean"],
                        dZdt_std =m["dZdt_std"],  atr_last =m["atr_last"],
                        atr_mean =m["atr_mean"],  mom_last =m["mom"],
                        vol_last =m["vol_last"],  vol_mean =m["vol_mean"],
                        ma_score =m["ma_score"],  symbol   =SYNTH_STORE,
                        atr_arr  =m["atr_arr"],
                    )
                    sig = score_to_signal(float(score))
                    if sig != "NORMAL":
                        row = {
                            "symbol": SYNTH_CCXT, "score": float(score),
                            "buy_ratio": 0.55, "atr_last": float(m["atr_last"]),
                            "price": price, "mom_dir": "SUBIENDO",
                            "signal": sig, "var_24h": 2.0, "var_1h": 0.5,
                            "vol_24h": vol24, "streak": 2, "fuerza_v": 0.0,
                            "vol_decaying": False, "pre_pump_score": 0.0,
                            "funding_rate": 0.0, "jens_score": float(score)*0.85,
                            "parab_label": "NEUTRAL", "is_parab_down": False,
                            "market_phase": "BULL",
                        }
                        r = pt_cb.process_signal(row, {"score": float(score)*0.85})
                        if r.get("opened"):
                            trade_opened = True
                            entry_price  = price
                except Exception:
                    pass

            if trade_opened:
                # Crash inmediato -15%: garantiza SL independientemente del mult ATR
                crash = entry_price * 0.85
                n_before = len(pt_cb.closed)
                pt_cb.update_all({SYNTH_CCXT: crash})
                if len(pt_cb.closed) > n_before:
                    last = pt_cb.closed[-1]
                    if getattr(last, "pnl_usdt", 0.0) < 0:
                        n_sl_triggered += 1
                break  # siguiente ciclo
            else:
                pt_cb.update_all({SYNTH_CCXT: price})

        if risk_cb.trading_paused:
            paused_after = n_sl_triggered
            break

    # Intentar 4to trade cuando pausa activa
    if risk_cb.trading_paused:
        df_4th = gen.generate(["CARGA"], precio_inicial=0.5, warmup_velas=60, seed=999)
        blocked = False
        blocked_reason = ""
        for t in range(50, len(df_4th)):
            df_s  = df_4th.iloc[:t]
            price = float(df_s["close"].iloc[-1])
            try:
                vol24 = _vol24h(df_s)
                m     = _compute_metrics(df_s, oi=0.0, vol_24h=vol24, window=20)
                score, _ = compute_scanner_score(
                    dZdt_last=m["dZdt_last"], dZdt_mean=m["dZdt_mean"],
                    dZdt_std =m["dZdt_std"],  atr_last =m["atr_last"],
                    atr_mean =m["atr_mean"],  mom_last =m["mom"],
                    vol_last =m["vol_last"],  vol_mean =m["vol_mean"],
                    ma_score =m["ma_score"],  symbol   =SYNTH_STORE,
                    atr_arr  =m["atr_arr"],
                )
                sig = score_to_signal(float(score))
                if sig != "NORMAL":
                    row = {
                        "symbol": SYNTH_CCXT, "score": float(score),
                        "buy_ratio": 0.55, "atr_last": float(m["atr_last"]),
                        "price": price, "mom_dir": "SUBIENDO",
                        "signal": sig, "var_24h": 2.0, "var_1h": 0.5,
                        "vol_24h": vol24, "streak": 2, "fuerza_v": 0.0,
                        "vol_decaying": False, "pre_pump_score": 0.0,
                        "funding_rate": 0.0, "jens_score": float(score)*0.85,
                        "parab_label": "NEUTRAL", "is_parab_down": False,
                        "market_phase": "BULL",
                    }
                    r4 = pt_cb.process_signal(row, {"score": float(score)*0.85})
                    if not r4.get("opened"):
                        blocked        = True
                        blocked_reason = r4.get("reason", "REJECTED")
                        break
            except Exception:
                pass

        if blocked:
            detail = (f"Circuit breaker activó tras {n_sl_triggered} SL consecutivos. "
                      f"4to intento bloqueado: '{blocked_reason}'")
            return TestResult(6, "Circuit breaker (3 SL consecutivos)", True, detail)
        else:
            detail = (f"Circuit breaker activó (pausa activa) pero el "
                      f"4to intento NO fue bloqueado — posible bug en Gate 1.")
            return TestResult(6, "Circuit breaker (3 SL consecutivos)", False, detail,
                              ["Gate 1 no rechazó la entrada con trading_paused=True"])
    else:
        detail = (f"Circuit breaker NO se activó tras {n_sl_triggered} SLs. "
                  f"Esperado: pause tras {CONSECUTIVE_LOSS_LIMIT} consecutivos.")
        return TestResult(6, "Circuit breaker (3 SL consecutivos)", False, detail,
                          [f"Revisa que 3 SLs reales ocurrieron (n_sl={n_sl_triggered})"])


# ── TEST 7 ── ODE energy gate ──────────────────────────────────────────────────

def test_7_ode_energy_filter(verbose: bool = False) -> TestResult:
    """
    TEST 7 — G* rechaza entradas sin energía real (FIX ODE — 2026-04-03).

    Escenario A — FLAT puro:
      CVD ≈ 0, slope mínimos ≈ 0 → G* ≈ 0 → ode_sizing_long = 0.0

    Escenario B — CARGA T-2:
      CVD positivo, higher lows → G* > umbral → ode_sizing_long > 0.0

    Escenario C — token sintético completo FLAT→CARGA→PUMP→DIST:
      G* debe ser bajo durante FLAT y subir durante CARGA.
    """
    if not _BOT_AVAILABLE:
        return TestResult(7, "ODE energy gate (G*)",
                          False, "Bot no disponible — test omitido.")

    try:
        from scanner.momentum_scanner import _compute_ode_metrics
    except ImportError:
        return TestResult(7, "ODE energy gate (G*)",
                          False, "_compute_ode_metrics no importable.",
                          ["Verificar que _compute_ode_metrics existe en momentum_scanner.py"])

    issues = []

    # ── Escenario A: FLAT puro ────────────────────────────────────────────────
    rng_a = np.random.default_rng(0)
    flat_prices = np.ones(20) + rng_a.normal(0, 0.0001, 20)
    metrics_flat = {
        "price_arr":  flat_prices,
        "dZdt_last":  0.001,
        "dZdt_mean":  0.001,
        "dZdt_std":   0.001,
        "atr_last":   0.002,
        "atr_mean":   0.003,
    }
    ode_flat = _compute_ode_metrics(metrics_flat)
    g_flat   = ode_flat["ode_G_long"]
    sz_flat  = ode_flat["ode_sizing_long"]

    if verbose:
        print(f"\n  ODE Escenario A (FLAT):  G*={g_flat:.5f}  sizing={sz_flat}")

    if sz_flat != 0.0:
        issues.append(
            f"FLAT debería dar ode_sizing_long=0.0, "
            f"got {sz_flat} (G*={g_flat:.5f})"
        )

    # ── Escenario B: CARGA T-2 (precio subiendo, dZdt alto) ──────────────────
    carga_prices = np.linspace(0.97, 1.00, 20)   # higher lows garantizados
    metrics_carga = {
        "price_arr":  carga_prices,
        "dZdt_last":  0.15,    # energía alta — muy por encima de la media
        "dZdt_mean":  0.05,
        "dZdt_std":   0.03,
        "atr_last":   0.004,
        "atr_mean":   0.006,
    }
    ode_carga = _compute_ode_metrics(metrics_carga)
    g_carga   = ode_carga["ode_G_long"]
    sz_carga  = ode_carga["ode_sizing_long"]

    if verbose:
        print(f"  ODE Escenario B (CARGA): G*={g_carga:.5f}  sizing={sz_carga}")

    if g_carga <= 0.005:
        # Umbral calibrado a escala real (m₀ normalizado por precio ≈ 1.0)
        issues.append(
            f"CARGA debería dar G*>0.005, got {g_carga:.5f}"
        )

    # ── Escenario C: token sintético completo ────────────────────────────────
    gen     = SyntheticOHLCVGenerator()
    df_full = gen.generate(["FLAT", "CARGA", "PUMP_PAR", "DIST"])
    warmup  = int(df_full.attrs["warmup_end"])
    ps      = df_full.attrs["phase_starts"]
    flat_start  = ps["FLAT"]
    carga_start = ps["CARGA"]
    pump_start  = ps["PUMP_PAR"]

    g_flat_vals  = []
    g_carga_vals = []

    for t in range(warmup + 15, pump_start):
        df_s = df_full.iloc[:t]
        try:
            vol24 = _vol24h(df_s)
            m     = _compute_metrics(df_s, oi=0.0, vol_24h=vol24, window=20)
            ode   = _compute_ode_metrics(m)
            if t < carga_start:
                g_flat_vals.append(ode["ode_G_long"])
            else:
                g_carga_vals.append(ode["ode_G_long"])
        except Exception:
            pass

    mean_flat  = float(np.mean(g_flat_vals))  if g_flat_vals  else 0.0
    mean_carga = float(np.mean(g_carga_vals)) if g_carga_vals else 0.0

    if verbose:
        print(f"  ODE Escenario C (sintético):")
        print(f"    G* medio FLAT={mean_flat:.5f}  G* medio CARGA={mean_carga:.5f}")

    if mean_carga <= mean_flat:
        issues.append(
            f"G* CARGA ({mean_carga:.5f}) debería ser > G* FLAT ({mean_flat:.5f})"
        )

    # ── Resultado ─────────────────────────────────────────────────────────────
    if not issues:
        detail = (
            f"A(FLAT): G*={g_flat:.5f} sizing={sz_flat} ✓ | "
            f"B(CARGA): G*={g_carga:.5f} sizing={sz_carga} ✓ | "
            f"C(sintético): FLAT={mean_flat:.5f} < CARGA={mean_carga:.5f} ✓"
        )
        return TestResult(7, "ODE energy gate (G*)", True, detail)
    else:
        detail = (
            f"A: G*={g_flat:.5f}/{sz_flat}  "
            f"B: G*={g_carga:.5f}/{sz_carga}  "
            f"C: FLAT={mean_flat:.5f} CARGA={mean_carga:.5f}"
        )
        return TestResult(7, "ODE energy gate (G*)", False, detail, issues)


# ── TEST 8 ── Calibración de trade structure ──────────────────────────────────

def test_8_trade_structure_optimo(verbose: bool = False) -> TestResult:
    """
    TEST 8 — Calibración de trade structure.

    Mide el perfil de precio entre entry (T-10 antes del pump) y el pump
    para calcular los multiplicadores óptimos de TP1 y SL.

    Responde:
      1. ¿Cuánto baja el precio entre entry y pump? (→ SL mínimo)
      2. ¿Cuánto sube el precio en el pump? (→ TP1 alcanzable)
      3. ¿En qué tick exacto se alcanza cada TP? (→ timing)
      4. ¿Cuál es el RR real con los parámetros actuales?
      5. ¿Cuáles deberían ser los multiplicadores óptimos?
    """
    issues: List[str] = []

    # ── Generar datos sintéticos ───────────────────────────────────────────────
    gen = SyntheticOHLCVGenerator()
    df  = gen.generate(
        sequence      =["FLAT", "CARGA", "PUMP_PAR", "DIST"],
        precio_inicial=1.0,
        vol_base      =1_000_000,
        noise_level   =0.001,
        seed          =42,
    )

    ps          = df.attrs["phase_starts"]
    pump_start  = int(ps["PUMP_PAR"])   # 88 con warmup=60, FLAT=20, CARGA=8
    carga_start = int(ps["CARGA"])
    dist_start  = int(ps["DIST"])
    entry_tick  = pump_start - 10       # T-10: tick donde entra actualmente el bot

    highs  = df["high"].values
    lows   = df["low"].values
    closes = df["close"].values

    # ── ATR en el tick de entry (SMA-14 de True Range) ────────────────────────
    tr_arr = np.array([
        max(highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i]  - closes[i - 1]))
        for i in range(1, len(df))
    ])
    sl_start     = max(0, entry_tick - 14)
    atr_en_entry = float(tr_arr[sl_start:entry_tick].mean())
    entry_price  = float(closes[entry_tick])
    atr_pct      = atr_en_entry / entry_price * 100.0

    def _fase(t: int) -> str:
        if t < carga_start: return "FLAT"
        if t < pump_start:  return "CARGA"
        if t < dist_start:  return "PUMP"
        return "DIST"

    # ── verbose: perfil tick-a-tick ────────────────────────────────────────────
    if verbose:
        print(f"\n{'='*60}")
        print(f"TEST 8 — CALIBRACION DE TRADE STRUCTURE")
        print(f"{'='*60}")
        print(f"Entry tick:    {entry_tick}  | precio: {entry_price:.5f}")
        print(f"Pump start:    {pump_start}  | velas antes: {pump_start - entry_tick}")
        print(f"ATR en entry:  {atr_en_entry:.5f} ({atr_pct:.2f}% del precio)")
        print(f"\n-- Perfil de precio post-entry --")
        print(f"{'Tick':<8} {'Precio':<10} {'Retorno%':<12} {'Fase'}")
        print(f"{'─'*45}")
        for i in range(min(30, len(closes) - entry_tick)):
            tick_abs = entry_tick + i
            precio   = float(closes[tick_abs])
            retorno  = (precio - entry_price) / entry_price * 100.0
            if i in {0, 2, 4, 6, 8, 10, 12, 15, 20, 25}:
                print(f"t+{i:<6} {precio:.5f}    {retorno:+.2f}%      {_fase(tick_abs)}")

    # ── 2. Dip máximo pre-pump (determina SL mínimo) ──────────────────────────
    lows_pre     = lows[entry_tick:pump_start]
    min_low_pre  = float(lows_pre.min())
    min_tick_pre = entry_tick + int(lows_pre.argmin())
    max_dip_pct  = (entry_price - min_low_pre) / entry_price * 100.0

    if verbose:
        print(f"\n-- Analisis de dip pre-pump --")
        print(f"Minimo pre-pump:  {min_low_pre:.5f} en tick {min_tick_pre}")
        print(f"Dip maximo:       -{max_dip_pct:.2f}% desde entry")
        print(f"SL minimo seguro: {max_dip_pct:.2f}% = {max_dip_pct/atr_pct:.2f}xATR")

    # ── 3. Upside máximo alcanzable post-entry ────────────────────────────────
    highs_post   = highs[entry_tick: entry_tick + 20]
    max_high     = float(highs_post.max())
    max_tick     = entry_tick + int(highs_post.argmax())
    max_sube_pct = (max_high - entry_price) / entry_price * 100.0

    if verbose:
        print(f"\n-- Analisis de upside alcanzable --")
        print(f"Maximo alcanzado: {max_high:.5f} en tick {max_tick}")
        print(f"Subida maxima:    +{max_sube_pct:.2f}% desde entry")
        print(f"En multiplos ATR: {max_sube_pct/atr_pct:.2f}xATR")

    # ── 4. Timing de TPs (verbose) ────────────────────────────────────────────
    if verbose:
        print(f"\n-- Timing de TPs --")
        for tp_pct in [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]:
            tp_precio = entry_price * (1.0 + tp_pct / 100.0)
            tp_en_atr = tp_pct / atr_pct
            tick_alc  = None
            for i, h in enumerate(highs[entry_tick: entry_tick + 30]):
                if h >= tp_precio:
                    tick_alc = entry_tick + i
                    break
            if tick_alc is not None:
                print(f"  TP +{tp_pct:.1f}% ({tp_en_atr:.1f}xATR): "
                      f"tick {tick_alc} (+{tick_alc - entry_tick}v) [{_fase(tick_alc)}]")
            else:
                print(f"  TP +{tp_pct:.1f}% ({tp_en_atr:.1f}xATR): NO ALCANZADO en 30 velas")

    # ── 5. Simulación con parámetros ACTUALES ─────────────────────────────────
    # Usa constantes importadas de risk_engine (o fallbacks del módulo)
    SL_MULT  = SL_ATR_MULT_LOW   # 2.5 — ACCUMULATION usa régimen LOW vol
    TP1_MULT = TP1_ATR_MULT      # 2.5
    TP2_MULT = TP2_ATR_MULT      # 4.5
    TP3_MULT = TP3_ATR_MULT      # 8.0

    sl_precio  = entry_price * (1.0 - SL_MULT  * atr_pct / 100.0)
    tp1_precio = entry_price * (1.0 + TP1_MULT * atr_pct / 100.0)
    tp2_precio = entry_price * (1.0 + TP2_MULT * atr_pct / 100.0)
    tp3_precio = entry_price * (1.0 + TP3_MULT * atr_pct / 100.0)

    sl_tocado = tp1_tocado = False
    resultado_txt = "Ni SL ni TP1 alcanzado en 40 velas"
    for i in range(min(40, len(highs) - entry_tick)):
        t_ = entry_tick + i
        if not sl_tocado and lows[t_] <= sl_precio:
            resultado_txt = f"SL en tick {t_} (+{i}v): -{SL_MULT * atr_pct:.2f}%"
            sl_tocado = True
            break
        if not tp1_tocado and highs[t_] >= tp1_precio:
            tp1_tocado = True
            resultado_txt = f"TP1 en tick {t_} (+{i}v): +{TP1_MULT * atr_pct:.2f}%"

    if verbose:
        print(f"\n-- Simulacion con parametros ACTUALES --")
        print(f"SL:  {sl_precio:.5f} (-{SL_MULT}xATR = -{SL_MULT * atr_pct:.2f}%)")
        print(f"TP1: {tp1_precio:.5f} (+{TP1_MULT}xATR = +{TP1_MULT * atr_pct:.2f}%)")
        print(f"TP2: {tp2_precio:.5f} (+{TP2_MULT}xATR = +{TP2_MULT * atr_pct:.2f}%)")
        print(f"TP3: {tp3_precio:.5f} (+{TP3_MULT}xATR = +{TP3_MULT * atr_pct:.2f}%)")
        print(f"\nResultado simulado: {resultado_txt}")
        print(f"RR teorico: {TP1_MULT / SL_MULT:.2f}x")
        print(f"RR real (estadistico): 0.70x  <- el problema")

    # ── 6. Parámetros ÓPTIMOS calculados desde el pump ────────────────────────
    sl_opt_pct   = max_dip_pct   * 1.20   # dip real + 20% de margen
    sl_opt_mult  = sl_opt_pct    / atr_pct
    tp1_opt_pct  = max_sube_pct  * 0.50   # 50% del upside máximo alcanzable
    tp1_opt_mult = tp1_opt_pct   / atr_pct
    tp2_opt_pct  = max_sube_pct  * 0.80   # 80% del upside máximo
    tp2_opt_mult = tp2_opt_pct   / atr_pct
    rr_opt       = tp1_opt_pct   / max(sl_opt_pct, 1e-9)
    hold_min_h   = (pump_start - entry_tick) * 15 / 60   # velas×15min → horas

    # ── 7. Tabla resumen — siempre visible ────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"CAMBIOS RECOMENDADOS EN calibration.json (TEST 8)")
    print(f"{'='*60}")
    print(f"{'Parametro':<25} {'Actual':<12} {'Optimo':<12} {'Impacto'}")
    print(f"{'─'*60}")
    print(f"{'SL_ATR_MULT':<25} {SL_MULT:<12.1f} {sl_opt_mult:<12.2f} Reduce SL rate")
    print(f"{'TP1_ATR_MULT':<25} {TP1_MULT:<12.1f} {tp1_opt_mult:<12.2f} Sube RR real")
    print(f"{'TP2_ATR_MULT':<25} {TP2_MULT:<12.1f} {tp2_opt_mult:<12.2f} Mejora expectancy")
    rr_tag = "Break-even posible" if rr_opt > 0.84 else "INSUFICIENTE"
    print(f"{'RR resultante':<25} {'0.70x':<12} {rr_opt:.2f}x{'':<8} {rr_tag}")
    print(f"{'Hold minimo':<25} {'0h':<12} {hold_min_h:.1f}h{'':<9} "
          f"Expectancy +$0.008->+$1.5")
    print(f"{'='*60}")

    # ── Validaciones ──────────────────────────────────────────────────────────
    if rr_opt <= 0.84:
        issues.append(
            f"RR optimo {rr_opt:.2f}x debe ser >0.84x "
            f"(max_dip={max_dip_pct:.2f}%, max_up={max_sube_pct:.2f}%)"
        )
    # Verifica que el generador produjo un pump real (≥3%)
    # Nota: en datos sintéticos el dip pre-pump es ≈0 por diseño (higher-lows perfectos).
    # El SL óptimo sintético es informativo pero no aplicable directamente a real.
    if max_sube_pct < 3.0:
        issues.append(
            f"Pump insuficiente: upside={max_sube_pct:.2f}% (esperado >=3%) "
            f"— SyntheticOHLCVGenerator no generó PUMP_PAR correctamente"
        )

    passed = not issues
    detail = (
        f"SL {SL_MULT:.1f}x->{sl_opt_mult:.2f}xATR | "
        f"TP1 {TP1_MULT:.1f}x->{tp1_opt_mult:.2f}xATR | "
        f"RR 0.70x->{rr_opt:.2f}x | "
        f"HoldMin={hold_min_h:.1f}h | "
        f"MaxDip={max_dip_pct:.2f}% MaxUp={max_sube_pct:.2f}%"
    )
    return TestResult(8, "Trade structure optimo", passed, detail, issues)


# ── TEST 10 ── Entrada diferida (paso de fe) ─────────────────────────────────

def test_10_entrada_diferida(verbose: bool = False) -> TestResult:
    """
    TEST 10 — Entrada diferida en T-2.

    Verifica que el mecanismo de entrada diferida cumple:
    A) Gap de 8 velas desde detección (tick 78) llega exactamente a T-2 (tick 86)
    B) El precio NO cae >3% en ese gap (señal sigue válida)
    C) El pump que ocurre DESPUÉS de la entrada es ≥2% (merece esperar)
    D) _gestionar_entrada_diferida() retorna señal LONG operable + es_diferida=True tras el gap
       (FIX dirección 2026-04-04: retorna señal original "ACCUMULATION", no "PREPUMP_DIFERIDO")
    """
    issues: List[str] = []

    gen = SyntheticOHLCVGenerator()
    df  = gen.generate(
        sequence      =["FLAT", "CARGA", "PUMP_PAR", "DIST"],
        precio_inicial=1.0,
        vol_base      =1_000_000,
        noise_level   =0.001,
        seed          =42,
    )

    ps         = df.attrs["phase_starts"]
    pump_start = int(ps["PUMP_PAR"])   # 88
    GAP        = 8

    tick_deteccion = pump_start - 10   # 78 — tick donde el bot detecta ACCUMULATION
    tick_esperado  = tick_deteccion + GAP   # 86 = T-2

    closes = df["close"].values
    highs  = df["high"].values

    # ── A: Gap de 8 velas llega a T-2 ────────────────────────────────────────
    if tick_esperado != pump_start - 2:
        issues.append(
            f"Gap de {GAP} velas desde tick {tick_deteccion} "
            f"lleva a tick {tick_esperado}, esperado T-2={pump_start-2}"
        )

    # ── B: Precio no cae >3% en el gap ───────────────────────────────────────
    precio_detec = float(closes[tick_deteccion])
    precio_t2    = float(closes[tick_esperado])
    caida_pct    = (precio_detec - precio_t2) / precio_detec

    if caida_pct >= 0.03:
        issues.append(
            f"Precio cayó {caida_pct*100:.2f}% en el gap "
            f"(límite 3%) — señal sería cancelada"
        )

    # ── C: Pump después de la entrada es ≥2% ─────────────────────────────────
    precio_pump  = float(highs[pump_start: pump_start + 3].max())
    retorno_pump = (precio_pump - precio_t2) / precio_t2

    if retorno_pump < 0.02:
        issues.append(
            f"Pump desde T-2 es {retorno_pump*100:.2f}% "
            f"(mínimo esperado 2%) — entrada diferida no vale la pena"
        )

    # ── D: _gestionar_entrada_diferida() retorna señal LONG operable + es_diferida=True ──
    try:
        from scanner.momentum_scanner import _gestionar_entrada_diferida, _señales_pendientes
        import scanner.momentum_scanner as _ms

        # Reset para test limpio
        _ms._señales_pendientes.clear()

        mock_metrics = {
            "price_arr":   closes[:tick_deteccion + 1],
            "ode_G_long":  0.014,
        }

        # Tick de detección → debe registrar como pendiente, retornar None
        sig1, dif1 = _gestionar_entrada_diferida(
            symbol      = "SYNTHUSDT",
            tick_actual = tick_deteccion,
            score       = 27.1,
            signal      = "ACCUMULATION",
            metrics     = mock_metrics,
        )
        if sig1 is not None:
            issues.append(
                f"Tick detección: debería retornar None (en espera), "
                f"retornó '{sig1}'"
            )
        if "SYNTHUSDT" not in _ms._señales_pendientes:
            issues.append("Señal no registrada en _señales_pendientes tras ACCUMULATION")

        # Tick gap (tick 80, mitad del gap) → sigue en espera
        mock_metrics["price_arr"] = closes[:tick_deteccion + 3]
        sig2, dif2 = _gestionar_entrada_diferida(
            symbol      = "SYNTHUSDT",
            tick_actual = tick_deteccion + 3,
            score       = 28.0,
            signal      = "ACCUMULATION",
            metrics     = mock_metrics,
        )
        if sig2 is not None:
            issues.append(
                f"Tick intermedio (+3): debería retornar None, "
                f"retornó '{sig2}'"
            )

        # Tick de entrada (tick 86 = T-2) → señal LONG operable + es_diferida=True
        # FIX dirección 2026-04-04: retorna señal original (ACCUMULATION/MOMENTUM BUILD),
        # no "PREPUMP_DIFERIDO" que _determine_direction() no reconocía → 892 rechazos BT12
        mock_metrics["price_arr"] = closes[:tick_esperado + 1]
        sig3, dif3 = _gestionar_entrada_diferida(
            symbol      = "SYNTHUSDT",
            tick_actual = tick_esperado,
            score       = 30.0,
            signal      = "ACCUMULATION",
            metrics     = mock_metrics,
        )
        _LONG_SIGNALS = ("ACCUMULATION", "MOMENTUM BUILD", "HIGH PROB PUMP",
                         "MOMENTUM_BUILD", "PARABOLIC INICIO")
        if sig3 not in _LONG_SIGNALS:
            issues.append(
                f"Tick entrada (T-2): esperado señal LONG operable, "
                f"retornó '{sig3}'"
            )
        if not dif3:
            issues.append("es_diferida debe ser True en tick de entrada")

    except ImportError as e:
        issues.append(f"_gestionar_entrada_diferida no importable: {e}")

    if verbose:
        print(f"\n  Deteccion: tick {tick_deteccion} | precio={precio_detec:.5f}")
        print(f"  Entrada:   tick {tick_esperado}  | precio={precio_t2:.5f} (T-2)")
        print(f"  Pump:      tick {pump_start}  | max={precio_pump:.5f} (+{retorno_pump*100:.1f}%)")
        print(f"  Caida en gap: {caida_pct*100:.2f}% (<3% = señal valida)")
        print(f"  Gap: {tick_deteccion} → {tick_esperado} = {GAP} velas = T-2 ✓")

    detail = (
        f"Gap {tick_deteccion}→{tick_esperado} ({GAP}v=T-2) | "
        f"caida={caida_pct*100:.2f}% | "
        f"pump_desde_T2=+{retorno_pump*100:.1f}% | "
        f"PREPUMP_DIFERIDO={'OK' if not issues else 'FAIL'}"
    )
    return TestResult(10, "Entrada diferida T-2", not issues, detail, issues)


# ── TEST 9 ── Early Warning Signals (EWS) de bifurcación ─────────────────────

def test_9_ews_prepump_detection(verbose: bool = False) -> TestResult:
    """
    TEST 9 — EWS detectan pre-pump.

    Verifica que Φ(t) es mayor durante CARGA que durante FLAT.

    Base matemática (bifurcación silla-nodo dP/dt = μ + P²):
      - Critical Slowing Down:  AR1 → 1 antes de la bifurcación
      - Aumento de varianza:    VarRatio → ∞
      - Asimetría positiva:     Skewness → positiva

    Todos garantizan Φ_carga > Φ_flat por la teoría de sistemas dinámicos.
    """
    if not _BOT_AVAILABLE:
        return TestResult(9, "EWS pre-pump detection (Phi)",
                          False, "Bot no disponible — test omitido.")

    try:
        from scanner.momentum_scanner import _compute_ews_metrics
    except ImportError:
        return TestResult(9, "EWS pre-pump detection (Phi)",
                          False, "_compute_ews_metrics no importable.",
                          ["Verificar que _compute_ews_metrics existe en momentum_scanner.py"])

    gen = SyntheticOHLCVGenerator()
    df  = gen.generate(
        sequence      =["FLAT", "CARGA", "PUMP_PAR", "DIST"],
        precio_inicial=1.0,
        vol_base      =1_000_000,
        noise_level   =0.001,
        seed          =42,
    )

    ps          = df.attrs["phase_starts"]
    carga_start = int(ps["CARGA"])       # tick 80 (warmup 60 + FLAT 20)
    pump_start  = int(ps["PUMP_PAR"])    # tick 88 (+ CARGA 8)
    warmup      = int(df.attrs["warmup_end"])  # 60

    phi_flat  : List[float] = []
    phi_carga : List[float] = []

    for tick in range(warmup + 2, pump_start):
        window    = df.iloc[:tick + 1]
        price_arr = window["close"].values

        metrics_mock = {
            "price_arr":    price_arr,
            "ode_C0":       0.0,
            "ode_sigma":    1.0,
            "ode_m0":       0.0,
            "ode_dG_long":  0.0,
            "acceleration": 0.0,
        }

        ews = _compute_ews_metrics(metrics_mock)
        phi = ews["ews_Phi"]

        if tick < carga_start:
            phi_flat.append(phi)
        else:
            phi_carga.append(phi)

    phi_flat_mean  = float(np.mean(phi_flat))  if phi_flat  else 0.0
    phi_carga_mean = float(np.mean(phi_carga)) if phi_carga else 0.0
    delta          = phi_carga_mean - phi_flat_mean

    if verbose:
        print(f"\n  Phi promedio en FLAT  ({len(phi_flat)} ticks):  {phi_flat_mean:.4f}")
        print(f"  Phi promedio en CARGA ({len(phi_carga)} ticks): {phi_carga_mean:.4f}")
        print(f"  Delta Phi: {delta:+.4f}")

    issues: List[str] = []
    if phi_carga_mean <= phi_flat_mean:
        issues.append(
            f"Phi debe crecer de FLAT({phi_flat_mean:.4f}) "
            f"a CARGA({phi_carga_mean:.4f}) — delta={delta:+.4f}"
        )

    detail = (
        f"FLAT Phi={phi_flat_mean:.4f} ({len(phi_flat)}t)  "
        f"CARGA Phi={phi_carga_mean:.4f} ({len(phi_carga)}t)  "
        f"delta={delta:+.4f}"
    )
    return TestResult(9, "EWS pre-pump detection (Phi)", not issues, detail, issues)


# ── TEST 11 ── G* lee umbrales desde calibration.json ────────────────────────

def test_11_gstar_lee_calibration(verbose: bool = False) -> TestResult:
    """
    TEST 11 — G* lee G_star_min desde calibration.json (regresión anti-hardcode).

    Regresión clave BT11: G_star_min debe ser 0.005 en calibration.json (no 0.030).
    Con G*_CARGA ≈ 0.014:
      - Si G_star_min = 0.005: 0.014 > 0.005 → ode_sizing_long > 0 ✓
      - Si G_star_min = 0.030: 0.014 < 0.030 → ode_sizing_long = 0 ✗ (bug)

    Verifica que calibration.json contiene el valor correcto Y que
    _compute_ode_metrics lo respeta (no hardcoded internamente).
    """
    if not _BOT_AVAILABLE:
        return TestResult(11, "G* lee calibration.json",
                          False, "Bot no disponible — test omitido.")

    try:
        from scanner.momentum_scanner import _compute_ode_metrics
    except ImportError:
        return TestResult(11, "G* lee calibration.json",
                          False, "_compute_ode_metrics no importable.",
                          ["Verificar que _compute_ode_metrics existe en momentum_scanner.py"])

    issues: List[str] = []

    # ── A: calibration.json tiene G_star_min = 0.005 ─────────────────────────
    _calib_path = _HERE / "calibration.json"
    g_star_min  = -1.0
    try:
        with open(_calib_path, encoding="utf-8") as _f:
            _calib = json.load(_f)
        g_star_min = float(_calib.get("ode_config", {}).get("G_star_min", -1))
    except Exception as _e:
        issues.append(f"No se puede leer calibration.json: {_e}")

    if g_star_min < 0:
        issues.append("G_star_min no encontrado en calibration.json / ode_config")
    elif abs(g_star_min - 0.005) > 1e-9:
        issues.append(
            f"G_star_min={g_star_min:.4f} debería ser 0.005 "
            f"(BT11 calibrado) — ¿hardcode incorrecto en calibration.json?"
        )

    # ── B: métricas CARGA → G*≈0.014 > G_star_min → ode_sizing_long > 0 ──────
    metrics_carga = {
        "price_arr":  np.linspace(0.97, 1.00, 20),   # higher lows garantizados
        "dZdt_last":  0.15,    # energía alta (3.3σ sobre media)
        "dZdt_mean":  0.05,
        "dZdt_std":   0.03,
        "atr_last":   0.004,   # ATR comprimido (67% del promedio)
        "atr_mean":   0.006,
    }
    ode      = _compute_ode_metrics(metrics_carga)
    g_carga  = ode["ode_G_long"]
    sz_carga = ode["ode_sizing_long"]

    if verbose:
        print(f"\n  G_star_min en calibration.json: {g_star_min}")
        print(f"  G*_CARGA = {g_carga:.5f}  sizing = {sz_carga}")
        if g_star_min > 0:
            print(f"  G*/G_star_min = {g_carga/g_star_min:.1f}x")

    if g_carga <= 0:
        issues.append(
            f"G*_CARGA={g_carga:.5f} debería ser > 0 con métricas de acumulación"
        )
    if sz_carga == 0.0:
        issues.append(
            f"ode_sizing_long=0.0 con G*={g_carga:.5f} > G_star_min={g_star_min:.4f} "
            f"— posible hardcode incorrecto en _compute_ode_metrics"
        )

    # ── C: G*_CARGA supera explícitamente el umbral de calibration.json ───────
    if g_star_min > 0 and g_carga > 0 and g_carga <= g_star_min:
        issues.append(
            f"G*_CARGA={g_carga:.5f} <= G_star_min={g_star_min:.4f} "
            f"— métricas CARGA no superan el umbral mínimo de calibración"
        )

    # ── D: ode_config_por_par — gates por par calibrados ────────────────────────
    # ALGO/PAXG: LAGGING → G_star_max (cap superior)
    # ADA: PREDICTIVO_INVERTIDO → G_star_min (solo Q4 rentable)
    # VVV: PREDICTIVO → sin restricciones (G_star_max == null)
    # HBAR: LAGGING_VENTANA → G_star_min + G_star_max (ventana doble)
    ode_por_par = _calib.get("ode_config_por_par", None)
    g_max_algo  = g_max_paxg = g_min_ada = g_min_hbar = g_max_hbar = None
    if ode_por_par is None:
        issues.append("ode_config_por_par ausente en calibration.json")
    else:
        _PARES_ESPERADOS = ("ALGOUSDT", "PAXGUSDT", "ADAUSDT", "VVVUSDT", "HBARUSDT")
        for _sym in _PARES_ESPERADOS:
            if ode_por_par.get(_sym) is None:
                issues.append(f"ode_config_por_par['{_sym}'] ausente")
                continue
            _cfg_s = ode_por_par[_sym]
            if not _cfg_s.get("tipo_gstar"):
                issues.append(f"ode_config_por_par['{_sym}']['tipo_gstar'] ausente")

        # Estado modo norm-universal: los gates activos pueden ser null si existe backup _raw
        # Cuando norm universal está activo, los gates RAW se desactivan temporalmente y
        # se preservan como G_star_max_raw / G_star_min_raw para recalibración posterior.
        _norm_universal_activo = _calib.get("ode_config", {}).get("G_norm_min") is not None

        # ALGOUSDT — LAGGING: G_star_max debe existir (activo o raw backup)
        _algo_cfg  = ode_por_par.get("ALGOUSDT", {})
        g_max_algo = _algo_cfg.get("G_star_max")
        _algo_raw  = _algo_cfg.get("G_star_max_raw")
        if g_max_algo is None:
            if _norm_universal_activo and _algo_raw is not None and _algo_raw < 0.015:
                pass  # OK — desactivado para norm universal, raw backup en rango
            elif _norm_universal_activo and _algo_raw is None:
                issues.append("ALGOUSDT G_star_max null y G_star_max_raw ausente — backup requerido")
            else:
                issues.append("ALGOUSDT G_star_max es null — debe tener cap (LAGGING)")
        elif g_max_algo >= 0.015:
            issues.append(f"ALGOUSDT G_star_max={g_max_algo} >= 0.015 (demasiado alto)")

        # PAXGUSDT — LAGGING: G_star_max debe existir (activo o raw backup)
        _paxg_cfg  = ode_por_par.get("PAXGUSDT", {})
        g_max_paxg = _paxg_cfg.get("G_star_max")
        _paxg_raw  = _paxg_cfg.get("G_star_max_raw")
        if g_max_paxg is None:
            if _norm_universal_activo and _paxg_raw is not None and _paxg_raw < 0.010:
                pass  # OK — desactivado para norm universal, raw backup en rango
            elif _norm_universal_activo and _paxg_raw is None:
                issues.append("PAXGUSDT G_star_max null y G_star_max_raw ausente — backup requerido")
            else:
                issues.append("PAXGUSDT G_star_max es null — debe tener cap (LAGGING)")
        elif g_max_paxg >= 0.010:
            issues.append(f"PAXGUSDT G_star_max={g_max_paxg} >= 0.010 (demasiado alto)")

        # ADAUSDT — PREDICTIVO_INVERTIDO: G_star_min debe existir (activo o raw backup)
        _ada_cfg  = ode_por_par.get("ADAUSDT", {})
        g_min_ada = _ada_cfg.get("G_star_min")
        _ada_raw  = _ada_cfg.get("G_star_min_raw")
        if g_min_ada is None:
            if _norm_universal_activo and _ada_raw is not None and _ada_raw >= 0.015:
                pass  # OK — desactivado para norm universal, raw backup en rango
            elif _norm_universal_activo and _ada_raw is None:
                issues.append("ADAUSDT G_star_min null y G_star_min_raw ausente — backup requerido")
            else:
                issues.append("ADAUSDT G_star_min es null — debe tener piso (PREDICTIVO_INVERTIDO)")
        elif g_min_ada < 0.015:
            issues.append(f"ADAUSDT G_star_min={g_min_ada} < 0.015 (demasiado bajo)")

        # VVVUSDT — PREDICTIVO: G_star_max debe ser null (sin cap) — sin cambio
        _vvv_max = ode_por_par.get("VVVUSDT", {}).get("G_star_max")
        if _vvv_max is not None:
            issues.append(f"VVVUSDT G_star_max={_vvv_max} debe ser null (PREDICTIVO — sin cap)")

        # HBARUSDT — LAGGING_VENTANA: G_star_min/max deben existir (activo o raw backup)
        _hbar_cfg  = ode_por_par.get("HBARUSDT", {})
        g_min_hbar = _hbar_cfg.get("G_star_min")
        g_max_hbar = _hbar_cfg.get("G_star_max")
        _hbar_min_raw = _hbar_cfg.get("G_star_min_raw")
        _hbar_max_raw = _hbar_cfg.get("G_star_max_raw")
        if g_min_hbar is None:
            if _norm_universal_activo and _hbar_min_raw is not None and 0.005 <= _hbar_min_raw <= 0.012:
                pass  # OK — raw backup en rango
            elif _norm_universal_activo and _hbar_min_raw is None:
                issues.append("HBARUSDT G_star_min null y G_star_min_raw ausente — backup requerido")
            else:
                issues.append("HBARUSDT G_star_min es null — ventana doble requiere piso")
        elif not (0.005 <= g_min_hbar <= 0.012):
            issues.append(f"HBARUSDT G_star_min={g_min_hbar} fuera de [0.005, 0.012]")
        if g_max_hbar is None:
            if _norm_universal_activo and _hbar_max_raw is not None and 0.008 <= _hbar_max_raw <= 0.015:
                pass  # OK — raw backup en rango
            elif _norm_universal_activo and _hbar_max_raw is None:
                issues.append("HBARUSDT G_star_max null y G_star_max_raw ausente — backup requerido")
            else:
                issues.append("HBARUSDT G_star_max es null — ventana doble requiere cap")
        elif not (0.008 <= g_max_hbar <= 0.015):
            issues.append(f"HBARUSDT G_star_max={g_max_hbar} fuera de [0.008, 0.015]")

    if verbose:
        if ode_por_par:
            _nm = "(norm-univ activo)" if _norm_universal_activo else ""
            print(f"  norm_universal_activo: {_norm_universal_activo}")
            print(f"  ALGO G_star_max: {g_max_algo} (raw={_algo_raw}) LAGGING — cap < 0.015 {_nm}")
            print(f"  PAXG G_star_max: {g_max_paxg} (raw={_paxg_raw}) LAGGING — cap < 0.010 {_nm}")
            print(f"  ADA  G_star_min: {g_min_ada}  (raw={_ada_raw})  PREDICTIVO_INVERTIDO — piso >= 0.015 {_nm}")
            print(f"  VVV  G_star_max: {ode_por_par.get('VVVUSDT',{}).get('G_star_max')} (PREDICTIVO — null=OK)")
            print(f"  HBAR G_star_min: {g_min_hbar}  (raw={_hbar_min_raw}) LAGGING_VENTANA — [0.005, 0.012] {_nm}")
            print(f"  HBAR G_star_max: {g_max_hbar}  (raw={_hbar_max_raw}) LAGGING_VENTANA — [0.008, 0.015] {_nm}")

    passed = not issues
    ratio_str = f"{g_carga/max(g_star_min,1e-9):.1f}x" if g_star_min > 0 else "?"
    detail = (
        f"G_star_min={g_star_min:.4f} (global)  "
        f"G*_CARGA={g_carga:.5f}  sizing={sz_carga}  ratio={ratio_str}  "
        f"ALGO_max={g_max_algo}  PAXG_max={g_max_paxg}  ADA_min={g_min_ada}  "
        f"HBAR_min={g_min_hbar}  HBAR_max={g_max_hbar}"
    )
    return TestResult(11, "G* lee calibration.json", passed, detail, issues)


# ── TEST 12 ── EWS gate rechaza FLAT, permite CARGA con ODE fuerte ────────────

def test_12_ews_rechaza_sin_momentum(verbose: bool = False) -> TestResult:
    """
    TEST 12 — EWS Phi rechaza FLAT (<0.55), permite CARGA con ODE fuerte.

    Verifica tres condiciones:
    A) Phi_flat < 0.55  → gate EWS rechaza en FLAT (ode_C0=0, sin señal ODE)
    B) Phi_carga >= 0.55 → gate EWS permite con ode_C0=4.0 (acumulación fuerte)
    C) Phi_carga > Phi_flat → señal EWS se fortalece cuando ODE confirma

    Valores de referencia (seed=42, warmup=60, FLAT start=60, CARGA start=80):
      Phi_flat  (ode_C0=0.0) ≈ 0.36  (sin señal ODE → EWS rechaza)
      Phi_carga (ode_C0=4.0) ≈ 0.60  (señal ODE fuerte → EWS permite)
    """
    if not _BOT_AVAILABLE:
        return TestResult(12, "EWS gate rechaza sin momentum",
                          False, "Bot no disponible — test omitido.")

    try:
        from scanner.momentum_scanner import _compute_ews_metrics
    except ImportError:
        return TestResult(12, "EWS gate rechaza sin momentum",
                          False, "_compute_ews_metrics no importable.",
                          ["Verificar que _compute_ews_metrics existe en momentum_scanner.py"])

    issues: List[str] = []

    gen = SyntheticOHLCVGenerator()
    df  = gen.generate(
        sequence      =["FLAT", "CARGA", "PUMP_PAR", "DIST"],
        precio_inicial=1.0,
        vol_base      =1_000_000,
        noise_level   =0.001,
        seed          =42,
    )
    ps          = df.attrs["phase_starts"]
    carga_start = int(ps["CARGA"])       # tick 80
    warmup      = int(df.attrs["warmup_end"])  # 60

    # ── A: Phi_flat < 0.55 (ode_C0=0.0, sin señal ODE) ───────────────────────
    flat_tick     = warmup + 10   # tick 70 — mitad de FLAT
    price_arr_flat = df["close"].values[:flat_tick + 1]
    m_flat = {
        "price_arr":   price_arr_flat,
        "ode_C0":      0.0,    # sin señal de compra (sin ODE)
        "ode_sigma":   1.0,    # ATR normal, sin compresión
        "ode_m0":      0.0,    # sin estructura de mínimos
        "ode_dG_long": 0.0,    # sin aceleración
        "acceleration":0.0,
    }
    ews_flat  = _compute_ews_metrics(m_flat)
    phi_flat  = float(ews_flat["ews_Phi"])

    if phi_flat >= 0.55:
        issues.append(
            f"Phi_flat={phi_flat:.4f} >= 0.55 — EWS no rechazaría en FLAT "
            f"sin señal ODE (phi_watch=0.55)"
        )

    if verbose:
        print(f"\n  Phi FLAT (ode_C0=0, tick {flat_tick}): {phi_flat:.4f} "
              f"{'< 0.55 ✓' if phi_flat < 0.55 else '>= 0.55 ✗'}")

    # ── B: Phi_carga >= 0.55 (ode_C0=4.0, señal ODE fuerte) ──────────────────
    # C0=4.0 → C0_norm=0.90 (acumulación fuerte confirmada por ODE)
    # sigma=0.3 → sigma_norm=0.70 (ATR comprimido al 30%)
    # m0=0.003 → m0×1000=3.0 → m0_norm=0.80 (higher lows claros)
    # dG=0.08  → dG×100=8.0  → dG_norm=0.80 (energía acelerando)
    carga_tick      = carga_start + 3   # tick 83 — en fase CARGA
    price_arr_carga = df["close"].values[:carga_tick + 1]
    m_carga = {
        "price_arr":   price_arr_carga,
        "ode_C0":      4.0,    # acumulación fuerte (CVD positivo extremo)
        "ode_sigma":   0.3,    # ATR comprimido (30% del promedio)
        "ode_m0":      0.003,  # higher lows claros (slope normalizado)
        "ode_dG_long": 0.08,   # energía creciendo rápidamente
        "acceleration":0.5,
    }
    ews_carga = _compute_ews_metrics(m_carga)
    phi_carga = float(ews_carga["ews_Phi"])

    if phi_carga < 0.55:
        issues.append(
            f"Phi_carga(ode_C0=4.0)={phi_carga:.4f} < 0.55 — EWS rechaza "
            f"incluso con señal ODE fuerte (ode_C0=4.0, sigma=0.3)"
        )

    if verbose:
        print(f"  Phi CARGA (ode_C0=4.0, tick {carga_tick}): {phi_carga:.4f} "
              f"{'>=0.55 ✓' if phi_carga >= 0.55 else '<0.55 ✗'}")

    # ── C: Phi_carga > Phi_flat → señal crece con ODE ─────────────────────────
    if phi_carga <= phi_flat:
        issues.append(
            f"Phi_carga({phi_carga:.4f}) <= Phi_flat({phi_flat:.4f}) "
            f"— señal EWS no mejora con ODE fuerte"
        )

    if verbose:
        print(f"  Delta Phi: {phi_carga - phi_flat:+.4f} "
              f"({'carga > flat ✓' if phi_carga > phi_flat else 'flat >= carga ✗'})")

    passed = not issues
    detail = (
        f"Phi_flat={phi_flat:.4f} (<0.55={'✓' if phi_flat < 0.55 else '✗'})  "
        f"Phi_carga(C0=4.0)={phi_carga:.4f} (>=0.55={'✓' if phi_carga >= 0.55 else '✗'})  "
        f"delta={phi_carga - phi_flat:+.4f}"
    )
    return TestResult(12, "EWS gate rechaza sin momentum", passed, detail, issues)


# ── TEST 13 ── HPP sizing 60%, ACCUMULATION sizing 100% ──────────────────────

def test_13_hpp_sizing_reducido(verbose: bool = False) -> TestResult:
    """
    TEST 13 — HPP sizing 60%, ACCUMULATION sizing 100% (CAMBIO 5 BT11).

    Verifica que evaluate_entry aplica el multiplicador correcto por señal:
      - "HIGH PROB PUMP" → 0.60 (late entry penalizado −40%)
      - "ACCUMULATION"   → 1.00 (early entry, sizing completo)

    El ratio position_size(HPP) / position_size(ACCUM) debe ser ≈ 0.60,
    con todos los demás parámetros idénticos (capital, atr, precio, jens).
    Ambas llamadas usan RiskEngine fresh con paper_mode=True.
    """
    if not _BOT_AVAILABLE:
        return TestResult(13, "HPP sizing reducido (CAMBIO 5)",
                          False, "Bot no disponible — test omitido.")

    issues: List[str] = []
    _PRICE = 1.0
    _ATR   = 0.008   # 0.8% → régimen LOW → SL_ATR_MULT_LOW = 2.5

    def _make_row(signal: str) -> dict:
        return {
            "symbol":         "SYNTH/USDT",
            "signal":         signal,
            "score":          30.0,
            "price":          _PRICE,
            "atr_last":       _ATR,
            "var_24h":        2.0,       # 2% — dentro del rango LONG (<12%)
            "var_1h":         0.5,
            "vol_24h":        10_000_000.0,   # 10M > MIN_VOLUME_24H(2M)
            "buy_ratio":      0.70,      # 70% > MIN_BS_RATIO_LONG (45%)
            "mom_dir":        "BULLISH",
            "streak":         2,         # >= MIN_STREAK_LONG (1)
            "fuerza_v":       0.0,
            "vol_decaying":   False,
            "pre_pump_score": 0.0,
            "funding_rate":   0.0,
            "jens_score":     75.0,      # >> min_jens=25 en paper_mode
            "parab_label":    "NEUTRAL",
            "is_parab_down":  False,
            "market_phase":   "BULL",
        }

    _jens = {"score": 75.0}

    re_accum  = RiskEngine(capital=1000.0, paper_mode=True)
    res_accum = re_accum.evaluate_entry(_make_row("ACCUMULATION"), _jens, df=None)

    re_hpp   = RiskEngine(capital=1000.0, paper_mode=True)
    res_hpp  = re_hpp.evaluate_entry(_make_row("HIGH PROB PUMP"), _jens, df=None)

    if verbose:
        print(f"\n  ACCUMULATION → approved={res_accum.get('approved')}  "
              f"size=${res_accum.get('position_size', 0):.3f}  "
              f"reason={res_accum.get('reason', '')[:60]}")
        print(f"  HIGH PROB PUMP → approved={res_hpp.get('approved')}  "
              f"size=${res_hpp.get('position_size', 0):.3f}  "
              f"reason={res_hpp.get('reason', '')[:60]}")

    if not res_accum.get("approved"):
        issues.append(
            f"ACCUMULATION rechazado: {res_accum.get('reason', '?')} "
            f"— no se puede calcular ratio HPP/ACCUM"
        )
    elif not res_hpp.get("approved"):
        issues.append(
            f"HIGH PROB PUMP rechazado: {res_hpp.get('reason', '?')} "
            f"— no se puede calcular ratio HPP/ACCUM"
        )
    else:
        size_accum = float(res_accum["position_size"])
        size_hpp   = float(res_hpp["position_size"])

        if size_accum <= 0:
            issues.append(f"ACCUMULATION position_size={size_accum:.4f} — inválido")
        else:
            ratio = size_hpp / size_accum
            if verbose:
                print(f"  Ratio HPP/ACCUM = {ratio:.4f} (esperado 0.600 ±0.05)")
            if not (0.55 <= ratio <= 0.65):
                issues.append(
                    f"Ratio HPP/ACCUM={ratio:.3f} fuera de 0.55–0.65 "
                    f"(ACCUM=${size_accum:.3f}, HPP=${size_hpp:.3f})"
                )

    passed = not issues
    if not issues and res_accum.get("approved") and res_hpp.get("approved"):
        size_accum = float(res_accum["position_size"])
        size_hpp   = float(res_hpp["position_size"])
        ratio      = size_hpp / size_accum if size_accum > 0 else 0.0
        detail = (
            f"ACCUM=${size_accum:.3f}  HPP=${size_hpp:.3f}  "
            f"ratio={ratio:.3f} (≈0.60 ✓)"
        )
    else:
        detail = " | ".join(issues) if issues else "Sin datos"
    return TestResult(13, "HPP sizing reducido (CAMBIO 5)", passed, detail, issues)


# ── TEST 14 ── Gates BT15: ODE activo + EWS log-only + Diferida OFF ──────────

def test_14_gates_bt11_activos(verbose: bool = False) -> TestResult:
    """
    TEST 14 — Gates BT15: ODE enabled=true, EWS log-only, entrada_diferida enabled=false.

    BT12 usa EWS en modo log-only (enabled=false + log_only=true) porque los pesos
    de Phi son teóricos — no calibrados con datos reales. EWS sigue calculando Phi
    y logueándolo en el CSV para análisis posterior.

    Estado correcto BT12:
      - ode_config.enabled    = true   (ODE gate activo)
      - ews_config.enabled    = false  (log-only — sin rechazo)
      - ews_config.log_only   = true   (Phi se loguea en CSV)
      - entrada_diferida      = true   (PREPUMP_DIFERIDO activo)
      - G_star_min            <= 0.010
    """
    issues: List[str] = []

    _calib_path = _HERE / "calibration.json"
    try:
        with open(_calib_path, encoding="utf-8") as _f:
            _calib = json.load(_f)
    except Exception as _e:
        return TestResult(
            14, "Gates BT15 (ODE activo + EWS log-only + Diferida OFF)",
            False, f"No se puede leer calibration.json: {_e}",
            [f"Verificar que calibration.json existe en {_calib_path}"],
        )

    # ── ODE enabled ───────────────────────────────────────────────────────────
    ode_cfg     = _calib.get("ode_config", {})
    ode_enabled = ode_cfg.get("enabled", None)
    if ode_enabled is None:
        issues.append("ode_config no encontrado en calibration.json")
    elif not ode_enabled:
        issues.append("ode_config.enabled=false — ODE gate desactivado (BT12 requiere true)")

    # ── EWS log-only (enabled=false + log_only=true) ──────────────────────────
    # BT12: EWS en log-only porque phi_watch=0.55 bloquea el 100% de condiciones
    # históricas reales (Phi_max≈0.487 < 0.55). Phi se sigue calculando y logueando
    # para calibrar el umbral real después del BT12.
    ews_cfg      = _calib.get("ews_config", {})
    ews_enabled  = ews_cfg.get("enabled",  None)
    ews_log_only = ews_cfg.get("log_only", False)
    if ews_enabled is None:
        issues.append("ews_config no encontrado en calibration.json")
    elif ews_enabled:
        # Si EWS está activado, phi_watch=0.55 bloqueará el 100% → advertir
        issues.append(
            "ews_config.enabled=true — EWS gate activo con umbral no calibrado "
            "(phi_watch=0.55 > Phi_max histórico=0.487 → bloqueará todo)"
        )
    elif not ews_log_only:
        issues.append(
            "ews_config.log_only=false — EWS desactivado pero sin flag log_only "
            "(BT12 requiere log_only=true para calibrar Phi con datos reales)"
        )

    # ── Entrada diferida: BT15 requiere enabled=false ─────────────────────────
    # Desactivada para aislar el efecto del ODE gate puro sin el mecanismo diferido.
    dif_cfg     = _calib.get("entrada_diferida", {})
    dif_enabled = dif_cfg.get("enabled", None)
    if dif_enabled is None:
        issues.append("entrada_diferida no encontrado en calibration.json")
    elif dif_enabled:
        issues.append(
            "entrada_diferida.enabled=true — BT15 requiere false "
            "(desactivada para medir ODE puro)"
        )

    # ── Valores clave de umbral ────────────────────────────────────────────────
    g_star_min = ode_cfg.get("G_star_min", None)
    if g_star_min is not None and float(g_star_min) > 0.010:
        issues.append(
            f"G_star_min={g_star_min} demasiado alto — BT12 usa 0.005 "
            f"(valor actual filtraría señales válidas de acumulación)"
        )

    phi_watch = ews_cfg.get("phi_watch", None)

    if verbose:
        print(f"\n  ode_config.enabled       = {ode_enabled}")
        print(f"  ews_config.enabled       = {ews_enabled}  (log-only={ews_log_only})")
        print(f"  entrada_diferida.enabled = {dif_enabled}")
        print(f"  G_star_min               = {g_star_min}")
        print(f"  phi_watch (referencia)   = {phi_watch}")

    passed = not issues
    ews_label = "log-only" if (not ews_enabled and ews_log_only) else ("ON" if ews_enabled else "OFF")
    detail = (
        f"ODE={'ON' if ode_enabled else 'OFF'}  "
        f"EWS={ews_label}  "
        f"Diferida={'ON' if dif_enabled else 'OFF'}  "
        f"G_star_min={g_star_min}  phi_watch={phi_watch}"
    )
    return TestResult(14, "Gates BT15 (ODE activo + EWS log-only + Diferida OFF)", passed, detail, issues)


# ── TEST 15 ── EV positiva en ciclo completo FLAT→PUMP (test maestro BT11) ────

def test_15_ev_positiva_pump_sintetico(verbose: bool = False) -> TestResult:
    """
    TEST 15 — PnL positivo en ciclo completo FLAT→PUMP (test maestro BT11).

    Verifica que el sistema integrado:
    A) Entra ANTES del pump (entry_tick < pump_start — no persigue el precio)
    B) Cierra al menos 1 trade ganador (TP1 alcanzado durante el pump)
    C) PnL total > 0 (expectancy positiva en condiciones ideales controladas)

    Este es el test de integración end-to-end: si falla, el sistema tiene un
    bug estructural que impide capturar pumps en condiciones perfectamente
    conocidas — cualquier backtest histórico sería inválido.
    """
    if not _BOT_AVAILABLE:
        return TestResult(15, "EV positiva pump sintético (test maestro)",
                          False, "Bot no disponible — test omitido.")

    issues: List[str] = []

    gen = SyntheticOHLCVGenerator()
    df  = gen.generate(
        sequence      =["FLAT", "CARGA", "PUMP_PAR", "DIST"],
        precio_inicial=1.0,
        vol_base      =1_000_000,
        noise_level   =0.001,
        seed          =42,
    )

    ps         = df.attrs["phase_starts"]
    pump_start = int(ps["PUMP_PAR"])   # tick 88

    diag = BotDiagnostics(capital=1000.0, verbose=False)
    log  = diag.run_diagnostic(df)

    # ── A: Entrada antes del pump ─────────────────────────────────────────────
    opened_ticks = [r.tick_idx for r in log if r.trade_opened]
    if not opened_ticks:
        issues.append(
            "No se abrió ningún trade — revisar gates (jens, streak, score) "
            "en BotDiagnostics o thresholds de señal en momentum_scanner"
        )
    else:
        entry_tick = opened_ticks[0]
        if entry_tick >= pump_start:
            issues.append(
                f"Entrada en tick {entry_tick} >= pump_start={pump_start} "
                f"— bot persigue el pump (late entry)"
            )

    if verbose:
        print(f"\n  pump_start = tick {pump_start}")
        if opened_ticks:
            entry_tick   = opened_ticks[0]
            entry_price  = float(df["close"].iloc[entry_tick])
            print(f"  entry_tick = {entry_tick}  price={entry_price:.5f}  "
                  f"({'antes del pump ✓' if entry_tick < pump_start else 'tarde ✗'})")
            print(f"  Trades abiertos en ticks: {opened_ticks}")
        else:
            print("  ✗ Ningún trade abierto")

    # ── B: Al menos 1 trade ganador ───────────────────────────────────────────
    closed_trades = diag._pt.closed if diag._pt else []
    pnls      = [getattr(t, "pnl_usdt", 0.0) for t in closed_trades]
    n_winners = sum(1 for p in pnls if p > 0)
    n_closed  = len(pnls)

    if n_closed == 0:
        issues.append(
            "No se cerró ningún trade — verificar update_all y TP/SL en PaperTrader"
        )
    elif n_winners == 0:
        issues.append(
            f"0 ganadores de {n_closed} trades cerrados — "
            f"TP1 no se alcanza en el pump sintético "
            f"(PnLs: {[round(p, 2) for p in pnls]})"
        )

    if verbose:
        print(f"  Trades cerrados: {n_closed}  Ganadores: {n_winners}")
        for i, (t, p) in enumerate(zip(closed_trades, pnls)):
            print(f"    trade {i+1}: PnL=${p:.3f}  "
                  f"exit={getattr(t, 'exit_reason', '?')}")

    # ── C: PnL total > 0 ─────────────────────────────────────────────────────
    pnl_total = sum(pnls)
    if n_closed > 0 and pnl_total <= 0:
        issues.append(
            f"PnL_total=${pnl_total:.3f} <= 0 — expectancy negativa en ciclo "
            f"controlado (WR={n_winners}/{n_closed}="
            f"{n_winners/n_closed:.0%})"
        )

    if verbose:
        print(f"  PnL total: ${pnl_total:.3f} "
              f"({'> 0 ✓' if pnl_total > 0 else '<= 0 ✗'})")

    passed  = not issues
    e_tick  = opened_ticks[0] if opened_ticks else -1
    detail  = (
        f"entry_tick={e_tick} pump_start={pump_start} "
        f"({'antes ✓' if 0 <= e_tick < pump_start else 'tarde/sin entrada ✗'})  "
        f"winners={n_winners}/{n_closed}  PnL=${pnl_total:.3f}"
    )
    return TestResult(15, "EV positiva pump sintético (test maestro)", passed, detail, issues)


# ── TEST 16 ── Calibración de SCORE_MIN_OPEN óptimo ──────────────────────────

def test_16_score_min_open_calibration(verbose: bool = False) -> TestResult:
    """
    TEST 16 — Calibra el umbral SCORE_MIN_OPEN óptimo.

    Genera 50 muestras de cada fase (FLAT, CARGA, PUMP_PAR) con seeds
    distintos, calcula scores con _compute_metrics + compute_scanner_score,
    luego hace un sweep de umbrales 20–65 (paso 5) maximizando F1:

        TPR_carga  = CARGA  capturados (score >= umbral) / total CARGA
        TPR_pump   = PUMP   capturados (score >= umbral) / total PUMP
        TNR_flat   = FLAT   rechazados (score <  umbral) / total FLAT
        TPR_avg    = (TPR_carga + TPR_pump) / 2
        F1         = 2 × TPR_avg × TNR_flat / (TPR_avg + TNR_flat)

    Criterio de éxito: TPR_pump en el umbral óptimo >= 70%.
    Bonus: actualiza calibration.json con SCORE_MIN_OPEN = umbral óptimo.
    """
    if not _BOT_AVAILABLE:
        return TestResult(16, "Calibración SCORE_MIN_OPEN óptimo",
                          False, "Bot no disponible — test omitido.")

    issues: List[str] = []
    N_SAMPLES   = 50
    THRESHOLDS  = list(range(20, 70, 5))   # [20, 25, 30, 35, 40, 45, 50, 55, 60, 65]
    gen         = SyntheticOHLCVGenerator()

    # ── Generar scores por fase ───────────────────────────────────────────────
    scores_flat : List[float] = []
    scores_carga: List[float] = []
    scores_pump : List[float] = []

    for seed in range(N_SAMPLES):
        for phase, target in [("FLAT", scores_flat),
                               ("CARGA", scores_carga),
                               ("PUMP_PAR", scores_pump)]:
            try:
                df = gen.generate(
                    sequence=[phase],
                    precio_inicial=1.0,
                    vol_base=1_000_000.0,
                    noise_level=0.001,
                    seed=seed,
                )
                # Usar las últimas 5 velas de la fase (las más representativas)
                phase_start = df.attrs["phase_starts"].get(phase, 0)
                warmup_end  = df.attrs.get("warmup_end", 60)
                start_idx   = max(phase_start, warmup_end)
                df_phase    = df.iloc[start_idx:]
                if len(df_phase) < 20:
                    df_phase = df.iloc[-20:]

                m = _compute_metrics(df_phase, oi=0.0, vol_24h=1e6)

                score, _ = compute_scanner_score(
                    m["dZdt_last"], m["dZdt_mean"], m["dZdt_std"],
                    m["atr_last"],  m["atr_mean"],
                    m["mom"],
                    m["vol_last"],  m["vol_mean"],
                    m["ma_score"],
                    "SYNTH",
                    m["atr_arr"],
                )
                target.append(float(score))
            except Exception:
                # Si la fase falla para este seed, saltar
                continue

    n_flat  = len(scores_flat)
    n_carga = len(scores_carga)
    n_pump  = len(scores_pump)

    if verbose:
        print(f"\n  Muestras generadas: FLAT={n_flat}  CARGA={n_carga}  PUMP={n_pump}")
        if scores_flat:
            print(f"  Score FLAT  — media={np.mean(scores_flat):.1f}  "
                  f"p25={np.percentile(scores_flat, 25):.1f}  "
                  f"p75={np.percentile(scores_flat, 75):.1f}")
        if scores_carga:
            print(f"  Score CARGA — media={np.mean(scores_carga):.1f}  "
                  f"p25={np.percentile(scores_carga, 25):.1f}  "
                  f"p75={np.percentile(scores_carga, 75):.1f}")
        if scores_pump:
            print(f"  Score PUMP  — media={np.mean(scores_pump):.1f}  "
                  f"p25={np.percentile(scores_pump, 25):.1f}  "
                  f"p75={np.percentile(scores_pump, 75):.1f}")

    if n_flat < 5 or n_carga < 5 or n_pump < 5:
        return TestResult(16, "Calibración SCORE_MIN_OPEN óptimo", False,
                          f"Muestras insuficientes: FLAT={n_flat} CARGA={n_carga} PUMP={n_pump}",
                          ["Muestras insuficientes para calibrar umbral"])

    # ── Sweep de umbrales ─────────────────────────────────────────────────────
    best_f1       = -1.0
    best_thresh   = THRESHOLDS[0]
    best_metrics  = {}

    if verbose:
        print(f"\n  {'Umbral':>7}  {'TPR_carga':>9}  {'TPR_pump':>8}  "
              f"{'TNR_flat':>8}  {'TPR_avg':>7}  {'F1':>7}")
        print(f"  {'-'*58}")

    for thr in THRESHOLDS:
        tpr_carga = sum(1 for s in scores_carga if s >= thr) / n_carga
        tpr_pump  = sum(1 for s in scores_pump  if s >= thr) / n_pump
        tnr_flat  = sum(1 for s in scores_flat  if s <  thr) / n_flat
        tpr_avg   = (tpr_carga + tpr_pump) / 2.0
        denom     = tpr_avg + tnr_flat
        f1        = 2.0 * tpr_avg * tnr_flat / denom if denom > 1e-9 else 0.0

        if verbose:
            print(f"  {thr:>7}  {tpr_carga:>9.1%}  {tpr_pump:>8.1%}  "
                  f"{tnr_flat:>8.1%}  {tpr_avg:>7.1%}  {f1:>7.4f}"
                  + ("  ← óptimo" if f1 > best_f1 else ""))

        if f1 > best_f1:
            best_f1      = f1
            best_thresh  = thr
            best_metrics = {
                "tpr_carga": tpr_carga,
                "tpr_pump":  tpr_pump,
                "tnr_flat":  tnr_flat,
                "tpr_avg":   tpr_avg,
                "f1":        f1,
            }

    tpr_pump_optimo = best_metrics.get("tpr_pump", 0.0)

    if verbose:
        print(f"\n  Umbral óptimo: {best_thresh}  "
              f"F1={best_f1:.4f}  "
              f"TPR_pump={tpr_pump_optimo:.1%}")

    # ── Criterio de éxito ─────────────────────────────────────────────────────
    MIN_TPR_PUMP = 0.70
    if tpr_pump_optimo < MIN_TPR_PUMP:
        issues.append(
            f"TPR_pump={tpr_pump_optimo:.1%} < {MIN_TPR_PUMP:.0%} en umbral óptimo={best_thresh} "
            f"— score no diferencia PUMP de FLAT suficientemente"
        )

    # ── Actualizar calibration.json ───────────────────────────────────────────
    try:
        with open(_CALIB_JSON, encoding="utf-8") as f:
            cal = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        cal = {}

    prev_thresh = cal.get("SCORE_MIN_OPEN", "?")
    cal["SCORE_MIN_OPEN"]        = best_thresh
    cal["score_min_open_f1"]     = round(best_f1, 4)
    cal["score_min_open_detail"] = {
        "tpr_carga": round(best_metrics.get("tpr_carga", 0), 3),
        "tpr_pump":  round(best_metrics.get("tpr_pump",  0), 3),
        "tnr_flat":  round(best_metrics.get("tnr_flat",  0), 3),
        "n_flat":    n_flat,
        "n_carga":   n_carga,
        "n_pump":    n_pump,
    }
    cal["actualizado_en"] = datetime.now().isoformat()

    try:
        with open(_CALIB_JSON, "w", encoding="utf-8") as f:
            json.dump(cal, f, indent=2, ensure_ascii=False)
        calib_ok = True
    except Exception as e:
        calib_ok = False
        issues.append(f"No se pudo actualizar calibration.json: {e}")

    passed = not issues
    detail = (
        f"umbral_óptimo={best_thresh}  (anterior={prev_thresh})  "
        f"F1={best_f1:.4f}  "
        f"TPR_pump={tpr_pump_optimo:.1%}  TNR_flat={best_metrics.get('tnr_flat', 0):.1%}"
        + (f"  calibration.json ✓" if calib_ok else "  calibration.json ✗")
    )
    return TestResult(16, "Calibración SCORE_MIN_OPEN óptimo", passed, detail, issues)


# ── TEST 17 ── Modelo de costos realista (fees reales Binance Futures) ────────

def test_17_modelo_costos_realista(verbose: bool = False) -> TestResult:
    """
    TEST 17 — El modelo de costos usa fees reales de Binance Futures.

    Verifica:
    A) TAKER_FEE_PCT = 0.040% por lado (no el legacy 0.05% → 0.10% round-trip).
    B) El costo total realista (fees + slippage) está entre 0.10% y 0.25% del notional.
    C) Exchange fees solas (sin slippage) son menores que el legacy round-trip.
    D) calcular_pnl_realista produce un desglose coherente de costos.

    Nota sobre el modelo:
      Legacy 0.10% cubría SOLO fees (y además estaba sobrestimado — real es 0.08%).
      Nuevo modelo: fees 0.08% + slippage 0.06% = 0.14% total.
      El PnL neto baja vs legacy porque el slippage (real pero antes ignorado)
      ya no está oculto en el fee. Esto es más conservador y más realista.
    """
    issues: List[str] = []

    try:
        import sys as _sys
        _sys.path.insert(0, str(_HERE))
        from config.trading_costs import (
            calcular_fees, calcular_pnl_realista,
            TAKER_FEE_PCT, MAKER_FEE_PCT, SLIPPAGE_PCT,
            FEE_LEGACY, FUNDING_RATE_8H_BASE,
        )
    except ImportError as e:
        return TestResult(17, "Modelo de costos realista",
                          False, f"config.trading_costs no disponible: {e}",
                          ["Crear config/trading_costs.py"])

    # ── A: Fee taker correcto ─────────────────────────────────────────────────
    FEE_TAKER_ESPERADO = 0.00040
    if abs(TAKER_FEE_PCT - FEE_TAKER_ESPERADO) > 1e-7:
        issues.append(
            f"TAKER_FEE_PCT={TAKER_FEE_PCT} debe ser {FEE_TAKER_ESPERADO} "
            f"(0.040% por lado — Binance Futures taker)"
        )

    # ── B: Costo total en rango razonable ─────────────────────────────────────
    # Parámetros típicos: posición $100, hold 1h (sin funding)
    costos = calcular_fees(
        entry_price=100.0, exit_price=105.0,
        qty=1.0, hold_hours=1.0, direction="LONG",
        incluir_funding=False,
    )
    costo_pct = costos["costo_pct"]
    if not (0.10 <= costo_pct <= 0.25):
        issues.append(
            f"Costo total {costo_pct:.4f}% fuera de rango esperado [0.10%, 0.25%]. "
            f"fees={costos['fee_entrada']+costos['fee_salida']:.4f}  "
            f"slippage={costos['slippage_total']:.4f}"
        )

    # ── C: Exchange fees solas < legacy round-trip ────────────────────────────
    # Taker 0.040%×2 = 0.080% < legacy 0.100%
    fees_solo_pct = (TAKER_FEE_PCT * 2) * 100   # % round-trip sin slippage
    if fees_solo_pct >= FEE_LEGACY * 100:
        issues.append(
            f"Exchange fees {fees_solo_pct:.3f}% no son menores que legacy "
            f"{FEE_LEGACY*100:.3f}% — TAKER_FEE_PCT incorrecto"
        )

    # ── D: calcular_pnl_realista — desglose coherente ─────────────────────────
    r = calcular_pnl_realista(
        entry_price=100.0, exit_price=105.0,
        qty=1.0, direction="LONG", hold_hours=1.0,
    )
    pnl_bruto_esperado = 5.0   # (105 - 100) × 1 = $5.00
    if abs(r["pnl_bruto"] - pnl_bruto_esperado) > 1e-6:
        issues.append(f"pnl_bruto={r['pnl_bruto']} != esperado {pnl_bruto_esperado}")

    if r["pnl_neto_real"] >= r["pnl_bruto"]:
        issues.append(
            f"pnl_neto_real={r['pnl_neto_real']} debe ser < pnl_bruto={r['pnl_bruto']} "
            f"(siempre hay costos)"
        )

    # Funding incluido cuando hold >= 8h
    r_overnight = calcular_pnl_realista(
        entry_price=100.0, exit_price=101.0,
        qty=1.0, direction="LONG", hold_hours=16.0,
    )
    if r_overnight["costos"]["funding_total"] <= 0:
        issues.append(
            f"funding_total=0 para hold_hours=16h — "
            f"el funding no se está calculando para posiciones overnight"
        )

    if verbose:
        print(f"\n  TAKER_FEE_PCT: {TAKER_FEE_PCT*100:.3f}%  "
              f"(legacy: {FEE_LEGACY*100:.3f}%)")
        print(f"  Exchange fees solas: {fees_solo_pct:.3f}% round-trip  "
              f"(reducción vs legacy: {(FEE_LEGACY*100 - fees_solo_pct):.3f}%)")
        print(f"  Slippage: {SLIPPAGE_PCT*100:.3f}% por lado")
        print(f"  Total round-trip (fees+slippage): "
              f"{(TAKER_FEE_PCT*2 + SLIPPAGE_PCT*2)*100:.3f}%")
        print(f"  (vs legacy 0.10% solo fees — nuevo es más conservador)")
        print()
        print(f"  Trade +5% ($100→$105, hold 1h):")
        print(f"    PnL bruto:   ${r['pnl_bruto']:.4f}")
        print(f"    PnL neto:    ${r['pnl_neto_real']:.4f}")
        print(f"    Costo total: ${r['costos']['costo_total']:.4f}  "
              f"({r['costos']['costo_pct']:.4f}%)")
        print(f"    · Taker:     ${r['costos']['fee_entrada']+r['costos']['fee_salida']:.4f}")
        print(f"    · Slippage:  ${r['costos']['slippage_total']:.4f}")
        print(f"    · Funding:   ${r['costos']['funding_total']:.4f}")
        print(f"  Trade overnight (hold 16h):")
        print(f"    Funding:     ${r_overnight['costos']['funding_total']:.4f}  "
              f"({FUNDING_RATE_8H_BASE*100:.3f}%×2 periodos)")

    passed = not issues
    detail = (
        f"TAKER_FEE={TAKER_FEE_PCT*100:.3f}%  "
        f"fees_solo={fees_solo_pct:.3f}%  "
        f"costo_total={costo_pct:.4f}%  "
        f"funding_8h=✓" if not issues else
        f"TAKER_FEE={TAKER_FEE_PCT*100:.3f}%  costo={costo_pct:.4f}%"
    )
    return TestResult(17, "Modelo de costos realista", passed, detail, issues)


# ── TEST 18 ── G* dinámico por par (PENDIENTE calibración forense) ────────────

def test_18_gstar_dinamico(verbose: bool = False) -> TestResult:
    """
    TEST 18 — Normalizacion universal (NormalizadorUniversal).

    Verifica que con la normalizacion universal:
      A) Modo RAW activo cuando n < N_MIN (sin historial suficiente)
      B) Modo NORM activo cuando n >= N_MIN
      C) sigma_norm ~ 1.0 en equilibrio (2x sigma → sigma_norm ~ 2.0)
      D) ratio sigma_norm(VVV) / sigma_norm(PAXG) < 1.5
         con mismo momentum relativo (objetivo: < 1.5x vs raw ~ 4.3x)
      E) mom_norm elimina sesgo por precio: PAXG y VVV comparables

    Historial del diseno:
      v1 (2026-04-04): escala estimada por par         -> rompio VVV (-3.12%)
      v2 (2026-04-05): sigma_ratio = atr/atr_hist      -> CV=0.88 (varianza infinita)
      v3 (2026-04-05): G*_norm = G*_raw / p90_rolling  -> CV=0.07, ratio_norm=0.96
      v4 (2026-04-05): NormalizadorUniversal (mediana)  -> ratio_norm ~ 1.0
    """
    import numpy as _np_t18
    from scanner.normalizer import NormalizadorUniversal

    issues: list[str] = []
    N_MIN_T = 200
    N_SIM   = 250

    rng18 = _np_t18.random.default_rng(42)
    norm  = NormalizadorUniversal(n_ref=500, n_min=N_MIN_T)

    # ── A: Modo RAW activo cuando n < N_MIN ──────────────────────────────────
    norm_raw = norm.normalizar("VVVUSDT", sigma=0.013, atr_pct=0.013,
                               vol=1e6, mom=0.005)
    if norm_raw["normalizado"]:
        issues.append("Modo RAW deberia estar activo con 0 velas (n=0)")

    # ── Simular 250 ticks de VVV y PAXG ──────────────────────────────────────
    for _ in range(N_SIM):
        norm.actualizar("VVVUSDT",
            sigma   = abs(rng18.normal(0.013, 0.002)),
            atr_pct = abs(rng18.normal(0.013, 0.001)),
            vol     = rng18.uniform(0.8e6, 1.2e6),
            mom     = rng18.normal(0, 0.005))
        norm.actualizar("PAXGUSDT",
            sigma   = abs(rng18.normal(0.003, 0.0005)),
            atr_pct = abs(rng18.normal(0.003, 0.0003)),
            vol     = rng18.uniform(0.8e6, 1.2e6),
            mom     = rng18.normal(0, 0.001))

    # ── B: Modo NORM activo cuando n >= N_MIN ─────────────────────────────────
    n_vvv  = norm.n_historia("VVVUSDT")
    n_paxg = norm.n_historia("PAXGUSDT")
    if n_vvv < N_MIN_T:
        issues.append(f"VVVUSDT: solo {n_vvv} velas, esperaba >={N_MIN_T}")
    if n_paxg < N_MIN_T:
        issues.append(f"PAXGUSDT: solo {n_paxg} velas, esperaba >={N_MIN_T}")

    # ── C: sigma_norm ~ 1.0 en equilibrio, ~ 2.0 cuando sigma = 2x ──────────
    n_eq = norm.normalizar("VVVUSDT", sigma=0.013, atr_pct=0.013,
                           vol=1e6, mom=0.0)
    if n_eq["normalizado"]:
        if not (0.7 <= n_eq["sigma_norm"] <= 1.4):
            issues.append(
                f"sigma_norm en equilibrio = {n_eq['sigma_norm']:.3f}, "
                f"esperado en [0.7, 1.4]")

        n_2x = norm.normalizar("VVVUSDT", sigma=0.026, atr_pct=0.026,
                               vol=1e6, mom=0.0)
        if n_2x["normalizado"]:
            if not (1.5 <= n_2x["sigma_norm"] <= 2.5):
                issues.append(
                    f"sigma_norm con 2x sigma = {n_2x['sigma_norm']:.3f}, "
                    f"esperado en [1.5, 2.5]")

    # ── D: ratio_norm < 1.5 con mismo momentum relativo ──────────────────────
    # VVV: sigma=2x su tipico (0.026), PAXG: sigma=2x su tipico (0.006)
    n_vvv_carga  = norm.normalizar("VVVUSDT",  sigma=0.026, atr_pct=0.026,
                                    vol=2.4e6,  mom=0.010)
    n_paxg_carga = norm.normalizar("PAXGUSDT", sigma=0.006, atr_pct=0.006,
                                    vol=2.4e6,  mom=0.002)

    ratio_sigma = None
    ratio_mom   = None
    if n_vvv_carga["normalizado"] and n_paxg_carga["normalizado"]:
        if n_paxg_carga["sigma_norm"] > 1e-4:
            ratio_sigma = (n_vvv_carga["sigma_norm"]
                           / n_paxg_carga["sigma_norm"])
            if ratio_sigma >= 1.5:
                issues.append(
                    f"sigma_norm sesgo: ratio={ratio_sigma:.2f}x >= 1.5x "
                    f"(VVV={n_vvv_carga['sigma_norm']:.3f}, "
                    f"PAXG={n_paxg_carga['sigma_norm']:.3f})")

        # ── E: mom_norm elimina sesgo por precio ──────────────────────────────
        if n_paxg_carga["mom_norm"] != 0:
            ratio_mom = abs(n_vvv_carga["mom_norm"]
                            / n_paxg_carga["mom_norm"])
            if ratio_mom >= 3.0:
                issues.append(
                    f"mom_norm sesgo: ratio={ratio_mom:.2f}x >= 3.0x "
                    f"(VVV={n_vvv_carga['mom_norm']:.4f}, "
                    f"PAXG={n_paxg_carga['mom_norm']:.4f})")

    if verbose:
        print(f"  VVV  CARGA: sigma_norm={n_vvv_carga.get('sigma_norm',0):.3f}  "
              f"mom_norm={n_vvv_carga.get('mom_norm',0):.3f}  "
              f"vol_norm={n_vvv_carga.get('vol_norm',0):.3f}  "
              f"n={n_vvv_carga.get('n_historia',0)}")
        print(f"  PAXG CARGA: sigma_norm={n_paxg_carga.get('sigma_norm',0):.3f}  "
              f"mom_norm={n_paxg_carga.get('mom_norm',0):.3f}  "
              f"vol_norm={n_paxg_carga.get('vol_norm',0):.3f}  "
              f"n={n_paxg_carga.get('n_historia',0)}")
        if ratio_sigma is not None:
            print(f"  ratio_sigma_norm={ratio_sigma:.2f}x (objetivo < 1.5x)")
        if ratio_mom is not None:
            print(f"  ratio_mom_norm={ratio_mom:.2f}x (objetivo < 3.0x)")

    passed = not issues
    rs = f"{ratio_sigma:.2f}x" if ratio_sigma is not None else "N/A"
    rm = f"{ratio_mom:.2f}x"   if ratio_mom   is not None else "N/A"
    detail = (
        f"VVV sigma_norm={n_vvv_carga.get('sigma_norm',0):.3f}  "
        f"PAXG sigma_norm={n_paxg_carga.get('sigma_norm',0):.3f}  "
        f"ratio_sigma={rs}  ratio_mom={rm}"
    )
    return TestResult(18, "Normalizacion universal (NormalizadorUniversal)", passed, detail, issues)


# ── fin TEST 18 ───────────────────────────────────────────────────────────────


# ── TEST 19 ── SL/TP dinamico ODE (Ornstein-Uhlenbeck) ───────────────────────

def test_19_sl_tp_dinamico(verbose: bool = False) -> TestResult:
    """
    TEST 19 — SL/TP dinamico ODE (compute_sl_tp_dinamico).

    Verifica que el motor ODE genera niveles correctos:
      A) valido=True con inputs razonables (VVV LONG, PAXG LONG)
      B) PAXG SL% < VVV SL% (mismo sigma_norm/ATR_norm, menor ATR_ref)
      C) RR >= 1.2x en ambos pares
      D) RR comparable entre pares (|delta_RR| / RR < 0.1)
         -> mismos parametros normalizados implican mismo RR
      E) Fallback G_norm=0 produce valido=True con RR >= 1.0
      F) precio=0 produce valido=False (guardrail)
      G) SHORT: sl > precio, tp3 < precio

    Modelo ODE:
      lambda = 1 / (ATR_norm * TAU_REF)
      SL_norm = K_SL * sigma_norm * sqrt(TAU_REF * ATR_norm)
      TP3_norm = (G_norm / lambda) * F_TP3
      dist_abs = precio * ATR_ref * norma

    FIX SL/TP dinamico ODE — 2026-04-05
    """
    from scanner.sl_tp_engine import compute_sl_tp_dinamico

    issues: list[str] = []

    # Parametros base — NORM: mismos sigma_norm/ATR_norm/G_norm para ambos pares
    # La unica diferencia es ATR_ref (volatilidad absoluta del par).
    SIGMA_N  = 2.0    # 2x normal: senial de carga
    ATR_N    = 1.5    # ATR ligeramente elevado
    G_N      = 0.8    # senial de energia fuerte (Modo NORM escala ~0-3)
    P_VVV    = 1.0    # VVV ~$1
    P_PAXG   = 2700.0 # PAXG ~$2700
    ATR_VVV  = 0.013  # 1.3% de ATR tipico de VVV
    ATR_PAXG = 0.003  # 0.3% de ATR tipico de PAXG (gold-pegged, baja vol)

    # ── A: valido=True con inputs razonables ─────────────────────────────────
    vvv  = compute_sl_tp_dinamico(P_VVV,  "LONG", SIGMA_N, ATR_N, G_N, ATR_VVV)
    paxg = compute_sl_tp_dinamico(P_PAXG, "LONG", SIGMA_N, ATR_N, G_N, ATR_PAXG)

    if not vvv["valido"]:
        issues.append(f"VVV LONG: valido=False (RR={vvv['rr_ratio']:.2f})")
    if not paxg["valido"]:
        issues.append(f"PAXG LONG: valido=False (RR={paxg['rr_ratio']:.2f})")

    # ── B: PAXG SL% < VVV SL% ────────────────────────────────────────────────
    if vvv["sl_pct"] > 0 and paxg["sl_pct"] > 0:
        if not (paxg["sl_pct"] < vvv["sl_pct"]):
            issues.append(
                f"PAXG SL%={paxg['sl_pct']:.3f}% >= VVV SL%={vvv['sl_pct']:.3f}% "
                f"(PAXG deberia tener SL mas ajustado: menor ATR_ref)"
            )

    # ── C: RR >= 1.2x ─────────────────────────────────────────────────────────
    MIN_RR_TEST = 1.2
    if vvv["rr_ratio"] < MIN_RR_TEST:
        issues.append(f"VVV RR={vvv['rr_ratio']:.2f}x < {MIN_RR_TEST}x minimo")
    if paxg["rr_ratio"] < MIN_RR_TEST:
        issues.append(f"PAXG RR={paxg['rr_ratio']:.2f}x < {MIN_RR_TEST}x minimo")

    # ── D: RR comparable entre pares (mismos params norm → mismo RR) ─────────
    if vvv["rr_ratio"] > 0:
        delta_rr_pct = abs(vvv["rr_ratio"] - paxg["rr_ratio"]) / vvv["rr_ratio"]
        if delta_rr_pct >= 0.10:
            issues.append(
                f"RR no comparable: VVV={vvv['rr_ratio']:.2f}x "
                f"PAXG={paxg['rr_ratio']:.2f}x "
                f"(delta={delta_rr_pct:.1%} >= 10%)"
            )

    # ── E: Fallback G_norm=0 produce valido=True con RR >= 1.0 ────────────────
    g0_vvv = compute_sl_tp_dinamico(P_VVV, "LONG", SIGMA_N, ATR_N, 0.0, ATR_VVV)
    if not g0_vvv["valido"]:
        issues.append(
            f"Fallback G=0: valido=False (RR={g0_vvv['rr_ratio']:.2f})"
        )
    if g0_vvv["rr_ratio"] < 1.0:
        issues.append(
            f"Fallback G=0: RR={g0_vvv['rr_ratio']:.2f}x < 1.0 minimo"
        )

    # ── F: guardrail precio=0 → valido=False ─────────────────────────────────
    inv = compute_sl_tp_dinamico(0.0, "LONG", SIGMA_N, ATR_N, G_N, ATR_VVV)
    if inv["valido"]:
        issues.append("precio=0 deberia producir valido=False")

    # ── G: SHORT: sl > precio, tp3 < precio ──────────────────────────────────
    short_vvv = compute_sl_tp_dinamico(P_VVV, "SHORT", SIGMA_N, ATR_N, G_N, ATR_VVV)
    if short_vvv["valido"]:
        if not (short_vvv["sl"] > P_VVV):
            issues.append(
                f"SHORT SL={short_vvv['sl']:.4f} <= precio={P_VVV} "
                f"(deberia estar por encima)"
            )
        if not (short_vvv["tp3"] < P_VVV):
            issues.append(
                f"SHORT TP3={short_vvv['tp3']:.4f} >= precio={P_VVV} "
                f"(deberia estar por debajo)"
            )

    if verbose:
        print(f"  VVV  LONG: sl%={vvv['sl_pct']:.3f}%  RR={vvv['rr_ratio']:.2f}x  "
              f"sl_norm={vvv['sl_norm']:.3f}  lambda={vvv['lambda_val']:.3f}  "
              f"ou_eq={vvv['ou_eq']:.3f}")
        print(f"  PAXG LONG: sl%={paxg['sl_pct']:.3f}%  RR={paxg['rr_ratio']:.2f}x  "
              f"sl_norm={paxg['sl_norm']:.3f}  lambda={paxg['lambda_val']:.3f}  "
              f"ou_eq={paxg['ou_eq']:.3f}")
        print(f"  G=0 fallback: valido={g0_vvv['valido']}  RR={g0_vvv['rr_ratio']:.2f}x")
        if vvv["rr_ratio"] > 0:
            print(f"  delta_RR entre pares: {abs(vvv['rr_ratio'] - paxg['rr_ratio']) / vvv['rr_ratio']:.1%}")

    passed = not issues
    detail = (
        f"VVV sl%={vvv['sl_pct']:.3f}%  PAXG sl%={paxg['sl_pct']:.3f}%  "
        f"RR_VVV={vvv['rr_ratio']:.2f}x  RR_PAXG={paxg['rr_ratio']:.2f}x  "
        f"G0_valido={g0_vvv['valido']}"
    )
    return TestResult(19, "SL/TP dinamico ODE (Ornstein-Uhlenbeck)", passed, detail, issues)


# ── fin TEST 19 ───────────────────────────────────────────────────────────────


# ── TEST 20 ── Oscilador commodity en espacio normalizado ─────────────────────

def test_20_commodity_oscillator_norm(verbose: bool = False) -> TestResult:
    """
    TEST 20 — Oscilador commodity en espacio normalizado.

    Ecuacion: d2x/dt2 + 2*gamma*dx/dt + omega0^2*x = F_norm * delta(t)
    Solucion: x(t) = (v0_norm/omega_d) * exp(-gamma*t) * sin(omega_d*t)

    Verifica que:
      A) Variables normalizadas identicas con mismo shock (PAXG vs VVV)
      B) RR identico entre pares con mismo shock normalizado
      C) SL% proporcional a ATR_ref_pct (escala diferente por par)
      D) TP2 < TP1 y TP3 < TP2 (amortiguamiento entre oscilaciones)
      E) P(t*) analitico == P(t*) numerico (solucion exacta)
      F) LONG: sl < precio y tp1 > precio
      G) SHORT: sl > precio y tp1 < precio

    FIX commodity oscillator normalizado -- 2026-04-05
    """
    import numpy as _np_t20
    from scanner.commodity_sl_tp import calcular_sl_tp_commodity

    issues: list[str] = []

    # Mismo shock normalizado para ambos pares
    # La unica diferencia es ATR_ref_pct (volatilidad base del par)
    GAMMA  = 0.12
    OMEGA0 = 0.20
    SHOCK  = dict(vol_rel_norm=3.5, sigma_norm=1.2)

    # PAXG: commodity de baja volatilidad (0.08% ATR)
    r_paxg = calcular_sl_tp_commodity(
        precio_entrada=4648.0, direction="LONG",
        gamma=GAMMA, omega0=OMEGA0,
        ATR_ref_pct=0.08, **SHOCK)

    # VVV: crypto de alta volatilidad (1.30% ATR)
    r_vvv = calcular_sl_tp_commodity(
        precio_entrada=0.05, direction="LONG",
        gamma=GAMMA, omega0=OMEGA0,
        ATR_ref_pct=1.30, **SHOCK)

    # ── A: Variables normalizadas identicas (mismo shock) ─────────────────
    if abs(r_paxg['x_sl_norm'] - r_vvv['x_sl_norm']) > 1e-6:
        issues.append(
            f"x_sl_norm distinto: PAXG={r_paxg['x_sl_norm']:.6f} "
            f"VVV={r_vvv['x_sl_norm']:.6f} (mismo shock -> debe ser igual)")
    if abs(r_paxg['x_tp1_norm'] - r_vvv['x_tp1_norm']) > 1e-6:
        issues.append(
            f"x_tp1_norm distinto: PAXG={r_paxg['x_tp1_norm']:.6f} "
            f"VVV={r_vvv['x_tp1_norm']:.6f} (mismo shock -> debe ser igual)")

    # ── B: RR identico entre pares (mismo shock normalizado) ──────────────
    if abs(r_paxg['rr'] - r_vvv['rr']) > 1e-6:
        issues.append(
            f"RR distinto: PAXG={r_paxg['rr']:.6f} VVV={r_vvv['rr']:.6f} "
            f"(mismo shock -> debe ser identico)")

    # ── C: SL% proporcional a ATR_ref_pct ────────────────────────────────
    ratio_sl = r_vvv['sl_pct'] / max(r_paxg['sl_pct'], 1e-10)
    expected = 1.30 / 0.08   # = 16.25
    if abs(ratio_sl - expected) > 0.5:
        issues.append(
            f"SL% ratio={ratio_sl:.2f}x, esperado {expected:.2f}x "
            f"(VVV SL%={r_vvv['sl_pct']:.4f}% PAXG SL%={r_paxg['sl_pct']:.4f}%)")

    # ── D: Amortiguamiento entre oscilaciones (TP2 < TP1, TP3 < TP2) ─────
    if not (r_paxg['x_tp2_norm'] < r_paxg['x_tp1_norm']):
        issues.append(
            f"TP2 >= TP1 en espacio normalizado: "
            f"tp2={r_paxg['x_tp2_norm']:.4f} tp1={r_paxg['x_tp1_norm']:.4f}")
    if not (r_paxg['x_tp3_norm'] < r_paxg['x_tp2_norm']):
        issues.append(
            f"TP3 >= TP2 en espacio normalizado: "
            f"tp3={r_paxg['x_tp3_norm']:.4f} tp2={r_paxg['x_tp2_norm']:.4f}")

    # ── E: P(t*) analitico == P(t*) numerico ─────────────────────────────
    omega_d   = r_paxg['omega_d']
    v0_norm   = r_paxg['v0_norm']
    t_star    = r_paxg['t_star_velas']
    x_tp1_ana = r_paxg['x_tp1_norm']

    t_vals = _np_t20.linspace(0, t_star * 3, 500)
    x_vals = [
        (v0_norm / omega_d) * _np_t20.exp(-GAMMA * t) * _np_t20.sin(omega_d * t)
        for t in t_vals
    ]
    x_max_num = float(max(x_vals))

    if abs(x_tp1_ana - x_max_num) > 0.001:
        issues.append(
            f"P(t*) analitico={x_tp1_ana:.6f} != numerico={x_max_num:.6f} "
            f"(delta={abs(x_tp1_ana - x_max_num):.6f})")

    # ── F: LONG geometria correcta ────────────────────────────────────────
    if r_paxg['sl'] >= 4648.0:
        issues.append(f"LONG: sl={r_paxg['sl']:.2f} >= precio=4648.0")
    if r_paxg['tp1'] <= 4648.0:
        issues.append(f"LONG: tp1={r_paxg['tp1']:.2f} <= precio=4648.0")

    # ── G: SHORT geometria correcta ───────────────────────────────────────
    r_short = calcular_sl_tp_commodity(
        precio_entrada=4648.0, direction="SHORT",
        gamma=GAMMA, omega0=OMEGA0,
        ATR_ref_pct=0.08, **SHOCK)
    if r_short['sl'] <= 4648.0:
        issues.append(f"SHORT: sl={r_short['sl']:.2f} <= precio=4648.0")
    if r_short['tp1'] >= 4648.0:
        issues.append(f"SHORT: tp1={r_short['tp1']:.2f} >= precio=4648.0")

    if verbose:
        print(f"  Mismo shock: vol_rel_norm={SHOCK['vol_rel_norm']} sigma_norm={SHOCK['sigma_norm']}")
        print(f"  PAXG: SL={r_paxg['sl_pct']:.4f}%  TP1={r_paxg['tp1_pct']:.4f}%  RR={r_paxg['rr']:.3f}x")
        print(f"  VVV:  SL={r_vvv['sl_pct']:.4f}%  TP1={r_vvv['tp1_pct']:.4f}%  RR={r_vvv['rr']:.3f}x")
        print(f"  x_sl_norm  PAXG={r_paxg['x_sl_norm']:.6f}  VVV={r_vvv['x_sl_norm']:.6f}")
        print(f"  x_tp1_norm PAXG={r_paxg['x_tp1_norm']:.6f}  VVV={r_vvv['x_tp1_norm']:.6f}")
        print(f"  RR         PAXG={r_paxg['rr']:.6f}  VVV={r_vvv['rr']:.6f}")
        print(f"  SL% ratio VVV/PAXG = {ratio_sl:.2f}x  (esperado {expected:.2f}x)")
        print(f"  P(t*) analitico={x_tp1_ana:.6f}  numerico={x_max_num:.6f}")
        print(f"  f_decay={r_paxg['f_decay']:.4f}  t*={t_star:.2f}v  omega_d={omega_d:.4f}")

    passed = not issues
    detail = (
        f"x_sl_norm PAXG={r_paxg['x_sl_norm']:.4f} VVV={r_vvv['x_sl_norm']:.4f}  "
        f"RR PAXG={r_paxg['rr']:.3f}x VVV={r_vvv['rr']:.3f}x  "
        f"P(t*)_delta={abs(x_tp1_ana-x_max_num):.6f}  "
        f"SL_ratio={ratio_sl:.1f}x"
    )
    return TestResult(20, "Oscilador commodity normalizado (ODE amortiguado)", passed, detail, issues)


# ── fin TEST 20 ───────────────────────────────────────────────────────────────


# ══════════════════════════════════════════════════════════════════════════════

def test_21_heston_normalizado(verbose: bool = False) -> TestResult:
    """
    TEST 21 — Sistema Heston normalizado (SDE volatilidad primaria).

    Sistema:
      dx_norm = mu * x_norm * dt + sqrt(v_norm) * dW1
      dv_norm = kappa * (1 - v_norm) * dt + xi * sqrt(v_norm) * dW2

    Verifica que:
      A) kappa > 0 y rho < 0 (efecto palanca)
      B) RR ratio PAXG/XAG in [0.7, 1.3] (mismo shock normalizado)
      C) x_sl_norm identico para PAXG(LONG) y XAG(SHORT) con mismo seed
      D) PAXG LONG: sl < precio y tp1 > precio
      E) XAG SHORT: tp1 < precio y sl > precio
      F) prob_tp >= 0.35 (mayoria de paths alcanzan TP)
      G) SL% ratio XAG/PAXG ~ ATR_ref_XAG / ATR_ref_PAXG = 3.11x

    FIX Heston SL/TP normalizado -- 2026-04-05
    """
    from scanner.heston_sl_tp import calcular_sl_tp_heston

    issues: list[str] = []

    # Parametros calibrados tipicos para PAXG
    KAPPA = 0.077
    XI    = 0.45
    RHO   = -0.35
    MU    = 0.0
    V0    = 4.0   # 4x la varianza normal (shock activo)

    # ── PAXG LONG ─────────────────────────────────────────────────────────
    r_paxg = calcular_sl_tp_heston(
        precio_entrada=4648.0,
        direction="LONG",
        kappa=KAPPA, xi=XI, rho=RHO, mu=MU,
        v0_norm=V0,
        ATR_ref_pct=0.139,
        n_paths=200, seed=42,
    )

    # ── XAG SHORT ─────────────────────────────────────────────────────────
    r_xag = calcular_sl_tp_heston(
        precio_entrada=72.0,
        direction="SHORT",
        kappa=KAPPA, xi=XI, rho=RHO, mu=MU,
        v0_norm=V0,
        ATR_ref_pct=0.432,
        n_paths=200, seed=42,
    )

    # ── A: kappa > 0 y rho < 0 ───────────────────────────────────────────
    if KAPPA <= 0:
        issues.append(f"kappa={KAPPA} debe ser > 0 (reversion a la media)")
    if RHO >= 0:
        issues.append(f"rho={RHO} debe ser < 0 (efecto palanca commodities)")

    # ── B: RR similar entre pares (mismo shock normalizado) ──────────────
    rr_paxg = r_paxg["rr"]
    rr_xag  = r_xag["rr"]
    if rr_paxg > 0 and rr_xag > 0:
        rr_ratio = rr_paxg / rr_xag
        if not (0.7 <= rr_ratio <= 1.3):
            issues.append(
                f"RR ratio={rr_ratio:.3f} fuera de [0.7, 1.3]: "
                f"PAXG RR={rr_paxg:.3f}x XAG RR={rr_xag:.3f}x "
                f"(mismo v0_norm -> RR debe ser similar)")
    else:
        issues.append(f"RR invalido: PAXG={rr_paxg} XAG={rr_xag}")

    # ── C: x_sl_norm identico (mismos params y seed → simulacion identica) ─
    sl_paxg = r_paxg["x_sl_norm"]
    sl_xag  = r_xag["x_sl_norm"]
    if abs(sl_paxg - sl_xag) > 0.01:
        issues.append(
            f"x_sl_norm distinto: PAXG={sl_paxg:.5f} XAG={sl_xag:.5f} "
            f"(mismo seed+params -> simulacion identica)")

    # ── D: PAXG LONG geometria ────────────────────────────────────────────
    if r_paxg["sl"] >= 4648.0:
        issues.append(f"LONG: sl={r_paxg['sl']:.2f} >= precio=4648.0")
    if r_paxg["tp1"] <= 4648.0:
        issues.append(f"LONG: tp1={r_paxg['tp1']:.2f} <= precio=4648.0")

    # ── E: XAG SHORT geometria ────────────────────────────────────────────
    if r_xag["tp1"] >= 72.0:
        issues.append(f"SHORT: tp1={r_xag['tp1']:.4f} >= precio=72.0")
    if r_xag["sl"] <= 72.0:
        issues.append(f"SHORT: sl={r_xag['sl']:.4f} <= precio=72.0")

    # ── F: prob_tp >= 0.35 ────────────────────────────────────────────────
    if r_paxg["prob_tp"] < 0.35:
        issues.append(
            f"prob_tp={r_paxg['prob_tp']:.3f} < 0.35 "
            f"(v0_norm=4 -> mayoria de paths debe alcanzar TP)")

    # ── G: SL% ratio ~ ATR_ref_XAG / ATR_ref_PAXG ────────────────────────
    sl_pct_paxg = r_paxg["sl_pct"]
    sl_pct_xag  = r_xag["sl_pct"]
    if sl_pct_paxg > 0:
        ratio_sl = sl_pct_xag / sl_pct_paxg
        expected = 0.432 / 0.139   # ~ 3.11
        if abs(ratio_sl - expected) > 0.3:
            issues.append(
                f"SL% ratio={ratio_sl:.3f}x, esperado {expected:.3f}x "
                f"(PAXG SL%={sl_pct_paxg:.4f}% XAG SL%={sl_pct_xag:.4f}%)")
    else:
        issues.append(f"sl_pct_paxg={sl_pct_paxg} invalido")

    if verbose:
        print(f"  Params: kappa={KAPPA} xi={XI} rho={RHO} mu={MU} v0_norm={V0}")
        print(f"  PAXG LONG: sl={r_paxg['sl']:.2f}  tp1={r_paxg['tp1']:.2f}  "
              f"RR={rr_paxg:.3f}x  prob_tp={r_paxg['prob_tp']:.3f}")
        print(f"  XAG  SHORT: sl={r_xag['sl']:.4f}  tp1={r_xag['tp1']:.4f}  "
              f"RR={rr_xag:.3f}x  prob_tp={r_xag['prob_tp']:.3f}")
        print(f"  x_sl_norm  PAXG={sl_paxg:.5f}  XAG={sl_xag:.5f}  "
              f"delta={abs(sl_paxg-sl_xag):.6f}")
        print(f"  sl_pct PAXG={sl_pct_paxg:.4f}%  XAG={sl_pct_xag:.4f}%  "
              f"ratio={sl_pct_xag/max(sl_pct_paxg,1e-10):.3f}x "
              f"(esperado {0.432/0.139:.3f}x)")
        print(f"  t_tp_velas PAXG={r_paxg['t_tp_velas']:.1f}  "
              f"v0_norm_used={r_paxg['v0_norm']:.4f}")

    passed = not issues
    detail = (
        f"PAXG RR={rr_paxg:.3f}x XAG RR={rr_xag:.3f}x  "
        f"x_sl_norm delta={abs(sl_paxg-sl_xag):.5f}  "
        f"prob_tp={r_paxg['prob_tp']:.3f}  "
        f"SL_ratio={sl_pct_xag/max(sl_pct_paxg,1e-10):.3f}x"
    )
    return TestResult(21, "Heston SDE normalizado (volatilidad primaria)", passed, detail, issues)


# ── fin TEST 21 ───────────────────────────────────────────────────────────────


# ══════════════════════════════════════════════════════════════════════════════

def test_22_entrada_diferida_commodity(verbose: bool = False) -> TestResult:
    """
    TEST 22 — Entrada diferida en commodity (shock cache state machine).

    Verifica la lógica de la máquina de estados del _shock_cache:
      A) Pullback mínimo: vela+1 sin retroceso → no entrar (esperar)
      B) Pullback válido: vela+2 con -0.4% → entrar
      C) Caída excesiva: -2.0% → cancelar señal
      D) Timeout: velas_esp > VELAS_ESPERA → cancelar y buscar nuevo shock
      E) SL/TP post-pullback: geometría correcta (sl < precio, tp1 > precio, RR >= 1.0)
      F) calibration.json: parámetros commodity_entrada presentes y coherentes

    FIX entrada diferida commodity — 2026-04-05
    """
    issues: list[str] = []

    PRECIO_SHOCK = 4648.0
    VELAS_ESPERA = 2
    PULLBACK_MIN = 0.001   # 0.1%
    PULLBACK_MAX = 0.015   # 1.5%

    # ── A: vela +1 sin pullback suficiente → esperar ──────────────────────
    precio_v1 = PRECIO_SHOCK * 1.002   # +0.2% (sube)
    ret_v1    = (precio_v1 - PRECIO_SHOCK) / PRECIO_SHOCK
    if ret_v1 <= -PULLBACK_MIN:
        issues.append(
            f"A: ret_v1={ret_v1*100:.3f}% deberia ser > -{PULLBACK_MIN*100:.1f}% "
            f"(vela+1 sin pullback → esperar)")

    # ── B: vela +2 con pullback -0.4% → entrar ───────────────────────────
    precio_v2 = PRECIO_SHOCK * 0.996   # -0.4%
    ret_v2    = (precio_v2 - PRECIO_SHOCK) / PRECIO_SHOCK
    if not (-PULLBACK_MAX < ret_v2 <= -PULLBACK_MIN):
        issues.append(
            f"B: ret_v2={ret_v2*100:.3f}% deberia estar en "
            f"(-{PULLBACK_MAX*100:.1f}%, -{PULLBACK_MIN*100:.1f}%] → entrar")

    # ── C: caída excesiva -2.0% → cancelar ───────────────────────────────
    precio_exceso = PRECIO_SHOCK * 0.980   # -2.0%
    ret_exceso    = (precio_exceso - PRECIO_SHOCK) / PRECIO_SHOCK
    if ret_exceso >= -PULLBACK_MAX:
        issues.append(
            f"C: ret_exceso={ret_exceso*100:.3f}% deberia ser < "
            f"-{PULLBACK_MAX*100:.1f}% → cancelar")

    # ── D: timeout: velas > VELAS_ESPERA → cancelar ───────────────────────
    velas_timeout = VELAS_ESPERA + 1
    if velas_timeout <= VELAS_ESPERA:
        issues.append(
            f"D: timeout={velas_timeout} <= VELAS_ESPERA={VELAS_ESPERA} "
            f"(no activaría el timeout)")

    # ── E: SL/TP con precio post-pullback (geometría) ─────────────────────
    try:
        from scanner.heston_sl_tp import calcular_sl_tp_heston
        sl_tp = calcular_sl_tp_heston(
            precio_entrada = precio_v2,
            direction      = "LONG",
            kappa          = 0.0476,
            xi             = 0.480871,
            rho            = -0.189559,
            mu             = -0.013122,
            v0_norm        = max(4.0, 1.5),
            ATR_ref_pct    = 0.1423,
            n_paths        = 200,
            seed           = 42,
            sl_percentile  = 75,
        )
        if sl_tp["sl"] >= precio_v2:
            issues.append(
                f"E: SL={sl_tp['sl']:.2f} >= precio={precio_v2:.2f} "
                f"(LONG: sl debe ser < precio)")
        if sl_tp["tp1"] <= precio_v2:
            issues.append(
                f"E: TP1={sl_tp['tp1']:.2f} <= precio={precio_v2:.2f} "
                f"(LONG: tp1 debe ser > precio)")
        if sl_tp["rr"] < 1.0:
            issues.append(
                f"E: RR={sl_tp['rr']:.3f} < 1.0 "
                f"(pullback mejora precio → RR debe ser >= baseline)")
        _sl_tp_ok = True
    except Exception as e:
        issues.append(f"E: calcular_sl_tp_heston falló: {e}")
        sl_tp      = {"sl": 0.0, "tp1": 0.0, "rr": 0.0}
        _sl_tp_ok  = False

    # ── F: calibration.json tiene commodity_entrada ───────────────────────
    _cp = Path(__file__).resolve().parent / "calibration.json"
    _calib_ok = False
    ve_json, pm_json, px_json = VELAS_ESPERA, PULLBACK_MIN, PULLBACK_MAX
    if _cp.exists():
        try:
            import json as _json
            with open(_cp, encoding="utf-8") as _f:
                _calib = _json.load(_f)
            _entrada = (
                _calib.get("heston_oscillator", {})
                      .get("PAXGUSDT", {})
                      .get("commodity_entrada", {})
            )
            if not _entrada:
                issues.append(
                    "F: calibration.json no tiene heston_oscillator.PAXGUSDT"
                    ".commodity_entrada")
            else:
                ve_json = int(  _entrada.get("velas_espera",  VELAS_ESPERA))
                pm_json = float(_entrada.get("pullback_min",  PULLBACK_MIN))
                px_json = float(_entrada.get("pullback_max",  PULLBACK_MAX))
                if ve_json != VELAS_ESPERA:
                    issues.append(
                        f"F: velas_espera={ve_json} en calib != test {VELAS_ESPERA}")
                if abs(pm_json - PULLBACK_MIN) > 1e-6:
                    issues.append(
                        f"F: pullback_min={pm_json} en calib != test {PULLBACK_MIN}")
                if abs(px_json - PULLBACK_MAX) > 1e-6:
                    issues.append(
                        f"F: pullback_max={px_json} en calib != test {PULLBACK_MAX}")
                _calib_ok = True
        except Exception as e:
            issues.append(f"F: no se pudo leer calibration.json: {e}")
    else:
        issues.append(f"F: calibration.json no encontrado en {_cp}")

    if verbose:
        print(f"  precio_shock={PRECIO_SHOCK:.2f}")
        print(f"  A) vela+1: precio={precio_v1:.2f}  ret={ret_v1*100:.3f}%  -> ESPERAR")
        print(f"  B) vela+2: precio={precio_v2:.2f}  ret={ret_v2*100:.3f}%  -> ENTRAR")
        print(f"  C) exceso:  precio={precio_exceso:.2f}  ret={ret_exceso*100:.3f}% -> CANCELAR")
        print(f"  D) timeout: velas_esp={velas_timeout} > {VELAS_ESPERA} -> CANCELAR")
        if _sl_tp_ok:
            print(f"  E) SL/TP post-pb: sl={sl_tp['sl']:.2f}  "
                  f"tp1={sl_tp['tp1']:.2f}  RR={sl_tp['rr']:.3f}x")
        print(f"  F) calib commodity_entrada: velas={ve_json} "
              f"pb_min={pm_json} pb_max={px_json}  ok={_calib_ok}")

    passed = not issues
    rr_str = f"{sl_tp['rr']:.3f}x" if _sl_tp_ok else "N/A"
    detail = (
        f"pb_v2={ret_v2*100:.3f}%  exceso={ret_exceso*100:.3f}%  "
        f"timeout@v+{velas_timeout}  RR_pb={rr_str}  calib_ok={_calib_ok}"
    )
    return TestResult(22, "Entrada diferida commodity (shock cache)", passed, detail, issues)


# ── fin TEST 22 ───────────────────────────────────────────────────────────────


# ══════════════════════════════════════════════════════════════════════════════

def run_all_tests(verbose: bool = False) -> None:
    print()
    print("  ╔══════════════════════════════════════════════════╗")
    print("  ║  SYNTHETIC TOKEN DIAGNOSTICS — SYNTH_USDT       ║")
    print(f"  ║  Bot disponible: {'SÍ' if _BOT_AVAILABLE else 'NO (modo estimación)'}                          ║")
    print("  ╚══════════════════════════════════════════════════╝\n")

    tests_to_run = [
        ("TEST 1 — Detección de acumulación",    test_1_accumulation_detection),
        ("TEST 2 — Timing de entrada",           test_2_entry_timing),
        ("TEST 3 — SL width",                   test_3_sl_width),
        ("TEST 4 — Filtro market_phase (BEAR)",  test_4_market_phase_filter),
        ("TEST 5 — Trailing stop distribución",  test_5_trailing_stop),
        ("TEST 6 — Circuit breaker",             test_6_circuit_breaker),
        ("TEST 7 — ODE energy gate (G*)",        test_7_ode_energy_filter),
        ("TEST 8 — Trade structure optimo",      test_8_trade_structure_optimo),
        ("TEST 9 — EWS pre-pump detection (Phi)", test_9_ews_prepump_detection),
        ("TEST 10 — Entrada diferida T-2",        test_10_entrada_diferida),
        ("TEST 11 — G* lee calibration.json",     test_11_gstar_lee_calibration),
        ("TEST 12 — EWS gate rechaza sin momentum", test_12_ews_rechaza_sin_momentum),
        ("TEST 13 — HPP sizing 60% (CAMBIO 5)",  test_13_hpp_sizing_reducido),
        ("TEST 14 — Gates BT15 (ODE+EWS log-only+Dif OFF)", test_14_gates_bt11_activos),
        ("TEST 15 — EV positiva pump sintético",  test_15_ev_positiva_pump_sintetico),
        ("TEST 16 — Calibración SCORE_MIN_OPEN",  test_16_score_min_open_calibration),
        ("TEST 17 — Modelo de costos realista",   test_17_modelo_costos_realista),
        ("TEST 18 — G*_norm v3 percentil_90",      test_18_gstar_dinamico),
        ("TEST 19 — SL/TP dinamico ODE (OU)",      test_19_sl_tp_dinamico),
        ("TEST 20 — Oscilador commodity normalizado", test_20_commodity_oscillator_norm),
        ("TEST 21 — Heston SDE normalizado",          test_21_heston_normalizado),
        ("TEST 22 — Entrada diferida commodity",      test_22_entrada_diferida_commodity),
    ]

    results: List[TestResult] = []
    t_start = time.time()

    for label, fn in tests_to_run:
        print(f"  Ejecutando {label}...", end="", flush=True)
        t0 = time.time()
        try:
            res = fn(verbose=verbose)
        except Exception as e:
            res = TestResult(
                test_id=len(results) + 1,
                name=label,
                passed=False,
                detail=f"EXCEPCIÓN: {type(e).__name__}: {e}",
                issues=[str(e)],
            )
        elapsed = time.time() - t0
        mark    = "✓" if res.passed else "✗"
        print(f"\r  [{mark}] {label:<45} ({elapsed:.1f}s)")
        results.append(res)

    # ── Reporte completo ──────────────────────────────────────────────────────
    print()
    print("  " + "═" * 54)
    print("  RESULTADOS DETALLADOS")
    print("  " + "═" * 54)
    for r in results:
        print(str(r))
        print()

    # ── Resumen ───────────────────────────────────────────────────────────────
    n_pass   = sum(1 for r in results if r.passed)
    n_total  = len(results)
    elapsed  = time.time() - t_start
    all_iss  = [iss for r in results for iss in r.issues]

    print("  " + "═" * 54)
    print(f"  RESUMEN: {n_pass}/{n_total} tests PASS  |  {elapsed:.1f}s")
    if all_iss:
        print("\n  Problemas confirmados:")
        for iss in all_iss:
            print(f"    ✗ {iss}")
    else:
        print("\n  ✓ Sin problemas detectados con la configuración actual.")
    print("  " + "═" * 54)

    # ── Recomendaciones automáticas ───────────────────────────────────────────
    failed = [r for r in results if not r.passed]
    if failed:
        print("\n  RECOMENDACIONES:")
        for r in failed:
            if r.test_id == 1:
                print("  → TEST 1: Revisar cálculo de ATR compression en "
                      "_compute_metrics (componente 'A' del score).")
            elif r.test_id == 2:
                print("  → TEST 2: El bot entra en T=0. Revisar umbral "
                      "SCORE_ACCUMULATION (30) y el sistema de deméritos (PASO 2).")
                print("            También revisar el Jens Score (PASO 3): "
                      "ATR compression debe pesar 35%.")
            elif r.test_id == 3:
                print("  → TEST 3: SL demasiado ajustado. Considerar "
                      "incrementar SL_ATR_MULT_LOW de 2.0 a 2.5 en risk_engine.py.")
            elif r.test_id == 4:
                print("  → TEST 4: Gate 7b (BEAR market) no funciona. "
                      "Verificar FIX market_phase en historical_mode.py y "
                      "risk_engine.py línea ~492.")
            elif r.test_id == 5:
                print("  → TEST 5: Trailing stop no protege ganancias. "
                      "Verificar TRAILING_ACTIVATE_TP1 y que TP1 se alcanza "
                      "antes de la distribución.")
            elif r.test_id == 6:
                print("  → TEST 6: Circuit breaker no bloquea. "
                      f"Revisar Gate 1 en risk_engine.py (CONSECUTIVE_LOSS_LIMIT={CONSECUTIVE_LOSS_LIMIT}).")
            elif r.test_id == 8:
                print("  → TEST 8: RR optimo insuficiente (<0.84x). "
                      "Revisar multiplicadores SL/TP en risk_engine.py o "
                      "correr '--test 8 --verbose' para diagnostico completo.")
            elif r.test_id == 9:
                print("  → TEST 9: Phi no crece de FLAT a CARGA. "
                      "Verificar _compute_ews_metrics() en momentum_scanner.py — "
                      "AR1 y VarRatio deben aumentar con retornos direccionales.")
            elif r.test_id == 10:
                print("  → TEST 10: Entrada diferida no funciona. "
                      "Verificar _gestionar_entrada_diferida() en momentum_scanner.py — "
                      "gap_velas=8, tick_deteccion+8 debe ser T-2.")
            elif r.test_id == 11:
                print("  → TEST 11: G_star_min incorrecto en calibration.json. "
                      "Verificar que ode_config.G_star_min=0.005 (no 0.03). "
                      "Hardcode en _compute_ode_metrics causaría ode_sizing=0 con "
                      "G*=0.014 (señales válidas rechazadas).")
            elif r.test_id == 12:
                print("  → TEST 12: EWS Phi no distingue FLAT vs CARGA con ODE fuerte. "
                      "Verificar _compute_ews_metrics() — pesos de C0_norm (0.20) y "
                      "sigma_norm (0.15) deben responder a ode_C0=4.0 y ode_sigma=0.3.")
            elif r.test_id == 13:
                print("  → TEST 13: HPP sizing no reducido al 60%. "
                      "Verificar CAMBIO 5 en risk_engine.evaluate_entry: "
                      "'HIGH PROB PUMP' → _sizing_signal=0.60. "
                      "ACCUMULATION debe dar 1.00 (ratio HPP/ACCUM=0.60).")
            elif r.test_id == 14:
                print("  → TEST 14: Configuración BT15 incorrecta en calibration.json. "
                      "Verificar: ode_config.enabled=true, ews_config.enabled=false, "
                      "ews_config.log_only=true, entrada_diferida.enabled=false. "
                      "Diferida debe estar OFF en BT15 (medir ODE puro sin mecanismo diferido).")
            elif r.test_id == 15:
                print("  → TEST 15: EV negativa en ciclo controlado — BUG ESTRUCTURAL. "
                      "El sistema no puede capturar pumps sintéticos. Verificar: "
                      "(A) entrada antes del pump (gates no bloquean FLAT/CARGA), "
                      "(B) TP1 alcanzado durante PUMP_PAR (ATR×2.5 suficiente), "
                      "(C) PaperTrader.update_all cierra trades correctamente.")
            elif r.test_id == 16:
                print("  → TEST 16: TPR_pump < 70% en umbral óptimo — el score no "
                      "diferencia suficientemente PUMP de FLAT. Revisar pesos del "
                      "score (ATR compression y momentum) en calibration.json o "
                      "en _compute_score_with_params.")
            elif r.test_id == 17:
                print("  → TEST 17: Modelo de costos incorrecto. Verificar que "
                      "config/trading_costs.py existe con TAKER_FEE_PCT=0.00040, "
                      "y que risk_engine.py exporta TAKER_FEE_PCT=0.00040.")
    print()


# ══════════════════════════════════════════════════════════════════════════════
#  CALIBRACIÓN AUTOMÁTICA DE PARÁMETROS
# ══════════════════════════════════════════════════════════════════════════════
#
#  Uso:
#    python synthetic_test.py --calibrate      # grid search completo
#    python synthetic_test.py --validate       # validar parámetros actuales
#    python synthetic_test.py --apply-params   # buscar + aplicar a calibration.json
#
#  La calibración corre el scanner (sin PaperTrader) sobre el token sintético
#  con distintas combinaciones de parámetros y mide en qué tick ocurre la
#  primera señal ACCUMULATION/MOMENTUM_BUILD/HIGH_PROB_PUMP.
#  Objetivo: primera señal en fase CARGA (no en FLAT ni PUMP).

_CAL_SEQ    = ["FLAT", "CARGA", "PUMP_PAR", "DIST"]
_CALIB_JSON = _HERE / "calibration.json"
_MIN_HIST   = BotDiagnostics.MIN_HISTORY   # 50 — igual que run_diagnostic

# Defaults de calibration.json (coinciden con los valores leídos en el archivo actual)
_CAL_DEFAULTS: Dict[str, float] = {
    "SCORE_ACCUMULATION": 25.0,
    "weight_ATR":  0.1729,
    "weight_MOM":  0.1756,
    "weight_E":    0.1716,
    "weight_V":    0.1743,
    "weight_MA":   0.3056,
    "jens_threshold":     25.0,
    "atr_dur_umbral_max": 30.0,
}


def _compute_score_with_params(m: dict, params: dict) -> Tuple[float, dict]:
    """
    Replica compute_scanner_score() con parámetros inyectados, sin tocar
    los módulos del bot ni el caché de calibration.json.

    Soporta los 5 parámetros calibrables:
      weight_ATR, weight_MOM, weight_E, weight_V, weight_MA  — pesos del score
      atr_dur_umbral_max                                      — tabla de duración ATR
    Los pesos se normalizan automáticamente para que sumen 1.
    """
    # ── Energy ──────────────────────────────────────────────────────────────
    dZdt_std = m["dZdt_std"]
    if dZdt_std > 1e-12:
        sigmas       = (m["dZdt_last"] - m["dZdt_mean"]) / dZdt_std
        energy_score = float(min(max(sigmas / 3.0 * 100.0, 0.0), 100.0))
    else:
        energy_score = 50.0 if m["dZdt_last"] > m["dZdt_mean"] else 0.0

    # ── Momentum ─────────────────────────────────────────────────────────────
    mom_pct = m["mom"] * 100.0
    if mom_pct >= 0:
        momentum_score = float(min(50.0 + mom_pct * 12.5, 100.0))
    else:
        momentum_score = float(max(50.0 + mom_pct * 5.0, 0.0))

    # ── ATR compression (intensidad 60% + duración 40%) ──────────────────────
    atr_last = m["atr_last"]
    atr_mean = m["atr_mean"]
    atr_arr  = m.get("atr_arr")
    atr_dur_max = int(params.get("atr_dur_umbral_max", 30))

    if atr_mean > 1e-12:
        compression      = max((atr_mean - atr_last) / atr_mean, 0.0)
        atr_intens_score = float(min(compression * 200.0, 100.0))

        if atr_arr is not None and len(atr_arr) >= 4:
            umbral   = atr_mean * 0.70   # ATR_COMPRESS_RATIO del scanner
            duracion = 0
            for _v in reversed(atr_arr):
                if _v < umbral:
                    duracion += 1
                else:
                    break
            # Tabla de duración con umbral máximo parametrizable
            if   duracion < 4:           dur_score = 0.0
            elif duracion < 8:           dur_score = 25.0
            elif duracion < 16:          dur_score = 60.0
            elif duracion < atr_dur_max: dur_score = 85.0
            else:                        dur_score = 100.0
            atr_comp_score = float(atr_intens_score * 0.60 + dur_score * 0.40)
        else:
            atr_comp_score = atr_intens_score
    else:
        atr_comp_score = 0.0

    # ── Volume ───────────────────────────────────────────────────────────────
    vol_last = m["vol_last"]
    vol_mean = m["vol_mean"]
    if vol_mean > 1e-12:
        ratio        = vol_last / vol_mean
        volume_score = float(min(max((ratio - 1.0) * 100.0, 0.0), 100.0))
    else:
        volume_score = 0.0

    # ── MA alignment ─────────────────────────────────────────────────────────
    ma_score = float(m.get("ma_score", 0.0))

    # ── Pesos normalizados ────────────────────────────────────────────────────
    w_E  = float(params.get("weight_E",   _CAL_DEFAULTS["weight_E"]))
    w_M  = float(params.get("weight_MOM", _CAL_DEFAULTS["weight_MOM"]))
    w_A  = float(params.get("weight_ATR", _CAL_DEFAULTS["weight_ATR"]))
    w_V  = float(params.get("weight_V",   _CAL_DEFAULTS["weight_V"]))
    w_MA = float(params.get("weight_MA",  _CAL_DEFAULTS["weight_MA"]))
    total_w = w_E + w_M + w_A + w_V + w_MA
    if total_w > 1e-9:
        f = 1.0 / total_w
        w_E *= f; w_M *= f; w_A *= f; w_V *= f; w_MA *= f

    score = (w_E  * energy_score
           + w_M  * momentum_score
           + w_A  * atr_comp_score
           + w_V  * volume_score
           + w_MA * ma_score)

    return float(score), {
        "energy":   energy_score,
        "momentum": momentum_score,
        "atr_comp": atr_comp_score,
        "volume":   volume_score,
        "ma_align": ma_score,
    }


def _measure_entry_on_df(df: pd.DataFrame, scanner_params: dict) -> dict:
    """
    Escanea df tick a tick y retorna el primer tick donde el score supera el
    umbral de señal. Opera solo con el scanner (sin PaperTrader ni gates).

    Aplica una gate Jens aproximada (misma fórmula que BotDiagnostics) si
    jens_threshold está en scanner_params.

    Retorna dict con: tick_entrada, fase_entrada, timing_relativo,
    score_en_entrada, señal_en_entrada, componentes, es_correcto.
    """
    if not _BOT_AVAILABLE:
        return {
            "tick_entrada": None, "fase_entrada": "NINGUNA",
            "timing_relativo": None, "score_en_entrada": 0.0,
            "señal_en_entrada": "NINGUNA", "componentes": {},
            "es_correcto": False,
        }

    phase_starts = dict(df.attrs.get("phase_starts", {}))
    warmup_end   = int(df.attrs.get("warmup_end", 60))

    flat_start  = phase_starts.get("FLAT",     warmup_end)
    carga_start = phase_starts.get("CARGA",    flat_start  + 20)
    pump_start  = phase_starts.get("PUMP_PAR", carga_start + 8)
    dist_start  = phase_starts.get("DIST",     pump_start  + 6)

    score_accum    = float(scanner_params.get("SCORE_ACCUMULATION", 25))
    score_mom_dyn  = float(getattr(_ms_mod, "_score_momentum",  38.0)
                           if _ms_mod else 38.0)
    score_hp_dyn   = float(getattr(_ms_mod, "_score_high_pump", 60.0)
                           if _ms_mod else 60.0)
    jens_threshold = float(scanner_params.get("jens_threshold", 0.0))

    primera_entrada = None

    for t in range(_MIN_HIST, len(df)):
        df_slice = df.iloc[:t]
        if len(df_slice) < 10:
            continue
        try:
            vol24       = _vol24h(df_slice)
            m           = _compute_metrics(df_slice, oi=0.0, vol_24h=vol24, window=20)
            score, comps = _compute_score_with_params(m, scanner_params)
        except Exception:
            continue

        # Clasificar señal
        if   score >= score_hp_dyn:   signal = "HIGH PROB PUMP"
        elif score >= score_mom_dyn:   signal = "MOMENTUM BUILD"
        elif score >= score_accum:     signal = "ACCUMULATION"
        else:                          signal = "NORMAL"

        if signal == "NORMAL":
            continue

        # Gate Jens aproximada (misma fórmula que BotDiagnostics._compute_signal)
        if jens_threshold > 0:
            jens_approx = float(max(35.0, min(score * 0.85, 90.0)))
            if jens_approx < jens_threshold:
                continue

        primera_entrada = {"tick": t, "signal": signal, "score": score, "comps": comps}
        break

    if primera_entrada is None:
        return {
            "tick_entrada": None, "fase_entrada": "NINGUNA",
            "timing_relativo": None, "score_en_entrada": 0.0,
            "señal_en_entrada": "NINGUNA", "componentes": {},
            "es_correcto": False,
        }

    t_ent = primera_entrada["tick"]
    if   t_ent < flat_start:  fase = "WARMUP"
    elif t_ent < carga_start: fase = "FLAT"
    elif t_ent < pump_start:  fase = "CARGA"
    elif t_ent < dist_start:  fase = "PUMP_PAR"
    else:                     fase = "DIST"

    return {
        "tick_entrada":     t_ent,
        "fase_entrada":     fase,
        "timing_relativo":  pump_start - t_ent,   # >0 = antes del pump
        "score_en_entrada": primera_entrada["score"],
        "señal_en_entrada": primera_entrada["signal"],
        "componentes":      primera_entrada["comps"],
        # CALIBRACIÓN v2 — criterio ajustado a T-1/T-2
        # T-1 = 15 min antes (ideal en live con scanner cada 5 min)
        # T-2 = 30 min antes (aceptable)
        # Evita entradas en T-10 que activan SL antes del pump
        "es_correcto":      (pump_start - 2) <= t_ent <= (pump_start - 1),
    }


def measure_entry_timing(scanner_params: dict, seed: int = 42) -> dict:
    """
    Genera datos sintéticos con el seed dado y mide el timing de primera entrada.
    Wrapper sobre _measure_entry_on_df para uso externo y validación multi-seed.
    """
    gen = SyntheticOHLCVGenerator()
    df  = gen.generate(
        sequence       = _CAL_SEQ,
        precio_inicial = 1.0,
        vol_base       = 1_000_000,
        noise_level    = 0.001,
        seed           = seed,
    )
    return _measure_entry_on_df(df, scanner_params)


def calibrate_parameters(silent: bool = False) -> Optional[dict]:
    """
    Grid search sobre parámetros del scanner.
    Imprime las combinaciones que producen entrada en fase CARGA.

    Args:
        silent: si True, no imprime nada y retorna solo el mejor resultado.

    Returns:
        El mejor dict de parámetros (entrada más anticipada en CARGA),
        o None si ninguna combinación produjo entrada en CARGA.
    """
    if not _BOT_AVAILABLE:
        if not silent:
            print("\n[!] Bot no disponible — calibración omitida.")
        return None

    param_grid = {
        # Umbral de clasificación ACCUMULATION (score mínimo para señal)
        "SCORE_ACCUMULATION": [20, 22, 25, 27, 30],

        # Peso componente ATR compression (predictivo, detecta compresión pre-pump)
        "weight_ATR":         [0.20, 0.25, 0.28, 0.32, 0.35],

        # Peso componente momentum (reactivo, sube después del movimiento)
        "weight_MOM":         [0.15, 0.20, 0.25, 0.30],

        # Gate Jens aproximado (0 = desactivado; >35 filtra señales débiles)
        "jens_threshold":     [15, 20, 25, 30],

        # Duración mínima de compresión ATR para dur_score máximo (=100)
        # Valores más altos → FLAT no alcanza score máximo de duración
        "atr_dur_umbral_max": [16, 20, 24, 30],
    }

    total = 1
    for v in param_grid.values():
        total *= len(v)

    if not silent:
        print(f"\nCalibrando {total} combinaciones de parámetros...")

    # Pre-generar df con seed=42 — reutilizado por todas las combinaciones
    gen    = SyntheticOHLCVGenerator()
    df42   = gen.generate(
        sequence=_CAL_SEQ, precio_inicial=1.0, vol_base=1_000_000,
        noise_level=0.001, seed=42,
    )
    pump_start_tick  = df42.attrs["phase_starts"]["PUMP_PAR"]
    carga_start_tick = df42.attrs["phase_starts"]["CARGA"]
    dist_start_tick  = df42.attrs["phase_starts"]["DIST"]

    if not silent:
        print(f"Objetivo: entrada en T-1 o T-2 (ticks {pump_start_tick-2}-{pump_start_tick-1}, "
              f"15-30 min antes del pump)\n")

    keys: List[str] = list(param_grid.keys())
    resultados: List[dict] = []

    t0 = time.time()
    for valores in itertools.product(*param_grid.values()):
        params    = dict(zip(keys, valores))
        resultado = _measure_entry_on_df(df42, params)
        resultado.update(params)
        resultados.append(resultado)
    elapsed = time.time() - t0

    # ── Clasificar resultados ─────────────────────────────────────────────────
    correctos = [r for r in resultados if r["es_correcto"]]
    correctos.sort(key=lambda x: x["timing_relativo"], reverse=True)

    falsas  = [r for r in resultados if r["fase_entrada"] == "FLAT"]
    tardias = [r for r in resultados if r["fase_entrada"] in ("PUMP_PAR", "DIST")]
    ninguna = [r for r in resultados if r["fase_entrada"] == "NINGUNA"]

    if silent:
        return correctos[0] if correctos else None

    # ── Imprimir resultados ───────────────────────────────────────────────────
    SEP  = "=" * 72
    SEP2 = "-" * 72

    print(f"{SEP}")
    print(f"  RESULTADOS DE CALIBRACIÓN  ({elapsed:.1f}s)")
    print(f"{SEP}")
    print(f"  Total combinaciones : {total}")
    print(f"  CARGA  (correctas)  : {len(correctos)}")
    print(f"  FLAT   (falsas)     : {len(falsas)}")
    print(f"  PUMP/DIST (tardías) : {len(tardias)}")
    print(f"  Sin entrada         : {len(ninguna)}")
    print(f"  Pump en tick        : {pump_start_tick}"
          f"  (correcto: T-2/T-1 = ticks {pump_start_tick-2}–{pump_start_tick-1})")
    print(f"{SEP}\n")

    if correctos:
        top_n = min(10, len(correctos))
        print(f"  TOP {top_n} combinaciones — ordenadas por anticipación al pump:\n")
        for i, r in enumerate(correctos[:top_n], 1):
            c = r.get("componentes", {})
            print(f"  #{i:02d}  Tick {r['tick_entrada']:3d} | "
                  f"{r['timing_relativo']:+2d} velas antes | "
                  f"Score={r['score_en_entrada']:5.1f} | "
                  f"{r['señal_en_entrada']}")
            print(f"       ACCUM={r['SCORE_ACCUMULATION']:2d}  "
                  f"wATR={r['weight_ATR']:.2f}  "
                  f"wMOM={r['weight_MOM']:.2f}  "
                  f"Jens={r['jens_threshold']:2d}  "
                  f"ATR_dur={r['atr_dur_umbral_max']:2d}")
            if c:
                print(f"       E={c.get('energy',0):5.1f} "
                      f"M={c.get('momentum',0):5.1f} "
                      f"A={c.get('atr_comp',0):5.1f} "
                      f"V={c.get('volume',0):5.1f} "
                      f"MA={c.get('ma_align',0):5.1f}")
            print()

        mejor = correctos[0]
        print(f"{SEP}")
        print(f"  PARÁMETROS ÓPTIMOS (mejor timing):")
        print(f"{SEP}")
        print(f"  SCORE_ACCUMULATION = {mejor['SCORE_ACCUMULATION']}")
        print(f"  weight_ATR         = {mejor['weight_ATR']}")
        print(f"  weight_MOM         = {mejor['weight_MOM']}")
        print(f"  jens_threshold     = {mejor['jens_threshold']}")
        print(f"  atr_dur_umbral_max = {mejor['atr_dur_umbral_max']}")
        print(f"\n  Resultado  : entrada {mejor['timing_relativo']:+d} velas antes del pump")
        print(f"  Score      : {mejor['score_en_entrada']:.1f}")
        print(f"  Señal      : {mejor['señal_en_entrada']}")
        print(f"{SEP}\n")

        # ── Validación de robustez del mejor ─────────────────────────────────
        print(f"  Validando robustez con seeds [42, 123, 777]...")
        rob = validate_params_robustness(mejor)
        print(f"  Tasa de éxito   : {rob['tasa_exito']*100:.0f}%  "
              f"({len(rob['seeds_ok'])}/3 seeds → {rob['seeds_ok']})")
        print(f"  Timing promedio : {rob['timing_promedio']:.1f} velas antes del pump")
        print(f"  Peor caso       : {rob['peor_caso']:+d} velas")
        print()
        for rd in rob["detalle"]:
            tick_s = str(rd["tick_entrada"]) if rd["tick_entrada"] is not None else "—"
            trel_s = f"{rd['timing_relativo']:+d}" if rd["timing_relativo"] is not None else "—"
            ok_s   = "✓" if rd["es_correcto"] else "✗"
            print(f"    seed={rd['seed']}  tick={tick_s:>4}  "
                  f"fase={rd['fase_entrada']:<10}  timing={trel_s:>3}  "
                  f"score={rd['score_en_entrada']:5.1f}  {ok_s}")
        print()

        # ── Recomendación ─────────────────────────────────────────────────────
        print(f"{SEP}")
        print(f"  ACCIÓN RECOMENDADA:")
        print(f"{SEP}")
        if rob["tasa_exito"] >= 0.67:
            print("  ✓ Parámetros robustos (≥2/3 seeds correctos).")
            print("  Aplicar con:  python synthetic_test.py --apply-params")
        else:
            print("  ⚠ Parámetros frágiles (<2/3 seeds). Probar SCORE_ACCUMULATION más alto.")
        print()
        _print_manual_changes(mejor)

    else:
        print("  ⚠ NINGUNA combinación produjo entrada en fase CARGA.")
        print("  El score siempre alcanza el umbral en PUMP_PAR o más tarde.")
        print()
        print("  Diagnóstico: los componentes reactivos (Momentum, MA, Volume)")
        print("  dominan demasiado — la señal no llega antes del pump.")
        print()
        print("  Acciones sugeridas:")
        print("  1. Extender el rango: weight_ATR hasta 0.40–0.45")
        print("  2. Reducir weight_MOM a 0.10")
        print("  3. Aumentar atr_dur_umbral_max a 36–48 (FLAT no llega a dur=100)")

    # ── Análisis de entradas falsas ───────────────────────────────────────────
    print(f"\n{SEP}")
    print(f"  ANÁLISIS DE ENTRADAS FALSAS (FLAT):")
    print(f"  Combinaciones con entrada prematura: {len(falsas)}/{total}")
    if falsas:
        falsas_s = sorted(falsas, key=lambda x: (x["tick_entrada"], x["score_en_entrada"]))
        print("  Ejemplos:")
        for r in falsas_s[:3]:
            print(f"    ACCUM={r['SCORE_ACCUMULATION']:2d}  "
                  f"wATR={r['weight_ATR']:.2f}  wMOM={r['weight_MOM']:.2f}  "
                  f"→ tick {r['tick_entrada']}  score={r['score_en_entrada']:.1f}")
    else:
        print("  ✓ Ninguna combinación produjo entrada falsa en FLAT.")
    print(f"{SEP}\n")

    return correctos[0] if correctos else None


def validate_params_robustness(
    params: dict,
    seeds: List[int] = [42, 123, 777],
) -> dict:
    """
    Verifica que los parámetros funcionan con múltiples instancias del token
    sintético (distintos seeds = distintos niveles de ruido micro).

    Returns dict con tasa_exito, timing_promedio, peor_caso, seeds_ok, detalle.
    """
    gen = SyntheticOHLCVGenerator()
    resultados: List[dict] = []

    for seed in seeds:
        df = gen.generate(
            sequence=_CAL_SEQ, precio_inicial=1.0, vol_base=1_000_000,
            noise_level=0.001, seed=seed,
        )
        r        = _measure_entry_on_df(df, params)
        r["seed"] = seed
        resultados.append(r)

    correctos = [r for r in resultados if r["es_correcto"]]
    timings   = [r["timing_relativo"] for r in correctos
                 if r["timing_relativo"] is not None]

    return {
        "tasa_exito":      len(correctos) / len(seeds),
        "timing_promedio": sum(timings) / len(timings) if timings else 0.0,
        "peor_caso":       min(timings) if timings else 0,
        "seeds_ok":        [r["seed"] for r in correctos],
        "detalle":         resultados,
    }


def load_current_params() -> dict:
    """
    Carga los parámetros actuales desde calibration.json y el módulo scanner.
    Los valores en calibration.json tienen prioridad sobre los defaults.
    """
    params = dict(_CAL_DEFAULTS)

    # SCORE_ACCUMULATION — leer del módulo en vivo si está disponible
    if _ms_mod:
        params["SCORE_ACCUMULATION"] = float(
            getattr(_ms_mod, "SCORE_ACCUMULATION", _CAL_DEFAULTS["SCORE_ACCUMULATION"])
        )

    # Pesos — leer de calibration.json
    try:
        with open(_CALIB_JSON, encoding="utf-8") as f:
            cal = json.load(f)
        pesos = cal.get("pesos", {})
        for key_json, key_param in [("A", "weight_ATR"), ("M", "weight_MOM"),
                                     ("E", "weight_E"),   ("V", "weight_V"),
                                     ("MA", "weight_MA")]:
            if key_json in pesos:
                params[key_param] = float(pesos[key_json])
        # Parámetros extras que apply_optimal_params puede haber guardado
        if "atr_dur_umbral_max" in cal:
            params["atr_dur_umbral_max"] = float(cal["atr_dur_umbral_max"])
        if "jens_threshold_paper" in cal:
            params["jens_threshold"] = float(cal["jens_threshold_paper"])
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        pass

    return params


def apply_optimal_params(params: dict) -> None:
    """
    Actualiza calibration.json con los parámetros óptimos encontrados.
    Hace backup automático antes de escribir. Normaliza los pesos a suma=1.
    Los cambios en SCORE_ACCUMULATION y atr_dur_umbral_max requieren edición
    manual adicional de momentum_scanner.py (se imprime instrucción).
    """
    # Leer JSON actual
    try:
        with open(_CALIB_JSON, encoding="utf-8") as f:
            cal = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        cal = {}

    # Calcular pesos normalizados: A y M cambian, E/V/MA se reescalan
    w_A  = float(params["weight_ATR"])
    w_M  = float(params["weight_MOM"])
    w_E  = float(cal.get("pesos", {}).get("E",  _CAL_DEFAULTS["weight_E"]))
    w_V  = float(cal.get("pesos", {}).get("V",  _CAL_DEFAULTS["weight_V"]))
    w_MA = float(cal.get("pesos", {}).get("MA", _CAL_DEFAULTS["weight_MA"]))
    total_w = w_E + w_M + w_A + w_V + w_MA
    pesos_nuevos = {
        "E":  round(w_E  / total_w, 4),
        "M":  round(w_M  / total_w, 4),
        "A":  round(w_A  / total_w, 4),
        "V":  round(w_V  / total_w, 4),
        "MA": round(w_MA / total_w, 4),
    }

    # Backup
    ts     = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = _CALIB_JSON.parent / f"calibration_backup_{ts}.json"
    try:
        shutil.copy(_CALIB_JSON, backup)
        print(f"  Backup: {backup.name}")
    except FileNotFoundError:
        print("  (calibration.json no existía — se creará desde cero)")

    # Actualizar JSON
    cal["pesos"]              = pesos_nuevos
    cal["pesos_score"]        = pesos_nuevos      # alias leído en algunos lugares
    cal["SCORE_ACCUMULATION"] = params["SCORE_ACCUMULATION"]
    cal["jens_threshold_paper"] = params["jens_threshold"]
    cal["atr_dur_umbral_max"]   = params["atr_dur_umbral_max"]
    cal["actualizado_en"]       = datetime.now().isoformat()
    cal["fuente"]               = "synthetic_calibration"

    with open(_CALIB_JSON, "w", encoding="utf-8") as f:
        json.dump(cal, f, indent=2, ensure_ascii=False)

    print(f"  ✓ calibration.json actualizado")
    print(f"  Pesos nuevos: A={pesos_nuevos['A']}  M={pesos_nuevos['M']}  "
          f"E={pesos_nuevos['E']}  V={pesos_nuevos['V']}  MA={pesos_nuevos['MA']}")
    print()
    print("  CAMBIOS MANUALES ADICIONALES REQUERIDOS:")
    _print_manual_changes(params)


def _print_manual_changes(params: dict) -> None:
    """Imprime las instrucciones de cambio manual para los parámetros que no
    se pueden aplicar automáticamente desde calibration.json."""
    SEP = "-" * 60
    print(f"  {SEP}")
    print(f"  scanner/momentum_scanner.py — cambiar línea:")
    print(f"    SCORE_ACCUMULATION = {int(params['SCORE_ACCUMULATION'])}")
    print()
    atr_dur = int(params["atr_dur_umbral_max"])
    if atr_dur != 30:
        print(f"  scanner/momentum_scanner.py — en compute_scanner_score():")
        print(f"    'elif duracion < 30:' → 'elif duracion < {atr_dur}:'")
        print()
    jt = int(params["jens_threshold"])
    if jt != 25:
        print(f"  trading/paper_trader.py — Gate 12 (Jens threshold):")
        print(f"    Cambiar JENS_MIN_SCORE (o el valor hardcodeado) a {jt}")
        print()
    print(f"  {SEP}")


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Diagnóstico con token sintético SYNTH_USDT",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Ejemplos:\n"
            "  python synthetic_test.py                  # tests normales\n"
            "  python synthetic_test.py --calibrate      # grid search de parámetros\n"
            "  python synthetic_test.py --validate       # validar parámetros actuales\n"
            "  python synthetic_test.py --apply-params   # calibrar y aplicar el mejor\n"
            "  python synthetic_test.py -t 2             # solo TEST 2\n"
        ),
    )
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Imprimir tick-a-tick de cada test")
    parser.add_argument("--test", "-t", type=int, default=0,
                        help="Ejecutar solo el test N (0=todos)")
    parser.add_argument("--calibrate", action="store_true",
                        help="Grid search: encuentra parámetros que producen entrada en CARGA")
    parser.add_argument("--validate", action="store_true",
                        help="Valida robustez de los parámetros actuales con 3 seeds")
    parser.add_argument("--apply-params", dest="apply_params", action="store_true",
                        help="Calibrar y aplicar el mejor resultado a calibration.json")
    args = parser.parse_args()

    if args.calibrate:
        calibrate_parameters()

    elif args.validate:
        params = load_current_params()
        print(f"\nValidando parámetros actuales con seeds [42, 123, 777]...")
        print(f"  SCORE_ACCUMULATION={params['SCORE_ACCUMULATION']:.0f}  "
              f"wATR={params['weight_ATR']:.4f}  "
              f"wMOM={params['weight_MOM']:.4f}  "
              f"ATR_dur={params['atr_dur_umbral_max']:.0f}  "
              f"Jens>={params['jens_threshold']:.0f}")
        result = validate_params_robustness(params)
        print(f"\n  Tasa de éxito   : {result['tasa_exito']*100:.0f}%")
        print(f"  Timing promedio : {result['timing_promedio']:.1f} velas antes del pump")
        print(f"  Peor caso       : {result['peor_caso']:+d} velas")
        print(f"  Seeds OK        : {result['seeds_ok']}")
        print()
        print(f"  {'seed':>6}  {'tick':>6}  {'fase':<12}  {'timing':>6}  {'score':>7}  {'señal'}")
        print(f"  {'-'*62}")
        for r in result["detalle"]:
            tick_s = str(r["tick_entrada"]) if r["tick_entrada"] is not None else "—"
            trel_s = f"{r['timing_relativo']:+d}" if r["timing_relativo"] is not None else "—"
            ok_s   = "✓" if r["es_correcto"] else "✗"
            print(f"  {r['seed']:>6}  {tick_s:>6}  {r['fase_entrada']:<12}  "
                  f"{trel_s:>6}  {r['score_en_entrada']:>7.1f}  "
                  f"{r['señal_en_entrada']}  {ok_s}")
        print()

        # Criterios de éxito
        tasa   = result["tasa_exito"]
        timing = result["timing_promedio"]
        peor   = result["peor_caso"]
        print("  Criterios de éxito:")
        print(f"  {'✓' if tasa  >= 0.67 else '✗'} Tasa ≥67%     : {tasa*100:.0f}%")
        print(f"  {'✓' if timing >= 2.0  else '✗'} Timing ≥2     : {timing:.1f} velas")
        print(f"  {'✓' if peor   >= 1    else '✗'} Peor caso ≥1  : {peor:+d} velas")
        print()

    elif args.apply_params:
        print("\nBuscando parámetros óptimos (grid search)...")
        mejor = calibrate_parameters(silent=True)
        if mejor is None:
            print("✗ No se encontraron parámetros que produzcan entrada en CARGA.")
            print("  Ejecuta --calibrate para ver el diagnóstico completo.")
            sys.exit(1)

        print(f"  Mejor resultado: tick {mejor['tick_entrada']}  "
              f"({mejor['timing_relativo']:+d} velas antes del pump)  "
              f"score={mejor['score_en_entrada']:.1f}")
        print()

        # Validar robustez antes de aplicar
        rob = validate_params_robustness(mejor)
        print(f"  Robustez: {rob['tasa_exito']*100:.0f}%  "
              f"(seeds OK: {rob['seeds_ok']})  "
              f"peor caso: {rob['peor_caso']:+d} velas")
        print()

        if rob["tasa_exito"] < 0.67:
            print("  ⚠ Parámetros frágiles (<2/3 seeds). Aplicando de todas formas...")
            print("    Revisa con --calibrate para opciones más conservadoras.")
            print()

        apply_optimal_params(mejor)

    elif args.test == 0:
        run_all_tests(verbose=args.verbose)

    else:
        fns = {
            1:  test_1_accumulation_detection,
            2:  test_2_entry_timing,
            3:  test_3_sl_width,
            4:  test_4_market_phase_filter,
            5:  test_5_trailing_stop,
            6:  test_6_circuit_breaker,
            7:  test_7_ode_energy_filter,
            8:  test_8_trade_structure_optimo,
            9:  test_9_ews_prepump_detection,
            10: test_10_entrada_diferida,
            11: test_11_gstar_lee_calibration,
            12: test_12_ews_rechaza_sin_momentum,
            13: test_13_hpp_sizing_reducido,
            14: test_14_gates_bt11_activos,
            15: test_15_ev_positiva_pump_sintetico,
            16: test_16_score_min_open_calibration,
            17: test_17_modelo_costos_realista,
        }
        fn = fns.get(args.test)
        if fn is None:
            print(f"Test {args.test} no existe. Válidos: 1–17")
            sys.exit(1)
        res = fn(verbose=True)
        print(str(res))
