"""
kelly_optimizer.py — Kelly Criterion Dinámico + Optimal f (Ralph Vince)
=======================================================================
Calcula la fracción de capital óptima para cada trade combinando:

  1. Bayesian Kelly: Beta-Binomial con prior Beta(3,3) sobre el historial
     de trades por signal_type.
     f_kelly = (b × p_post - q_post) / b
     b = avg_win_pct / avg_loss_pct   (ratio media ganancia / media pérdida)

  2. Optimal f (Vince): maximiza la media geométrica del capital
     f_vince = argmax_f  Σ log(1 + f × R_i)
     R_i = pnl_pct_i / max_loss_pct   (HPR normalizado)

  3. Combinación: sqrt(f_kelly × f_vince) × 0.25  (Quarter-Kelly safety)
     × regime_multiplier[regime][direction]

Límites:  MIN_F = 0.5 %,  MAX_F = 5 %,  DEFAULT_F = 2 %

Singleton thread-safe.  Persiste historial en data/kelly_history.json.
"""

import json
import math
import os
import threading
import time
from typing import Dict, List, Optional, Tuple

# ─── Constantes ──────────────────────────────────────────────────────────────
KELLY_PRIOR_ALPHA = 3          # Beta(3,3) — prior simétrico, regresión a media
KELLY_PRIOR_BETA  = 3
MIN_TRADES_FOR_KELLY = 10      # mínimo de trades para activar Kelly
MIN_F  = 0.005                 # 0.5 % mínimo
MAX_F  = 0.05                  # 5 %  máximo (nunca superar)
DEFAULT_F = 0.02               # 2 %  cuando datos insuficientes
HISTORY_PATH = os.path.join(
    os.path.dirname(__file__), "..", "data", "kelly_history.json"
)

# Multiplicadores por régimen de mercado × dirección del trade
REGIME_MULTIPLIERS: Dict[str, Dict[str, float]] = {
    "BULL_TREND":  {"LONG": 1.20, "SHORT": 0.70},
    "BEAR_TREND":  {"LONG": 0.70, "SHORT": 1.10},
    "RANGING":     {"LONG": 0.90, "SHORT": 0.90},
    "VOLATILE":    {"LONG": 0.55, "SHORT": 0.55},
    "UNKNOWN":     {"LONG": 0.85, "SHORT": 0.85},
}

# Boost adicional por Jens score (escala 0-100)
# Aumenta ≤ 15 % cuando score es muy alto
def _jens_boost(jens_score: float) -> float:
    if jens_score >= 80:
        return 1.15
    if jens_score >= 65:
        return 1.08
    if jens_score >= 50:
        return 1.02
    return 1.0


# ─── Tipos auxiliares ─────────────────────────────────────────────────────────
class _SignalStats:
    """Estadísticas de un signal_type concreto."""
    __slots__ = ("trades",)

    def __init__(self, trades: Optional[List[dict]] = None):
        self.trades: List[dict] = trades or []   # [{pnl_pct, risk_pct, ts}, …]

    def record(self, pnl_pct: float, risk_pct: float) -> None:
        self.trades.append({
            "pnl_pct":  round(pnl_pct,  6),
            "risk_pct": round(risk_pct, 6),
            "ts":       int(time.time()),
        })
        # Mantener solo los últimos 200 trades por tipo (ventana deslizante)
        if len(self.trades) > 200:
            self.trades = self.trades[-200:]

    # ── métricas ──────────────────────────────────────────────────────────────
    @property
    def n_total(self) -> int:
        return len(self.trades)

    @property
    def n_wins(self) -> int:
        return sum(1 for t in self.trades if t["pnl_pct"] > 0)

    @property
    def n_losses(self) -> int:
        return self.n_total - self.n_wins

    @property
    def avg_win_pct(self) -> float:
        wins = [t["pnl_pct"] for t in self.trades if t["pnl_pct"] > 0]
        return sum(wins) / len(wins) if wins else 0.0

    @property
    def avg_loss_pct(self) -> float:
        losses = [abs(t["pnl_pct"]) for t in self.trades if t["pnl_pct"] <= 0]
        return sum(losses) / len(losses) if losses else 0.0

    def to_dict(self) -> dict:
        return {"trades": self.trades}

    @classmethod
    def from_dict(cls, d: dict) -> "_SignalStats":
        return cls(trades=d.get("trades", []))


# ─── Kelly Optimizer ─────────────────────────────────────────────────────────
class KellyOptimizer:
    """Singleton.  Usa KellyOptimizer.get_instance()."""

    _instance: Optional["KellyOptimizer"] = None
    _class_lock = threading.Lock()

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._stats: Dict[str, _SignalStats] = {}   # signal_type → stats
        self._dirty = False
        self._load_history()

    # ── Singleton ─────────────────────────────────────────────────────────────
    @classmethod
    def get_instance(cls) -> "KellyOptimizer":
        if cls._instance is None:
            with cls._class_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    # ── API pública ───────────────────────────────────────────────────────────
    def record_trade(
        self,
        signal_type: str,
        pnl_pct    : float,
        risk_pct   : float = DEFAULT_F,
    ) -> None:
        """Registra un trade cerrado para que mejore las estimaciones futuras."""
        with self._lock:
            if signal_type not in self._stats:
                self._stats[signal_type] = _SignalStats()
            self._stats[signal_type].record(pnl_pct, risk_pct)
            self._dirty = True
        self._maybe_save()

    def get_kelly_fraction(
        self,
        signal_type: str       = "DEFAULT",
        direction  : str       = "LONG",
        regime     : str       = "UNKNOWN",
        jens_score : float     = 50.0,
    ) -> float:
        """
        Retorna la fracción de capital a arriesgar (0.005 … 0.05).

        Fuente primaria: calibration.json (Binance histórico — nunca corruptible).
        Fallback: historial interno kelly_history.json si Binance no disponible.
        """
        # Fuente primaria: calibration.json (Binance)
        try:
            import json as _json
            import os as _os
            _calib_path = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "calibration.json")
            if _os.path.exists(_calib_path):
                with open(_calib_path, encoding="utf-8") as _f:
                    _c = _json.load(_f)
                _kf = _c.get("kelly_fraction")
                if isinstance(_kf, (int, float)) and _kf > 0:
                    # Aplicar ajuste por régimen y jens_score (misma lógica que _combine)
                    reg_mult = REGIME_MULTIPLIERS.get(regime, REGIME_MULTIPLIERS["UNKNOWN"])
                    dir_mult = reg_mult.get(direction, 0.85)
                    adjusted = float(_kf) * dir_mult * _jens_boost(jens_score)
                    return float(max(MIN_F, min(MAX_F, adjusted)))
        except Exception:
            pass

        # Fallback: historial interno (kelly_history.json)
        with self._lock:
            stats = self._stats.get(signal_type)
            if stats is None or stats.n_total < MIN_TRADES_FOR_KELLY:
                reg_mult = REGIME_MULTIPLIERS.get(regime, REGIME_MULTIPLIERS["UNKNOWN"])
                dir_mult = reg_mult.get(direction, 0.85)
                raw = DEFAULT_F * dir_mult * _jens_boost(jens_score)
                return float(max(MIN_F, min(MAX_F, raw)))

            f_kelly = self._bayesian_kelly(stats)
            f_vince = self._optimal_f(stats)
            combined = self._combine(f_kelly, f_vince, regime, direction, jens_score)
            return combined

    # ── Cálculos internos ─────────────────────────────────────────────────────
    def _bayesian_kelly(self, stats: _SignalStats) -> float:
        """
        Kelly con probabilidad de éxito estimada por posterior Bayesiana.

        Prior: Beta(α₀=3, β₀=3)  → regresión suave hacia 50 % win rate
        Posterior: Beta(α₀ + wins, β₀ + losses)
        p* = (α₀ + wins) / (α₀ + β₀ + n)
        f* = (b × p* − q*) / b   con b = avg_win / avg_loss
        """
        alpha_post = KELLY_PRIOR_ALPHA + stats.n_wins
        beta_post  = KELLY_PRIOR_BETA  + stats.n_losses
        n          = alpha_post + beta_post

        p_star = alpha_post / n
        q_star = 1.0 - p_star

        avg_win  = stats.avg_win_pct
        avg_loss = stats.avg_loss_pct

        if avg_loss < 1e-9:
            return DEFAULT_F
        b = avg_win / avg_loss

        f_kelly = (b * p_star - q_star) / b

        # Kelly negativo → estrategia sin edge → 0 (no operar sería lo óptimo,
        # pero usaremos MIN_F para seguir acumulando datos)
        return max(0.0, f_kelly)

    def _optimal_f(self, stats: _SignalStats) -> float:
        """
        Optimal f de Ralph Vince.
        Maximiza: TWR(f) = Π (1 + f × R_i)
        donde R_i = pnl_pct_i / max_loss   (HPR normalizado)

        Equivalente a maximizar: Σ log(1 + f × R_i)
        Resuelto con búsqueda de sección dorada en [0, 1].
        """
        trades = stats.trades
        if not trades:
            return DEFAULT_F

        pnl_series = [t["pnl_pct"] for t in trades]
        max_loss = max(abs(p) for p in pnl_series if p < 0) if any(p < 0 for p in pnl_series) else None

        if max_loss is None or max_loss < 1e-9:
            # Sin pérdidas — usar Kelly directamente
            return DEFAULT_F

        # HPR normalizado: R_i = pnl / max_loss
        R = [p / max_loss for p in pnl_series]

        def neg_log_twr(f: float) -> float:
            total = 0.0
            for r in R:
                val = 1.0 + f * r
                if val <= 0:
                    return 1e18   # penalización: f demasiado alto, quiebra
                total += math.log(val)
            return -total   # negativo para minimizar

        # Búsqueda de sección dorada en [0, 1]
        f_opt = _golden_section_search(neg_log_twr, 0.0, 1.0, tol=1e-6)
        return max(0.0, f_opt)

    def _combine(
        self,
        f_kelly: float,
        f_vince: float,
        regime : str,
        direction: str,
        jens_score: float,
    ) -> float:
        """
        Combina ambas estimaciones con media geométrica, aplica Quarter-Kelly
        y multiplica por factores de régimen y calidad de señal.

        f_base    = sqrt(f_kelly × f_vince)   si ambos > 0
        f_quarter = f_base × 0.25             (fracción de seguridad)
        f_final   = f_quarter × regime_mult × jens_boost
        """
        if f_kelly <= 0 and f_vince <= 0:
            f_base = DEFAULT_F
        elif f_kelly <= 0:
            f_base = f_vince
        elif f_vince <= 0:
            f_base = f_kelly
        else:
            f_base = math.sqrt(f_kelly * f_vince)

        f_quarter = f_base * 0.25   # Quarter-Kelly safety fraction

        reg_mult  = REGIME_MULTIPLIERS.get(regime, REGIME_MULTIPLIERS["UNKNOWN"])
        dir_mult  = reg_mult.get(direction, 0.85)
        boost     = _jens_boost(jens_score)

        f_final = f_quarter * dir_mult * boost
        return float(max(MIN_F, min(MAX_F, f_final)))

    # ── Persistencia ──────────────────────────────────────────────────────────
    def _load_history(self) -> None:
        path = os.path.abspath(HISTORY_PATH)
        if not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for sig, d in data.items():
                self._stats[sig] = _SignalStats.from_dict(d)
        except Exception:
            pass   # historial corrupto — empezar desde cero

    def _maybe_save(self) -> None:
        with self._lock:
            if not self._dirty:
                return
            self._dirty = False
            snapshot = {sig: st.to_dict() for sig, st in self._stats.items()}

        path = os.path.abspath(HISTORY_PATH)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(snapshot, f, separators=(",", ":"))
            os.replace(tmp, path)
        except Exception:
            pass

    # ── Debug ─────────────────────────────────────────────────────────────────
    def summary(self) -> dict:
        with self._lock:
            out = {}
            for sig, st in self._stats.items():
                out[sig] = {
                    "n": st.n_total,
                    "wins": st.n_wins,
                    "wr": round(st.n_wins / st.n_total, 3) if st.n_total else 0,
                    "avg_win":  round(st.avg_win_pct,  4),
                    "avg_loss": round(st.avg_loss_pct, 4),
                    "kelly_f":  round(self._bayesian_kelly(st), 5),
                    "opt_f":    round(self._optimal_f(st), 5),
                }
            return out


# ─── Helpers ─────────────────────────────────────────────────────────────────
def _golden_section_search(
    f,
    lo: float,
    hi: float,
    tol: float = 1e-6,
    max_iter: int = 200,
) -> float:
    """Minimiza f en [lo, hi] mediante búsqueda de sección dorada."""
    phi = (math.sqrt(5) - 1) / 2   # ≈ 0.618
    c = lo + (1 - phi) * (hi - lo)
    d = lo + phi * (hi - lo)
    fc = f(c)
    fd = f(d)

    for _ in range(max_iter):
        if abs(hi - lo) < tol:
            break
        if fc < fd:
            hi = d
            d, fd = c, fc
            c = lo + (1 - phi) * (hi - lo)
            fc = f(c)
        else:
            lo = c
            c, fc = d, fd
            d = lo + phi * (hi - lo)
            fd = f(d)

    return (lo + hi) / 2.0


# ─── Shortcuts (módulo-nivel) ─────────────────────────────────────────────────
def get_kelly_fraction(
    signal_type: str   = "DEFAULT",
    direction  : str   = "LONG",
    regime     : str   = "UNKNOWN",
    jens_score : float = 50.0,
) -> float:
    """Atajo para get_instance().get_kelly_fraction(...)."""
    return KellyOptimizer.get_instance().get_kelly_fraction(
        signal_type=signal_type,
        direction=direction,
        regime=regime,
        jens_score=jens_score,
    )


def record_trade(
    signal_type: str,
    pnl_pct    : float,
    risk_pct   : float = DEFAULT_F,
) -> None:
    """Atajo para get_instance().record_trade(...)."""
    KellyOptimizer.get_instance().record_trade(
        signal_type=signal_type,
        pnl_pct=pnl_pct,
        risk_pct=risk_pct,
    )
