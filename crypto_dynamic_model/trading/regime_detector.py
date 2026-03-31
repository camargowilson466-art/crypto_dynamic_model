"""
regime_detector.py — Detector de Régimen de Mercado
=====================================================
Detecta el régimen global del mercado para escalar el tamaño de posición.

Prioridades:
  1. HMM gaussiano entrenado con datos históricos BTC/ETH 4h
     (modelo en training/data/models/hmm_regime_model.pkl)
  2. Reglas deterministas sobre ranking_snap (fallback sin modelo)

Regímenes:  BULL_TREND | BEAR_TREND | RANGING | VOLATILE | UNKNOWN

Singleton thread-safe con caché de 900 s.
Actualizado periódicamente desde live_mode.py (top20_rescan_thread).
"""

import os
import pickle
import threading
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

# ─── Constantes ───────────────────────────────────────────────────────────────
CACHE_TTL       = 900      # segundos entre re-detecciones
HMM_WINDOW      = 60       # candles recientes para inferencia HMM
HMM_WARM_MIN    = 30       # mínimo de candles para intentar HMM
MODEL_PATH      = os.path.join(
    os.path.dirname(__file__), "..", "training", "data", "models",
    "hmm_regime_model.pkl"
)

# Umbrales para detección por reglas
RULE_BULL_PCT_POS_MOM = 0.60    # ≥60 % monedas con momDir positivo → BULL
RULE_BEAR_PCT_POS_MOM = 0.35    # ≤35 % positivo → BEAR
RULE_VOL_HIGH_ATR_PCT = 0.045   # ATR/price > 4.5 % en mediana → VOLATILE
RULE_VOL_LOW_ATR_PCT  = 0.010   # ATR/price < 1.0 % → RANGING

POSITIVE_MOM_DIRS = {"ACELERANDO", "SUBIENDO"}

# Régimen → nombre legible (para logs)
REGIME_LABELS: Dict[str, str] = {
    "BULL_TREND": "Bull Trend",
    "BEAR_TREND": "Bear Trend",
    "RANGING":    "Ranging",
    "VOLATILE":   "Volatile",
    "UNKNOWN":    "Unknown",
}

ALL_REGIMES = list(REGIME_LABELS.keys())


# ─── Modelo HMM cargado una vez ───────────────────────────────────────────────
class _HMMModel:
    """Wrapper del modelo HMM serializado."""

    def __init__(self):
        self._model = None
        self._state_labels: List[str] = []
        self._lock = threading.Lock()
        self._loaded = False
        self._load()

    def _load(self) -> None:
        path = os.path.abspath(MODEL_PATH)
        if not os.path.exists(path):
            return
        try:
            with open(path, "rb") as f:
                pkg = pickle.load(f)
            self._model        = pkg["model"]
            self._state_labels = pkg["state_labels"]   # ['BULL_TREND', 'RANGING', …]
            self._loaded = True
        except Exception:
            self._loaded = False

    @property
    def available(self) -> bool:
        return self._loaded and self._model is not None

    def predict_regime(self, btc_ohlcv: List[dict]) -> Optional[str]:
        """
        Recibe lista de dicts con keys: open, high, low, close, volume.
        Retorna nombre de régimen o None si falla.
        """
        if not self.available:
            return None
        try:
            closes  = np.array([c["close"]  for c in btc_ohlcv], dtype=float)
            volumes = np.array([c["volume"] for c in btc_ohlcv], dtype=float)

            if len(closes) < HMM_WARM_MIN:
                return None

            # Usar los últimos HMM_WINDOW candles
            closes  = closes[-HMM_WINDOW:]
            volumes = volumes[-HMM_WINDOW:]

            # Features: [log_return, volatility_5, volume_ratio]
            log_returns = np.diff(np.log(closes + 1e-12))
            vol5 = np.array([
                log_returns[max(0, i-4):i+1].std()
                for i in range(len(log_returns))
            ])
            avg_vol = volumes[:-1].mean() if volumes[:-1].mean() > 0 else 1.0
            vol_ratio = volumes[1:] / avg_vol

            n = min(len(log_returns), len(vol5), len(vol_ratio))
            X = np.column_stack([
                log_returns[:n],
                vol5[:n],
                vol_ratio[:n],
            ])

            if len(X) < 5:
                return None

            with self._lock:
                states = self._model.predict(X)

            last_state = int(states[-1])
            if last_state < len(self._state_labels):
                return self._state_labels[last_state]
            return None
        except Exception:
            return None


_hmm_model: Optional[_HMMModel] = None
_model_lock = threading.Lock()


def _get_hmm() -> _HMMModel:
    global _hmm_model
    if _hmm_model is None:
        with _model_lock:
            if _hmm_model is None:
                _hmm_model = _HMMModel()
    return _hmm_model


# ─── Reglas deterministas ─────────────────────────────────────────────────────
def _detect_by_rules(ranking_snap: Sequence[dict]) -> str:
    """
    Fallback: infiere régimen a partir de las métricas del ranking actual.
    ranking_snap = lista de dicts con al menos: mom_dir, atr_pct (opcional)
    """
    if not ranking_snap:
        return "UNKNOWN"

    n_total    = len(ranking_snap)
    n_positive = sum(
        1 for r in ranking_snap
        if str(r.get("mom_dir", "")).upper() in POSITIVE_MOM_DIRS
    )
    pct_positive = n_positive / n_total if n_total else 0.0

    # ATR % mediano (si disponible)
    atr_pcts = [
        float(r["atr_pct"])
        for r in ranking_snap
        if r.get("atr_pct") is not None
    ]
    median_atr = float(np.median(atr_pcts)) if atr_pcts else 0.0

    # Orden de detección: volatilidad > tendencia > rango
    if median_atr > RULE_VOL_HIGH_ATR_PCT:
        return "VOLATILE"
    if pct_positive >= RULE_BULL_PCT_POS_MOM:
        return "BULL_TREND"
    if pct_positive <= RULE_BEAR_PCT_POS_MOM:
        return "BEAR_TREND"
    if median_atr > 0 and median_atr < RULE_VOL_LOW_ATR_PCT:
        return "RANGING"
    return "RANGING"


# ─── Detector singleton ───────────────────────────────────────────────────────
class RegimeDetector:
    """Singleton con caché TTL.  Usa RegimeDetector.get_instance()."""

    _instance: Optional["RegimeDetector"] = None
    _class_lock = threading.Lock()

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cached_regime: str = "UNKNOWN"
        self._cache_ts: float    = 0.0
        self._last_btc_ohlcv: List[dict] = []

    @classmethod
    def get_instance(cls) -> "RegimeDetector":
        if cls._instance is None:
            with cls._class_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    # ── API pública ───────────────────────────────────────────────────────────
    def detect(
        self,
        btc_ohlcv    : Optional[List[dict]] = None,
        ranking_snap : Optional[Sequence[dict]] = None,
        force_refresh: bool = False,
    ) -> str:
        """
        Retorna el régimen actual del mercado.
        Usa caché; si ha expirado (TTL) vuelve a inferir.

        btc_ohlcv    — lista de candles dict {open,high,low,close,volume}
        ranking_snap — lista de rows del scanner con mom_dir, atr_pct
        """
        with self._lock:
            if not force_refresh and (time.time() - self._cache_ts) < CACHE_TTL:
                return self._cached_regime

            # Guardar BTC OHLCV para reusar si no se provee
            if btc_ohlcv:
                self._last_btc_ohlcv = btc_ohlcv

            regime = self._infer(self._last_btc_ohlcv or [], ranking_snap or [])
            self._cached_regime = regime
            self._cache_ts      = time.time()
            return regime

    def get_cached(self) -> str:
        """Retorna el valor cacheado sin recalcular."""
        with self._lock:
            return self._cached_regime

    def model_available(self) -> bool:
        return _get_hmm().available

    # ── Inferencia interna ────────────────────────────────────────────────────
    def _infer(
        self,
        btc_ohlcv   : List[dict],
        ranking_snap: Sequence[dict],
    ) -> str:
        # Prioridad 1: HMM
        if btc_ohlcv:
            hmm_regime = _get_hmm().predict_regime(btc_ohlcv)
            if hmm_regime and hmm_regime in ALL_REGIMES:
                return hmm_regime

        # Prioridad 2: reglas
        if ranking_snap:
            return _detect_by_rules(ranking_snap)

        return "UNKNOWN"


# ─── Shortcuts (módulo-nivel) ─────────────────────────────────────────────────
def detect_regime(
    btc_ohlcv    : Optional[List[dict]]    = None,
    ranking_snap : Optional[Sequence[dict]] = None,
    force_refresh: bool                    = False,
) -> str:
    """Atajo para RegimeDetector.get_instance().detect(...)."""
    return RegimeDetector.get_instance().detect(
        btc_ohlcv=btc_ohlcv,
        ranking_snap=ranking_snap,
        force_refresh=force_refresh,
    )


def get_cached_regime() -> str:
    """Retorna el régimen en caché sin recalcular."""
    return RegimeDetector.get_instance().get_cached()
