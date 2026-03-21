"""
macro_filter.py — Filtro de contexto macro con IA
==================================================

Usa el modelo 1d entrenado para filtrar entradas
del bot basandose en el contexto macro del mercado.

LOGICA:
  Si el mercado en 1d dice SHORT con confianza > 62%
  -> No entrar LONG (el contexto macro es bajista)

  Si el mercado en 1d dice LONG con confianza > 62%
  -> No entrar SHORT (el contexto macro es alcista)

  Si confianza < 62% -> no intervenir (el bot decide)
  Si modelo no cargado -> no intervenir (fail-safe)
  Si df es None o muy corto -> no intervenir
"""

import os
import sys
import pickle
import logging
from pathlib import Path

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE.parent))

import warnings
import numpy  as np
import pandas as pd

log = logging.getLogger(__name__)

# ── Ruta del modelo ───────────────────────────────────────────
MODEL_PATH = (
    _HERE.parent
    / "training"
    / "data"
    / "models"
    / "candle_ai.pkl"
)

# ── Confianza minima para intervenir ─────────────────────────
MIN_CONFIDENCE = 0.62

# ── Labels (igual que ai_entry.py) ───────────────────────────
LABEL_NAMES = {0: "SHORT", 1: "NEUTRAL", 2: "LONG"}


class MacroFilter:
    """
    Filtro de contexto macro basado en el modelo 1d.

    Uso:
        mf = MacroFilter()
        mf.load()

        approved, reason = mf.check(
            df_1d         = df_diario,
            bot_direction = "LONG",
        )
    """

    def __init__(self):
        self.model   = None
        self.scaler  = None
        self.loaded  = False
        self.metrics = {}

    def load(self) -> bool:
        """
        Carga el modelo 1d desde disco.
        Retorna True si exitoso, False si falla (no bloquea).
        """
        if not MODEL_PATH.exists():
            log.warning(
                f"MacroFilter: modelo no encontrado en {MODEL_PATH}. "
                f"Filtro desactivado."
            )
            return False

        try:
            with open(MODEL_PATH, "rb") as f:
                data = pickle.load(f)

            if "1d" not in data.get("models", {}):
                log.warning("MacroFilter: modelo 1d no existe en el .pkl")
                return False

            self.model   = data["models"]["1d"]
            self.scaler  = data["scalers"]["1d"]
            self.metrics = data["metrics"].get("1d", {})
            self.loaded  = True

            prec_short = self.metrics.get("precision_short", 0)
            log.info(
                f"MacroFilter cargado "
                f"SHORT precision: {prec_short:.1%}"
            )
            return True

        except Exception as e:
            log.error(f"MacroFilter: error al cargar: {e}")
            return False

    def _extract_features(self, df: pd.DataFrame) -> np.ndarray:
        """
        Extrae features del DataFrame.
        Importa desde ai_entry para garantizar consistencia
        con las features usadas en el entrenamiento.
        """
        try:
            from training.ai_entry import extract_features
            return extract_features(df)
        except Exception as e:
            log.debug(f"MacroFilter _extract_features error: {e}")
            return np.zeros(26, dtype=np.float32)

    def predict_1d(self, df_1d: "pd.DataFrame | None") -> tuple:
        """
        Predice direccion macro con el modelo 1d.

        Returns: (direction: str, confidence: float)
          direction  : 'LONG' | 'SHORT' | 'NEUTRAL'
          confidence : 0.0 - 1.0
        """
        if not self.loaded or df_1d is None or len(df_1d) < 20:
            return "NEUTRAL", 0.0

        try:
            feats    = self._extract_features(df_1d)
            X_scaled = self.scaler.transform(feats.reshape(1, -1))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                proba = self.model.predict_proba(X_scaled)[0]
            pred     = int(np.argmax(proba))
            conf     = float(proba[pred])
            return LABEL_NAMES[pred], conf

        except Exception as e:
            log.debug(f"MacroFilter predict_1d error: {e}")
            return "NEUTRAL", 0.0

    def check(
        self,
        df_1d        : "pd.DataFrame | None",
        bot_direction: str,
    ) -> tuple:
        """
        Verifica si la entrada del bot es compatible
        con el contexto macro del mercado.

        Returns: (approved: bool, reason: str)

        CASOS:
          1. Modelo no cargado            -> True  (fail-safe)
          2. df None o muy corto          -> True  (sin datos)
          3. Confianza < MIN_CONFIDENCE   -> True  (no interviene)
          4. Macro NEUTRAL                -> True  (no interviene)
          5. Bot LONG + macro SHORT       -> False (MACRO_BLOCK)
          6. Bot SHORT + macro LONG       -> False (MACRO_BLOCK)
          7. Bot confirma macro           -> True  (MACRO_CONFIRM)
        """
        if not self.loaded:
            return True, "MACRO_FILTER: desactivado"

        macro_dir, conf = self.predict_1d(df_1d)

        if conf < MIN_CONFIDENCE:
            return True, f"MACRO_PASS: conf={conf:.0%} < {MIN_CONFIDENCE:.0%}"

        if macro_dir == "NEUTRAL":
            return True, f"MACRO_NEUTRAL: conf={conf:.0%}"

        if bot_direction == "LONG" and macro_dir == "SHORT":
            return (
                False,
                f"MACRO_BLOCK: contexto bajista SHORT:{conf:.0%} — LONG bloqueado",
            )

        if bot_direction == "SHORT" and macro_dir == "LONG":
            return (
                False,
                f"MACRO_BLOCK: contexto alcista LONG:{conf:.0%} — SHORT bloqueado",
            )

        return True, f"MACRO_CONFIRM: {macro_dir}:{conf:.0%}"


# ── Instancia global — cargada una sola vez al inicio ────────
_macro_filter = MacroFilter()


def load_macro_filter() -> MacroFilter:
    """Inicializa y retorna el filtro macro global."""
    _macro_filter.load()
    return _macro_filter


def get_macro_filter() -> MacroFilter:
    """Retorna el filtro macro global (sin recargar)."""
    return _macro_filter
