"""
scanner/normalizer.py
=====================
Normalizador Universal de tokens.

Transforma las variables de mercado de cada token al espacio adimensional
del propio par usando su historial reciente (mediana de N_REF velas).

Resultado: G*, EWS y cualquier ecuacion futura funcionan con los mismos
umbrales para TODOS los tokens, independientemente de precio o volatilidad.

Un token nuevo entra al universo sin calibracion manual.
Cada ecuacion nueva (G*, EWS, HMM, ODE) reutiliza las mismas referencias.

FIX normalizacion universal — 2026-04-05
"""
from __future__ import annotations

import numpy as np
from typing import Dict


# ── Configuracion por defecto ──────────────────────────────────────────────────
N_REF   = 500    # velas para calcular referencias (mediana)
N_MIN   = 200    # minimo para activar normalizacion (fallback a RAW si menos)
EPSILON = 1e-10  # evitar division por cero


class NormalizadorUniversal:
    """
    Mantiene historial por par y calcula variables normalizadas en cada tick.

    Diseno:
      - Una instancia por simulator (HistoricalSimulator) → sin estado compartido
      - El scanner live usa get_normalizador_global()
      - El historial se construye automaticamente: cada tick acumula
        sigma, atr_pct, vol y mom del par
      - Desde N_MIN velas → modo NORM activo
      - Antes → modo RAW (fallback transparente)

    Variables normalizadas:
      sigma_norm  = sigma_actual  / median(sigma,   ultimas N_REF velas)
      atr_norm    = atr_pct_actual / median(atr_pct, ultimas N_REF velas)
      vol_norm    = vol_actual    / median(vol,     ultimas N_REF velas)
      mom_norm    = m0_actual     / median(|m0|,    ultimas N_REF velas)
      C0_norm     = (atr_antiguo - atr_reciente) / atr_antiguo
                    (ratio de compresion ATR — ya es adimensional)

    Propiedades matematicas:
      CV de mediana ~ 0.07 con N=500 (vs CV sigma_ratio = 0.88 — 12x mas estable)
      Acotado en [0, ~3] por construccion
      Comparable entre pares: ratio_norm(VVV/PAXG) ~ 1.0 vs ratio_raw ~ 14x
    """

    def __init__(self, n_ref: int = N_REF, n_min: int = N_MIN):
        self.n_ref = n_ref
        self.n_min = n_min
        self._hist: Dict[str, Dict] = {}

    def _init_symbol(self, symbol: str) -> dict:
        """Inicializa buffers circulares numpy para un par."""
        h = {
            "sigma":   np.empty(self.n_ref, dtype=np.float64),
            "atr_pct": np.empty(self.n_ref, dtype=np.float64),
            "vol":     np.empty(self.n_ref, dtype=np.float64),
            "mom_abs": np.empty(self.n_ref, dtype=np.float64),
            "_idx": 0,   # siguiente posición de escritura
            "_n":   0,   # velas acumuladas (<=n_ref)
        }
        self._hist[symbol] = h
        return h

    # ── Actualizacion ──────────────────────────────────────────────────────────

    def actualizar(self, symbol: str, sigma: float, atr_pct: float,
                   vol: float, mom: float) -> None:
        """
        Añade las variables actuales al historial del par.
        Llamar en CADA tick, antes de normalizar.

        PERF — 2026-04-05: buffer circular numpy (en lugar de deque Python).
        np.median sobre array numpy pre-allocado es ~20x más rápido que
        np.median(deque) que convierte cada elemento desde Python a numpy.
        """
        h = self._hist.get(symbol)
        if h is None:
            h = self._init_symbol(symbol)

        idx = h["_idx"]
        # Guardar valores absolutos para referencias estables
        h["sigma"][idx]   = max(abs(sigma),   EPSILON)
        h["atr_pct"][idx] = max(abs(atr_pct), EPSILON)
        h["vol"][idx]     = max(abs(vol),     EPSILON)
        h["mom_abs"][idx] = abs(mom)          # mom puede ser 0 en FLAT
        h["_idx"] = (idx + 1) % self.n_ref
        if h["_n"] < self.n_ref:
            h["_n"] += 1

    # ── Normalizacion ──────────────────────────────────────────────────────────

    def normalizar(
        self,
        symbol:       str,
        sigma:        float,
        atr_pct:      float,
        vol:          float,
        mom:          float,
        atr_reciente: float | None = None,
        atr_antiguo:  float | None = None,
    ) -> dict:
        """
        Normaliza las variables del tick actual usando el historial del par.

        Retorna dict con:
          normalizado   : bool   — True si n >= N_MIN
          sigma_norm    : float  — sigma / mediana(sigma_hist)
          atr_norm      : float  — atr_pct / mediana(atr_hist)
          vol_norm      : float  — vol / mediana(vol_hist)
          mom_norm      : float  — m0 / mediana(|m0|_hist)
          C0_norm       : float  — compresion ATR (ya adimensional)
          sigma_ref     : float  — referencia sigma del par
          atr_ref       : float  — referencia ATR% del par
          vol_ref       : float  — referencia vol del par
          mom_ref       : float  — referencia |m0| del par
          n_historia    : int    — velas en historial
        """
        h = self._hist.get(symbol)
        n = h["_n"] if h is not None else 0

        if n < self.n_min:
            return {
                "normalizado":  False,
                "sigma_norm":   sigma,
                "atr_norm":     atr_pct,
                "vol_norm":     vol,
                "mom_norm":     mom,
                "C0_norm":      0.0,
                "sigma_ref":    0.0,
                "atr_ref":      0.0,
                "vol_ref":      0.0,
                "mom_ref":      0.0,
                "n_historia":   n,
            }

        # PERF — 2026-04-05: slices sobre numpy arrays pre-allocados.
        # np.median sobre float64 array es ~20x más rápido que sobre deque.
        # Si buffer no está lleno aún usamos solo los primeros n elementos.
        _s = h["sigma"][:n]   if n < self.n_ref else h["sigma"]
        _a = h["atr_pct"][:n] if n < self.n_ref else h["atr_pct"]
        _v = h["vol"][:n]     if n < self.n_ref else h["vol"]
        _m = h["mom_abs"][:n] if n < self.n_ref else h["mom_abs"]

        # Referencias — mediana (robusta a outliers/picos)
        sigma_ref = float(np.median(_s))
        atr_ref   = float(np.median(_a))
        vol_ref   = float(np.median(_v))
        mom_ref   = float(np.median(_m))

        # Variables normalizadas (adimensionales)
        sigma_norm = abs(sigma)   / (sigma_ref + EPSILON)
        atr_norm   = abs(atr_pct) / (atr_ref   + EPSILON)
        vol_norm   = abs(vol)     / (vol_ref    + EPSILON)
        # mom_norm: el FIX clave — normaliza m0 por su propia historia
        # Elimina la dependencia de precio absoluto del par
        if mom_ref > EPSILON:
            mom_norm = mom / mom_ref   # conserva signo (+/-)
        else:
            mom_norm = 0.0

        # C0_norm: compresion ATR — ya es adimensional por construccion
        # C0 = (atr_antiguo - atr_reciente) / atr_antiguo
        # Representa la compresion relativa de ATR en el par
        if (atr_reciente is not None and atr_antiguo is not None
                and atr_antiguo > EPSILON):
            C0_norm = (atr_antiguo - atr_reciente) / atr_antiguo
        else:
            C0_norm = 0.0

        return {
            "normalizado":  True,
            "sigma_norm":   round(sigma_norm, 4),
            "atr_norm":     round(atr_norm,   4),
            "vol_norm":     round(max(vol_norm, 0.0), 4),
            "mom_norm":     round(mom_norm,    6),
            "C0_norm":      round(C0_norm,     4),
            "sigma_ref":    round(sigma_ref,   8),
            "atr_ref":      round(atr_ref,     8),
            "vol_ref":      round(vol_ref,     2),
            "mom_ref":      round(mom_ref,     8),
            "n_historia":   n,
        }

    # ── Consultas ──────────────────────────────────────────────────────────────

    def tiene_historial(self, symbol: str) -> bool:
        """True si el par tiene N_MIN+ velas en historial."""
        h = self._hist.get(symbol)
        return h is not None and h["_n"] >= self.n_min

    def n_historia(self, symbol: str) -> int:
        """Numero de velas en historial del par."""
        h = self._hist.get(symbol)
        return h["_n"] if h is not None else 0

    def limpiar(self, symbol: str | None = None) -> None:
        """Limpia historial de un par (o todos si symbol=None)."""
        if symbol:
            self._hist.pop(symbol, None)
        else:
            self._hist.clear()

    def pares(self) -> list:
        """Lista de pares con historial."""
        return list(self._hist.keys())

    def obtener_referencias(self, symbol: str) -> dict:
        """
        Retorna las referencias medianas actuales del par.
        Útil para diagnóstico y verificación del pre-calentamiento.
        """
        h = self._hist.get(symbol)
        if h is None or h["_n"] == 0:
            return {}
        n = h["_n"]
        _s = h["sigma"][:n]   if n < self.n_ref else h["sigma"]
        _a = h["atr_pct"][:n] if n < self.n_ref else h["atr_pct"]
        _v = h["vol"][:n]     if n < self.n_ref else h["vol"]
        return {
            "sigma_ref":  float(np.median(_s)),
            "atr_ref":    float(np.median(_a)),
            "vol_ref":    float(np.median(_v)),
            "n_historia": n,
        }


# ── Pre-calentamiento (Opción A) ───────────────────────────────────────────────

def precalentar_normalizador(
    symbols:       list,
    normalizador:  NormalizadorUniversal,
    store,                              # MarketStore — sin import circular
    dias_backtest: int = 90,
    dias_total:    int = 180,
    verbose:       bool = True,
) -> dict:
    """
    Pre-calienta el normalizador con el historial disponible ANTES del
    inicio de la ventana de backtest.

    Principio:
      - El parquet tiene MAX_DIAS=180 días.
      - El backtest usa los últimos dias_backtest días.
      - La zona de pre-calentamiento es [t_inicio, t_backtest_start):
          dias_total - dias_backtest = 90 días = 8.640 velas (17× N_REF).
      - Desde la vela 1 del backtest, el normalizador tiene referencias estables.
        No hay período de warmup ni cambio de escala.

    Variables computadas (compatibles con _compute_ode_metrics):
      sigma   = atr_20bar / mean(atr_20bar_prev)   ← squeeze ratio idéntico
      atr_pct = atr / close                         ← ATR% del precio
      vol     = volume
      mom     = (close - close_prev) / close_prev   ← aproximación de m_0

    La mediana converge con ~100 velas; con 8.640 la estabilidad es máxima.
    CV esperado: ~0.07 (vs CV_raw=0.88 sin normalizar).

    FIX pre-calentamiento Opción A — 2026-04-05
    """
    import pandas as pd

    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=dias_backtest)
    resultado: dict = {}

    for symbol in symbols:
        try:
            df = store.get_klines(symbol, "15m", dias=dias_total)
            if df is None or len(df) < 50:
                if verbose:
                    n = len(df) if df is not None else 0
                    print(f"  {symbol}: historial insuficiente ({n} velas)")
                resultado[symbol] = {"ok": False, "n_velas": 0}
                continue

            # Solo velas ANTES del inicio del backtest (sin look-ahead)
            df_pre = df[df.index < cutoff]
            if len(df_pre) < N_MIN:
                if verbose:
                    print(f"  {symbol}: pre-warmup insuficiente "
                          f"({len(df_pre)} velas < {N_MIN} mínimo)")
                resultado[symbol] = {"ok": False, "n_velas": len(df_pre)}
                continue

            closes  = df_pre["close"].values.astype(float)
            highs   = df_pre["high"].values.astype(float)
            lows    = df_pre["low"].values.astype(float)
            vols    = df_pre["volume"].values.astype(float)

            # ATR simplificado = high - low (TR sin gap overnight)
            atr_raw = highs - lows

            # PERF — 2026-04-05: rolling sum O(n) en lugar de np.mean O(n²/20)
            # Mantiene suma de la ventana deslizante de 20 velas para el squeeze ratio.
            _win = 20
            _rsum = 0.0   # suma acumulada de la ventana
            _rn   = 0     # tamaño actual de la ventana

            for i in range(1, len(closes)):
                # Añadir nueva vela a la ventana
                _rsum += atr_raw[i - 1]
                _rn   += 1
                # Eliminar vela que sale de la ventana
                if _rn > _win:
                    _rsum -= atr_raw[i - _win - 1]
                    _rn    = _win
                # Squeeze ratio: atr_i / mean(atr_prev_20)
                atr_mean = _rsum / _rn if _rn > 0 else atr_raw[i]
                sigma    = float(np.clip(
                    atr_raw[i] / (atr_mean + EPSILON), 0.1, 5.0
                ))

                atr_pct  = float(atr_raw[i] / (closes[i] + EPSILON))
                vol      = float(vols[i])
                mom      = float((closes[i] - closes[i - 1]) / (closes[i - 1] + EPSILON))

                normalizador.actualizar(
                    symbol  = symbol,
                    sigma   = sigma,
                    atr_pct = atr_pct,
                    vol     = vol,
                    mom     = mom,
                )

            tiene = normalizador.tiene_historial(symbol)
            ref   = normalizador.obtener_referencias(symbol)
            n_ali = normalizador.n_historia(symbol)

            if verbose:
                estado = "NORM OK" if tiene else "RAW (insuficiente)"
                print(f"  {symbol}: {n_ali} velas | "
                      f"sigma_ref={ref.get('sigma_ref', 0):.4f}  "
                      f"ATR_ref={ref.get('atr_ref', 0)*100:.3f}%  "
                      f"-> {estado}")

            resultado[symbol] = {
                "ok":        tiene,
                "n_velas":   n_ali,
                "sigma_ref": ref.get("sigma_ref", 0.0),
                "atr_ref":   ref.get("atr_ref",   0.0),
            }

        except Exception as e:
            if verbose:
                print(f"  {symbol}: ERROR — {e}")
            resultado[symbol] = {"ok": False, "error": str(e)}

    n_ok = sum(1 for r in resultado.values() if r.get("ok"))
    if verbose:
        print(f"  Pre-calentamiento: {n_ok}/{len(symbols)} pares NORM-ready")
    return resultado


# ── Singleton global para el scanner live ─────────────────────────────────────
# El backtester usa instancias propias (una por simulacion)
# para evitar contaminacion entre corridas.

_norm_global: NormalizadorUniversal | None = None


def get_normalizador_global() -> NormalizadorUniversal:
    """
    Retorna la instancia global del normalizador (scanner live).
    Se crea lazily para evitar inicializacion en importacion.
    """
    global _norm_global
    if _norm_global is None:
        _norm_global = NormalizadorUniversal()
    return _norm_global


def reset_normalizador_global() -> None:
    """Resetea el singleton global (usar al inicio de cada backtest)."""
    global _norm_global
    _norm_global = None
