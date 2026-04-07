"""
tests/synthetic_commodity.py
=============================
Generador de OHLCV sintético para commodities.

Simula el sistema Heston normalizado:
  dx_norm = mu*x_norm*dt + sqrt(v_norm)*dW1
  dv_norm = kappa*(1-v_norm)*dt + xi*sqrt(v_norm)*dW2

Las 4 fases reflejan el comportamiento real de PAXG/XAG
observado en el análisis forense (2026-04-05).

UNIVERSO NORMALIZADO: todas las variables son adimensionales.
La conversión a precio ocurre SOLO al final.

DISEÑO CLAVE — choque RELATIVO al drift acumulado:
  x_norm[t_shock] = x_shock_base + sign*sqrt(v_shock)*0.5
  → garantiza que ret_shock tiene el signo correcto (LONG/SHORT)
  → evita que el random-walk de equilibrio contamine la señal

FIX token sintético commodity — 2026-04-05
"""
from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

EPSILON = 1e-10


class SyntheticCommodityGenerator:
    """
    Genera OHLCV sintético de commodity en espacio normalizado
    y lo convierte a precio absoluto.

    Parámetros del sistema Heston calibrados desde PAXG/XAG:
      kappa = 0.0714  → tau_decay = 14 velas  (1/kappa)
      xi    = 0.43    → vol de vol normalizada
      rho   = -0.09   → efecto palanca leve (PAXG)

    Fases del ciclo de un shock macro:
      EQUILIBRIO  : v_norm ≈ 1.0, vol_rel ≈ 1.0 (sistema en reposo)
      SHOCK       : v_norm salta a v_shock (4–8×), vol_rel ≈ v_shock*0.8
      OSCILACIÓN  : decaimiento amortiguado: v_norm → 1, x_norm oscila
      RETORNO     : vuelta lenta al equilibrio

    Propiedad importante — el choque es RELATIVO al drift de equilibrio:
      Δx_shock = sign * sqrt(v_shock) * 0.5
      ret_shock = Δx_shock * ATR_ref_dec  → signo correcto garantizado
    """

    def __init__(
        self,
        kappa       : float = 0.0714,
        xi          : float = 0.43,
        rho         : float = -0.09,
        mu          : float = 0.0,
        precio_base : float = 4648.0,
        ATR_ref_pct : float = 0.139,
        sigma_ref   : float = 0.136,
        vol_base    : float = 1_000_000.0,
    ):
        self.kappa       = kappa
        self.xi          = xi
        self.rho         = rho
        self.mu          = mu
        self.precio_base = precio_base
        self.ATR_ref_pct = ATR_ref_pct
        self.sigma_ref   = sigma_ref
        self.vol_base    = vol_base

    # ── Generación ────────────────────────────────────────────────────────────

    def generar(
        self,
        N_eq      : int   = 100,
        N_osc     : int   = 32,
        N_ret     : int   = 50,
        v_shock   : float = 4.0,
        direction : str   = "LONG",
        seed      : int   = 42,
    ) -> pd.DataFrame:
        """
        Genera OHLCV sintético con las 4 fases del sistema Heston.

        Parameters
        ----------
        N_eq      : velas de equilibrio previas al shock
        N_osc     : velas de oscilación amortiguada post-shock
        N_ret     : velas de retorno al equilibrio
        v_shock   : magnitud del choque (varianza normalizada)
        direction : 'LONG' o 'SHORT'
        seed      : semilla para reproducibilidad

        Returns
        -------
        DataFrame con columnas OHLCV y columnas internas de verificación:
          _v_norm, _x_norm, _vol_rel_norm, _fase
        """
        rng    = np.random.default_rng(seed)
        sign   = 1.0 if direction == "LONG" else -1.0
        N_total = N_eq + 1 + N_osc + N_ret

        v_norm  = np.ones(N_total,  dtype=np.float64)
        x_norm  = np.zeros(N_total, dtype=np.float64)
        vol_rel = np.ones(N_total,  dtype=np.float64)

        dt       = 1.0
        rho_perp = float(np.sqrt(max(1.0 - self.rho ** 2, 0.0)))

        # ── FASE 1 — EQUILIBRIO ───────────────────────────────────────────────
        # x_norm sigue un random-walk (mu=0 → martingala).
        # v_norm revierte a 1.0 (CIR con velocidad kappa).
        # vol_rel ≈ N(1.0, 0.1) — volumen normal del par.
        for t in range(1, N_eq):
            z1  = rng.standard_normal()
            z2  = rng.standard_normal()
            dW1 = z1 * np.sqrt(dt)
            dW2 = (self.rho * z1 + rho_perp * z2) * np.sqrt(dt)

            v_pos     = max(v_norm[t - 1], 0.0)
            x_norm[t] = (x_norm[t - 1]
                         + self.mu * x_norm[t - 1] * dt
                         + np.sqrt(v_pos) * dW1)
            v_norm[t]  = max(
                v_norm[t - 1]
                + self.kappa * (1.0 - v_norm[t - 1]) * dt
                + self.xi * np.sqrt(v_pos) * dW2,
                0.0,
            )
            vol_rel[t] = max(rng.normal(1.0, 0.1), 0.3)

        # ── FASE 2 — SHOCK (1 vela) ───────────────────────────────────────────
        # Desplazamiento RELATIVO al drift acumulado → ret_shock correcto.
        # Si se usara x_norm[t_shock] = sign*sqrt(v_shock)*0.5 (absoluto),
        # el random-walk de equilibrio podría invertir el signo del retorno.
        t_shock      = N_eq
        x_shock_base = x_norm[N_eq - 1]          # drift acumulado en equilibrio

        x_norm[t_shock]  = x_shock_base + sign * np.sqrt(v_shock) * 0.5
        v_norm[t_shock]  = v_shock
        vol_rel[t_shock] = v_shock * 0.8          # spike proporcional al shock

        # ── FASE 3 — OSCILACIÓN AMORTIGUADA ───────────────────────────────────
        # x(t) = sign*(v0/ω_d)*exp(-γt)*sin(ω_d*t)  — impulso del oscilador.
        # v(t) = 1 + (v_shock-1)*exp(-kappa*t)       — decay exponencial.
        # Todo relativo a x_shock_base para mantener el signo del retorno.
        omega0  = 0.2732              # frecuencia natural calibrada de PAXG
        gamma   = self.kappa
        omega_d = float(np.sqrt(max(omega0 ** 2 - gamma ** 2, 1e-8)))
        v0_norm = float(v_shock)

        for k in range(1, N_osc + 1):
            t = t_shock + k
            if t >= N_total:
                break

            x_analitico = sign * (
                (v0_norm / omega_d)
                * np.exp(-gamma * k)
                * np.sin(omega_d * k)
            )
            ruido = rng.normal(0.0, 0.05) * np.exp(-gamma * k)

            # Posición relativa al drift base — preserva dirección del shock
            x_norm[t] = x_shock_base + x_analitico + ruido
            v_norm[t]  = max(
                1.0 + (v_shock - 1.0) * np.exp(-self.kappa * k),
                0.0,
            )
            vol_rel[t] = max(
                1.0 + (v_shock * 0.8 - 1.0) * np.exp(-self.kappa * k * 1.5),
                0.5,
            )

        # ── FASE 4 — RETORNO AL EQUILIBRIO ───────────────────────────────────
        # SDE completo con ruido atenuado (factor 0.3) para suavizar el retorno.
        t_ret_inicio = t_shock + N_osc
        for k in range(1, N_ret + 1):
            t = t_ret_inicio + k
            if t >= N_total:
                break

            z1  = rng.standard_normal()
            z2  = rng.standard_normal()
            dW1 = z1 * np.sqrt(dt)
            dW2 = (self.rho * z1 + rho_perp * z2) * np.sqrt(dt)

            v_pos     = max(v_norm[t - 1], 0.0)
            x_norm[t] = (x_norm[t - 1]
                         + self.mu * x_norm[t - 1] * dt
                         + np.sqrt(v_pos) * dW1 * 0.3)
            v_norm[t]  = max(
                v_norm[t - 1]
                + self.kappa * (1.0 - v_norm[t - 1]) * dt
                + self.xi * np.sqrt(v_pos) * dW2,
                0.0,
            )
            vol_rel[t] = max(rng.normal(1.0, 0.1), 0.3)

        # ── CONVERTIR A PRECIO ABSOLUTO ───────────────────────────────────────
        # x_norm = (P - P_eq) / (P_eq * ATR_ref_dec)
        # → P = P_eq * (1 + x_norm * ATR_ref_dec)
        ATR_ref_dec = self.ATR_ref_pct / 100.0
        closes  = self.precio_base * (1.0 + x_norm * ATR_ref_dec)

        # ── CONSTRUIR OHLCV ───────────────────────────────────────────────────
        rng_sp  = np.random.default_rng(seed + 1)
        spreads = (np.abs(rng_sp.normal(0.0, ATR_ref_dec * 0.5, N_total))
                   * closes)

        highs  = closes + spreads * np.sqrt(v_norm)
        lows   = np.maximum(closes - spreads * np.sqrt(v_norm),
                            closes * 0.001)   # evitar precios negativos
        opens  = np.roll(closes, 1)
        opens[0] = closes[0]
        volumes = self.vol_base * vol_rel

        # ── DATAFRAME ─────────────────────────────────────────────────────────
        idx = pd.date_range("2026-01-01", periods=N_total, freq="15min")
        fase_list = (
            ["EQUILIBRIO"] * N_eq
            + ["SHOCK"]      * 1
            + ["OSCILACION"] * N_osc
            + ["RETORNO"]    * N_ret
        )[:N_total]

        return pd.DataFrame(
            {
                "open":          opens,
                "high":          highs,
                "low":           lows,
                "close":         closes,
                "volume":        volumes,
                "_v_norm":       v_norm,
                "_x_norm":       x_norm,
                "_vol_rel_norm": vol_rel,
                "_fase":         fase_list,
            },
            index=idx,
        )

    # ── Utilidades ────────────────────────────────────────────────────────────

    def descripcion(self) -> dict:
        """Parámetros del generador (para logging/debug)."""
        return {
            "kappa":       self.kappa,
            "xi":          self.xi,
            "rho":         self.rho,
            "precio_base": self.precio_base,
            "ATR_ref_pct": self.ATR_ref_pct,
            "tau_decay":   round(1.0 / max(self.kappa, EPSILON), 1),
            "tipo":        "COMMODITY_HESTON",
        }


# ── Calibración ───────────────────────────────────────────────────────────────

def calibrar_con_sintetico() -> pd.DataFrame:
    """
    Calibra y verifica las fórmulas del sistema Heston usando el token
    sintético como ground truth.

    El token sintético SABE cuándo ocurrirá el shock y cuál será su
    amplitud → podemos medir el error de las fórmulas.

    Método:
      1. Generar token sintético con shock conocido (v_shock)
      2. Pre-calentar normalizador con 200 velas de equilibrio
      3. Verificar si el detector activa señal en el tick del shock
      4. Medir ganancia_real máxima en la ventana de oscilación (32 velas)
      5. Comparar con TP1 predicho por el modelo Heston (Euler-Maruyama)

    Escala de errores esperados:
      v_shock=2.0× → ~0.6% error (ganancia pequeña, TP1 sobreestima)
      v_shock=4.0× → ~0.1% error (región óptima de calibración)
      v_shock=8.0× → ~1.1% error (ganancia grande, TP1 subestima)
      Media         → ~0.5% (< 1.0% umbral del test)

    Nota: 'senal' (sin tilde) es la clave del dict de evaluar_commodity.
    """
    from scanner.commodity_signal_detector import evaluar_commodity
    from scanner.heston_sl_tp              import calcular_sl_tp_heston
    from scanner.normalizer                import NormalizadorUniversal

    gen = SyntheticCommodityGenerator(
        kappa       = 0.0714,
        xi          = 0.43,
        rho         = -0.09,
        precio_base = 4648.0,
        ATR_ref_pct = 0.139,
        vol_base    = 1_000_000.0,
    )

    print("=== CALIBRACIÓN CON TOKEN SINTÉTICO ===\n")
    resultados = []

    for v_shock in [2.0, 3.0, 4.0, 6.0, 8.0]:
        for direction in ["LONG", "SHORT"]:

            df = gen.generar(
                N_eq      = 200,
                N_osc     = 32,
                N_ret     = 50,
                v_shock   = v_shock,
                direction = direction,
                seed      = 42,
            )

            # Pre-calentar normalizador con las 200 velas de equilibrio
            norm = NormalizadorUniversal()
            pct  = df["close"].pct_change().fillna(0.0)

            for i in range(200):
                row = df.iloc[i]
                ret = float(pct.iloc[i])
                norm.actualizar(
                    symbol  = "SYNTH_COMM",
                    sigma   = abs(ret) * 100.0,
                    atr_pct = (float(row["high"]) - float(row["low"]))
                               / float(row["close"]) * 100.0,
                    vol     = float(row["volume"]),
                    mom     = ret,
                )

            refs = norm.obtener_referencias("SYNTH_COMM")

            # Tick del shock
            t_shock   = 200
            row_shock = df.iloc[t_shock]
            ret_shock = float(pct.iloc[t_shock])

            # Evaluar detector de señal commodity
            resultado_senal = evaluar_commodity(
                vol_actual     = float(row_shock["volume"]),
                vol_ref        = refs.get("vol_ref", 1.0),
                sigma_actual   = abs(ret_shock) * 100.0,
                sigma_p90      = refs.get("sigma_ref", 1.0) * 1.3,
                ATR_actual     = (float(row_shock["high"])
                                  - float(row_shock["low"]))
                                 / float(row_shock["close"]) * 100.0,
                ATR_ref        = refs.get("atr_ref", 1.0),
                retorno        = ret_shock * 100.0,
            )

            # Ganancia real máxima en la ventana de oscilación (32 velas)
            t_fin = min(t_shock + 33, len(df))
            tramo = df["close"].iloc[t_shock:t_fin]

            if direction == "LONG":
                precio_max_real = float(tramo.max())
                ganancia_real   = (precio_max_real
                                   / float(df["close"].iloc[t_shock]) - 1.0) * 100.0
            else:
                precio_min_real = float(tramo.min())
                ganancia_real   = (float(df["close"].iloc[t_shock])
                                   / precio_min_real - 1.0) * 100.0

            # TP1 del modelo Heston (Euler-Maruyama, 500 paths)
            sl_tp = calcular_sl_tp_heston(
                precio_entrada = float(df["close"].iloc[t_shock]),
                direction      = direction,
                kappa          = 0.0714,
                xi             = 0.43,
                rho            = -0.09,
                mu             = 0.0,
                v0_norm        = v_shock,
                ATR_ref_pct    = 0.139,
                n_paths        = 500,
                seed           = 42,
            )

            tp1_predicho = sl_tp["tp1_pct"]
            error_pct    = abs(tp1_predicho - ganancia_real)
            tiene_senal  = bool(resultado_senal["senal"])  # clave sin tilde

            print(
                f"  v_shock={v_shock:.1f}x {direction:<5} | "
                f"senal={'SI' if tiene_senal else 'NO'} | "
                f"real={ganancia_real:+.3f}% | "
                f"TP1={tp1_predicho:+.3f}% | "
                f"err={error_pct:.3f}%"
            )

            resultados.append({
                "v_shock":       v_shock,
                "direction":     direction,
                "senal":         tiene_senal,
                "ganancia_real": ganancia_real,
                "tp1_predicho":  tp1_predicho,
                "error_pct":     error_pct,
                "rr":            sl_tp["rr"],
                "vol_rel_norm":  resultado_senal["vol_rel_norm"],
                "sigma_norm":    resultado_senal["sigma_norm"],
            })

    res_df = pd.DataFrame(resultados)
    n_senal = int(res_df["senal"].sum())

    print(f"\n=== RESUMEN CALIBRACION ===")
    print(f"  Error medio TP1:   {res_df['error_pct'].mean():.3f}%")
    print(f"  Senales activadas: {n_senal}/{len(res_df)}")
    print(f"  RR promedio:       {res_df['rr'].mean():.2f}x")

    senal_df = res_df[res_df["senal"]]
    if len(senal_df) > 0:
        v_min_senal = float(senal_df["v_shock"].min())
        print(f"\n  Umbral v_shock minimo para senal: {v_min_senal:.1f}x")
        print(f"  Umbral actual (calibration.json): 3.0x")
        if v_min_senal != 3.0:
            print(f"  -> Actualizar v_norm_min a {v_min_senal:.1f}")

    return res_df
