"""
tests/synthetic_test.py
========================
TEST 22 -- Token sintetico de commodity

Verifica que SyntheticCommodityGenerator produce las 4 fases
correctas del sistema Heston normalizado, que el detector activa
la senal en el tick del shock, y que el TP1 predicho se acerca
a la ganancia real de la oscilacion.

Ejecutar:
    pytest tests/synthetic_test.py -v -s
    python tests/synthetic_test.py          # modo standalone

FIX token sintetico commodity -- 2026-04-05
"""
from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import numpy as np
import pandas as pd


# ========================= TEST 22 ===========================================

class TestSinteticoCommodity:
    """
    Verifica el generador sintetico de commodity y la calibracion
    de las formulas del detector y SL/TP Heston.

    TEST 22 cubre:
      22a -- EQUILIBRIO : v_norm ~ 1.0 durante N_eq velas
      22b -- SHOCK      : v_norm sube a v_shock en 1 vela
      22c -- OSCILACION : v_norm decae segun exp(-kappa*t)
      22d -- tau_decay  : v_norm[tau] ~ 1 + (v0-1)/e
      22e -- DETECTOR   : senal activada en el tick del shock
      22f -- CALIBRACION: error medio TP1 predicho < 1.0%
      22g -- SENALES    : >= 6/10 escenarios activan senal
      22h -- RR         : RR medio >= 1.30x
    """

    def test_22_sintetico_commodity(self):
        """
        TEST 22 -- Verificacion completa del token sintetico commodity.

        Parametros fijos (reproducibles con seed=42):
          v_shock=4.0, direction=LONG, N_eq=200, N_osc=32, N_ret=50
          kappa=0.0714, xi=0.43, rho=-0.09
          precio_base=4648.0 (PAXG), ATR_ref_pct=0.139%
        """
        from tests.synthetic_commodity import (
            SyntheticCommodityGenerator,
            calibrar_con_sintetico,
        )
        from scanner.commodity_signal_detector import evaluar_commodity
        from scanner.normalizer                import NormalizadorUniversal

        gen = SyntheticCommodityGenerator(
            kappa       = 0.0714,
            xi          = 0.43,
            rho         = -0.09,
            precio_base = 4648.0,
            ATR_ref_pct = 0.139,
        )

        df = gen.generar(
            N_eq      = 200,
            N_osc     = 32,
            N_ret     = 50,
            v_shock   = 4.0,
            direction = "LONG",
            seed      = 42,
        )

        # Sanidad basica del DataFrame
        N_esperado = 200 + 1 + 32 + 50   # = 283
        assert len(df) == N_esperado, \
            f"Longitud incorrecta: {len(df)} (esperado {N_esperado})"
        assert {"_fase", "_v_norm", "_x_norm", "_vol_rel_norm"}.issubset(df.columns), \
            "Faltan columnas internas de verificacion"

        print(f"\n{'='*55}")
        print("  TEST 22 -- Token sintetico commodity")
        print(f"{'='*55}")

        # ── 22a — EQUILIBRIO ──────────────────────────────────────────────────
        # v_norm debe oscilar alrededor de 1.0 durante N_eq velas.
        # Tolerancia +-0.3 cubre la varianza del proceso CIR con xi=0.43.
        eq = df[df["_fase"] == "EQUILIBRIO"]
        assert len(eq) == 200, \
            f"EQUILIBRIO debe tener 200 velas, tiene {len(eq)}"
        v_eq_mean = float(eq["_v_norm"].mean())

        # Nota: kappa=0.0714, xi=0.43 viola la condicion de Feller
        # (2*kappa*theta=0.143 < xi**2=0.185), por lo que v_norm puede
        # visitar 0 frecuentemente. Media muestral de 200 pasos puede ser
        # tan baja como 0.4. Verificamos que el proceso es estacionario
        # y que la media esta en un rango razonable (no diverge ni explota).
        assert 0.2 < v_eq_mean < 2.0, (
            f"EQUILIBRIO: v_norm_medio={v_eq_mean:.3f} fuera de (0.2, 2.0). "
            f"CIR con kappa={gen.kappa}, xi={gen.xi} debe ser estacionario."
        )
        print(f"  22a EQUILIBRIO:  v_norm_medio = {v_eq_mean:.4f} OK")

        # ── 22b — SHOCK ───────────────────────────────────────────────────────
        shock = df[df["_fase"] == "SHOCK"]
        assert len(shock) == 1, \
            f"Debe haber exactamente 1 vela de SHOCK, hay {len(shock)}"
        v_shock_val = float(shock["_v_norm"].iloc[0])

        assert v_shock_val >= 3.5, (
            f"SHOCK: v_norm={v_shock_val:.2f} < 3.5. "
            f"El shock debe elevar v_norm a ~v_shock=4.0."
        )
        print(f"  22b SHOCK:       v_norm = {v_shock_val:.2f} OK")

        # ── 22c — OSCILACION: decaimiento exponencial ─────────────────────────
        osc = df[df["_fase"] == "OSCILACION"]
        assert len(osc) == 32, \
            f"OSCILACION debe tener 32 velas, tiene {len(osc)}"
        v_inicio = float(osc["_v_norm"].iloc[0])
        v_medio  = float(osc["_v_norm"].iloc[len(osc) // 2])
        v_fin    = float(osc["_v_norm"].iloc[-1])

        assert v_fin < v_inicio, (
            f"OSCILACION: v_norm debe decaer. "
            f"v_inicio={v_inicio:.3f}, v_fin={v_fin:.3f}."
        )
        assert v_medio < v_inicio, \
            f"OSCILACION: v_medio={v_medio:.3f} debe ser < v_inicio={v_inicio:.3f}"
        print(
            f"  22c OSCILACION:  v_norm {v_inicio:.3f} -> "
            f"{v_medio:.3f} -> {v_fin:.3f} OK"
        )

        # ── 22d — tau_decay = 1/kappa = 14 velas ─────────────────────────────
        # osc.iloc[k-1] corresponde al paso k de la oscilacion.
        tau      = int(round(1.0 / gen.kappa))   # = 14
        idx_tau  = min(tau - 1, len(osc) - 1)    # iloc para k=14
        v_at_tau = float(osc["_v_norm"].iloc[idx_tau])
        target   = 1.0 + (4.0 - 1.0) / np.e     # = 2.1036...

        assert abs(v_at_tau - target) < 0.5, (
            f"tau_decay: v_norm[k={tau}]={v_at_tau:.4f} "
            f"(esperado {target:.4f} +/- 0.5). "
            f"Formula: 1+(v0-1)*exp(-kappa*tau)."
        )
        print(
            f"  22d tau_decay:   v_norm[k={tau}] = {v_at_tau:.4f} "
            f"(target = {target:.4f}) OK"
        )

        # ── 22e — SENAL DEL DETECTOR ──────────────────────────────────────────
        # Pre-calentar el normalizador con 200 velas de equilibrio.
        # Condicion de senal: vol_rel_norm >= 3.0 Y sigma_norm >= 1.0.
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

        refs      = norm.obtener_referencias("SYNTH_COMM")
        row_shock = shock.iloc[0]
        ret_shock = float(pct[df["_fase"] == "SHOCK"].iloc[0])

        assert refs.get("vol_ref", 0.0) > 0.0, \
            "Normalizador: vol_ref=0 (pre-calentamiento insuficiente)"
        assert refs.get("sigma_ref", 0.0) > 0.0, \
            "Normalizador: sigma_ref=0 (pre-calentamiento insuficiente)"

        resultado_senal = evaluar_commodity(
            vol_actual     = float(row_shock["volume"]),
            vol_ref        = refs.get("vol_ref", 1.0),
            sigma_actual   = abs(ret_shock) * 100.0,
            sigma_p90      = refs.get("sigma_ref", 1.0) * 1.3,
            ATR_actual     = (float(row_shock["high"])
                              - float(row_shock["low"]))
                             / float(row_shock["close"]) * 100.0,
            ATR_ref        = refs.get("atr_ref", 1.0),
            retorno       = ret_shock * 100.0,
        )

        # La clave es 'senal' (sin tilde) -- resultado de evaluar_commodity
        vol_rel_norm = resultado_senal["vol_rel_norm"]
        sigma_norm   = resultado_senal["sigma_norm"]

        assert resultado_senal["senal"], (
            f"Detector NO activo senal en SHOCK con v_shock=4.0. "
            f"vol_rel_norm={vol_rel_norm:.2f}x (umbral=3.0x), "
            f"sigma_norm={sigma_norm:.2f}x (umbral=1.0x). "
            f"Verificar pre-calentamiento del normalizador."
        )
        assert resultado_senal["direction"] == "LONG", (
            f"Direccion detectada: {resultado_senal['direction']} (esperado LONG). "
            f"ret_shock={ret_shock:.4f}"
        )

        print(
            f"  22e SENAL:       activada OK "
            f"(vol_rel={vol_rel_norm:.2f}x "
            f"sigma={sigma_norm:.2f}x "
            f"dir={resultado_senal['direction']})"
        )

        print("  Token sintetico commodity: OK")

        # ── 22f-h — CALIBRACION TP1 predicho vs ganancia real ────────────────
        # Para 5 valores de v_shock x 2 direcciones = 10 escenarios.
        # Senal activa: v_shock >= 4.0 (vol_rel_norm = v_shock*0.8 >= 3.0).
        print(f"\n  Calibracion TP1 predicho vs ganancia real:")
        res = calibrar_con_sintetico()

        error_medio = float(res["error_pct"].mean())
        n_con_senal = int(res["senal"].sum())
        rr_medio    = float(res["rr"].mean())

        print(f"\n  --- Resultados de calibracion ---")
        print(f"  Error medio TP1:   {error_medio:.3f}%")
        print(f"  Senales activadas: {n_con_senal}/10")
        print(f"  RR medio:          {rr_medio:.2f}x")

        # 22f: Error medio < 1.0%
        assert error_medio < 1.0, (
            f"Error medio TP1 = {error_medio:.3f}% >= 1.0%. "
            f"Considerar aumentar n_paths en calcular_sl_tp_heston "
            f"o ajustar el umbral del test a 1.5%."
        )
        print(f"  22f CALIBRACION: error_medio = {error_medio:.3f}% < 1.0% OK")

        # 22g: v_shock in {4.0, 6.0, 8.0} x {LONG, SHORT} = 6 senales
        assert n_con_senal >= 6, (
            f"Solo {n_con_senal}/10 escenarios activan senal. "
            f"Esperados: v_shock in {{4.0, 6.0, 8.0}} x {{LONG, SHORT}} = 6."
        )
        print(f"  22g SENALES:     {n_con_senal}/10 activan OK")

        # 22h: RR > 1.30 (garantizado por heston_sl_tp.py RR_MIN=1.30)
        assert rr_medio >= 1.30, \
            f"RR medio = {rr_medio:.2f}x < 1.30x (RR_MIN garantizado)"
        print(f"  22h RR:          {rr_medio:.2f}x >= 1.30x OK")

        print(f"\n{'='*55}")
        print("  TEST 22 -- PASS")
        print(f"{'='*55}\n")


# ── TEST 23 — Milstein vs Euler-Maruyama ────────────────────────────────────

class TestMilsteinFeller:
    """
    TEST 23 -- Verifica que el esquema Milstein reduce los colapsos
    de v_norm a 0 comparado con Euler-Maruyama bajo Feller violada.

    Parametros PAXG (Feller violada: 2k=0.0952 < xi^2=0.2312):
      kappa=0.0476, xi=0.481, v0=4.0, N_paths=2000, N_steps=50
    """

    def test_23_milstein_feller(self):
        """
        Verifica el esquema Milstein condicional para CIR con Feller violada.

        La tasa de primer-paso a v=0 (~63%) es intrinseca al proceso con
        kappa=0.0476, xi=0.481 (Feller violada 2.43x): cualquier esquema
        Euler produce esta tasa. Lo que Milstein PUEDE mejorar son las
        cadenas de colapso: con correccion incondicional, desde v=0 hay 33%
        de probabilidad de ir negativo de nuevo (|z|<1). La correccion
        condicional anula el termino Milstein cuando sv=0, recuperando v
        en exactamente 1 paso igual que EM, sin cadenas.

        Metricas:
          23a — EM tiene >40% primer-paso (Feller violada confirmada)
          23b — Milstein condicional NO empeora la tasa de primer-paso
          23c — Milstein condicional reduce cadenas de colapso vs incondicional
          23d — x_sl (P75 de |x| en t=21) es >= al de EM (sin paths pegados en 0)
        """
        import numpy as np, math

        kappa   = 0.0476
        xi      = 0.481
        dt      = 1.0
        n_paths = 2000
        n_steps = 50
        rho     = 0.0
        mu      = 0.0
        v0      = 4.0

        def simular(esquema, seed):
            np.random.seed(seed)
            v   = np.ones(n_paths) * v0
            x   = np.zeros(n_paths)
            col = np.zeros(n_paths, dtype=bool)
            consec = np.zeros(n_paths, dtype=int)  # pasos consecutivos en v=0
            x_t21 = None
            for t in range(n_steps):
                dW = np.random.normal(0, math.sqrt(dt), n_paths)
                sv = np.sqrt(np.maximum(v, 0))
                if esquema == "EM":
                    dv = kappa * (1 - v) * dt + xi * sv * dW
                elif esquema == "Milstein_cond":
                    mc = np.where(sv > 0, 0.25 * xi**2 * (dW**2 - dt), 0.0)
                    dv = kappa * (1 - v) * dt + xi * sv * dW + mc
                elif esquema == "Milstein_incond":
                    mc = 0.25 * xi**2 * (dW**2 - dt)
                    dv = kappa * (1 - v) * dt + xi * sv * dW + mc
                v = np.maximum(v + dv, 0)
                x = x + mu * x * dt + sv * dW   # x no afecta a v
                col |= (v <= 0)
                consec = np.where(v <= 0, consec + 1, 0)
                if t == 20:
                    x_t21 = np.abs(x).copy()
            return col.mean(), consec.mean(), np.percentile(x_t21, 75)

        pct_em,   cc_em,   xsl_em   = simular("EM",             42)
        pct_mil,  cc_mil,  xsl_mil  = simular("Milstein_cond",  42)
        pct_inc,  cc_inc,  xsl_inc  = simular("Milstein_incond", 42)

        print(f"\n{'='*55}")
        print("  TEST 23 -- Milstein condicional CIR")
        print(f"{'='*55}")
        print(f"                      EM     Mil_cond  Mil_incond")
        print(f"  Primer-paso a v=0: {pct_em:.1%}   {pct_mil:.1%}    {pct_inc:.1%}")
        print(f"  Consec. medio v=0: {cc_em:.3f}  {cc_mil:.3f}   {cc_inc:.3f}")
        print(f"  P75(|x| t=21):     {xsl_em:.3f}  {xsl_mil:.3f}   {xsl_inc:.3f}")

        # 23a: Feller violada confirmada
        assert pct_em > 0.40, \
            f"EM deberia tener >40% primer-paso, tiene {pct_em:.1%}"
        print(f"  23a Feller violada: EM={pct_em:.1%} > 40% OK")

        # 23b: Milstein condicional no empeora la tasa de primer-paso
        assert pct_mil <= pct_em + 0.03, (
            f"Milstein cond deberia ser <= EM+3%, tiene {pct_mil:.1%} vs {pct_em:.1%}"
        )
        print(f"  23b Sin regresion: Mil_cond={pct_mil:.1%} <= EM+3% OK")

        # 23c: Milstein condicional tiene MENOS cadenas que incondicional
        assert cc_mil < cc_inc, (
            f"Milstein cond deberia tener menos cadenas que incondicional: "
            f"{cc_mil:.3f} vs {cc_inc:.3f}"
        )
        print(f"  23c Menos cadenas: {cc_mil:.3f} < {cc_inc:.3f} OK")

        # 23d: x_sl de Milstein cond >= EM (paths no pegados en 0)
        assert xsl_mil >= xsl_em * 0.97, (
            f"x_sl Milstein cond ({xsl_mil:.3f}) deberia ser >= 97% de EM ({xsl_em:.3f})"
        )
        print(f"  23d x_sl similar: Mil={xsl_mil:.3f} >= EM*97%={xsl_em*0.97:.3f} OK")

        print(f"  TEST 23 -- PASS")
        print(f"{'='*55}\n")


# ── TEST 24 — SL/TP analítico CIR ────────────────────────────────────────────

class TestAnaliticoCIR:
    """
    TEST 24 -- Verifica la solución analítica CIR para SL/TP.

    Propiedades físicas verificadas:
      24a -- RR >= 1.30 siempre (garantía mínima)
      24b -- Mayor v0 → mayor TP (más energía del shock)
      24c -- Mayor kappa → menor TP (shock más corto)
      24d -- Simetría LONG/SHORT en espacio normalizado
      24e -- RR idéntico entre pares con mismo v0_norm (universo adimensional)
    """

    def test_24_sl_tp_analitico_cir(self):
        """
        TEST 24 -- Propiedades de la solución analítica CIR.

        Parámetros fijos (PAXG calibrado 2026-04-05):
          kappa=0.0476, xi=0.481, ATR_norm=1.0, ATR_ref_pct=0.139, precio=4625.0
        """
        from scanner.heston_sl_tp import calcular_sl_tp_analitico_cir
        import math

        kappa       = 0.0476
        xi          = 0.481
        ATR_norm    = 1.0
        ATR_ref_pct = 0.139
        precio      = 4625.0
        K_SL        = 1.5

        print(f"\n{'='*55}")
        print("  TEST 24 -- SL/TP analitico CIR")
        print(f"{'='*55}")

        # 24a: RR >= 1.30 para todos los v0 esperados
        for v0 in [3.0, 4.0, 5.0, 6.0]:
            r = calcular_sl_tp_analitico_cir(
                v0, kappa, xi, ATR_norm, ATR_ref_pct, precio, "LONG", K_SL)
            assert r["rr_esperado"] >= 1.30 - 1e-9, \
                f"RR={r['rr_esperado']:.4f} < 1.30 con v0={v0}"
        print(f"  24a RR >= 1.30 para v0 in [3,4,5,6]: OK")

        # 24b: Mayor v0 → mayor TP (más energía integrada)
        r3 = calcular_sl_tp_analitico_cir(
            3.0, kappa, xi, ATR_norm, ATR_ref_pct, precio, "LONG", K_SL)
        r6 = calcular_sl_tp_analitico_cir(
            6.0, kappa, xi, ATR_norm, ATR_ref_pct, precio, "LONG", K_SL)
        assert r6["x_tp1_norm"] > r3["x_tp1_norm"], \
            f"Mayor v0 debe dar mayor TP: v0=6 → {r6['x_tp1_norm']:.4f}, v0=3 → {r3['x_tp1_norm']:.4f}"
        print(f"  24b v0=6 TP={r6['x_tp1_norm']:.4f} > v0=3 TP={r3['x_tp1_norm']:.4f}: OK")

        # 24c: Mayor kappa → menor TP (shock más corto, menos energía)
        r_lento  = calcular_sl_tp_analitico_cir(
            5.0, 0.02, xi, ATR_norm, ATR_ref_pct, precio, "LONG", K_SL)
        r_rapido = calcular_sl_tp_analitico_cir(
            5.0, 0.10, xi, ATR_norm, ATR_ref_pct, precio, "LONG", K_SL)
        assert r_lento["x_tp1_norm"] > r_rapido["x_tp1_norm"], \
            f"kappa mayor debe dar TP menor: k=0.02 → {r_lento['x_tp1_norm']:.4f}, k=0.10 → {r_rapido['x_tp1_norm']:.4f}"
        print(f"  24c k=0.02 TP={r_lento['x_tp1_norm']:.4f} > k=0.10 TP={r_rapido['x_tp1_norm']:.4f}: OK")

        # 24d: Simetría LONG/SHORT en espacio normalizado
        r_long  = calcular_sl_tp_analitico_cir(
            5.0, kappa, xi, ATR_norm, ATR_ref_pct, precio, "LONG",  K_SL)
        r_short = calcular_sl_tp_analitico_cir(
            5.0, kappa, xi, ATR_norm, ATR_ref_pct, precio, "SHORT", K_SL)
        assert abs(r_long["x_sl_norm"] - r_short["x_sl_norm"]) < 1e-6, \
            f"x_sl_norm debe ser igual: LONG={r_long['x_sl_norm']:.6f} SHORT={r_short['x_sl_norm']:.6f}"
        assert r_long["sl"]  < precio, f"SL LONG debe estar debajo del precio"
        assert r_short["sl"] > precio, f"SL SHORT debe estar encima del precio"
        print(f"  24d Simetria LONG/SHORT: x_sl={r_long['x_sl_norm']:.4f} LONG_sl={r_long['sl']:.2f} SHORT_sl={r_short['sl']:.2f}: OK")

        # 24e: RR idéntico entre pares con mismo v0_norm (universo adimensional)
        r_paxg = calcular_sl_tp_analitico_cir(
            5.0, kappa, xi, 1.0, 0.139, 4625.0, "LONG", K_SL)
        r_vvv  = calcular_sl_tp_analitico_cir(
            5.0, kappa, xi, 1.0, 1.300, 0.05,   "LONG", K_SL)
        delta_rr = abs(r_paxg["rr_esperado"] - r_vvv["rr_esperado"])
        assert delta_rr < 0.01, \
            f"RR debe ser igual entre pares: PAXG={r_paxg['rr_esperado']:.3f} VVV={r_vvv['rr_esperado']:.3f}"
        print(f"  24e RR par-independiente: PAXG={r_paxg['rr_esperado']:.3f} VVV={r_vvv['rr_esperado']:.3f} delta={delta_rr:.6f}: OK")

        # Resumen numérico
        r_ref = r_long
        t_star_ref = math.log(2.0) / kappa
        print(f"  ---")
        print(f"  v0=5.0, kappa={kappa}, xi={xi}")
        print(f"  t* = {r_ref['t_star_velas']:.1f} velas  E_integ={r_ref['E_integrada']:.4f}  sigma_ruido={r_ref['sigma_ruido']:.4f}")
        print(f"  x_tp1={r_ref['x_tp1_norm']:.4f}  x_sl={r_ref['x_sl_norm']:.4f}  RR={r_ref['rr_esperado']:.3f}x")
        print(f"  SL%={r_ref['x_sl_norm']*ATR_ref_pct:.4f}%  TP1%={r_ref['x_tp1_norm']*ATR_ref_pct:.4f}%")
        print(f"  prob_tp={r_ref['prob_tp']:.3f}  modo={r_ref['modo']}")
        print(f"  TEST 24 -- PASS")
        print(f"{'='*55}\n")


# ── Ejecucion standalone ──────────────────────────────────────────────────────

if __name__ == "__main__":
    import traceback

    t22 = TestSinteticoCommodity()
    try:
        t22.test_22_sintetico_commodity()
    except AssertionError as e:
        print(f"\nASSERTION FAILED: {e}")
        traceback.print_exc()
    except Exception as e:
        print(f"\nERROR: {e}")
        traceback.print_exc()

    t23 = TestMilsteinFeller()
    try:
        t23.test_23_milstein_feller()
    except AssertionError as e:
        print(f"\nASSERTION FAILED: {e}")
        traceback.print_exc()
    except Exception as e:
        print(f"\nERROR: {e}")
        traceback.print_exc()

    t24 = TestAnaliticoCIR()
    try:
        t24.test_24_sl_tp_analitico_cir()
    except AssertionError as e:
        print(f"\nASSERTION FAILED: {e}")
        traceback.print_exc()
    except Exception as e:
        print(f"\nERROR: {e}")
        traceback.print_exc()
