"""
scanner/heston_sl_tp.py
========================
SL y TP para commodities desde el sistema Heston normalizado (SDE).

La volatilidad es la variable de estado primaria.
El precio es consecuencia de la volatilidad.

Sistema:
  dx_norm = mu * x_norm * dt + sqrt(v_norm) * dW1
  dv_norm = kappa * (1 - v_norm) * dt + xi * sqrt(v_norm) * dW2

Flujo de calculo:
  1. Simular sistema SDE en espacio normalizado (Euler-Maruyama)
  2. Extraer x_tp_norm (TP) y x_sl_norm (SL) de la distribucion
  3. Convertir a precio absoluto SOLO al final

Propiedades:
  - Mismo v0_norm + mismos params -> mismo RR para PAXG y XAG
  - SL% en precio proporcional a ATR_ref_pct del par
  - SL es simetrico (distancia, no direccional)
  - TP1/2/3: percentiles 50/65/80 del desplazamiento maximo

FIX Heston SL/TP normalizado -- 2026-04-05
"""
from __future__ import annotations

import math
import numpy as np
from typing import Dict


# ── Constantes ────────────────────────────────────────────────────────────────

RR_MIN       = 1.30   # RR minimo garantizado
N_STEPS_DEF  = 100    # pasos de simulacion (100 velas = 25h)
DT_DEF       = 1.0    # dt = 1 vela de 15min (adimensional)
V0_NORM_MIN  = 1.1    # v_norm minimo para activar (sobre equilibrio)
V0_NORM_MAX  = 25.0   # cap para evitar divergencia numerica


# ── Simulacion Euler-Maruyama ─────────────────────────────────────────────────

def simular_heston_normalizado(
    v0_norm       : float,
    kappa         : float,
    xi            : float,
    rho           : float,
    mu            : float,
    n_steps       : int   = N_STEPS_DEF,
    dt            : float = DT_DEF,
    n_paths       : int   = 1000,
    seed          : int   = 42,
    sl_percentile : int   = 95,   # percentil para calcular x_sl (75-95)
) -> Dict:
    """
    Simula el sistema Heston normalizado con Euler-Maruyama.

    Todas las variables son adimensionales.

    La funcion es SIMETRICA respecto a la direccion:
    - TP1/2/3: percentiles 50/65/80 del max(|x|) por path
    - SL: distribicion simetrica del x en el tiempo tau_sl
    - El caller aplica la direccion solo en la conversion a precio

    Shocks correlacionados:
      dW1 = z1 * sqrt(dt)
      dW2 = (rho*z1 + sqrt(1-rho^2)*z2) * sqrt(dt)
      z1, z2 ~ N(0,1) independientes

    Retorna:
      x_tp1_norm, x_tp2_norm, x_tp3_norm : TP en espacio normalizado
      x_sl_norm  : SL en espacio normalizado (distancia, simetrico)
      t_tp_velas : tiempo medio al maximo desplazamiento
      t_sl_velas : tiempo tau_decay = 1/kappa
      prob_tp    : P(|x_max| >= x_sl_norm) -- aprox de P(TP antes de SL)
      rr_esperado: x_tp1 / x_sl
    """
    v0_safe  = float(np.clip(v0_norm, V0_NORM_MIN, V0_NORM_MAX))
    rho_safe = float(np.clip(rho, -0.99, 0.99))
    rho_perp = math.sqrt(max(1.0 - rho_safe ** 2, 1e-10))

    rng     = np.random.default_rng(seed)
    sqrt_dt = math.sqrt(dt)

    # Arrays de paths
    x = np.zeros((n_paths, n_steps + 1), dtype=np.float32)
    v = np.full((n_paths, n_steps + 1), v0_safe, dtype=np.float32)

    for t in range(n_steps):
        z1  = rng.standard_normal(n_paths).astype(np.float32)
        z2  = rng.standard_normal(n_paths).astype(np.float32)
        dW1 = z1 * sqrt_dt
        dW2 = (rho_safe * z1 + rho_perp * z2) * sqrt_dt

        # Euler-Maruyama para CIR con reflexion en v=0.
        # Nota: Feller violada en PAXG (2k < xi^2) → ~63% de paths tocan v=0.
        # El esquema Milstein condicional fue probado (2026-04-05) pero produce
        # SL 1.9% mas ajustado → cascada de trades extra (Class B fakeouts +9).
        # EM es preferible para este sistema por su efecto neutro en frecuencia.
        v_pos = np.maximum(v[:, t], 0.0)

        x[:, t + 1] = (x[:, t]
                       + mu * x[:, t] * dt
                       + np.sqrt(v_pos) * dW1)

        v[:, t + 1] = np.maximum(
            v[:, t]
            + kappa * (1.0 - v[:, t]) * dt
            + xi * np.sqrt(v_pos) * dW2,
            0.0,
        )

    # ── Estadisticas de desplazamiento (simetrico) ──────────��─────────────
    # Usar abs(x) para ser independiente de la direccion del trade
    x_abs = np.abs(x)                          # (n_paths, n_steps+1)
    x_abs_max_per_path = x_abs.max(axis=1)     # maximo absoluto por path
    t_abs_max_per_path = np.argmax(x_abs, axis=1).astype(float)

    # TP: percentiles del desplazamiento maximo absoluto
    x_tp1 = float(np.percentile(x_abs_max_per_path, 50))
    x_tp2 = float(np.percentile(x_abs_max_per_path, 65))
    x_tp3 = float(np.percentile(x_abs_max_per_path, 80))
    t_tp  = float(np.median(t_abs_max_per_path))

    # ── SL desde la distribucion en tau_sl (simetrico) ────────────────────
    # tau_sl = 1/kappa : cuando v_norm ya decayo a ~1 (pump termino)
    # SL = maximo desplazamiento adverso esperado en ese tiempo
    tau_sl    = 1.0 / max(kappa, 1e-4)
    t_sl_idx  = min(int(tau_sl), n_steps)
    x_at_tau  = x_abs[:, t_sl_idx]

    # Usar sl_percentile del desplazamiento en tau_sl como SL
    # P95 = conservador (raro que ruido cruce), P75 = agresivo (RR mayor)
    x_sl = float(np.percentile(x_at_tau, sl_percentile))

    # Si SL es mayor que TP1, el trade no tiene sentido
    # Ajustar SL hacia abajo para garantizar RR_MIN
    if x_tp1 > 0 and x_sl > 0:
        rr_calc = x_tp1 / x_sl
        if rr_calc < RR_MIN:
            x_sl = x_tp1 / RR_MIN

    # ── P(TP antes de SL) ────────────────────────────────────────────────
    # Fraccion de paths donde el maximo supera el SL final
    prob_tp = float(np.mean(x_abs_max_per_path >= x_sl))

    rr = x_tp1 / max(x_sl, 1e-10)

    return {
        "x_tp1_norm":  round(max(x_tp1, 0.0), 5),
        "x_tp2_norm":  round(max(x_tp2, 0.0), 5),
        "x_tp3_norm":  round(max(x_tp3, 0.0), 5),
        "x_sl_norm":   round(max(x_sl,  0.0), 5),
        "t_tp_velas":  round(t_tp,        2),
        "t_sl_velas":  round(tau_sl,       2),
        "prob_tp":     round(prob_tp,      3),
        "v0_norm":     round(v0_safe,      4),
        "rr_esperado": round(rr,           3),
    }


# ── Calculo de SL/TP con conversion a precio ─────────────────────────────────

def calcular_sl_tp_heston(
    precio_entrada  : float,
    direction       : str,    # 'LONG' | 'SHORT'
    # Parametros Heston (calibrados con heston_calibrator.py)
    kappa           : float,
    xi              : float,
    rho             : float,
    mu              : float,
    # Condicion inicial (variable de estado)
    v0_norm         : float,  # varianza normalizada actual (> 1.0 en señal)
    # Referencia del par (para conversion final)
    ATR_ref_pct     : float,  # ATR% de referencia del par
    # Opciones de simulacion
    n_paths         : int   = 500,
    seed            : int   = 42,
    sl_percentile   : int   = 95,  # percentil SL: 75=RR mayor, 95=conservador
) -> Dict:
    """
    Calcula SL y TP usando el sistema Heston normalizado.

    Flujo:
      1. Simular SDE en espacio normalizado (Euler-Maruyama)
      2. Extraer x_tp1/2/3 y x_sl de la distribucion simulada
      3. Convertir a precio absoluto SOLO al final

    Propiedades clave:
      - Mismo v0_norm + mismos params -> mismo RR para cualquier par
      - SL% = x_sl_norm * ATR_ref_pct (escala con el par)
      - Verificable: mismo seed, mismos params -> resultados identicos

    FIX Heston SL/TP -- 2026-04-05
    """
    if precio_entrada <= 0.0 or ATR_ref_pct <= 0.0:
        return _resultado_invalido(precio_entrada, direction,
                                   "precio_entrada<=0 o ATR_ref<=0")

    if direction not in ("LONG", "SHORT"):
        return _resultado_invalido(precio_entrada, direction,
                                   f"direction_invalido:{direction!r}")

    # ── Simular en espacio normalizado ────────────────────────────────────
    sim = simular_heston_normalizado(
        v0_norm       = v0_norm,
        kappa         = kappa,
        xi            = xi,
        rho           = rho,
        mu            = mu,
        n_paths       = n_paths,
        seed          = seed,
        sl_percentile = sl_percentile,
    )

    x_tp1 = sim["x_tp1_norm"]
    x_tp2 = sim["x_tp2_norm"]
    x_tp3 = sim["x_tp3_norm"]
    x_sl  = sim["x_sl_norm"]

    # ── Conversion a precio absoluto (SOLO aqui) ──────────────────────────
    # dist = x_norm * ATR_ref_pct/100 * precio_entrada
    ATR_dec  = ATR_ref_pct / 100.0
    sign     = 1.0 if direction == "LONG" else -1.0

    sl_dist  = x_sl  * ATR_dec * precio_entrada
    tp1_dist = x_tp1 * ATR_dec * precio_entrada
    tp2_dist = x_tp2 * ATR_dec * precio_entrada
    tp3_dist = x_tp3 * ATR_dec * precio_entrada

    sl_precio  = precio_entrada - sign * sl_dist
    tp1_precio = precio_entrada + sign * tp1_dist
    tp2_precio = precio_entrada + sign * tp2_dist
    tp3_precio = precio_entrada + sign * tp3_dist

    rr = x_tp1 / max(x_sl, 1e-10)

    return {
        # Precios absolutos (lo que usa el bot)
        "sl":           round(sl_precio,  4),
        "tp1":          round(tp1_precio, 4),
        "tp2":          round(tp2_precio, 4),
        "tp3":          round(tp3_precio, 4),
        # Distancias en % (sl_pct = x_sl_norm * ATR_ref_pct)
        "sl_pct":       round(x_sl  * ATR_ref_pct, 4),
        "tp1_pct":      round(x_tp1 * ATR_ref_pct, 4),
        "tp2_pct":      round(x_tp2 * ATR_ref_pct, 4),
        "tp3_pct":      round(x_tp3 * ATR_ref_pct, 4),
        # Variables normalizadas (adimensionales) -- para test y debug
        "x_sl_norm":    round(x_sl,  5),
        "x_tp1_norm":   round(x_tp1, 5),
        "x_tp2_norm":   round(x_tp2, 5),
        "x_tp3_norm":   round(x_tp3, 5),
        # Parametros del modelo
        "rr":           round(rr,               3),
        "prob_tp":      round(sim["prob_tp"],    3),
        "t_tp_velas":   round(sim["t_tp_velas"], 2),
        "v0_norm":      round(float(np.clip(v0_norm, V0_NORM_MIN, V0_NORM_MAX)), 4),
        "kappa":        round(kappa, 6),
        "modo":         "HESTON_NORM_SDE",
    }


# ── SL/TP analítico desde solución CIR ───────────────────────────────────────

def calcular_sl_tp_analitico_cir(
    v0_norm        : float,   # varianza normalizada en el momento de la señal (> 1.0)
    kappa          : float,   # velocidad de reversión (0.0476 para PAXG)
    xi             : float,   # vol-of-vol del CIR (0.481 para PAXG)
    ATR_norm       : float,   # ATR_actual / ATR_ref (adimensional)
    ATR_ref_pct    : float,   # ATR de referencia en % (0.1423 para PAXG)
    precio_entrada : float,   # precio absoluto de entrada (USDT)
    direccion      : str,     # 'LONG' | 'SHORT'
    K_SL           : float = 1.5,  # factor de cobertura del SL (1.5 = 87% confianza)
) -> Dict:
    """
    Calcula SL y TP desde la solución analítica del proceso CIR.

    Ecuación CIR:
        dv = kappa*(1-v)*dt + xi*sqrt(v)*dW

    Solución determinista (trayectoria media):
        v(t) = 1 + (v0-1) * exp(-kappa*t)

    Energía del shock:
        E(t) = v(t) - 1 = (v0-1) * exp(-kappa*t)

    Tiempo de vida media (t* = cuando E cae al 50%):
        t* = ln(2) / kappa

    Energía integrada hasta t*:
        E_integ = integral[0→t*] E(t)dt = (v0-1)/kappa * (1 - exp(-kappa*t*))
                = (v0-1) * 0.5 / kappa   [porque exp(-kappa*t*) = 0.5]

    TP normalizado (amplitud del movimiento esperado):
        x_tp1_norm = sqrt(E_integ * 0.50) * ATR_norm
        x_tp2_norm = sqrt(E_integ * 0.75) * ATR_norm
        x_tp3_norm = sqrt(E_integ * 1.00) * ATR_norm

    Ruido del CIR en [0, t*] (desviación del proceso estocástico):
        sigma_ruido = xi * sqrt(integral[0→t*] v(t)dt)
                    = xi * sqrt(E_integ + t*)

    SL normalizado:
        x_sl_norm = K_SL * sigma_ruido * ATR_norm

    Conversión a precio (SOLO al final):
        dist = x_norm * ATR_ref_pct/100 * precio_entrada

    FIX SL/TP analítico CIR -- 2026-04-05
    """
    if precio_entrada <= 0.0 or ATR_ref_pct <= 0.0:
        return _resultado_invalido(precio_entrada, direccion,
                                   "precio_entrada<=0 o ATR_ref<=0")
    if direccion not in ("LONG", "SHORT"):
        return _resultado_invalido(precio_entrada, direccion,
                                   f"direction_invalido:{direccion!r}")

    v0 = float(max(v0_norm, 1.01))      # v0 debe ser estrictamente > 1.0
    k  = float(max(kappa,   1e-4))

    # ── Espacio normalizado (adimensional) ────────────────────────────────────

    # Tiempo de vida media del shock: cuando E(t) cae al 50%
    t_star = math.log(2.0) / k

    # Energía integrada hasta t* (área bajo E(t) = (v0-1)*e^(-kt))
    # = (v0-1)/k * (1 - exp(-k*t_star)) = (v0-1) * 0.5 / k
    E_integ = (v0 - 1.0) * 0.5 / k

    # TP normalizado: amplitud proporcional a sqrt(energía integrada)
    x_tp1_norm = math.sqrt(E_integ * 0.50) * ATR_norm
    x_tp2_norm = math.sqrt(E_integ * 0.75) * ATR_norm
    x_tp3_norm = math.sqrt(E_integ * 1.00) * ATR_norm

    # Ruido del CIR en [0, t*]:
    # integral[0→t*] v(t)dt = t* + (v0-1)/k*(1-e^(-k*t*)) = t* + E_integ
    sigma_ruido = xi * math.sqrt(max(E_integ + t_star, 1e-10))

    # SL normalizado: K_SL desviaciones del ruido estocástico
    x_sl_norm = K_SL * sigma_ruido * ATR_norm

    # Garantía de RR mínimo (mismo criterio que Monte Carlo)
    RR_MIN = 1.30
    rr_nat = x_tp1_norm / max(x_sl_norm, 1e-10)
    if rr_nat < RR_MIN:
        x_sl_norm = x_tp1_norm / RR_MIN

    rr_final = x_tp1_norm / max(x_sl_norm, 1e-10)

    # ── Conversión a precio (SOLO aquí) ──────────────────────────────────────
    factor   = ATR_ref_pct / 100.0 * precio_entrada
    sl_dist  = x_sl_norm  * factor
    tp1_dist = x_tp1_norm * factor
    tp2_dist = x_tp2_norm * factor
    tp3_dist = x_tp3_norm * factor

    sign = 1.0 if direccion == "LONG" else -1.0
    sl_precio  = precio_entrada - sign * sl_dist
    tp1_precio = precio_entrada + sign * tp1_dist
    tp2_precio = precio_entrada + sign * tp2_dist
    tp3_precio = precio_entrada + sign * tp3_dist

    # prob_tp estimado: P(ruido no cruza SL en [0, t*])
    # Aproximación normal: Phi(K_SL) para la cola de un solo lado
    # Para K_SL=1.5 → 0.933; se usa como proxy de prob_tp
    import math as _m
    prob_tp_est = round(0.5 * (1.0 + _m.erf(K_SL / _m.sqrt(2.0))), 3)

    return {
        # Precios absolutos (compatibles con pipeline)
        "sl":           round(sl_precio,  4),
        "tp1":          round(tp1_precio, 4),
        "tp2":          round(tp2_precio, 4),
        "tp3":          round(tp3_precio, 4),
        # Distancias en % (sl_pct = x_sl_norm * ATR_ref_pct)
        "sl_pct":       round(x_sl_norm  * ATR_ref_pct, 4),
        "tp1_pct":      round(x_tp1_norm * ATR_ref_pct, 4),
        "tp2_pct":      round(x_tp2_norm * ATR_ref_pct, 4),
        "tp3_pct":      round(x_tp3_norm * ATR_ref_pct, 4),
        # Variables normalizadas (para logging/debug)
        "x_sl_norm":    round(x_sl_norm,  4),
        "x_tp1_norm":   round(x_tp1_norm, 4),
        "x_tp2_norm":   round(x_tp2_norm, 4),
        "x_tp3_norm":   round(x_tp3_norm, 4),
        # Compatibilidad con calcular_sl_tp_heston
        "rr":           round(rr_final,     3),
        "rr_esperado":  round(rr_final,     3),
        "prob_tp":      prob_tp_est,
        "v0_norm":      round(v0,           3),
        "kappa":        round(k,            6),
        # Específico del método analítico
        "t_star_velas": round(t_star,       1),
        "E_integrada":  round(E_integ,      4),
        "sigma_ruido":  round(sigma_ruido,  4),
        "modo":         "CIR_ANALITICO",
    }


# ── Fallback ──────────────────────────────────────────────────────────────────

def _resultado_invalido(precio: float, direction: str, motivo: str) -> Dict:
    """Resultado nulo cuando los parametros de entrada son invalidos."""
    return {
        "sl":       0.0, "tp1":      0.0,
        "tp2":      0.0, "tp3":      0.0,
        "sl_pct":   0.0, "tp1_pct":  0.0,
        "tp2_pct":  0.0, "tp3_pct":  0.0,
        "x_sl_norm":  0.0, "x_tp1_norm": 0.0,
        "x_tp2_norm": 0.0, "x_tp3_norm": 0.0,
        "rr":       0.0, "prob_tp":  0.0,
        "t_tp_velas": 0.0, "v0_norm": 0.0,
        "kappa":    0.0, "modo":    f"invalido:{motivo}",
    }
