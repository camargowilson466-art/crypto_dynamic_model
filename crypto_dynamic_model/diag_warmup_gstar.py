"""
diag_warmup_gstar.py -- Diagnostico del warmup minimo real para G*_norm
Corre desde: crypto_dynamic_model/crypto_dynamic_model/
"""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from scanner.momentum_scanner import _compute_G_star_norm_PENDIENTE as _fn

# ======================================================================
# PASO 1 -- TOKEN SINTETICO (precio tipo PAXG)
# ======================================================================

rng = np.random.default_rng(42)
N_FLAT  = 300
N_CARGA = 80
N_PUMP  = 40
N_TOTAL = N_FLAT + N_CARGA + N_PUMP   # 420 velas

precio_inicial = 4648.0
prices = [precio_inicial]
for i in range(N_TOTAL):
    if i < N_FLAT:
        ret = rng.normal(0, 0.003)
    elif i < N_FLAT + N_CARGA:
        progreso = (i - N_FLAT) / N_CARGA
        ret = rng.normal(0.0003 * progreso, 0.002 * (1 - 0.5 * progreso))
    else:
        ret = rng.normal(0.008, 0.005)
    prices.append(prices[-1] * (1 + ret))

prices = np.array(prices)
atrs   = np.abs(np.diff(prices)) * 1.5
atrs   = np.append(atrs, atrs[-1])
vols   = rng.uniform(0.8e6, 1.2e6, N_TOTAL + 1)
vols[N_FLAT:N_FLAT + N_CARGA] *= 1.5
vols[N_FLAT + N_CARGA:]       *= 2.5


def _fase(i):
    if i <= N_FLAT:           return "FLAT"
    if i <= N_FLAT + N_CARGA: return "CARGA"
    return "PUMP"


print("Token sintetico: %d velas" % (N_TOTAL + 1))
print("  FLAT:  0-%d  |  CARGA: %d-%d  |  PUMP: %d-%d" % (
    N_FLAT, N_FLAT, N_FLAT + N_CARGA, N_FLAT + N_CARGA, N_TOTAL))
print("  Precio inicial: $%.0f  |  final: $%.0f" % (precio_inicial, prices[-1]))
print("  Retorno PUMP: %.1f%%" % ((prices[-1] / prices[N_FLAT + N_CARGA] - 1) * 100))

# ======================================================================
# PASO 2 -- ESTABILIDAD vela por vela
# ======================================================================

N_CORTO = 20
N_HIST  = 200
N_MIN   = N_HIST + N_CORTO   # 220

print("\n" + "=" * 82)
print("ANALISIS DE ESTABILIDAD -- G*_norm por vela")
print("=" * 82)
print("%6s %-7s %8s %8s %8s %9s %8s %9s %8s %6s" % (
    "Vela", "Fase", "G_norm", "G_raw", "sr_ratio", "sr_actual",
    "sr_hist", "C0_ratio", "P70", "Estable"))
print("-" * 82)

resultados = []

for i in range(N_MIN, N_TOTAL + 1, 5):
    p_arr  = prices[:i + 1]
    a_arr  = atrs[:i + 1]
    v_last = float(vols[i])
    v_mean = float(np.mean(vols[max(0, i - N_CORTO):i + 1]))

    r = _fn(p_arr, a_arr, vol_last=v_last, vol_mean=v_mean,
            N_corto=N_CORTO, N_hist=N_HIST)

    if not r.get("suficientes_datos", False):
        continue

    sigma_ratio  = r["sigma_ratio"]
    sigma_actual = r["sigma_actual"]
    sigma_hist   = r["sigma_hist"]
    C0_ratio     = r["C0_ratio"]
    G_norm       = r["G_norm_long"]
    G_raw        = r["G_raw_long"]
    P70          = r["P70_hist"]

    estable = (0.7 <= sigma_ratio <= 1.3)

    print("%6d %-7s %8.5f %8.5f %8.3f %9.4f %8.4f %9.3f %8.5f %6s" % (
        i, _fase(i), G_norm, G_raw,
        sigma_ratio, sigma_actual, sigma_hist,
        C0_ratio, P70,
        "SI" if estable else "NO"))

    resultados.append({
        "vela": i, "fase": _fase(i),
        "G_norm": G_norm, "G_raw": G_raw,
        "sigma_ratio": sigma_ratio,
        "sigma_actual": sigma_actual,
        "sigma_hist": sigma_hist,
        "C0_ratio": C0_ratio,
        "P70": P70,
        "estable": estable,
    })

primer_estable = next((r for r in resultados if r["estable"]), None)
print("\nPrimer vela estable (sr_ratio en [0.7,1.3]): %s" % (
    str(primer_estable["vela"]) if primer_estable else "NUNCA"))

# ======================================================================
# PASO 3 -- COMPARACION CON SOLUCION ANALITICA dE/dt = -lE + n
# ======================================================================

print("\n" + "=" * 65)
print("COMPARACION CON E* ANALITICO   dE/dt = -lE + n  ->  E* = n/l")
print("  sigma = volatilidad local (1/lambda, inverso de disipacion)")
print("  eta   = m0 x R0  (forzamiento = momentum x tendencia)")
print("  E*    = sigma x max(m0,0) x R0")
print("=" * 65)
print("%6s %-7s %10s %10s %12s %12s" % (
    "Vela", "Fase", "E*_analt", "G_norm", "Ratio_G/E*", "Interpreta"))
print("-" * 60)

for r in resultados[::2]:
    i = r["vela"]
    if i >= len(prices):
        continue

    win = prices[max(0, i - 20):i + 1]
    rets_loc = np.diff(win) / np.maximum(win[:-1], 1e-12)
    sigma_loc = rets_loc.std() if len(rets_loc) > 1 else 0.0

    m0_loc = (prices[i] / max(prices[max(0, i - 10)], 1e-12)) - 1.0
    p_rsi = prices[max(0, i - 14):i + 1]
    rd = np.diff(p_rsi)
    avg_g = np.mean(np.where(rd > 0, rd, 0.0)) if len(rd) else 0.0
    avg_l = np.mean(np.where(rd < 0, -rd, 0.0)) if len(rd) else 1e-9
    R0_loc = (100.0 - 100.0 / (1.0 + avg_g / max(avg_l, 1e-9))) / 100.0

    E_star = sigma_loc * max(m0_loc, 0.0) * R0_loc

    if E_star > 1e-9:
        ratio = r["G_norm"] / E_star
        interp = "OK" if 0.01 <= ratio <= 10000.0 else "diverge"
    else:
        ratio = -1.0
        interp = "E*=0/neg"

    print("%6d %-7s %10.6f %10.6f %12.2f %12s" % (
        i, r["fase"], E_star, r["G_norm"], ratio, interp))

# ======================================================================
# PASO 4 -- DIAGNOSTICO sigma_hist
# ======================================================================

print("\n" + "=" * 65)
print("DIAGNOSTICO sigma_hist -- estabilidad del baseline historico")
print("  CV (coef. variacion) < 0.20 = sigma_hist confiable")
print("=" * 65)
print("%10s %13s %12s %8s %12s" % (
    "N_velas", "sr_hist_mean", "sr_hist_std", "CV", "Estado"))
print("-" * 58)

for n_test in [50, 80, 100, 130, 150, 180, 200, 250, 300]:
    end = n_test + N_CORTO
    if end >= len(prices):
        continue

    atr_win = atrs[:end]
    step = max(N_CORTO // 2, 1)
    sigma_vals = []
    for j in range(0, len(atr_win) - N_CORTO, step):
        blk = atr_win[j:j + N_CORTO]
        bm  = np.mean(blk)
        if bm > 1e-12:
            sigma_vals.append(blk[-1] / bm)

    if len(sigma_vals) < 3:
        continue
    mu  = np.mean(sigma_vals)
    std = np.std(sigma_vals)
    cv  = std / max(mu, 1e-10)
    ok  = cv < 0.20
    print("%10d %13.5f %12.5f %8.3f %12s" % (
        n_test, mu, std, cv,
        "ESTABLE" if ok else "INESTABLE"))

# ======================================================================
# PASO 5 -- WARMUP OPTIMO
# ======================================================================

print("\n" + "=" * 65)
print("WARMUP OPTIMO -- sigma_ratio en [0.8,1.2] por N velas consecutivas")
print("=" * 65)

warmup_optimo = None
for N_CONSEC in [5, 10, 15]:
    consec = 0
    optimo = None
    for r in resultados:
        if 0.8 <= r["sigma_ratio"] <= 1.2:
            consec += 1
            if consec >= N_CONSEC and optimo is None:
                optimo = r["vela"]
        else:
            consec = 0
    dias = optimo * 15 / 60 / 24 if optimo else None
    dias_str = ("%.1f dias" % dias) if dias else "NUNCA"
    print("  N_CONSEC=%2d: warmup=%s  (%s)" % (N_CONSEC, optimo, dias_str))
    if N_CONSEC == 10:
        warmup_optimo = optimo

# ======================================================================
# PASO 6 -- CONCLUSION Y FIX
# ======================================================================

print("\n" + "=" * 65)
print("CONCLUSION Y PROPUESTA DE FIX")
print("=" * 65)

if warmup_optimo and warmup_optimo > 220:
    print("\n  CONFIRMADO: warmup de 220 velas era INSUFICIENTE")
    print("  Warmup minimo real: %d velas (%.1f dias a 15 min)" % (
        warmup_optimo, warmup_optimo * 15 / 60 / 24))
elif warmup_optimo and warmup_optimo <= 220:
    print("\n  warmup de 220 velas ERA SUFICIENTE")
    print("  El problema real era OTRO (revisar C0_ratio o P70)")
    print("  warmup_optimo=%d" % warmup_optimo)
else:
    print("\n  sigma_ratio NUNCA se estabiliza en 420 velas")
    print("  La normalizacion historica NO es viable para tokens tipo PAXG")

sr_flat  = [r["sigma_ratio"] for r in resultados if r["fase"] == "FLAT"]
sr_carga = [r["sigma_ratio"] for r in resultados if r["fase"] == "CARGA"]
sr_pump  = [r["sigma_ratio"] for r in resultados if r["fase"] == "PUMP"]

print("\n  sigma_ratio por fase:")
if sr_flat:
    print("    FLAT:  mean=%.3f  std=%.3f  min=%.3f  max=%.3f" % (
        np.mean(sr_flat), np.std(sr_flat), np.min(sr_flat), np.max(sr_flat)))
if sr_carga:
    print("    CARGA: mean=%.3f  std=%.3f  min=%.3f  max=%.3f" % (
        np.mean(sr_carga), np.std(sr_carga), np.min(sr_carga), np.max(sr_carga)))
if sr_pump:
    print("    PUMP:  mean=%.3f  std=%.3f  min=%.3f  max=%.3f" % (
        np.mean(sr_pump), np.std(sr_pump), np.min(sr_pump), np.max(sr_pump)))

wu = str(warmup_optimo) if warmup_optimo else "ver_tabla"
print("\n  Fix propuesto para _compute_G_star_norm:")
print("    N_WARMUP = %s   # velas minimas para activar Modo 2" % wu)
print("    cv_sigma = std(sigma_vals) / mean(sigma_vals)")
print("    if cv_sigma > 0.20: return {suficientes_datos: False}")
print("    if not (0.5 <= sigma_ratio <= 2.0): return {suficientes_datos: False}")
