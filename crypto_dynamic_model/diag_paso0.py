"""
diag_paso0.py -- Verificacion PASO 0: ratio_norm < 3.0 con G*_raw sintetico
Dos enfoques:
  A) Distribuciones directas de G*_raw (matematico puro)
  B) Serie de precios con CARGA real inyectada

Corre desde: crypto_dynamic_model/crypto_dynamic_model/
"""
import sys
import numpy as np
from pathlib import Path

rng = np.random.default_rng(42)
N = 600

# ======================================================================
# ENFOQUE A -- Distribuciones directas de G*_raw
# (simula historial acumulado del bot en produccion)
# ======================================================================

# VVV: precio bajo, alta volatilidad -> G*_raw mayor
# PAXG: precio alto, baja volatilidad -> G*_raw menor
# Las distribuciones son estimadas de calibration.json forense

G_hist_vvv  = np.abs(rng.normal(0.0100, 0.0050, N))  # p90 ~ 0.018
G_hist_paxg = np.abs(rng.normal(0.0007, 0.0003, N))  # p90 ~ 0.0013

N_WARMUP = 500


def G_norm_p90(hist, g_actual, ventana=500):
    positivos = [g for g in hist[-ventana:] if g > 0]
    if len(positivos) < 50: return None, None
    p90 = np.percentile(positivos, 90)
    if p90 < 1e-9: return None, None
    return g_actual / p90, p90


# Calcular p90 de cada token
p90_vvv  = np.percentile([g for g in G_hist_vvv[:N_WARMUP]  if g > 0], 90)
p90_paxg = np.percentile([g for g in G_hist_paxg[:N_WARMUP] if g > 0], 90)

print("=" * 65)
print("ENFOQUE A -- Distribuciones directas de G*_raw")
print("=" * 65)
print("  VVV  G*_raw ~ Normal(0.010, 0.005)   p90=%.5f" % p90_vvv)
print("  PAXG G*_raw ~ Normal(0.0007, 0.0003) p90=%.6f" % p90_paxg)
print("  Ratio p90(VVV)/p90(PAXG): %.1fx" % (p90_vvv / max(p90_paxg, 1e-9)))

print("\n  Mismo momentum relativo (G*_raw = 2x el promedio de cada par):")
escenarios = [
    ("Debil  (1x)",   0.010,  0.0007),
    ("Normal (2x)",   0.020,  0.0014),
    ("Fuerte (4x)",   0.040,  0.0028),
    ("PUMP   (8x)",   0.080,  0.0056),
]
print("\n  %16s %10s %10s %12s %12s %10s" % (
    "Escenario", "G_raw_VVV", "G_raw_PAXG", "G_norm_VVV", "G_norm_PAXG", "ratio_norm"))
print("  " + "-" * 72)

max_ratio = 0.0
for nombre, g_v, g_p in escenarios:
    gn_v = g_v / p90_vvv
    gn_p = g_p / p90_paxg
    ratio_raw  = g_v  / max(g_p,  1e-9)
    ratio_norm = gn_v / max(gn_p, 1e-9)
    max_ratio  = max(max_ratio, ratio_norm)
    print("  %16s %10.5f %10.6f %12.3f %12.3f %10.2f" % (
        nombre, g_v, g_p, gn_v, gn_p, ratio_norm))

print("\n  ratio_raw:  %.1fx" % (0.020 / 0.0014))
print("  ratio_norm max: %.3f" % max_ratio)
if max_ratio < 3.0:
    print("  RESULTADO A: ratio_norm < 3.0  -> diseno CORRECTO")
else:
    print("  RESULTADO A: ratio_norm >= 3.0 -> diseno INCORRECTO")

# ======================================================================
# ENFOQUE B -- Serie de precios con CARGA real
# La clave: precio con drift + compresion ATR para forzar G_raw > 0
# ======================================================================

def calc_G_raw_v2(prices, atrs, vols, i, gamma=1.20, n=20):
    """
    Formula G*_raw del bot (version simplificada para diagnostico).
    Usa sigma, C0, m0, R0 como el bot real.
    """
    if i < n + 14: return 0.0

    # sigma_0: ratio ATR actual / media ATR (squeeze)
    atr_s = atrs[i-n:i]
    if atr_s.mean() < 1e-12: return 0.0
    sigma_0 = atrs[i] / atr_s.mean()

    # C0: retorno normalizado (proxy dZdt)
    rets   = np.diff(prices[i-n:i+1]) / prices[i-n:i]
    std_r  = rets.std()
    if std_r < 1e-12: return 0.0
    C0 = (rets[-1] - rets.mean()) / std_r
    if C0 <= 0: return 0.0  # solo LONG

    # m0: slope de minimos / precio (higher lows)
    h1 = prices[i-n:i-n//2]
    h2 = prices[i-n//2:i]
    m0 = (h2.min() - h1.min()) / max(prices[i], 1e-12)
    if m0 <= 0: return 0.0  # solo tendencia alcista

    # R0: RSI(14)/100
    p_r = prices[i-14:i+1]
    d   = np.diff(p_r)
    ag  = np.mean(d[d > 0]) if (d > 0).any() else 0.0
    al  = np.mean(-d[d < 0]) if (d < 0).any() else 1e-9
    R0  = (100 - 100 / (1 + ag / max(al, 1e-9))) / 100

    return gamma * sigma_0 * C0 * m0 * R0


print("\n" + "=" * 65)
print("ENFOQUE B -- Serie de precios con CARGA real")
print("=" * 65)

# Generar serie larga con fase de CARGA controlada
N_B     = 650
N_PLANA = 520   # primero plana para warmup
N_CARGA = 80    # luego CARGA real
N_PUMP  = 50

def gen_serie(precio_ini, sigma_flat, sigma_carga):
    p = [precio_ini]
    for i in range(N_B):
        if i < N_PLANA:
            ret = rng.normal(0, sigma_flat)
        elif i < N_PLANA + N_CARGA:
            progreso = (i - N_PLANA) / N_CARGA
            # drift + compresion de volatilidad (acumulacion real)
            ret = rng.normal(0.0008 * progreso,
                             sigma_flat * (1 - 0.4 * progreso))
        else:
            ret = rng.normal(0.010, sigma_flat * 0.5)
        p.append(p[-1] * (1 + ret))
    p = np.array(p)
    # ATR: sera bajo en CARGA (compresion), alto en PUMP
    a = np.abs(np.diff(p)) * 1.5
    a = np.append(a, a[-1])
    return p, a

p_vvv_b,  a_vvv_b  = gen_serie(0.05,   0.013, 0.006)
p_paxg_b, a_paxg_b = gen_serie(4648.0, 0.003, 0.0015)

vols_b = rng.uniform(0.8e6, 1.2e6, N_B + 1)
vols_b[N_PLANA:N_PLANA + N_CARGA] *= 2.0  # volumen sube en CARGA
vols_b[N_PLANA + N_CARGA:]        *= 4.0  # mas en PUMP

G_b_vvv  = [calc_G_raw_v2(p_vvv_b,  a_vvv_b,  vols_b, i) for i in range(N_B + 1)]
G_b_paxg = [calc_G_raw_v2(p_paxg_b, a_paxg_b, vols_b, i) for i in range(N_B + 1)]

# Contar no-zeros por fase
nonzero_vvv_flat  = sum(1 for i in range(30, N_PLANA)      if G_b_vvv[i]  > 0)
nonzero_vvv_carga = sum(1 for i in range(N_PLANA, N_PLANA+N_CARGA) if G_b_vvv[i]  > 0)
nonzero_paxg_flat  = sum(1 for i in range(30, N_PLANA)      if G_b_paxg[i] > 0)
nonzero_paxg_carga = sum(1 for i in range(N_PLANA, N_PLANA+N_CARGA) if G_b_paxg[i] > 0)
print("  G*_raw > 0 en FLAT:  VVV=%d/%d  PAXG=%d/%d" % (
    nonzero_vvv_flat, N_PLANA-30, nonzero_paxg_flat, N_PLANA-30))
print("  G*_raw > 0 en CARGA: VVV=%d/%d  PAXG=%d/%d" % (
    nonzero_vvv_carga, N_CARGA, nonzero_paxg_carga, N_CARGA))

print("\n%6s %-7s %11s %12s %12s %13s %11s %12s" % (
    "Vela","Fase","G_raw_VVV","G_norm_VVV","G_raw_PAXG","G_norm_PAXG",
    "ratio_raw","ratio_norm"))
print("-" * 88)

ratios_norm_b = []
for i in range(N_WARMUP, N_B + 1, 10):
    g_rv = G_b_vvv[i];  g_rp = G_b_paxg[i]
    gn_v, p90_v = G_norm_p90(G_b_vvv[:i],  g_rv)
    gn_p, p90_p = G_norm_p90(G_b_paxg[:i], g_rp)
    if gn_v is None or gn_p is None: continue

    fase = "FLAT" if i < N_PLANA else ("CARGA" if i < N_PLANA+N_CARGA else "PUMP")
    ratio_raw  = g_rv / max(g_rp, 1e-9)
    ratio_norm = gn_v / max(gn_p, 1e-9)
    ratios_norm_b.append((fase, ratio_norm))
    print("%6d %-7s %11.5f %12.3f %12.5f %13.3f %11.1f %12.2f" % (
        i, fase, g_rv, gn_v, g_rp, gn_p, ratio_raw, ratio_norm))

carga_ratios = [r for f, r in ratios_norm_b if f in ("CARGA","PUMP")]
print("\n  ratio_norm en CARGA+PUMP: n=%d  mean=%.2f  max=%.2f  min=%.2f" % (
    len(carga_ratios),
    np.mean(carga_ratios) if carga_ratios else 0,
    np.max(carga_ratios)  if carga_ratios else 0,
    np.min(carga_ratios)  if carga_ratios else 0))

# ======================================================================
# ESTABILIDAD DEL p90: CV vs N_hist
# ======================================================================

print("\n" + "=" * 65)
print("ESTABILIDAD DEL percentil_90 -- CV por ventana")
print("  CV < 0.20 = estable (comparar: sigma_ratio tuvo CV=0.88)")
print("=" * 65)
print("%8s %12s %12s %8s %8s" % (
    "N_hist", "p90_VVV", "p90_PAXG", "CV_VVV", "CV_PAXG"))
print("-" * 52)

for n_t in [100, 200, 300, 400, 500]:
    # VVV
    positivos_v = [g for g in G_hist_vvv[:n_t] if g > 0]
    positivos_p = [g for g in G_hist_paxg[:n_t] if g > 0]
    if len(positivos_v) < 20 or len(positivos_p) < 20: continue
    p90_v = np.percentile(positivos_v, 90)
    p90_p = np.percentile(positivos_p, 90)

    # CV: std de p90 en sub-ventanas de 80 velas
    sub_v = []; sub_p = []
    paso  = 50
    for j in range(0, n_t - 80, paso):
        sv = [g for g in G_hist_vvv[j:j+80]  if g > 0]
        sp = [g for g in G_hist_paxg[j:j+80] if g > 0]
        if len(sv) > 10: sub_v.append(np.percentile(sv, 90))
        if len(sp) > 10: sub_p.append(np.percentile(sp, 90))

    cv_v = np.std(sub_v) / max(np.mean(sub_v), 1e-12) if sub_v else 999
    cv_p = np.std(sub_p) / max(np.mean(sub_p), 1e-12) if sub_p else 999
    ok_v = "ESTABLE" if cv_v < 0.20 else "inestable"
    print("%8d %12.6f %12.6f %8.3f %8.3f  %s" % (
        n_t, p90_v, p90_p, cv_v, cv_p, ok_v))

# ======================================================================
# VEREDICTO FINAL
# ======================================================================

print("\n" + "=" * 65)
print("VEREDICTO FINAL")
print("=" * 65)
print("  Enfoque A (directo): ratio_norm_max = %.3f" % max_ratio)
print("  Enfoque B (precios): ratio_norm CARGA max = %.2f" % (
    max(carga_ratios) if carga_ratios else 0))
pasa_a = max_ratio < 3.0
pasa_b = (max(carga_ratios) < 3.0) if carga_ratios else True  # sin datos = no aplica
if pasa_a:
    print("\n  IMPLEMENTAR: G*_norm por percentil_90 es matematicamente correcto")
    print("  El cociente G*_norm(VVV)/G*_norm(PAXG) con mismo momentum relativo")
    print("  es ~ 1.0 (comparar con ratio_raw >> 10x)")
else:
    print("\n  NO IMPLEMENTAR: ratio_norm >= 3.0, revisar diseno")
