"""
calibrar_heston_de.py
=====================
Calibracion matematica de los parametros Heston normalizados para PAXG
usando Evolucion Diferencial (differential_evolution de scipy).

Objetivo: encontrar kappa, xi, rho, mu que minimizan la distancia entre
los momentos del proceso simulado y los momentos del mercado real.

Loss function: matching de momentos en espacio normalizado
  - v_norm: media, std, p90, p99, autocorrelacion lag-1
  - x_norm: std, p90, autocorrelacion lag-1
  - Cross-correlacion rho(dx, dv)

Uso:
    python calibrar_heston_de.py
    python calibrar_heston_de.py --symbol XAGUSDT
    python calibrar_heston_de.py --symbol PAXGUSDT --maxiter 300 --popsize 20

Resultado: actualiza calibration.json seccion heston_oscillator.<symbol>

FIX calibracion matematica Heston -- 2026-04-05
"""
from __future__ import annotations

import argparse
import json
import sys
import os
from pathlib import Path

import numpy as np

# Agregar directorio raiz al path
_ROOT = Path(__file__).parent
sys.path.insert(0, str(_ROOT))


# ── Configuracion ──────────────────────────────────────────────────────────────

N_PATHS    = 300    # trayectorias Monte Carlo por evaluacion (balance vel/precision)
VENTANA_V  = 20     # velas rolling var para v_norm
V_REF_W    = 500    # velas para referencia mediana de varianza
EQ_W       = 96     # velas media movil para P_eq (x_norm)
EPSILON    = 1e-10

# Pesos de la loss function (ajustables)
PESOS = {
    "v_mean":    1.0,
    "v_std":     2.0,   # std es el mas informativo para xi
    "v_p90":     2.0,   # tail importante para umbral_senal
    "v_p99":     1.0,
    "v_acf1":    1.5,   # autocorrelacion captura kappa
    "x_std":     1.0,
    "x_p90":     1.0,
    "x_acf1":    1.0,
    "rho_dxdv":  2.0,   # correlacion cruzada captura rho
}

# Bounds para differential_evolution
BOUNDS = [
    (0.010, 0.500),   # kappa: tasa de reversion de v_norm
    (0.050, 2.000),   # xi:    vol de vol normalizada
    (-0.95, 0.95 ),   # rho:   correlacion precio-vol
    (-0.10, 0.10 ),   # mu:    drift del precio
]


# ── Carga y preparacion de datos reales ───────────────────────────────────────

def cargar_datos_reales(symbol: str, dias: int = 180):
    """Carga OHLCV del MarketStore y computa x_norm, v_norm."""
    from data.market_store import get_store

    store = get_store()
    df    = store.get_klines(symbol, "15m", dias=dias)

    if df is None or len(df) < V_REF_W + EQ_W:
        raise ValueError(
            f"{symbol}: datos insuficientes "
            f"({len(df) if df is not None else 0} velas, "
            f"minimo {V_REF_W + EQ_W})"
        )

    # v_norm = varianza rolling / mediana varianza referencia
    retornos = df["close"].pct_change()
    v_actual = retornos.rolling(VENTANA_V).var() * 10_000
    v_ref    = v_actual.rolling(V_REF_W, min_periods=100).median()
    v_norm   = (v_actual / (v_ref + EPSILON)).fillna(1.0)

    # ATR_ref_pct: mediana de (high-low)/close * 100
    atr_pct    = (df["high"] - df["low"]) / df["close"] * 100.0
    ATR_ref_pct = float(atr_pct.median())

    # x_norm = (P - P_eq) / (P_eq * ATR_ref/100)
    P_eq   = df["close"].rolling(EQ_W, min_periods=20).mean()
    x_norm = (df["close"] - P_eq) / (P_eq * ATR_ref_pct / 100.0 + EPSILON)
    x_norm = x_norm.fillna(0.0)

    # Dropear NaN del inicio (warmup rolling)
    idx_ok = V_REF_W + VENTANA_V
    v_real = v_norm.values[idx_ok:].astype(np.float64)
    x_real = x_norm.values[idx_ok:].astype(np.float64)

    # Clip v_norm a rango razonable (evitar outliers extremos en loss)
    v_real = np.clip(v_real, 0.0, 100.0)

    print(f"\n{symbol} -- Datos cargados:")
    print(f"  Total velas:     {len(df)}")
    print(f"  Velas para fit:  {len(v_real)}")
    print(f"  ATR_ref_pct:     {ATR_ref_pct:.4f}%")
    print(f"  v_norm: media={v_real.mean():.3f}  std={v_real.std():.3f}  "
          f"p90={np.percentile(v_real, 90):.3f}  p99={np.percentile(v_real, 99):.3f}")
    print(f"  x_norm: std={x_real.std():.3f}  "
          f"p90={np.percentile(np.abs(x_real), 90):.3f}")

    return x_real, v_real, ATR_ref_pct


# ── Momentos empiricos de una serie ───────────────────────────────────────────

def _momentos(v: np.ndarray, x: np.ndarray):
    """Calcula los momentos objetivo desde datos reales."""
    # ACF lag-1 robusto
    def acf1(s):
        if len(s) < 3:
            return 0.0
        s = s - s.mean()
        return float(np.corrcoef(s[:-1], s[1:])[0, 1])

    dx = np.diff(x)
    dv = np.diff(v)

    # Cross-correlacion rho(dx, dv) -- captura el parametro rho
    if len(dx) >= 10:
        rho_emp = float(np.corrcoef(dx, dv)[0, 1])
        if np.isnan(rho_emp):
            rho_emp = 0.0
    else:
        rho_emp = 0.0

    return {
        "v_mean":   float(v.mean()),
        "v_std":    float(v.std()),
        "v_p90":    float(np.percentile(v, 90)),
        "v_p99":    float(np.percentile(v, 99)),
        "v_acf1":   acf1(v),
        "x_std":    float(x.std()),
        "x_p90":    float(np.percentile(np.abs(x), 90)),
        "x_acf1":   acf1(x),
        "rho_dxdv": rho_emp,
    }


# ── Simulacion Heston vectorizada ─────────────────────────────────────────────

def _simular_heston(
    kappa: float, xi: float, rho: float, mu: float,
    T: int, n_paths: int, seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Simula n_paths trayectorias Heston normalizadas de longitud T.
    dt = 1 vela (15 min).

    Retorna (v_sim, x_sim): arrays shape (T,) con las medias de trayectorias.
    """
    rng = np.random.default_rng(seed)

    # Arrays shape (n_paths, T)
    v = np.ones((n_paths, T), dtype=np.float64)
    x = np.zeros((n_paths, T), dtype=np.float64)

    # Ruidos correlados: W2 = rho*W1 + sqrt(1-rho^2)*Z
    sqrt_1mr2 = np.sqrt(max(1.0 - rho ** 2, 0.0))

    v_cur = np.ones(n_paths, dtype=np.float64)
    x_cur = np.zeros(n_paths, dtype=np.float64)

    dt     = 1.0   # 1 vela
    kappa1 = kappa * dt
    mu_dt  = mu * dt

    for t in range(T):
        v[:, t] = v_cur
        x[:, t] = x_cur

        W1   = rng.standard_normal(n_paths)
        Z    = rng.standard_normal(n_paths)
        W2   = rho * W1 + sqrt_1mr2 * Z

        sv   = np.sqrt(np.maximum(v_cur, 0.0))

        # Euler-Maruyama para x_norm
        x_new = x_cur + mu_dt * x_cur + sv * W1
        # Euler-Maruyama para v_norm (reversion a 1.0)
        v_new = v_cur + kappa1 * (1.0 - v_cur) + xi * sv * W2
        # Reflexion en 0 (Feller puede violarse para PAXG)
        v_new = np.abs(v_new)

        v_cur = v_new
        x_cur = x_new

    # Promediar sobre trayectorias para obtener la distribucion estacionaria
    # (no la trayectoria media, sino los momentos de la distribucion marginal)
    v_all = v.ravel()   # shape (n_paths*T,) -- muestra de la distribucion
    x_all = x.ravel()

    return v_all, x_all


# ── Funcion de loss ────────────────────────────────────────────────────────────

def _make_loss(x_real: np.ndarray, v_real: np.ndarray, n_paths: int):
    """
    Crea la loss function para differential_evolution.

    La comparacion es entre los MOMENTOS de la distribucion real y simulada,
    no entre las trayectorias punto a punto (que son estocasticas e incomparables).
    """
    T_sim    = min(len(v_real), 2000)   # limitar T para velocidad
    mom_real = _momentos(v_real[:T_sim], x_real[:T_sim])

    _seed_counter = [0]

    def loss(params):
        kappa, xi, rho, mu = params
        _seed_counter[0] += 1

        v_sim, x_sim = _simular_heston(
            kappa, xi, rho, mu,
            T=T_sim, n_paths=n_paths,
            seed=_seed_counter[0] % 1000,
        )
        v_sim = np.clip(v_sim, 0.0, 200.0)

        mom_sim = _momentos(v_sim, x_sim)

        total = 0.0
        for key, peso in PESOS.items():
            real_val = mom_real[key]
            sim_val  = mom_sim[key]
            # Error relativo (robusta a diferencias de escala)
            denom = max(abs(real_val), 0.1)
            err   = (sim_val - real_val) ** 2 / (denom ** 2)
            total += peso * err

        return total

    return loss, mom_real


# ── Calibracion principal ──────────────────────────────────────────────────────

def calibrar_heston_de(
    symbol:   str = "PAXGUSDT",
    dias:     int = 180,
    maxiter:  int = 200,
    popsize:  int = 15,
    n_paths:  int = N_PATHS,
    verbose:  bool = True,
) -> dict:
    """
    Calibra kappa, xi, rho, mu con differential_evolution.

    Retorna dict con todos los parametros calibrados.
    """
    from scipy.optimize import differential_evolution

    print(f"\n{'='*60}")
    print(f"  Calibracion Heston (differential_evolution) -- {symbol}")
    print(f"{'='*60}")

    # Paso 1: cargar datos reales
    x_real, v_real, ATR_ref_pct = cargar_datos_reales(symbol, dias=dias)

    # Paso 2: construir loss function
    loss_fn, mom_real = _make_loss(x_real, v_real, n_paths=n_paths)

    print(f"\n  Momentos reales ({symbol}):")
    for k, v in mom_real.items():
        print(f"    {k:12s} = {v:.4f}")

    print(f"\n  Iniciando differential_evolution...")
    print(f"  maxiter={maxiter}  popsize={popsize}  n_paths={n_paths}")
    print(f"  Evaluaciones max: ~{maxiter * popsize * len(BOUNDS) * 2}")

    # Paso 3: optimizar
    resultado = differential_evolution(
        loss_fn,
        bounds   = BOUNDS,
        maxiter  = maxiter,
        popsize  = popsize,
        tol      = 1e-6,
        seed     = 42,
        workers  = 1,      # Windows: multiprocessing problematico con lambdas
        disp     = verbose,
        polish   = True,   # refinamiento Nelder-Mead al final
        mutation = (0.5, 1.0),
        recombination = 0.7,
    )

    kappa_opt, xi_opt, rho_opt, mu_opt = resultado.x
    loss_final = resultado.fun

    print(f"\n  Optimizacion terminada en {resultado.nit} iteraciones")
    print(f"  Convergencia: {'SI' if resultado.success else 'NO'}")
    print(f"  Loss final:   {loss_final:.6f}")

    # Paso 4: calcular estadisticas v_norm con parametros optimos
    v_opt, x_opt = _simular_heston(
        kappa_opt, xi_opt, rho_opt, mu_opt,
        T=min(len(v_real), 2000),
        n_paths=1000,   # mas paths para estadisticas finales
        seed=999,
    )
    v_opt = np.clip(v_opt, 0.0, 200.0)

    v_p90_opt = float(np.percentile(v_opt, 90))
    v_p99_opt = float(np.percentile(v_opt, 99))
    v_max_opt = float(np.percentile(v_opt, 99.9))  # usar p99.9 en lugar de max (mas estable)

    umbral_senal = round(v_p90_opt * 3.0, 2)
    feller_ok    = bool(2.0 * kappa_opt >= xi_opt ** 2)

    print(f"\n  Parametros optimos:")
    print(f"    kappa = {kappa_opt:.6f}  "
          f"(tau_decay = {1.0/kappa_opt:.1f} velas = {1.0/kappa_opt*0.25:.1f}h)")
    print(f"    xi    = {xi_opt:.6f}")
    print(f"    rho   = {rho_opt:.6f}")
    print(f"    mu    = {mu_opt:.6f}")
    print(f"    v_p90 = {v_p90_opt:.4f}  v_p99 = {v_p99_opt:.4f}")
    print(f"    umbral_senal = {umbral_senal}")
    print(f"    Feller: {'OK' if feller_ok else 'VIOLADA -- usar reflexion'}")

    # Comparacion momentos real vs simulado
    mom_sim = _momentos(v_opt, x_opt)
    print(f"\n  Comparacion momentos:")
    print(f"  {'Variable':12s}  {'Real':>10s}  {'Simulado':>10s}  {'Error%':>8s}")
    print(f"  {'-'*44}")
    for k in PESOS:
        r = mom_real[k]
        s = mom_sim[k]
        err_pct = abs(s - r) / (abs(r) + 1e-6) * 100.0
        print(f"  {k:12s}  {r:10.4f}  {s:10.4f}  {err_pct:7.2f}%")

    return {
        "symbol":        symbol,
        "kappa":         round(kappa_opt, 6),
        "xi":            round(xi_opt,    6),
        "rho":           round(rho_opt,   6),
        "mu":            round(mu_opt,    6),
        "v_p90":         round(v_p90_opt, 4),
        "v_p99":         round(v_p99_opt, 4),
        "v_max":         round(v_max_opt, 2),
        "tau_decay_v":   round(1.0 / kappa_opt, 1),
        "ATR_ref_pct":   round(ATR_ref_pct, 4),
        "umbral_senal":  umbral_senal,
        "feller_ok":     feller_ok,
        "loss_de":       round(loss_final, 6),
        "espacio":       "NORMALIZADO_HESTON",
        "modelo":        "HESTON_SDE_DE",
    }


# ── Guardar en calibration.json ───────────────────────────────────────────────

def guardar_calibracion(symbol: str, params: dict, path_json: Path) -> None:
    """Actualiza calibration.json con los nuevos parametros."""
    with open(path_json, "r", encoding="utf-8") as f:
        cal = json.load(f)

    if "heston_oscillator" not in cal:
        cal["heston_oscillator"] = {}

    # Preservar campos que no cambia este script
    existing = cal["heston_oscillator"].get(symbol, {})
    existing.update(params)
    cal["heston_oscillator"][symbol] = existing
    cal["heston_oscillator"]["_nota"] = (
        f"Calibrado con differential_evolution -- 2026-04-05"
    )

    with open(path_json, "w", encoding="utf-8") as f:
        json.dump(cal, f, indent=2, ensure_ascii=False)

    print(f"\n  calibration.json actualizado: heston_oscillator.{symbol}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Calibracion Heston con differential_evolution"
    )
    parser.add_argument("--symbol",  default="PAXGUSDT")
    parser.add_argument("--dias",    type=int, default=180)
    parser.add_argument("--maxiter", type=int, default=200)
    parser.add_argument("--popsize", type=int, default=15)
    parser.add_argument("--paths",   type=int, default=N_PATHS)
    args = parser.parse_args()

    cal_path = _ROOT / "calibration.json"
    if not cal_path.exists():
        print(f"ERROR: no se encuentra {cal_path}")
        sys.exit(1)

    params = calibrar_heston_de(
        symbol  = args.symbol,
        dias    = args.dias,
        maxiter = args.maxiter,
        popsize = args.popsize,
        n_paths = args.paths,
    )

    guardar_calibracion(args.symbol, params, cal_path)

    print(f"\n{'='*60}")
    print(f"  Calibracion completa -- {args.symbol}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
