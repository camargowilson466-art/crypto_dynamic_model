"""
dynamic_model.py  (v2 — modelo extendido)
================================================================
Modelo dinamico extendido del mercado:

    dP/dt = (k1·dA/dt + k2·ATR + k3·Volume + k4·Momentum) / η

Mejoras sobre v1:
  - Normalizacion con StandardScaler (sklearn)
  - Retardos temporales: ATR(t-1,t-2), dA/dt(t-1,t-2)
  - Regresion Ridge (regularizacion L2, evita sobreajuste)
  - Series temporales completas para Z(t) = A(t)/η
  - Interpretacion cuantitativa del estado del mercado
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model  import Ridge
from sklearn.metrics       import mean_squared_error


# ----------------------------------------------------------------
#  CONSTRUCCION DE LA MATRIZ DE FEATURES
# ----------------------------------------------------------------

def _add_lags(arr: np.ndarray, n_lags: int) -> np.ndarray:
    """
    Genera columnas retardadas de `arr`.
    Los primeros `lag` valores de cada columna retardada son NaN.
    """
    cols = [arr.copy()]
    for lag in range(1, n_lags + 1):
        shifted       = np.roll(arr, lag).astype(float)
        shifted[:lag] = np.nan
        cols.append(shifted)
    return np.column_stack(cols)


def build_feature_matrix(
    da_dt:    np.ndarray,
    atr:      np.ndarray,
    volume:   np.ndarray,
    momentum: np.ndarray,
    n_lags:   int = 2,
) -> tuple[np.ndarray, list[str]]:
    """
    Construye la matriz de features X para el modelo extendido.

    Features incluidas:
        dA/dt, dA/dt(t-1), dA/dt(t-2)
        ATR,   ATR(t-1),   ATR(t-2)
        Volume
        Momentum

    Retorna (X, feature_names).
    """
    n = min(len(da_dt), len(atr), len(volume), len(momentum))

    da_block  = _add_lags(da_dt[:n],   n_lags)   # (n, 1+n_lags)
    atr_block = _add_lags(atr[:n],     n_lags)   # (n, 1+n_lags)
    vol_col   = volume[:n].reshape(-1, 1)
    mom_col   = momentum[:n].reshape(-1, 1)

    X = np.hstack([da_block, atr_block, vol_col, mom_col])

    names = (
        ["dA/dt"]  + [f"dA/dt(t-{i})" for i in range(1, n_lags + 1)] +
        ["ATR"]    + [f"ATR(t-{i})"   for i in range(1, n_lags + 1)] +
        ["Volume", "Momentum"]
    )
    return X, names


# ----------------------------------------------------------------
#  AJUSTE DEL MODELO
# ----------------------------------------------------------------

def fit_model(
    dp_dt:    np.ndarray,
    X:        np.ndarray,
    liquidity: float,
    alpha:    float = 1.0,
) -> dict:
    """
    Ajusta Ridge(alpha) sobre X normalizado para predecir dP/dt.

    El sistema que se ajusta es:
        η · dP/dt ≈ k1·X1 + k2·X2 + ... + intercept

    Normalizacion:
        - StandardScaler en X e y (media=0, std=1)
        - Coeficientes devueltos en escala original (sin normalizar)

    Retorna dict con:
        model      — objeto Ridge ajustado
        scaler_X   — StandardScaler de features
        scaler_y   — StandardScaler del target
        coefs      — coeficientes en espacio normalizado
        feature_importances — |coef| relativo (en %)
        rmse       — error en unidades originales de dP/dt
        r2         — bondad del ajuste (escala normalizada)
        dp_model   — serie completa de dP/dt predicho
        liquidity  — η usado
        n_train    — numero de muestras de entrenamiento
    """
    eta = max(liquidity, 1e-12)
    n   = min(len(dp_dt), len(X))

    y_target = dp_dt[:n] * eta          # η · dP/dt  (target a ajustar)
    X_mat    = X[:n].astype(float)

    # Eliminar filas con NaN o Inf
    valid = np.isfinite(X_mat).all(axis=1) & np.isfinite(y_target)
    X_c   = X_mat[valid]
    y_c   = y_target[valid]
    idx_v = np.where(valid)[0]

    if len(y_c) < 20:
        raise ValueError(
            f"Datos validos insuficientes para ajustar el modelo: {len(y_c)} filas."
        )

    # Normalizar
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X_s = scaler_X.fit_transform(X_c)
    y_s = scaler_y.fit_transform(y_c.reshape(-1, 1)).ravel()

    # Ridge
    reg = Ridge(alpha=alpha, fit_intercept=True)
    reg.fit(X_s, y_s)

    # Prediccion en escala original
    y_pred_s  = reg.predict(X_s)
    y_pred_η  = scaler_y.inverse_transform(y_pred_s.reshape(-1, 1)).ravel()
    y_pred    = y_pred_η / eta           # dP/dt predicho
    y_real    = y_c / eta                # dP/dt real

    rmse = float(np.sqrt(mean_squared_error(y_real, y_pred)))
    r2   = float(reg.score(X_s, y_s))

    # Importancia relativa de features (|coef| normalizado)
    abs_coefs = np.abs(reg.coef_)
    feat_imp  = (abs_coefs / (abs_coefs.sum() + 1e-12)) * 100.0

    # Reconstruir serie completa con NaN en posiciones invalidas
    dp_model_full = np.full(n, np.nan)
    dp_model_full[idx_v] = y_pred

    return {
        "model":               reg,
        "scaler_X":            scaler_X,
        "scaler_y":            scaler_y,
        "coefs":               reg.coef_,
        "feature_importances": feat_imp,
        "intercept":           reg.intercept_,
        "rmse":                rmse,
        "r2":                  r2,
        "dp_model":            dp_model_full,
        "liquidity":           eta,
        "n_train":             len(y_c),
    }


# ----------------------------------------------------------------
#  INTERPRETACION DEL MERCADO
# ----------------------------------------------------------------

def interpret_market(
    dp_last:     float,
    da_dt_last:  float,
    atr_last:    float,
    energy_last: float,
    momentum_last: float,
    r2:          float,
    rmse:        float,
) -> str:
    """
    Genera una interpretacion cuantitativa del estado del mercado
    basada en los valores actuales de las variables del modelo.
    """
    sep = "  " + "-" * 50

    lines = [sep, "  INTERPRETACION DEL MERCADO", sep]

    # Tendencia del precio
    if abs(dp_last) < 1e-8:
        lines.append("  Precio     : LATERAL        (dP/dt ≈ 0)")
    elif dp_last > 0:
        lines.append(f"  Precio     : SUBIENDO       (dP/dt = {dp_last:+.6f})")
    else:
        lines.append(f"  Precio     : BAJANDO        (dP/dt = {dp_last:+.6f})")

    # Open Interest
    if da_dt_last > 0:
        lines.append("  Open Int.  : CRECIENDO      (nuevas posiciones abiertas)")
    else:
        lines.append("  Open Int.  : CAYENDO        (posiciones cerrando)")

    # Señal combinada precio + OI
    if dp_last > 0 and da_dt_last > 0:
        lines.append("  Señal OI   : TENDENCIA ALCISTA FUERTE")
    elif dp_last > 0 and da_dt_last <= 0:
        lines.append("  Señal OI   : REBOTE DEBIL  (posible agotamiento)")
    elif dp_last <= 0 and da_dt_last > 0:
        lines.append("  Señal OI   : TENDENCIA BAJISTA FUERTE")
    else:
        lines.append("  Señal OI   : CORRECCION O CONSOLIDACION")

    # Momentum
    mom_pct = momentum_last * 100
    if abs(mom_pct) < 0.1:
        lines.append(f"  Momentum   : NEUTRAL        ({mom_pct:+.3f}%)")
    elif mom_pct > 0:
        lines.append(f"  Momentum   : POSITIVO       ({mom_pct:+.3f}%)")
    else:
        lines.append(f"  Momentum   : NEGATIVO       ({mom_pct:+.3f}%)")

    # Volatilidad
    lines.append(f"  ATR-14     : {atr_last:.4f}")

    # Energia del mercado
    if energy_last > 1.5:
        estado_e = "MUY ALTA — posible breakout"
    elif energy_last > 0.5:
        estado_e = "MODERADA"
    else:
        estado_e = "BAJA — mercado tranquilo"
    lines.append(f"  Energia Z  : {energy_last:.6f}  ({estado_e})")

    # Bondad del ajuste
    if r2 > 0.65:
        cal = "EXCELENTE"
    elif r2 > 0.40:
        cal = "BUENO"
    elif r2 > 0.20:
        cal = "MODERADO"
    else:
        cal = "DEBIL — considerar mas features"
    lines.append(f"  R² modelo  : {r2:.4f}           ({cal})")
    lines.append(f"  RMSE       : {rmse:.6f}")
    lines.append(sep)

    return "\n".join(lines)
