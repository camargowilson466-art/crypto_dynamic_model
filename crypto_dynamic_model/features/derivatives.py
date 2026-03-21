"""
derivatives.py
================================================================
Calculo de derivadas del precio.

Incluye version suavizada (EMA) para reducir ruido antes
de calcular dP/dt, lo que mejora la estimacion de coeficientes.
"""

import numpy as np
import pandas as pd


def price_velocity(price: np.ndarray, dt: float = 1) -> np.ndarray:
    """
    Derivada numerica del precio (gradiente centrado de numpy).
    Adecuada para series ya limpias.
    """
    return np.gradient(price) / dt


def price_velocity_smooth(price: np.ndarray,
                          span:  int   = 5,
                          dt:    float = 1) -> tuple[np.ndarray, np.ndarray]:
    """
    Suaviza el precio con EMA(span) antes de calcular dP/dt.
    Reduce el ruido de alta frecuencia que distorsiona la derivada.

    Retorna:
        dp_dt_smooth  — derivada del precio suavizado
        price_smooth  — serie de precio suavizado
    """
    price_smooth = pd.Series(price).ewm(span=span, adjust=False).mean().values
    dp_dt_smooth = np.gradient(price_smooth) / dt
    return dp_dt_smooth, price_smooth


def price_momentum(price: np.ndarray) -> np.ndarray:
    """
    Retorna el momentum como pct_change:
        momentum(t) = (P(t) - P(t-1)) / P(t-1)

    El primer elemento es 0 para mantener la longitud.
    """
    series = pd.Series(price).pct_change().fillna(0).values
    return series
