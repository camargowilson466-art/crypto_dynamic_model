"""
parabola_detector.py — Deteccion de curvatura parabolica en precio
"""
import numpy as np


def detect_parabola(closes: np.ndarray, window: int = 30) -> float:
    """Ajuste polinomico grado-2 sobre ventana normalizada. Retorna coeficiente cuadratico."""
    closes = np.asarray(closes, dtype=float)
    n = min(window, len(closes))
    if n < 5:
        return 0.0
    seg = closes[-n:]
    p_min, p_max = seg.min(), seg.max()
    if p_max - p_min < 1e-12:
        return 0.0
    # Eliminar trailing floor (valores clippeados al minimo) para preservar
    # la direccion de curvatura en colapsos con piso fijo (e.g. np.clip a 0.001)
    floor_thresh = p_min + (p_max - p_min) * 0.01
    non_floor = np.where(seg > floor_thresh)[0]
    if len(non_floor) >= 5:
        seg = seg[:non_floor[-1] + 1]
    n = len(seg)
    if n < 5:
        return 0.0
    p_min, p_max = seg.min(), seg.max()
    if p_max - p_min < 1e-12:
        return 0.0
    y = (seg - p_min) / (p_max - p_min)
    x = np.linspace(0.0, 1.0, n)
    coeffs = np.polyfit(x, y, 2)
    return float(coeffs[0])


def classify_parabola(curvature: float) -> tuple:
    """Retorna (label, symbol, ansi_color)."""
    if curvature > 0.15:
        return ("PARAB_UP", "P+", "\033[92m")
    elif curvature < -0.15:
        return ("PARAB_DOWN", "P-", "\033[91m")
    elif abs(curvature) >= 0.05:
        return ("LINEAL", "~", "\033[93m")
    return ("NEUTRAL", "-", "\033[0m")


def is_parabolic_inicio(
    curvature: float,
    var_24h: float,
    mom_dir: str,
    v_pct: float,
) -> bool:
    """
    Caso VANRY: acumulacion plana + ruptura con aceleracion.
    curvature >= 0.02, var24h <= 8%, mom_dir ACELERANDO/SUBIENDO, v_pct >= 50
    """
    return (
        curvature >= 0.02
        and var_24h <= 8.0
        and mom_dir in ("ACELERANDO", "SUBIENDO")
        and v_pct >= 50
    )


def is_parabolic_collapse(
    curvature: float,
    var_24h: float,
    mom_dir: str,
) -> bool:
    """
    Caso REZ: colapso despues de pump fuerte.
    curvature <= -0.02, var24h >= 8%, mom_dir COLAPSANDO/BAJANDO
    """
    return (
        curvature <= -0.02
        and var_24h >= 8.0
        and mom_dir in ("COLAPSANDO", "BAJANDO")
    )
