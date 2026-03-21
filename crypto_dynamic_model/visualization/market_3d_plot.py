"""
market_3d_plot.py
================================================================
Visualizacion del modelo dinamico de mercado.

Figuras generadas:
  Fig 1 — Mapa 3D  : tiempo × precio × energia Z(t) = A(t)/η
  Fig 2 — Panel 2D : precio, dP/dt, energia, ATR/vol, importancia
  Fig 3 — Pump     : precio+señales, Z y dZ/dt, ATR vs media
"""

import warnings
warnings.filterwarnings("ignore", category=UserWarning, message=".*tight_layout.*")

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


# ────────────────────────────────────────────────────────────────
#  FIGURA 1: MAPA 3D
# ────────────────────────────────────────────────────────────────

def _plot_3d(time, price, energy, symbol):
    fig = plt.figure(figsize=(13, 8))
    ax  = fig.add_subplot(111, projection="3d")

    sc = ax.scatter(
        time, price, energy,
        c=energy, cmap="plasma", s=6, alpha=0.85,
    )
    ax.plot(time, price, energy,
            color="white", linewidth=0.35, alpha=0.35)

    ax.set_xlabel("Tiempo (velas)",   labelpad=10)
    ax.set_ylabel("Precio (USDT)",    labelpad=10)
    ax.set_zlabel("Energía  Z = A/η", labelpad=10)
    ax.set_title(
        f"Mapa de Mercado Dinámico — {symbol}",
        fontsize=13, fontweight="bold", pad=14,
    )
    cbar = fig.colorbar(sc, ax=ax, shrink=0.48, pad=0.10)
    cbar.set_label("Z = A / η")
    fig.tight_layout()


# ────────────────────────────────────────────────────────────────
#  FIGURA 2: PANEL 2D (modelo)
# ────────────────────────────────────────────────────────────────

def _plot_panel(time, price, price_smooth,
                dp_dt_real, dp_dt_model,
                energy, atr, volume,
                feature_names, feature_importances,
                symbol):

    n = min(len(time), len(dp_dt_real))
    t = time[:n]

    fig = plt.figure(figsize=(15, 10))
    fig.suptitle(f"Analisis Cuantitativo — {symbol}",
                 fontsize=14, fontweight="bold")
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.30)

    # ── Precio real vs suavizado ─────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(t, price[:n], color="#aaddff", linewidth=0.7,
             label="Precio real", alpha=0.6)
    if price_smooth is not None:
        ax1.plot(t, price_smooth[:n], color="#ffaa33", linewidth=1.2,
                 label="EMA suavizado")
    ax1.set_title("Precio  P(t)")
    ax1.set_ylabel("USDT")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.18)

    # ── dP/dt real vs modelo ─────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(t, dp_dt_real[:n], color="#00bfff", linewidth=0.85,
             label="dP/dt real")
    if dp_dt_model is not None:
        valid = np.isfinite(dp_dt_model[:n])
        ax2.plot(t[valid], dp_dt_model[:n][valid],
                 color="#ff6b35", linewidth=0.85,
                 linestyle="--", label="dP/dt modelo")
    ax2.axhline(0, color="white", linewidth=0.5, linestyle=":")
    ax2.set_title("Velocidad del precio  dP/dt")
    ax2.set_ylabel("dP/dt")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.18)

    # ── Energia Z(t) ─────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    e_n = min(len(t), len(energy))
    ax3.fill_between(t[:e_n], energy[:e_n],
                     color="#cc55ff", alpha=0.55, linewidth=0)
    ax3.plot(t[:e_n], energy[:e_n], color="#dd88ff", linewidth=0.8)
    ax3.axhline(energy[:e_n].mean(), color="yellow",
                linewidth=0.8, linestyle="--", label="Media Z")
    ax3.set_title("Energía del mercado  Z(t) = A(t) / η")
    ax3.set_ylabel("Z")
    ax3.legend(fontsize=8)
    ax3.grid(alpha=0.18)

    # ── ATR y Volumen normalizado ─────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    a_n = min(len(t), len(atr))
    v_n = min(len(t), len(volume))

    def _norm(arr):
        rng = arr.max() - arr.min()
        return (arr - arr.min()) / (rng + 1e-12)

    ax4.plot(t[:a_n], _norm(atr[:a_n]),
             color="#ffdd44", linewidth=0.8, label="ATR (norm.)")
    ax4.plot(t[:v_n], _norm(volume[:v_n].astype(float)),
             color="#44ff99", linewidth=0.7, alpha=0.7,
             label="Volumen (norm.)")
    ax4.set_title("ATR y Volumen (normalizados)")
    ax4.legend(fontsize=8)
    ax4.grid(alpha=0.18)

    # ── Importancia de features ───────────────────────────────────
    ax5 = fig.add_subplot(gs[2, :])
    if feature_importances is not None and feature_names is not None:
        m = min(len(feature_names), len(feature_importances))
        colors = plt.cm.plasma(np.linspace(0.2, 0.9, m))
        bars = ax5.bar(feature_names[:m], feature_importances[:m],
                       color=colors, edgecolor="none")
        ax5.set_title("Importancia de features  |coef| normalizado (%)")
        ax5.set_ylabel("%")
        ax5.tick_params(axis="x", rotation=35, labelsize=8)
        for bar, val in zip(bars, feature_importances[:m]):
            ax5.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.3,
                f"{val:.1f}%",
                ha="center", va="bottom", fontsize=7,
            )
        ax5.grid(axis="y", alpha=0.18)

    # FLUJO: tight_layout falla con algunos Axes (3D, inset) — fallback seguro
    try:
        fig.tight_layout(rect=[0, 0, 1, 0.96])
    except Exception:
        fig.subplots_adjust(top=0.96)


# ────────────────────────────────────────────────────────────────
#  FIGURA 3: PUMP DETECTOR
# ────────────────────────────────────────────────────────────────

def _plot_pump(time, price, ps, symbol, atr=None):
    """
    ps es un PumpSignal v2 (de analysis.pump_detector).
    Muestra 4 subplots con eje X compartido:
      - Fila 1: Precio + marcadores de senal (triangulos, incluyendo early)
      - Fila 2: Z(t) + dZ/dt + umbral de acumulacion
      - Fila 3: ATR vs media movil + zonas comprimidas
      - Fila 4: dZ/dt y d2Z/dt2 con zonas de early buildup  (NUEVO)
    """
    n  = min(len(time), len(ps.Z), len(price))
    t  = time[:n]

    fig = plt.figure(figsize=(15, 15))
    fig.suptitle(
        f"Pump Detector v2 -- Acumulacion y Aceleracion de Energia -- {symbol}",
        fontsize=14, fontweight="bold",
    )
    gs = gridspec.GridSpec(4, 1, figure=fig,
                           hspace=0.40, height_ratios=[2, 2, 1.5, 1.5])

    # ── Fila 1: Precio + senales ──────────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(t, price[:n], color="#aaddff", linewidth=0.9,
             label="Precio", zorder=2)

    labels   = ps.signal_labels[:n]
    strong   = np.where(labels == "HIGH PROBABILITY PUMP")[0]
    moderate = np.where(labels == "MOMENTUM EXPANSION")[0]
    buildup  = np.where(labels == "ENERGY BUILDUP")[0]
    early_ac = np.where(labels == "EARLY ACCUMULATION")[0]
    early_eb = np.where(labels == "EARLY ENERGY BUILDUP")[0]

    if len(early_eb) > 0:
        ax1.scatter(t[early_eb], price[:n][early_eb],
                    marker="v", color="#aaffdd", s=14, zorder=3,
                    label="Early Energy Buildup", alpha=0.60)
    if len(early_ac) > 0:
        ax1.scatter(t[early_ac], price[:n][early_ac],
                    marker="v", color="#00ffcc", s=28, zorder=4,
                    label="Early Accumulation", alpha=0.85)
    if len(buildup) > 0:
        ax1.scatter(t[buildup], price[:n][buildup],
                    marker="^", color="#ffdd44", s=18, zorder=3,
                    label="Energy Buildup", alpha=0.70)
    if len(moderate) > 0:
        ax1.scatter(t[moderate], price[:n][moderate],
                    marker="^", color="#ff8800", s=30, zorder=4,
                    label="Momentum Expansion", alpha=0.85)
    if len(strong) > 0:
        ax1.scatter(t[strong], price[:n][strong],
                    marker="^", color="#ff2222", s=55, zorder=5,
                    label="HIGH PROB PUMP", alpha=1.0)

    ax1.set_title("Precio  P(t)  con senales de pump")
    ax1.set_ylabel("USDT")
    ax1.legend(fontsize=7, loc="upper left", ncol=2)
    ax1.grid(alpha=0.15)

    # ── Fila 2: Z(t) + dZ/dt + umbral ────────────────────────────
    ax2 = fig.add_subplot(gs[1], sharex=ax1)

    color_Z = "#cc88ff"
    ax2.fill_between(t, ps.Z[:n], alpha=0.28, color=color_Z, linewidth=0)
    ax2.plot(t, ps.Z[:n], color=color_Z, linewidth=0.9, label="Z(t)")
    ax2.set_ylabel("Z = A/eta", color=color_Z)
    ax2.tick_params(axis="y", labelcolor=color_Z)

    ax2r = ax2.twinx()
    ax2r.plot(t, ps.dZdt_smooth[:n], color="#ffcc00",
              linewidth=0.85, alpha=0.85, label="dZ/dt (suav.)")
    ax2r.plot(t, ps.threshold_upper[:n], color="#ff4444",
              linewidth=0.8, linestyle="--", label="Umbral dZ/dt (m+2s)")
    ax2r.plot(t, ps.threshold_mean[:n], color="#ff9999",
              linewidth=0.5, linestyle=":", alpha=0.6, label="Media dZ/dt")
    ax2r.fill_between(t, ps.threshold_mean[:n], ps.dZdt_smooth[:n],
                      where=ps.energy_buildup[:n],
                      color="#ff4444", alpha=0.15, label="Energy Buildup zone")

    ax2r.set_ylabel("dZ/dt", color="#ffcc00")
    ax2r.tick_params(axis="y", labelcolor="#ffcc00")

    lines2,  labs2  = ax2.get_legend_handles_labels()
    lines2r, labs2r = ax2r.get_legend_handles_labels()
    ax2.legend(lines2 + lines2r, labs2 + labs2r, fontsize=7, loc="upper left")
    ax2.set_title("Energia  Z(t)  y  dZ/dt  con umbral de acumulacion")
    ax2.grid(alpha=0.12)

    # ── Fila 3: ATR vs media ──────────────────────────────────────
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    atr_n = min(n, len(ps.atr_mean))

    # Usar el array de ATR real si fue pasado; si no, fallback a Z (legacy)
    atr_plot = atr[:atr_n] if (atr is not None and len(atr) >= atr_n) else ps.Z[:atr_n]

    ax3.plot(t[:atr_n], atr_plot, color="#ffdd44",
             linewidth=0.8, label="ATR")
    ax3.plot(t[:atr_n], ps.atr_mean[:atr_n], color="#aaaaaa",
             linewidth=0.9, linestyle="--", label="Media ATR")
    ax3.fill_between(
        t[:atr_n], atr_plot, ps.atr_mean[:atr_n],
        where=ps.atr_compression[:atr_n],
        color="#44bbff", alpha=0.25, label="Compresion ATR",
    )
    ax3.set_title("ATR  vs  Media -- zonas de compresion de volatilidad")
    ax3.set_ylabel("ATR")
    ax3.legend(fontsize=8, loc="upper left")
    ax3.grid(alpha=0.12)

    # ── Fila 4: dZ/dt y d2Z/dt2  (NUEVO) ─────────────────────────
    ax4 = fig.add_subplot(gs[3], sharex=ax1)

    # dZ/dt en eje izquierdo
    ax4.plot(t, ps.dZdt_smooth[:n], color="#ffcc00",
             linewidth=0.8, alpha=0.75, label="dZ/dt (suav.)")
    ax4.axhline(0, color="white", linewidth=0.4, linestyle=":")
    ax4.set_ylabel("dZ/dt", color="#ffcc00")
    ax4.tick_params(axis="y", labelcolor="#ffcc00")

    # d2Z/dt2 en eje derecho
    ax4r = ax4.twinx()
    ax4r.plot(t, ps.d2Zdt2_smooth[:n], color="#00ffcc",
              linewidth=0.9, alpha=0.90, label="d2Z/dt2 (suav.)")
    ax4r.plot(t, ps.threshold_d2_upper[:n], color="#00cc99",
              linewidth=0.8, linestyle="--", label="Umbral d2Z/dt2 (m+1s)")
    ax4r.plot(t, ps.threshold_d2_mean[:n], color="#99ffdd",
              linewidth=0.5, linestyle=":", alpha=0.55, label="Media d2Z/dt2")

    # Sombrear zonas de early buildup
    ax4r.fill_between(
        t, ps.threshold_d2_mean[:n], ps.d2Zdt2_smooth[:n],
        where=ps.early_energy_buildup[:n],
        color="#00ffcc", alpha=0.20, label="Early Buildup zone",
    )

    ax4r.set_ylabel("d2Z/dt2", color="#00ffcc")
    ax4r.tick_params(axis="y", labelcolor="#00ffcc")

    lines4,  labs4  = ax4.get_legend_handles_labels()
    lines4r, labs4r = ax4r.get_legend_handles_labels()
    ax4.legend(lines4 + lines4r, labs4 + labs4r, fontsize=7, loc="upper left")
    ax4.set_title("dZ/dt  y  d2Z/dt2  con zonas de aceleracion temprana")
    ax4.set_xlabel("Tiempo (velas)")
    ax4.grid(alpha=0.12)

    # Score box
    score_color = (
        "#ff3333" if ps.score >= 70 else
        "#ffaa00" if ps.score >= 40 else
        "#44cc44"
    )
    fig.text(
        0.98, 0.97,
        f"Score: {ps.score:.0f}/100\n{ps.current_signal}",
        ha="right", va="top", fontsize=10, fontweight="bold",
        color="white",
        bbox=dict(boxstyle="round,pad=0.4", facecolor=score_color, alpha=0.85),
    )

    # FLUJO: tight_layout falla con algunos Axes (3D, inset) — fallback seguro
    try:
        fig.tight_layout(rect=[0, 0, 1, 0.96])
    except Exception:
        fig.subplots_adjust(top=0.96)


# ────────────────────────────────────────────────────────────────
#  PUNTO DE ENTRADA UNIFICADO
# ────────────────────────────────────────────────────────────────

def plot_market(
    time:                np.ndarray,
    price:               np.ndarray,
    energy:              np.ndarray,
    symbol:              str         = "",
    price_smooth:        np.ndarray  = None,
    dp_dt_real:          np.ndarray  = None,
    dp_dt_model:         np.ndarray  = None,
    atr:                 np.ndarray  = None,
    volume:              np.ndarray  = None,
    feature_names:       list        = None,
    feature_importances: np.ndarray  = None,
    pump_signal=None,
) -> None:
    """
    Genera las figuras de visualizacion del mercado.

    Fig 1 — Mapa 3D            (siempre)
    Fig 2 — Panel modelo 2D    (si se pasa dp_dt_real)
    Fig 3 — Pump Detector 2D   (si se pasa pump_signal)
    """
    _plot_3d(time, price, energy, symbol)

    if dp_dt_real is not None:
        _plot_panel(
            time                = time,
            price               = price,
            price_smooth        = price_smooth,
            dp_dt_real          = dp_dt_real,
            dp_dt_model         = dp_dt_model,
            energy              = energy,
            atr                 = atr if atr is not None else np.zeros_like(price),
            volume              = volume if volume is not None else np.zeros_like(price),
            feature_names       = feature_names,
            feature_importances = feature_importances,
            symbol              = symbol,
        )

    if pump_signal is not None:
        _plot_pump(time, price, pump_signal, symbol,
                   atr=atr if atr is not None else None)

    plt.show()
