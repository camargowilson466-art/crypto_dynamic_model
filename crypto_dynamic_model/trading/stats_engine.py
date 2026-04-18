"""
stats_engine.py — SOLO PARA DISPLAY

Este módulo lee paper_trades.csv para mostrar métricas de la sesión actual
en el panel de estadísticas. NO debe usarse para tomar decisiones de trading.

La fuente de verdad para decisiones es calibration.json (generado por
binance_calibrator.py con datos históricos de Binance).

Si paper_trades.csv tiene datos corruptos por reinicios forzados,
eso SOLO afecta el panel visual, NUNCA las decisiones del bot.

Produce:
  - Estadísticas globales de sesión (win rate, expectancy, MAE/MFE, slippage)
  - Análisis por señal, símbolo, hora, filtro
  - 16 reglas de decisión → recomendaciones accionables
  - Health score 0–100
  - Campo "binance": métricas calibradas desde Binance (fuente de decisiones)

quality_score = (1 - mae_norm)*0.35 + mfe_captured*0.40 + rr_norm*0.25
  Captura calidad de entrada (MAE bajo) + eficiencia de salida (MFE capturado)
  + RR real. Independiente de dirección ganadora/perdedora.
"""

from __future__ import annotations

import os
import glob
import time
import threading
from typing import Any

import pandas as pd
import numpy as np


# ──────────────────────────────────────────────────────────────────────────────
# RUTAS
# ──────────────────────────────────────────────────────────────────────────────

PAPER_TRADES_CSV  = "paper_trades.csv"
BACKTEST_GLOB     = "backtest_full_*.csv"
MIN_TRADES_STATS  = 10    # mínimo para calcular estadísticas confiables
MIN_TRADES_RULE   = 15    # mínimo para activar una regla de decisión


# ──────────────────────────────────────────────────────────────────────────────
# QUALITY SCORE
# ──────────────────────────────────────────────────────────────────────────────

def compute_quality_score(
    entry_price : float,
    exit_price  : float,
    sl          : float,
    tp3         : float,
    max_price   : float,
    min_price   : float,
    direction   : str,
    pnl_pct     : float,
) -> float:
    """
    Calcula quality_score para un trade cerrado.
    Rango: 0.0 (muy malo) → 1.0 (perfecto).

    mae_norm     = cuánto fue contra nosotros vs distancia al SL
    mfe_captured = qué % del movimiento favorable capturamos vs TP3
    rr_norm      = RR real normalizado (3:1 = 1.0)
    """
    if entry_price <= 0:
        return 0.0

    sl_dist = abs(entry_price - sl) if sl > 0 else entry_price * 0.02

    # MAE — máximo movimiento adverso
    if direction == "LONG":
        mae_abs  = max(0.0, entry_price - min_price)
        mfe_abs  = max(0.0, max_price  - entry_price)
    else:
        mae_abs  = max(0.0, max_price  - entry_price)
        mfe_abs  = max(0.0, entry_price - min_price)

    mae_norm     = min(mae_abs / sl_dist, 1.0) if sl_dist > 0 else 0.0

    tp_dist  = abs(tp3 - entry_price) if tp3 > 0 else sl_dist * 3
    mfe_captured = min(mfe_abs / tp_dist, 1.0) if tp_dist > 0 else 0.0

    rr_real  = pnl_pct / (sl_dist / entry_price * 100) if sl_dist > 0 else 0.0
    rr_norm  = max(0.0, min(rr_real / 3.0, 1.0))

    score = (1 - mae_norm) * 0.35 + mfe_captured * 0.40 + rr_norm * 0.25
    return round(float(np.clip(score, 0.0, 1.0)), 4)


# ──────────────────────────────────────────────────────────────────────────────
# CARGA DE DATOS
# ──────────────────────────────────────────────────────────────────────────────

def _load_paper_trades(path: str = PAPER_TRADES_CSV) -> pd.DataFrame:
    """Carga paper_trades.csv — solo filas CLOSE con entry_price > 0."""
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, low_memory=False, on_bad_lines="skip")
        df = df[df["event"] == "CLOSE"].copy()
        df = df[pd.to_numeric(df["entry_price"], errors="coerce") > 0].copy()
        df["source"] = "paper"
        # Normalizar columnas opcionales
        for col in ("signal_price", "max_price_seen", "min_price_seen", "quality_score"):
            if col not in df.columns:
                df[col] = float("nan")
        df["entry_hour"] = pd.to_datetime(
            df["timestamp_utc"], errors="coerce"
        ).dt.hour
        return df
    except Exception as e:
        print(f"[StatsEngine] Error cargando {path}: {e}")
        return pd.DataFrame()


def _load_backtest_trades(pattern: str = BACKTEST_GLOB) -> pd.DataFrame:
    """Carga todos los CSV de backtest y los unifica."""
    frames = []
    for fp in sorted(glob.glob(pattern)):
        try:
            df = pd.read_csv(fp, low_memory=False)
            if "approved" in df.columns:
                df = df[df["approved"] == True].copy()
            df = df[pd.to_numeric(df.get("entry_price", 0), errors="coerce") > 0].copy()
            df["source"] = "backtest"

            # Mapear columnas de backtest al esquema paper_trades
            rename = {
                "scanner_signal": "signal_type",
                "pnl_pct_raw"  : "pnl_pct",     # sin apalancamiento — comparable con paper_trader.pnl_pct
                "max_profit_pct": "mfe_pct_raw",
                "max_loss_pct"  : "mae_pct_raw",
            }
            df.rename(columns=rename, inplace=True)

            # Columnas que pueden no existir en backtest antiguo
            for col in ("signal_price", "quality_score", "hold_hours",
                        "jens_score", "entry_score", "vol_regime", "category"):
                if col not in df.columns:
                    df[col] = float("nan")

            if "timestamp" in df.columns and "entry_hour" not in df.columns:
                df["entry_hour"] = pd.to_datetime(
                    df["timestamp"], errors="coerce"
                ).dt.hour

            frames.append(df)
        except Exception as e:
            print(f"[StatsEngine] Error cargando {fp}: {e}")

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_all_trades(
    paper_path    : str = PAPER_TRADES_CSV,
    backtest_glob : str = BACKTEST_GLOB,
) -> pd.DataFrame:
    """
    Retorna DataFrame unificado con paper trades + backtest trades.
    Recalcula quality_score donde falte.
    """
    parts = [_load_paper_trades(paper_path), _load_backtest_trades(backtest_glob)]
    df = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    if df.empty:
        return df

    # Asegurar tipos numéricos
    num_cols = [
        "entry_price", "exit_price", "sl", "tp1", "tp2", "tp3",
        "pnl_pct", "pnl_usdt", "jens_score", "entry_score",
        "signal_price", "max_price_seen", "min_price_seen", "quality_score",
        "hold_hours",
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Recalcular quality_score donde falte o sea 0
    mask = df["quality_score"].isna() | (df["quality_score"] == 0)
    if mask.any():
        for idx in df[mask].index:
            r = df.loc[idx]
            ep  = r.get("entry_price", 0) or 0
            xp  = r.get("exit_price",  0) or 0
            sl  = r.get("sl",  0) or 0
            tp3 = r.get("tp3", 0) or 0
            # max/min price
            if "max_price_seen" in df.columns and not pd.isna(r.get("max_price_seen")):
                maxp = r["max_price_seen"]
                minp = r["min_price_seen"]
            elif "mfe_pct_raw" in df.columns and not pd.isna(r.get("mfe_pct_raw")):
                # backtest: reconstruct max/min price seen from pct columns.
                # mfe_pct_raw (max_profit_pct) is always positive.
                # mae_pct_raw (max_loss_pct) is always negative (stored as signed %).
                # LONG:  maxp = ep + MFE move (up),  minp = ep + MAE move (down, negative)
                # SHORT: maxp = ep - MAE move (up, mae is negative → subtracts negative)
                #        minp = ep - MFE move (down)
                mfe = float(r.get("mfe_pct_raw", 0) or 0)
                mae = float(r.get("mae_pct_raw", 0) or 0)
                if r.get("direction") == "LONG":
                    maxp = ep * (1 + mfe / 100)   # high seen (above entry)
                    minp = ep * (1 + mae / 100)   # low seen (mae is negative → below entry)
                else:
                    maxp = ep * (1 - mae / 100)   # high seen (mae is negative → above entry)
                    minp = ep * (1 - mfe / 100)   # low seen (below entry)
            else:
                maxp = max(ep, xp) if ep > 0 else ep
                minp = min(ep, xp) if ep > 0 else ep
            pnl = float(r.get("pnl_pct", 0) or 0)
            direction = str(r.get("direction", "LONG"))
            qs = compute_quality_score(ep, xp, sl, tp3, maxp, minp, direction, pnl)
            df.at[idx, "quality_score"] = qs

    # Slippage: signal_price vs entry_price
    if "signal_price" in df.columns:
        sp_valid = df["signal_price"].notna() & (df["signal_price"] > 0)
        ep_valid = df["entry_price"].notna()  & (df["entry_price"] > 0)
        both = sp_valid & ep_valid
        df.loc[both, "slippage_pct"] = (
            (df.loc[both, "entry_price"] - df.loc[both, "signal_price"])
            / df.loc[both, "signal_price"] * 100
        )
    if "slippage_pct" not in df.columns:
        df["slippage_pct"] = float("nan")

    # win flag
    df["win"] = df["pnl_pct"] > 0

    return df


# ──────────────────────────────────────────────────────────────────────────────
# ESTADÍSTICAS GLOBALES
# ──────────────────────────────────────────────────────────────────────────────

def global_stats(df: pd.DataFrame) -> dict:
    """Métricas globales del conjunto de trades."""
    if df.empty or len(df) < 2:
        return {}

    closed = df[df["pnl_pct"].notna()].copy()
    n = len(closed)
    if n == 0:
        return {}

    wins   = closed[closed["win"] == True]
    losses = closed[closed["win"] == False]

    win_rate = len(wins) / n

    avg_win  = wins["pnl_pct"].mean()   if len(wins)   > 0 else 0.0
    avg_loss = losses["pnl_pct"].mean() if len(losses) > 0 else 0.0

    # Expectancy = (WR × avg_win) + ((1-WR) × avg_loss)
    expectancy = win_rate * avg_win + (1 - win_rate) * avg_loss

    # Profit factor
    gross_profit = wins["pnl_pct"].sum()   if len(wins)   > 0 else 0.0
    gross_loss   = abs(losses["pnl_pct"].sum()) if len(losses) > 0 else 0.001
    profit_factor = gross_profit / gross_loss

    # MAE / MFE
    mae_col = "mae_pct_raw" if "mae_pct_raw" in closed.columns else None
    mfe_col = "mfe_pct_raw" if "mfe_pct_raw" in closed.columns else None

    mae_avg = closed[mae_col].mean() if mae_col and closed[mae_col].notna().any() else float("nan")
    mfe_avg = closed[mfe_col].mean() if mfe_col and closed[mfe_col].notna().any() else float("nan")

    # Quality score
    qs_avg = closed["quality_score"].mean() if closed["quality_score"].notna().any() else float("nan")
    qs_p25 = closed["quality_score"].quantile(0.25) if closed["quality_score"].notna().any() else float("nan")
    qs_p75 = closed["quality_score"].quantile(0.75) if closed["quality_score"].notna().any() else float("nan")

    # Slippage
    slip = closed["slippage_pct"].dropna() if "slippage_pct" in closed.columns else pd.Series([], dtype=float)
    slip_avg  = slip.mean()  if len(slip) > 0 else float("nan")
    slip_p95  = slip.quantile(0.95) if len(slip) > 0 else float("nan")

    # Hold time
    hold_col = "hold_hours" if "hold_hours" in closed.columns else None
    hold_avg = closed[hold_col].mean() if hold_col and closed[hold_col].notna().any() else float("nan")

    # Drawdown aproximado sobre curva de equity
    equity = closed["pnl_usdt"].fillna(0.0).cumsum() if "pnl_usdt" in closed.columns else pd.Series([0.0])
    rolling_max = equity.cummax()
    drawdown    = (equity - rolling_max).min()

    # Consecutive losses
    streak_loss = 0
    max_consec  = 0
    for w in closed["win"].values:
        if not w:
            streak_loss += 1
            max_consec   = max(max_consec, streak_loss)
        else:
            streak_loss = 0

    return {
        "n_trades"      : n,
        "win_rate"      : round(win_rate, 4),
        "expectancy_pct": round(expectancy, 4),
        "profit_factor" : round(profit_factor, 3),
        "avg_win_pct"   : round(avg_win, 4),
        "avg_loss_pct"  : round(avg_loss, 4),
        "mae_avg_pct"   : round(mae_avg, 4) if not np.isnan(mae_avg) else None,
        "mfe_avg_pct"   : round(mfe_avg, 4) if not np.isnan(mfe_avg) else None,
        "quality_avg"   : round(qs_avg, 4)  if not np.isnan(qs_avg)  else None,
        "quality_p25"   : round(qs_p25, 4)  if not np.isnan(qs_p25)  else None,
        "quality_p75"   : round(qs_p75, 4)  if not np.isnan(qs_p75)  else None,
        "slippage_avg"  : round(slip_avg, 4) if not np.isnan(slip_avg) else None,
        "slippage_p95"  : round(slip_p95, 4) if not np.isnan(slip_p95) else None,
        "hold_avg_hours": round(hold_avg, 2) if not np.isnan(hold_avg) else None,
        "max_drawdown"  : round(drawdown, 2),
        "max_consec_loss": max_consec,
        "source_paper"  : int((closed["source"] == "paper").sum())    if "source" in closed.columns else 0,
        "source_backtest": int((closed["source"] == "backtest").sum()) if "source" in closed.columns else 0,
    }


# ──────────────────────────────────────────────────────────────────────────────
# ANÁLISIS SEGMENTADO
# ──────────────────────────────────────────────────────────────────────────────

def _segment_stats(group: pd.DataFrame) -> dict:
    n = len(group)
    if n == 0:
        return {}
    win_rate   = group["win"].mean()
    wins_grp   = group[group["win"]]["pnl_pct"]
    losses_grp = group[~group["win"]]["pnl_pct"]
    avg_w = float(wins_grp.mean())   if len(wins_grp)   > 0 else 0.0
    avg_l = float(losses_grp.mean()) if len(losses_grp) > 0 else 0.0
    exp   = win_rate * avg_w + (1 - win_rate) * avg_l
    qs_avg = group["quality_score"].mean() if group["quality_score"].notna().any() else float("nan")
    return {
        "n"          : n,
        "win_rate"   : round(float(win_rate), 4),
        "expectancy" : round(float(exp), 4),
        "quality_avg": round(float(qs_avg), 4) if not np.isnan(qs_avg) else None,
        "avg_pnl"    : round(float(group["pnl_pct"].mean()), 4),
    }


def by_signal_type(df: pd.DataFrame) -> dict[str, dict]:
    if df.empty or "signal_type" not in df.columns:
        return {}
    result = {}
    for sig, grp in df.groupby("signal_type"):
        result[str(sig)] = _segment_stats(grp)
    return result


def by_symbol(df: pd.DataFrame, top_n: int = 20) -> dict[str, dict]:
    if df.empty or "symbol" not in df.columns:
        return {}
    result = {}
    counts = df["symbol"].value_counts()
    for sym in counts.head(top_n).index:
        grp = df[df["symbol"] == sym]
        result[str(sym)] = _segment_stats(grp)
    return result


def by_hour(df: pd.DataFrame) -> dict[int, dict]:
    if df.empty or "entry_hour" not in df.columns:
        return {}
    result = {}
    for hr, grp in df.groupby("entry_hour"):
        result[int(hr)] = _segment_stats(grp)
    return result


def filter_analysis(df: pd.DataFrame) -> dict:
    """
    Analiza el impacto de cada filtro del risk_engine en quality_score.
    Necesita columnas vol_regime, category, jens_score.
    """
    if df.empty:
        return {}

    out: dict[str, Any] = {}

    if "vol_regime" in df.columns:
        out["by_vol_regime"] = {}
        for vr, grp in df.groupby("vol_regime"):
            out["by_vol_regime"][str(vr)] = _segment_stats(grp)

    if "category" in df.columns:
        out["by_category"] = {}
        for cat, grp in df.groupby("category"):
            out["by_category"][str(cat)] = _segment_stats(grp)

    # Jens score quartiles
    if "jens_score" in df.columns and df["jens_score"].notna().any():
        try:
            df = df.copy()
            df["jens_q"] = pd.qcut(df["jens_score"], q=4, labels=["Q1","Q2","Q3","Q4"], duplicates="drop")
            out["by_jens_quartile"] = {}
            for q, grp in df.groupby("jens_q"):
                out["by_jens_quartile"][str(q)] = _segment_stats(grp)
        except Exception:
            pass

    # Quality score distribution
    if "quality_score" in df.columns and df["quality_score"].notna().any():
        qs = df["quality_score"].dropna()
        out["quality_distribution"] = {
            "p10": round(float(qs.quantile(0.10)), 4),
            "p25": round(float(qs.quantile(0.25)), 4),
            "p50": round(float(qs.quantile(0.50)), 4),
            "p75": round(float(qs.quantile(0.75)), 4),
            "p90": round(float(qs.quantile(0.90)), 4),
        }

    return out


# ──────────────────────────────────────────────────────────────────────────────
# 16 REGLAS DE DECISIÓN → RECOMENDACIONES
# ──────────────────────────────────────────────────────────────────────────────

def generate_recommendations(
    gs     : dict,
    by_sig : dict[str, dict],
    by_hr  : dict[int, dict],
    by_vol : dict,
    df     : pd.DataFrame,
) -> list[dict]:
    """
    Evalúa 16 reglas y retorna lista de recomendaciones accionables.
    Cada item: {rule, priority, message, action, value}
    priority: 'CRITICAL' | 'HIGH' | 'MEDIUM' | 'INFO'
    """
    recs: list[dict] = []

    def rec(rule: str, prio: str, msg: str, action: str, value: Any = None):
        recs.append({"rule": rule, "priority": prio, "message": msg,
                     "action": action, "value": value})

    n = gs.get("n_trades", 0)
    if n < MIN_TRADES_RULE:
        rec("R00", "INFO",
            f"Solo {n} trades cerrados — necesitas al menos {MIN_TRADES_RULE} para recomendaciones confiables.",
            "WAIT", n)
        return recs

    # R01 — Expectancy negativa
    exp = gs.get("expectancy_pct", 0.0) or 0.0
    if exp < -0.5:
        rec("R01", "CRITICAL",
            f"Expectancy {exp:.2f}% — el bot pierde dinero sistemáticamente.",
            "REVISAR_FILTROS_ENTRADA")
    elif exp < 0:
        rec("R01", "HIGH",
            f"Expectancy {exp:.2f}% — marginalmente negativa.",
            "REVISAR_SL_TP")

    # R02 — Win rate muy bajo con RR insuficiente
    wr  = gs.get("win_rate", 0.0) or 0.0
    pf  = gs.get("profit_factor", 0.0) or 0.0
    if wr < 0.35 and pf < 1.2:
        rec("R02", "CRITICAL",
            f"WR {wr:.0%} + PF {pf:.2f} — demasiados losers y RR insuficiente para compensar.",
            "SUBIR_RR_O_MEJORAR_FILTRO")

    # R03 — Profit factor bajo
    if 0 < pf < 1.0:
        rec("R03", "CRITICAL",
            f"Profit Factor {pf:.2f} < 1 — en pérdidas netas.",
            "REVISAR_TAMAÑO_SL")
    elif pf < 1.3 and exp >= 0:
        rec("R03", "MEDIUM",
            f"Profit Factor {pf:.2f} es marginal. Objetivo: > 1.5.",
            "OPTIMIZAR_SALIDAS")

    # R04 — MAE > 60% del SL (entradas sucias)
    mae = gs.get("mae_avg_pct")
    if mae is not None:
        # Estimar SL distance normalizado
        if not df.empty and "entry_price" in df.columns and "sl" in df.columns:
            valid = df[df["entry_price"] > 0].copy()
            valid["sl_dist_pct"] = abs(valid["entry_price"] - valid["sl"]) / valid["entry_price"] * 100
            sl_dist_avg = valid["sl_dist_pct"].mean()
            if sl_dist_avg > 0 and mae > sl_dist_avg * 0.6:
                rec("R04", "HIGH",
                    f"MAE promedio {mae:.2f}% = {mae/sl_dist_avg:.0%} del SL. Entradas demasiado sucias.",
                    "ESPERAR_RETROCESO_ANTES_DE_ENTRAR", mae)

    # R05 — MFE capturado < 30% (salidas demasiado rápidas)
    mfe = gs.get("mfe_avg_pct")
    if mfe is not None and mfe > 0:
        pnl_avg = abs(gs.get("avg_win_pct") or 0)
        if pnl_avg > 0:
            mfe_captured_ratio = pnl_avg / mfe
            if mfe_captured_ratio < 0.30:
                rec("R05", "HIGH",
                    f"Solo capturamos {mfe_captured_ratio:.0%} del MFE. Salidas demasiado conservadoras.",
                    "SUBIR_TP1_O_AJUSTAR_TRAILING", mfe_captured_ratio)

    # R06 — Quality score bajo
    qs_avg = gs.get("quality_avg")
    if qs_avg is not None:
        if qs_avg < 0.30:
            rec("R06", "HIGH",
                f"Quality score promedio {qs_avg:.2f} muy bajo. Entradas y salidas son de mala calidad.",
                "REVISAR_CONDICION_DE_ENTRADA")
        elif qs_avg < 0.45:
            rec("R06", "MEDIUM",
                f"Quality score {qs_avg:.2f}. Hay margen de mejora en timing.",
                "AJUSTAR_ATR_MULT")

    # R07 — Slippage excesivo
    slip = gs.get("slippage_avg")
    slip95 = gs.get("slippage_p95")
    if slip is not None and not np.isnan(slip):
        if abs(slip) > 0.15:
            rec("R07", "HIGH",
                f"Slippage promedio {slip:+.3f}% — entras {abs(slip):.3f}% peor que la señal.",
                "REVISAR_LATENCIA_O_USAR_LIMIT_ORDERS", slip)
        if slip95 is not None and not np.isnan(slip95) and slip95 > 0.5:
            rec("R07b", "MEDIUM",
                f"Slippage p95 = {slip95:.3f}% — hay picos de mal llenado.",
                "FILTRAR_TOKENS_ILIQUIDOS")

    # R08 — Señales con expectancy negativa
    for sig, stats in by_sig.items():
        if stats.get("n", 0) >= MIN_TRADES_RULE:
            if (stats.get("expectancy", 0) or 0) < -1.0:
                rec("R08", "HIGH",
                    f"Señal '{sig}' tiene expectancy {stats['expectancy']:.2f}% con {stats['n']} trades.",
                    "DESACTIVAR_SEÑAL", sig)
            elif (stats.get("win_rate", 0) or 0) > 0.65 and (stats.get("n", 0) or 0) >= 20:
                rec("R08b", "INFO",
                    f"Señal '{sig}' WR={stats['win_rate']:.0%} — candidata a aumentar position size.",
                    "AUMENTAR_SIZE_SEÑAL", sig)

    # R09 — Horas con rendimiento consistentemente negativo
    bad_hours = []
    for hr, stats in by_hr.items():
        if stats.get("n", 0) >= 8 and (stats.get("expectancy", 0) or 0) < -1.5:
            bad_hours.append(hr)
    if bad_hours:
        hrs_str = ", ".join(f"{h:02d}h" for h in sorted(bad_hours))
        rec("R09", "MEDIUM",
            f"Horas UTC con expectancy negativa consistente: {hrs_str}.",
            "FILTRAR_HORAS_MALAS", bad_hours)

    # R10 — Máximo drawdown consecutivo
    max_consec = gs.get("max_consec_loss", 0) or 0
    if max_consec >= 5:
        rec("R10", "HIGH",
            f"{max_consec} pérdidas consecutivas registradas. Circuit breaker activo correctamente.",
            "REVISAR_CONDICION_MERCADO_EN_RACHA")
    elif max_consec >= 3:
        rec("R10", "MEDIUM",
            f"{max_consec} pérdidas consecutivas. Cerca del umbral del circuit breaker.",
            "MONITOR_CIRCUIT_BREAKER")

    # R11 — Hold time largo con malos resultados
    hold = gs.get("hold_avg_hours")
    if hold is not None and not np.isnan(hold):
        if hold > 8 and exp < 0.5:
            rec("R11", "MEDIUM",
                f"Hold promedio {hold:.1f}h con expectancy {exp:.2f}%. Trades se quedan demasiado.",
                "REDUCIR_MAX_HOLD_HOURS")
        elif hold < 1.0 and pf < 1.3:
            rec("R11", "MEDIUM",
                f"Hold promedio {hold:.1f}h — salidas demasiado rápidas antes de que se desarrolle el movimiento.",
                "REVISAR_TP1_UMBRAL")

    # R12 — Rendimiento por vol_regime
    if isinstance(by_vol, dict) and "by_vol_regime" in by_vol:
        for vr, stats in by_vol["by_vol_regime"].items():
            if stats.get("n", 0) >= 10 and (stats.get("expectancy", 0) or 0) < -1.5:
                rec("R12", "MEDIUM",
                    f"Vol regime '{vr}' tiene expectancy {stats.get('expectancy', 0):.2f}%.",
                    "DESACTIVAR_EN_REGIMEN", vr)

    # R13 — Desequilibrio LONG vs SHORT
    if not df.empty and "direction" in df.columns:
        longs  = df[df["direction"] == "LONG"]
        shorts = df[df["direction"] == "SHORT"]
        if len(longs) >= 10 and len(shorts) >= 10:
            exp_l = longs["pnl_pct"].mean()
            exp_s = shorts["pnl_pct"].mean()
            if exp_l < -0.5 and exp_s > 0.5:
                rec("R13", "HIGH",
                    f"LONGs {exp_l:.2f}% vs SHORTs {exp_s:.2f}%. Bot en mercado bajista.",
                    "BIAS_SHORT_ACTIVAR")
            elif exp_s < -0.5 and exp_l > 0.5:
                rec("R13", "HIGH",
                    f"SHORTs {exp_s:.2f}% vs LONGs {exp_l:.2f}%. Condiciones alcistas.",
                    "BIAS_LONG_ACTIVAR")

    # R14 — Símbolos negativos recurrentes
    if not df.empty and "symbol" in df.columns:
        sym_grp = df.groupby("symbol")["pnl_pct"].agg(["mean", "count"])
        bad_syms = sym_grp[(sym_grp["mean"] < -2.0) & (sym_grp["count"] >= 5)].index.tolist()
        if bad_syms:
            rec("R14", "MEDIUM",
                f"{len(bad_syms)} símbolos con avg pnl < -2%: {', '.join(bad_syms[:5])}.",
                "BLACKLIST_SIMBOLOS", bad_syms[:5])

    # R15 — Quality score alto → candidato a aumentar apalancamiento
    qs_p75 = gs.get("quality_p75")
    if qs_p75 is not None and not np.isnan(qs_p75):
        if qs_p75 > 0.65 and pf > 1.5 and exp > 1.0:
            rec("R15", "INFO",
                f"Quality p75={qs_p75:.2f}, PF={pf:.2f}, Expectancy={exp:.2f}% — sistema sólido.",
                "CONSIDERAR_AUMENTAR_LEVERAGE_O_RIESGO")

    # R16 — Datos insuficientes de paper trading
    paper_n = gs.get("source_paper", 0) or 0
    bt_n    = gs.get("source_backtest", 0) or 0
    if paper_n < 20 and bt_n > 100:
        rec("R16", "INFO",
            f"Solo {paper_n} trades paper (live). Las métricas se basan mayormente en backtest ({bt_n}).",
            "ACUMULAR_MAS_TRADES_PAPER")

    # Ordenar: CRITICAL primero
    prio_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "INFO": 3}
    recs.sort(key=lambda x: prio_order.get(x["priority"], 4))
    return recs


# ──────────────────────────────────────────────────────────────────────────────
# HEALTH SCORE 0–100
# ──────────────────────────────────────────────────────────────────────────────

def health_score(gs: dict, recs: list[dict]) -> int:
    """
    Score 0–100 basado en métricas clave.
    Penalizaciones por recomendaciones críticas.
    """
    if not gs:
        return 0

    score = 50.0  # base

    # Expectancy: -5% → 0pts, +5% → 30pts
    exp = gs.get("expectancy_pct", 0.0) or 0.0
    score += max(-20, min(30, exp * 6))

    # Win rate: 35% → 0, 60% → 15
    wr = gs.get("win_rate", 0.5) or 0.5
    score += max(-15, min(15, (wr - 0.45) * 100))

    # Profit factor: <1 → -20, >2 → +10
    pf = gs.get("profit_factor", 1.0) or 1.0
    score += max(-20, min(10, (pf - 1.0) * 15))

    # Quality score
    qs = gs.get("quality_avg")
    if qs is not None and not np.isnan(qs):
        score += max(-10, min(10, (qs - 0.40) * 50))

    # Penalizar recomendaciones críticas/altas
    for r in recs:
        if r["priority"] == "CRITICAL":
            score -= 10
        elif r["priority"] == "HIGH":
            score -= 4

    return int(np.clip(round(score), 0, 100))


# ──────────────────────────────────────────────────────────────────────────────
# PUNTO DE ENTRADA PRINCIPAL
# ──────────────────────────────────────────────────────────────────────────────

def get_winner_stats(df: pd.DataFrame) -> dict:
    """
    Analiza exclusivamente los trades ganadores (pnl_pct > 0).
    Retorna dict con el perfil del trade ganador de la sesión:
      - PnL promedio y rango
      - Hold time promedio
      - Jens Score promedio
      - Quality score promedio
      - Razón de salida más común
      - Señal más rentable
      - Hora del día con más wins
      - Régimen de volatilidad más rentable
    """
    if df.empty:
        return {}

    winners = df[df["pnl_pct"] > 0].copy()
    if winners.empty:
        return {}

    result: dict = {
        "n_winners"         : int(len(winners)),
        "n_total"           : int(len(df)),
        "win_rate_pct"      : round(len(winners) / len(df) * 100, 1),
        "avg_pnl_pct"       : round(float(winners["pnl_pct"].mean()), 3),
        "pnl_p25"           : round(float(winners["pnl_pct"].quantile(0.25)), 3),
        "pnl_p75"           : round(float(winners["pnl_pct"].quantile(0.75)), 3),
        "pnl_max"           : round(float(winners["pnl_pct"].max()), 3),
        "best_exit_reason"  : "—",
        "best_signal_type"  : "—",
        "best_hour_range"   : "—",
        "best_vol_regime"   : "—",
        "avg_hold_hours"    : 0.0,
        "avg_jens_score"    : 0.0,
        "avg_quality_score" : 0.0,
    }

    if "hold_hours" in winners.columns:
        v = winners["hold_hours"].dropna()
        if len(v) > 0:
            result["avg_hold_hours"] = round(float(v.mean()), 2)

    if "jens_score" in winners.columns:
        v = winners["jens_score"].dropna()
        if len(v) > 0:
            result["avg_jens_score"] = round(float(v.mean()), 1)

    if "quality_score" in winners.columns:
        v = winners["quality_score"].dropna()
        if len(v) > 0:
            result["avg_quality_score"] = round(float(v.mean()), 3)

    if "exit_reason" in winners.columns:
        vc = winners["exit_reason"].value_counts()
        if not vc.empty:
            result["best_exit_reason"] = str(vc.index[0])

    if "signal_type" in winners.columns:
        grp = winners.groupby("signal_type")["pnl_pct"].mean()
        if not grp.empty:
            result["best_signal_type"] = str(grp.idxmax())

    if "entry_hour" in winners.columns:
        vc = winners["entry_hour"].dropna().astype(int).value_counts()
        if not vc.empty:
            h = int(vc.index[0])
            result["best_hour_range"] = f"{h:02d}:00–{(h+2)%24:02d}:00 UTC"

    if "vol_regime" in winners.columns:
        grp = winners.groupby("vol_regime")["pnl_pct"].mean()
        if not grp.empty:
            result["best_vol_regime"] = str(grp.idxmax())

    return result


def get_pnl_drivers(df: pd.DataFrame) -> dict:
    """
    Analiza qué factores están correlacionados con PnL positivo.
    Retorna breakdown por: dirección, leverage, exit reason, hora UTC.
    Usado por build_stats_panel() para mostrar "QUE MUEVE EL PNL".
    """
    if df.empty or "pnl_pct" not in df.columns:
        return {}

    out: dict = {}

    # ── Por dirección (LONG vs SHORT) ─────────────────────────────────────────
    if "direction" in df.columns:
        dir_stats: dict = {}
        for d, grp in df.groupby("direction"):
            dir_stats[str(d)] = {
                "n"        : int(len(grp)),
                "win_rate" : round(float(grp["win"].mean()), 4),
                "avg_pnl"  : round(float(grp["pnl_pct"].mean()), 4),
                "sum_pnl"  : round(float(grp["pnl_pct"].sum()), 2),
            }
        out["by_direction"] = dir_stats

    # ── Por leverage ──────────────────────────────────────────────────────────
    if "leverage" in df.columns and df["leverage"].notna().any():
        df_lev = df.copy()
        df_lev["leverage"] = pd.to_numeric(df_lev["leverage"], errors="coerce").fillna(1).astype(int)
        lev_stats: dict = {}
        for lv, grp in df_lev.groupby("leverage"):
            if len(grp) < 3:
                continue
            lev_stats[int(lv)] = {
                "n"        : int(len(grp)),
                "win_rate" : round(float(grp["win"].mean()), 4),
                "avg_pnl"  : round(float(grp["pnl_pct"].mean()), 4),
                "sum_pnl"  : round(float(grp["pnl_pct"].sum()), 2),
            }
        out["by_leverage"] = lev_stats
        # Leverage promedio winners vs losers
        df_lev2 = df_lev.copy()
        w_lev = df_lev2[df_lev2["win"] == True]["leverage"].mean()
        l_lev = df_lev2[df_lev2["win"] == False]["leverage"].mean()
        out["avg_leverage_winners"] = round(float(w_lev), 2) if not np.isnan(w_lev) else None
        out["avg_leverage_losers"]  = round(float(l_lev), 2) if not np.isnan(l_lev) else None

    # ── Por razón de salida ───────────────────────────────────────────────────
    exit_col = "exit_reason" if "exit_reason" in df.columns else None
    if exit_col:
        exit_stats: dict = {}
        for er, grp in df.groupby(exit_col):
            if len(grp) < 2:
                continue
            exit_stats[str(er)] = {
                "n"        : int(len(grp)),
                "win_rate" : round(float(grp["win"].mean()), 4),
                "avg_pnl"  : round(float(grp["pnl_pct"].mean()), 4),
                "sum_pnl"  : round(float(grp["pnl_pct"].sum()), 2),
            }
        out["by_exit_reason"] = exit_stats

    # ── Mejores/peores horas UTC ──────────────────────────────────────────────
    if "entry_hour" in df.columns and df["entry_hour"].notna().any():
        hr_pnl = df.groupby("entry_hour")["pnl_pct"].agg(["mean", "sum", "count"])
        hr_pnl = hr_pnl[hr_pnl["count"] >= 3].sort_values("mean", ascending=False)
        out["best_hours"] = [
            {"hour": int(h), "avg_pnl": round(float(row["mean"]), 3), "n": int(row["count"])}
            for h, row in hr_pnl.head(3).iterrows()
        ]
        out["worst_hours"] = [
            {"hour": int(h), "avg_pnl": round(float(row["mean"]), 3), "n": int(row["count"])}
            for h, row in hr_pnl.tail(2).iterrows()
        ]

    return out


def run_stats_engine(
    paper_path    : str = PAPER_TRADES_CSV,
    backtest_glob : str = BACKTEST_GLOB,
) -> dict:
    """
    Ejecuta el análisis completo y retorna un dict con todo.
    Llamar desde stats_engine_thread() cada vez que cierre un trade.
    """
    t0 = time.time()

    df = load_all_trades(paper_path, backtest_glob)

    if df.empty:
        return {
            "ok"          : False,
            "n_trades"    : 0,
            "global"      : {},
            "by_signal"   : {},
            "by_symbol"   : {},
            "by_hour"     : {},
            "filter"      : {},
            "recs"        : [],
            "health"      : 0,
            "elapsed_s"   : round(time.time() - t0, 2),
            "timestamp"   : time.time(),
        }

    gs      = global_stats(df)
    by_sig  = by_signal_type(df)
    by_sym  = by_symbol(df)
    by_hr   = by_hour(df)
    fil     = filter_analysis(df)
    recs    = generate_recommendations(gs, by_sig, by_hr, fil, df)
    hs      = health_score(gs, recs)
    ws      = get_winner_stats(df)
    drivers = get_pnl_drivers(df)

    # ── Hold time breakdown por tipo de salida ──
    def _hold_mean(mask: "pd.Series") -> float:
        if "hold_hours" not in df.columns:
            return float("nan")
        sub = df.loc[mask, "hold_hours"].dropna()
        sub = sub[sub > 0]
        return round(float(sub.mean()), 2) if len(sub) > 0 else float("nan")

    _closed_mask = df["pnl_pct"].notna()
    _exit        = df["exit_reason"].fillna("") if "exit_reason" in df.columns else ""

    hold_stats = {
        "avg_hold_hours_all" : _hold_mean(_closed_mask),
        "avg_hold_hours_win" : _hold_mean(_closed_mask & (df["pnl_usdt"] > 0)),
        "avg_hold_hours_tp1" : _hold_mean(_closed_mask & _exit.str.contains("tp1", case=False, na=False)),
        "avg_hold_hours_tp"  : _hold_mean(_closed_mask & _exit.str.contains("tp",  case=False, na=False)),
        "avg_hold_hours_sl"  : _hold_mean(_closed_mask & _exit.str.contains("sl",  case=False, na=False)),
    }

    # Fuente de verdad para decisiones: calibration.json (Binance, nunca corruptible)
    _stats_binance: dict = {}
    try:
        import json as _json
        _calib_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "calibration.json")
        if os.path.exists(_calib_path):
            with open(_calib_path, encoding="utf-8") as _f:
                _c = _json.load(_f)
            _stats_binance = {
                "win_rate":       _c.get("win_rate"),
                "rr_real":        _c.get("rr_real"),
                "expectancy":     _c.get("expectancy"),
                "kelly":          _c.get("kelly_fraction"),
                "leverage":       _c.get("leverage_optimo"),
                "pesos":          _c.get("pesos_score") or _c.get("pesos"),
                "mejores_horas":  _c.get("mejores_horas_utc"),
                "peores_horas":   _c.get("peores_horas_utc"),
                "fuente":         _c.get("fuente", "unknown"),
                "actualizado_en": _c.get("actualizado_en"),
            }
    except Exception:
        pass

    return {
        "ok"           : True,
        "n_trades"     : gs.get("n_trades", 0),
        "global"       : gs,
        "by_signal"    : by_sig,
        "by_symbol"    : by_sym,
        "by_hour"      : by_hr,
        "filter"       : fil,
        "recs"         : recs,
        "health"       : hs,
        "winner_stats" : ws,
        "pnl_drivers"  : drivers,
        "hold_stats"   : hold_stats,
        "binance"      : _stats_binance,   # fuente de verdad — Binance histórico
        "elapsed_s"    : round(time.time() - t0, 2),
        "timestamp"    : time.time(),
    }
