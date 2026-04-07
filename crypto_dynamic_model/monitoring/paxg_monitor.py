"""
monitoring/paxg_monitor.py
==========================
Dashboard post-trade del sistema dual PAXG.

CSV como event log (fuente de verdad), este modulo como consumer.
Migracion a tiempo real: reemplazar _cargar_csv() por stream reader.

FIX monitor sistema dual PAXG — 2026-04-07
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


class PaxgMonitor:
    """
    Monitor post-trade del sistema dual base + premium.

    Uso:
        monitor = PaxgMonitor(csv_path, cal_path)
        monitor.imprimir_dashboard()
        alertas = monitor.verificar_alertas()
        reporte = monitor.reporte_completo()
    """

    def __init__(
        self,
        csv_path: str | Path,
        cal_path: str | Path | None = None,
        symbol: str = "PAXG/USDT",
    ):
        self.csv_path = Path(csv_path)
        self.cal_path = Path(cal_path) if cal_path else None
        self.symbol = symbol
        self.df = self._cargar_csv()
        self.cal = self._cargar_cal()

    # ── Carga de datos ────────────────────────────────────────────────────

    def _cargar_csv(self) -> pd.DataFrame:
        """
        Carga el CSV de paper trading.
        Punto de extension: reemplazar por stream reader para tiempo real.
        """
        if not self.csv_path.exists():
            return pd.DataFrame()

        df = pd.read_csv(self.csv_path)

        # Filtrar solo el simbolo objetivo
        if "symbol" in df.columns:
            df = df[df["symbol"] == self.symbol].copy()

        # Solo trades cerrados
        if "event" in df.columns:
            df = df[df["event"] == "CLOSE"].copy()

        if df.empty:
            return df

        # Defaults para columnas que pueden faltar
        if "tier" not in df.columns:
            df["tier"] = "base"
        if "risk_factor" not in df.columns:
            df["risk_factor"] = 1.0
        if "pnl_usdt" not in df.columns:
            df["pnl_usdt"] = 0.0

        # Ordenar cronologicamente
        if "timestamp_utc" in df.columns:
            df["_ts"] = pd.to_datetime(df["timestamp_utc"], errors="coerce")
            df = df.sort_values("_ts")

        df["ganador"] = (df["pnl_usdt"] > 0).astype(int)
        df = df.reset_index(drop=True)
        return df

    def _cargar_cal(self) -> dict:
        if self.cal_path and self.cal_path.exists():
            with open(self.cal_path, encoding="utf-8") as f:
                return json.load(f)
        return {}

    # ── Metricas core ─────────────────────────────────────────────────────

    @staticmethod
    def _enorm(df_sub: pd.DataFrame) -> dict:
        """E_norm y metricas basicas de un subconjunto."""
        n = len(df_sub)
        pnl = float(df_sub["pnl_usdt"].sum()) if n > 0 else 0.0

        if n < 3:
            return {"n": n, "wr": None, "rr": None, "enorm": None, "pnl": pnl}

        wr = float(df_sub["ganador"].mean())
        wins = df_sub.loc[df_sub["ganador"] == 1, "pnl_usdt"]
        loss = df_sub.loc[df_sub["ganador"] == 0, "pnl_usdt"].abs()

        if len(wins) == 0 or len(loss) == 0:
            return {"n": n, "wr": round(wr, 4), "rr": 0.0, "enorm": 0.0, "pnl": round(pnl, 4)}

        rr = float(wins.mean() / max(loss.mean(), 1e-10))
        num = wr * rr - (1 - wr)
        den = wr * rr + (1 - wr)
        enorm = num / max(den, 1e-10)

        return {
            "n": n,
            "wr": round(wr, 4),
            "rr": round(rr, 3),
            "enorm": round(enorm, 4),
            "pnl": round(pnl, 4),
        }

    @staticmethod
    def _basico(df_sub: pd.DataFrame) -> dict:
        """
        Metricas validas con cualquier N, incluso N=1.
        Complementa E_norm para N bajo.

        FIX metricas N bajo — 2026-04-07
        """
        n = len(df_sub)
        if n == 0:
            return {"n": 0, "wins": 0, "losses": 0,
                    "wr_raw": None, "avg_r": None,
                    "pnl": 0.0, "direccion": "SIN DATOS"}

        wins = int((df_sub["pnl_usdt"] > 0).sum())
        losses = n - wins
        wr_raw = wins / n
        avg_r = round(float(df_sub["pnl_usdt"].mean()), 4)

        if n < 5:
            if wins == n:
                direccion = f"senal debil positiva ({wins}/{n}W)"
            elif losses == n:
                direccion = f"senal debil negativa ({losses}/{n}L)"
            else:
                direccion = f"mixto ({wins}W/{losses}L)"
        elif wr_raw >= 0.55:
            direccion = "positivo"
        elif wr_raw >= 0.45:
            direccion = "neutral"
        else:
            direccion = "negativo"

        return {"n": n, "wins": wins, "losses": losses,
                "wr_raw": round(wr_raw, 3), "avg_r": avg_r,
                "pnl": round(float(df_sub["pnl_usdt"].sum()), 4),
                "direccion": direccion}

    def metricas_por_tier(self) -> dict:
        """Metricas separadas base / premium / TOTAL."""
        resultado = {}
        for tier in ["base", "premium", "TOTAL"]:
            sub = self.df if tier == "TOTAL" else self.df[self.df["tier"] == tier]
            resultado[tier] = {**self._enorm(sub), "basico": self._basico(sub)}
        return resultado

    def rolling_enorm(self, window: int = 20) -> list[float | None]:
        """E_norm en ventana movil de N trades."""
        if len(self.df) < window:
            return []
        result = []
        for i in range(window, len(self.df) + 1):
            m = self._enorm(self.df.iloc[i - window:i])
            result.append(m["enorm"])
        return result

    # ── Riesgo ────────────────────────────────────────────────────────────

    def losing_streaks(self) -> dict:
        """Max y current losing streak."""
        if len(self.df) == 0:
            return {"max_streak": 0, "current_streak": 0}

        gans = self.df["ganador"].values
        max_s = cur = temp = 0
        for g in gans:
            if g == 0:
                temp += 1
                max_s = max(max_s, temp)
            else:
                temp = 0

        for g in reversed(gans):
            if g == 0:
                cur += 1
            else:
                break

        return {"max_streak": max_s, "current_streak": cur}

    # ── Actividad ─────────────────────────────────────────────────────────

    def trades_por_semana(self) -> float:
        if "_ts" not in self.df.columns or len(self.df) == 0:
            return 0.0
        ts = self.df["_ts"].dropna()
        if len(ts) < 2:
            return 0.0
        rango_dias = max((ts.max() - ts.min()).days, 1)
        return round(len(self.df) / rango_dias * 7, 2)

    def days_since_last_trade(self) -> float | None:
        """
        Dias desde el ultimo trade cerrado. None si no hay trades.

        FIX days_since_last_trade — 2026-04-07
        """
        if "_ts" not in self.df.columns or len(self.df) == 0:
            return None
        ts = self.df["_ts"].dropna()
        if len(ts) == 0:
            return None
        ultimo = ts.max()
        if pd.isna(ultimo):
            return None
        delta = datetime.now(tz=ultimo.tzinfo) - ultimo if ultimo.tzinfo else datetime.now() - ultimo
        return round(delta.total_seconds() / 86400, 1)

    def premium_ratio(self) -> float:
        if len(self.df) == 0:
            return 0.0
        return round((self.df["tier"] == "premium").sum() / len(self.df), 3)

    # ── Alertas ───────────────────────────────────────────────────────────

    def verificar_alertas(self) -> list[dict]:
        alertas: list[dict] = []
        tiers = self.metricas_por_tier()
        streaks = self.losing_streaks()
        tpw = self.trades_por_semana()

        m_prem = tiers.get("premium", {})
        m_base = tiers.get("base", {})

        # ALERTA 1 — Premium degrada
        if m_prem.get("n", 0) >= 20 and (m_prem.get("enorm") or 0) < 0.30:
            alertas.append({
                "nivel": "CRITICA",
                "codigo": "PREMIUM_DEGRADA",
                "mensaje": f"E_premium={m_prem.get('enorm', 'N/A')} < 0.30 con N={m_prem['n']}",
                "accion": "Reducir premium_multiplier a 1.0",
            })

        # ALERTA 2 — Base falla
        if m_base.get("n", 0) >= 10 and (m_base.get("enorm") or 0) < 0.20:
            alertas.append({
                "nivel": "CRITICA",
                "codigo": "BASE_FALLA",
                "mensaje": f"E_base={m_base.get('enorm', 'N/A')} < 0.20 con N={m_base['n']}",
                "accion": "STOP trading o reducir riesgo global",
            })

        # ALERTA 3 — Frecuencia cae
        TPW_MIN = 0.5
        if len(self.df) >= 5 and tpw < TPW_MIN:
            alertas.append({
                "nivel": "AVISO",
                "codigo": "FRECUENCIA_BAJA",
                "mensaje": f"Trades/semana={tpw:.2f} < {TPW_MIN}",
                "accion": "Verificar pipeline y conectividad",
            })

        # ALERTA 4 — Losing streak
        if streaks["current_streak"] >= 5:
            alertas.append({
                "nivel": "AVISO",
                "codigo": "LOSING_STREAK",
                "mensaje": f"Racha perdedora actual: {streaks['current_streak']}",
                "accion": "Revisar condiciones de mercado",
            })

        # FIX alerta temprana premium — 2026-04-07
        # ALERTA 5 — Premium deteriora con N bajo (senal temprana)
        m_prem_basico = tiers.get("premium", {}).get("basico", {})
        n_pb = m_prem_basico.get("n", 0)
        wr_pb = m_prem_basico.get("wr_raw")
        if 5 <= n_pb < 20 and wr_pb is not None and wr_pb < 0.40:
            alertas.append({
                "nivel": "AVISO",
                "codigo": "PREMIUM_DETERIORA_TEMPRANO",
                "mensaje": (f"WR_premium={wr_pb*100:.1f}% < 40% con N={n_pb} "
                            f"(senal temprana, no definitiva)"),
                "accion": ("Observar proximos trades. "
                           "No cambiar parametros todavia. "
                           "Alerta definitiva en N>=20."),
            })

        # FIX alerta silencio prolongado — 2026-04-07
        # ALERTA 6 — Silencio prolongado
        DIAS_MAX = 14
        days_since = self.days_since_last_trade()
        if days_since is not None and days_since > DIAS_MAX:
            alertas.append({
                "nivel": "AVISO",
                "codigo": "SILENCIO_PROLONGADO",
                "mensaje": f"Ultimo trade hace {days_since:.1f} dias (umbral: {DIAS_MAX}d)",
                "accion": "Verificar pipeline, gates y filtros activos.",
            })

        return alertas

    # ── Criterio de escalado ──────────────────────────────────────────────

    def criterio_escalado(self) -> dict:
        """Evalua si el sistema esta listo para subir 1.5x -> 2.0x."""
        tiers = self.metricas_por_tier()
        rolling = self.rolling_enorm(window=20)
        m_prem = tiers.get("premium", {})

        n_ok = m_prem.get("n", 0) >= 30
        e_ok = (m_prem.get("enorm") or 0) >= 0.50
        roll_ok = len(rolling) > 0 and rolling[-1] is not None and rolling[-1] >= 0.40

        return {
            "listo": n_ok and e_ok and roll_ok,
            "n_premium": m_prem.get("n", 0),
            "n_min": 30,
            "e_premium": m_prem.get("enorm"),
            "e_min": 0.50,
            "rolling_e_last": round(rolling[-1], 4) if rolling and rolling[-1] is not None else None,
            "rolling_min": 0.40,
            "n_ok": n_ok,
            "e_ok": e_ok,
            "roll_ok": roll_ok,
        }

    # ── Reporte completo ──────────────────────────────────────────────────

    def reporte_completo(self) -> dict:
        return {
            "timestamp": datetime.now().isoformat(),
            "symbol": self.symbol,
            "n_total": len(self.df),
            "tiers": self.metricas_por_tier(),
            "streaks": self.losing_streaks(),
            "trades_por_semana": self.trades_por_semana(),
            "premium_ratio": self.premium_ratio(),
            "days_since_last_trade": self.days_since_last_trade(),
            "alertas": self.verificar_alertas(),
            "escalado": self.criterio_escalado(),
        }

    # ── Dashboard consola ─────────────────────────────────────────────────

    def imprimir_dashboard(self) -> None:
        r = self.reporte_completo()

        print("=" * 60)
        print(f"  PAXG MONITOR -- {r['timestamp'][:19]}")
        print("=" * 60)
        days = r.get("days_since_last_trade")
        days_str = f"{days:.1f}d ago" if days is not None else "N/A"

        print(f"  Trades totales: {r['n_total']}")
        print(f"  Trades/semana:  {r['trades_por_semana']}")
        print(f"  Premium ratio:  {r['premium_ratio']*100:.1f}%")
        print(f"  Ultimo trade:   {days_str}")
        print()

        print(f"  {'Tier':<12} {'N':>4} {'WR':>7} {'RR':>6} {'E_norm':>14} {'PnL':>9}")
        print("  " + "-" * 56)
        for tier, m in r["tiers"].items():
            if m["n"] == 0:
                continue
            wr_s = f"{m['wr']*100:.1f}%" if m["wr"] is not None else "  N/A"
            rr_s = f"{m['rr']:.2f}x" if m["rr"] is not None else "  N/A"
            if m["enorm"] is not None:
                e_s = f"{m['enorm']:+.4f}"
            else:
                b = m.get("basico", {})
                e_s = f"[{b.get('direccion', '?')}]"
            print(f"  {tier:<12} {m['n']:>4} {wr_s:>7} {rr_s:>6} {e_s:>14} ${m['pnl']:>+8.2f}")

        streaks = r["streaks"]
        print(f"\n  Max losing streak:     {streaks['max_streak']}")
        print(f"  Current losing streak: {streaks['current_streak']}")

        alertas = r["alertas"]
        if alertas:
            print(f"\n  ALERTAS ACTIVAS ({len(alertas)}):")
            for a in alertas:
                print(f"    [{a['nivel']}] {a['codigo']}")
                print(f"      {a['mensaje']}")
                print(f"      -> {a['accion']}")
        else:
            print(f"\n  Sin alertas activas")

        esc = r["escalado"]
        print(f"\n  CRITERIO ESCALADO 1.5x -> 2.0x:")
        check = lambda ok: "OK" if ok else "--"
        print(f"    N premium >= 30:   {check(esc['n_ok']):>4}  ({esc['n_premium']}/{esc['n_min']})")
        e_str = f"{esc['e_premium']:.3f}" if esc["e_premium"] is not None else "N/A"
        print(f"    E premium >= 0.50: {check(esc['e_ok']):>4}  ({e_str})")
        r_str = f"{esc['rolling_e_last']:.3f}" if esc["rolling_e_last"] is not None else "N/A"
        print(f"    Rolling E >= 0.40: {check(esc['roll_ok']):>4}  ({r_str})")
        print(f"    -> {'LISTO para 2.0x' if esc['listo'] else 'NO -- acumular mas datos'}")
        print("=" * 60)
