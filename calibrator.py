"""
calibrator.py — Sistema de calibración de pesos del scanner (Mejora E)
=======================================================================
Lee trades_log.jsonl (generado por el bot en vivo o por historical_bootstrap.py)
y genera calibration.json con:
  - Pesos optimizados para cada componente del score (M, V, A, E, MA)
  - Análisis de precisión de P(TP1)
  - Matriz de Markov de transiciones WIN/LOSS por símbolo
  - PnL medio por hora UTC y fase BTC

Uso:
  python calibrator.py                # recalibracion manual
  from calibrator import Calibrator   # uso programático

Secuencia de arranque:
  1. python historical_bootstrap.py   → genera trades_log.jsonl + calibration.json v1
  2. python main_unified.py           → lee calibration.json, opera con pesos calibrados
  Cada 100 trades reales → recalibración automática en background
"""

import json
import os
import statistics
import threading
from collections import defaultdict
from datetime import datetime, timezone

TRADE_LOG   = "trades_log.jsonl"
CALIB_FILE  = "calibration.json"
MIN_TRADES  = 100     # mínimo para recalibrar (menos datos = pesos ruidosos)
MIN_COMP_TRADES = 30  # mínimo por componente para incluirlo en correlación

PESOS_DEFAULT = {
    "M":  0.30,
    "V":  0.25,
    "A":  0.20,
    "E":  0.15,
    "MA": 0.10,
}

# Factor de suavizado: nuevo = anterior × (1 - SMOOTH) + calibrado × SMOOTH
SMOOTH_FACTOR = 0.30


class Calibrator:

    # ── Carga de datos ─────────────────────────────────────────

    def cargar_trades(self) -> list[dict]:
        """
        Lee trades_log.jsonl y construye trades completos emparejando
        eventos OPEN y CLOSE por id.
        Agrega campo 'ganado': 1 si resultado empieza con 'TP', 0 si no.
        """
        if not os.path.exists(TRADE_LOG):
            return []

        opens:  dict[str, dict] = {}
        trades: list[dict]      = []

        try:
            with open(TRADE_LOG, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    ev  = rec.get("event", "")
                    tid = str(rec.get("id", rec.get("symbol", ""))) + str(rec.get("ts", ""))

                    if ev == "OPEN":
                        opens[tid] = rec
                    elif ev == "CLOSE":
                        # Intentar emparejar por id + símbolo
                        matched_key = None
                        sym  = rec.get("symbol", "")
                        for k, o in opens.items():
                            if o.get("symbol") == sym and not o.get("_matched"):
                                matched_key = k
                                break

                        if matched_key:
                            o = opens[matched_key]
                            o["_matched"] = True
                            resultado = rec.get("resultado", "")
                            trade = {
                                **o,
                                "resultado":   resultado,
                                "pnl_usdt":    rec.get("pnl_usdt", 0.0),
                                "duracion_seg":rec.get("duracion_seg", 0),
                                "ganado":      1 if str(resultado).startswith("TP") else 0,
                                "fuente":      o.get("fuente", "real"),
                            }
                            trades.append(trade)

        except Exception as e:
            import logging
            logging.getLogger(__name__).warning("[CALIB] Error leyendo trades_log: %s", e)

        return trades

    # ── Calibración de pesos ───────────────────────────────────

    def calibrar_pesos(self, trades: list[dict]) -> dict:
        """
        Calcula correlación de Pearson entre cada score_X y el campo 'ganado'.
        Normaliza correlaciones a 100% para obtener nuevos pesos.
        Aplica suavizado: nuevo = anterior × 0.70 + calibrado × 0.30.
        """
        componentes = ["M", "V", "A", "E", "MA"]
        correlaciones: dict[str, float] = {}
        pesos_anteriores = self.cargar_calibracion().get("pesos", PESOS_DEFAULT)

        for comp in componentes:
            campo = f"score_{comp}"
            xs = [float(t.get(campo, 0.0)) for t in trades if t.get(campo) is not None]
            ys = [float(t.get("ganado", 0))  for t in trades if t.get(campo) is not None]

            if len(xs) < MIN_COMP_TRADES:
                # No hay suficientes datos — mantener peso anterior
                correlaciones[comp] = pesos_anteriores.get(comp, PESOS_DEFAULT[comp])
                continue

            try:
                r = statistics.correlation(xs, ys)
                # Asegurar que la correlación sea positiva (score alto → más ganancias)
                correlaciones[comp] = max(0.01, r)
            except (statistics.StatisticsError, ValueError):
                correlaciones[comp] = pesos_anteriores.get(comp, PESOS_DEFAULT[comp])

        # Normalizar a suma = 1.0
        total_corr = sum(correlaciones.values())
        if total_corr <= 0:
            return pesos_anteriores

        pesos_calibrados = {c: v / total_corr for c, v in correlaciones.items()}

        # Suavizado: conserva 70% del anterior, aplica 30% del nuevo
        pesos_suavizados: dict[str, float] = {}
        for comp in componentes:
            ant  = pesos_anteriores.get(comp, PESOS_DEFAULT[comp])
            cal  = pesos_calibrados.get(comp, PESOS_DEFAULT[comp])
            pesos_suavizados[comp] = ant * (1 - SMOOTH_FACTOR) + cal * SMOOTH_FACTOR

        # Re-normalizar tras suavizado
        total_suav = sum(pesos_suavizados.values())
        if total_suav > 0:
            pesos_suavizados = {c: v / total_suav for c, v in pesos_suavizados.items()}

        return pesos_suavizados

    # ── Precisión de P(TP1) ────────────────────────────────────

    def calibrar_precision_p_tp(self, trades: list[dict]) -> dict:
        """
        Agrupa trades por bucket de p_tp1_estimada (redondear a 0.1).
        Por bucket con >= 10 trades: calcula p_real = ganados / total.
        Retorna dict {bucket: {p_estimada, p_real, n}} para análisis de sesgo.
        """
        buckets: dict[float, list] = defaultdict(list)
        for t in trades:
            p_est = t.get("p_tp1_estimada", 0.0)
            if p_est:
                bucket = round(round(float(p_est), 1), 1)
                buckets[bucket].append(t.get("ganado", 0))

        resultado = {}
        for bucket, ganados in sorted(buckets.items()):
            if len(ganados) >= 10:
                p_real = sum(ganados) / len(ganados)
                resultado[str(bucket)] = {
                    "p_estimada": bucket,
                    "p_real":     round(p_real, 3),
                    "n":          len(ganados),
                    "sesgo":      round(p_real - bucket, 3),
                }
        return resultado

    # ── Matriz de Markov ───────────────────────────────────────

    def construir_matriz_markov(self, trades: list[dict]) -> dict:
        """
        Por símbolo: tasas de transición WIN→WIN, WIN→LOSS, LOSS→WIN, LOSS→LOSS.
        Solo incluye pares con >= 20 trades.
        """
        por_simbolo: dict[str, list] = defaultdict(list)
        for t in sorted(trades, key=lambda x: x.get("ts", "")):
            sym = t.get("symbol", "")
            if sym:
                por_simbolo[sym].append(t.get("ganado", 0))

        resultado = {}
        for sym, seq in por_simbolo.items():
            if len(seq) < 20:
                continue
            ww = wl = lw = ll = 0
            for i in range(len(seq) - 1):
                cur, nxt = seq[i], seq[i + 1]
                if   cur == 1 and nxt == 1: ww += 1
                elif cur == 1 and nxt == 0: wl += 1
                elif cur == 0 and nxt == 1: lw += 1
                else:                       ll += 1
            total_wins   = ww + wl
            total_losses = lw + ll
            resultado[sym] = {
                "WW": round(ww / total_wins,   3) if total_wins   > 0 else 0,
                "WL": round(wl / total_wins,   3) if total_wins   > 0 else 0,
                "LW": round(lw / total_losses, 3) if total_losses > 0 else 0,
                "LL": round(ll / total_losses, 3) if total_losses > 0 else 0,
                "n":  len(seq),
            }
        return resultado

    # ── PnL por hora y fase ────────────────────────────────────

    def calcular_pnl_rate(self, trades: list[dict]) -> dict:
        """
        Agrupa por hora_utc y btc_phase.
        Calcula pnl_medio por grupo (solo grupos con >= 5 trades).
        """
        por_hora:  dict[int,  list] = defaultdict(list)
        por_fase:  dict[str,  list] = defaultdict(list)

        for t in trades:
            pnl = t.get("pnl_usdt", 0.0)
            h   = t.get("hora_utc")
            if h is not None:
                por_hora[int(h)].append(float(pnl))
            fase = t.get("btc_phase", "")
            if fase:
                por_fase[fase].append(float(pnl))

        def _agg(d):
            return {
                str(k): {"pnl_medio": round(statistics.mean(v), 4), "n": len(v)}
                for k, v in d.items() if len(v) >= 5
            }

        horas = _agg(por_hora)
        fases = _agg(por_fase)

        mejores_horas = sorted(horas, key=lambda h: horas[h]["pnl_medio"], reverse=True)[:3]
        peores_horas  = sorted(horas, key=lambda h: horas[h]["pnl_medio"])[:3]

        return {
            "por_hora":      horas,
            "por_fase":      fases,
            "mejores_horas": mejores_horas,
            "peores_horas":  peores_horas,
        }

    # ── Pipeline principal ─────────────────────────────────────

    def ejecutar(self) -> "dict | None":
        """
        Pipeline principal de calibración.
        1. Cargar trades
        2. Si < MIN_TRADES: loggear y retornar None
        3. Calcular pesos, precision_p_tp, markov, pnl_rate
        4. Guardar calibration.json
        5. Loggear cambios de pesos
        """
        import logging
        log = logging.getLogger(__name__)

        trades = self.cargar_trades()
        n      = len(trades)

        if n < MIN_TRADES:
            log.info("[CALIB] Solo %d trades — mínimo %d para recalibrar", n, MIN_TRADES)
            return None

        pesos_ant    = self.cargar_calibracion().get("pesos", PESOS_DEFAULT)
        pesos_nuevos = self.calibrar_pesos(trades)

        log.info("[CALIB] Recalibrando con %d trades", n)
        for comp, nuevo in pesos_nuevos.items():
            ant = pesos_ant.get(comp, PESOS_DEFAULT[comp])
            log.info("[CALIB]   %s: %.3f → %.3f  (Δ%+.3f)", comp, ant, nuevo, nuevo - ant)

        # FIX calibrator preserve — 2026-04-04: leer claves externas antes de sobrescribir.
        # El calibrador solo gestiona ts/n_trades/pesos/precision_p_tp/markov/pnl_rate.
        # Claves como ode_config, ews_config, entrada_diferida, TP*_ATR_MULT son
        # escritas manualmente y NO deben ser borradas en cada recalibración.
        _claves_propias = {"ts", "n_trades", "pesos", "precision_p_tp", "markov", "pnl_rate"}
        _existente: dict = {}
        if os.path.exists(CALIB_FILE):
            try:
                with open(CALIB_FILE, encoding="utf-8") as _f:
                    _existente = json.load(_f)
            except Exception:
                _existente = {}
        # Preservar claves externas (cualquier clave que no gestiona el calibrador)
        _externas = {k: v for k, v in _existente.items() if k not in _claves_propias}

        resultado = {
            "ts":          datetime.now(timezone.utc).isoformat(),
            "n_trades":    n,
            "pesos":       {c: round(v, 4) for c, v in pesos_nuevos.items()},
            "precision_p_tp": self.calibrar_precision_p_tp(trades),
            "markov":      self.construir_matriz_markov(trades),
            "pnl_rate":    self.calcular_pnl_rate(trades),
        }
        resultado.update(_externas)  # re-insertar ode_config, ews_config, etc.

        try:
            with open(CALIB_FILE, "w", encoding="utf-8") as f:
                json.dump(resultado, f, indent=2, ensure_ascii=False)
            log.info("[CALIB] %s actualizado", CALIB_FILE)
        except Exception as e:
            log.error("[CALIB] Error guardando %s: %s", CALIB_FILE, e)

        return resultado

    def cargar_calibracion(self) -> dict:
        """Lee calibration.json. Si no existe, retorna pesos por defecto."""
        if not os.path.exists(CALIB_FILE):
            return {"pesos": PESOS_DEFAULT}
        try:
            with open(CALIB_FILE, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {"pesos": PESOS_DEFAULT}


def disparar_calibracion_en_background() -> None:
    """
    Llamar desde paper_trader.py cada vez que se cierran 100 trades.
    Ejecuta Calibrator().ejecutar() en un thread daemon para no bloquear el bot.
    """
    import logging
    logging.getLogger(__name__).info("[CALIB] Disparando recalibración en background")
    threading.Thread(target=Calibrator().ejecutar, daemon=True, name="calibrator").start()


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = Calibrator().ejecutar()
    if result:
        print(f"[CALIB] Calibración completada. Pesos: {result['pesos']}")
    else:
        print(f"[CALIB] No se pudo calibrar (menos de {MIN_TRADES} trades).")
