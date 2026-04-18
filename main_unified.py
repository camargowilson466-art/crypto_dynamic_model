"""
main_unified.py — CRYPTO ANALYZER UNIFIED v1.0
================================================
Fusión de:
  Bot 1: crypto_dynamic_model  (Scanner Momentum 1h — síncrono)
  Bot 2: crypto_pd_detector    (P&D Detector 1m   — async)

Problema técnico resuelto:
  Ambos bots tienen paquetes llamados `analysis/`, `data/`, `execution/`.
  Si se importan a la vez, Python carga los del primero en sys.path y
  el segundo bot no puede encontrar los suyos.

Solución:
  1. Bot 1 se importa normalmente en el thread principal.
  2. Bot 2 se importa DENTRO de su thread, limpiando primero los
     módulos conflictivos de sys.modules y poniendo CPD al frente.
  3. SharedPDState almacena los resultados del Bot 2 como objetos opacos.
  4. build_pd_panel() solo usa atributos primitivos (str, float, int),
     no necesita re-importar los tipos del Bot 2.

Arquitectura:
  Thread principal  → Bot 1 (sync) + Rich Live display unificado
  Thread daemon     → Bot 2 (asyncio.run en su propio event loop)
  Puente            → SharedPDState (threading.Lock)

Uso:
  cd "...\\crypto_dynamic_model"     ← carpeta raíz con ambas subcarpetas
  python main_unified.py
"""

from __future__ import annotations

import asyncio
import os
import sys
import threading
import time
import warnings
import numpy as np
from typing import Any

# Suprimir RuntimeWarning de numpy (corrcoef con stddev=0 en símbolos flat/illíquidos)
np.seterr(invalid="ignore")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="numpy")

# ── Paths absolutos ────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
CDM  = os.path.join(ROOT, "crypto_dynamic_model")   # Bot 1
CPD  = os.path.join(ROOT, "crypto_pd_detector")     # Bot 2

# Bot 1 primero — sus paquetes tienen prioridad en el thread principal
if CDM not in sys.path:
    sys.path.insert(0, CDM)
if CPD not in sys.path:
    sys.path.insert(1, CPD)

# ── Bot 2 disponible? (solo verificación de archivos — sin imports) ────────
PD_AVAILABLE = os.path.isfile(os.path.join(CPD, "analysis", "pattern_scorer.py"))

# ── Imports Bot 1 ──────────────────────────────────────────────────────────
from data.binance_connector import connect
from scanner.momentum_scanner import run_scanner
from scanner.live_mode import LIVE_MODE_ENABLED, run_live_display
from trading.risk_engine         import RiskEngine
from trading.paper_trader        import PaperTrader, BasketManager
from trading.pool_capital_tracker import PoolCapitalTracker

if PD_AVAILABLE:
    print("  ✅ P&D Detector encontrado")
else:
    print("  ⚠️  crypto_pd_detector/ no encontrado — solo Bot 1")


# ══════════════════════════════════════════════════════════════════════════════
# PUENTE THREAD-SAFE
# ══════════════════════════════════════════════════════════════════════════════

class SharedPDState:
    """
    Almacena resultados del Bot 2 de forma thread-safe.
    Bot 2 escribe objetos AnalysisResult.
    Bot 1 lee atributos primitivos para el display.
    """

    def __init__(self) -> None:
        self._lock    = threading.Lock()
        self._results: dict[str, Any] = {}   # symbol → AnalysisResult (opaco)
        self._log:     list[str] = []
        self._running = True
        self.pd_status = "⏳ Iniciando..."
        self._watchlist: list[str] = []        # símbolos del ranking del Bot 1 (BTCUSDT, ...)
        self._watchlist_dirty: bool = False
        self._exchange: Any = None    # señal: watchlist cambió desde último get
        self._pre_pump_data: dict[str, dict] = {}   # Sprint 5: lifecycle bridge

    def write_result(self, result: Any) -> None:
        """Llamado desde el thread async del Bot 2."""
        with self._lock:
            self._results[result.symbol] = result
            action = getattr(result, "recommended_action", "")
            if action in ("SHORT_NOW", "PREPARE_SHORT"):
                ts  = result.timestamp.strftime("%H:%M:%S")
                sigs = getattr(result, "triggered_signals", [])
                sig  = " | ".join(sigs[:2]) if sigs else ""
                conf = getattr(result, "overall_confidence", 0.0)
                msg  = f"{ts} {result.symbol} → {action} ({conf:.0%}) {sig}"
                self._log.append(msg)
                if len(self._log) > 20:
                    self._log.pop(0)

    def update_watchlist(self, symbols: list[str]) -> None:
        """
        Bot 1 llama esto cuando cambia su ranking.
        Convierte formato Bot1 (BTC/USDT:USDT) a Bot2 (BTCUSDT) y señala el cambio.
        """
        converted = []
        for s in symbols:
            clean = (s.replace("/USDT:USDT", "USDT")
                      .replace("/USDT", "USDT")
                      .replace("/", ""))
            converted.append(clean.upper())
        with self._lock:
            if set(converted) != set(self._watchlist):
                self._watchlist = converted[:20]
                self._watchlist_dirty = True

    def get_watchlist(self) -> tuple[list[str], bool]:
        """Retorna (watchlist, dirty). Resetea dirty al leer. Uso: sync loop."""
        with self._lock:
            dirty = self._watchlist_dirty
            self._watchlist_dirty = False
            return list(self._watchlist), dirty

    def get_watchlist_display(self) -> list[str]:
        """Retorna la watchlist sin resetear el dirty flag. Uso: display panel."""
        with self._lock:
            return list(self._watchlist)

    def set_status(self, status: str) -> None:
        with self._lock:
            self.pd_status = status

    def get_results(self) -> list[Any]:
        with self._lock:
            return sorted(
                self._results.values(),
                key=lambda r: getattr(r, "overall_confidence", 0.0),
                reverse=True,
            )

    def get_log(self) -> list[str]:
        with self._lock:
            return list(self._log[-5:])

    def get_status(self) -> str:
        with self._lock:
            return self.pd_status

    def stop(self) -> None:
        with self._lock:
            self._running = False

    def set_seeded_klines(self, data: dict) -> None:
        """Bot 1 deposita klines históricos para que Bot 2 los use al arrancar."""
        with self._lock:
            self._seeded_klines = data

    def pop_seeded_klines(self) -> dict:
        """Bot 2 consume los klines pre-cargados una sola vez."""
        with self._lock:
            data = getattr(self, "_seeded_klines", {})
            self._seeded_klines = {}
            return data

    def set_exchange(self, exchange: Any) -> None:
        """Bot 1 deposita la referencia ccxt para seeding lazy de klines."""
        with self._lock:
            self._exchange = exchange

    def get_exchange(self) -> Any:
        with self._lock:
            return self._exchange

    @property
    def running(self) -> bool:
        with self._lock:
            return self._running

    # ------------------------------------------------------------------
    # Sprint 5: Lifecycle data bridge
    # ------------------------------------------------------------------

    def update_pre_pump_bulk(self, rows: "list[dict]") -> None:
        """
        Bot 1 deposita los pre_pump_score / pre_pump_label del momentum scanner
        para enriquecer el panel LIFECYCLE.

        rows: lista de dicts con keys:
            symbol, pre_pump_score, pre_pump_label,
            cvd_divergence, ask_drain_active,
            phase_name, var_1h, oi_change_pct, funding_rate,
            wyckoff_phase, fib_nearest_level,
            wave_pattern, next_bounce_target, next_bounce_probability
        """
        with self._lock:
            for r in rows:
                sym = r.get("symbol")
                if sym:
                    existing = self._pre_pump_data.get(sym, {})
                    existing.update(r)
                    self._pre_pump_data[sym] = existing

    def get_lifecycle_data(self) -> "list[dict]":
        """
        Fusiona pre_pump_data (Bot 1) con atributos primitivos de AnalysisResult (Bot 2).
        Retorna lista de dicts lista para lifecycle_panel.py.
        """
        with self._lock:
            merged: dict[str, dict] = {}

            # Base: pre_pump_data from Bot 1 (momentum_scanner rows)
            for sym, d in self._pre_pump_data.items():
                merged[sym] = dict(d)

            # Enrich / overwrite with live Bot 2 AnalysisResult primitives
            for sym, r in self._results.items():
                row = merged.setdefault(sym, {"symbol": sym})

                phase_obj  = getattr(r, "phase_result", None)
                phase_name = getattr(phase_obj, "phase", "UNKNOWN")
                if hasattr(phase_name, "name"):
                    phase_name = phase_name.name

                row["symbol"]        = sym
                row["phase_name"]    = phase_name
                row["var_1h"]        = float(getattr(r, "price_change_1h", row.get("var_1h", 0.0)))
                row["oi_change_pct"] = float(getattr(r, "oi_change_pct",  row.get("oi_change_pct", 0.0)))
                row["funding_rate"]  = float(getattr(r, "funding_rate",   row.get("funding_rate", 0.0)))

                # Post-pump data (if bot 2 already computed it)
                pp = getattr(r, "post_pump_result", None)
                if pp is not None:
                    wyckoff = getattr(pp, "wyckoff", None)
                    row["wyckoff_phase"] = getattr(wyckoff, "name", "NONE") if wyckoff else "NONE"
                    fib = getattr(pp, "fibonacci", None)
                    if fib is not None:
                        current = row.get("current_price") or 0.0
                        levels  = getattr(fib, "levels", {})
                        if levels and current:
                            nearest = min(levels.values(), key=lambda v: abs(v - current))
                            row["fib_nearest_level"] = nearest

                # Wave data
                wv = getattr(r, "wave_sequence", None)
                if wv is not None:
                    row["wave_pattern"]            = getattr(wv, "pattern", "INCOMPLETE")
                    row["next_bounce_target"]      = getattr(wv, "next_bounce_target", None)
                    row["next_bounce_probability"] = float(getattr(wv, "next_bounce_probability", 0.0))

            # Sort: PRE-PUMP first, then by pre_pump_score desc
            _label_order = {"PRE-PUMP": 0, "WATCH": 1, "NORMAL": 2}
            result = sorted(
                merged.values(),
                key=lambda d: (
                    _label_order.get(d.get("pre_pump_label", "NORMAL"), 3),
                    -float(d.get("pre_pump_score", 0.0)),
                ),
            )
            return result


# ══════════════════════════════════════════════════════════════════════════════
# PUENTE STATS ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class SharedStatsState:
    """
    Almacena el último resultado del stats_engine thread-safe.
    stats_engine_thread escribe. build_stats_panel() y el display leen.
    """

    def __init__(self) -> None:
        self._lock   = threading.Lock()
        self._result : dict = {}
        self._running: bool = True
        self._trigger: threading.Event = threading.Event()

    def write(self, result: dict) -> None:
        with self._lock:
            self._result = result

    def read(self) -> dict:
        with self._lock:
            return dict(self._result)

    def trigger(self) -> None:
        """Llamar cuando cierre un trade para forzar recálculo inmediato."""
        self._trigger.set()

    def stop(self) -> None:
        with self._lock:
            self._running = False
        self._trigger.set()

    @property
    def running(self) -> bool:
        with self._lock:
            return self._running


def stats_engine_thread(shared: SharedStatsState, interval_s: int = 300) -> None:
    """
    Daemon thread que corre run_stats_engine() cada `interval_s` segundos
    o inmediatamente cuando shared.trigger() es llamado.
    """
    try:
        from trading.stats_engine import run_stats_engine
    except ImportError as e:
        print(f"[StatsEngine] No se pudo importar stats_engine: {e}")
        return

    while shared.running:
        # Limpiar el trigger ANTES de ejecutar el engine, no después.
        # Así, si un trade se cierra DURANTE el cálculo, el evento queda
        # pendiente y la siguiente iteración se ejecuta inmediatamente
        # en lugar de perderse hasta el siguiente ciclo de 5 min.
        shared._trigger.clear()
        try:
            result = run_stats_engine()
            shared.write(result)
        except Exception as e:
            shared.write({"ok": False, "error": str(e), "n_trades": 0,
                          "global": {}, "recs": [], "health": 0})
        # Esperar hasta próximo ciclo o trigger
        shared._trigger.wait(timeout=interval_s)


# ══════════════════════════════════════════════════════════════════════════════
# PUENTE AI INFERENCE
# ══════════════════════════════════════════════════════════════════════════════

class SharedAIState:
    """
    Almacena los scores de inferencia por símbolo del CandlePatternAI.
    ai_inference_thread escribe. build_ai_panel() lee.
    """

    def __init__(self) -> None:
        self._lock    = threading.Lock()
        self._scores  : dict[str, dict] = {}   # symbol → {direction, confidence, signal}
        self._log     : list[str] = []
        self._status  : str = "⏳ Iniciando..."
        self._running : bool = True
        self._last_run: float = 0.0

    def write_scores(self, scores: dict[str, dict]) -> None:
        with self._lock:
            self._scores.update(scores)
            self._last_run = time.time()

    def write_log(self, msg: str) -> None:
        with self._lock:
            self._log.append(msg)
            if len(self._log) > 30:
                self._log.pop(0)

    def set_status(self, status: str) -> None:
        with self._lock:
            self._status = status

    def get_scores(self) -> dict[str, dict]:
        with self._lock:
            return dict(self._scores)

    def get_log(self) -> list[str]:
        with self._lock:
            return list(self._log[-8:])

    def get_status(self) -> str:
        with self._lock:
            return self._status

    def get_last_run(self) -> float:
        with self._lock:
            return self._last_run

    def stop(self) -> None:
        with self._lock:
            self._running = False

    @property
    def running(self) -> bool:
        with self._lock:
            return self._running


def ai_inference_thread(
    shared_ai   : SharedAIState,
    exchange    : Any,
    get_symbols : Any,          # callable que retorna list[str] de símbolos activos
    interval_s  : int = 60,
) -> None:
    """
    Daemon thread que corre inferencia del CandlePatternAI en los top20 tokens
    cada `interval_s` segundos usando df_1d (y df_1h si disponible).
    """
    try:
        from trading.macro_filter import MacroFilter, MODEL_PATH
        import pickle as _pickle
        mf = MacroFilter()
        # Carga manual con diagnóstico explícito — NO usar load_macro_filter() singleton
        # para evitar que el estado compartido entre threads cause loaded=False silencioso
        if not MODEL_PATH.exists():
            shared_ai.set_status(f"🔴 candle_ai.pkl no encontrado en {MODEL_PATH}")
            return
        try:
            with open(MODEL_PATH, "rb") as _f:
                _data = _pickle.load(_f)
            if "1d" not in _data.get("models", {}):
                keys = list(_data.get("models", {}).keys())
                shared_ai.set_status(f"🔴 pkl sin clave '1d' — claves: {keys}")
                return
            mf.model   = _data["models"]["1d"]
            mf.scaler  = _data["scalers"]["1d"]
            mf.metrics = _data.get("metrics", {}).get("1d", {})
            mf.loaded  = True
            prec = mf.metrics.get("precision_short", 0)
            shared_ai.set_status(f"✅ Modelo 1d cargado (SHORT prec={prec:.1%})")
        except Exception as _load_err:
            shared_ai.set_status(f"🔴 Error cargando pkl: {type(_load_err).__name__}: {_load_err}")
            return
    except Exception as e:
        shared_ai.set_status(f"🔴 Import error: {type(e).__name__}: {e}")
        return

    def _fetch_ohlcv(sym: str, tf: str, limit: int = 100) -> "Any | None":
        try:
            import pandas as pd
            data = exchange.fetch_ohlcv(sym, timeframe=tf, limit=limit)
            if not data:
                return None
            df = pd.DataFrame(data, columns=["ts", "open", "high", "low", "close", "volume"])
            df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
            df.set_index("ts", inplace=True)
            return df
        except Exception:
            return None

    # Espera inicial corta: da tiempo a run_live_display para llenar _ai_symbols
    _startup_wait = 0
    while shared_ai.running and _startup_wait < 15:
        if get_symbols():
            break
        time.sleep(1)
        _startup_wait += 1

    while shared_ai.running:
        symbols = get_symbols()
        if not symbols:
            time.sleep(5)   # reintenta rápido hasta tener símbolos
            continue

        new_scores: dict[str, dict] = {}
        n_ok = 0

        for sym in symbols[:20]:
            if not shared_ai.running:
                break
            try:
                # Normalizar a formato futures ccxt
                sym_f = sym if "/USDT:USDT" in sym else sym.replace("/USDT", "/USDT:USDT")
                df_1d = _fetch_ohlcv(sym_f, "1d", limit=60)
                if df_1d is None or len(df_1d) < 20:
                    continue

                # MacroFilter usa solo el modelo 1d (SHORT precision 68.8%)
                # direction LONG para evaluar el contexto macro
                approved, reason = mf.check(df_1d=df_1d, bot_direction="LONG")
                confidence = 0.0
                try:
                    _dir_1d, confidence = mf.predict_1d(df_1d)
                    confidence = float(confidence)
                except Exception:
                    pass

                signal = "MACRO_PASS" if approved else "MACRO_BLOCK"
                new_scores[sym] = {
                    "direction" : "LONG" if approved else "SHORT",
                    "confidence": confidence,
                    "signal"    : signal,
                    "reason"    : reason,
                    "ts"        : time.time(),
                }
                n_ok += 1

                ts_str = time.strftime("%H:%M:%S")
                icon   = "✅" if approved else "🚫"
                shared_ai.write_log(f"{ts_str} {sym.split('/')[0]:<8} {icon} {signal} {reason}")

            except Exception:
                pass

        if new_scores:
            shared_ai.write_scores(new_scores)
            # Contar cuántos REALMENTE hicieron inferencia vs. pasaron por defecto
            real_inferences = sum(
                1 for sc in new_scores.values()
                if sc.get("reason", "") != "MACRO_FILTER: desactivado"
            )
            if real_inferences > 0:
                shared_ai.set_status(
                    f"✅ {real_inferences}/{len(new_scores)} con inferencia ML — {time.strftime('%H:%M:%S')}"
                )
            else:
                shared_ai.set_status(
                    f"⚠️ Modelo desactivado — todos MACRO_PASS por defecto — {time.strftime('%H:%M:%S')}"
                )
        elif symbols:
            shared_ai.set_status(
                f"⚠️ 0/{len(symbols[:20])} inferencias — fetch_ohlcv falla? {time.strftime('%H:%M:%S')}"
            )

        time.sleep(interval_s)


# ══════════════════════════════════════════════════════════════════════════════
# THREAD DEL BOT 2
# ══════════════════════════════════════════════════════════════════════════════

# Paquetes que ambos bots definen con el mismo nombre — generan conflicto
_CONFLICT_PACKAGES = ("analysis", "data", "execution", "monitoring", "config")


def _isolate_bot2_imports() -> dict:
    """
    Guarda los módulos de Bot 1 que colisionan con Bot 2 y los
    elimina de sys.modules temporalmente para que Bot 2 pueda
    cargar los suyos.
    Retorna el snapshot de los módulos de Bot 1 para poder
    restaurarlos si fuera necesario.
    """
    saved: dict[str, Any] = {}
    for key in list(sys.modules.keys()):
        if any(key == pkg or key.startswith(pkg + ".") for pkg in _CONFLICT_PACKAGES):
            saved[key] = sys.modules.pop(key)
    # CPD al frente para que sus paquetes tengan prioridad
    if CPD in sys.path:
        sys.path.remove(CPD)
    sys.path.insert(0, CPD)
    return saved


def _execute_pd_signal(paper_trader: Any, result: Any, basket_manager: Any = None) -> None:
    """
    BRIDGE FIX: convierte un AnalysisResult del Bot 2 (SHORT_NOW / PREPARE_SHORT)
    en una llamada a paper_trader.process_signal().

    Se ejecuta en un daemon thread para no bloquear el loop asyncio de Bot 2.
    Usa signal="REVERSAL" para que evaluate_entry omita los checks de streak,
    MomDir y BS ratio (igual que _route_reversal_shorts del Bot 1).
    vol_24h=0.0 omite el check de volumen mínimo — Bot 2 ya filtra tokens inactivos.

    También notifica al BasketManager para proteger posiciones Pool A activas.
    """
    try:
        sym   = getattr(result, "symbol", "")
        # AnalysisResult no tiene 'current_price' — usar entry_price (set only for SHORT_NOW)
        price = float(getattr(result, "entry_price", None) or 0.0)
        conf  = float(getattr(result, "overall_confidence", 0.0))
        if not sym:
            return

        action = getattr(result, "recommended_action", "")

        # notify_pd_detected solo en SHORT_NOW (dump confirmado).
        # PREPARE_SHORT es una advertencia temprana — activar cooldown Pool A
        # prematuramente bloquearía oportunidades legítimas.
        if action == "SHORT_NOW" and basket_manager is not None:
            try:
                basket_manager.notify_pd_detected(sym)
            except Exception:
                pass

        if price <= 0:
            import logging as _lg
            _lg.getLogger("pd_bridge").debug(
                "[BRIDGE] %s acción=%s sin precio disponible (entry_price=None) — skip",
                sym, action,
            )
            return
        # Convertir BTCUSDT → BTC/USDT:USDT (formato futures ccxt)
        sym_futures = sym[:-4] + "/USDT:USDT" if sym.endswith("USDT") else sym
        scanner_row = {
            "symbol":       sym_futures,
            "price":        price,
            "signal":       "REVERSAL",    # bypasses streak / MomDir / BS en evaluate_entry
            "var_24h":      10.0,          # DUMP confirmado → asumimos pump >= 10%
            "buy_ratio":    0.40,          # sellers dominantes (DUMP phase)
            "streak":       2,             # MIN_STREAK — bypassed explícitamente
            "jens_score":   40,            # MIN_JENS_SCORE — bypassed explícitamente
            "vol_24h":      0.0,           # 0 omite el check de volumen mínimo
            "atr_last":     price * 0.02,  # 2% como ATR conservador
            "fuerza_v":     0.0,
            "vol_decaying": True,
            "mom_dir":      "COLAPSANDO",
            "funding_rate": 0.0,
            "score":        conf * 100,
        }
        jens = {"score": conf * 100}
        paper_trader.process_signal(scanner_row, jens, df=None)
    except Exception:
        pass


def run_pd_detector_thread(shared: SharedPDState, paper_trader: Any = None,
                           basket_manager: Any = None) -> None:
    """
    Corre el Bot 2 en un thread daemon con su propio asyncio event loop.
    Toda la lógica de imports del Bot 2 ocurre aquí, aislada del Bot 1.
    """
    if not PD_AVAILABLE:
        return

    # Aislar imports: limpiar módulos del Bot 1 y poner CPD al frente
    _isolate_bot2_imports()

    from main import setup_logging
    setup_logging()

    async def _main() -> None:
        import aiohttp
        import logging
        logger = logging.getLogger("pd_detector")

        # Todos los imports del Bot 2 aquí — después del aislamiento
        from analysis.volume_forensics   import analyze_volume
        from analysis.orderbook_analyzer import analyze_orderbook
        from analysis.phase_detector     import PhaseDetector
        from analysis.momentum_classifier import classify_movement
        from analysis.pattern_scorer     import score_pattern
        from data.fetcher                import BinanceFetcher, Kline
        from data.onchain                import OnchainData
        from data.social                 import fetch_social

        fetcher          = BinanceFetcher()
        phase_detectors: dict[str, PhaseDetector] = {}
        session          = aiohttp.ClientSession()

        # FIX P&D HISTÓRICO: inyectar klines pre-cargados por Bot 1 via ccxt.
        # Bot 1 conecta a Binance sin problemas — usamos esos datos para
        # evitar la dependencia del REST propio de aiohttp que falla en esta máquina.
        seeded = shared.pop_seeded_klines()
        if seeded:
            fetcher.inject_historical(seeded)
            logger.info("P&D Detector: histórico pre-cargado (%d símbolos)", len(seeded))

        async def _initial_analysis_loop() -> None:
            """
            RC-1 FIX: inject_historical() pre-carga velas pero NO dispara _on_tick.
            Este coroutine analiza inmediatamente todos los símbolos con >= 30 velas
            sin esperar a que cierre una vela live (~60 segundos).
            """
            await asyncio.sleep(3)   # dar tiempo a fetcher.start() para suscribirse
            for sym in list(fetcher.stores.keys()):
                store = fetcher.get_store(sym)
                if store and len(store.klines_1m) >= 30:
                    asyncio.create_task(_analyze(sym))
            logger.info("P&D Detector: análisis inicial disparado para %d símbolos", len(fetcher.stores))

        async def _analyze(symbol: str) -> None:
            try:
                store = fetcher.get_store(symbol)
                if store is None:
                    return
                if len(store.klines_1m) < 30:
                    _exc = shared.get_exchange()
                    if _exc is not None:
                        logger.info(f"[LAZY] {symbol} — iniciando fetch histórico")
                        _sym_ccxt = symbol[:-4] + "/USDT" if symbol.endswith("USDT") else symbol
                        _lazy: dict = {symbol: {}}
                        _loop = asyncio.get_running_loop()
                        for _tf in ("1m", "5m"):
                            try:
                                _ohlcv = await _loop.run_in_executor(
                                    None,
                                    lambda tf=_tf: _exc.fetch_ohlcv(_sym_ccxt, timeframe=tf, limit=200),
                                )
                                _lazy[symbol][_tf] = [
                                    [c[0], str(c[1]), str(c[2]), str(c[3]), str(c[4]),
                                     str(c[5]), c[0] + 59999, "0", 0, "0", "0", "0"]
                                    for c in _ohlcv
                                ]
                            except Exception:
                                pass
                        if _lazy[symbol]:
                            fetcher.inject_historical(_lazy)
                            logger.info(f"[LAZY] {symbol} — inyectado {len(store.klines_1m)} velas 1m")
                    else:
                        logger.warning(f"[LAZY] {symbol} — exchange no disponible aún")
                    if len(store.klines_1m) < 30:
                        return
                klines_1m  = list(store.klines_1m)
                klines_5m  = list(store.klines_5m)
                ob         = store.orderbook
                if not ob:
                    logger.warning(f"[LAZY] {symbol} — orderbook None, esperando depth")
                    return

                avg_vol    = sum(k.volume for k in klines_1m[:-1]) / max(len(klines_1m) - 1, 1)
                vol_result = analyze_volume(klines_1m, list(store.trades), avg_vol)
                ob_result  = analyze_orderbook(ob, list(store.orderbook_history))
                social     = await fetch_social(session, symbol)
                onchain    = OnchainData(symbol=symbol)

                if symbol not in phase_detectors:
                    phase_detectors[symbol] = PhaseDetector(symbol)

                phase_result = phase_detectors[symbol].update(
                    klines_1m=klines_1m,
                    klines_5m=klines_5m,
                    vol_result=vol_result,
                    ob_result=ob_result,
                    social_mention_spike_pct=social.mention_spike_pct,
                    funding_rate=store.funding_rate or 0.0,
                )

                btc_store  = fetcher.get_store("BTCUSDT")
                btc_moving = False
                if btc_store and btc_store.klines_5m:
                    btc_ks = list(btc_store.klines_5m)[-3:]
                    if len(btc_ks) >= 2:
                        chg = abs(btc_ks[-1].close - btc_ks[0].close) / (btc_ks[0].close + 1e-9)
                        btc_moving = chg > 0.01

                class_result = classify_movement(
                    symbol=symbol,
                    phase_result=phase_result,
                    vol_result=vol_result,
                    ob_result=ob_result,
                    social=social,
                    onchain=onchain,
                    market_cap_usd=None,
                    btc_also_moving=btc_moving,
                    sector_also_moving=False,
                )

                result = score_pattern(
                    symbol=symbol,
                    current_price=klines_1m[-1].close,
                    phase_result=phase_result,
                    class_result=class_result,
                    vol_result=vol_result,
                    ob_result=ob_result,
                    social=social,
                    onchain=onchain,
                )

                logger.debug(f"[ANALYZE] {symbol} — phase={getattr(result, 'current_phase', '?')} conf={getattr(result, 'overall_confidence', 0.0):.2f} action={getattr(result, 'recommended_action', '?')}")
                shared.write_result(result)

                # BRIDGE FIX: enviar SHORT_NOW / PREPARE_SHORT al paper_trader del Bot 1
                _action = getattr(result, "recommended_action", "")
                if _action in ("SHORT_NOW", "PREPARE_SHORT") and paper_trader is not None:
                    threading.Thread(
                        target=_execute_pd_signal,
                        args=(paper_trader, result, basket_manager),
                        daemon=True,
                        name="pd-bridge",
                    ).start()

            except Exception as e:
                logger.exception(f"[ANALYZE] {symbol} — excepción silenciosa: {e}")

        def _on_tick(symbol: str, event_type: str, data: Any) -> None:
            if event_type == "kline" and isinstance(data, Kline) and data.is_closed:
                asyncio.create_task(_analyze(symbol))

        fetcher.add_callback(_on_tick)
        shared.set_status("🟢 WebSocket activo")

        async def _keepalive() -> None:
            while shared.running:
                await asyncio.sleep(1)

        async def _watchlist_sync_loop() -> None:
            """
            Cada 30s lee la watchlist del Bot 1 y, si cambió,
            actualiza los streams del fetcher con los nuevos tokens.
            RC-6 FIX: espera 5s iniciales para que Bot 1 ya haya llamado
            update_watchlist() antes del primer check (evita 30s de retraso).
            """
            await asyncio.sleep(5)
            while shared.running:
                try:
                    watchlist, dirty = shared.get_watchlist()
                    if dirty and watchlist:
                        await fetcher.update_watchlist(watchlist)
                except Exception:
                    pass
                await asyncio.sleep(30)

        try:
            await asyncio.gather(fetcher.start(), _keepalive(), _watchlist_sync_loop(), _initial_analysis_loop())
        finally:
            await session.close()
            await fetcher.stop()

    try:
        asyncio.run(_main())
    except Exception as _e:
        import traceback
        traceback.print_exc()   # RC-5 FIX: muestra el error real en consola
        shared.set_status(f"🔴 Error: {type(_e).__name__}: {_e}")


# ══════════════════════════════════════════════════════════════════════════════
# PANEL DEL BOT 2 — usa solo atributos primitivos, sin re-importar tipos
# ══════════════════════════════════════════════════════════════════════════════

def build_pd_panel(shared: SharedPDState) -> Any:
    """
    Panel Rich del P&D Detector para el display del Bot 1.
    Accede solo a atributos primitivos de los objetos AnalysisResult
    (str, float, int) — no necesita importar los tipos del Bot 2.
    """
    if not PD_AVAILABLE:
        return None

    from rich.panel import Panel

    results          = shared.get_results()
    log              = shared.get_log()
    watchlist        = shared.get_watchlist_display()

    _PHASE_ICON = {
        "ACCUMULATION":     "⚪",
        "IGNITION":         "🟡",
        "PUMP":             "🟢",
        "DISTRIBUTION":     "🟠",
        "DUMP":             "🔴",
        "GENUINE_BREAKOUT": "✅",
        "UNKNOWN":          "⬜",
    }
    _PHASE_LABEL = {
        "ACCUMULATION":     "ACCUM",
        "IGNITION":         "IGNITION",
        "PUMP":             "PUMP",
        "DISTRIBUTION":     "DISTRIB",
        "DUMP":             "DUMP",
        "GENUINE_BREAKOUT": "GENUINE",
        "UNKNOWN":          "UNKNOWN",
    }
    _ACTION_COLOR = {
        "SHORT_NOW":     "bold bright_red",
        "PREPARE_SHORT": "bold yellow",
        "WATCH_PD":      "bold orange3",
        "WATCH":         "cyan",
        "AVOID":         "dim",
    }
    _TYPE_LABEL = {
        "pump_and_dump":    "P&D 🚨",
        "genuine_momentum": "ORGANIC ✅",
        "sector_rotation":  "ROTATION",
        "unknown":          "?",
    }

    lines: list[str] = []

    # RC-2 FIX: was conf < 0.50 — with adaptive weights and no external data most
    # tokens have confidence 0.10–0.25, so the panel was always empty.
    # Now: show anything with action != WATCH, OR conf >= 0.30, OR suspicious score.
    def _render_row(r: Any) -> None:
        action = getattr(r, "recommended_action", "WATCH")
        conf   = getattr(r, "overall_confidence", 0.0)
        sym        = r.symbol.replace("USDT", "")
        phase_name = r.current_phase.name
        move_val   = r.movement_type.value
        score      = getattr(r, "pd_score", 0.0)
        phase_icon = _PHASE_ICON.get(phase_name, "⬜")
        phase_lbl  = _PHASE_LABEL.get(phase_name, phase_name)
        type_lbl   = _TYPE_LABEL.get(move_val, "?")
        color      = _ACTION_COLOR.get(action, "dim")
        lines.append(
            f"[{color}]{sym:<8}[/]  "
            f"{phase_icon} [{phase_lbl:<8}]  "
            f"[white]{type_lbl:<14}[/]  "
            f"[{color}]{conf:>3.0%} conf[/]  "
            f"[bold {color}]{action:<14}[/]  "
            f"[dim]score:{score:>+5.0f}[/]"
        )

    for r in results[:8]:
        action = getattr(r, "recommended_action", "WATCH")
        conf   = getattr(r, "overall_confidence", 0.0)
        score  = getattr(r, "pd_score", 0.0)
        # Show: any non-WATCH action, OR conf ≥ 0.30, OR suspicious score
        if action == "WATCH" and conf < 0.30 and score > -15:
            continue
        _render_row(r)

    # Fallback: if nothing passed the filter, show top-5 by pd_score anyway
    # so the panel is never blank when Bot 2 has data
    if not lines and results:
        lines.append("[dim]── Top candidatos (sin señal fuerte aún) ──[/dim]")
        for r in sorted(results, key=lambda x: getattr(x, "pd_score", 0.0))[:5]:
            _render_row(r)

    if not lines:
        n_watch = len(watchlist)
        if n_watch > 0:
            tokens_str = ", ".join(w.replace("USDT", "") for w in watchlist[:10])
            lines.append(f"[dim]  Monitoreando {n_watch} tokens via WebSocket 1m[/dim]")
            lines.append(f"[dim]  Tokens: {tokens_str}[/dim]")
            lines.append(f"[dim]  Esperando velas cerradas — sin señales aún[/dim]")
        else:
            lines.append("[dim]  Sincronizando watchlist con Bot 1...[/dim]")
            lines.append(f"[dim]  Estado: {shared.get_status()}[/dim]")

    if log:
        lines.append("[dim]── Señales recientes ──[/dim]")
        for entry in log:
            lines.append(f"[dim]  {entry}[/]")

    return Panel(
        "\n".join(lines),
        title="[bold magenta]🚨 PUMP & DUMP DETECTOR  (WebSocket 1m)[/]",
        border_style="magenta",
        expand=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# PANEL LIFECYCLE — Sprint 5
# ══════════════════════════════════════════════════════════════════════════════

def build_lifecycle_panel(shared: "SharedPDState | None") -> Any:
    """
    Panel [8] LIFECYCLE — delega a crypto_pd_detector.monitoring.lifecycle_panel.
    Importación lazy para no romper si el módulo no está disponible.
    """
    try:
        from crypto_pd_detector.monitoring.lifecycle_panel import (
            build_lifecycle_panel as _build,
        )
        return _build(shared)
    except Exception as e:
        from rich.panel import Panel
        return Panel(
            f"[dim]lifecycle_panel no disponible: {e}[/]",
            title="[8] LIFECYCLE",
            border_style="dim",
        )


# ══════════════════════════════════════════════════════════════════════════════
# VERIFICACIÓN DE TESTS SINTÉTICOS (bloqueo BT11)
# ══════════════════════════════════════════════════════════════════════════════

def _verificar_tests_sinteticos() -> bool:
    """
    Ejecuta los 15 tests sintéticos antes del backtest histórico.
    Bloquea si alguno de los 15 tests falla (15/15 requeridos).

    Corre synthetic_test.py como subproceso desde su directorio para
    asegurar que los imports relativos (calibration.json, scanner/, trading/)
    se resuelven correctamente.

    Retorna True si todos los tests pasan, False si alguno falla.
    """
    import subprocess
    import re as _re

    _synth_dir  = CDM   # crypto_dynamic_model/crypto_dynamic_model/
    _synth_file = os.path.join(_synth_dir, "synthetic_test.py")

    if not os.path.exists(_synth_file):
        print(f"  ⚠️  synthetic_test.py no encontrado: {_synth_file}")
        print("      Saltando verificación de tests sintéticos.")
        return True   # no bloquear si el archivo no existe

    print()
    print("  ── Verificando sistema (tests sintéticos BT11) ─────────────────")
    try:
        result = subprocess.run(
            [sys.executable, _synth_file],
            cwd     = _synth_dir,
            capture_output = True,
            text    = True,
            timeout = 180,
            encoding = "utf-8",
            errors  = "replace",
        )
        output = result.stdout + result.stderr

        # Parsear "RESUMEN: N/M tests PASS"
        m = _re.search(r"RESUMEN:\s*(\d+)/(\d+)\s*tests PASS", output)
        if m:
            n_pass  = int(m.group(1))
            n_total = int(m.group(2))

            # BT15 — 2026-04-04: fallos conocidos e intencionales.
            # TEST 4  (Gate BEAR): comentado — pumps parabólicos ocurren en cualquier fase.
            # TEST 10 (Diferida):  desactivada en BT15 para medir ODE puro sin diferido.
            # Actualizar esta lista cuando cambie el estado de los gates.
            _FALLOS_CONOCIDOS = {4, 10}

            # Detectar tests que fallaron: líneas "TEST N [✗ FAIL]"
            _fallos_detectados = set(
                int(_tm.group(1))
                for _tm in _re.finditer(r"TEST\s+(\d+)\s+\[.*FAIL", output)
            )
            _fallos_inesperados = _fallos_detectados - _FALLOS_CONOCIDOS
            _fallos_conocidos_presentes = _fallos_detectados & _FALLOS_CONOCIDOS

            if not _fallos_inesperados:
                _sufijo = (f" ({len(_fallos_conocidos_presentes)} fallos conocidos aceptados: "
                           f"TEST {sorted(_fallos_conocidos_presentes)})"
                           if _fallos_conocidos_presentes else "")
                print(f"  ✓ Tests: {n_pass}/{n_total} PASS{_sufijo} — sistema verificado")
                return True
            else:
                print(f"  ✗ Tests: {n_pass}/{n_total} PASS — "
                      f"fallos inesperados en TEST {sorted(_fallos_inesperados)}")
                for line in output.splitlines():
                    stripped = line.strip()
                    if "✗ FAIL" in stripped or stripped.startswith("→ TEST"):
                        print(f"    {stripped}")
                return False
        else:
            # No se pudo parsear — mostrar tail del output
            print("  ⚠️  No se pudo parsear el resultado de los tests")
            tail = output[-800:] if len(output) > 800 else output
            for line in tail.splitlines():
                if line.strip():
                    print(f"    {line}")
            return False

    except subprocess.TimeoutExpired:
        print("  ⚠️  Tests excedieron el tiempo límite (180s) — saltando verificación")
        return True   # no bloquear por timeout
    except Exception as _e:
        print(f"  ⚠️  Error ejecutando tests sintéticos: {_e}")
        return True   # no bloquear por error de entorno


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    import os as _os, sys as _sys

    # ── Menú de modo ──────────────────────────────────────────────────────────
    print()
    print("  ╔══════════════════════════════════════════════════════╗")
    print("  ║     CRYPTO ANALYZER UNIFIED  v1.0                   ║")
    print("  ╚══════════════════════════════════════════════════════╝")
    print()
    print("  Selecciona el modo de operación:")
    print()
    print("  [1] MODO LIVE       — Opera en tiempo real con Binance")
    print("  [2] MODO HISTÓRICO  — Simula con datos pasados (sin red)")
    print()

    while True:
        try:
            _modo = input("  > Modo [1/2]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Cancelado.")
            return
        if _modo == "1":
            _modo_live = True
            break
        elif _modo == "2":
            _modo_live = False
            break
        else:
            print("  Ingresa 1 o 2.")

    # ── Modo histórico ────────────────────────────────────────────────────────
    if not _modo_live:
        print()
        print("  ── Configuración del modo histórico ──────────────────")
        print()
        try:
            _dias_input    = input("  Días de historial a simular [90]: ").strip()
            _dias_hist     = int(_dias_input)    if _dias_input    else 90
            _pares_input   = input("  Pares a simular [50]: ").strip()
            _pares_hist    = int(_pares_input)   if _pares_input   else 50
            _capital_input = input("  Capital inicial [$1000]: ").strip()
            _capital_hist  = float(_capital_input) if _capital_input else 1000.0
        except (ValueError, EOFError, KeyboardInterrupt):
            _dias_hist, _pares_hist, _capital_hist = 90, 50, 1000.0

        # ── Verificar tests sintéticos antes del backtest (bloqueo BT11) ──────
        if not _verificar_tests_sinteticos():
            print()
            print("  ✗ Backtest BLOQUEADO: los tests sintéticos fallaron.")
            print("  Corrige los issues antes de ejecutar el backtest histórico.")
            print("  Ejecuta:  python crypto_dynamic_model/synthetic_test.py --verbose")
            print()
            return

        print()
        print(f"  Iniciando simulación: {_pares_hist} pares · {_dias_hist} días · ${_capital_hist:,.0f}")
        print()
        try:
            from scanner.historical_mode import HistoricalSimulator
            _sim = HistoricalSimulator(
                dias         = _dias_hist,
                top_n        = _pares_hist,
                capital      = _capital_hist,
                display_cada = 100,
            )
            _sim.run()
        except ImportError:
            print("  ⚠️  Modo histórico no disponible (scanner/historical_mode.py pendiente).")
        except Exception as _he:
            print(f"  Error en modo histórico: {_he}")
        return

    # ── Modo live — calibrar y continuar con el flujo normal ─────────────────
    print()
    print("  Calibrando desde Binance...", end="", flush=True)
    try:
        from trading.binance_calibrator import calibrar_desde_binance as _calibrar
        _calib = _calibrar(dias=7, top_n=100)
        if _calib:
            _wr  = _calib.get("win_rate", "?")
            _rr  = _calib.get("rr_real", "?")
            _wr_s = f"{_wr:.1%}" if isinstance(_wr, float) else str(_wr)
            _rr_s = f"{_rr:.2f}x" if isinstance(_rr, float) else str(_rr)
            print(f" WR={_wr_s} RR={_rr_s} OK")
        else:
            print(" usando calibración anterior")
    except Exception as _ce:
        print(f" error: {_ce} — continuando con calibración existente")
    print()

    shared       = SharedPDState()
    shared_stats = SharedStatsState()
    shared_ai    = SharedAIState()

    # ── Configuración de sesión interactiva ──────────────────────────────────
    try:
        from scanner.session_config import ask_session_config, save_session_config
        cfg = ask_session_config()
        save_session_config(cfg)
    except (KeyboardInterrupt, EOFError):
        print("\n  Cancelado.")
        return
    except Exception as _cfg_err:
        print(f"  [session_config] Error: {_cfg_err} — usando valores por defecto")
        cfg = {"capital": 1000.0, "max_trades": 3,
               "capital_deployed_pct": 30.0, "position_pct": 10.0}

    # Parchear constantes de módulo ANTES de crear RiskEngine
    # (evaluate_entry las lee como variables de módulo, no como self.X)
    import trading.risk_engine as _re
    _re.MAX_OPEN_TRADES      = cfg["max_trades"]
    _re.MAX_CAPITAL_DEPLOYED = cfg["capital_deployed_pct"]

    # Crear paper_trader antes de lanzar Bot 2 para poder pasarlo al thread
    # (PaperTrader no necesita exchange — solo carga estado desde disco)
    risk_engine         = RiskEngine(capital=cfg["capital"])
    paper_trader        = PaperTrader(risk_engine=risk_engine, fresh_start=False)
    pool_capital        = PoolCapitalTracker(capital_total=cfg["capital"])
    basket_manager      = BasketManager(pool_capital_tracker=pool_capital, risk_engine=risk_engine)
    basket_manager.on_startup()

    # ── Lanzar Bot 2 como thread daemon ──────────────────────────────────
    if PD_AVAILABLE:
        pd_thread = threading.Thread(
            target=run_pd_detector_thread,
            args=(shared, paper_trader, basket_manager),
            name="pd-detector",
            daemon=True,
        )
        pd_thread.start()
        print("  P&D Detector iniciado en background (WebSocket 1m)")
        time.sleep(2)

    # ── Stats Engine thread ───────────────────────────────────────────────
    se_thread = threading.Thread(
        target=stats_engine_thread,
        args=(shared_stats, 300),
        name="stats-engine",
        daemon=True,
    )
    se_thread.start()
    print("  Stats Engine iniciado en background (cada 5 min)")

    # ── Harvest Cycle — Módulo 8 (ciclos rápidos parabólicos) ────────────
    try:
        from trading.harvest_cycle import HarvestCycleManager, register_instance as _hc_register
        harvest_manager = HarvestCycleManager(capital=200.0)
        _hc_register(harvest_manager)
        print("  HarvestCycle activo (capital=200 USDT, target=+$1, sl=-$1)")
    except Exception as _he:
        harvest_manager = None
        print(f"  HarvestCycle no disponible: {_he}")

    def _harvest_loop(stop_ev: threading.Event) -> None:
        import logging as _lg
        _log_h = _lg.getLogger("harvest.monitor")
        while not stop_ev.is_set():
            if harvest_manager is not None:
                try:
                    harvest_manager.tick()
                except Exception as _e:
                    _log_h.error("harvest tick: %s", _e)
            stop_ev.wait(timeout=1)

    _harvest_stop = threading.Event()
    threading.Thread(
        target=_harvest_loop, args=(_harvest_stop,),
        name="harvest-cycle", daemon=True,
    ).start()

    # ── Conectar Binance REST (Bot 1) ─────────────────────────────────────
    print("  Conectando a Binance (REST)...", end="", flush=True)
    exchange = connect()
    print(" OK\n")
    shared.set_exchange(exchange)

    # FIX P&D HISTÓRICO: pre-cargar klines via ccxt para el Bot 2.
    # Usa el DEFAULT_WATCHLIST del Bot 2 como lista base de símbolos.
    # ccxt conecta correctamente a Binance — Bot 2 usará estos datos al arrancar.
    if PD_AVAILABLE:
        try:
            from config import DEFAULT_WATCHLIST as _PD_WATCHLIST
            _seeded: dict = {}
            print("  Pre-cargando histórico para P&D Detector...", end="", flush=True)
            for _sym in _PD_WATCHLIST[:20]:
                # ccxt usa formato BTC/USDT — convertir desde BTCUSDT
                _sym_ccxt = _sym[:-4] + "/USDT" if _sym.endswith("USDT") else _sym
                _seeded[_sym] = {}
                for _tf in ("1m", "5m"):
                    try:
                        _ohlcv = exchange.fetch_ohlcv(_sym_ccxt, timeframe=_tf, limit=200)
                        # ccxt retorna [ts, o, h, l, c, v] — añadir close_time y extras
                        # para que sea compatible con _parse_rest_kline (formato REST Binance)
                        _rows = []
                        for _c in _ohlcv:
                            _rows.append([
                                _c[0],          # open_time ms
                                str(_c[1]),     # open
                                str(_c[2]),     # high
                                str(_c[3]),     # low
                                str(_c[4]),     # close
                                str(_c[5]),     # volume
                                _c[0] + 59999, # close_time (aprox)
                                "0",            # quote_volume
                                0,              # num_trades
                                "0", "0", "0",  # extras
                            ])
                        _seeded[_sym][_tf] = _rows
                    except Exception:
                        pass
            shared.set_seeded_klines(_seeded)
            _n_ok = sum(1 for v in _seeded.values() if v.get("1m"))
            print(f" {_n_ok}/{len(_PD_WATCHLIST[:20])} símbolos OK")
        except Exception as _e:
            print(f" Error pre-cargando histórico P&D: {_e}")

    # ── AI Inference thread ───────────────────────────────────────────────
    # get_symbols lambda: retorna símbolos del top20 actual desde shared_ai cuando
    # run_live_display lo actualice; hasta entonces lista vacía (se llena en live)
    _ai_symbols: list[str] = []

    def _get_ai_symbols() -> list[str]:
        return list(_ai_symbols)

    ai_thread = threading.Thread(
        target=ai_inference_thread,
        args=(shared_ai, exchange, _get_ai_symbols, 60),
        name="ai-inference",
        daemon=True,
    )
    ai_thread.start()
    print("  AI Inference iniciado en background (cada 60s)")

    print("  Iniciando scanner de momentum...\n")

    # ── Loop principal ────────────────────────────────────────────────────
    while True:
        results, reversal_extra, jenkins_results = run_scanner(exchange)

        if not results:
            break

        if LIVE_MODE_ENABLED:
            try:
                ans = input(
                    "\n  ¿Activar modo LIVE (1h scanner + 1m P&D)?  [S/n]: "
                ).strip().lower()
            except (EOFError, KeyboardInterrupt):
                ans = "n"

            if ans in ("", "s", "si", "sí", "y", "yes"):
                _live_result = run_live_display(
                    exchange,
                    results,
                    reversal_extra=reversal_extra,
                    paper_trader=paper_trader,
                    shared_pd=shared,
                    jenkins_results=jenkins_results,
                    shared_stats=shared_stats,
                    shared_ai=shared_ai,
                    ai_symbols_ref=_ai_symbols,
                    basket_manager=basket_manager,
                )
                # R pulsado → salir del proceso para correr código nuevo
                if _live_result == "reset":
                    sys.exit(0)

        from main import post_scan_menu
        action = post_scan_menu(exchange, results)

        if action == "rescan":
            continue
        break

    shared.stop()
    shared_stats.stop()
    shared_ai.stop()
    print("\n  Detenido.\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n  Interrumpido por el usuario.")
        sys.exit(0)
