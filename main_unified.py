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
from typing import Any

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
from trading.risk_engine  import RiskEngine
from trading.paper_trader import PaperTrader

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


def _execute_pd_signal(paper_trader: Any, result: Any) -> None:
    """
    BRIDGE FIX: convierte un AnalysisResult del Bot 2 (SHORT_NOW / PREPARE_SHORT)
    en una llamada a paper_trader.process_signal().

    Se ejecuta en un daemon thread para no bloquear el loop asyncio de Bot 2.
    Usa signal="REVERSAL" para que evaluate_entry omita los checks de streak,
    MomDir y BS ratio (igual que _route_reversal_shorts del Bot 1).
    vol_24h=0.0 omite el check de volumen mínimo — Bot 2 ya filtra tokens inactivos.
    """
    try:
        sym   = getattr(result, "symbol", "")
        price = float(getattr(result, "current_price", 0.0))
        conf  = float(getattr(result, "overall_confidence", 0.0))
        if price <= 0 or not sym:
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


def run_pd_detector_thread(shared: SharedPDState, paper_trader: Any = None) -> None:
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
                        args=(paper_trader, result),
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
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    print()
    print("  ╔══════════════════════════════════════════════════════╗")
    print("  ║     CRYPTO ANALYZER UNIFIED  v1.0                   ║")
    print("  ║     Scanner Momentum (1h) + P&D Detector (1m)       ║")
    print("  ╚══════════════════════════════════════════════════════╝")
    print()

    shared = SharedPDState()

    # Crear paper_trader antes de lanzar Bot 2 para poder pasarlo al thread
    # (PaperTrader no necesita exchange — solo carga estado desde disco)
    risk_engine  = RiskEngine(capital=1000.0)
    paper_trader = PaperTrader(risk_engine=risk_engine)

    # ── Lanzar Bot 2 como thread daemon ──────────────────────────────────
    if PD_AVAILABLE:
        pd_thread = threading.Thread(
            target=run_pd_detector_thread,
            args=(shared, paper_trader),
            name="pd-detector",
            daemon=True,
        )
        pd_thread.start()
        print("  P&D Detector iniciado en background (WebSocket 1m)")
        time.sleep(2)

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
                run_live_display(
                    exchange,
                    results,
                    reversal_extra=reversal_extra,
                    paper_trader=paper_trader,
                    shared_pd=shared,
                    jenkins_results=jenkins_results,
                )

        from main import post_scan_menu
        action = post_scan_menu(exchange, results)

        if action == "rescan":
            continue
        break

    shared.stop()
    print("\n  Detenido.\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n  Interrumpido por el usuario.")
        sys.exit(0)
