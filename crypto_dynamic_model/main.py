"""
main.py  (v5.1 — modelo extendido + detector de pump + scanner integrado)
================================================================
Modelo dinamico de mercado para criptomonedas de Binance.

Ecuacion extendida:
    dP/dt = (k1·dA/dt + k2·ATR + k3·Volume + k4·Momentum) / eta

Modos disponibles:
  [1] Analizar una cripto especifica   -- pipeline completo + graficos
  [2] Ejecutar scanner de momentum     -- ranking de todo el mercado USDT

BUG 4: Despues del scanner, menu interactivo para pasar directamente
       al analisis profundo (Modo 1) sin reiniciar el bot.
       El usuario puede analizar multiples simbolos del ranking en
       secuencia y volver al menu o re-escanear.

Uso:
    python main.py
"""

import sys
import numpy as np

from data.binance_connector    import connect, validate_symbol
from data.market_data          import get_ohlcv
from data.orderbook_data       import get_orderbook
from features.volatility       import compute_atr
from features.derivatives      import price_velocity_smooth, price_momentum
from features.liquidity        import estimate_liquidity_depth
from features.open_interest    import get_open_interest, get_open_interest_history
from model.market_energy       import market_energy
from model.dynamic_model       import (
    build_feature_matrix, fit_model, interpret_market,
)
from analysis.pump_detector       import detect_pump, format_pump_report, classify_z
from visualization.market_3d_plot import plot_market
from scanner.momentum_scanner     import run_scanner
from scanner.live_mode            import run_live_display, LIVE_MODE_ENABLED
from trading.risk_engine          import RiskEngine
from trading.paper_trader         import PaperTrader
from trading.pool_capital_tracker import PoolCapitalTracker
from trading.paper_trader         import BasketManager
from trading.harvest_cycle        import HarvestCycleManager


SEP1 = "=" * 58
SEP2 = "-" * 58


# ----------------------------------------------------------------
#  MENU PRINCIPAL
# ----------------------------------------------------------------

def mostrar_menu() -> str:
    """Muestra el menu de inicio y retorna la opcion elegida ('1' o '2')."""
    print()
    print(SEP1)
    print("  CRYPTO ANALYZER  v5.1  --  Binance Dynamic Model")
    print(SEP1)
    print("  Selecciona el modo de operacion:")
    print()
    print("    [1]  Analizar una cripto especifica")
    print("         Pipeline completo: modelo Ridge + pump detector + graficos")
    print()
    print("    [2]  Scanner de momentum  (todo el mercado USDT)")
    print("         Rankea altcoins por probabilidad de pump inminente")
    print()
    print(SEP1)

    while True:
        raw = input("\n  Opcion (1/2): ").strip()
        if raw in ("1", "2"):
            return raw
        print("  Opcion no valida. Introduce 1 o 2.")


# ----------------------------------------------------------------
#  INTERACCION CON EL USUARIO
# ----------------------------------------------------------------

def pedir_simbolo(exchange) -> str:
    """
    Solicita el par de Binance y valida que exista.
    Acepta BTC/USDT y BTCUSDT (se normaliza automaticamente).
    """
    print()
    print(SEP1)
    print("  MODELO DINAMICO DE MERCADO  v2 — CRYPTO ANALYZER")
    print(SEP1)
    print("  Introduce el par de Binance que deseas analizar.")
    print()
    print("  Ejemplos: BTC/USDT  ETH/USDT  SOL/USDT  BNB/USDT")
    print(SEP1)

    while True:
        raw = input("\n  Par: ").strip().upper().replace(" ", "")
        if not raw:
            continue

        if "/" not in raw:
            if raw.endswith("USDT"):
                raw = raw[:-4] + "/USDT"
            elif raw.endswith("BTC"):
                raw = raw[:-3] + "/BTC"
            else:
                print("  Formato: BASE/QUOTE  →  ej: BTC/USDT")
                continue

        print(f"\n  Validando {raw} en Binance...", end="", flush=True)
        if validate_symbol(exchange, raw):
            print(" OK")
            return raw

        print(" NO ENCONTRADO")
        print(f"  '{raw}' no existe. Verifica el simbolo e intenta de nuevo.")


# ----------------------------------------------------------------
#  BUG 4 — RESOLVER SIMBOLO DESDE INPUT DEL USUARIO
# ----------------------------------------------------------------

def _resolve_symbol(inp: str, ranking_results: list[dict]) -> str | None:
    """
    BUG 4: Convierte la entrada del usuario a un simbolo de trading.

    Acepta:
      - Numero de posicion en el ranking (ej: "2" → POLY/USDT)
      - Base del par sin slash (ej: "POLY" → POLY/USDT)
      - Par completo (ej: "POLY/USDT" o "POLYUSDT")

    Si no esta en el ranking pero tiene formato valido, lo retorna
    igualmente para que el analisis lo valide en Binance.
    """
    inp = inp.strip().upper().replace(" ", "")
    if not inp:
        return None

    # Caso 1: numero de posicion → tomar del ranking
    if inp.isdigit():
        idx = int(inp) - 1
        if 0 <= idx < len(ranking_results):
            return ranking_results[idx]["symbol"]
        print(f"  Posicion {int(inp)} fuera del ranking ({len(ranking_results)} resultados).")
        return None

    # Caso 2: normalizar a formato BASE/USDT
    if "/" not in inp:
        if inp.endswith("USDT"):
            inp = inp[:-4] + "/USDT"
        else:
            inp = inp + "/USDT"

    # Buscar en el ranking primero (confirmacion rapida)
    for r in ranking_results:
        if r["symbol"] == inp:
            return r["symbol"]

    # No esta en el ranking pero tiene formato valido → devolver de todas formas
    # analizar_cripto() validara en Binance si existe
    return inp


# ----------------------------------------------------------------
#  BUG 4 — MENU POST-SCAN
# ----------------------------------------------------------------

def post_scan_menu(exchange, ranking_results: list[dict]) -> str:
    """
    BUG 4: Menu interactivo que aparece al terminar el scanner.

    Permite:
      [1] Analizar cualquier simbolo del ranking con el pipeline
          completo (Modo 1) sin reiniciar el bot.
          El usuario puede analizar multiples simbolos en secuencia.
      [2] Re-escanear el mercado (nuevo scan completo).
      [3] Salir del bot.

    Retorna:
      'rescan' si el usuario elige re-escanear.
      None     si elige salir.
    """
    # FLUJO: Texto del menu post-scan simplificado — sin titulo de "modo"
    sep = "═" * 36

    while True:
        print(f"\n{sep}")
        print(f"  ¿Deseas analizar algun simbolo?")
        print(sep)
        print(f"  [1]  Si — analizar simbolo del ranking")
        print(f"  [2]  Re-escanear el mercado")
        print(f"  [3]  Salir")
        print(sep)

        choice = input("  Opcion: ").strip()

        if choice == "1":
            # FLUJO: Prompt simplificado tal como especifica el requerimiento
            inp = input(
                "  Ingresa numero del ranking o simbolo (ej: 2 o POLY): "
            ).strip()
            symbol = _resolve_symbol(inp, ranking_results)

            if symbol is None:
                # _resolve_symbol ya imprimio el mensaje de error
                continue

            # Validar en Binance si no estaba en el ranking
            in_ranking = any(r["symbol"] == symbol for r in ranking_results)
            if not in_ranking:
                print(f"\n  Validando {symbol} en Binance...", end="", flush=True)
                if not validate_symbol(exchange, symbol):
                    print(" NO ENCONTRADO")
                    print(f"  '{symbol}' no existe. Prueba otro simbolo.")
                    continue
                print(" OK")

            # BUG 4: Llamar al pipeline completo sin reiniciar el bot
            # analizar_cripto() acepta symbol opcional para saltarse el input()
            print(f"\n  → Analizando {symbol} con pipeline completo...")
            analizar_cripto(exchange, symbol=symbol)
            # Despues del analisis, volver al menu (no salir)

        elif choice == "2":
            return "rescan"

        elif choice == "3":
            return None

        else:
            print("  Opcion no valida. Introduce 1, 2 o 3.")


# ----------------------------------------------------------------
#  PIPELINE COMPLETO — ANALISIS DE UNA CRIPTO
# ----------------------------------------------------------------

def analizar_cripto(exchange, symbol: str | None = None) -> None:
    """
    Pipeline completo: descarga, modelo Ridge, pump detector, graficos.

    BUG 4: Acepta `symbol` como parametro opcional.
    - Si symbol=None (llamada desde menu principal): pide el par al usuario.
    - Si symbol=str  (llamada desde post_scan_menu): usa el par directamente,
      saltando el input interactivo.
    """

    # ── Seleccion del par ───────────────────────────────────────
    # BUG 4: Solo pedir input si no viene un simbolo pre-seleccionado
    if symbol is None:
        symbol = pedir_simbolo(exchange)

    # ── 1. Descarga de datos ────────────────────────────────────
    print(f"\n{SEP2}")
    print(f"  DESCARGANDO DATOS — {symbol}")
    print(SEP2)

    print(f"  [1/3] OHLCV 5 000 velas × 1h (paginado)...", end="", flush=True)
    df = get_ohlcv(exchange, symbol, timeframe="1h", limit=5000)
    print(f" OK — {len(df)} velas")

    print(f"  [2/3] Orderbook (profundidad 100)...", end="", flush=True)
    orderbook = get_orderbook(exchange, symbol, limit=100)
    print(" OK")

    print(f"  [3/3] Open Interest historico Futures (1h × 500)...",
          end="", flush=True)
    oi_hist   = get_open_interest_history(symbol, period="1h", limit=500)
    oi_actual = get_open_interest(symbol)
    if oi_hist is not None:
        print(f" OK — {len(oi_hist)} registros  |  OI: {oi_actual:,.0f}")
    else:
        print(f" SIN DATOS FUTURES  |  OI: {oi_actual:,.0f}")

    # ── 2. Calcular variables del modelo ────────────────────────
    print(f"\n{SEP2}")
    print(f"  CALCULANDO VARIABLES DEL MODELO")
    print(SEP2)

    price_raw     = df["close"].values
    dp_dt, price_smooth = price_velocity_smooth(price_raw, span=5)
    momentum_raw  = price_momentum(price_raw)
    atr_raw       = compute_atr(df).fillna(0).values
    volume_raw    = df["volume"].values.astype(float)
    mid_price     = float(price_raw[-1])
    liquidity     = estimate_liquidity_depth(orderbook, mid_price, pct=0.01)

    if oi_hist is not None and len(oi_hist) >= 10:
        oi_series  = oi_hist["sumOpenInterest"].values.astype(float)
        da_dt_full = np.gradient(oi_series)
        n_oi       = len(oi_series)
        n          = min(len(price_raw), n_oi)
        p      = price_raw[-n:]
        p_sm   = price_smooth[-n:]
        dp     = dp_dt[-n:]
        atr    = atr_raw[-n:]
        vol    = volume_raw[-n:]
        mom    = momentum_raw[-n:]
        oi     = oi_series[-n:]
        da     = da_dt_full[-n:]
    else:
        print("  AVISO: sin historial OI — usando A(t) constante")
        n   = len(price_raw)
        p   = price_raw
        p_sm = price_smooth
        dp  = dp_dt
        atr = atr_raw
        vol = volume_raw
        mom = momentum_raw
        oi  = np.full(n, oi_actual)
        da  = np.zeros(n)

    energy_series = oi / (liquidity + 1e-12)
    time_idx      = np.arange(n)

    print(f"  Puntos alineados  : {n:>6}")
    print(f"  Precio actual     : {p[-1]:>14,.4f}  USDT")
    print(f"  dP/dt (EMA, ult.) : {dp[-1]:>+14.6f}")
    print(f"  ATR-14 (ultimo)   : {atr[-1]:>14.4f}")
    print(f"  Momentum (ultimo) : {mom[-1]:>+14.6f}")
    print(f"  Volumen (ultimo)  : {vol[-1]:>14,.0f}")
    print(f"  OI actual         : {oi_actual:>14,.0f}")
    print(f"  Liquidez η (±1%)  : {liquidity:>14,.2f}  USDT")
    _z_now = float(energy_series[-1])
    print(f"  Energia Z=A/η     : {_z_now:>14.8f}  [{classify_z(_z_now)}]")

    # ── 3. Construccion de features con lags ────────────────────
    print(f"\n{SEP2}")
    print(f"  CONSTRUYENDO FEATURES (con lags t-1, t-2)")
    print(SEP2)

    X, feature_names = build_feature_matrix(
        da_dt    = da,
        atr      = atr,
        volume   = vol,
        momentum = mom,
        n_lags   = 2,
    )
    print(f"  Features ({len(feature_names)}): {feature_names}")
    print(f"  Matriz X shape    : {X.shape}")

    # ── 4. Ajuste del modelo Ridge ───────────────────────────────
    print(f"\n{SEP2}")
    print(f"  AJUSTANDO MODELO RIDGE  (alpha=1.0)")
    print(f"  dP/dt = (k1·dA/dt + k2·ATR + k3·Vol + k4·Mom) / η")
    print(SEP2)
    print("  Normalizando y ajustando...", end="", flush=True)

    result = fit_model(
        dp_dt     = dp,
        X         = X,
        liquidity = liquidity,
        alpha     = 1.0,
    )
    print(" OK")

    dp_model = result["dp_model"]
    coefs    = result["coefs"]
    feat_imp = result["feature_importances"]
    rmse     = result["rmse"]
    r2       = result["r2"]
    n_train  = result["n_train"]

    # ── 5. Resultados del modelo ─────────────────────────────────
    print()
    print(f"  Muestras entrenadas : {n_train:>6}")
    print(f"  RMSE                : {rmse:>14.6f}")
    print(f"  R²                  : {r2:>14.4f}")
    print()
    print(f"  {'Feature':<22}  {'Coef':>12}  {'Importancia':>12}")
    print(f"  {'-'*22}  {'-'*12}  {'-'*12}")
    for fname, coef, imp in zip(feature_names, coefs, feat_imp):
        print(f"  {fname:<22}  {coef:>+12.6f}  {imp:>11.1f}%")

    # ── 6. Interpretacion cuantitativa ───────────────────────────
    energy_val     = market_energy(oi_actual, liquidity)
    interpretation = interpret_market(
        dp_last       = float(dp[-1]),
        da_dt_last    = float(da[-1]),
        atr_last      = float(atr[-1]),
        energy_last   = float(energy_val),
        momentum_last = float(mom[-1]),
        r2            = r2,
        rmse          = rmse,
    )

    print(f"\n{SEP1}")
    print(f"  RESUMEN FINAL — {symbol}")
    print(SEP1)
    print(f"  Precio actual     : {p[-1]:>14,.4f}  USDT")
    print(f"  Open Interest     : {oi_actual:>14,.0f}")
    print(f"  Liquidez η (±1%)  : {liquidity:>14,.2f}  USDT")
    print(f"  Energia Z = A/η   : {energy_val:>14.8f}  [{classify_z(float(energy_val))}]")
    print(f"  RMSE del modelo   : {rmse:>14.6f}")
    print(f"  R²  del modelo    : {r2:>14.4f}")
    print(SEP1)
    print()
    print(interpretation)

    # ── 7. Detector de pump ──────────────────────────────────────
    print(f"\n{SEP2}")
    print(f"  DETECTOR DE ACUMULACION DE ENERGIA — {symbol}")
    print(SEP2)
    print("  Calculando dZ/dt, d2Z/dt2 y senales...", end="", flush=True)

    pump_signal = detect_pump(
        Z                = energy_series,
        atr              = atr,
        momentum         = mom,
        window_energy    = 20,
        window_atr       = 20,
        sigma_mult       = 2.0,
        sigma_mult_early = 1.0,
        recent_n         = 10,
    )
    print(" OK")

    pump_report = format_pump_report(
        ps          = pump_signal,
        symbol      = symbol,
        price_last  = float(p[-1]),
        atr_last    = float(atr[-1]),
        mom_last    = float(mom[-1]),
    )
    print(pump_report)

    # ── 8. Visualizacion ─────────────────────────────────────────
    print(f"\n  Generando graficos (3D + modelo + pump detector)...",
          flush=True)

    plot_market(
        time                = time_idx,
        price               = p,
        energy              = energy_series,
        symbol              = symbol,
        price_smooth        = p_sm,
        dp_dt_real          = dp,
        dp_dt_model         = dp_model,
        atr                 = atr,
        volume              = vol,
        feature_names       = feature_names,
        feature_importances = feat_imp,
        pump_signal         = pump_signal,
    )


# ----------------------------------------------------------------
#  PUNTO DE ENTRADA PRINCIPAL
# ----------------------------------------------------------------

def main() -> None:

    # ── Conexion ────────────────────────────────────────────────
    print(f"\n  Conectando a Binance...", end="", flush=True)
    exchange = connect()
    print(" OK")

    # ── Market Store — historial incremental ─────────────────────
    print("  Actualizando historial de mercado...", end="", flush=True)
    try:
        from data.market_store import get_store
        _store = get_store()
        _resumen = _store.update_all(top_n=200, verbose=False)
        _store.start_background_updater(interval_s=3600, top_n=200)
        print(f" {_resumen['pares_ok']} pares OK, "
              f"{_resumen['velas_nuevas']} velas nuevas OK")
    except Exception as _e:
        print(f" Error: {_e} -- el bot continua sin historial local")

    # FLUJO: Arrancar directamente en Modo 2 (scanner) sin mostrar menu inicial.
    #        El unico punto de interaccion es el menu post-scan al finalizar.
    print(f"\n  Iniciando scanner de momentum...")

    # ── Configuración de sesión ──────────────────────────────────
    _capital = 1000.0
    try:
        from scanner.session_config import ask_session_config, save_session_config
        _cfg = ask_session_config()
        save_session_config(_cfg)
        _capital = _cfg.get("capital", 1000.0)
    except (KeyboardInterrupt, EOFError):
        print("\n  Cancelado — usando capital por defecto 1000 USDT")
    except Exception:
        pass

    risk_engine  = RiskEngine(capital=_capital)
    paper_trader = PaperTrader(risk_engine=risk_engine, fresh_start=False)

    # ── PTC — Portfolio Trailing Capture ─────────────────────────
    pool_capital_tracker = PoolCapitalTracker(
        capital_total=risk_engine.capital,
        pct_pool_a=0.40,
        pct_pool_b=0.60,
    )
    basket_manager = BasketManager(
        pool_capital_tracker=pool_capital_tracker,
        risk_engine=risk_engine,
    )
    try:
        basket_manager.on_startup()   # recovery + migrate_legacy_trades
    except Exception as _bse:
        import traceback as _tb2
        print(f"  [PTC WARNING] on_startup error (non-fatal): {_bse}")
        print(_tb2.format_exc(limit=3))

    # Thread del monitor de basket — cada 15 s, daemon
    import threading as _threading

    # ── Stats Engine bridge (thread-safe) ──────────────────────────────────────
    class _SharedStatsState:
        def __init__(self):
            self._lock    = _threading.Lock()
            self._result  = {}
            self._running = True
            self._trigger = _threading.Event()
        def write(self, r):
            with self._lock:
                self._result = r
        def read(self):
            with self._lock:
                return dict(self._result)
        def trigger(self):
            self._trigger.set()
        def stop(self):
            with self._lock:
                self._running = False
            self._trigger.set()
        @property
        def running(self):
            with self._lock:
                return self._running

    def _stats_engine_thread(shared, interval_s=300):
        try:
            from trading.stats_engine import run_stats_engine
        except ImportError:
            return
        while shared.running:
            shared._trigger.clear()
            try:
                shared.write(run_stats_engine())
            except Exception as _e:
                shared.write({"ok": False, "error": str(_e), "n_trades": 0,
                              "global": {}, "recs": [], "health": 0})
            shared._trigger.wait(timeout=interval_s)

    def _basket_monitor_loop(stop_ev: "_threading.Event") -> None:
        import logging as _lg
        _log = _lg.getLogger("ptc.monitor")
        _errors = 0
        while not stop_ev.is_set():
            try:
                basket_manager.monitor_basket()
                _errors = 0
            except Exception as _e:
                _errors += 1
                _log.error("monitor_basket error #%d: %s", _errors, _e, exc_info=True)
            stop_ev.wait(timeout=15)

    _basket_stop = _threading.Event()
    _basket_thread = _threading.Thread(
        target=_basket_monitor_loop,
        args=(_basket_stop,),
        name="basket_monitor",
        daemon=True,
    )
    _basket_thread.start()

    # ── HARVEST CYCLE — Módulo 8 ──────────────────────────────────
    try:
        from trading.harvest_cycle import register_instance as _hc_register
        harvest_manager = HarvestCycleManager(capital=200.0)
        _hc_register(harvest_manager)
        print("  [HARVEST] HarvestCycleManager OK — capital=200 USDT")
    except Exception as _he:
        import traceback as _tb
        _err_txt = f"[HARVEST ERROR] {_he}\n{_tb.format_exc()}"
        print(_err_txt)
        try:
            _fixed = r"C:\Users\camar\Documents\Bots\harvest_error.txt"
            with open(_fixed, "w") as _f:
                _f.write(_err_txt)
        except Exception:
            pass
        harvest_manager = None

    def _harvest_loop(stop_ev: "_threading.Event") -> None:
        import logging as _lg
        _log_h = _lg.getLogger("harvest.monitor")
        while not stop_ev.is_set():
            try:
                harvest_manager.tick()
            except Exception as _e:
                _log_h.error("harvest tick error: %s", _e, exc_info=True)
            stop_ev.wait(timeout=1)

    _harvest_stop  = _threading.Event()
    _harvest_thread = _threading.Thread(
        target=_harvest_loop,
        args=(_harvest_stop,),
        name="harvest_monitor",
        daemon=True,
    )
    _harvest_thread.start()

    # Stats Engine — recalcula estadísticas cada 5 minutos o tras cierre de trade
    shared_stats = _SharedStatsState()
    _se_thread = _threading.Thread(
        target=_stats_engine_thread, args=(shared_stats, 300),
        name="stats-engine", daemon=True,
    )
    _se_thread.start()

    while True:
        # FIX REVERSAL LIVE: run_scanner ahora retorna (results, reversal_extra)
        # reversal_extra = tokens con var24h > 12% para el panel de reversiones
        results, reversal_extra = run_scanner(exchange)

        if not results:
            # Sin resultados (error de conexion u otro) → salir
            break

        # ── Prompt modo LIVE ────────────────────────────────────
        if LIVE_MODE_ENABLED:
            from trading.harvest_cycle import get_instance as _hc_chk
            print(f"  [HARVEST PRE-LIVE] harvest_manager={harvest_manager!r}  singleton={_hc_chk()!r}")
            try:
                ans = input(
                    "\n  ¿Activar modo LIVE (actualización cada 5s)?  [S/n]: "
                ).strip().lower()
            except (EOFError, KeyboardInterrupt):
                ans = "n"
            if ans in ("", "s", "si", "sí", "y", "yes"):
                # FIX REVERSAL LIVE: pasar reversal_extra al live mode
                # para que REZ y otros pumps extremos aparezcan en reversiones
                run_live_display(exchange, results,
                                 reversal_extra=reversal_extra,
                                 paper_trader=paper_trader,
                                 basket_manager=basket_manager,
                                 shared_stats=shared_stats)

        # Menu interactivo post-scan (unico punto de decision del usuario)
        action = post_scan_menu(exchange, results)

        if action == "rescan":
            continue
        else:
            break

    # Detener el monitor de basket limpiamente
    _basket_stop.set()
    _basket_thread.join(timeout=20)
    _harvest_stop.set()
    _harvest_thread.join(timeout=10)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n  Interrumpido por el usuario.")
        sys.exit(0)
