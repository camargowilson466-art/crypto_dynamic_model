# AUDITORÍA COMPLETA DEL BOT — Crypto Dynamic Model
## Prompt para Claude: auditoría exhaustiva, corrección de errores y conexión de módulos

---

## CONTEXTO DEL PROYECTO

Sistema de trading algorítmico con dos bots integrados:

```
ARQUITECTURA GENERAL
  main_unified.py                       ← punto de entrada único
    ├── Bot 1: crypto_dynamic_model/    ← Scanner Momentum (sync, REST)
    │     ├── scanner/live_mode.py      ← display Rich + 6 vistas + 6 threads
    │     ├── scanner/momentum_scanner.py
    │     ├── analysis/jenkins_parabolic.py
    │     ├── analysis/parabola_detector.py
    │     ├── analysis/jens_score.py
    │     ├── trading/risk_engine.py    ← 20 filtros de entrada
    │     ├── trading/paper_trader.py   ← Trade dataclass + PaperTrader
    │     ├── trading/trade_logger.py   ← CSV paper_trades.csv
    │     ├── trading/backtest_full.py  ← simulación vela a vela
    │     ├── trading/stats_engine.py   ← motor estadístico (NUEVO)
    │     ├── trading/macro_filter.py   ← MacroFilter (LightGBM 1d)
    │     ├── training/ai_entry.py      ← CandlePatternAI (3 modelos)
    │     ├── training/sampler.py       ← muestreo estratificado v1
    │     └── training/sampler_v2.py   ← muestreo v2 (quality_score label, NUEVO)
    └── Bot 2: crypto_pd_detector/      ← P&D Detector (async, WebSocket)
          ├── data/fetcher.py
          ├── analysis/phase_detector.py
          ├── analysis/pattern_scorer.py
          └── ...
```

**Flujo de datos activo:**
```
Binance API
  → momentum_scanner.py (señales LONG)
  → live_mode.py (top20_rescan / full_rescan / ticker_watcher / jenkins_scanner)
  → paper_trader.process_signal(row, jens, df=df_1d)
      → risk_engine.evaluate_entry()    [20 checks]
          → macro_filter.check(df_1d)   [check #15 — LightGBM 1d]
      → Trade dataclass creado
      → paper_trader.update_all()       [cada 5s — SL/TP/trailing]
      → trade_logger.log_close()        [CSV paper_trades.csv]
          → stats_engine_thread triggers → run_stats_engine()
  → live_mode.py: vistas 1-6
      → [5] build_stats_panel(shared_stats)
      → [6] build_ai_panel(shared_ai)
```

**Threads activos en live mode:**
```
T1  price_updater_thread      (cada 5s)
T2  top20_rescan_thread       (cada 60s) — llama process_signal para LONGs
T3  full_rescan_thread        (cada 5min)
T4  ticker_watcher_thread     (cada 60s) — detecta pumps externos
T5  keyboard_listener_thread  (polling 50ms)
T6  jenkins_scanner_thread    (cada 60s)
T7  pd_detector_thread        (asyncio, daemon) — Bot 2
T8  stats_engine_thread       (cada 5min o trigger, NUEVO)
T9  ai_inference_thread       (cada 60s, NUEVO)
```

**Clases de puente thread-safe:**
```
SharedPDState    ← Bot 2 → display
SharedStatsState ← stats_engine → display [5]   (NUEVO)
SharedAIState    ← ai_inference → display [6]   (NUEVO)
```

---

## ARCHIVOS A AUDITAR (en orden de prioridad)

### GRUPO A — Pipeline de trading activo (CRÍTICO)

```
main_unified.py
crypto_dynamic_model/trading/risk_engine.py
crypto_dynamic_model/trading/paper_trader.py
crypto_dynamic_model/trading/trade_logger.py
crypto_dynamic_model/trading/macro_filter.py
crypto_dynamic_model/scanner/live_mode.py
crypto_dynamic_model/scanner/momentum_scanner.py
```

### GRUPO B — Módulos nuevos (RECIÉN CREADOS — máximo riesgo de bugs)

```
crypto_dynamic_model/trading/stats_engine.py
crypto_dynamic_model/training/sampler_v2.py
```

### GRUPO C — Módulos de análisis activos

```
crypto_dynamic_model/analysis/jenkins_parabolic.py
crypto_dynamic_model/analysis/parabola_detector.py
crypto_dynamic_model/analysis/jens_score.py
crypto_dynamic_model/trading/backtest_full.py
crypto_dynamic_model/training/ai_entry.py
```

### GRUPO D — Módulos potencialmente huérfanos (¿código muerto?)

```
crypto_dynamic_model/trading/position_manager.py
crypto_dynamic_model/trading/live_trader.py
crypto_dynamic_model/trading/backtester.py
crypto_dynamic_model/data/market_data.py
crypto_dynamic_model/data/orderbook_data.py
crypto_dynamic_model/features/volatility.py
crypto_dynamic_model/features/open_interest.py
crypto_dynamic_model/features/derivatives.py
crypto_dynamic_model/features/liquidity.py
crypto_dynamic_model/model/dynamic_model.py
crypto_dynamic_model/model/market_energy.py
crypto_dynamic_model/analysis/pump_detector.py
crypto_dynamic_model/visualization/market_3d_plot.py
```

---

## CHECKLIST DE AUDITORÍA — 8 DIMENSIONES

---

### DIMENSIÓN 1: ERRORES DE COMPATIBILIDAD DE DATOS

**1.1 — Deserialización de Trade con nuevos campos**

`paper_trader.py` tiene `_load_open_trades()` que hace `Trade(**d)` desde JSON.
Si existe un `open_trades.json` previo al añadir `signal_price` y `quality_score`,
el `Trade(**d)` fallará con `TypeError: unexpected keyword argument` o los campos
faltarán silenciosamente.

```
VERIFICAR:
  - ¿_load_open_trades() maneja campos nuevos con valores por defecto?
  - ¿Trade dataclass tiene default para todos los campos nuevos?
  - ¿El JSON serializado con asdict() incluye los nuevos campos?
  - Si hay campos en el JSON que no existen en el dataclass, ¿crashea?
ACCIÓN: aplicar patrón defensivo en _load_open_trades():
  known = {k: v for k, v in d.items() if k in Trade.__dataclass_fields__}
  trade = Trade(**known)
```

**1.2 — Compatibilidad backward del CSV paper_trades.csv**

`trade_logger.py` añadió 4 columnas nuevas. Si existe un CSV previo sin esas columnas,
`pd.read_csv()` en `stats_engine.py` devolverá NaN para esas columnas en filas antiguas.

```
VERIFICAR:
  - stats_engine._load_paper_trades() maneja columnas ausentes con fillna/getattr
  - compute_quality_score() no falla si max_price_seen es NaN
  - La función load_all_trades() no filtra filas antiguas que no tienen quality_score
ACCIÓN: asegurar que todas las columnas opcionales se inicializan con float('nan')
  antes de cualquier cálculo.
```

**1.3 — CSV backtest legado sin signal_price/quality_score**

`stats_engine._load_backtest_trades()` intenta leer `backtest_full_*.csv` viejos.
Esos CSVs no tienen `signal_price` ni `quality_score`. El rename dict tampoco
contempla todos los nombres alternativos que puede tener cada columna.

```
VERIFICAR:
  - ¿rename dict en _load_backtest_trades() cubre todos los casos?
  - ¿Qué pasa si 'pnl_pct_lev' no existe (backtest antiguo solo tenía 'pnl_pct')?
  - ¿'mae_pct_raw' y 'mfe_pct_raw' son los nombres reales en el CSV?
    (en backtest_full.py save_results() se guardan como 'max_loss_pct'/'max_profit_pct')
ACCIÓN: verificar que el rename dict mapea exactamente los nombres del CSV generado
  por save_results(), no los nombres del dataclass Python.
```

---

### DIMENSIÓN 2: INTERFACES ROTAS O MÉTODOS INEXISTENTES

**2.1 — MacroFilter.predict_proba() — MÉTODO PROBABLEMENTE INEXISTENTE**

En `main_unified.py`, `ai_inference_thread()` llama:
```python
proba = mf.predict_proba(df_1d)
```

```
VERIFICAR en macro_filter.py:
  - ¿Existe el método predict_proba() en la clase MacroFilter?
  - ¿Qué métodos públicos tiene MacroFilter? (probablemente solo check() y load())
  - Si predict_proba() no existe, el try/except lo silencia — pero nunca habrá
    confidence > 0.0 en el SharedAIState, haciendo el panel [6] inútil.
ACCIÓN: si no existe, implementarlo o eliminar la llamada y dejar confidence=0.0
  con una nota clara.
```

**2.2 — MacroFilter.check() — signatura real**

`ai_inference_thread` llama `mf.check(df_1d=df_1d, bot_direction="LONG")`.

```
VERIFICAR en macro_filter.py:
  - ¿El parámetro se llama exactamente 'bot_direction' o 'direction'?
  - ¿Retorna (bool, str) o algo diferente?
  - ¿Lanza excepción si df_1d tiene menos de N filas?
ACCIÓN: alinear la llamada con la signatura real.
```

**2.3 — paper_trader.get_rejected_today() — método referenciado en el panel**

`build_paper_trading_panel()` en `live_mode.py` llama `pt.get_rejected_today()`.

```
VERIFICAR en paper_trader.py:
  - ¿Existe get_rejected_today()? ¿O se llama diferente?
  - ¿Hay un mecanismo de "hoy" o solo devuelve todos los rechazados?
ACCIÓN: verificar y corregir la llamada si el método no existe.
```

**2.4 — paper_trader.close_all_at_market() — llamado al salir del bot**

`live_mode.py` al finalizar llama `paper_trader.close_all_at_market(exchange=exchange)`.

```
VERIFICAR en paper_trader.py:
  - ¿Existe este método?
  - ¿Usa el exchange para obtener precio de mercado real o usa current_price?
  - ¿Llama a trade_logger.log_close() para cada trade cerrado?
  - ¿Dispara shared_stats.trigger() para recalcular estadísticas al salir?
ACCIÓN: si existe, verificar que guarda en CSV. Si no existe, el bot termina
  sin cerrar trades — crítico.
```

**2.5 — stats_engine.run_stats_engine() — rutas de archivo hardcodeadas**

`stats_engine.py` usa rutas relativas:
```python
PAPER_TRADES_CSV = "paper_trades.csv"
BACKTEST_GLOB    = "backtest_full_*.csv"
```

```
VERIFICAR:
  - ¿Desde qué directorio se ejecuta el proceso? ¿crypto_dynamic_model/ o la raíz?
  - Si se ejecuta desde la raíz del repo, las rutas relativas apuntan al lugar correcto.
  - ¿Existe un mecanismo de path absoluto basado en __file__?
ACCIÓN: usar Path(__file__).parent.parent / "paper_trades.csv" o pasar la ruta
  desde main_unified.py donde se conoce el directorio de trabajo.
```

---

### DIMENSIÓN 3: RACE CONDITIONS Y THREAD SAFETY

**3.1 — SharedStatsState._trigger: Event no thread-safe en stop()**

```python
def stop(self):
    with self._lock:
        self._running = False
    self._trigger.set()   # ← fuera del lock
```

```
VERIFICAR:
  - ¿El Event.set() fuera del lock puede causar que stats_engine_thread lea
    running=True, espere en _trigger.wait(), y luego stop() haga set()
    después de que el thread ya terminó? (inofensivo pero inelegante)
  - ¿Hay riesgo de que _trigger.wait() nunca despierte si stop() se llama
    exactamente mientras el thread está ejecutando run_stats_engine()?
ACCIÓN: el patrón es correcto pero documentarlo. El Event garantiza despertar
  aunque se llame después de que el thread ya terminó de esperar.
```

**3.2 — ai_symbols_ref: lista mutable compartida sin lock**

En `main_unified.py`:
```python
_ai_symbols: list[str] = []

def _get_ai_symbols() -> list[str]:
    return list(_ai_symbols)
```

En `live_mode.py` (render loop):
```python
_ai_symbols.clear()
_ai_symbols.extend(_cur_syms)
```

```
VERIFICAR:
  - clear() + extend() no son atómicas. Si ai_inference_thread llama
    _get_ai_symbols() exactamente entre clear() y extend(), obtendrá lista vacía.
  - En CPython el GIL protege operaciones de lista individuales, pero
    clear+extend es una secuencia no atómica.
ACCIÓN: usar threading.Lock() alrededor de clear+extend, o asignar nueva lista
  en lugar de mutar: ai_symbols_ref[:] = _cur_syms (aún no atómico con GIL
  pero más seguro). Mejor aún: usar una deque thread-safe o un Lock explícito.
```

**3.3 — _MACRO_FILTER global sin lock (ya conocido)**

```python
# risk_engine.py
_MACRO_FILTER = None

def _get_macro_filter():
    global _MACRO_FILTER
    if _MACRO_FILTER is None:
        _MACRO_FILTER = load_macro_filter()
    return _MACRO_FILTER
```

```
VERIFICAR:
  - Sin lock, dos threads pueden llamar load_macro_filter() simultáneamente.
  - En CPython es benigno (GIL garantiza asignación atómica), pero
    load_macro_filter() puede tardar ~500ms cargando el .pkl.
  - Durante ese tiempo puede cargarse dos veces.
ACCIÓN: añadir threading.Lock() para garantizar carga única:
  _MACRO_FILTER_LOCK = threading.Lock()
  def _get_macro_filter():
      global _MACRO_FILTER
      if _MACRO_FILTER is None:
          with _MACRO_FILTER_LOCK:
              if _MACRO_FILTER is None:
                  _MACRO_FILTER = load_macro_filter()
      return _MACRO_FILTER
```

**3.4 — stats_engine_thread: trigger sin protección de doble disparo**

```python
shared._trigger.wait(timeout=300)
shared._trigger.clear()
```

```
VERIFICAR:
  - Si paper_trader cierra 3 trades casi simultáneamente (cada uno dispara trigger()),
    el thread solo se ejecutará una vez (event ya seteado). Correcto.
  - Pero si trigger() se llama entre wait() y clear(), el segundo trigger
    se pierde. ¿Es importante? Sí, si los 3 trades cerraron y el stats
    se calcula con solo 1 de los 3.
ACCIÓN: Event.wait() + clear() es el patrón correcto para esto. El stats engine
  recalculará TODO desde cero cada vez (no incremental), así que no importa
  cuántos triggers se perdieron — el siguiente ciclo los incluirá todos.
  Documentar esta decisión.
```

---

### DIMENSIÓN 4: LÓGICA DE NEGOCIO INCORRECTA O INCOHERENTE

**4.1 — quality_score en stats_engine vs paper_trader — ¿quién lo calcula?**

El `quality_score` se definió para calcularse "al cierre por el stats engine".
Pero en `paper_trader.py`, el campo `quality_score: float = 0.0` nunca se actualiza
al cerrar un trade. En `trade_logger.log_close()`, `quality_score` siempre será 0.0.

```
VERIFICAR:
  - ¿En qué momento se calcula quality_score para un trade de paper trading?
  - stats_engine.py lo recalcula en load_all_trades() donde quality_score es NaN o 0.
  - Pero trade_logger escribe 0.0 al CSV — no NaN.
  - En load_paper_trades(), el mask es:
    mask = df["quality_score"].isna() | (df["quality_score"] == 0)
    Esto incluirá rows con 0.0 real (trade de calidad cero) incorrectamente.
ACCIÓN:
  1. Al cerrar un trade en paper_trader._close_trade() (o donde sea que se cierre),
     calcular quality_score usando compute_quality_score() y guardarlo en t.quality_score
     ANTES de llamar trade_logger.log_close().
  2. O alternativamente, en trade_logger.log_close() escribir float('nan') cuando
     quality_score es 0.0, para que stats_engine lo detecte y recalcule.
```

**4.2 — stats_engine_thread no se dispara cuando cierra un trade**

`stats_engine_thread` corre cada 5 minutos o cuando se llama `shared_stats.trigger()`.
Pero `paper_trader` no tiene referencia a `shared_stats` — nadie llama `trigger()`.

```
VERIFICAR en todo el pipeline:
  - ¿Hay algún lugar donde shared_stats.trigger() se llame después de un trade cerrado?
  - paper_trader.py no tiene shared_stats.
  - live_mode.py llama update_all() que puede cerrar trades, pero tampoco llama trigger().
ACCIÓN: pasar shared_stats a paper_trader o a update_all(), y llamar
  shared_stats.trigger() cada vez que un trade se cierra (is_closed = True).
  Alternativa: live_mode detecta el cierre (len(closed_now) > 0) y dispara trigger.
```

**4.3 — ticker_watcher_thread: señales duplicadas con top20_rescan**

`ticker_watcher_thread` dispara `process_signal` para tokens con `delta_60s >= 4%`.
Algunos de esos tokens pueden estar en el top20 y ya haber sido procesados por
`top20_rescan_thread`.

```
VERIFICAR:
  - ¿process_signal() tiene protección contra abrir posición si ya hay una abierta?
    → Sí: `if symbol in self.open: return {"opened": False, ...}`
  - ¿Pero qué pasa si el mismo símbolo es enviado por ticker_watcher y top20_rescan
    casi simultáneamente? ¿Hay un lock en process_signal?
  - El lock debería estar en la verificación + apertura de posición (check-then-act).
ACCIÓN: verificar que process_signal() tiene un lock que envuelve el check
  `if symbol in self.open` + la creación del trade. Si no, hay race condition
  que puede abrir posición duplicada.
```

**4.4 — max_price_seen/min_price_seen: actualización solo en una dirección**

En `paper_trader.update_all()`:
```python
if trade.direction == "LONG":
    trade.max_price_seen = max(trade.max_price_seen, price)
else:
    trade.min_price_seen = min(trade.min_price_seen, price)
```

```
VERIFICAR:
  - Para LONGs, min_price_seen nunca se actualiza después de la apertura.
  - Para SHORTs, max_price_seen nunca se actualiza después de la apertura.
  - En compute_quality_score(), se usa AMBOS max_price y min_price para calcular
    MAE y MFE. Para LONGs: mae = entry - min_price (✓ correcto) pero
    min_price_seen fue inicializado a entry_price y nunca bajó más → MAE siempre 0.
ACCIÓN: actualizar AMBOS en update_all() independientemente de la dirección:
  trade.max_price_seen = max(trade.max_price_seen, price)
  trade.min_price_seen = min(trade.min_price_seen, price)
  Esto es necesario para MAE/MFE correcto en ambas direcciones.
```

**4.5 — risk_engine: df=None bypassa MacroFilter — ¿cobertura real?**

De la auditoría previa, estos paths bypasan MacroFilter (df=None):
- `_route_reversal_shorts` → SHORTs de reversión
- `jenkins_scanner_thread` → Jenkins DIRECT LONG
- `_execute_pd_signal` → SHORTs P&D

```
VERIFICAR:
  - Jenkins direct: ¿en jenkins_scanner_thread se puede obtener df_1d antes de
    llamar process_signal? Jenkins ya descarga OHLCV del símbolo — ¿puede reutilizarse?
  - ¿Cuántos trades abre Jenkins sin pasar por MacroFilter? Cuantificar el bypass.
  - Para SHORTs de reversión: ¿es intencional que no pasen por MacroFilter?
    El modelo 1d SHORT precision es 68.8% — bloqueará SHORTs en contexto alcista.
    Si el mercado es alcista y tenemos un pump de +5%, ¿queremos bloquear el SHORT?
ACCIÓN:
  1. En jenkins_scanner_thread: buscar dónde se descarga OHLCV y pasar df_1d.
  2. Documentar explícitamente por qué los SHORTs de reversión bypasan MacroFilter.
```

**4.6 — backtest_full.py: quality_score usa pnl_pct_raw (sin leverage)**

En `save_results()` del backtest:
```python
rr_real = t.pnl_pct_raw / (sl_dist / t.entry_price * 100) ...
```

```
VERIFICAR:
  - pnl_pct_raw es sin apalancamiento. ¿Debería ser pnl_pct_lev?
  - El paper_trader usa leverage en el sizing pero pnl_pct en trade_logger
    es sin apalancamiento también. ¿Son comparables?
  - La fórmula quality_score en backtest_full debe ser consistente con
    compute_quality_score() en stats_engine.py.
ACCIÓN: unificar la fórmula — usar siempre pnl_pct sin leverage para comparabilidad
  o siempre con leverage. Documentar la decisión.
```

---

### DIMENSIÓN 5: MÓDULOS HUÉRFANOS Y CÓDIGO MUERTO

**5.1 — Auditar si estos archivos son referenciados desde algún archivo activo:**

```
trading/position_manager.py  → ¿importado en algún lugar?
trading/live_trader.py       → ¿vs paper_trader.py? ¿cuál se usa?
trading/backtester.py        → ¿vs backtest_full.py? ¿cuál se usa?
data/market_data.py          → ¿vs data/binance_connector.py?
data/orderbook_data.py       → ¿usado en live_mode o scanner?
features/volatility.py       → ¿usado en risk_engine o scanner?
features/open_interest.py    → ¿usado en risk_engine o sampler?
features/derivatives.py      → ¿usado?
features/liquidity.py        → ¿usado?
model/dynamic_model.py       → ¿usado en producción o es prototipo?
model/market_energy.py       → ¿usado?
analysis/pump_detector.py    → ¿vs jenkins_parabolic.py?
visualization/market_3d_plot.py → ¿usado?
training/trainer.py          → ¿vs train_ai.py?
training/profiler.py         → ¿usado?
```

```
ACCIÓN para cada archivo huérfano confirmado:
  OPCIÓN A: Si tiene lógica valiosa no duplicada → integrarlo al pipeline activo.
  OPCIÓN B: Si es código muerto confirmado → moverlo a un directorio _archive/
             o eliminarlo con comentario en git.
  OPCIÓN C: Si es herramienta de desarrollo (diagnóstico, profiling) → mantener
             pero documentar que no es parte del pipeline.
```

**5.2 — tests/ directory — ¿los tests cubren el código nuevo?**

```
VERIFICAR:
  - test_auditoria_completa.py, test_auditoria_v2.py, test_auditoria_v3.py
    ¿cubren paper_trader con los nuevos campos?
  - ¿Hay tests para stats_engine.py? (probablemente no, es nuevo)
  - ¿Hay tests para sampler_v2.py?
  - ¿Los tests existentes fallan por los cambios recientes (nuevos campos en Trade)?
ACCIÓN: ejecutar pytest y reportar qué tests fallan. Corregir los que fallen
  por los cambios del nuevo código.
```

---

### DIMENSIÓN 6: EFICIENCIA Y RENDIMIENTO

**6.1 — stats_engine.load_all_trades(): recalcula quality_score en CADA llamada**

Cada vez que corre `run_stats_engine()` (cada 5 min), itera sobre TODAS las filas
del CSV y recalcula `quality_score` para las que son 0.0 o NaN.
Con backtest de 10,000+ trades, esto puede ser lento.

```
VERIFICAR:
  - ¿Cuánto tarda load_all_trades() con 10,000 filas + backtest?
  - ¿La recalculación masiva bloquea el thread de stats durante segundos?
ACCIÓN: cachear quality_score calculado — una vez calculado para una fila,
  guardar en disco (o mantener en memoria). Usar un archivo .cache_qs.parquet
  con hash del CSV como invalidación.
  Alternativa simple: solo recalcular en trades donde quality_score IS NULL o 0
  Y la fecha es reciente (último día).
```

**6.2 — ai_inference_thread: fetch_ohlcv por cada símbolo en bucle secuencial**

El thread hace 20 llamadas REST secuenciales (una por símbolo) en el loop principal.
Con 60s de intervalo y 20 tokens × ~0.3s por llamada = 6s de bloqueo.

```
VERIFICAR:
  - ¿Las llamadas al exchange son bloqueantes (sync)?
  - ¿El exchange tiene rate limiting configurado?
  - 6s de fetch + tiempo de inferencia puede ser > 60s → el thread nunca duerme.
ACCIÓN: usar ThreadPoolExecutor(max_workers=5) para paralelizar los fetches:
  from concurrent.futures import ThreadPoolExecutor, as_completed
  with ThreadPoolExecutor(max_workers=5) as pool:
      futures = {pool.submit(_fetch_ohlcv, sym, "1d", 60): sym for sym in symbols}
  Reducir de 6s a ~1.5s para 20 símbolos.
```

**6.3 — momentum_scanner.py: ¿hace fetches redundantes con los threads de live_mode?**

`top20_rescan_thread` y `full_rescan_thread` llaman funciones del scanner que
descargan OHLCV. `ai_inference_thread` también descarga el mismo OHLCV (1d) de los
mismos tokens.

```
VERIFICAR:
  - ¿Hay un cache de OHLCV compartido entre threads?
  - ¿Cuántas llamadas REST totales se hacen por minuto?
  - ¿Se está acercando al rate limit de Binance (72,000/hora)?
ACCIÓN: implementar un cache de OHLCV con TTL (ej: 55s para 1h bars, 50s para 15m).
  dict global: _ohlcv_cache = {(symbol, tf): (timestamp, df)}
  Con lock. Reducir llamadas en ~50%.
```

**6.4 — build_stats_panel(): se ejecuta en el render loop (1 FPS)**

`build_stats_panel()` llama `shared_stats.read()` que es O(1).
Pero si `result` tiene 10,000 trades en `by_symbol`, la iteración para generar
el panel puede ser lenta.

```
VERIFICAR:
  - ¿`by_symbol` en el resultado tiene todos los símbolos o solo top N?
  - ¿La generación del panel (string formatting) es > 100ms?
ACCIÓN: en stats_engine, limitar `by_symbol` a top 20 por n_trades.
  El panel ya muestra max top N por tamaño de pantalla.
```

**6.5 — backtest_full.py: quality_score calculado en un loop Python puro**

En `save_results()`, el cálculo de `quality_score` está en un loop Python
que itera sobre cada trade uno a uno.

```
VERIFICAR:
  - ¿Cuántos trades tiene el backtest típicamente? (30 días × 50 símbolos = cientos a miles)
  - ¿El loop es notablemente lento?
ACCIÓN: vectorizar con pandas/numpy:
  df["sl_dist"] = abs(df["entry_price"] - df["sl"])
  df["mae_norm"] = (df["max_loss_pct"] / 100).clip(0, 1)
  ... etc.
  Esto aplica solo en save_results() si se convierte a DataFrame antes de guardar.
```

---

### DIMENSIÓN 7: INCOHERENCIAS DE DISEÑO

**7.1 — Dos sistemas de backtest: backtester.py vs backtest_full.py**

Existe `trading/backtester.py` Y `trading/backtest_full.py`.

```
VERIFICAR:
  - ¿Cuál es el activo? ¿Cuál fue el prototipo?
  - ¿backtester.py tiene lógica que backtest_full.py no tiene?
  - ¿Se puede eliminar backtester.py?
ACCIÓN: Leer ambos, determinar cuál es el sistema canónico y eliminar o
  archiviar el otro con nota en git.
```

**7.2 — Dos sistemas de trading: live_trader.py vs paper_trader.py**

`trading/live_trader.py` existe junto a `trading/paper_trader.py`.

```
VERIFICAR:
  - ¿live_trader.py ejecuta órdenes reales en Binance?
  - ¿Está integrado en el pipeline? ¿O es código abandonado de una fase anterior?
  - ¿Comparte la lógica de RiskEngine y TradeLogger?
ACCIÓN: si live_trader.py tiene trades reales, debe compartir la misma lógica
  de riesgo que paper_trader. Si es prototipo abandonado, archivar.
```

**7.3 — CandlePatternAI.should_enter() — método que nunca se llama**

`ai_entry.py` tiene `should_enter(df_1d, df_1h, df_15m, direction)` que pondera
3 modelos. Pero el pipeline solo usa `MacroFilter.check()` que usa solo el modelo 1d.

```
VERIFICAR:
  - ¿should_enter() funciona correctamente con los datos actuales?
  - ¿Tiene tests?
  - ¿El ai_inference_thread podría llamar should_enter() en lugar de mf.check()?
    (solo cuando modelos 1h/15m sean entrenados con quality_score y sean confiables)
ACCIÓN: documentar que should_enter() es código preparatorio para el futuro.
  Añadir un TODO claro: "Activar cuando precision_1h >= 60% y precision_15m >= 60%".
```

**7.4 — sampler_v2.py label: quality_score como REGRESIÓN**

`sampler_v2.py` genera `quality_score` como label float 0–1 (regresión).
Pero `ai_entry.py` (CandlePatternAI) está diseñado para clasificación multiclase
(LONG/SHORT/NEUTRAL con LightGBM `objective: multiclass`).

```
VERIFICAR:
  - ¿Se necesita un train_ai_v2.py con objective='regression' o 'mse'?
  - ¿LightGBM puede hacer regresión con los mismos hiperparámetros?
  - ¿El sistema de pesos (50%/30%/20% por timeframe) aplica a regresión?
  - ¿Cómo se convierte quality_score (float) a señal de trading (LONG/SHORT/HOLD)?
ACCIÓN: crear train_ai_v2.py con:
  - objective: 'regression' o 'huber'
  - umbral: quality_score >= 0.55 → LONG, <= 0.35 → SHORT (no entrar), resto HOLD
  - CandlePatternAI_v2 que use quality_score threshold en lugar de precision clase
```

**7.5 — stats_engine: quality_score en backtest reconstruye max_price desde porcentaje**

En `load_all_trades()`:
```python
maxp = ep * (1 + r["mfe_pct_raw"] / 100) if r.get("direction") == "LONG" ...
```

```
VERIFICAR:
  - ¿mfe_pct_raw en el backtest CSV es relativo al entry_price? (debería ser)
  - ¿La reconstrucción es correcta para SHORTs?
    Para SHORT: MFE es la baja del precio, así que max_price = ep (sin movimiento al alza)
    y min_price = ep * (1 - mfe_pct_raw/100)
    El código actual parece correcto para LONG pero revisar SHORT.
ACCIÓN: verificar con un caso concreto de SHORT del backtest.
```

---

### DIMENSIÓN 8: CONEXIONES FALTANTES IDENTIFICADAS

**8.1 — stats_engine_thread no recibe trigger cuando cierra un trade [CRÍTICO]**

Como se identificó en 4.2, nadie llama `shared_stats.trigger()`.

```
CONEXIÓN A IMPLEMENTAR:
  En live_mode.py, en el loop principal de update_all():

  closed_now = paper_trader.update_all(live_prices, live_data, exchange)
  if closed_now:
      # Calcular quality_score para cada trade cerrado antes de guardar
      for t in closed_now:
          t.quality_score = compute_quality_score(...)
      if shared_stats is not None:
          shared_stats.trigger()

  O pasar shared_stats al paper_trader y disparar en _close_trade().
```

**8.2 — quality_score no se calcula en el momento del cierre del trade**

```
CONEXIÓN A IMPLEMENTAR:
  En paper_trader._close_trade() (o donde se cierra definitivamente):

  from trading.stats_engine import compute_quality_score
  trade.quality_score = compute_quality_score(
      entry_price = trade.entry_price,
      exit_price  = trade.exit_price,
      sl          = trade.sl,
      tp3         = trade.tp3,
      max_price   = trade.max_price_seen,
      min_price   = trade.min_price_seen,
      direction   = trade.direction,
      pnl_pct     = trade.pnl_pct,
  )
  Esto debe ocurrir ANTES de trade_logger.log_close().
```

**8.3 — ai_inference_thread: resultado no influye en process_signal**

El `SharedAIState` almacena scores por símbolo pero el `risk_engine.evaluate_entry()`
no los consulta. La IA está en un display separado pero no afecta las decisiones.

```
VERIFICAR intencionalidad:
  - ¿Es intencional que la inferencia de ai_inference_thread no afecte las entradas?
  - ¿O la idea era que complementara al MacroFilter?

OPCIÓN A (recomendada a corto plazo):
  Dejar como está — el display [6] muestra el estado para diagnóstico visual.
  Añadir nota en código: "Inferencia solo informativa — no afecta risk_engine."

OPCIÓN B (largo plazo, cuando modelos sean confiables):
  En evaluate_entry() check #16: consultar SharedAIState y añadir como señal
  adicional al score final.
```

**8.4 — jenkins_scanner_thread: sin df_1d → MacroFilter bypassed**

```
CONEXIÓN A IMPLEMENTAR:
  En jenkins_scanner_thread, cuando se construye scanner_row para un token Jenkins:

  try:
      df_1d = _fetch_df_1d(exchange, sym_futures)
  except Exception:
      df_1d = None
  paper_trader.process_signal(scanner_row, jens, df=df_1d)

  Esto requiere que _fetch_df_1d esté disponible en el scope de jenkins_scanner_thread.
  Ya existe en live_mode.py — verificar que es accesible.
```

**8.5 — SharedStatsState y SharedAIState: no tienen referencia a paper_trader**

```
VERIFICAR:
  - ¿live_mode.py recibe shared_stats y shared_ai en run_live_display()?
    → Sí, se añadió en esta sesión.
  - ¿price_updater_thread recibe shared_stats para disparar trigger?
    → No actualmente. El trigger solo viene del stats_engine_thread mismo.
ACCIÓN: identificar el lugar exacto donde un trade se cierra y desde ahí
  acceder a shared_stats para disparar trigger. Ver 8.1.
```

---

## FORMATO DE RESPUESTA ESPERADO

Para cada problema encontrado, responder con:

```
[ARCHIVO:LINEA] SEVERIDAD: descripción del problema
  CAUSA: por qué ocurre
  IMPACTO: qué pasa en producción si no se corrige
  FIX: código exacto a cambiar
```

Severidades:
- `CRITICO`  — puede causar crash, pérdida de datos, o trades incorrectos
- `ALTO`     — degrada funcionalidad significativamente
- `MEDIO`    — incoherencia o ineficiencia sin impacto directo
- `INFO`     — limpieza, documentación, refactor

Al final, entregar:
1. Lista priorizada de todos los problemas encontrados
2. Lista de módulos huérfanos confirmados (código muerto)
3. Lista de conexiones faltantes a implementar (con código)
4. Estimación de impacto en expectancy del bot si se corrigen los CRITICOS

---

## NOTAS IMPORTANTES PARA LA AUDITORÍA

1. **El bot NO ejecuta órdenes reales** — usa paper trading. Los errores no causan
   pérdidas reales pero sí estadísticas incorrectas y decisiones de ajuste erróneas.

2. **La arquitectura multi-thread es crítica** — hay 9 threads activos. Cualquier
   lock o estado compartido mal manejado puede causar deadlock o datos corruptos.

3. **La métrica más importante es quality_score** — si su cálculo está mal,
   todo el motor estadístico y el reentrenamiento de IA están envenenados.

4. **MacroFilter es el único filtro de IA activo** — los modelos 1h y 15m tienen
   precision 20-43% (inutilizables). NO conectarlos al pipeline hasta reentrenar
   con sampler_v2.py + train_ai_v2.py.

5. **El directorio de trabajo** al ejecutar `python main_unified.py` es:
   `C:\Users\camar\Documents\Bots\Antes del Momentum\bot ecuacion\crypto_dynamic_model\`
   Las rutas relativas deben calcularse desde ahí.
