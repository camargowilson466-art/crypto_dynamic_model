# AUDIT PROMPT — crypto_dynamic_model
# Instrucciones para Claude: leer completo antes de tocar una sola línea.

---

## CONTEXTO DEL BOT

Bot de paper trading en Binance Futures Perpetuos (USDT-M).
Directorio raíz: `C:\Users\camar\Documents\Bots\Antes del Momentum\bot ecuacion\crypto_dynamic_model\`

Archivos principales (leer en este orden):
1. `main_unified.py`                                      — entry point, config, setup
2. `crypto_dynamic_model/scanner/live_mode.py`            — todos los threads de live mode
3. `crypto_dynamic_model/trading/risk_engine.py`          — filtros de entrada, evaluate_entry()
4. `crypto_dynamic_model/trading/paper_trader.py`         — lógica de trades, PnL, SL/TP
5. `crypto_dynamic_model/trading/leverage_optimizer.py`   — cálculo de leverage óptimo

---

## TAREA

Auditar el bot completo en busca de **errores reales, bugs silenciosos, incoherencias de estado,
condiciones de carrera, y bloqueos**. Por cada problema encontrado: describir, localizar
(archivo:línea), y aplicar el fix mínimo necesario. No refactorizar, no añadir features.

---

## CATEGORÍAS A REVISAR (en orden de prioridad)

### 1. THREAD SAFETY — condiciones de carrera

Threads activos en live mode:
- `price_updater_thread`    — cada 5s, lee y escribe precios, actualiza PaperTrader [3] y Harvest [8]
- `top20_rescan_thread`     — cada 60s, llama process_signal para [3] y [8]
- `full_rescan_thread`      — cada ~300s, llama _route_reversal_shorts para [3] y [8]
- `ticker_watcher_thread`   — cada 60s, llama process_signal para [3] y [8]
- `jenkins_scanner_thread`  — cada 30s, llama process_signal para [3] y [8]
- `keyboard_listener_thread`— escucha Q/R

Verificar:
- [ ] `harvest_manager._estado` se lee/escribe desde price_updater y potencialmente desde otros threads
      sin lock. ¿Hay race condition entre price_updater (que hace cerrando→cooldown) y los threads
      de señales (que chequean `_cooldown_until` antes de enviar)?
- [ ] `harvest_manager.paper_trader.open` se accede con `_lock` en el sub-loop de 1s pero
      ¿también en los threads de señales? Verificar que process_signal() usa el lock internamente.
- [ ] `paper_trader.open` en [3]: ¿update_all() y process_signal() usan el mismo lock?
      Si price_updater llama update_all() mientras top20_rescan llama process_signal() en paralelo
      → potencial corrupción del dict `open`.
- [ ] `s.ranking` (LiveRankingState): todos los threads leen/escriben con `s.lock`. Verificar que
      ningún thread lee `s.ranking` fuera del lock durante iteración.
- [ ] `reset_event` y `stop_event`: ¿el keyboard thread setea ambos atomicamente? ¿Puede price_updater
      leer un estado parcialmente seteado?

### 2. MÁQUINA DE ESTADOS — Harvest [8]

Estados: libre → activo → cerrando → cooldown → libre

Verificar:
- [ ] ¿Puede el estado saltar de `libre` a `cerrando` directamente? (si se abren posiciones y
      inmediatamente tocan el target en el mismo ciclo de 5s antes de que el estado pase a "activo")
- [ ] ¿Puede `record_cycle()` llamarse dos veces en el mismo ciclo?
      Escenario: el bloque de 5s dispara el trigger → cerrando → record_cycle() (estado=cooldown).
      Luego el sub-loop de 1s despierta, ve estado="cooldown", y el watchdog de 30s no aplica.
      ¿Hay algún path donde el sub-loop también dispare record_cycle()?
- [ ] Cuando `close_all_at_market()` se ejecuta y no hay posiciones (ya cerradas), ¿retorna
      silenciosamente o lanza excepción?
- [ ] `_ts_cerrando` se setea con `harvest_manager._ts_cerrando = time.time()` — atributo dinámico,
      no definido en `__init__`. El watchdog usa `getattr(harvest_manager, "_ts_cerrando", 0.0)`.
      Verificar que el `__init__` de HarvestCycleState no falla si se accede antes de que se setee.

### 3. PATCH DE CONSTANTES — aislamiento [3] vs [8]

El harvest parchea temporalmente constantes de módulo en `trading.risk_engine`:
```python
_re_mod.MAX_OPEN_TRADES  = harvest_manager.max_positions
_re_mod.MIN_JENS_SCORE   = 25
_re_mod.MIN_STREAK       = 1
_re_mod.MIN_VAR24H_SHORT = 5.0
```
con try/finally para restaurar.

Verificar:
- [ ] Si dos threads parchean simultáneamente (ej: top20_rescan y jenkins_scanner corren en paralelo),
      ¿pueden pisarse mutuamente? El finally de uno restaura el valor del otro.
      → Si existe este riesgo, el fix es un threading.Lock() en torno al bloque de patch.
- [ ] ¿El patch de [3] en main_unified.py (`_re.MAX_OPEN_TRADES = cfg["max_trades"]`) es permanente
      y el de harvest es temporal? Confirmar que después de cada finally, [3] tiene sus valores correctos.
- [ ] ¿`profile_params.get("min_jens", MIN_JENS_SCORE)` en risk_engine.py lee la constante en el
      momento de la llamada (patch activo) o la captura antes? Si la lee en el momento, el patch funciona.
      Si no, MIN_JENS_SCORE=25 no tiene efecto para tokens con perfil.

### 4. PNL Y PRECIOS — cálculos de unrealized_pnl()

- [ ] En el sub-loop de 1s, se actualiza `t.current_price = float(_lp)` fuera del `_lock` del
      paper_trader (el lock se toma para leer el dict, pero se suelta antes de actualizar current_price).
      ¿Puede update_all() en el ciclo de 5s leer current_price mientras el sub-loop lo escribe?
- [ ] `unrealized_pnl()` en Trade: verificar que para SHORT el cálculo es
      `(entry_price - current_price) * quantity * leverage` y no al revés.
- [ ] `fee_entrada` se resta en pnl_neto. ¿Se resta también al cerrar? ¿Se doble-resta?
- [ ] En `calcular_pnl_neto()` del harvest standalone (harvest_cycle.py si existe):
      ¿usa precios del exchange o precios cacheados?

### 5. SEÑALES DUPLICADAS — doble apertura

Escenario: top20_rescan y jenkins_scanner detectan el mismo símbolo en el mismo ciclo de 60s.
Ambos llaman `harvest_manager.paper_trader.process_signal(row_BTCUSDT, ...)`.
¿process_signal() verifica si ya hay una posición abierta en ese símbolo antes de abrir otra?

- [ ] Verificar el check de duplicados en process_signal() / evaluate_entry().
- [ ] ¿MAX_OPEN_TRADES evita esto o solo limita el total de posiciones?
- [ ] Si se abre la misma posición dos veces, ¿la segunda falla silenciosamente o crea un trade
      duplicado que corrompe el PnL?

### 6. PERSISTENCIA — archivos JSON

- [ ] `data/harvest_open_trades.json` se escribe en `_save_open_trades()` y se lee en `_load_open_trades()`.
      ¿Se escribe con lock? Si price_updater y top20_rescan llaman a operaciones que disparan _save
      en paralelo, puede corromperse el JSON (write parcial).
- [ ] Si el bot se reinicia (R key → sys.exit(0)) mientras hay posiciones harvest abiertas,
      ¿el JSON persiste y se recarga correctamente en el siguiente arranque?
- [ ] ¿El JSON de [3] y el de harvest usan la misma ruta? (deben ser diferentes)

### 7. LEVERAGE — aplicación real

- [ ] ¿El leverage calculado por `calculate_optimal_leverage()` se aplica realmente al PnL del
      paper trader, o solo se guarda en el dict de resultado y nunca se usa?
- [ ] Si `opt_leverage` es 1 para todos los trades de harvest (porque los parabólicos son EXTREME/HIGH),
      ¿tiene algún efecto en el PnL o es cosmético?

### 8. CIRCUIT BREAKERS — ¿afectan a harvest?

En risk_engine.py hay circuit breakers:
- `DAILY_LOSS_LIMIT_PCT = 5.0`
- `CONSECUTIVE_LOSS_LIMIT = 3`
- `DRAWDOWN_PAUSE_PCT = 8.0`

- [ ] ¿Los circuit breakers de [3] bloquean también las señales de harvest?
      Si RiskEngine es una instancia compartida, los contadores de pérdidas de [3]
      podrían activar el circuit breaker y bloquear harvest aunque harvest vaya bien.
- [ ] ¿HarvestCycleState tiene su propio RiskEngine separado o comparte el de [3]?
      (En el código, `self._risk = RiskEngine(capital=capital)` en __init__ — verificar que
      es una instancia nueva, no la misma que usa paper_trader de [3])

### 9. KEYBOARD LISTENER — R key y cleanup

- [ ] Al presionar R: `reset_event.set()` + `stop_event.set()`. Los threads detectan `stop_event`
      y terminan. ¿Hay algún thread que no chequee `stop_event` y quede colgado impidiendo sys.exit()?
- [ ] `jenkins_scanner_thread` usa un daemon thread interno con `_t.join(timeout=28)`. Si R se
      presiona mientras ese join está activo, ¿el thread externo ve stop_event antes o después del join?
- [ ] ¿`harvest_state.stop()` es un no-op? Si hay posiciones abiertas al salir con R, ¿se cierran
      o quedan en el JSON?

### 10. DISPLAY — panel harvest

- [ ] `build_harvest_panel(harvest_manager)` en live_mode.py: ¿accede a `harvest_manager._historial`
      sin lock? Si record_cycle() escribe en `_historial` mientras el display lo lee, puede crashear.
- [ ] `get_status()` en HarvestCycleState: ¿usa el `_lock` internamente para leer todos los campos?

---

## PROCESO DE EJECUCIÓN

1. Leer los 5 archivos principales completos.
2. Para cada categoría, buscar los patrones descritos con Grep/Read.
3. Clasificar cada hallazgo como:
   - **CRÍTICO**: puede causar crash, corrupción de datos, o PnL incorrecto
   - **MODERADO**: puede causar comportamiento inesperado pero no crash
   - **MENOR**: cosmético o muy improbable
4. Aplicar fix solo para CRÍTICO y MODERADO.
5. Para cada fix: mostrar old_string → new_string con archivo y número de línea.
6. No cambiar lógica de negocio — solo corregir bugs.
7. Al terminar, listar los problemas encontrados agrupados por severidad.

---

## RESTRICCIONES

- NO refactorizar código que funciona.
- NO añadir features nuevas.
- NO cambiar nombres de variables o funciones.
- NO modificar la lógica de señales, filtros, o cálculos de PnL existentes.
- Si un fix requiere cambiar más de 20 líneas, preguntar antes de proceder.
- Si hay duda sobre si algo es bug o intención, preguntar.
