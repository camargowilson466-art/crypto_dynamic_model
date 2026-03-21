# DIAGNOSTIC PROMPT — ¿El bot ejecuta trades cuando detecta reversiones?
## Archivos clave: main_unified.py, live_mode.py, paper_trader.py, crypto_pd_detector/main.py

---

## PREGUNTA CENTRAL

El bot tiene DOS pipelines de detección de reversiones. La pregunta es:

**¿Cada pipeline termina abriendo una posición SHORT real (vía paper_trader),
o solo detecta la reversión y la muestra en pantalla sin actuar?**

---

## ARQUITECTURA A ENTENDER ANTES DE ANALIZAR

El proyecto tiene dos bots corriendo en paralelo desde `main_unified.py`:

```
main_unified.py
│
├── Bot 1 — Momentum Scanner (thread principal, síncrono)
│     scanner/live_mode.py
│     scanner/momentum_scanner.py
│     trading/paper_trader.py      ← única instancia del paper trader
│     trading/risk_engine.py
│
└── Bot 2 — P&D Detector (thread daemon, asyncio)
      crypto_pd_detector/main.py
      crypto_pd_detector/analysis/pattern_scorer.py
      crypto_pd_detector/scanner/live_mode.py
      (NO tiene referencia al paper_trader de Bot 1)
```

Existe un puente thread-safe llamado `SharedPDState` definido en `main_unified.py`.
Bot 2 escribe resultados en él vía `shared.write_result(result)`.
Bot 1 los lee para mostrarlos en el panel P&D del display.

La pregunta es: **¿ese puente se usa también para abrir trades?**

---

## PIPELINE A — Reversiones del Bot 1 (momentum_scanner)

### Trace completo a seguir:

1. **Detección**: `momentum_scanner.py`
   - `_check_reversal_candidate(r)` — evalúa 5 condiciones de confluencia
   - `_calculate_reversal_score(r)` — score 0-100 de magnitud
   - `reversal_extra` — lista de tokens con var24h > 12% y MomDir bajista
   - Pregunta: ¿qué condiciones exactas deben cumplirse para que un token
     se considere candidato ALTA PROBABILIDAD vs solo WATCHLIST vs MONITORING?

2. **Almacenamiento**: `live_mode.py` — `full_rescan_thread`
   - `s.reversal_extra` se actualiza dentro de `full_rescan_thread`
   - Pregunta: ¿con qué frecuencia? ¿solo en full_rescan (cada 300s) o también
     en top20_rescan (cada 60s)?

3. **Enrutamiento al paper trader**: `live_mode.py` — `_route_reversal_shorts`
   - Lee `s.reversal_extra` + `s.ranking`
   - Aplica filtros: MomDir, var_24h > 0, is_high/is_watch/n_cond, rev_sc >= REV_SCORE_MIN (35)
   - Si pasa: llama `paper_trader.process_signal(short_row, jens, df=None)`
   - Pregunta: ¿desde qué threads se llama `_route_reversal_shorts`?
     Buscar TODAS las llamadas a esta función en el codebase.

4. **Aprobación**: `trading/risk_engine.py` — `evaluate_entry`
   - Valida dirección, streak, MomDir, var24h, BS ratio, funding, jens, volumen, RR
   - Pregunta: con `short_row.setdefault("streak", MIN_STREAK)` y
     `short_row.setdefault("jens_score", MIN_JENS_SCORE)`, ¿qué filtros
     realmente quedan activos para bloquear la entrada?
     ¿Es posible que todos pasen y se abra un trade?

5. **Apertura del trade**: `trading/paper_trader.py` — `process_signal`
   - Si `evaluate_entry` aprueba: crea `Trade` y lo guarda en `self.open`
   - Pregunta: ¿hay alguna condición que haga que `process_signal` rechace el trade
     incluso después de que `evaluate_entry` lo aprueba?

### Resultado esperado para Pipeline A:
Confirmar o desmentir: "Pipeline A abre posiciones SHORT reales cuando un token
cumple las condiciones de reversión de Bot 1."

---

## PIPELINE B — Reversiones del Bot 2 (P&D Detector)

### Trace completo a seguir:

1. **Detección**: `crypto_pd_detector/main.py` — `_analyze_inner` o `_analyze`
   - `PatternScorer.score()` → `AnalysisResult`
   - `result.recommended_action in ("SHORT_NOW", "PREPARE_SHORT")`
   - Pregunta: ¿qué condiciones generan `SHORT_NOW` vs `PREPARE_SHORT`?
     Ver `pattern_scorer.py` y `phase_detector.py`.

2. **Escritura en el puente**: `main_unified.py` — `SharedPDState.write_result`
   ```python
   def write_result(self, result):
       with self._lock:
           self._results[result.symbol] = result
           action = getattr(result, "recommended_action", "")
           if action in ("SHORT_NOW", "PREPARE_SHORT"):
               # Solo agrega a self._log
               self._log.append(msg)
   ```
   - Pregunta CRÍTICA: ¿`write_result` llama `paper_trader.process_signal` en algún momento?
   - Pregunta: ¿`SharedPDState` tiene alguna referencia al objeto `paper_trader`?
   - Buscar en TODO el archivo `main_unified.py` si existe algún mecanismo que
     lea `shared._results` o `shared._log` y llame `paper_trader.process_signal`.

3. **Conexión Bot2 → paper_trader**:
   - El thread de Bot 2 (`_run_bot2_thread`) tiene acceso a `shared` pero
     ¿tiene acceso a `paper_trader`?
   - Buscar la firma de `_run_bot2_thread` y sus argumentos.
   - Buscar si `paper_trader` se pasa como argumento o es accesible desde Bot 2.

4. **Display vs ejecución**:
   - `build_pd_panel` en `main_unified.py` lee `shared.get_results()` para mostrar
     el panel P&D en el display Rich.
   - Pregunta: ¿es `build_pd_panel` el ÚNICO consumidor de los resultados del Bot 2,
     o existe también un consumidor que ejecute trades?

### Resultado esperado para Pipeline B:
Confirmar o desmentir: "Pipeline B (Bot 2 / P&D Detector) NUNCA abre posiciones SHORT.
Los resultados de `SHORT_NOW` y `PREPARE_SHORT` son display-only. El puente
`SharedPDState` no tiene referencia a `paper_trader` y `write_result` no llama
`process_signal`."

---

## BRECHA POTENCIAL A DETECTAR

Si Pipeline B nunca ejecuta trades, existe una brecha arquitectural:

```
Bot 2 detecta:  DUMP_PHASE + SHORT_NOW  (confianza 0.85, señales sólidas)
Bot 1 actúa:    nada — paper_trader nunca se entera
```

Mientras que Pipeline A, que SÍ ejecuta trades, solo detecta reversiones cada
300 segundos con señales de menor calidad (sin las métricas avanzadas del Bot 2).

Verificar si esta brecha existe y si es intencional o un bug de integración.

---

## ARCHIVOS A LEER (en orden)

1. `main_unified.py`
   - `SharedPDState` completo (métodos `write_result`, `get_results`, `get_log`)
   - `_run_bot2_thread` (argumentos, qué tiene acceso)
   - Búsqueda de TODAS las llamadas a `paper_trader.process_signal`
   - Búsqueda de si `paper_trader` se pasa a Bot 2 de alguna forma

2. `crypto_dynamic_model/scanner/live_mode.py`
   - `_route_reversal_shorts` — firma, filtros, llamada a `process_signal`
   - Todas las llamadas a `_route_reversal_shorts` en el archivo
   - `full_rescan_thread` — ¿dónde llama `_route_reversal_shorts`?
   - `top20_rescan_thread` — ¿llama `_route_reversal_shorts`? ¿Por qué no?

3. `crypto_dynamic_model/trading/paper_trader.py`
   - `process_signal` — condiciones de rechazo previas a `evaluate_entry`
   - `update_all` — ¿actualiza posiciones pero no abre nuevas?

4. `crypto_pd_detector/main.py`
   - `_analyze_inner` o equivalente — ¿cómo se genera `recommended_action`?
   - ¿Tiene referencia a `paper_trader` en algún punto?

5. `crypto_pd_detector/analysis/pattern_scorer.py`
   - Condiciones exactas que producen `SHORT_NOW` vs `PREPARE_SHORT`

---

## PREGUNTAS ESPECÍFICAS A RESPONDER

**Sobre Pipeline A (Bot 1):**
1. ¿Desde qué thread(s) se llama `_route_reversal_shorts`? Lista todas las llamadas.
2. ¿Cuántas veces por hora puede ejecutarse `_route_reversal_shorts` dado el intervalo del thread?
3. Con `short_row.setdefault("streak", MIN_STREAK)` y `short_row.setdefault("jens_score", MIN_JENS_SCORE)`:
   ¿qué filtros de `evaluate_entry` aún pueden bloquear la entrada?
   Lista cada check del 1 al 15 de `evaluate_entry` y di si está activo o bypassed.
4. ¿Se ha abierto algún SHORT en el historial de `open_trades.json`? ¿O está vacío?

**Sobre Pipeline B (Bot 2):**
5. ¿`SharedPDState.write_result` llama `paper_trader.process_signal` en algún lugar?
   Pegar el código exacto del método completo.
6. ¿El thread de Bot 2 tiene acceso al objeto `paper_trader`?
   Pegar la firma de `_run_bot2_thread` y los argumentos que recibe.
7. ¿Existe ALGÚN código en `main_unified.py` que lea `shared._results` o `shared._log`
   y llame `paper_trader.process_signal`? Buscar exhaustivamente.
8. ¿Es `build_pd_panel` el único consumidor de los resultados del Bot 2?

**Sobre la brecha:**
9. ¿Existe la brecha? (Bot 2 detecta reversión → no ejecuta trade)
10. Si existe: ¿hay un mecanismo planeado pero no implementado, o directamente no está diseñado?
    Buscar comentarios con TODO, FIXME, PENDING, o similar en `main_unified.py` y
    `crypto_pd_detector/main.py`.

---

## FORMATO DE RESPUESTA ESPERADO

Para cada pipeline, responder con este formato:

```
PIPELINE [A/B]
Estado: [EJECUTA TRADES / SOLO DISPLAY / PARCIALMENTE IMPLEMENTADO]

Flujo confirmado:
  detección → almacenamiento → filtros → apertura de trade
  [señalar exactamente en qué paso se corta si no llega al final]

Llamadas a process_signal:
  [Archivo:línea — contexto]

Filtros activos que pueden bloquear entrada:
  [lista de checks de evaluate_entry con estado ACTIVO / BYPASSED / N/A]

Diagnóstico final:
  [1-2 párrafos explicando si el bot está o no tomando posiciones
   cuando detecta una reversión]
```

Finalizar con:
```
BRECHA ARQUITECTURAL: [CONFIRMADA / NO EXISTE / PARCIAL]
Descripción: [qué detecta cada bot y qué ejecuta realmente]
Fix sugerido: [cómo conectar Bot 2 → paper_trader si la brecha existe]
```
