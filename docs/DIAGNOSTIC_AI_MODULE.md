# DIAGNOSTIC PROMPT — Estado del módulo de IA (CandlePatternAI)
## Archivos clave: training/ai_entry.py, training/sampler.py, trading/macro_filter.py, trading/risk_engine.py

---

## ARQUITECTURA DEL MÓDULO

```
PIPELINE DE ENTRENAMIENTO
  sampler.py
    → Descarga ~315 tokens × 3 timeframes × 4 estratos
    → Guarda parquet en training/data/samples/
    → Guarda metadata.json

  train_ai.py  (lee sampler output)
    → Entrena CandlePatternAI (3 modelos LightGBM: 1d, 1h, 15m)
    → Guarda training/data/models/candle_ai.pkl

PIPELINE DE INFERENCIA (en vivo)
  risk_engine.evaluate_entry()  [check #15]
    → _get_macro_filter()
      → macro_filter.load()   ← carga SOLO el modelo 1d de candle_ai.pkl
        → mf.check(df_1d, direction)
          → MACRO_BLOCK si macro opone al bot con conf >= 62%
          → MACRO_PASS/CONFIRM si no
```

---

## PREGUNTA CENTRAL

**¿El módulo de IA está operativo, entrenado, y bien integrado en el pipeline de trading?**

Hay cuatro capas a auditar:
1. ¿Existe el dataset? (`training/data/samples/`)
2. ¿Existe el modelo entrenado? (`training/data/models/candle_ai.pkl`)
3. ¿La integración en `risk_engine` carga y usa el modelo correctamente?
4. ¿Se usa la IA completa (3 timeframes) o solo una parte de ella?

---

## CAPA 1 — Dataset del sampler

### Preguntas:
1. ¿Existe `training/data/samples/metadata.json`?
   Si existe: mostrar `n_tokens_ok`, `total_velas`, `correlacion_final`, `fecha`.
   Si no existe: el sampler nunca se corrió — IA no puede entrenarse.

2. ¿Cuántos archivos `.parquet` hay en `training/data/samples/`?
   Contar archivos por timeframe (1d, 1h, 15m).
   Resultado esperado: ~315 tokens × 3 timeframes × 4 estratos = ~3,780 archivos.

3. ¿El `.gitignore` excluye el directorio `data/`?
   Si es así, los archivos de entrenamiento no se versionan — ¿es intencional o un problema?

---

## CAPA 2 — Modelo entrenado

### Preguntas:
4. ¿Existe `training/data/models/candle_ai.pkl`?
   Si existe: cargar con pickle y mostrar:
   - Qué timeframes tiene: `data["models"].keys()`
   - Métricas de cada modelo: precision_long, precision_short, f1_macro, n_train
   - Si precision >= 60% en los 3 modelos → modelo usable
   - Si precision < 55% → modelo no confiable — ¿debe entrenarse con más datos?

5. Si `candle_ai.pkl` NO existe:
   - El MacroFilter en risk_engine es un no-op (fail-safe pass)
   - TODA la IA está desactivada silenciosamente
   - El bot no sabe que no tiene IA

---

## CAPA 3 — Integración en risk_engine

### Trace completo del check #15:

```python
# risk_engine.py:394-406
if df is not None and len(df) >= 20:
    mf = _get_macro_filter()
    approved_macro, macro_reason = mf.check(df_1d=df, bot_direction=direction)
    if not approved_macro:
        return self._reject(macro_reason)
```

### Preguntas:
6. ¿Cuándo `df` es `None` en la llamada a `evaluate_entry`?
   Buscar TODAS las llamadas a `paper_trader.process_signal(row, jens, df=...)` en el codebase.
   Listar qué paths pasan `df=None` vs `df=df_1d` real.
   Resultado esperado:
     - LONGs de top20_rescan → df=df_1d (real)
     - SHORTs de _route_reversal_shorts → df=None (MacroFilter BYPASSED)
     - Jenkins direct → df=None (MacroFilter BYPASSED)
     - Ticker watcher → df=df_1d (real, si se implementó correctamente)
     - P&D bridge (_execute_pd_signal) → df=None (MacroFilter BYPASSED)

7. ¿`_get_macro_filter()` tiene algún problema de threading?
   Se llama desde múltiples threads (top20, full, jenkins, ticker).
   `_MACRO_FILTER` es una variable global — ¿hay race condition en la inicialización?
   Ver si hay un lock protegiendo `_MACRO_FILTER = load_macro_filter()`.

---

## CAPA 4 — ¿Se usa la IA completa?

### Brecha confirmada:

`CandlePatternAI` tiene 3 modelos (1d, 1h, 15m) con pesos:
  - 15m: 50% (señal exacta de entrada)
  - 1h:  30% (confirmación)
  - 1d:  20% (contexto macro)

`MacroFilter` usa SOLO el modelo 1d (20% del poder total).

`CandlePatternAI.should_enter(df_1d, df_1h, df_15m, direction)` existe pero **NUNCA se llama** desde ningún archivo del pipeline de trading.

### Preguntas:
8. ¿Hay algún lugar en `risk_engine.py`, `paper_trader.py`, `live_mode.py`, o `main_unified.py`
   que importe o llame `CandlePatternAI.should_enter()`?
   Buscar: `CandlePatternAI`, `should_enter`, `ai_entry`, `candle_ai`.

9. ¿El bot tiene acceso a `df_1h` y `df_15m` en el punto donde se podría llamar?
   - `process_signal` recibe solo `df` (que es `df_1d`)
   - ¿Existe algún mecanismo para obtener `df_1h` y `df_15m` en tiempo de entrada?

10. ¿La brecha es intencional (MacroFilter como primera etapa conservadora)
    o es un desarrollo incompleto (la idea era usar los 3 modelos pero solo se conectó 1)?

---

## RESUMEN DE LO QUE DEBERÍA VERIFICARSE EN DISCO

```
training/data/samples/metadata.json        ← ¿existe?
training/data/samples/*.parquet            ← ¿cuántos?
training/data/models/candle_ai.pkl         ← ¿existe? ¿métricas?
```

Si `candle_ai.pkl` no existe → todo el módulo de IA es código muerto en producción.
Si `candle_ai.pkl` existe → solo el 20% del modelo está activo (modelo 1d).

---

## FORMATO DE RESPUESTA ESPERADO

```
ESTADO GENERAL DEL MÓDULO DE IA
  Dataset:    [EXISTE / NO EXISTE / PARCIAL]  — N tokens, N velas, fecha
  Modelo:     [ENTRENADO / NO ENTRENADO]       — timeframes disponibles
  Integración:[ACTIVA / INACTIVA / PARCIAL]   — qué paths lo usan

CAPA 1 — Dataset
  metadata.json:  [SI/NO]
  Archivos parquet: [N]
  Tokens OK: [N]  Total velas: [N]  Correlacion: [X.XXX]  Fecha: [...]

CAPA 2 — Modelo
  candle_ai.pkl: [SI/NO]
  Si SI:
    Timeframes: [1d/1h/15m]
    1d  → precision_long: X%  precision_short: X%  f1_macro: X%
    1h  → ...
    15m → ...
    Veredicto: [USABLE / REVISAR / NO CONFIABLE]

CAPA 3 — Integración en risk_engine
  Paths que pasan df real (MacroFilter ACTIVO):
    [lista]
  Paths que pasan df=None (MacroFilter BYPASSED):
    [lista]
  Race condition en _MACRO_FILTER global:  [SI/NO]

CAPA 4 — IA completa vs parcial
  CandlePatternAI.should_enter() llamado en producción:  [SI/NO]
  Modelos activos en producción: [1d solamente / 1d+1h+15m]
  df_1h y df_15m disponibles en evaluate_entry: [SI/NO]

DIAGNÓSTICO FINAL
  [Párrafo: qué funciona, qué es código muerto, qué falta para activar la IA completa]

FIX SUGERIDO (si aplica)
  [Cómo conectar CandlePatternAI completo al pipeline]
```
