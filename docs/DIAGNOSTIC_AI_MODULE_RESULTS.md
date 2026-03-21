# AUDIT RESULTS — Estado del módulo de IA (CandlePatternAI)
## Archivos auditados: ai_entry.py, sampler.py, macro_filter.py, risk_engine.py, live_mode.py

---

## ESTADO GENERAL DEL MÓDULO DE IA

```
Dataset:     EXISTE       — 302 tokens, 1,661,469 velas, 2026-03-20
Modelo:      ENTRENADO    — 3 timeframes (1d, 1h, 15m) en candle_ai.pkl
Integración: PARCIAL      — solo modelo 1d activo via MacroFilter
```

---

## CAPA 1 — Dataset del sampler

```
metadata.json:    SI
Archivos parquet: 2,834  (esperados ~3,780 — 302 tokens × 3 TF × 4 estratos)
  15m: 1,204
  1h:  1,180
  1d:    450  ← menos estratos conservados por menor historial disponible

Tokens OK:           302
Total velas:   1,661,469
Correlacion:       0.093  (excelente — los tokens son independientes entre sí)
Fecha:         2026-03-20
```

**Veredicto dataset:** Correcto. El sampler se ejecutó completamente hace 1 día.
El déficit de archivos 1d (450 vs ~1,208 esperados) es normal — tokens recientes
no tienen suficiente historial diario para cubrir los 4 estratos.

---

## CAPA 2 — Modelo entrenado

```
candle_ai.pkl: SI  (15.1 MB)
Timeframes:    [1d, 1h, 15m]

  1d  → precision_long: 55.9%   precision_short: 68.8%   f1_macro: 52.0%   n_train:  79,893
  1h  → precision_long: 37.2%   precision_short: 42.8%   f1_macro: 46.8%   n_train: 492,312
  15m → precision_long: 20.6%   precision_short: 25.0%   f1_macro: 46.2%   n_train: 525,357

Umbral usable: precision >= 60%

  1d  → SHORT: USABLE (68.8% > 60%)   LONG: BORDERLINE (55.9% < 60%)
  1h  → AMBOS: NO CONFIABLE — peor que aleatorio para LONG/SHORT
  15m → AMBOS: NO CONFIABLE — precision LONG 20.6% es inutilizable
```

**Veredicto modelo:**
- El modelo 1d es parcialmente usable (SHORT side sólido, LONG borderline).
- Los modelos 1h y 15m son noise — sus precisiones están MUY por debajo del umbral.
  Con 1M+ muestras y 26 features estos resultados indican que las features actuales
  no tienen poder predictivo suficiente en timeframes cortos, o que el `horizon=4 velas`
  genera labels ruidosas en 1h/15m (4 velas de 15m = 1 hora — demasiado corto).

**Por qué solo está conectado el modelo 1d:**
  Esto NO es un olvido — es la decisión correcta. Los modelos 1h y 15m no son
  usables y conectarlos dañaría la performance del bot.

---

## CAPA 3 — Integración en risk_engine

### Paths que pasan `df` real (MacroFilter ACTIVO):

| Path | Archivo:línea | Tipo de señal |
|------|---------------|---------------|
| top20_rescan_thread → as_completed loop | live_mode.py:1110 | LONGs |
| ticker_watcher_thread → pump externo    | live_mode.py:1361 | LONGs externos |

### Paths que pasan `df=None` (MacroFilter BYPASSED):

| Path | Archivo:línea | Tipo de señal | Motivo bypass |
|------|---------------|---------------|---------------|
| _route_reversal_shorts | live_mode.py:212 | SHORTs de reversión | Sin df_1d disponible |
| jenkins_scanner_thread | live_mode.py:1577 | Jenkins DIRECT LONG | Sin df_1d disponible |
| _execute_pd_signal (Bot 2 bridge) | main_unified.py:244 | SHORTs P&D | Sin df_1d en AnalysisResult |

**Nota sobre SHORTs:** Los SHORTs saltarse MacroFilter es aceptable —
el modelo 1d SHORT precision (68.8%) bloquearía SHORTs en contexto alcista,
pero los SHORTs de reversión ya tienen su propio filtro `var_24h >= 5%`.
Lo que sí falta es pasar df_1d en Jenkins direct.

### Race condition en `_MACRO_FILTER` global:

**SÍ existe, pero es benigna en CPython.**

```python
# risk_engine.py
_MACRO_FILTER = None

def _get_macro_filter():
    global _MACRO_FILTER
    if _MACRO_FILTER is None:           # ← sin lock
        _MACRO_FILTER = load_macro_filter()
    return _MACRO_FILTER
```

Sin lock, dos threads pueden entrar simultáneamente cuando `_MACRO_FILTER is None`.
En CPython el GIL hace que la asignación sea atómica — resultado: se llama
`load_macro_filter()` dos veces, ambas cargan el mismo .pkl, una sobreescribe
a la otra con un objeto idéntico. No hay corrupción de estado ni crash.
Riesgo real: bajo. Fix recomendado: un `threading.Lock()` al inicio del módulo.

---

## CAPA 4 — IA completa vs parcial

```
CandlePatternAI.should_enter() llamado en producción:  NO
Modelos activos en producción:                         1d solamente
df_1h y df_15m disponibles en evaluate_entry:          NO
```

`CandlePatternAI.should_enter()` espera `(df_1d, df_1h, df_15m, direction)`.
`process_signal(row, jens, df=df_1d)` solo pasa `df_1d`.

Para activar los modelos 1h y 15m habría que:
1. Obtener `df_1h` y `df_15m` por símbolo en tiempo de entrada
2. Pasarlos como argumentos adicionales a `process_signal` → `evaluate_entry`
3. Llamar `CandlePatternAI.should_enter()` en lugar de `MacroFilter.check()`

Sin embargo, dado que los modelos 1h y 15m tienen precision < 43%, este cambio
**empeoraría la performance del bot**. No se recomienda activar esos modelos
con el dataset/features actuales.

---

## DIAGNÓSTICO FINAL

El módulo de IA existe, está entrenado y parcialmente integrado. La decisión
de conectar solo el modelo 1d (vía MacroFilter) fue correcta: los modelos 1h y
15m son inutilizables con las features actuales.

El modelo 1d funciona como filtro de contexto macro: bloquea LONGs en mercado
bajista (SHORT precision 68.8%) y LONGs en contexto alcista. Actualmente solo
cubre 2 de los 5 paths de entrada al bot (top20_rescan y ticker_watcher).

**Qué funciona:** MacroFilter + modelo 1d activo para señales LONG con df_1d disponible.

**Qué es código muerto:** `CandlePatternAI.should_enter()` completo — los modelos
1h y 15m existen en el .pkl pero nunca se cargan ni usan.

**Qué falta para mejorar la IA:**
  - Reentrenar 1h y 15m con mejor ingeniería de features
  - Aumentar `horizon` para 15m (4 → 8-12 velas = 2-3 horas)
  - Agregar features de orderbook, funding rate, OI
  - Conectar df_1d a Jenkins direct (línea 1577 → pasar df al construir scanner_row)

---

## BRECHA CONFIRMADA: MODELOS 1H y 15M — INUTILIZABLES

```
ESTADO
  Modelo 1d  → ACTIVO en producción (vía MacroFilter)    — SHORT precision 68.8%
  Modelo 1h  → ENTRENADO pero inutilizable               — precision 37-43%
  Modelo 15m → ENTRENADO pero inutilizable               — precision 21-25%

CAUSA PROBABLE
  Horizon de 4 velas en 1h = 4 horas de outlook — demasiado ruido en crypto
  Horizon de 4 velas en 15m = 1 hora de outlook — dominated by noise

FIX SUGERIDO PARA REENTRENAMIENTO
  15m: horizon=12 (3h), threshold=0.015
  1h:  horizon=6  (6h), threshold=0.020
  + Agregar features: RSI, MACD cross, funding_rate, open_interest_change
  + Reducir NEUTRAL class weight (actualmente ~50% de labels son NEUTRAL)
```
