# DESIGN PROMPT — Motor Estadístico del Bot (Stats Engine)
## Objetivo: módulo que lee paper_trades.csv y toma decisiones de ajuste automático

---

## CONTEXTO DEL PROYECTO

El bot tiene 5 fuentes de señal conectadas al mismo `paper_trader`:

| Fuente | Signal type en CSV | Dirección |
|--------|--------------------|-----------|
| top20_rescan_thread | LONG_PUMP, CONTINUATION, EXHAUSTED, etc. | LONG |
| _route_reversal_shorts | SHORT_REVERSAL, REVERSAL | SHORT |
| jenkins_scanner_thread | JENKINS_DIRECT | LONG |
| ticker_watcher_thread | TICKER_PUMP (externo al ranking) | LONG |
| Bot 2 P&D Detector | PD_SHORT_NOW, PD_PREPARE_SHORT | SHORT |

### Datos disponibles en `paper_trades.csv` (columnas reales):
```
timestamp_utc, event, symbol, direction, signal_type,
entry_price, exit_price, sl, tp1, tp2, tp3,
position_size, qty, pnl_usdt, pnl_pct, fees_usdt,
rr_ratio, atr_entry, jens_score, entry_signal, entry_score,
streak, hold_hours, capital_after, exit_reason,
tp1_hit, tp2_hit, vol_regime, category,
market_phase, daily_loss_pct, drawdown_pct, consecutive_losses
```

### ⚠ FIX PREVIO REQUERIDO — Añadir columnas al logger

`max_price_seen` y `min_price_seen` existen en el objeto `Trade` y se actualizan
en `update_all()` durante toda la vida del trade, pero **no están en `COLUMNS`
de `trade_logger.py`** — se pierden al cerrar. Sin ellos no es posible calcular
MAE ni MFE.

**Fix en `trading/trade_logger.py`** antes de correr el stats engine:

```python
# Agregar a COLUMNS (después de "consecutive_losses"):
"max_price_seen", "min_price_seen", "signal_price",

# Agregar a _write_row():
"max_price_seen" : t.max_price_seen,
"min_price_seen" : t.min_price_seen,
"signal_price"   : getattr(t, "signal_price", t.entry_price),
```

**Fix en `trading/paper_trader.py`** — agregar `signal_price` al dataclass `Trade`:
```python
signal_price : float = 0.0   # precio del scanner en el momento de la señal
```
Y al crear el trade:
```python
signal_price = scanner_row.get("price", eval_r["entry"]),
```

Este fix es el prerequisito para el análisis completo de entrada/salida.
Sin él, el stats engine puede correr pero omitirá las secciones MAE/MFE
y calidad de entrada (detectará automáticamente si las columnas existen).

### Parámetros actuales del bot (en `risk_engine.py`):
```python
MIN_STREAK              = 2
MIN_JENS_SCORE          = 40
MIN_VOLUME_24H          = 2_000_000
MAX_VAR24H_LONG         = 12.0
MIN_VAR24H_SHORT        = 8.0
MIN_VAR24H_SHORT_REVERSAL = 5.0
TP1_ATR_MULT            = 2.5
TP2_ATR_MULT            = 4.5
TP3_ATR_MULT            = 8.0
TP1_CLOSE_PCT           = 0.40
TP2_CLOSE_PCT           = 0.35
TP3_CLOSE_PCT           = 0.25
TRAILING_ATR_MULT       = 1.5
MAX_HOLD_HOURS_LONG     = 8
MAX_HOLD_HOURS_SHORT    = 4
DAILY_LOSS_LIMIT_PCT    = 5.0
JENKINS_DIRECT_SL_MULT  = 2.5
JENKINS_DIRECT_TP1_MULT = 4.0
```

---

## QUÉ DEBE HACER EL MÓDULO

El módulo se llama `stats_engine.py`. Lee `paper_trades.csv` y produce:

1. **Reporte completo** de estadísticas reales
2. **Diagnóstico de problemas** detectados automáticamente
3. **Recomendaciones específicas** de ajuste de parámetros con valores concretos
4. **Score de salud** del bot (0-100) que resume en un número si el bot está en buen camino

No modifica ningún parámetro automáticamente — solo reporta y recomienda.
El operador decide qué aplicar.

---

## ESTRUCTURA DEL MÓDULO

### Bloque 1 — Carga y limpieza del CSV

```python
def load_trades(csv_path: str = "paper_trades.csv") -> pd.DataFrame:
    """
    Lee el CSV de trades cerrados (event == "CLOSE").
    Limpia tipos, descarta trades incompletos.
    Agrega columnas derivadas:
      - won:        bool  (pnl_usdt > 0)
      - net_pnl:    float (pnl_usdt - fees_usdt)
      - hour:       int   (hora UTC del cierre)
      - date:       date  (fecha UTC del cierre)
      - rr_actual:  float (pnl_usdt / risk_usdt si disponible)
    """
```

### Bloque 2 — Estadísticas globales

Calcular para TODOS los trades cerrados:

```
ESTADÍSTICAS GLOBALES
─────────────────────
Total trades          N
  LONG                N  (%)
  SHORT               N  (%)

Win rate              X.X%
Avg win (USDT)        +X.XX
Avg loss (USDT)       -X.XX
Win/Loss ratio        X.Xx  (avg_win / avg_loss)

Expectancy (USDT)     = win_rate * avg_win - loss_rate * avg_loss
Expectancy (%)        = per trade en % del capital
Profit factor         = suma_ganancias / suma_pérdidas

Total PnL (USDT)      +/-X.XX
Total fees            -X.XX
Net PnL               +/-X.XX
Max drawdown          -X.X%
Sharpe simplificado   = media_pnl / std_pnl * sqrt(N)

Avg hold hours        X.Xh
TP1 hit rate          X.X%
TP2 hit rate          X.X%
Trailing stop activado X.X%

Exit reason breakdown:
  TP1             X  (X%)
  TP2             X  (X%)
  TP3             X  (X%)
  TRAILING_STOP   X  (X%)
  STOP_LOSS       X  (X%)
  TIME_LIMIT      X  (X%)
  MANUAL          X  (X%)
```

### Bloque 2B — Calidad de entrada y salida (el más importante)

> **Premisa:** la teoría decide cuándo entrar. La ejecución decide cuánto ganas.
> Un sistema con win rate 40% y buena ejecución supera a uno con win rate 70%
> y mala ejecución. Este bloque mide exactamente dónde se escapa el dinero.

---

#### 2B.1 — Slippage de entrada

`signal_price` = precio cuando el scanner detectó la señal
`entry_price`  = precio al que se abrió el trade

```
SLIPPAGE DE ENTRADA
────────────────────
                     LONG          SHORT
avg slippage %       +X.XX%        -X.XX%    (positivo = entró peor)
avg slippage USDT    -X.XX         -X.XX     (siempre costo)
median slippage %    +X.XX%        -X.XX%
max slippage %       +X.XX%        -X.XX%    (peor caso)
trades con slip > 0.5%   N (X%)              (alerta: precio muy stale)
trades con slip > 1.0%   N (X%)              (crítico)

Por fuente de señal:
  top20_rescan     avg slip: X.XX%   ← tiene _live_prices patch
  route_reversal   avg slip: X.XX%   ← tiene fetch_ticker fix (S2+S3)
  jenkins_direct   avg slip: X.XX%
  ticker_watcher   avg slip: X.XX%
  pd_bridge        avg slip: X.XX%
```

**Diagnóstico automático:**
- Si `avg_slippage > 0.3%` para cualquier fuente → "precio stale — revisar timing"
- Si `slippage(reversal) > slippage(long)` → fetch_ticker no está funcionando correctamente

**Cálculo:** `slippage_pct = (entry_price - signal_price) / signal_price * 100`
  - Para LONG: positivo = entró más caro (malo)
  - Para SHORT: negativo = entró más caro (malo)

*Requiere columna `signal_price` en el CSV.*

---

#### 2B.2 — MAE (Maximum Adverse Excursion)

Cuánto fue el precio EN TU CONTRA antes de resolverse el trade.
Es la métrica más honesta de la calidad de entrada: si el precio
va mucho en contra antes de ganar, la entrada fue mala (timing, precio stale,
o la señal era ruido).

```
MAE — Cuánto fue en contra antes de resolverse
────────────────────────────────────────────────
                     ganadores    perdedores    todos
avg MAE %            X.XX%        X.XX%         X.XX%
avg MAE (× ATR)      X.Xx         X.Xx          X.Xx    ← normalizado
median MAE %         X.XX%        X.XX%
p90 MAE %            X.XX%        X.XX%         ← 90% de trades tuvieron MAE < esto

Distribución MAE (todos los trades):
  MAE < 0.5%    N (X%)    ← entrada casi perfecta
  0.5% - 1.0%   N (X%)
  1.0% - 1.5%   N (X%)
  1.5% - SL%    N (X%)    ← rozó el SL y volvió
  >= SL%        N (X%)    ← tocó SL (= perdedor por definición)

MAE de ganadores vs perdedores:
  Si MAE(ganadores) > MAE(perdedores) * 0.7 →
    los ganadores casi fueron SL — el sistema es frágil,
    depende de que el precio "rebote" desde cerca del SL

Trades que fueron a SL pero la entrada fue a contra ≥ 50% del SL:
  N (X%) — "entradas malas que terminaron bien por suerte"
```

**Cálculo para LONG:**
  `MAE_pct = (entry_price - min_price_seen) / entry_price * 100`
**Cálculo para SHORT:**
  `MAE_pct = (max_price_seen - entry_price) / entry_price * 100`

*Requiere columnas `max_price_seen`, `min_price_seen`.*

---

#### 2B.3 — MFE (Maximum Favorable Excursion)

Cuánto llegó a ganar el trade en su mejor momento.
Comparado con el pnl real al cierre, revela cuánto dinero se dejó sobre la mesa.

```
MFE — Cuánto llegó a ganar antes de cerrarse
──────────────────────────────────────────────
                     ganadores    perdedores    todos
avg MFE %            X.XX%        X.XX%         X.XX%
avg MFE (× ATR)      X.Xx         X.Xx          X.Xx
median MFE %         X.XX%

MFE vs PnL real al cierre:
  avg MFE %          X.XX%
  avg exit pnl %     X.XX%
  dinero sobre mesa  X.XX%   ← MFE - exit_pnl (lo que se devolvió)
  ratio capturado    X.X%    ← exit_pnl / MFE (ideal > 70%)

Distribución de "eficiencia de salida" (exit_pnl / MFE):
  > 80% capturado    N (X%)  ← salida excelente
  50-80% capturado   N (X%)
  20-50% capturado   N (X%)  ← salida mediocre
  < 20% capturado    N (X%)  ← el trade casi volvió a 0 antes de cerrar

Perdedores que llegaron a MFE > 1% antes de perder:
  N (X%)  — "trades que tuvieron ganancia y la devolvieron completa"
  avg MFE de esos trades: X.XX%  ← cuánto se devolvió antes del SL
```

**Diagnóstico automático:**
- Si `ratio_capturado < 50%` → "el trailing stop devuelve demasiado — ajustar TRAILING_ATR_MULT"
- Si `perdedores con MFE > 1%` > 30% → "muchos trades ganaron y devolvieron todo — SL demasiado lejos o trailing tardío"
- Si `MFE(perdedores) > 0.5%` en promedio → "la señal es buena pero la gestión de salida falla"

**Cálculo para LONG:**
  `MFE_pct = (max_price_seen - entry_price) / entry_price * 100`
**Cálculo para SHORT:**
  `MFE_pct = (entry_price - min_price_seen) / entry_price * 100`

*Requiere columnas `max_price_seen`, `min_price_seen`.*

---

#### 2B.4 — Análisis del Stop Loss

```
ANÁLISIS DEL STOP LOSS
────────────────────────
SL hits totales:         N (X% de todos los trades)

Distribución temporal de SL hits:
  SL en < 30 min         N (X%)  ← entrada directamente en contra
  SL en 30min - 1h       N (X%)
  SL en 1h - 2h          N (X%)
  SL en 2h - 4h          N (X%)
  SL en > 4h             N (X%)  ← trade que nunca funcionó

SL hits rápidos (< 30 min):
  avg slippage de esos trades: X.XX%
  → Si slippage alto + SL rápido: el precio ya iba en contra al entrar

SL distance (entry_price vs sl) en múltiplos de ATR:
  avg: X.Xx ATR   (objetivo: 2.5×ATR para LONGs normales)
  min: X.Xx ATR   ← trades con SL demasiado ajustado
  max: X.Xx ATR

Trades donde MAE alcanzó exactamente el SL y no más:
  N (X%)  — "SL precio justo": el precio tocó SL y rebotó inmediatamente
  → Si alto: market makers barriendo SL — considerar SL ligeramente más ancho
```

**Regla de decisión:**
- Si SL hits < 30min > 40% del total → entrada mal cronometrada o precio stale
- Si MAE promedio de SL hits ≈ SL distance → el SL es correcto, la señal es mala
- Si MAE promedio de SL hits >> SL distance → el SL es demasiado ajustado

---

#### 2B.5 — Análisis de la salida (TP y trailing)

```
ANÁLISIS DE SALIDA
───────────────────
TP1 hit rate:            X.X%
TP2 hit rate:            X.X%   (de los que llegaron a TP1)
TP3 hit rate:            X.X%   (de los que llegaron a TP2)
Trailing stop activado:  X.X%

Distribución de exit_reason:
  TP1              N  (X%)   avg_pnl: +X.XX   avg_hold: X.Xh
  TP2              N  (X%)   avg_pnl: +X.XX   avg_hold: X.Xh
  TP3              N  (X%)   avg_pnl: +X.XX   avg_hold: X.Xh
  TRAILING_STOP    N  (X%)   avg_pnl: +X.XX   avg_hold: X.Xh
  STOP_LOSS        N  (X%)   avg_pnl: -X.XX   avg_hold: X.Xh
  TIME_LIMIT       N  (X%)   avg_pnl: +/-X.XX avg_hold: X.Xh

Calidad del trailing stop:
  avg MFE de trades cerrados por TRAILING:  X.XX%
  avg pnl de trades cerrados por TRAILING:  X.XX%
  "devuelto por trailing":                  X.XX%  ← MFE - pnl
  → Si devuelto > 1.5× ATR: trailing demasiado lejos del precio

TIME_LIMIT analysis:
  avg pnl de trades cerrados por TIME:  +/-X.XX USDT
  trades TIME con pnl > 0:  N (X%)   ← cerró en ganancia pero por tiempo
  trades TIME con pnl < 0:  N (X%)   ← cerró en pérdida por tiempo
  avg MFE de trades TIME:   X.XX%    ← ¿llegaron a ganar antes?
  → Si avg_pnl(TIME) > 0 pero pequeño → TP demasiado lejos, no llega a tiempo
  → Si avg_pnl(TIME) < 0 → trades que nunca funcionaron y esperaron el tiempo
```

**Regla de decisión:**
- Si `TIME_LIMIT > 25%` y `avg_pnl(TIME) > 0` → reducir TP1_ATR_MULT (más alcanzable)
- Si `TRAILING` devuelve > 2% del precio → ajustar TRAILING_ATR_MULT más ajustado
- Si `TP1_hit_rate < 30%` → TP1 demasiado lejos o señales de baja calidad

---

#### 2B.6 — Comparativa entrada vs salida: ¿dónde se pierde más?

```
DIAGNÓSTICO ENTRADA vs SALIDA
───────────────────────────────
Pérdida estimada por entrada tardía (slippage):
  total_slippage_usdt = sum(slippage_pct * position_size)  para todos los trades
  → X.XX USDT perdidos por entrar tarde/con precio stale

Ganancia no capturada por mala salida:
  dinero_sobre_mesa = sum((MFE_pct - exit_pnl_pct) * position_size)
  → X.XX USDT dejados sobre la mesa por salidas subóptimas

Comparativa:
  Pérdida por entrada:     -X.XX USDT  (X% del PnL bruto)
  Pérdida por salida:      -X.XX USDT  (X% del PnL bruto)
  PnL bruto total:         +/-X.XX USDT
  PnL neto real:           +/-X.XX USDT (bruto - fees)

  Problema dominante: ENTRADA / SALIDA / AMBOS (igual)

  Si el bot recuperara el 50% del slippage:  +X.XX USDT neto
  Si el bot capturara 10% más del MFE:       +X.XX USDT neto
  → Qué mejora tiene más impacto
```

---

### Bloque 3 — Desglose por tipo de señal

Para cada `signal_type` en el CSV:

```
POR TIPO DE SEÑAL
──────────────────
signal_type       N_trades  win_rate  expectancy  avg_rr  avg_hold  net_pnl
──────────────────────────────────────────────────────────────────────────────
LONG_PUMP         XX        XX.X%     +X.XX USDT  X.Xx    X.Xh      +XX.XX
SHORT_REVERSAL    XX        XX.X%     +X.XX USDT  X.Xx    X.Xh      +XX.XX
JENKINS_DIRECT    XX        XX.X%     +X.XX USDT  X.Xx    X.Xh      +XX.XX
TICKER_PUMP       XX        XX.X%     +X.XX USDT  X.Xx    X.Xh      +XX.XX
PD_SHORT_NOW      XX        XX.X%     +X.XX USDT  X.Xx    X.Xh      +XX.XX
...
```

**Diagnóstico automático por tipo:**
- Si `expectancy < 0` para un tipo → FLAG: "signal_type X tiene expectancy negativa"
- Si `N < 10` → FLAG: "muestra insuficiente para conclusiones (N=X)"
- Si `win_rate < 35%` → FLAG: "win rate crítico — revisar filtros de entrada"
- Si `avg_hold > MAX_HOLD * 0.9` → FLAG: "trades rozando time limit — revisar TP"

### Bloque 4 — Desglose por símbolo

Top 10 mejores y peores símbolos por `net_pnl`:

```
TOP 10 SÍMBOLOS (mejor expectancy)
  symbol     N  win_rate  net_pnl  avg_rr
  BTC/USDT:USDT  5   80%  +25.3   2.1x
  ...

BOTTOM 10 SÍMBOLOS (peor expectancy)
  symbol     N  win_rate  net_pnl  avg_rr
  XXX/USDT:USDT  3   0%   -12.4   0.0x
  ...
```

**Diagnóstico:** Si un símbolo tiene ≥ 3 trades y win_rate = 0% → "considerar blacklist"

### Bloque 5 — Análisis temporal

```
POR HORA DEL DÍA (UTC)
  hora  N  win_rate  avg_pnl
  00h   X   XX%     +/-X.XX
  ...
  23h   X   XX%     +/-X.XX

Mejores horas:  [lista de top 3]
Peores horas:   [lista de bottom 3]
```

**Diagnóstico:** Si hay horas con win_rate < 30% y N >= 5 → "considerar pausa en rango X-Yh UTC"

### Bloque 6 — Análisis de filtros (parámetros actuales vs comportamiento real)

Esta es la sección más importante para ajuste de parámetros.

```
ANÁLISIS DE FILTROS
────────────────────

jens_score vs resultado:
  jens < 40:  N=X  win=X%  expectancy=X  ← (si hay trades por bypass de reversal)
  40-55:      N=X  win=X%  expectancy=X
  55-70:      N=X  win=X%  expectancy=X
  70+:        N=X  win=X%  expectancy=X
  → ¿El umbral actual (40) es óptimo? ¿Dónde empieza la expectancy positiva?

rr_ratio vs resultado:
  rr < 1.5:   N=X  win=X%
  1.5-2.0:    N=X  win=X%
  2.0-2.5:    N=X  win=X%
  2.5+:       N=X  win=X%
  → ¿Vale la pena subir RR_MIN?

streak vs resultado:
  streak = 2: N=X  win=X%  expectancy=X
  streak = 3: N=X  win=X%  expectancy=X
  streak 4+:  N=X  win=X%  expectancy=X
  → ¿Subir MIN_STREAK a 3 mejoraría la win rate?

hold_hours vs resultado:
  < 1h:    N=X  win=X%  avg_pnl=X
  1-2h:    N=X  win=X%  avg_pnl=X
  2-4h:    N=X  win=X%  avg_pnl=X
  4-8h:    N=X  win=X%  avg_pnl=X
  → ¿Cuál es el hold time óptimo? ¿Ajustar MAX_HOLD_HOURS?

vol_regime vs resultado:
  LOW:     N=X  win=X%  expectancy=X
  NORMAL:  N=X  win=X%  expectancy=X
  HIGH:    N=X  win=X%  expectancy=X
  → ¿Operar en vol ALTA o BAJA es mejor?

category vs resultado:
  A: N=X  win=X%
  B: N=X  win=X%
  C: N=X  win=X%
  → ¿Vale la pena filtrar por category?
```

### Bloque 7 — Motor de decisiones (el "cerebro")

Lee los resultados de los bloques anteriores y genera recomendaciones priorizadas.

**Lógica de decisión:**

```python
def generate_recommendations(stats: dict) -> list[dict]:
    """
    Retorna lista de recomendaciones ordenadas por impacto estimado.
    Cada recomendación tiene:
      - problema:     qué está fallando
      - parametro:    qué cambiar (ej: MIN_JENS_SCORE)
      - valor_actual: X
      - valor_sugerido: Y
      - impacto_estimado: "HIGH / MEDIUM / LOW"
      - razon: explicación en 1 línea
      - evidencia: la estadística que justifica el cambio
    """
```

**Reglas de decisión a implementar:**

```
REGLA 1 — Expectancy global negativa
  IF expectancy_global < 0:
    → Revisar TODOS los signal_type con expectancy < 0
    → Si un signal_type tiene expectancy < 0 con N >= 10:
         recomendar: desactivar ese signal_type temporalmente

REGLA 2 — Win rate por debajo de umbral crítico
  IF win_rate_global < 40%:
    → Buscar en qué rango de jens_score comienza expectancy positiva
    → Recomendar: MIN_JENS_SCORE = percentil_80(jens_score de trades ganadores)

REGLA 3 — Stop loss demasiado ajustado (muchos SL hits)
  IF exit_reason["STOP_LOSS"] / N_total > 0.50:
    → Calcular avg(atr_entry) para trades que hicieron SL
    → Si avg_atr de SL trades >> avg_atr de ganadores:
         recomendar: SL_MULT += 0.5 (más ATR de margen)
    → Si hold_hours de SL trades < 1h:
         recomendar: revisar calidad del precio de entrada (staleness)

REGLA 4 — TPs nunca alcanzados
  IF tp2_hit_rate < 20%:
    → TP2 demasiado lejano o hold time insuficiente
    → Recomendar: reducir TP2_ATR_MULT o aumentar MAX_HOLD_HOURS

REGLA 5 — Time limit cierra demasiados trades
  IF exit_reason["TIME_LIMIT"] / N_total > 0.30:
    → Los trades se cierran por tiempo antes de llegar a TP
    → Recomendar: aumentar MAX_HOLD_HOURS_LONG / SHORT, o reducir TP1_ATR_MULT

REGLA 6 — Señal específica destruye el portfolio
  IF net_pnl[signal_type] < -0.20 * total_capital_inicial:
    → Esa fuente de señal está destruyendo capital
    → Recomendar: desactivar signal_type o doblar MIN_JENS para ese tipo

REGLA 7 — Símbolos sistémicamente perdedores
  IF simbolo tiene 5+ trades AND win_rate == 0%:
    → Recomendar: agregar a TOKEN_BLACKLIST

REGLA 8 — Horas sistémicamente perdedoras
  IF hora tiene N >= 5 AND win_rate < 25%:
    → Recomendar: agregar rango horario a lista de exclusión

REGLA 9 — RR real vs RR proyectado
  IF avg(rr_actual) < avg(rr_ratio) * 0.6:
    → Los trades no alcanzan el RR proyectado en el entry
    → Causa probable: precio de entrada stale (ver DIAGNOSTIC_LATE_ENTRY)
    → Recomendar: verificar frescura del precio en process_signal

REGLA 11 — Slippage sistémico
  IF avg_slippage > 0.3% para cualquier signal_type:
    → Recomendar: revisar timing de esa fuente de señal
  IF slippage(SHORT) > 0.5%:
    → El fetch_ticker en _route_reversal_shorts no está resolviendo el problema
    → Recomendar: verificar que S2+S3 fix está activo

REGLA 12 — Trailing devuelve demasiado
  IF (avg_MFE - avg_exit_pnl) > 1.5 * avg_atr_entry:
    → El trailing stop es demasiado ancho o tarda en activarse
    → Recomendar: TRAILING_ATR_MULT = actual - 0.25 (ej: 1.5 → 1.25)
    → O: activar trailing desde 0.5×TP1 en vez de solo tras TP1

REGLA 13 — MAE alto en ganadores
  IF MAE_pct(ganadores) > SL_pct * 0.7:
    → Los ganadores casi tocan el SL antes de ganar — el sistema es frágil
    → Las entradas son malas: el precio va fuerte en contra antes de recuperar
    → Recomendar: mejorar timing de entrada, no ensanchar SL

REGLA 14 — Trades TIME_LIMIT con PnL positivo
  IF pct(TIME con pnl > 0) > 40% AND avg_pnl(TIME) < avg_pnl(TP1) * 0.3:
    → Los trades llegan a TP1 tarde — TP1 es inalcanzable en el tiempo dado
    → Recomendar: reducir TP1_ATR_MULT (ej: 2.5 → 2.0)
      O aumentar MAX_HOLD_HOURS (ej: 8 → 10)

REGLA 15 — Perdedores con MFE alto
  IF pct(perdedores con MFE > 1%) > 30%:
    → Muchos trades ganaron y devolvieron todo antes del SL
    → El trailing no se activa a tiempo
    → Recomendar: activar trailing antes de TP1 (TRAILING_ACTIVATE_TP1 = False)
      con TRAILING_ATR_MULT más ajustado para proteger esa ganancia temprana

REGLA 16 — Problema dominante: entrada o salida
  calculo:
    costo_entrada = sum(slippage_usdt)
    costo_salida  = sum(dinero_sobre_mesa_usdt)
  IF costo_entrada > costo_salida * 1.5:
    → El problema principal es la ENTRADA (precio stale, timing)
    → Priorizar: frescura del precio, reducir latencia de señal
  IF costo_salida > costo_entrada * 1.5:
    → El problema principal es la SALIDA (trailing/TP mal calibrado)
    → Priorizar: ajuste de TRAILING_ATR_MULT, TP1/TP2 multipliers

REGLA 10 — Streak óptimo
  IF win_rate(streak=2) < win_rate(streak=3) por margen > 10%:
    → Subir MIN_STREAK = 3
  IF N(streak=4+) >= 10 AND win_rate > win_rate_global + 15%:
    → Considerar MIN_STREAK = 4 para señales de alta calidad
```

### Bloque 8 — Score de salud del bot

```python
def health_score(stats: dict) -> tuple[int, str]:
    """
    Retorna (score: int 0-100, label: str).

    Componentes:
      Expectancy > 0              → +25 pts
      Win rate >= 45%             → +15 pts
      Profit factor >= 1.3        → +15 pts
      Max drawdown < 10%          → +10 pts
      TP2 hit rate >= 25%         → +10 pts
      SL rate < 40%               → +10 pts
      N_trades >= 30 (suficiente muestra) → +10 pts
      Sharpe > 1.0                → +5 pts

    Clasificación:
      80-100: OPTIMO    — el bot puede escalar a real
      60-79:  FUNCIONAL — opera, pero hay ajustes importantes
      40-59:  DEFICIENTE — ajustes urgentes antes de escalar
      0-39:   CRITICO   — el bot pierde dinero sistemáticamente
    """
```

---

## ARQUITECTURA DEL ARCHIVO

```python
# stats_engine.py
# Módulo standalone — no depende de ningún otro módulo del bot.
# Se ejecuta sobre paper_trades.csv

import pandas as pd
import numpy  as np
from pathlib import Path
from typing  import Optional
from rich.console import Console
from rich.table   import Table
from rich.panel   import Panel

# ── Constantes (copiar de risk_engine.py para comparar) ──────
PARAM_REFERENCE = {
    "MIN_STREAK":    2,
    "MIN_JENS_SCORE": 40,
    "MIN_VOLUME_24H": 2_000_000,
    "MAX_VAR24H_LONG": 12.0,
    "TP1_ATR_MULT":  2.5,
    "TP2_ATR_MULT":  4.5,
    "TP3_ATR_MULT":  8.0,
    "TRAILING_ATR_MULT": 1.5,
    "MAX_HOLD_HOURS_LONG": 8,
    "MAX_HOLD_HOURS_SHORT": 4,
    "DAILY_LOSS_LIMIT_PCT": 5.0,
}

# ── Funciones principales ─────────────────────────────────────
def load_trades(csv_path)   -> pd.DataFrame: ...
def global_stats(df)        -> dict: ...
def by_signal_type(df)      -> pd.DataFrame: ...
def by_symbol(df)           -> pd.DataFrame: ...
def by_hour(df)             -> pd.DataFrame: ...
def filter_analysis(df)     -> dict: ...
def generate_recommendations(all_stats) -> list[dict]: ...
def health_score(all_stats) -> tuple[int, str]: ...
def print_report(csv_path)  -> None: ...   # entry point principal

if __name__ == "__main__":
    print_report("paper_trades.csv")
```

---

## FORMATO DE SALIDA (Rich console)

```
╔══════════════════════════════════════════════════════════╗
║   STATS ENGINE — Reporte de Paper Trading               ║
║   paper_trades.csv  •  N trades  •  desde YYYY-MM-DD    ║
╠══════════════════════════════════════════════════════════╣
║  SCORE DE SALUD: 72/100 — FUNCIONAL                     ║
╚══════════════════════════════════════════════════════════╝

[tabla: estadísticas globales]
[tabla: desglose por signal_type]
[tabla: top/bottom símbolos]
[tabla: por hora]
[tabla: análisis de filtros]

╔══════════════════════════════════════════════════════════╗
║   RECOMENDACIONES (ordenadas por impacto)               ║
╠══════════════════════════════════════════════════════════╣
║  1. [ALTA]  MIN_JENS_SCORE: 40 → 55                     ║
║             Trades con jens >= 55 tienen win_rate 62%   ║
║             vs 38% para jens 40-55 (N=47 evidencia)     ║
║                                                         ║
║  2. [ALTA]  Desactivar JENKINS_DIRECT temporalmente     ║
║             Expectancy: -2.3 USDT/trade (N=12)          ║
║             SL rate: 75%                                ║
║                                                         ║
║  3. [MEDIA] MAX_HOLD_HOURS_LONG: 8 → 6                  ║
║             32% de LONGs se cierran por TIME_LIMIT      ║
║             avg_pnl en hora 6-8: -0.8 USDT              ║
╚══════════════════════════════════════════════════════════╝
```

---

## PREGUNTAS A RESPONDER AL IMPLEMENTAR

1. ¿El módulo debe integrarse en el display Rich del bot (como panel adicional)
   o ser un script separado que se corre manualmente?
   **Recomendación:** script separado — el display ya está saturado y el análisis
   tarda en calcular. Correr con `python stats_engine.py`.

2. ¿Qué N mínimo de trades para que las recomendaciones sean estadísticamente válidas?
   Usar `N >= 10` por subgrupo para recomendaciones, `N >= 30` para recomendaciones
   sobre parámetros globales. Advertir si la muestra es insuficiente.

3. ¿Con qué frecuencia correrlo?
   Manualmente cada vez que se quiera revisar el estado, O automatizado en un
   cron/scheduler cada 24h. Los primeros 3-5 días de paper trading son críticos
   para calibrar los parámetros.

4. ¿El módulo debe guardar un historial de reportes?
   Sí — guardar cada reporte como `stats_YYYY-MM-DD_HH.json` en `data/stats/`.
   Permite ver evolución del health score en el tiempo.

---

## PRIORIDAD DE IMPLEMENTACIÓN DE BLOQUES

```
PREREQUISITO (antes de correr el bot):
  Fix trade_logger.py    — añadir max_price_seen, min_price_seen, signal_price al CSV
  Fix paper_trader.py    — añadir signal_price al dataclass Trade

1. Bloque 1  (carga)             — prerequisito de todo
2. Bloque 2  (global)            — mínimo viable: ¿el bot gana o pierde?
3. Bloque 2B (entrada/salida)    — EL MÁS IMPORTANTE — dónde se escapa el dinero
     2B.1 Slippage                 → ¿la entrada llega a tiempo?
     2B.2 MAE                      → ¿la entrada es en el momento correcto?
     2B.3 MFE                      → ¿la salida captura la ganancia?
     2B.4 Stop loss analysis       → ¿el SL está bien calibrado?
     2B.5 TP y trailing            → ¿los targets son alcanzables?
     2B.6 Entrada vs salida        → ¿qué problema domina?
4. Bloque 3  (por signal_type)   — detectar qué fuentes dañan el portfolio
5. Bloque 7  (recomendaciones)   — reglas 1-16 con valores concretos
6. Bloque 8  (health score)      — síntesis ejecutiva 0-100
7. Bloque 4  (por símbolo)       — candidatos a blacklist
8. Bloque 5  (por hora)          — ventanas horarias óptimas
9. Bloque 6  (filtros)           — optimización de parámetros de entrada
```

## ORDEN CONCEPTUAL DE DIAGNÓSTICO

```
Pregunta 1: ¿El bot gana dinero?          → Bloque 2 (expectancy global)
Pregunta 2: ¿Por qué no?                  → Bloque 2B (entrada/salida)
  2a. ¿Entra bien?                        → slippage, MAE
  2b. ¿Sale bien?                         → MFE capturado, trailing, TP hits
  2c. ¿El SL es correcto?                 → SL timing, MAE vs SL distance
  2d. ¿Qué domina: entrada o salida?      → Bloque 2B.6
Pregunta 3: ¿Qué señales funcionan?       → Bloque 3
Pregunta 4: ¿Qué parámetros cambiar?      → Bloque 7 (reglas 1-16)
Pregunta 5: ¿Puedo escalar a real?        → Bloque 8 (health score >= 60)
```
