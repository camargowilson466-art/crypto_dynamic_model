# AUDITORIA DE RENTABILIDAD — Por qué el bot no genera ganancias plenas

## INSTRUCCION PARA CLAUDE

Lee todos los archivos indicados en la sección ARCHIVOS A AUDITAR.
Analiza cada dimensión con rigor técnico y teórico.
Al final de cada dimensión, produce un diagnóstico: BLOQUEANTE / DEGRADANTE / INFO.
Al terminar las dimensiones, vuelve a ejecutar este mismo prompt sobre los archivos
para confirmar que no queda ningún hallazgo sin resolver.
Si la segunda pasada está limpia, reportar "AUDITORIA COMPLETADA".

---

## ARCHIVOS A AUDITAR

```
scanner/momentum_scanner.py      <- generación de señales
scanner/live_mode.py             <- orquestación de threads + routing de señales
trading/risk_engine.py           <- 15 filtros de entrada + position sizing
trading/paper_trader.py          <- apertura y gestión de posiciones
trading/stats_engine.py          <- métricas de cierre + quality_score
analysis/jenkins_parabolic.py    <- segunda puerta de entrada Jenkins
```

---

## CONTEXTO DEL SISTEMA

El bot detecta momentum en altcoins (Binance Futures /USDT:USDT).
Tiene 3 threads paralelos:
  - price_updater (cada 5s): actualiza precios + SL/TP en vivo
  - top20_rescan (cada 60s): re-escanea los top 20 símbolos, genera señales
  - full_rescan (cada 20m): re-ranking completo del mercado

Ciclo de vida de una señal:
  scanner → live_mode.py → process_signal() → risk_engine.evaluate_entry() → Trade abierto
  → update_all() cada 5s → _check_trade() → _close() → stats_engine

Capital paper: $1,000 USDT
Risk por trade: 2% ($20)
Max posición: 10% del capital ($100)
Max trades abiertos: 20
TP estructura: TP1=2.5R (40%), TP2=4.5R (35%), TP3=8.0R (25%)
SL dinámico: 1.2x-2.5x ATR según régimen de volatilidad
Trailing: activa en +1% de ganancia, sigue a 0.5% del precio
Max hold: 8h LONG / 4h SHORT
Circuit breakers: 3 pérdidas → pausa 2h | Daily loss 5% → pausa 24h | DD 8% → pausa 4h

---

## DIMENSIONES DE AUDITORIA

---

### D1 — EMBUDO DE SEÑALES: ¿Cuántas señales logran abrirse?

```
VERIFICAR en risk_engine.py + live_mode.py:

El bot tiene 15 filtros en cadena (evaluate_entry). Cada filtro rechaza.
El primer filtro que falla devuelve reject inmediato — los siguientes no se evalúan.

PREGUNTAS CLAVE:

  1. ¿Cuántos filtros en promedio bloquean una señal antes de que pase?
     Trazar el árbol de decisión y estimar qué % de señales llegan al final.

  2. FILTRO STREAK (check #7): MIN_STREAK = 2 — el scanner corre cada 60s.
     La señal necesita aparecer en 2 scans consecutivos = mínimo 60 segundos
     desde que se detecta hasta que puede abrirse.
     PROBLEMA: Las altcoins en momentum se mueven ANTES de que el streak se complete.
     ¿El bot llega tarde a sus propias señales?

  3. FILTRO MOM_DIR (check #8): Requiere ACELERANDO | SUBIENDO para LONG.
     Si el token ya está en LATE ENTRY (pumpeando), mom_dir puede ser SUBIENDO
     pero var_24h > 12% lo rechaza en check #9.
     ¿Existe una combinación de filtros que hace imposible entrar a tokens
     con momentum real? Es decir: ¿se cancela el check #8 con el check #9?

  4. FILTRO JENS SCORE (check #11): MIN_JENS_SCORE = 40 (paper trading, relajado).
     ¿Cómo se calcula jens_score en momentum_scanner.py vs analysis/jenkins_parabolic.py?
     ¿Es el mismo valor? ¿Puede haber desincronía entre el score del scanner
     y el score que llega a evaluate_entry?

  5. FILTRO FUNDING RATE (check #10b): MAX_FUNDING_RATE_LONG = 0.10%.
     Binance cobra funding cada 8h. 0.10% es el límite máximo.
     En bull markets, tokens con momentum REAL frecuentemente tienen funding > 0.10%
     precisamente porque hay muchos longs — es una señal de momentum, no de riesgo.
     ¿Este filtro elimina exactamente las señales más fuertes?

  6. En live_mode.py, ¿el router de señales al paper trader llama process_signal()
     para TODOS los símbolos del top20_rescan, o solo para algunos?
     ¿Hay condiciones adicionales en live_mode que filtran antes de llegar a evaluate_entry?

ACCION: Para cada filtro, estimar qué % de señales reales elimina.
Identificar el filtro que rechaza más señales válidas (falsos negativos).
```

---

### D2 — GESTION DE POSICION: ¿El bot corta sus propias ganancias?

```
VERIFICAR en paper_trader.py (update_all, _check_trade):

  1. TRAILING STOP ULTRA-AGRESIVO:
     El trailing activa en +1% de ganancia y sigue a 0.5% del precio.
     Con ATR promedio de 2-3% en altcoins:
       - Token sube 1.5% → trailing se activa a 0.995 * precio
       - Token retrocede 0.6% (completamente normal en momentum) → CIERRE por trailing

     La teoría usa LeBeau Chandelier (basado en ATR), pero la implementación
     usa porcentaje fijo (0.5%), ignorando completamente la volatilidad del token.

     VERIFICAR: ¿El trailing de 0.5% es coherente con el SL de 1.2x-2.5x ATR?
     Si el SL de entrada es ATR*1.5 y ATR = 2%, el SL es 3% del precio.
     Un trailing de 0.5% es 6 veces más estrecho que el SL de entrada.
     ESTO NO TIENE SENTIDO: protege menos de lo que defiende.

  2. MAX HOLD HOURS — LONG = 8h / SHORT = 4h:
     Las altcoins en momentum pueden tardar 12-24h en desarrollar el movimiento completo.
     Un cierre forzado por tiempo a las 8h puede:
       a. Cortar una operación ganadora antes de que llegue a TP2/TP3
       b. Cerrar en pérdida una posición que habría recuperado

     VERIFICAR: ¿Qué % de los trades se cierran por MAX_TIME?
     Si es > 20%, los tiempos están mal calibrados para el mercado objetivo.

  3. ESTRUCTURA DE TPs — ¿ALCANZABLES?
     TP1 = precio + ATR * 2.5   (40% de la posición)
     TP2 = precio + ATR * 4.5   (35% de la posición)
     TP3 = precio + ATR * 8.0   (25% de la posición)

     Con ATR de 2% sobre un token de $1.00:
       TP1 = +5% → razonable
       TP2 = +9% → alcanzable en trades buenos
       TP3 = +16% → requiere movimiento fuerte → raro en 8h

     Con MAX_HOLD = 8h, TP3 es prácticamente inalcanzable.
     El 25% de la posición que va al TP3 probablemente se cierra por MAX_TIME.

     VERIFICAR: ¿La expectativa matemática del sistema de TPs es positiva
     dado el tiempo máximo permitido?

  4. CONFLICTO TRAILING vs TPs:
     El trailing activa a +1% pero TP1 requiere +5%.
     Si el precio sube a +2% y retrocede a +1.4% → trailing cierra.
     Pero TP1 nunca se tocó → se pierde la mitad del beneficio posible.

     ¿El trailing y los TPs están coordinados o son sistemas independientes
     que pueden interferir entre sí?

ACCION: Calcular la expectativa matemática real del sistema de salida.
E = P(SL) * (-SL_dist) + P(TP1) * (TP1_dist * 0.4) + P(TP2) * ...
¿Es positiva con estos parámetros? ¿Qué ajuste haría la mayor diferencia?
```

---

### D3 — POSITION SIZING: ¿Las posiciones son demasiado pequeñas para importar?

```
VERIFICAR en risk_engine.py (_calculate_position_size):

  Capital = $1,000 USDT
  RISK_PER_TRADE_PCT = 2.0%  → riesgo por trade = $20
  MAX_POSITION_PCT   = 10.0% → posición máxima = $100

  Cálculo de posición:
    qty_by_risk  = risk_usdt / sl_dist = $20 / sl_dist
    usdt_raw     = qty_by_risk * price
    usdt_final   = min(usdt_raw, $100, capital_free * 0.95)

  Ejemplo con ATR = 2% y precio = $1.00:
    sl_dist   = price * atr_mult * 0.02 = 1.00 * 1.5 * 0.02 = $0.03
    qty_by_risk = $20 / $0.03 = 666 unidades
    usdt_raw  = 666 * $1.00 = $666
    usdt_final = min($666, $100) = $100  ← siempre topa en MAX_POSITION_PCT

  RESULTADO: Con cualquier token de volatilidad normal (ATR > 0.3%),
  la posición siempre será $100 (el cap del 10%), no la calculada por Kelly/Vince.
  El position sizing elaborado basado en Vince/Kelly/Engle es IRRELEVANTE
  porque el cap del 10% aplica en prácticamente todos los casos.

  CONSECUENCIA:
    Un trade ganador de TP1 (+5% en $100) = +$5 = +0.5% del capital
    Para ganar 10% del capital ($100), se necesitan 20 trades perfectos
    con todos llegando a TP1 sin pérdidas.
    Con fees de 0.10% round trip en $100 = $0.10 por trade × 20 = $2 en fees.

  PREGUNTAS:
  1. ¿El riesgo efectivo por trade ($20) y la posición efectiva ($100)
     son suficientes para generar ganancias significativas sobre $1,000?
  2. ¿El VOL_REGIME_FACTOR reduce aún más las posiciones en mercados volátiles
     (cuando las oportunidades son mejores)?
     EXTREME: factor 0.50 → posición máxima = $50
     HIGH:    factor 0.75 → posición máxima = $75
  3. ¿Tiene sentido usar Quarter-Kelly sin historial validado cuando
     el resultado es siempre el mismo (cap del 10%)?

ACCION: Calcular el PnL esperado anual con estos parámetros.
Si se hacen 100 trades/mes con 55% win rate y RR 2:1:
  Wins  : 55 × $50  = $2,750 (asumiendo avg entre TP1 y TP2)
  Losses: 45 × $20  = $900
  Net   : $1,850/mes en $1,000 capital = 185%/mes
  ¿Esto cuadra con los resultados reales del paper trader?
  Si no cuadra, ¿qué impide llegar a esos resultados teóricos?
```

---

### D4 — TIMING Y LATENCIA: ¿El bot llega tarde a sus propias oportunidades?

```
VERIFICAR en live_mode.py:

  Ciclo del sistema:
    t=0s  : full_rescan detecta token candidato
    t=60s : top20_rescan lo confirma (primer scan)
    t=120s: top20_rescan lo confirma de nuevo → streak=2 → señal abierta
    t=125s: price_updater actualiza precio → Trade abierto

  LATENCIA ESTRUCTURAL: 2 minutos mínimos desde la detección hasta la apertura.
  En altcoins en momentum, un movimiento de 5% puede ocurrir en 60 segundos.

  PREGUNTAS:
  1. ¿El streak mínimo de 2 (= 120s de latencia) está sacrificando
     el punto de entrada óptimo (inicio del movimiento) por
     confirmación (que puede llegar cuando el movimiento ya ocurrió)?

  2. El top20_rescan corre cada 60s. Si un token aparece y desaparece
     del top20 entre scans, nunca acumula streak. ¿Los tokens más
     volátiles (los más interesantes) son sistemáticamente filtrados?

  3. El price_updater actualiza cada 5s. Pero la decisión de abrir
     se toma en top20_rescan (cada 60s). ¿Si el precio cambió
     significativamente entre el rescan y la apertura, el bot entra
     a un precio ya degradado?

  4. Jenkins Direct bypass: fuerza_v >= 2.5 bypasea el streak.
     ¿Funciona correctamente? ¿Se activa con frecuencia suficiente?
     Verificar que is_jenkins_direct=True en evaluate_entry() y que
     el streak check se omite realmente.

ACCION: Proponer ajuste al streak mínimo o al intervalo de rescan
para reducir la latencia estructural sin aumentar las entradas de ruido.
```

---

### D5 — CIRCUIT BREAKERS: ¿El bot se para demasiado seguido?

```
VERIFICAR en risk_engine.py (update_after_close, _pause):

  Reglas de pausa:
    3 pérdidas consecutivas → pausa 2h (CONSECUTIVE_LOSS_LIMIT = 3)
    Daily loss > 5%         → pausa 24h
    Drawdown > 8%           → pausa 4h

  Con capital $1,000 y posición máxima $100 (riesgo $20/trade):
    3 pérdidas consecutivas = pérdida de $60 = 6% del capital
    → activa tanto el CONSECUTIVE_LOSS como el DAILY_LOSS en el mismo día
    → el bot puede estar pausado la mayor parte del día

  ESCENARIO TIPICO:
    Lunes: 3 pérdidas (pérdida $60) → pausa 24h
    Martes: bot pausa hasta las 24h → pierde todo el día de trading
    ¿Cuántos días de trading efectivo tiene el bot en un mes real?

  PREGUNTAS:
  1. ¿La pausa de 2h tras 3 pérdidas es coherente con la teoría de Taleb?
     Taleb propone circuit breakers para eventos de cola (crashes),
     no para rachas normales de pérdidas en trading de momentum.
     ¿3 pérdidas seguidas en altcoins es estadísticamente anormal?

  2. El drawdown del 8% ($80 desde el pico):
     Si el bot hace 4 trades seguidos y los pierde ($80), el DD alcanza 8%.
     Esto puede ocurrir en el primer día de operación.
     ¿El umbral de DD es calibrado para $1,000 capital con $20 riesgo/trade?

  3. ¿Existe un registro de cuántas horas por día está el bot realmente activo?
     (activo = no pausado). Si está pausado > 30% del tiempo, los circuit
     breakers están sobredimensionados para este tamaño de capital.

ACCION: Recalibrar los circuit breakers para el nivel de capital y riesgo actual.
Con riesgo del 2%, el CONSECUTIVE_LOSS_LIMIT debería considerar
el % de drawdown generado, no el número absoluto de pérdidas.
```

---

### D6 — COHERENCIA TEORICA vs PRACTICA: ¿La teoría funciona en la implementación?

```
VERIFICAR cruzando risk_engine.py con momentum_scanner.py:

  STOP LOSS (teoría Wilder/Kaufman):
    SL_ATR_MULT_EXTREME = 2.5  (ATR/precio > 5%)
    SL_ATR_MULT_HIGH    = 2.0  (ATR/precio > 3%)
    SL_ATR_MULT_NORMAL  = 1.5  (ATR/precio > 1%)
    SL_ATR_MULT_LOW     = 1.2  (ATR/precio < 1%)

    VERIFICAR: El ATR que usa el scanner (scanner_row["atr_last"]) ¿es
    el mismo ATR que el del df diario que recibe evaluate_entry()?
    Si el scanner usa ATR de 15m y risk_engine aplica el multiplicador
    pensado para ATR diario, los SLs quedan mal calibrados.

  RR RATIO (teoría Lopez de Prado):
    MIN_RR_RATIO = 1.5x
    rr = tp1_dist / sl_dist
    TP1 = precio + ATR * 2.5
    SL  = precio - ATR * sl_mult (1.2-2.5)

    Con sl_mult=1.5: rr = 2.5/1.5 = 1.67x ✓ (pasa el filtro)
    Con sl_mult=2.5: rr = 2.5/2.5 = 1.0x ✗ (rechazado por RR < 1.5)

    CONSECUENCIA: En régimen EXTREME (tokens más volátiles, más oportunidad),
    el bot RECHAZA entradas por RR insuficiente.
    ¿El parámetro TP1_ATR_MULT debería escalar con sl_mult?
    Actualmente están desconectados.

  KELLY CRITERION (teoría Thorp):
    KELLY_MULT = 0.25 (Quarter-Kelly)
    La fórmula de Kelly requiere win_rate y odds históricos.
    Sin historial validado, Quarter-Kelly es conservador.
    PERO: el position sizing por Kelly nunca se aplica realmente
    porque el cap del 10% aplica primero (ver D3).
    La teoría de Kelly está implementada pero es efectivamente dead code.

  VOLATILITY REGIME (teoría Engle GARCH):
    El régimen se detecta en _detect_vol_regime() usando el df diario.
    En EXTREME: factor = 0.50 → se reduce la posición.
    PERO las oportunidades de mayor ganancia están precisamente
    en régimen EXTREME (alta volatilidad = movimientos grandes).
    ¿Reducir posición en el mejor momento es coherente con maximizar ganancias?

  TRAILING STOP (teoría LeBeau Chandelier):
    La teoría LeBeau usa ATR como referencia del trailing.
    La implementación usa porcentaje fijo (0.5%).
    ESTO ES UNA DISCREPANCIA GRAVE: la teoría dice "trailing basado en
    volatilidad del activo", la implementación ignora la volatilidad.
    Un token con ATR de 5% y un trailing de 0.5% se cierra en cada tick.

ACCION: Para cada teoría citada, verificar que la implementación
refleja realmente el principio teórico. Marcar discrepancias.
```

---

### D7 — SEÑALES QUE EL BOT GENERA vs LAS QUE ENTRAN

```
VERIFICAR en momentum_scanner.py + live_mode.py:

  El scanner genera señales: HIGH PROB PUMP | MOMENTUM BUILD | ACCUMULATION
                              LATE ENTRY | EXHAUSTED | REVERSAL

  VERIFICAR CADA SEÑAL:

  HIGH PROB PUMP (score >= 60):
    - En live_mode, ¿esta señal siempre se enruta al paper_trader?
    - ¿O hay condiciones adicionales en live_mode que la filtran?
    - ¿Con qué frecuencia aparece vs cuántas se abren realmente?

  JENKINS DIRECT (fuerza_v >= 2.5, score >= 25):
    - Esta es la señal más agresiva, bypasea streak y jens_score mínimo.
    - ¿Se activa frecuentemente? ¿Sus resultados son mejores o peores?
    - Verificar que en live_mode.py se pasa correctamente el score y fuerza_v
      en el scanner_row para que evaluate_entry() pueda calcular is_jenkins_direct.

  SEÑALES SHORT (REVERSAL/EXHAUSTED):
    - MIN_VAR24H_SHORT = 8.0% — el token debe haber subido 8% en 24h.
    - REV_SCORE_MIN en live_mode = 35.
    - ¿Cuántas señales SHORT pasan ambos filtros en un día típico?
    - Las señales SHORT tienen MAX_HOLD = 4h. ¿Alcanza para capturar reversiones?

  PREGUNTAS DE COHERENCIA:
  1. ¿live_mode.py llama a process_signal() para TODAS las señales HIGH PROB PUMP
     o solo para las que cumplen condiciones adicionales?
  2. ¿La señal de Jenkins en live_mode pasa el campo "fuerza_v" en el scanner_row
     que llega a evaluate_entry? Si no, is_jenkins_direct nunca es True.
  3. ¿El campo "jens_score" en scanner_row coincide con el score que calcula
     jenkins_parabolic.py? ¿O son scores de módulos distintos?

ACCION: Trazar el flujo exacto de UNA señal HIGH PROB PUMP desde que aparece
en el scanner hasta que se abre (o se rechaza). Identificar cada punto de fallo.
```

---

### D8 — DESCONEXION SEÑAL-MERCADO: ¿El bot opera en el mercado correcto?

```
VERIFICAR:

  El scanner detecta tokens con momentum en Binance (spot o futures).
  El paper_trader opera en /USDT:USDT (Binance Futures perpetuos).

  PROBLEMA ESTRUCTURAL POTENCIAL:
  1. El scanner puede detectar señales en el mercado SPOT (mayor liquidez,
     más tokens), pero las órdenes se ejecutan en FUTURES.
     ¿Los precios spot y futures son lo mismo? No. Hay una base (basis)
     que puede ser 0.1-0.3% o más en tokens en momentum.
     Un token que cumple todos los filtros en spot puede no tener
     suficiente liquidez en futures.

  2. El funding rate penaliza LONGs cuando es positivo.
     En tokens en momentum real, el funding SUELE ser positivo
     (el mercado apuesta masivamente a LONG).
     ¿El filtro de funding_rate rechaza las señales más fuertes?
     Verificar cuántas señales se rechazan por funding_rate alto
     vs cuántas de esas habrían sido ganadoras.

  3. El MIN_VOLUME_24H = $2,000,000 (relajado para paper trading).
     En futures, los tokens con menos de $10M de volumen pueden tener
     spreads amplios. ¿El umbral actual genera entradas con slippage alto?

  4. ¿El bot opera sin apalancamiento en paper_trader?
     El código usa posiciones en USDT directamente (position_size = $100 max).
     Binance Futures típicamente opera con apalancamiento (1x-125x).
     Si el bot no usa apalancamiento, los PnL son mucho menores que
     los que tendría en operación real con 2x-5x de apalancamiento.

ACCION: Confirmar si el paper trader simula trading con o sin apalancamiento.
Si es sin apalancamiento, los resultados no son representativos de lo que
produciría el bot en real con el apalancamiento estándar de Binance Futures.
```

---

## FORMATO DE RESPUESTA

Para cada hallazgo:
```
[ARCHIVO:FUNCION] SEVERIDAD: descripcion del problema
  IMPACTO: efecto cuantificable en ganancias
  CAUSA:   raiz del problema
  FIX:     cambio específico con código exacto (si aplica)
```

Severidades: BLOQUEANTE / DEGRADANTE / INFO

Al final de cada dimensión:
```
DIAGNOSTICO D[N]: [nombre] — [BLOQUEANTE|DEGRADANTE|OK]
  Hallazgos: N
  Impacto estimado: ALTO / MEDIO / BAJO
  Prioridad de corrección: 1-8
```

Al terminar todas las dimensiones, volver a ejecutar este prompt
como segunda pasada sobre los mismos archivos.
Si la segunda pasada no encuentra nuevos hallazgos: "AUDITORIA COMPLETADA".
