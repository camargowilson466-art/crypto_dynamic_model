# AUDIT PROMPT v3 — Column Fixes, Signal Logic & Deep Audit
# Crypto P&D Detector — crypto_pd_detector/

## Rol
Eres un ingeniero senior de Python especializado en sistemas de trading algoritmico asincrono,
analisis tecnico y Rich terminal UI. Tu tarea es diagnosticar y corregir cuatro bugs confirmados
y luego hacer una auditoria profunda del bot buscando logica incompleta o rota que no sea visible
en el dashboard.

El bot corre desde `main.py` con `asyncio.run(main())`.
Ruta del proyecto: `C:\Users\camar\Documents\Bots\Antes del Momentum\bot ecuacion\crypto_dynamic_model\crypto_pd_detector`

---

## PROBLEMA 1 — Columna TYPE siempre muestra UNKNOWN

### Sintoma
La columna TYPE del Watchlist muestra "UNKNOWN" para practicamente todos los tokens,
incluso cuando hay actividad de volumen real.

### Causa raiz confirmada

En `data/social.py`, funcion `fetch_social()`, la linea:
```python
result.data_available = True   # siempre True, sin condicion
```
se ejecuta incondicionalmente al final de la funcion, independientemente de si el modulo RSS
devolvio algun titular o no. Esto hace que `social.data_available` sea siempre `True`.

En `analysis/momentum_classifier.py`, la señal penalizadora:
```python
if not social.verified_news_found and social.data_available:
    score += pd_weights["no_verifiable_news"]   # -20 puntos siempre
```
La condicion `social.data_available` se añadio como fix en una auditoria anterior, pero no
tiene efecto porque `data_available` es siempre `True`. El resultado: -20 puntos de base para
todos los tokens -> la mayoria queda entre -20 y -29, en la zona UNKNOWN (umbral P&D = -30).

### Lo que hay que hacer

**A) Leer primero:** `data/social.py` completo — confirmar que `data_available = True` es
   incondicional y entender que datos RSS se intentan obtener.

**B) En `data/social.py`:**
   Cambiar la logica para que `data_available` solo sea `True` cuando el cache RSS tiene
   al menos un titular cargado. Algo como:
   ```python
   result.data_available = len(_rss_cache) > 0
   ```
   Si el modulo no llego a cargar ningun feed (timeout, sin internet, cache vacio),
   `data_available` debe quedar `False` para que la penalizacion no se aplique.

**C) En `analysis/momentum_classifier.py`:**
   Verificar que la condicion ya dice `and social.data_available`. Si no, añadirla.
   Confirmar que con el fix de (B), el -20 ya no aplica cuando el RSS no tiene datos.

**D) Verificar los umbrales:**
   - `PD_SCORE_THRESHOLD` en `config.py`: debe ser alrededor de -30
   - `GENUINE_SCORE_THRESHOLD`: debe ser alrededor de +40
   - Con el fix, tokens sin noticias verificables pero con señales P&D reales
     (volumen spike, spoofing, pre-pump) podran acumular suficientes puntos negativos
     para cruzar el umbral P&D.

---

## PROBLEMA 2 — Columna VOL siempre muestra "." (punto)

### Sintoma
La columna VOL del Watchlist siempre muestra el caracter "." en lugar de barras de progreso.

### Causa raiz confirmada

En `monitoring/dashboard.py`, metodo `_render_watchlist()`:
```python
vol_pct = r.volume_forensics_score
vol_bar = "█" * int(vol_pct * 4)
vol_color = "red" if vol_pct > 0.6 else ("yellow" if vol_pct > 0.3 else "dim")
vol_text = Text(vol_bar or "·", style=vol_color)
```

El campo `volume_forensics_score` en `AnalysisResult` es el `composite_score` de
`VolumeForensicsResult`. En `analysis/volume_forensics.py`, ese composite_score se calcula
como promedio de varias sub-metricas que para tokens normales vale ~0.02 a 0.05.

`int(0.025 * 4) = 0` → siempre cero barras → siempre muestra ".".

Para que el multiplicador tenga sentido, necesita ser al menos 10x mayor, o mejor aun,
usar una metrica que refleje actividad real.

### Lo que hay que hacer

**A) Leer primero:**
   1. `analysis/volume_forensics.py` — ver como se calcula `composite_score` y que
      otros campos tiene `VolumeForensicsResult` (spike_ratio, wash_trading_score,
      pre_pump_buildup, etc.)
   2. `analysis/pattern_scorer.py` — ver el dataclass `AnalysisResult` completo
   3. `monitoring/dashboard.py` — metodo `_render_watchlist()` lineas de VOL

**B) Opcion recomendada — usar `spike_ratio` directamente:**
   `spike_ratio` es el volumen actual / volumen promedio. Un token normal tiene 1.0-3.0x.
   Un token con actividad tiene 5x-30x. Esto es mucho mas visible que composite_score.

   Añadir `volume_spike_ratio` al dataclass `AnalysisResult` en `pattern_scorer.py`:
   ```python
   volume_spike_ratio: float = 1.0   # raw spike ratio from volume_forensics
   ```
   Y en `score_pattern()`, asignarlo:
   ```python
   volume_spike_ratio=vol_result.spike_ratio,
   ```

   En `dashboard.py`, cambiar el render de VOL:
   ```python
   spike = r.volume_spike_ratio
   # Escala: 1x=0 barras, 5x=1 barra, 10x=2, 20x=3, 30x+=4
   bar_len = min(4, int((spike - 1) / 8))
   vol_bar = "█" * bar_len
   vol_color = "red" if spike >= 20 else ("yellow" if spike >= 5 else "dim")
   vol_text = Text(f"{spike:.0f}x {vol_bar}" if spike >= 2 else "·", style=vol_color)
   ```

**C) Alternativa si no se quiere modificar el dataclass:**
   Escalar el composite_score multiplicando por 20 en lugar de 4:
   ```python
   vol_bar = "█" * min(4, int(vol_pct * 20))
   ```
   Pero esta opcion pierde informacion semantica. Preferir la opcion B.

---

## PROBLEMA 3 — Panel LAST SIGNALS siempre vacio

### Sintoma
El panel "LAST SIGNALS" no muestra ninguna entrada aunque el bot este procesando tokens.

### Causa raiz confirmada

En `main.py`, metodo `_analyze_inner()`, la condicion para hacer log al panel es:
```python
if result.recommended_action != "WATCH" or result.overall_confidence > 0.6:
    self.dashboard.log_signal(...)
```

El umbral `overall_confidence > 0.6` es demasiado alto. La mayoria de tokens tienen
`overall_confidence` entre 0.25 y 0.45 en condiciones normales (calculado como promedio
ponderado de phase_confidence, class_confidence, vol_score y ob_score).

Ademas, `recommended_action` casi siempre es "WATCH" (consecuencia de TYPE=UNKNOWN).
Resultado: ningun token pasa la condicion y el panel queda vacio.

### Lo que hay que hacer

**A) Leer primero:** `main.py` lineas alrededor del `log_signal` call, y
   `analysis/pattern_scorer.py` para confirmar como se calcula `overall_confidence`.

**B) Bajar el umbral de confianza de 0.6 a 0.35:**
   ```python
   if result.recommended_action != "WATCH" or result.overall_confidence > 0.35:
   ```

**C) Adicionalmente, incluir siempre en el log los tokens con:**
   - `result.pd_score < -20` (actividad P&D potencial)
   - `result.current_phase` en DISTRIBUTION o DUMP
   - `result.recommended_action` en ("WATCH_PD", "PREPARE_SHORT", "SHORT_NOW")

   Una condicion mas util:
   ```python
   notable = (
       result.recommended_action not in ("WATCH", "AVOID")
       or result.overall_confidence > 0.35
       or result.pd_score < -20
       or result.current_phase in (MarketPhase.DISTRIBUTION, MarketPhase.DUMP)
   )
   if notable:
       self.dashboard.log_signal(...)
   ```

---

## PROBLEMA 4 — momentum_filter bloquea todos los shorts (logica invertida)

### Sintoma
En modo DETECTION_ONLY, el log muestra frecuentemente:
`"Momentum filter blocked short for XXXUSDT (score=0.00)"`
y las posiciones simuladas nunca se registran.

### Causa raiz confirmada

El archivo `analysis/momentum_filter.py` fue portado de un bot de compras en largo
(altcoin momentum scanner). Sus 4 señales son:

1. ATR compression (baja volatilidad = coiling antes de subida)
2. Gann angle slope positivo (precio subiendo en el tiempo)
3. Volume cluster breakout (acumulacion de volumen al alza)
4. Liquidity imbalance (mas bids que asks = presion compradora)

Estas son señales de momentum LARGO. Para un token que esta siendo dumpeado (ideal para
SHORT), estas señales tipicamente NO se activan: el ATR esta expandido, el Gann slope es
negativo, el volumen es de ventas, los asks dominan.

Con `SCORE_THRESHOLD = 0.75` (3 de 4 señales), practicamente ningun token en fase DUMP
pasa el filtro, por lo que `passed = False` bloquea todos los shorts.

### Lo que hay que hacer

**A) Leer primero:**
   1. `analysis/momentum_filter.py` — ver las 4 señales completas y SCORE_THRESHOLD
   2. `config.py` — ver si SCORE_THRESHOLD o las señales estan configuradas ahi
   3. `main.py` — ver exactamente como se usa `passed, score = run_momentum_filter(...)`

**B) Opcion recomendada — desactivar el filtro de momentum para shorts:**
   El filtro de momentum LARGO no tiene sentido como gate para shorts. En la rama
   DETECTION_ONLY de `main.py`, simplemente no ejecutar el filtro para la decision de
   SHORT (o ignorar su resultado):
   ```python
   # El momentum_filter es para longs; no bloquear shorts con señales de largo
   if result.recommended_action in ("SHORT_NOW", "PREPARE_SHORT"):
       passed = True  # override: no aplicar filtro long para short entries
   ```

**C) Opcion alternativa — crear señales SHORT en momentum_filter:**
   Si se quiere mantener un filtro de calidad para shorts, crear señales especificas:
   - Gann slope negativo (precio bajando)
   - OBI negativo (mas asks que bids)
   - Volumen de ventas dominante
   - ATR expandido (volatilidad activa, no comprimida)
   Pero esto requiere reescribir `momentum_filter.py` sustancialmente.

**D) Opcion minima — bajar SCORE_THRESHOLD para modo short:**
   Si se quiere conservar el filtro actual como "calidad general" sin importar direccion,
   bajar el umbral a 0.25 (1 de 4 señales) para no bloquear la mayoria de los casos.

---

## AUDITORIA PROFUNDA — Verificar logica incompleta en todo el pipeline

Ademas de los 4 bugs anteriores, revisar y completar la logica en los siguientes modulos:

### 5. `analysis/phase_detector.py`

**Leer el archivo completo y verificar:**

A) Las transiciones de fase: UNKNOWN -> ACCUMULATION -> IGNITION -> PUMP -> DISTRIBUTION -> DUMP.
   Confirmar que las condiciones de transicion son alcanzables con los datos reales disponibles.
   Si alguna fase requiere datos on-chain (contratos, wallets) que no estan disponibles,
   la transicion nunca ocurrira.

B) `price_from_peak_pct`: confirmar que se calcula correctamente como porcentaje de caida
   desde el maximo de la ventana de klines. Si el maximo es el cierre actual, el valor sera 0.0
   y la condicion `< -0.10` nunca se activara.

C) `PhaseResult.signals_met`: verificar que la lista se popula con strings descriptivos.
   Si esta vacia, el panel LAST SIGNALS no mostrara detalle de fase aunque haya un cambio.

D) El historial de fases: confirmar que `PhaseDetector` tiene memoria de la fase anterior
   para detectar transiciones (ej: PUMP -> DISTRIBUTION es clave para alertas tempranas).

### 6. `analysis/orderbook_analyzer.py`

**Leer el archivo completo y verificar:**

A) `spoof_score`: confirmar que se calcula sobre ordenes grandes que aparecen y desaparecen
   rapidamente. Si el historico de orderbook (`ob_history`) no tiene suficiente profundidad
   temporal, el spoof_score sera siempre 0.

B) `composite_score`: confirmar la formula de agregacion. Si devuelve valores muy bajos
   para tokens normales (~0.02), la contribucion al `overall_confidence` sera minima
   y nunca ayudara a cruzar el umbral de confianza.

C) `triggered` signals list: verificar que se popula con strings. Si esta vacia, el
   panel de señales no muestra actividad de orderbook.

### 7. `execution/exit_manager.py`

**Leer el archivo completo y verificar:**

A) Que `register()` acepta `ShortPosition` con `order_id="SIM_..."` sin problemas.

B) Que `get_state()` devuelve un `ExitState` valido para posiciones simuladas.

C) Que `on_price_update()` funciona correctamente: actualiza trailing stop y detecta
   fills de tranches. Si la posicion simulada no tiene un precio de entrada razonable
   o los targets estan malcalculados, los tranches nunca se marcaran como filled.

D) Confirmar que `total_pnl()` en `ExitState` calcula correctamente el PnL de una
   posicion SHORT simulada (entry - current_price) * size, no al reves.

### 8. `data/fetcher.py` — Calidad de datos para el pipeline

**Leer y verificar:**

A) `klines_5m`: confirmar que el deque se llena correctamente via WebSocket y via REST
   historial. Si esta vacio, `btc_moving` en `_analyze_inner` nunca sera True,
   y la señal `btc_correlation` nunca sumara puntos genuine.

B) `funding_rate`: confirmar que se actualiza periodicamente (cada 8h en Binance).
   Si es siempre 0.0, la informacion de funding no llega al PhaseDetector.

C) Capacidad del deque `orderbook_history`: confirmar el maxlen. Con 100ms por snapshot,
   para tener 5 segundos de historia se necesitan 50 entradas. Para el sentinel y el
   spoof_score, el historial debe ser suficientemente largo.

D) `trades` deque: confirmar que las ejecuciones individuales se reciben via WebSocket
   (stream `@trade`) y que el VolumeForensics las usa correctamente para detectar
   wash trading y pre-pump buildup.

### 9. Revisar `config.py` — Consistencia de umbrales

**Leer el archivo completo y verificar:**

A) `PD_SCORE_THRESHOLD` y `GENUINE_SCORE_THRESHOLD`: confirmar los valores actuales
   y si son alcanzables dado el rango de señales disponibles.

B) `ALERT_MIN_CONFIDENCE`: el umbral para enviar alertas Telegram. Confirmar que es
   coherente con los valores de `overall_confidence` que el sistema produce realmente.

C) `SHORT_STOP_LOSS_PCT`, `SHORT_TARGET_1/2/3_PCT`, `MIN_RISK_REWARD`: confirmar que
   los targets generan un RR aceptable. Si `MIN_RISK_REWARD` es muy alto (ej: > 2.5)
   y los targets son conservadores, la condicion `rr >= MIN_RISK_REWARD` en
   `_determine_action()` fallara y retornara WATCH en lugar de SHORT_NOW.

D) `MAX_POSITION_SIZE_PCT`: confirmar que es un porcentaje (0.0-1.0) y no un entero (1-100).
   Si es 0.05 (5%), el calculo `capital * size_pct` dara $500 en $10k capital — razonable.
   Si es 5 (500%), habra un bug severo de sizing.

### 10. `monitoring/alerts.py` — Verificar que las alertas Telegram llegan

**Leer el archivo y verificar:**

A) `send_pd_detected()`, `send_short_opened()`, `send_tranche_filled()`: confirmar que
   manejan el caso en que `TELEGRAM_TOKEN` o `TELEGRAM_CHAT_ID` no estan configurados
   (silenciar el error, no crashear el bot).

B) Confirmar que los mensajes se formatean correctamente con los campos de `AnalysisResult`
   y `ShortPosition`. Si alguno es `None` cuando se espera un float, habra un error de
   formato que silencia la alerta.

---

## Proceso de trabajo

Para cada problema:

1. **Lee los archivos indicados** antes de hacer cualquier cambio
2. **Confirma la causa raiz** — verifica que el codigo hace exactamente lo descrito
   (puede haber variado si se aplicaron fixes previos)
3. **Aplica la correccion** editando el archivo directamente
4. **Verifica que no rompe otros modulos** — revisa las llamadas a las funciones modificadas

**Orden recomendado:**
1. Problema 1 (TYPE — social.py fix) — desbloquea el clasificador
2. Problema 3 (LAST SIGNALS — threshold) — resultado inmediato visible
3. Problema 2 (VOL — spike_ratio) — mejora visual
4. Problema 4 (momentum_filter — override para shorts) — desbloquea posiciones simuladas
5. Auditoria profunda (items 5-10) — completar logica faltante

---

## Restricciones

- NO modificar los thresholds de deteccion en `phase_detector.py`, `volume_forensics.py`,
  `orderbook_analyzer.py` — solo la capa de presentacion, clasificacion superficial y
  el filtro de ejecucion
- NO agregar dependencias nuevas (solo stdlib, rich, y las ya instaladas)
- El bot debe seguir funcionando en modo `DETECTION_ONLY=True`
- Mantener compatibilidad con `main_unified.py` que importa `run_scanner` y usa
  `SharedPDState` para comunicarse con este bot
- Las posiciones simuladas (prefijo "SIM_") NO deben llamar ningun endpoint de Binance

---

## Resultado esperado

Al terminar:
- Columna TYPE muestra distribucion realista: algunos tokens en P&D, algunos ORGANIC, UNKNOWN
  solo cuando realmente no hay suficientes señales
- Columna VOL muestra barras o el spike ratio numerico para tokens con actividad de volumen
- Panel LAST SIGNALS muestra entradas en tiempo real (no solo cuando hay señales raras >0.6)
- Posiciones simuladas se crean cuando hay señales SHORT_NOW y passed=True
- El momentum_filter no bloquea sistematicamente todos los shorts
- PhaseDetector, OrderbookAnalyzer y ExitManager tienen logica completa sin huecos
