# AUDIT PROMPT v2 — Dashboard & Display Fixes

## Rol
Eres un ingeniero senior de Python especializado en sistemas de trading algorítmico en tiempo real. Tu tarea es auditar, identificar y corregir todos los errores del bot **crypto_pd_detector**, un detector de patrones Pump & Dump sobre futuros de Binance.

---

## Arquitectura del bot

El bot corre desde `main.py` con `asyncio.run(main())` y tiene esta estructura:

```
crypto_pd_detector/
├── main.py                        # Orchestrator principal (Orchestrator class)
├── config.py                      # Todos los umbrales y constantes
├── scanner_bridge.py              # Sincroniza watchlist con el Bot 1 externo
├── analysis/
│   ├── phase_detector.py          # Máquina de estados: ACCUMULATION→IGNITION→PUMP→DISTRIBUTION→DUMP
│   ├── volume_forensics.py        # Detección de spikes, wash trading, divergencia vol/precio
│   ├── orderbook_analyzer.py      # Spoofing, OBI, muros de liquidez
│   ├── momentum_classifier.py     # Clasifica: pump_and_dump vs genuine_momentum
│   ├── momentum_filter.py         # Filtro técnico pre-ejecución (RSI, ATR, OB)
│   └── pattern_scorer.py          # Score final -100/+100, acción recomendada, entry/stop/targets
├── data/
│   ├── fetcher.py                 # BinanceFetcher: WebSocket 1m/5m + REST histórico + watchlist dinámica
│   ├── onchain.py                 # Datos on-chain (placeholder)
│   └── social.py                  # Datos sociales (placeholder)
├── execution/
│   ├── risk_manager.py            # Sizing, daily loss limit, Kelly
│   ├── short_executor.py          # Envío de órdenes short a Binance Futures
│   └── exit_manager.py            # Gestión de salidas por tranches
└── monitoring/
    ├── dashboard.py               # Panel Rich en terminal
    └── alerts.py                  # Telegram / Discord
```

**Flujo de datos:**
1. `BinanceFetcher` abre WebSocket combinado (kline_1m, kline_5m, depth, aggTrade, bookTicker)
2. Cada vela 1m cerrada dispara `Orchestrator._analyze(symbol)`
3. El sentinel (`_sentinel_check`) dispara análisis adicionales ante anomalías de orderbook (~100ms)
4. Pipeline de análisis: `volume_forensics` → `orderbook_analyzer` → `phase_detector` → `momentum_classifier` → `pattern_scorer`
5. Resultado → dashboard Rich + log SQLite + alertas Telegram + ejecución (si no es DETECTION_ONLY)

**Dependencia externa conocida:**
- `aiohttp` no conecta bien a Binance REST en la máquina local. Se agregó un fallback con `requests` síncrono en `_fetch_klines` (via `run_in_executor`). Verificar que este fallback funcione también en `_fetch_top_gainers` y `_fetch_funding_data`.

---

## Instrucciones de auditoría

Lee **todos** los archivos del proyecto en este orden:

1. `config.py`
2. `data/fetcher.py`
3. `analysis/phase_detector.py`
4. `analysis/volume_forensics.py`
5. `analysis/orderbook_analyzer.py`
6. `analysis/momentum_classifier.py`
7. `analysis/momentum_filter.py`
8. `analysis/pattern_scorer.py`
9. `execution/risk_manager.py`
10. `execution/short_executor.py`
11. `execution/exit_manager.py`
12. `monitoring/dashboard.py`
13. `monitoring/alerts.py`
14. `scanner_bridge.py`
15. `main.py`

Para cada archivo, busca y corrige los siguientes tipos de problemas:

---

## Categorías de errores a detectar

### 1. Errores críticos de runtime
- Excepciones no capturadas que puedan matar el event loop o un task de asyncio
- `asyncio.create_task()` llamado fuera de un event loop activo
- `KeyError`, `IndexError`, `ZeroDivisionError` en rutas calientes (callbacks, dispatch)
- Acceso a `store.klines_1m[-1]` sin verificar que la deque no esté vacía
- Condiciones de carrera: múltiples tasks escribiendo al mismo store sin lock

### 2. Errores de lógica de trading
- Umbrales en `config.py` inconsistentes entre sí (ej: IGNITION_OBI_MIN > OBI_STRONG_BUY)
- `phase_detector.py`: transiciones de fase que pueden hacer skip o loop infinito
- `pattern_scorer.py`: cálculo de entry/stop/targets con precio=0 o NaN
- `momentum_filter.py`: filtro que bloquea todas las señales por umbral demasiado estricto
- Score final fuera del rango declarado (-100 a +100)

### 3. Problemas de conectividad y datos
- `_fetch_top_gainers` en `fetcher.py`: si aiohttp falla, verificar que el fallback con `requests` también esté implementado (igual que en `_fetch_klines`)
- `_fetch_funding_data`: misma verificación de fallback
- Watchlist vacía al arrancar — verificar que `DEFAULT_WATCHLIST` en `config.py` tenga tokens que actualmente estén listados y activos en Binance Spot (no solo Futures)
- Tokens en `DEFAULT_WATCHLIST` que puedan estar delistados (ej: FTTUSDT)

### 4. Problemas de inicialización
- `_load_all_historical` se llama en `start()` pero los stores pueden no existir aún si `_refresh_top_gainers` falló
- `PhaseDetector` instanciado por símbolo en `_analyze_inner` — verificar que no se acumulen indefinidamente en `self._phase_detectors` para símbolos que salen de la watchlist
- `Dashboard` iniciado con `await self.dashboard.start()` — verificar que no bloquee si la terminal no soporta Rich

### 5. Problemas de rendimiento
- El sentinel se dispara ~10 veces/segundo por símbolo × N símbolos en watchlist. Con 50 símbolos = 500 calls/s. Verificar que el cooldown de 5s funcione correctamente y no acumule tasks pendientes
- `asyncio.gather` en `_load_all_historical` sin límite de concurrencia — con 50 símbolos lanza 100 requests simultáneos (50 símbolos × 2 intervalos). Añadir semáforo si es necesario
- `store.orderbook_history` tiene maxlen=120. Verificar que `_sentinel_check` con `snaps[-4]` no falle cuando hay menos de 4 snapshots

### 6. Problemas de integración entre módulos
- `pattern_scorer.py` recibe `OnchainData` y `SocialData` — verificar que los campos usados en el scoring existan en los dataclasses aunque los datos reales sean placeholder
- `momentum_classifier.py`: verificar que `classify_movement` no retorne None en ningún path de código
- `exit_manager.py`: verificar que `on_price_update` maneje correctamente el caso de posición cerrada (doble cierre)
- `short_executor.py`: verificar que en modo DETECTION_ONLY no haga ninguna llamada a la API de órdenes

### 7. Problemas de persistencia
- `log_analysis` usa `aiosqlite` — verificar que la DB no se corrompa si dos tasks intentan escribir simultáneamente
- `DB_PATH = "pd_detector.db"` es una ruta relativa — puede crearse en el directorio desde donde se ejecuta el script en lugar de donde está `main.py`

---

## Proceso de corrección

Para cada error encontrado:

1. **Describe el error**: qué archivo, qué línea, qué puede salir mal
2. **Clasifica la severidad**: CRÍTICO / MEDIO / BAJO
3. **Propón la corrección** con el código exacto
4. **Aplica la corrección** editando el archivo directamente

Después de corregir todos los errores:

5. **Verifica la coherencia** entre módulos: que los campos que `pattern_scorer` espera existan en los resultados que le pasan `volume_forensics`, `orderbook_analyzer`, `phase_detector` y `momentum_classifier`
6. **Verifica los umbrales** en `config.py`: que los valores de IGNITION, PUMP, DISTRIBUTION y DUMP tengan una progresión lógica y no se solapen de forma que ninguna fase sea alcanzable
7. **Confirma** que el fallback `requests` en `fetcher.py` cubre todos los métodos que hacen llamadas REST, no solo `_fetch_klines`

---

## Resultado esperado

Al terminar, el bot debe:
- Arrancar sin errores desde `python main.py` ejecutado desde la carpeta `crypto_pd_detector/`
- Cargar histórico de klines en los primeros segundos (sin esperar 30 minutos de WebSocket)
- Mostrar la tabla del dashboard con datos reales tras el primer minuto de operación
- No lanzar excepciones no capturadas durante operación normal
- Funcionar en modo DETECTION_ONLY=true sin tocar la API de órdenes
