# BUILD_DIAGNOSTICS_PANEL — Módulo de diagnóstico en tiempo real

## INSTRUCCION PARA CLAUDE — MODO AUTO-ITERATIVO

Este prompt se auto-ejecuta. Al terminar cada pasada:
  1. Verifica que el módulo funciona correctamente (segunda lectura de los archivos modificados)
  2. Si hay errores, bugs o partes incompletas → corrígelos y vuelve a verificar
  3. Repite hasta que el objetivo esté completamente alcanzado
  4. Solo termina cuando `diagnostics.py` esté completo, integrado y sin errores

Objetivo de parada: el panel [0] se muestra en pantalla con datos reales,
captura errores de todos los módulos, y la tecla `0` lo activa en live_mode.py.

---

## CONTEXTO DEL SISTEMA

El bot ya tiene 6 vistas en el display Rich de live_mode.py (teclas 1-6).
El display loop está en `run_live_display()` en `scanner/live_mode.py`.
El estado compartido es `LiveRankingState` (variable global `state`).
El teclado escucha en `keyboard_listener_thread()`.

Archivos clave:
```
scanner/live_mode.py          <- display loop, LiveRankingState, 6 vistas actuales
trading/paper_trader.py       <- trades: open/close, process_signal, _check_trade
trading/risk_engine.py        <- evaluate_entry, circuit breakers, filtros 1-15
scanner/momentum_scanner.py   <- analyze_symbol, señales, scores
trading/stats_engine.py       <- quality_score, métricas
analysis/jenkins_parabolic.py <- fuerza_v, Jenkins Direct entries
data/binance_connector.py     <- connect(), API calls
```

Sistema de display:
- `state.current_view` (int 1-6) controla qué panel se muestra
- `keyboard_listener_thread` escucha teclas y actualiza `state.current_view`
- En el display loop, cada `view` tiene su bloque `elif view == N:`
- `build_status_bar_with_view(state)` muestra los indicadores de vista
- Tecla `Q` para salir, teclas `1-6` para cambiar vista
- Todo se renderiza con Rich `Live` a 1 FPS

---

## OBJETIVO

Crear el archivo `scanner/diagnostics.py` que implementa:
  1. `DiagnosticsCollector` — colector thread-safe de todos los eventos del bot
  2. `build_diag_panel(state)` — panel Rich para vista [0]
  3. Integrar en `live_mode.py` como vista `0` (tecla `0`)

---

## ESPECIFICACIONES DEL MODULO

### Archivo a crear: `scanner/diagnostics.py`

```python
"""
diagnostics.py — Panel de diagnóstico en tiempo real [0]
=========================================================
Captura en tiempo real TODOS los eventos del bot:
  - Errores y excepciones en cualquier módulo o thread
  - Señales rechazadas y la razón exacta
  - Circuit breakers activados
  - Desconexión entre módulos (df=None, precio no encontrado, etc.)
  - Anomalías de lógica (trailing > SL, RR rechazado, etc.)
  - Latencia de threads y API
  - Estado de salud del bot en cada ciclo

Vista: tecla 0 en el live mode
"""
```

#### Clase DiagEvent (dataclass)

Cada evento tiene estos campos:
```python
@dataclass
class DiagEvent:
    ts        : float          # time.time()
    level     : str            # "ERROR" | "WARN" | "INFO" | "LOGIC" | "API" | "TRADE"
    module    : str            # nombre del módulo origen (ej: "risk_engine", "paper_trader")
    category  : str            # categoría: "FILTER" | "CIRCUIT" | "API" | "THREAD" | "LOGIC" | "TRADE"
    msg       : str            # mensaje legible
    detail    : str = ""       # detalle adicional (símbolo, valor, etc.)
    count     : int = 1        # si se repite, incrementar count en lugar de duplicar
```

#### Clase DiagnosticsCollector

```python
class DiagnosticsCollector:
    """
    Singleton thread-safe. Se instancia una sola vez al importar el módulo.
    Todos los módulos pueden llamar diag.add(...) sin importar orden.
    """
    MAX_EVENTS = 200   # máximo de eventos en memoria (FIFO)

    def __init__(self):
        self._events: deque = deque(maxlen=self.MAX_EVENTS)
        self._lock   = threading.Lock()
        self._counts: dict = {}    # {msg_key: count} para deduplicar
        self._health = {
            "price_thread_last" : 0.0,   # último timestamp del price_updater
            "top20_thread_last" : 0.0,   # último timestamp del top20_rescan
            "full_thread_last"  : 0.0,   # último timestamp del full_rescan
            "api_errors_1h"     : 0,     # errores de API en la última hora
            "signals_rejected"  : 0,     # señales rechazadas en sesión
            "signals_approved"  : 0,     # señales aprobadas en sesión
            "circuit_breaks"    : 0,     # veces que se activó un circuit breaker
        }

    def add(self, level: str, module: str, category: str, msg: str, detail: str = ""):
        """
        Añade un evento al colector. Thread-safe.
        Deduplica eventos repetidos (incrementa count en vez de duplicar).
        """

    def add_rejection(self, symbol: str, reason: str, signal: str = ""):
        """Atajo para señales rechazadas por risk_engine."""

    def add_api_error(self, module: str, error: str):
        """Atajo para errores de API (429, timeout, connection)."""

    def add_circuit_break(self, reason: str, hours: float):
        """Atajo para circuit breakers activados."""

    def add_trade_event(self, symbol: str, event: str, detail: str = ""):
        """Atajo para eventos de trades (apertura, cierre, SL, TP)."""

    def heartbeat(self, thread_name: str):
        """Llamar al inicio de cada ciclo del thread para monitorear latencia."""

    def get_events(self, level_filter: str = None, max_n: int = 50) -> list:
        """Retorna los últimos N eventos, opcionalmente filtrados por level."""

    def get_health(self) -> dict:
        """Retorna el diccionario de métricas de salud del bot."""

    def install_logging_handler(self):
        """
        Intercepta el root logger de Python para capturar TODOS los WARNING/ERROR
        de todos los módulos automáticamente sin modificar cada módulo.
        Instala un logging.Handler custom que llama self.add() con cada record.
        """

    def install_thread_excepthook(self):
        """
        Instala threading.excepthook para capturar excepciones no manejadas
        en cualquier thread daemon del bot.
        """


# Instancia global — importar con: from scanner.diagnostics import diag
diag = DiagnosticsCollector()
```

---

### Función `build_diag_panel(state)` — Panel Rich para vista [0]

El panel debe mostrar TRES secciones horizontales:

```
╔══════════════════════════════════════════════════════════════════════════════╗
║  [0] DIAGNÓSTICO EN TIEMPO REAL                            [tecla 0]        ║
╠══════════════════ SALUD DEL BOT ═════════════════════════════════════════════╣
║  Price thread:  OK (3s)    │  Top20: OK (58s)   │  Full: OK (4m12s)         ║
║  Señales: ✓ 3 aprobadas  │  ✗ 47 rechazadas   │  ⚡ 0 circuit breaks       ║
║  API errors 1h: 2          │  Trades abiertos: 5 │  Capital: $1,024.30       ║
╠══════════════════ ERRORES RECIENTES (últimos 50) ════════════════════════════╣
║  14:32:01  [ERROR]  risk_engine    FILTER    var24h 13.2% > 12.0% MAX_LONG  ║
║  14:31:58  [WARN ]  risk_engine    FILTER    Funding 0.12% > 0.10% MAX_LONG ║
║  14:31:55  [LOGIC]  paper_trader   TRADE     SL hit: BTC/USDT:USDT @ $94,2  ║
║  14:31:30  [API  ]  binance        API       Rate limit 429 — waited 2.0s   ║
║  14:30:15  [WARN ]  risk_engine    CIRCUIT   3 losses consecutivas → pausa  ║
║  14:29:50  [ERROR]  price_updater  THREAD    Symbol AT/USDT:USDT sin precio ║
║  14:29:20  [LOGIC]  risk_engine    FILTER    RR 1.0x < 1.5x EXTREME regime  ║
║  14:28:45  [LOGIC]  risk_engine    FILTER    MomDir LATERAL ≠ ACELERANDO    ║
║  ...                                                                          ║
╠══════════════════ FILTROS MÁS RECHAZADOS (sesión) ══════════════════════════╣
║  1. MomDir inválido para LONG      : 23 rechazos                             ║
║  2. var24h > 12% MAX_LONG          : 18 rechazos                             ║
║  3. Jens Score < 40                : 11 rechazos                             ║
║  4. Streak < 2                     :  8 rechazos                             ║
║  5. Funding rate > MAX             :  5 rechazos                             ║
╚══════════════════════════════════════════════════════════════════════════════╝
```

**Reglas de color por nivel:**
- `ERROR`   → `bold red`
- `WARN`    → `yellow`
- `LOGIC`   → `bright_cyan`    (anomalías de lógica interna)
- `API`     → `magenta`        (errores de red/exchange)
- `TRADE`   → `bright_white`   (eventos de trades)
- `INFO`    → `dim`

**Sección SALUD DEL BOT:**
- Si un thread no dio heartbeat en > 2x su intervalo esperado → color rojo
- Si `api_errors_1h > 10` → color amarillo
- Si `circuit_breaks > 0` → color rojo
- Si `signals_rejected / (signals_rejected + signals_approved) > 0.90` → color amarillo (embudo muy estricto)

**Sección ERRORES:**
- Lista FIFO de los últimos 50 eventos
- Eventos repetidos: mostrar `(×N)` en lugar de duplicar líneas
- Cada línea: `HH:MM:SS  [LEVEL]  modulo  categoria  mensaje  detalle`
- Si `detail` no está vacío, mostrarlo en dim después del mensaje

**Sección FILTROS MÁS RECHAZADOS:**
- Contador de rechazos por razón (parsear `reason` de `add_rejection`)
- Top 5 razones más frecuentes en la sesión actual
- Actualizar en tiempo real

---

## COMO INTERCEPTAR ERRORES SIN MODIFICAR CADA MÓDULO

### Método 1 — logging.Handler (PREFERIDO — cero modificaciones)

```python
class _DiagHandler(logging.Handler):
    def __init__(self, collector: DiagnosticsCollector):
        super().__init__()
        self._col = collector

    def emit(self, record: logging.LogRecord):
        if record.levelno < logging.WARNING:
            return   # solo WARNING y superior

        # Mapear level
        if record.levelno >= logging.ERROR:
            level = "ERROR"
        else:
            level = "WARN"

        # Módulo origen desde el nombre del logger
        module = record.name.split(".")[-1] if record.name else "unknown"

        # Categoría por palabras clave
        msg = record.getMessage()
        if any(k in msg for k in ("429", "rate limit", "timeout", "connection")):
            cat = "API"
        elif any(k in msg for k in ("rechaz", "reject", "Senal no", "filtro")):
            cat = "FILTER"
        elif any(k in msg for k in ("pausa", "circuit", "drawdown", "perdida")):
            cat = "CIRCUIT"
        elif any(k in msg for k in ("thread", "Thread", "daemon")):
            cat = "THREAD"
        else:
            cat = "LOGIC"

        self._col.add(level, module, cat, msg[:120])

def install_logging_handler(self):
    handler = _DiagHandler(self)
    handler.setLevel(logging.WARNING)
    logging.getLogger().addHandler(handler)   # root logger — captura todo
```

### Método 2 — threading.excepthook

```python
def install_thread_excepthook(self):
    _original = getattr(threading, "excepthook", None)

    def _hook(args):
        tb = "".join(traceback.format_exception(
            args.exc_type, args.exc_value, args.exc_traceback
        ))
        thread_name = args.thread.name if args.thread else "unknown"
        self.add(
            "ERROR", thread_name, "THREAD",
            f"Thread crash: {args.exc_type.__name__}: {args.exc_value}",
            detail=tb[-200:]   # últimas 200 chars del traceback
        )
        if _original:
            _original(args)

    threading.excepthook = _hook
```

---

## INTEGRACION EN live_mode.py

### Paso 1 — Import al inicio del archivo

```python
# Al inicio de live_mode.py, junto con los otros imports:
try:
    from scanner.diagnostics import diag as _diag
    _diag.install_logging_handler()
    _diag.install_thread_excepthook()
    _DIAG_AVAILABLE = True
except Exception:
    _DIAG_AVAILABLE = False
    _diag = None
```

### Paso 2 — Heartbeat en cada thread

Al inicio del bucle while de cada thread, añadir una línea:
```python
# En price_updater_thread, top20_rescan_thread, full_rescan_thread:
if _diag: _diag.heartbeat("price_updater")   # o el nombre del thread
```

### Paso 3 — Capturar rechazos de señales

En `paper_trader.py` en `process_signal()`, donde ya se guarda `self.rejected`:
```python
# Después de: self.rejected.append({...})
try:
    from scanner.diagnostics import diag as _d
    _d.add_rejection(symbol, eval_r["reason"], scanner_row.get("signal", ""))
except Exception:
    pass
```

### Paso 4 — Capturar circuit breakers

En `risk_engine.py` en `_pause()`:
```python
def _pause(self, reason: str, hours: float) -> None:
    self.trading_paused = True
    self.pause_reason   = reason
    self.pause_until_ts = time.time() + hours * 3600
    try:
        from scanner.diagnostics import diag as _d
        _d.add_circuit_break(reason, hours)
    except Exception:
        pass
```

### Paso 5 — Capturar eventos de trades

En `paper_trader.py` en `_close()`, justo antes del return:
```python
try:
    from scanner.diagnostics import diag as _d
    _d.add_trade_event(t.symbol, t.exit_reason or "CLOSE",
                       f"pnl={t.pnl_pct:+.2f}% @ {t.exit_price}")
except Exception:
    pass
```

### Paso 6 — Vista [0] en el display loop

En el `run_live_display()`, en el `while not stop_event.is_set():` loop:

```python
# NUEVO: Vista 0 — Diagnóstico en tiempo real
elif view == 0:
    if _DIAG_AVAILABLE:
        from scanner.diagnostics import build_diag_panel
        sections.append(Layout(build_diag_panel(state), name="diag"))
    else:
        sections.append(Layout(
            Panel(
                "[dim]  Módulo de diagnóstico no disponible.\n"
                "  Asegúrate de que scanner/diagnostics.py existe.[/dim]",
                title="[bold red][0] DIAGNÓSTICO[/]",
                border_style="red",
            ),
            name="diag_placeholder",
        ))
```

Insertar ANTES del bloque `if view == 1:` (o como primer `if`, cambiando el `if view == 1:` a `elif view == 1:`).

### Paso 7 — Habilitar tecla `0` en keyboard_listener_thread

En `keyboard_listener_thread()`, donde se procesa la tecla:
```python
# Cambiar el if actual:
if ch in ("1", "2", "3", "4", "5", "6"):
    s.current_view = int(ch)
# Por:
if ch in ("0", "1", "2", "3", "4", "5", "6"):
    s.current_view = int(ch)
```

### Paso 8 — Añadir "[0]DIAG" al build_status_bar_with_view

En `build_status_bar_with_view()`, añadir la vista 0 al dict `_VIEWS`:
```python
_VIEWS = {
    0: ("[bold red][0]DIAG[/]",              "[dim][0]diag[/]"),   # NUEVO
    1: ("[bold cyan][1]TRADING[/]",           "[dim][1]trading[/]"),
    2: ("[bold magenta][2]P&D[/]",            "[dim][2]p&d[/]"),
    3: ("[bold green][3]PAPER[/]",            "[dim][3]paper[/]"),
    4: ("[bold bright_green][4]JENKINS[/]",   "[dim][4]jenkins[/]"),
    5: ("[bold yellow][5]ESTADÍSTICA[/]",     "[dim][5]stats[/]"),
    6: ("[bold bright_cyan][6]IA[/]",         "[dim][6]ia[/]"),
}
```

---

## DIMENSIONES DE CALIDAD DEL PANEL

Claude debe verificar estas dimensiones en cada pasada:

### Q1 — Completitud de captura
- ¿Todos los WARNING/ERROR de todos los módulos se capturan? (logging.Handler en root)
- ¿Los crashes de threads se capturan? (threading.excepthook)
- ¿Las señales rechazadas muestran la razón exacta y el símbolo?
- ¿Los circuit breakers se registran con cuántas horas de pausa?
- ¿Los trades (apertura, cierre, SL, TP) aparecen en tiempo real?

### Q2 — Calidad del display
- ¿El panel ocupa el 100% de la pantalla en vista [0]?
- ¿Los colores son consistentes (rojo=error, amarillo=warn, cyan=lógica)?
- ¿Los eventos repetidos muestran (×N) en lugar de N líneas duplicadas?
- ¿La sección de salud del bot muestra el estado de cada thread?
- ¿La sección de filtros rechazados muestra el top 5 con contadores?

### Q3 — Rendimiento
- ¿El módulo usa threading.Lock para todo acceso a _events?
- ¿El deque tiene maxlen para evitar uso infinito de RAM?
- ¿El install_logging_handler no duplica si se llama dos veces?
- ¿Las llamadas a diag.add() tienen try/except para no crashear el módulo origen?

### Q4 — Integración
- ¿La tecla `0` funciona en Windows (msvcrt) y Linux (termios)?
- ¿El import de diagnostics en live_mode es fail-safe (try/except)?
- ¿El heartbeat se llama al inicio de cada ciclo de cada thread?
- ¿build_diag_panel no lanza excepciones si diag está vacío?

### Q5 — Coherencia mostrada
- ¿El panel muestra la razón real del rechazo (no solo "rechazado")?
- ¿La sección de salud cambia de color cuando algo está mal?
- ¿Los tiempos mostrados son relativos (ej: "hace 3s") o absolutos (HH:MM:SS)?
  → Usar AMBOS: HH:MM:SS para el evento + "hace Xs" para el último heartbeat del thread
- ¿El panel se actualiza a 1 FPS junto con el resto del display?

---

## CRITERIOS DE COMPLETITUD (cuando terminar las iteraciones)

El objetivo está alcanzado cuando:

1. `scanner/diagnostics.py` existe y tiene < 400 líneas (conciso, sin over-engineering)
2. `DiagnosticsCollector` tiene todas las funciones especificadas
3. `build_diag_panel()` muestra las 3 secciones: salud, errores, filtros rechazados
4. `live_mode.py` tiene la vista [0] integrada
5. `live_mode.py` escucha la tecla `0`
6. `live_mode.py` muestra `[0]DIAG` en la barra de estado
7. `paper_trader.py` llama `diag.add_rejection()` en cada rechazo
8. `risk_engine.py` llama `diag.add_circuit_break()` en cada `_pause()`
9. `paper_trader.py` llama `diag.add_trade_event()` en cada `_close()`
10. Segunda pasada sobre todos los archivos modificados confirma que no hay errores

---

## FORMATO DE PROGRESO EN CADA PASADA

```
PASADA N — [descripcion de lo que se hizo]
  Archivos modificados: [lista]
  Criterios alcanzados: N/10
  Criterios pendientes: [lista de los que faltan]
  Proxima pasada: [que se hará]
```

Si `Criterios alcanzados: 10/10` → "OBJETIVO ALCANZADO — AUDITORIA COMPLETADA"
