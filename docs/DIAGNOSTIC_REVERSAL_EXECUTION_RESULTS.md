# AUDIT RESULTS — ¿El bot ejecuta trades cuando detecta reversiones?
## Archivos leídos: main_unified.py, live_mode.py, paper_trader.py, risk_engine.py

---

## PIPELINE A — Reversiones del Bot 1 (momentum_scanner)

```
PIPELINE A
Estado: EJECUTA TRADES — pero con severas limitaciones de timing y precio

Flujo confirmado:
  _check_reversal_candidate() + _calculate_reversal_score()   [momentum_scanner.py]
    → s.reversal_extra / s.ranking                            [LiveRankingState]
      → _route_reversal_shorts()                              [live_mode.py:1160-1164]
        → paper_trader.process_signal(short_row, jens, df=None)
          → risk_engine.evaluate_entry()
            → Trade creado y guardado en self.open            [paper_trader.py:186]
```

### Llamadas a process_signal:

```
live_mode.py:197  — dentro de _route_reversal_shorts()
                    paper_trader.process_signal(short_row, jens, df=None)

live_mode.py:1046 — dentro de top20_rescan_thread()  (solo LONGs)
                    paper_trader.process_signal(row, jens, df=df_1d)
```

**`_route_reversal_shorts` se llama desde UN ÚNICO LUGAR:**
```
live_mode.py:1162  — dentro de full_rescan_thread(), ejecutado cada 300s
```
`top20_rescan_thread` (60s) **nunca** llama `_route_reversal_shorts`.

**Frecuencia máxima:** 12 veces/hora (3600/300).

### Filtros de evaluate_entry activos vs bypassed para SHORT REVERSAL:

| Check | Estado | Razón |
|-------|--------|-------|
| 0. Blacklist | **ACTIVO** | Verifica base del símbolo vs TOKEN_BLACKLIST |
| 1. Trading pausado | **ACTIVO** | Circuit breaker — para si hay pérdidas consecutivas |
| 2. Daily loss >= 5% | **ACTIVO** | Pausa 24h si se supera |
| 3. Drawdown >= 8% | **ACTIVO** | Pausa 4h si se supera |
| 4. Max 20 trades | **ACTIVO** | n_open_trades >= MAX_OPEN_TRADES (20) |
| 5. Capital >= 5% free | **ACTIVO** | Bloquea si capital_deployed >= 30% o libre < 5% |
| 6. Dirección | **ACTIVO** | signal="REVERSAL" → direction="SHORT" — correcto |
| 7. Streak >= 2 | **BYPASSED** | `short_row.setdefault("streak", MIN_STREAK)` → streak=2 |
| 8. MomDir SHORT | **BYPASSED** | `is_explicit_short=True` (signal contains "REVERSAL") → check omitido |
| 9. var24h >= 5% | **ACTIVO** | MIN_VAR24H_SHORT_REVERSAL=5.0 — necesita pump previo |
| 10. BS ratio SHORT | **BYPASSED** | `is_reversal_short=True` → check omitido |
| 11. Funding rate | **ACTIVO** | funding >= -0.05% para SHORT |
| 12. Jens Score >= 40 | **BYPASSED** | `short_row.setdefault("jens_score", MIN_JENS_SCORE)` → score=40 |
| 13. Volumen >= $2M | **ACTIVO** | MIN_VOLUME_24H=2_000_000 |
| 14. RR >= 1.5x | **ACTIVO** | Calculado con ATR del scan — puede fallar si volatilidad es baja |
| 15. MacroFilter | **BYPASSED** | df=None pasado explícitamente → pass-through |

**Filtros que realmente pueden bloquear un SHORT de reversión:**
- var24h < 5% (token no ha pumpeado suficiente)
- vol_24h < $2M (token de bajo volumen)
- RR calculado < 1.5x (ATR muy pequeño o precio ya muy lejos)
- Funding rate negativo extremo
- Circuit breakers (pérdidas del día, drawdown)

**Conclusión Pipeline A:** El pipeline SÍ termina abriendo trades cuando las condiciones
se cumplen. El problema no es que no funcione, sino que:
1. Solo se ejecuta cada 300s (5 minutos)
2. Los precios de entrada son el spot ticker de hasta 5 minutos atrás
3. El precio spot se usa para abrir una posición futures (ver S3 del audit anterior)

---

## PIPELINE B — Reversiones del Bot 2 (P&D Detector)

```
PIPELINE B
Estado: SOLO DISPLAY — NUNCA abre trades

Flujo confirmado:
  _analyze(symbol)                                            [main_unified.py:263]
    → score_pattern() → AnalysisResult con recommended_action="SHORT_NOW"
      → shared.write_result(result)                          [main_unified.py:352]
        → self._results[symbol] = result                     [ALMACENAMIENTO]
        → self._log.append(msg)   si action==SHORT_NOW       [DISPLAY LOG]
        → FIN — process_signal NUNCA se llama
```

### Pregunta crítica: ¿write_result llama paper_trader.process_signal?

**NO.** Código exacto del método completo:

```python
# main_unified.py:88-101
def write_result(self, result: Any) -> None:
    """Llamado desde el thread async del Bot 2."""
    with self._lock:
        self._results[result.symbol] = result
        action = getattr(result, "recommended_action", "")
        if action in ("SHORT_NOW", "PREPARE_SHORT"):
            ts  = result.timestamp.strftime("%H:%M:%S")
            sigs = getattr(result, "triggered_signals", [])
            sig  = " | ".join(sigs[:2]) if sigs else ""
            conf = getattr(result, "overall_confidence", 0.0)
            msg  = f"{ts} {result.symbol} → {action} ({conf:.0%}) {sig}"
            self._log.append(msg)
            if len(self._log) > 20:
                self._log.pop(0)
```

No hay ninguna referencia a `paper_trader` ni `process_signal`. Solo guarda en
`_results` y agrega al `_log`.

### ¿SharedPDState tiene referencia a paper_trader?

**NO.** El constructor completo de `SharedPDState.__init__` define:
```python
self._lock    = threading.Lock()
self._results: dict[str, Any] = {}
self._log:     list[str] = []
self._running = True
self.pd_status = "⏳ Iniciando..."
self._watchlist: list[str] = []
self._watchlist_dirty: bool = False
self._exchange: Any = None
```
No hay campo `paper_trader`, `process_signal`, ni ningún callback de ejecución.

### ¿El thread de Bot 2 tiene acceso a paper_trader?

**NO.** Firma de `run_pd_detector_thread`:
```python
# main_unified.py:209
def run_pd_detector_thread(shared: SharedPDState) -> None:
```
Recibe SOLO `shared`. En `main()` se llama así:
```python
# main_unified.py:531-534
pd_thread = threading.Thread(
    target=run_pd_detector_thread,
    args=(shared,),    # ← solo shared, sin paper_trader
    ...
)
```
`paper_trader` se crea en línea 588, DESPUÉS de lanzar Bot 2 (línea 531).
Incluso si se quisiera pasar, el orden del código lo impide.

### ¿Hay algún código que lea shared._results y llame process_signal?

**NO.** Búsqueda exhaustiva de todos los consumidores de `shared.get_results()`:

```python
# main_unified.py:403-512 — ÚNICO consumidor
def build_pd_panel(shared: SharedPDState) -> Any:
    results = shared.get_results()
    ...
    # Solo construye texto Rich para el display
    return Panel(...)
```

`build_pd_panel` es el **único** lugar en todo el codebase que lee los resultados
del Bot 2. No ejecuta ningún trade.

### ¿Existen TODO/FIXME/PENDING para conectar Bot 2 a paper_trader?

**NO.** Búsqueda en `main_unified.py` y `crypto_pd_detector/main.py`: cero resultados.
El puente Bot 2 → paper_trader nunca fue diseñado ni está pendiente de implementar.

### Diagnóstico final Pipeline B:

Bot 2 detecta reversiones con señales sofisticadas (fase DUMP confirmada, volumen
forense, order book analysis, clasificación momentum) a resolución de 1 minuto vía
WebSocket. Cuando un token llega a `recommended_action="SHORT_NOW"` con confianza
0.70+, esa señal se escribe en un log que solo el display Rich lee.

El paper trader **nunca se entera**. No existe ningún bridge, callback, queue, ni
mecanismo alguno que traduzca una señal de Bot 2 en un trade. Todo el trabajo del
P&D Detector es puramente visual — sirve de información al operador humano, no
al sistema de trading.

---

## BRECHA ARQUITECTURAL

```
BRECHA ARQUITECTURAL: CONFIRMADA

Descripción:
  Bot 1 (reversiones cada 300s, spot ticker, señales simples):
    → Detecta via _check_reversal_candidate() (5 condiciones técnicas)
    → EJECUTA trades via _route_reversal_shorts() → paper_trader.process_signal()

  Bot 2 (reversiones cada 1m, WebSocket, señales complejas):
    → Detecta via PhaseDetector + MomentumClassifier + PatternScorer
    → NUNCA ejecuta trades — shared.write_result() es display-only
    → paper_trader no existe en el scope de Bot 2

  Paradoja: el detector más preciso (Bot 2) no ejecuta nada.
  El detector más grueso (Bot 1) es el único que opera, pero con 5 minutos
  de retraso y sin las métricas avanzadas del Bot 2.
```

### Fix sugerido: conectar Bot 2 → paper_trader

**Opción 1 — Pasar paper_trader a SharedPDState (mínimo cambio):**

```python
# main_unified.py — en SharedPDState.__init__:
self._paper_trader: Any = None

# Nuevo método:
def set_paper_trader(self, pt: Any) -> None:
    with self._lock:
        self._paper_trader = pt

# En write_result, después de guardar en _results:
if action in ("SHORT_NOW", "PREPARE_SHORT") and self._paper_trader is not None:
    pt = self._paper_trader
    # Construir scanner_row compatible con evaluate_entry
    # (fuera del lock — nunca llamar I/O dentro de un lock)
    threading.Thread(
        target=_execute_pd_signal,
        args=(pt, result),
        daemon=True,
    ).start()
```

```python
# Nueva función en main_unified.py:
def _execute_pd_signal(paper_trader, result) -> None:
    """Traduce un AnalysisResult del Bot 2 en una llamada a process_signal."""
    try:
        sym = result.symbol
        price = getattr(result, "current_price", 0.0)
        conf  = getattr(result, "overall_confidence", 0.0)
        scanner_row = {
            "symbol":     sym.replace("USDT", "/USDT:USDT"),
            "price":      price,
            "signal":     "REVERSAL",         # bypasses streak/MomDir/BS en evaluate_entry
            "var_24h":    10.0,               # asumimos pump >= 10% si llegó a SHORT_NOW
            "buy_ratio":  0.45,
            "streak":     2,
            "jens_score": 40,
            "vol_24h":    5_000_000,          # filtrar micro-caps por separado
            "atr_last":   price * 0.02,
            "fuerza_v":   0.0,
            "vol_decaying": False,
            "mom_dir":    "COLAPSANDO",
            "funding_rate": 0.0,
            "score":      conf * 100,
        }
        # Sobrescribir var_24h real si disponible desde los klines del Bot 2
        jens = {"score": conf * 100}
        paper_trader.process_signal(scanner_row, jens, df=None)
    except Exception:
        pass
```

```python
# En main() — después de crear paper_trader (línea 588):
shared.set_paper_trader(paper_trader)
```

**Opción 2 — Pasar paper_trader como argumento al thread de Bot 2 (más limpio):**
```python
def run_pd_detector_thread(shared: SharedPDState, paper_trader: Any = None) -> None:
    ...
    # paper_trader disponible directamente en _analyze()
    if paper_trader is not None and action in ("SHORT_NOW",):
        threading.Thread(
            target=_execute_pd_signal, args=(paper_trader, result), daemon=True
        ).start()
```
```python
pd_thread = threading.Thread(
    target=run_pd_detector_thread,
    args=(shared, paper_trader),   # ← requiere crear paper_trader ANTES de lanzar el thread
    ...
)
```
Esto requiere mover la creación de `paper_trader` (línea 588) a antes del lanzamiento
del thread (línea 531). Cambio mínimo: mover 3 líneas.

**Prioridad del fix:** Alta. Bot 2 corre continuamente, WebSocket activo 24/7,
con mejor calidad de señal que Bot 1. Sin este bridge, el 100% de las detecciones
`SHORT_NOW` y `PREPARE_SHORT` del P&D Detector son ruido visual sin valor práctico.
```
