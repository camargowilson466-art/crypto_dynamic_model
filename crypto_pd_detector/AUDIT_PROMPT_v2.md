# AUDIT PROMPT v2 — Dashboard & Display Fixes
# Crypto P&D Detector — crypto_pd_detector/

## Rol
Eres un ingeniero senior de Python especializado en Rich (terminal UI) y sistemas de trading
algorítmico asíncrono. Tu tarea es diagnosticar y corregir tres problemas concretos de
visualización en el dashboard del bot **crypto_pd_detector**.

El bot corre desde `main.py` con `asyncio.run(main())`.
Ruta del proyecto: `C:\Users\camar\Documents\Bots\Antes del Momentum\bot ecuacion\crypto_dynamic_model\crypto_pd_detector`

---

## Los tres problemas a resolver

### PROBLEMA 1 — Panel "ACTIVE POSITIONS" siempre vacío

**Síntoma:** El panel muestra siempre "No active positions" aunque el log muestra señales
SHORT_NOW.

**Causa raíz ya identificada** (verificar antes de tocar):
En `main.py`, método `_analyze_inner()`, hay dos ramas de ejecución:

```python
if not config.DETECTION_ONLY and self.short_exec:
    # Esta rama SÍ llama a short_executor y registra la posición en el dashboard
    pos = await self.short_exec.execute_short(result)
    if pos:
        self.exit_mgr.register(pos)
        self.dashboard.update_position(...)   # ← dashboard se actualiza

elif config.DETECTION_ONLY and result.recommended_action == "SHORT_NOW":
    # Esta rama SOLO loggea — NUNCA llama a update_position()
    logger.info("[SIMULATED] Would enter short on %s @ %.6f", symbol, current_price)
    # ← aquí falta registrar la posición simulada
```

**Lo que hay que hacer:**
En la rama `elif config.DETECTION_ONLY`, cuando `passed=True` y la acción es `SHORT_NOW`,
crear un `ShortPosition` simulado, registrarlo en `self.exit_mgr` y llamar a
`self.dashboard.update_position()` igual que en la rama de trading real.

**Archivos a leer primero:**
1. `main.py` — método `_analyze_inner()` completo
2. `execution/short_executor.py` — dataclass `ShortPosition` y cómo se construye
3. `execution/exit_manager.py` — método `register()`
4. `monitoring/dashboard.py` — método `update_position()`

**Restricciones:**
- La posición simulada NO debe llamar a ningún endpoint de Binance
- El `order_id` debe llevar prefijo `"SIM_"` para distinguirlo de órdenes reales
- `position_size_usd` debe calcularse igual que en el executor: `capital * size_pct`
- Después de registrar, llamar `self.risk.on_position_opened()` igual que en modo live

---

### PROBLEMA 2 — No se puede hacer scroll / paneles inferiores invisibles

**Síntoma:** Los paneles "ACTIVE POSITIONS" y "LAST SIGNALS" quedan cortados o invisibles
porque la Watchlist ocupa toda la pantalla. No hay forma de hacer scroll.

**Causa raíz ya identificada** (verificar antes de tocar):
En `monitoring/dashboard.py`, método `_render()`:

```python
layout.split_column(
    Layout(self._render_header(),   size=3),
    Layout(self._render_watchlist(), size=min(len(self._results) + 4, 20)),  # ← crece con los datos
    Layout(self._render_positions(), size=8),
    Layout(self._render_log(),       size=10),
)
```

Dos problemas:
1. `screen=True` en `Live(...)` captura toda la terminal y **desactiva completamente el scroll**
2. El tamaño total fijo (3 + hasta 20 + 8 + 10 = 41 líneas) excede la mayoría de terminales
   cuando hay más de 15 símbolos en la watchlist

**Lo que hay que hacer:**

A) Cambiar `screen=True` → `screen=False` en `Live(...)`. Esto permite scroll normal en la
   terminal. El tradeoff es que el display ya no borra la pantalla limpiamente, pero el
   contenido queda visible y desplazable.

B) Rediseñar `_render()` para que el layout se adapte dinámicamente al tamaño de la terminal:
   - Usar `self._console.size` para obtener `(width, height)` disponibles
   - Limitar la Watchlist a `max(5, height - 25)` filas para dejar espacio a los otros paneles
   - Si hay más símbolos que filas disponibles, mostrar solo los más relevantes
     (los de menor `pd_score`, es decir los más sospechosos)

C) Agregar al pie del panel Watchlist un contador del tipo `[mostrando 10 de 23 símbolos]`
   cuando la lista está truncada por espacio.

**Archivos a leer primero:**
1. `monitoring/dashboard.py` — métodos `start()` y `_render()` completos
2. `config.py` — constante `DASHBOARD_REFRESH_SECONDS`

---

### PROBLEMA 3 — Columnas TYPE, CONF y ACTION casi siempre vacías o sin información útil

**Síntoma:** La columna TYPE muestra "UNKNOWN" para casi todos los símbolos, CONF muestra
valores muy bajos (<30%), y ACTION muestra siempre "WATCH".

**Causa raíz ya identificada** (verificar antes de tocar):

**3a — TYPE siempre UNKNOWN:**
En `analysis/momentum_classifier.py`, función `classify_movement()`, la señal
`no_verifiable_news` **siempre** suma -20 puntos porque el módulo social es un stub:

```python
if not social.verified_news_found:   # siempre True — RSS no devuelve nada útil
    score += pd_weights["no_verifiable_news"]   # -20 siempre
```

Con -20 de base (entre el umbral P&D=-30 y GENUINE=+40), casi todos los tokens quedan
en la zona UNKNOWN. El clasificador nunca puede emitir `PUMP_AND_DUMP` a menos que
haya otros 10+ puntos adicionales negativos.

**3b — CONF siempre bajo:**
En `classify_movement()`:
```python
confidence = float(min(abs_score / 80.0, 1.0))
```
Con score=-20 → confidence=0.25. Con score=-35 → confidence=0.44.
El denominador 80.0 es demasiado alto dado el rango efectivo de scores.

**3c — ACTION siempre WATCH:**
En `pattern_scorer.py`, `_determine_action()`, si `movement_type == UNKNOWN`
ninguna condición coincide y siempre retorna `("WATCH", None, None, None, None, None)`.
Esto es correcto por diseño, pero consecuencia de que TYPE nunca llega a P&D.

**Lo que hay que hacer:**

A) En `analysis/momentum_classifier.py`:
   - La señal `no_verifiable_news` (-20) solo debe aplicar cuando hay evidencia activa de
     que se buscó y no se encontró nada. Como el módulo social es stub, esta señal debe
     tener peso reducido o solo activarse cuando `social.data_available=True`.
   - Ajustar: `if not social.verified_news_found and social.data_available:`
   - Esto evita penalizar con -20 cuando simplemente no tenemos datos sociales.

B) Ajustar el denominador de confidence de `80.0` a `50.0` para que los scores habituales
   (-30 a -50) produzcan valores de confianza más razonables (60%-100%).

C) En `pattern_scorer.py`, añadir acción `"WATCH_PD"` (o simplemente mejorar el label)
   para los tokens con `movement_type == UNKNOWN` pero con `phase == DISTRIBUTION` o
   `phase == DUMP` y `overall_confidence > 0.4`. Así el panel muestra algo más útil que
   un WATCH genérico.

D) Agregar al panel Watchlist **2 columnas adicionales** que siempre tienen datos
   (no dependen del clasificador):
   - `PHASE CONF`: confianza de la fase (`phase_result.confidence * 100` → ej. "72%")
   - `VOL`: spike ratio del volumen (`vol_forensics_score`) como indicador visual

   Para implementar esto necesitarás añadir `phase_confidence` (ya existe en `AnalysisResult`)
   y `volume_forensics_score` (ya existe) al render de la tabla.

**Archivos a leer primero:**
1. `analysis/momentum_classifier.py` — función `classify_movement()` completa
2. `analysis/pattern_scorer.py` — función `_determine_action()` y dataclass `AnalysisResult`
3. `monitoring/dashboard.py` — método `_render_watchlist()` y definición de columnas
4. `data/social.py` — dataclass `SocialData` para confirmar que `data_available=True` siempre

---

## Proceso de trabajo

Para cada problema:

1. **Lee los archivos indicados** antes de hacer cualquier cambio
2. **Confirma la causa raíz** — verifica que el código hace exactamente lo que se describe
   arriba (puede haber variado si ya se aplicaron otros fixes)
3. **Aplica la corrección** editando el archivo directamente
4. **Verifica que no rompe otros módulos** — revisa las llamadas a las funciones modificadas

**Orden recomendado:** Problema 3 primero (más impacto visual inmediato), luego Problema 2
(layout), luego Problema 1 (positions).

---

## Restricciones

- NO modificar la lógica de detección P&D (thresholds de phase_detector, volume_forensics,
  orderbook_analyzer) — solo la capa de presentación y clasificación superficial
- NO agregar dependencias nuevas (solo stdlib, rich, y las ya instaladas)
- El bot debe seguir funcionando en modo `DETECTION_ONLY=true`
- Mantener compatibilidad con `main_unified.py` que importa `run_scanner` y usa
  `SharedPDState` para comunicarse con este bot

---

## Resultado esperado

Al terminar:
- Panel "ACTIVE POSITIONS" muestra posiciones simuladas cuando hay señales SHORT_NOW
- Los paneles "ACTIVE POSITIONS" y "LAST SIGNALS" son visibles sin necesidad de redimensionar
  la terminal
- La columna TYPE muestra "P&D", "ORGANIC" o "UNKNOWN" con distribución más realista
  (no el 95% UNKNOWN actual)
- La columna CONF muestra valores > 40% para tokens con actividad real
- La columna ACTION muestra al menos "PREPARE_SHORT" o "WATCH_PD" para tokens en fase
  DISTRIBUTION/DUMP aunque el clasificador diga UNKNOWN
