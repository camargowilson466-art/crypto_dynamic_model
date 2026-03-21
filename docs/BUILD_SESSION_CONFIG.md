# BUILD_SESSION_CONFIG — Configuración de sesión al arranque + estadísticas de ganadores

## INSTRUCCION PARA CLAUDE — MODO AUTO-ITERATIVO

Este prompt se auto-ejecuta. Al terminar cada pasada:
  1. Releer todos los archivos modificados para verificar que no hay errores
  2. Verificar cada criterio de completitud numerado al final
  3. Si algún criterio falla → corregir y hacer otra pasada
  4. Repetir hasta que TODOS los criterios estén en verde
  5. Reportar "OBJETIVO ALCANZADO" solo cuando criterios = 10/10

---

## CONTEXTO DEL SISTEMA

Archivos clave:
```
main_unified.py                  <- punto de entrada, línea 794: RiskEngine(capital=1000.0)
trading/risk_engine.py           <- MAX_OPEN_TRADES=20, MAX_CAPITAL_DEPLOYED=30.0 (constantes de módulo)
trading/paper_trader.py          <- PaperTrader, Trade dataclass, _close(), TradeLogger
trading/trade_logger.py          <- log_open(), log_close() → escribe paper_trades.csv
trading/stats_engine.py          <- run_stats_engine(), load_all_trades(), build_stats_panel()
scanner/live_mode.py             <- build_stats_panel(), vista [5] ESTADÍSTICA
```

Estado actual:
- `main_unified.py` línea 794: `risk_engine = RiskEngine(capital=1000.0)` — capital hardcodeado
- `risk_engine.py` línea 61: `MAX_OPEN_TRADES = 20` — máx trades simultáneos (módulo global)
- `risk_engine.py` línea 62: `MAX_CAPITAL_DEPLOYED = 30.0` — máx % capital desplegado
- El paper trader ya guarda todos los trades cerrados en `paper_trades.csv` via TradeLogger
- `stats_engine.py` ya procesa el CSV y calcula estadísticas globales
- La vista [5] del live mode ya muestra estadísticas pero de forma genérica

---

## TAREA 1 — Pantalla de configuración al arranque

### Archivo a crear: `scanner/session_config.py`

Mostrar una pantalla Rich interactiva ANTES de conectar a Binance.
Pedir dos valores al usuario y retornar un dict con la configuración.

```
╔══════════════════════════════════════════════════════════════════╗
║          CRYPTO ANALYZER — Configuración de sesión              ║
╚══════════════════════════════════════════════════════════════════╝

  Capital inicial de la cuenta (ficticio):
  ─────────────────────────────────────────
  Este es el dinero simulado que el bot usará como base de cálculo.
  El bot no ejecuta órdenes reales — solo mide rendimiento.

  > Ingresa capital en USDT [default: 1000]: _

  Trades simultáneos máximos:
  ────────────────────────────
  Cuántos trades puede tener abiertos al mismo tiempo.
  Con capital de $1,000 y posición de $100 por trade:
    • 3 trades → usa el 30% del capital ($300)
    • 5 trades → usa el 50% del capital ($500)
    • 10 trades → usa el 100% del capital ($1,000)

  > Ingresa número de trades simultáneos [default: 3]: _

  ┌─────────────────────────────────────────────────────┐
  │  Configuración elegida:                              │
  │    Capital    : $1,000.00 USDT                       │
  │    Max trades : 3 simultáneos                        │
  │    Por trade  : ~$100.00 (10% del capital)           │
  │    Capital max: $300.00 (30% desplegado)             │
  └─────────────────────────────────────────────────────┘

  ¿Confirmar? [Enter para continuar / Ctrl+C para cancelar]
```

**Especificaciones de `session_config.py`:**

```python
def ask_session_config() -> dict:
    """
    Muestra pantalla Rich interactiva y retorna:
    {
        "capital"        : float,   # USDT iniciales (ej: 1000.0)
        "max_trades"     : int,     # trades simultáneos (ej: 3)
        "capital_deployed_pct": float,  # = max_trades * 10.0 (cada trade = 10% capital)
        "position_pct"   : float,  # siempre 10.0 (MAX_POSITION_PCT)
    }
    """
```

**Reglas de validación:**
- Capital: mínimo $100, máximo $1,000,000. Si el usuario ingresa texto inválido → pedir de nuevo.
- Trades: mínimo 1, máximo 20. Si ingresa > 20 → avisar y usar 20.
- `capital_deployed_pct = max_trades * 10.0` — cada trade usa 10% del capital.
  Si max_trades=5 → capital_deployed_pct=50% (el 50% del capital puede estar en uso).
  Si max_trades=10 → capital_deployed_pct=100% (todo el capital puede estar desplegado).
- Mostrar siempre el resumen antes de confirmar.
- Soportar Enter vacío para usar el default.

---

## TAREA 2 — Aplicar configuración al RiskEngine en tiempo de ejecución

### Modificación en `main_unified.py`

En la función `main()`, antes de crear el `RiskEngine`, llamar a `ask_session_config()`.
Luego pasar los valores al motor de riesgo y parchear las constantes de módulo.

```python
# ANTES (hardcodeado):
risk_engine  = RiskEngine(capital=1000.0)

# DESPUÉS:
from scanner.session_config import ask_session_config
cfg = ask_session_config()

# Parchear constantes de módulo ANTES de crear RiskEngine
# (evaluate_entry las lee directamente como variables de módulo)
import trading.risk_engine as _re
_re.MAX_OPEN_TRADES      = cfg["max_trades"]
_re.MAX_CAPITAL_DEPLOYED = cfg["capital_deployed_pct"]

risk_engine  = RiskEngine(capital=cfg["capital"])
paper_trader = PaperTrader(risk_engine=risk_engine)
```

**Por qué parchear las constantes de módulo:**
`evaluate_entry()` en risk_engine.py usa `MAX_OPEN_TRADES` y `MAX_CAPITAL_DEPLOYED`
como variables de módulo directamente (no como `self.max_open_trades`).
Para cambiarlas en runtime sin modificar risk_engine.py, se asignan directamente
al módulo: `trading.risk_engine.MAX_OPEN_TRADES = N`.
Python lo permite porque las variables de módulo son atributos del objeto módulo.

---

## TAREA 3 — Guardar configuración de sesión en metadata

### En `scanner/session_config.py`, añadir `save_session_config(cfg)`

```python
SESSION_CONFIG_FILE = "data/session_config.json"

def save_session_config(cfg: dict) -> None:
    """Guarda la configuración elegida en JSON para referencia del stats engine."""
    import json, os
    from datetime import datetime, timezone
    os.makedirs("data", exist_ok=True)
    cfg_with_meta = {
        **cfg,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(SESSION_CONFIG_FILE, "w") as f:
        json.dump(cfg_with_meta, f, indent=2)
```

Llamar a `save_session_config(cfg)` justo después de `ask_session_config()` en `main_unified.py`.

---

## TAREA 4 — Capturar estadísticas detalladas de trades ganadores

### El problema actual

`paper_trades.csv` ya graba todos los trades via `TradeLogger`.
`stats_engine.py` ya calcula win_rate, MAE, MFE, etc.
PERO la vista [5] muestra estadísticas globales sin distinguir claramente
qué tipos de señal, qué jens_score, qué hora, qué régimen de volatilidad
producen los mejores resultados.

### Añadir a `stats_engine.py` — función `get_winner_stats(df)`

```python
def get_winner_stats(df: pd.DataFrame) -> dict:
    """
    Analiza exclusivamente los trades ganadores (pnl_pct > 0).
    Retorna dict con las características más comunes de los winners.

    Usado por build_stats_panel() para mostrar "perfil del trade ganador".
    """
    if df.empty:
        return {}

    winners = df[df["pnl_pct"] > 0].copy()
    if winners.empty:
        return {}

    result = {
        "n_winners"          : len(winners),
        "avg_pnl_pct"        : round(winners["pnl_pct"].mean(), 3),
        "avg_hold_hours"     : round(winners["hold_hours"].mean(), 2) if "hold_hours" in winners else 0,
        "avg_jens_score"     : round(winners["jens_score"].mean(), 1) if "jens_score" in winners else 0,
        "avg_quality_score"  : round(winners["quality_score"].mean(), 3) if "quality_score" in winners else 0,
        "best_exit_reason"   : "",
        "best_signal_type"   : "",
        "best_hour_range"    : "",
        "best_vol_regime"    : "",
        "pnl_p25"            : round(winners["pnl_pct"].quantile(0.25), 3),
        "pnl_p75"            : round(winners["pnl_pct"].quantile(0.75), 3),
        "pnl_max"            : round(winners["pnl_pct"].max(), 3),
    }

    # Razón de salida más común en ganadores
    if "exit_reason" in winners.columns:
        result["best_exit_reason"] = winners["exit_reason"].value_counts().index[0]

    # Tipo de señal más rentable
    if "signal_type" in winners.columns:
        best_sig = winners.groupby("signal_type")["pnl_pct"].mean()
        if not best_sig.empty:
            result["best_signal_type"] = best_sig.idxmax()

    # Hora del día con más winners
    if "entry_hour" in winners.columns:
        best_hour = int(winners["entry_hour"].value_counts().index[0])
        result["best_hour_range"] = f"{best_hour:02d}:00–{(best_hour+2)%24:02d}:00 UTC"

    # Régimen de volatilidad más rentable
    if "vol_regime" in winners.columns:
        best_vol = winners.groupby("vol_regime")["pnl_pct"].mean()
        if not best_vol.empty:
            result["best_vol_regime"] = best_vol.idxmax()

    return result
```

### Añadir `winner_stats` al resultado de `run_stats_engine()`

En `run_stats_engine()`, al construir el dict de resultado, añadir:
```python
result["winner_stats"] = get_winner_stats(df)
```

---

## TAREA 5 — Mostrar stats de ganadores en vista [5]

### En `scanner/live_mode.py` — función `build_stats_panel(shared_stats)`

Localizar la función `build_stats_panel()` y añadir una sección adicional
"PERFIL DEL TRADE GANADOR" al panel existente.

```
┌─── PERFIL DEL TRADE GANADOR ─────────────────────────────────────┐
│  Trades ganadores : 23 de 41 (56%)                                │
│  PnL promedio     : +2.34%   │  PnL rango: +0.8% → +8.2%        │
│  Hold promedio    : 3.2h      │  Jens Score promedio: 62.4        │
│  Quality Score    : 0.68      │  Mejor salida: TP1 (15 veces)     │
│  Mejor señal      : HIGH PROB PUMP  │  Mejor hora: 14:00–16:00 UTC│
│  Mejor régimen    : NORMAL    │                                    │
└──────────────────────────────────────────────────────────────────┘
```

**Colores:**
- PnL > 3% → `bold green`
- PnL 1-3% → `green`
- PnL < 1% → `yellow`
- Quality score > 0.65 → `bold green`
- Quality score 0.45-0.65 → `yellow`
- Quality score < 0.45 → `red`

---

## TAREA 6 — Mostrar configuración de sesión en el panel de stats

Al inicio de `build_stats_panel()`, leer `data/session_config.json` si existe
y mostrar una línea de contexto:
```
  Sesión: Capital $1,000 | Max 3 trades | Iniciada: 14:23 UTC
```

Esto permite saber siempre con qué parámetros se están midiendo las estadísticas.

```python
def _load_session_config() -> dict:
    """Lee la configuración guardada al inicio de la sesión."""
    import json
    try:
        with open("data/session_config.json") as f:
            return json.load(f)
    except Exception:
        return {}
```

---

## CRITERIOS DE COMPLETITUD

Claude debe verificar CADA criterio leyendo los archivos:

```
[ ] 1. scanner/session_config.py existe con ask_session_config() y save_session_config()
[ ] 2. ask_session_config() muestra pantalla Rich con los dos inputs
[ ] 3. Validación: capital mínimo $100, trades 1-20, Enter = default
[ ] 4. El resumen de configuración se muestra antes de confirmar
[ ] 5. main_unified.py llama ask_session_config() ANTES de RiskEngine(capital=1000.0)
[ ] 6. main_unified.py parchea _re.MAX_OPEN_TRADES y _re.MAX_CAPITAL_DEPLOYED
[ ] 7. main_unified.py llama save_session_config(cfg)
[ ] 8. stats_engine.py tiene get_winner_stats() y run_stats_engine() la incluye
[ ] 9. build_stats_panel() en live_mode.py muestra sección "PERFIL DEL TRADE GANADOR"
[ ] 10. build_stats_panel() muestra la línea de configuración de sesión (capital, max trades)
```

---

## FORMATO DE PROGRESO POR PASADA

```
PASADA N — [descripción]
  Archivos modificados : [lista]
  Criterios completados: N/10
  Criterios pendientes : [lista de IDs]
  Próxima pasada       : [qué se hará]
```

Si criterios = 10/10: "OBJETIVO ALCANZADO — todas las tareas completadas"
