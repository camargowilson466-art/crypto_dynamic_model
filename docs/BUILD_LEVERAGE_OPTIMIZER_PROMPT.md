# BUILD_LEVERAGE_OPTIMIZER — Apalancamiento dinámico por operación

## INSTRUCCION PARA CLAUDE — MODO AUTO-ITERATIVO

Este prompt se auto-ejecuta. Al terminar cada pasada:
  1. Releer todos los archivos modificados para verificar que no hay errores
  2. Verificar cada criterio de completitud numerado al final
  3. Si algún criterio falla → corregir y hacer otra pasada
  4. Repetir hasta que TODOS los criterios estén en verde
  5. Reportar "OBJETIVO ALCANZADO" solo cuando criterios = 7/7

---

## CONTEXTO DEL SISTEMA

Archivos clave:
```
main_unified.py                         <- punto de entrada
trading/risk_engine.py                  <- evaluate_entry() retorna dict con approved/sl/tp/etc
trading/paper_trader.py                 <- Trade dataclass, _calc_pnl(), process_signal()
trading/trade_logger.py                 <- COLUMNS list, _write_row() → paper_trades.csv
scanner/live_mode.py                    <- líneas 2305-2346: display de posiciones abiertas
```

Estado actual:
- El bot abre trades **sin leverage** — paper trading 1x
- `Trade.qty = position_size / entry_price` (sin multiplicador de leverage)
- `_calc_pnl()` calcula sobre qty bruta = resultado de 1x
- No hay ningún módulo de cálculo de leverage en el proyecto
- El paper_trades.csv no tiene columna `leverage`
- La vista [1] TRADING no muestra el leverage de cada posición abierta

---

## TAREA 1 — Crear `trading/leverage_optimizer.py`

Módulo que calcula el apalancamiento óptimo para cada trade basándose en:
- Régimen de volatilidad (Engle GARCH): EXTREME/HIGH/NORMAL/LOW
- ATR% del token (ATR como % del precio)
- Distancia del SL (safety cap — no liquidar por SL)
- RR ratio (calidad del setup)
- Jens Score (confianza en la señal)
- Dirección del momentum (mom_dir)

### Especificación completa:

```python
"""
leverage_optimizer.py — Calculador de apalancamiento óptimo por trade
=====================================================================
Teoría:
  GARCH (Engle 1982)    : régimen de volatilidad determina cap máximo
  Kelly Criterion (1956): mayor edge (RR + Jens) permite mayor apalancamiento
  Risk Management       : SL distance * leverage <= MAX_MARGIN_LOSS_PCT
                          nunca liquidar por stop loss normal
"""

# Caps máximos por régimen de volatilidad
LEV_CAP_BY_REGIME = {
    "EXTREME": 2,   # token muy volátil — mínimo apalancamiento
    "HIGH":    3,   # alta volatilidad — conservador
    "NORMAL":  5,   # volatilidad normal — estándar
    "LOW":     8,   # baja vol / squeeze — puede aprovechar más
}

# Seguridad: SL * leverage nunca supera este % del margen
MAX_MARGIN_LOSS_PCT = 20.0

# Base de leverage antes de ajustes
BASE_LEVERAGE = 3.0

# Tope absoluto (Binance permite hasta 20x en altcoins, 125x BTC)
GLOBAL_MAX_LEV = 10

def calculate_optimal_leverage(
    vol_regime  : str,    # "EXTREME" | "HIGH" | "NORMAL" | "LOW"
    atr_pct     : float,  # ATR como % del precio (ej: 2.5 significa ATR = 2.5% del precio)
    sl_dist_pct : float,  # distancia del SL como % del precio (ej: 3.0 → SL a 3% del entry)
    rr_ratio    : float,  # TP1/SL distance (ej: 1.8)
    jens_score  : float,  # 0-100
    mom_dir     : str,    # "ACELERANDO" | "SUBIENDO" | "NEUTRAL" | "BAJANDO" | "COLAPSANDO"
) -> int:
    """
    Retorna el apalancamiento óptimo entero entre 1 y GLOBAL_MAX_LEV.

    Lógica en 5 pasos:
      1. Cap por régimen de volatilidad
      2. Cap de seguridad por distancia SL (evitar liquidación por SL normal)
      3. Base por ATR%
      4. Ajustes por edge (Jens Score + RR ratio)
      5. Ajuste por momentum direction

    Ejemplos:
      NORMAL, ATR 2%, SL 3%, RR 2.0x, Jens 65, ACELERANDO  → 5x
      EXTREME, ATR 7%, SL 5%, RR 1.6x, Jens 45, NEUTRAL    → 1x
      LOW, ATR 0.8%, SL 1.5%, RR 2.5x, Jens 72, ACELERANDO → 7x
    """
    # 1. Cap por régimen de volatilidad (Engle GARCH)
    cap = LEV_CAP_BY_REGIME.get(vol_regime, 5)

    # 2. Cap de seguridad por SL (nunca perder más de MAX_MARGIN_LOSS_PCT del margen por SL)
    if sl_dist_pct > 0:
        sl_safety_cap = int(MAX_MARGIN_LOSS_PCT / sl_dist_pct)
        cap = min(cap, max(sl_safety_cap, 1))

    # 3. Base según ATR% (medida directa de volatilidad del token)
    if atr_pct > 8:     base = 1
    elif atr_pct > 5:   base = 2
    elif atr_pct > 3:   base = 3
    elif atr_pct > 1:   base = 4
    else:               base = 5

    # 4a. Ajuste por Jens Score (calidad de la señal — Kelly edge)
    if jens_score >= 75:    base += 2
    elif jens_score >= 60:  base += 1
    elif jens_score < 45:   base -= 1

    # 4b. Ajuste por RR ratio (expectativa matemática)
    if rr_ratio >= 3.0:   base += 1
    elif rr_ratio < 1.5:  base -= 1

    # 5. Ajuste por momentum (dirección del mercado)
    if mom_dir == "ACELERANDO":    base += 1
    elif mom_dir == "BAJANDO":     base -= 1
    elif mom_dir == "COLAPSANDO":  base -= 2

    # Aplicar cap y floor absoluto
    return max(1, min(base, cap, GLOBAL_MAX_LEV))
```

---

## TAREA 2 — Integrar en `trading/risk_engine.py`

En `evaluate_entry()`, al final (justo antes del `return {}`), calcular el leverage:

```python
# 16. Leverage óptimo (LeverageOptimizer)
try:
    from trading.leverage_optimizer import calculate_optimal_leverage
    sl_dist_pct = abs(price - levels["sl"]) / price * 100 if price > 0 else 0.0
    atr_pct     = atr / price * 100 if price > 0 else 2.0
    opt_leverage = calculate_optimal_leverage(
        vol_regime  = vol_regime,
        atr_pct     = atr_pct,
        sl_dist_pct = sl_dist_pct,
        rr_ratio    = rr,
        jens_score  = jens_score_val,
        mom_dir     = scanner_row.get("mom_dir", "NEUTRAL"),
    )
except Exception:
    opt_leverage = 1
```

Y añadir `"leverage": opt_leverage` al dict de retorno junto a los demás campos.

---

## TAREA 3 — Integrar en `trading/paper_trader.py`

### 3a. Añadir campo `leverage` al dataclass `Trade`

```python
# En la sección Sizing (después de qty_remaining):
leverage        : int   = 1     # apalancamiento aplicado (1-10x)
```

### 3b. Aplicar leverage al qty al abrir el trade

En `process_signal()`, al construir el objeto `Trade(...)`, añadir:
```python
leverage = eval_r.get("leverage", 1),
```

Y aplicar el leverage al qty justo antes de crear el Trade:
```python
lev = eval_r.get("leverage", 1)
qty_leveraged = eval_r["qty"] * lev
```

Luego en el `Trade(...)`:
```python
qty             = qty_leveraged,
qty_remaining   = qty_leveraged,
leverage        = lev,
```

**Nota crítica:**
- `position_size` queda como el margen (capital en riesgo real = 10% del capital)
- `qty` es la cantidad del activo controlada (margin * leverage / price)
- `pnl_pct = pnl_usdt / position_size * 100` — automáticamente refleja el leverage
- Con 3x leverage: si precio sube 2% → pnl_pct = +6%

---

## TAREA 4 — Añadir columna `leverage` a `trading/trade_logger.py`

En la lista `COLUMNS`, añadir `"leverage"` después de `"consecutive_losses"`:

```python
COLUMNS = [
    ...,
    "consecutive_losses",
    "leverage",           # NUEVO
    "signal_price", ...,
]
```

En `_write_row()`, añadir al dict `row`:
```python
"leverage": getattr(t, "leverage", 1),
```

---

## TAREA 5 — Mostrar leverage en `scanner/live_mode.py`

### En la línea principal de cada posición abierta (línea ~2312-2320):

Añadir `LEV:{t.leverage}x` visible en la línea principal:

```python
lines.append(
    f"[bold]{sym: <8}[/] [{color}]{t.direction: <5}[/]"
    f" ${t.entry_price:.6f} -> ${t.current_price:.6f}"
    f"  [{color}]{upct:+.1f}% (${total_pnl:+.2f})[/]"
    f"  RR:{t.rr_ratio:.1f}x"
    f"  [cyan]LEV:{getattr(t,'leverage',1)}x[/]"    # NUEVO
    f"  J:{t.jens_score:.0f}"
    f"  {tp_st}"
    f"  [dim]{t.hold_hours():.1f}h[/]"
)
```

### En la línea de detalle (línea ~2340-2346):

Añadir `LEV` y el notional controlado:

```python
lev  = getattr(t, "leverage", 1)
notional = pos * lev

lines.append(
    f"  [dim]Margen:[/] [white]${pos:.2f}[/]"
    f"  [dim][cyan]LEV {lev}x → ${notional:.2f} notional[/][/]"
    f"  [dim]SL:[/] [red]${sl:.6f}[/][dim]({sl_type} -{sl_pct:.1f}%)[/]  "
    f"[dim]TP1:[/][yellow]${tp1:.6f}[/][dim]{_pct(tp1,ep,d)}[/]  "
    f"[dim]TP2:[/][green]${tp2:.6f}[/][dim]{_pct(tp2,ep,d)}[/]  "
    f"[dim]TP3:[/][bright_green]${tp3:.6f}[/][dim]{_pct(tp3,ep,d)}[/]"
)
```

---

## CRITERIOS DE COMPLETITUD

Claude debe verificar CADA criterio leyendo los archivos:

```
[ ] 1. trading/leverage_optimizer.py existe con calculate_optimal_leverage()
[ ] 2. calculate_optimal_leverage() aplica los 5 pasos: cap vol + cap SL + base ATR + edge (Jens/RR) + momentum
[ ] 3. risk_engine.py llama calculate_optimal_leverage() y retorna "leverage" en el dict
[ ] 4. paper_trader.py tiene campo leverage en Trade dataclass
[ ] 5. paper_trader.py aplica qty * leverage al abrir el trade (qty_leveraged)
[ ] 6. trade_logger.py tiene columna "leverage" en COLUMNS y la escribe en _write_row()
[ ] 7. live_mode.py muestra "LEV:Nx" en la línea principal y "Margen/notional" en detalle
```

---

## FORMATO DE PROGRESO POR PASADA

```
PASADA N — [descripción]
  Archivos modificados : [lista]
  Criterios completados: N/7
  Criterios pendientes : [lista de IDs]
  Próxima pasada       : [qué se hará]
```

Si criterios = 7/7: "OBJETIVO ALCANZADO — leverage optimizer implementado"
