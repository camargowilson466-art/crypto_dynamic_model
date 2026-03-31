# BUILD_PROFIT_HARVESTER — $1 cada 5 minutos de trades abiertos

## INSTRUCCION PARA CLAUDE — MODO AUTO-ITERATIVO

Este prompt se auto-ejecuta. Al terminar cada pasada:
  1. Releer todos los archivos modificados
  2. Verificar cada criterio de completitud numerado al final
  3. Si algún criterio falla → corregir y hacer otra pasada
  4. Repetir hasta criterios = 6/6
  5. Reportar "OBJETIVO ALCANZADO" cuando criterios = 6/6

---

## DIAGNÓSTICO DEL PROBLEMA

El bot rechaza muchas señales nuevas porque `n_open_trades >= MAX_OPEN_TRADES` o
`capital_deployed >= MAX_CAPITAL_DEPLOYED`. Los trades ya abiertos ocupan el slot
pero no extraen ganancia de forma periódica — el PnL acumulado queda "flotando"
hasta que se llega a TP1/TP2/TP3 o SL.

**El objetivo**: que cada trade abierto extraiga $1 de ganancia cada 5 minutos
cuando tenga $1+ de PnL no realizado disponible.

### Matemática del $1/5min

Con $100 de margen, 3x leverage → $300 notional.
Para generar $1: necesita un movimiento de 1/300 = 0.33% en 5 minutos.
En altcoins de Binance Futures, 0.33% en 5 minutos es alcanzable
cuando la señal tiene momentum confirmado.

### Cómo funciona el Harvest

- Cada 5 minutos, para cada trade abierto:
  - Si `unrealized_pnl >= $1.00` → extraer la qty necesaria para asegurar $1
  - El trade SIGUE ABIERTO con la qty restante
  - El `pnl_usdt` acumulado crece con el harvest
  - Capital solo se actualiza en el cierre final (mismo comportamiento que TP1/TP2)
- Si el trade no tiene $1 de ganancia disponible → no hacer nada (esperar)
- Nunca cerrar más del 25% del qty_remaining en un solo harvest

---

## TAREA 1 — `trading/paper_trader.py`

### 1a. Añadir constantes al inicio del módulo

```python
HARVEST_INTERVAL_SEC  = 300   # extraer ganancia cada 5 minutos
HARVEST_TARGET_USDT   = 1.00  # objetivo: $1 por ciclo de 5 minutos por trade
HARVEST_MAX_QTY_PCT   = 0.25  # nunca cerrar más del 25% del qty_remaining
HARVEST_MIN_QTY_RATIO = 0.20  # no hacer harvest si quedaría < 20% del qty original
```

### 1b. Añadir campos al dataclass `Trade`

```python
# Harvest — extracción periódica de ganancias
last_harvest_ts        : float = 0.0   # timestamp del último harvest
harvest_count          : int   = 0     # cuántas veces se ha hecho harvest
total_harvested_usdt   : float = 0.0   # total extraído por harvests (sin contar cierre)
```

### 1c. Añadir método `_try_harvest(self, t, price)` a `PaperTrader`

```python
def _try_harvest(self, t: "Trade", price: float) -> bool:
    """
    Intenta extraer $1 de ganancia del trade si han pasado 5 minutos
    y hay suficiente PnL no realizado disponible.

    No cierra el trade — reduce qty_remaining para asegurar la ganancia.
    El capital solo se actualiza al cierre final (consistente con TP1/TP2).

    Retorna True si se ejecutó el harvest.
    """
    now = time.time()

    # ¿Han pasado 5 minutos desde el open o el último harvest?
    ref_ts = max(t.entry_time, t.last_harvest_ts)
    if now - ref_ts < HARVEST_INTERVAL_SEC:
        return False

    # ¿Hay $1+ de PnL no realizado?
    upnl = t.unrealized_pnl()
    if upnl < HARVEST_TARGET_USDT:
        return False

    # Calcular qty necesaria para extraer exactamente $1
    price_diff = abs(price - t.entry_price)
    if price_diff <= 0:
        return False

    qty_for_target = HARVEST_TARGET_USDT / price_diff

    # Cap: máximo 25% del qty_remaining en un harvest
    max_qty = t.qty_remaining * HARVEST_MAX_QTY_PCT
    qty_to_harvest = min(qty_for_target, max_qty)

    # Seguridad: no dejar al trade con menos del 20% del qty original
    if t.qty_remaining - qty_to_harvest < t.qty * HARVEST_MIN_QTY_RATIO:
        return False

    # Ejecutar harvest (cierre parcial)
    pnl = self._calc_pnl(t.direction, t.entry_price, price, qty_to_harvest)
    fee = ROUND_TRIP_FEE * t.entry_price * qty_to_harvest

    t.pnl_usdt           += pnl - fee
    t.fees_usdt          += fee
    t.qty_remaining      -= qty_to_harvest
    t.last_harvest_ts     = now
    t.harvest_count      += 1
    t.total_harvested_usdt += (pnl - fee)
    t.pnl_pct             = t.pnl_usdt / t.position_size * 100 if t.position_size else 0.0

    # Log de diagnóstico
    try:
        from scanner.diagnostics import diag as _d
        _d.add_trade_event(
            t.symbol, "HARVEST",
            f"+${pnl - fee:.2f} (#{t.harvest_count}) @ {price:.4f}"
        )
    except Exception:
        pass

    return True
```

### 1d. Llamar `_try_harvest()` en `update_all()`, antes de `_check_trade()`

Dentro del loop `for symbol, trade in list(self.open.items()):`, justo antes de
`result = self._check_trade(trade, price)`, añadir:

```python
# Harvest periódico: extraer $1 cada 5 minutos si disponible
self._try_harvest(trade, price)
```

---

## TAREA 2 — `scanner/live_mode.py`

### 2a. Mostrar harvest rate en el header del panel

En `build_paper_trading_panel()`, en el header (después de capital/PnL/CB),
añadir la tasa de harvest total:

```python
# Calcular total harvested de todas las posiciones abiertas
total_harvested = sum(getattr(t, "total_harvested_usdt", 0.0) for t in opens)
harvest_rate_5m = 0.0
if opens:
    oldest_open_min = min(
        (time.time() - t.entry_time) / 60.0 for t in opens
    )
    if oldest_open_min >= 5:
        total_open_min = sum((time.time() - t.entry_time) / 60.0 for t in opens)
        harvest_rate_5m = total_harvested / (total_open_min / 5.0) if total_open_min > 0 else 0.0

harvest_color = "bright_green" if harvest_rate_5m >= 1.0 else ("yellow" if harvest_rate_5m >= 0.5 else "dim")
```

Y añadir al header line:
```python
f"  [{harvest_color}]Harvest: ${total_harvested:.2f} (~${harvest_rate_5m:.2f}/5min)[/]"
```

### 2b. Mostrar harvest por trade en la línea de detalle

En la línea de detalle de cada posición (la que muestra Margen/LEV/SL/TP1/TP2/TP3),
añadir al final:

```python
hv_count = getattr(t, "harvest_count", 0)
hv_usdt  = getattr(t, "total_harvested_usdt", 0.0)
if hv_count > 0:
    lines.append(
        f"  [dim]Harvests:[/] [bright_green]{hv_count}x → +${hv_usdt:.2f} asegurado[/]"
        f"  [dim](próximo en {max(0, HARVEST_INTERVAL_SEC - (time.time() - getattr(t,'last_harvest_ts',t.entry_time))):.0f}s)[/]"
    )
```

---

## CRITERIOS DE COMPLETITUD

```
[ ] 1. Constantes HARVEST_INTERVAL_SEC/TARGET/MAX_QTY_PCT/MIN_QTY_RATIO en paper_trader.py
[ ] 2. Trade dataclass tiene last_harvest_ts, harvest_count, total_harvested_usdt
[ ] 3. _try_harvest() existe en PaperTrader con lógica completa (5 min + $1 check + qty cap)
[ ] 4. update_all() llama _try_harvest() antes de _check_trade() para cada trade
[ ] 5. build_paper_trading_panel() muestra "Harvest: $X.XX (~$X.XX/5min)" en el header
[ ] 6. Detalle de cada trade muestra cuántos harvests + total asegurado + tiempo próximo
```

Si criterios = 6/6: "OBJETIVO ALCANZADO — profit harvester implementado"
