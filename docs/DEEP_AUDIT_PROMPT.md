# DEEP_AUDIT — Auditoría profunda del bot: errores, bugs, lógica, coherencia

## INSTRUCCION PARA CLAUDE — MODO AUTO-ITERATIVO

Este prompt se auto-ejecuta. Al terminar cada pasada:
  1. Releer todos los archivos modificados
  2. Verificar cada criterio de completitud numerado al final
  3. Si algún criterio falla → corregir y hacer otra pasada
  4. Repetir hasta criterios = 5/5
  5. Reportar "OBJETIVO ALCANZADO" cuando criterios = 5/5

---

## BUGS ENCONTRADOS EN LA AUDITORÍA

### BUG 1 — CRÍTICO: Double fee deduction en `_try_harvest()`
**Archivo:** `trading/paper_trader.py`

`_calc_pnl()` YA descuenta las fees internamente:
```python
# _calc_pnl() retorna gross - fee_usdt  ← ya es neto de fees
fee_usdt = ROUND_TRIP_FEE * entry * qty
return gross - fee_usdt
```

TP1, TP2 y `_close()` lo usan correctamente:
```python
pnl = self._calc_pnl(...)    # ya es neto
t.pnl_usdt  += pnl           # correcto
t.fees_usdt += fee           # solo para contabilidad
```

Pero `_try_harvest()` lo hace MAL:
```python
pnl = self._calc_pnl(...)         # ya es neto (fee ya descontada)
fee = ROUND_TRIP_FEE * ...
t.pnl_usdt            += pnl - fee   # ← BUG: descuenta fee DOS veces
t.total_harvested_usdt += (pnl - fee)  # ← también incorrecto
```

**Fix:**
```python
pnl = self._calc_pnl(t.direction, t.entry_price, price, qty_to_harvest)
fee = ROUND_TRIP_FEE * t.entry_price * qty_to_harvest

t.pnl_usdt            += pnl    # ya neto — NO restar fee de nuevo
t.fees_usdt           += fee
t.total_harvested_usdt += pnl   # valor correcto
```

---

### BUG 2 — Harvest contado como trade cerrado en diagnostics
**Archivo:** `scanner/diagnostics.py`

En `add_trade_event()`:
```python
if event in ("OPEN",):
    self._health["trades_opened"] += 1
else:
    self._health["trades_closed"] += 1  # ← HARVEST se cuenta como closed
```

Cada harvest incrementa `trades_closed` incorrectamente. También HARVEST no tiene
un `ev_label` en el `color_map`, por lo que aparece como "HARVEST" crudo.

**Fix:**
```python
# En el contador:
if event == "OPEN":
    self._health["trades_opened"] += 1
elif event not in ("HARVEST",):   # harvest NO es cierre
    self._health["trades_closed"] += 1

# En color_map añadir:
"HARVEST": "Harvest parcial",
```

---

### BUG 3 — Estado no persistido después de harvest
**Archivo:** `trading/paper_trader.py`

`_try_harvest()` modifica `t.qty_remaining`, `t.pnl_usdt`, `t.harvest_count`, etc.
pero NO llama a `_save_open_trades()`. Si el bot se reinicia tras un harvest,
el trade se restaura con la qty original (pre-harvest), causando:
- Doble conteo de la qty ya cerrada en el harvest
- PnL descuadrado al cierre finalCorre `_save_open_trades()` al final del harvest (si fue exitoso).

**Fix al final de `_try_harvest()`, antes del `return True`:**
```python
try:
    self._save_open_trades()
except Exception:
    pass
return True
```

---

### BUG 4 — Errores del paper trader invisibles al panel de diagnóstico
**Archivo:** `trading/paper_trader.py`

`_save_open_trades()` y `_load_open_trades()` usan `print()` para errores.
El handler de diagnósticos solo intercepta `logging` — los `print()` nunca
aparecen en la vista [0] DIAGNÓSTICO.

**Fix:** reemplazar `print()` de errores con `logging.error()` para que
el root logger los capture y los lleve automáticamente al panel de diagnóstico.

En `_save_open_trades()`:
```python
# ANTES:
except Exception as e:
    print(f"[PaperTrader] Error guardando trades: {e}")

# DESPUÉS:
except Exception as e:
    log.error(f"[PaperTrader] Error guardando trades: {e}")
    try:
        from scanner.diagnostics import diag as _d
        _d.add("ERROR", "paper_trader", "LOGIC",
               f"Error guardando trades abiertos: {e}")
    except Exception:
        pass
```

En `_load_open_trades()`:
```python
# ANTES:
    print(f"[PaperTrader] {len(self.open)} trades restaurados desde disco.")
except Exception as e:
    print(f"[PaperTrader] Error cargando trades: {e}")

# DESPUÉS:
    log.info(f"[PaperTrader] {len(self.open)} trades restaurados desde disco.")
except Exception as e:
    log.error(f"[PaperTrader] Error cargando trades: {e}")
    try:
        from scanner.diagnostics import diag as _d
        _d.add("ERROR", "paper_trader", "LOGIC",
               f"Error cargando trades desde disco: {e}")
    except Exception:
        pass
```

Añadir al inicio del módulo `paper_trader.py`:
```python
import logging
log = logging.getLogger(__name__)
```

---

## CRITERIOS DE COMPLETITUD

```
[ ] 1. BUG 1 corregido: _try_harvest() usa t.pnl_usdt += pnl (sin restar fee de nuevo)
[ ] 2. BUG 2 corregido: add_trade_event() no cuenta HARVEST como trades_closed;
        color_map tiene "HARVEST": "Harvest parcial"
[ ] 3. BUG 3 corregido: _try_harvest() llama _save_open_trades() antes de return True
[ ] 4. BUG 4 corregido: _save_open_trades() y _load_open_trades() usan log.error()
        y reportan a diagnostics via _d.add()
[ ] 5. log = logging.getLogger(__name__) declarado en paper_trader.py
```

Si criterios = 5/5: "OBJETIVO ALCANZADO — auditoría profunda completada"
