# DIAGNOSE_PAPER_TRADING — Por qué el paper trading no entra trades

## DIAGNÓSTICO EJECUTADO — RESULTADO

### BUG ENCONTRADO Y CORREGIDO

**Archivo:** `trading/risk_engine.py` — método `_determine_direction()`

**Síntoma:** Paper trading no abre ningún trade aunque hay señales en el ranking.

**Causa raíz:**

El scanner tiene una señal fuerte: cuando un token en ACCUMULATION confirma
una parabólica Jenkins fuerte, el signal se upgradea:

```python
# momentum_scanner.py línea 1673-1674
elif signal == "ACCUMULATION":
    signal = "PARABÓLICA INMINENTE 🚀"   # ← señal más fuerte del scanner
```

Pero `_determine_direction()` en risk_engine.py checkeaba:
```python
# ANTES (incorrecto):
if ("ACCUMULATION" in signal   # ← "ACCUMULATION" ya NO está en el string upgrades
        or "LATE ENTRY" in signal
        ...):
    return "LONG"
return None   # ← "PARABÓLICA INMINENTE 🚀" llega aquí → "Señal no operable"
```

`"ACCUMULATION" in "PARABÓLICA INMINENTE 🚀"` → **False** → direction = None
→ rejected: "Señal no operable: PARABÓLICA INMINENTE 🚀"

El streak SÍ se incrementaba (live_mode._LONG_STREAK_KW incluye "PARABÓLICA INMINENTE"),
pero al llegar a evaluate_entry la señal era rechazada en el paso 6 antes de llegar
a cualquier otro filtro.

**Fix aplicado:**
```python
# DESPUÉS (correcto):
if ("HIGH PROB PUMP"         in signal
        or "MOMENTUM BUILD"       in signal
        or "PARABOLIC INICIO"     in signal
        or "SHORT SQUEEZE"        in signal
        or "JENKINS_DIRECT"       in signal
        or "ACCUMULATION"         in signal
        or "LATE ENTRY"           in signal
        or "PARABÓLICA INMINENTE" in signal):   # ← añadido
    return "LONG"
```

---

## OTROS FILTROS VERIFICADOS (no bloqueantes)

| Filtro | Estado |
|--------|--------|
| session_config (max_trades=10, capital_deployed=100%) | OK |
| Circuit breakers (daily_loss, drawdown) | OK — bot arrancó limpio |
| Streak filter (MIN_STREAK=2) | OK — se acumula en _streak dict |
| MacroFilter | OK — fail-safe si modelo no existe |
| MomDir filter para LONG | Correcto — exige ACELERANDO/SUBIENDO |
| Señales con emoji (LATE ENTRY ⚡, SHORT SQUEEZE 🔵) | OK — substring match funciona |

---

## SEÑALES FUNCIONALES (post-fix)

| Signal generada por scanner | `_determine_direction` |
|-----------------------------|----------------------|
| `HIGH PROB PUMP` | LONG ✓ |
| `HIGH PROB PUMP 🚀` (Jenkins upgrade) | LONG ✓ (substring match) |
| `MOMENTUM BUILD` | LONG ✓ |
| `MOMENTUM BUILD 🚀` | LONG ✓ |
| `ACCUMULATION` | LONG ✓ |
| `PARABÓLICA INMINENTE 🚀` | LONG ✓ (corregido) |
| `LATE ENTRY ⚡` | LONG ✓ |
| `SHORT SQUEEZE 🔵` | LONG ✓ |
| `EXHAUSTED ❌` | SHORT ✓ |
| `REVERSAL` | SHORT ✓ |

---

## ESTADO FINAL

BUG CORREGIDO. El paper trading debería empezar a entrar trades en el próximo ciclo
donde aparezca "PARABÓLICA INMINENTE 🚀" con streak >= 2 y MomDir ACELERANDO/SUBIENDO.
