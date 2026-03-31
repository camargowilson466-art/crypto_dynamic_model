# PROMPT: Sistema de Paper Trading — crypto_dynamic_model

Este documento describe **con precisión milimétrica** el sistema de paper trading ubicado en:
`crypto_dynamic_model/trading/paper_trader.py` + `risk_engine.py`

Úsalo como contexto completo para cualquier modificación, debug o extensión del sistema.

---

## ARQUITECTURA GENERAL

```
main.py
  └─ run_live_display(paper_trader=PaperTrader(risk_engine=RiskEngine()))
       └─ live_mode.py [3 threads daemon]
            ├─ price_updater_thread()  → cada 5s  → paper_trader.update_all(live_prices)
            ├─ top20_rescan_thread()   → cada 60s → paper_trader.process_signal(row, jens, df)
            └─ full_rescan_thread()    → cada 300s
```

El sistema tiene **dos módulos principales**:
- `PaperTrader` — gestiona posiciones abiertas, cerradas y rechazadas
- `RiskEngine` — evalúa cada señal antes de abrir un trade (16+ gates de filtro)

---

## ESTRUCTURA DE DATOS

### Trade (dataclass, paper_trader.py:39)

```python
@dataclass
class Trade:
    # Identificación
    symbol          : str          # "BTC/USDT"
    direction       : str          # "LONG" | "SHORT"
    signal_type     : str          # "LONG_PUMP" | "SHORT_REVERSAL"

    # Precios y niveles
    entry_price     : float        # Precio de entrada
    current_price   : float        # Último precio de mercado
    sl              : float        # Stop loss
    tp1             : float        # Primer objetivo (cierra 40%)
    tp2             : float        # Segundo objetivo (cierra 35%)
    tp3             : float        # Objetivo final (cierra 25%)
    trailing_stop   : float = 0.0
    trailing_active : bool  = False

    # Sizing de posición
    position_size   : float = 0.0  # USDT de margen depositado
    qty             : float = 0.0  # Unidades controladas (margen × leverage / precio)
    qty_remaining   : float = 0.0  # Tras cierres parciales
    risk_usdt       : float = 0.0  # Máxima pérdida posible en USDT
    leverage        : int   = 1    # Apalancamiento (1-10x)

    # Flags de estado
    tp1_hit         : bool  = False
    tp2_hit         : bool  = False
    is_closed       : bool  = False

    # Metadata de cierre
    exit_price      : Optional[float] = None
    exit_time       : Optional[float] = None
    exit_reason     : Optional[str]   = None  # "SL"|"TP1"|"TP2"|"TP3"|"TRAILING"|"MAX_TIME"|etc.
    pnl_usdt        : float = 0.0
    pnl_pct         : float = 0.0             # pnl_usdt / position_size * 100
    fees_usdt       : float = 0.0             # 0.10% round-trip Binance

    # Metadata de entrada
    atr_entry       : float = 0.0
    rr_ratio        : float = 0.0
    jens_score      : float = 0.0
    entry_signal    : str   = ""
    entry_score     : float = 0.0
    streak          : int   = 0
    vol_regime      : str   = "NORMAL"        # "EXTREME"|"HIGH"|"NORMAL"|"LOW"

    # Tracking de precios máx/mín
    max_price_seen  : float = 0.0
    min_price_seen  : float = 999_999.0

    # Momentum
    mom_dir         : str   = "NEUTRAL"
    mom_dir_history : list  = field(default_factory=list)
    contador_colapsando : int = 0             # 2+ velas para exit por reversión

    # TP dinámico por zonas (C2)
    tp_din_zona          : int   = 0          # Zona actual 0-4
    tp_din_near_count    : int   = 0
    tp_din_zone3_max     : float = 0.0
    tp_din_trailing_cb   : float = 0.0

    # EV metadata (I4)
    p_tp1_entrada        : float = 0.0        # P(alcanzar TP1) al entrar

    # Emergencia
    emergency_trailing_deadline : float = 0.0 # Unix ts ventana 30min
    price_update_ts     : float = field(default_factory=time.time)
    max_hold_hours_override : float = 0.0
```

### PaperTrader (paper_trader.py:138)

```python
class PaperTrader:
    risk          : RiskEngine           # Instancia compartida del motor de riesgo
    open          : dict[str, Trade]     # symbol → Trade (posiciones activas)
    closed        : list[Trade]          # Historial de trades cerrados
    rejected      : list[dict]           # {"symbol", "reason", "signal", "ts"}
    _lock         : threading.RLock      # Thread-safe (3 threads acceden en paralelo)
    _pending_open : set[str]             # Dedup: evita que 2 threads abran el mismo símbolo
```

### RiskEngine (risk_engine.py:280)

```python
class RiskEngine:
    capital           : float   # Capital actual (empieza en 1000 USDT)
    capital_initial   : float   # Capital inicial (referencia fija)
    capital_peak      : float   # Máximo capital histórico (para drawdown)
    daily_loss_usdt   : float   # Pérdidas acumuladas hoy
    daily_reset_ts    : float   # Unix ts del próximo reset (medianoche UTC)
    consecutive_loss  : int     # Pérdidas consecutivas (circuit breaker)
    trading_paused    : bool    # Circuit breaker activo?
    pause_reason      : str
    pause_until_ts    : float   # Cuándo reanudar
    n_open_trades     : int     # Número de trades abiertos
    capital_deployed  : float   # USDT total en posiciones abiertas
```

---

## FLUJO DE ENTRADA COMPLETO

```
live_mode.py:top20_rescan_thread()
  ↓
  analyze_symbol(sym) → scanner_row dict
  ↓
  paper_trader.process_signal(scanner_row, jens={"score": row["jens_score"]}, df=df_1d)
  ↓
  [1] _validar_scanner_row() — campos obligatorios presentes?
  [2] Normalizar symbol: /USDT:USDT → /USDT
  [3] symbol ya en self.open? → rechazar "Posicion ya abierta"
  [4] symbol en self._pending_open? → rechazar "Evaluacion en curso (dedup)"
  ↓
  risk_engine.evaluate_entry(scanner_row, jens, df)  ← 16+ gates
  ↓
  Si approved=True:
    lev = eval_r["leverage"]
    qty_leveraged = eval_r["qty"] * lev
    trade = Trade(symbol, direction, entry, sl, tp1, tp2, tp3, ...)
    [TOCTOU check] si symbol aun no en self.open:
      self.open[symbol] = trade
      risk_engine.n_open_trades += 1
      risk_engine.capital_deployed += position_size
      logger.log_open(trade)
      return {"opened": True, "direction": ..., "entry_price": ...}
  ↓
  Si approved=False:
    self.rejected.append({"symbol", "reason", "signal", "ts"})
    return {"opened": False, "reason": eval_r["reason"]}
```

---

## LOS 16+ GATES DE evaluate_entry()

Cada gate puede devolver `{"approved": False, "reason": "..."}`. Se ejecutan **en orden**.

### GATE 0 — Daily Reset (línea 352)
```python
self._check_daily_reset()  # Si han pasado 24h, resetea daily_loss_usdt
```

### GATE 1 — Token Blacklist (línea 357)
```python
TOKEN_BLACKLIST = {"USDC","BUSD","TUSD","FDUSD","DAI","USDP","LUSD","FRAX","USDD"}
if _base in TOKEN_BLACKLIST:
    return reject(f"Token en blacklist: {_base}")
```

### GATE 2 — Trading Pausado (línea 360)
```python
if consecutive_loss >= 3 and not trading_paused:
    _pause(hours=2)
if trading_paused and time.time() < pause_until_ts:
    return reject(f"Trading pausado: {pause_reason}")
# Si expiró la pausa → resetea consecutive_loss=0
```

### GATE 3 — Daily Loss Limit (línea 374)
```python
daily_loss_pct = daily_loss_usdt / capital_initial * 100
if daily_loss_pct >= 5.0:
    _pause(hours=24); return reject(...)
```

### GATE 4 — Drawdown (línea 381)
```python
dd_pct = (capital_peak - capital) / capital_peak * 100
if dd_pct >= 8.0:
    _pause(hours=4); return reject(...)
```

### GATE 5 — Max Trades Dinámico (línea 388)
```python
# Fórmula:
tamano_medio = capital_deployed / n_open_trades  # o capital * 4.5% si no hay trades
max_din = int(capital / (tamano_medio * 3))
max_din = max(5, min(20, max_din))  # siempre entre 5 y 20
if n_open_trades >= max_din:
    return reject(...)
```

### GATE 6 — Capital Disponible (línea 395)
```python
if capital_deployed / capital * 100 >= 50.0:  # MAX_CAPITAL_DEPLOYED
    return reject(...)
if capital - capital_deployed < capital * 0.05:  # menos del 5%
    return reject("Capital insuficiente")
```

### GATE 7 — Determinar Dirección (línea 427)
```python
direction = _determine_direction(scanner_row)
# Analiza: signal keywords, mom_dir, var_24h, bs_ratio, vol_decaying, fuerza_v, parab_label
# Retorna "LONG" | "SHORT" | None
if direction is None:
    return reject(f"Senal no operable: {signal}")
```

### GATE 8 — Jenkins Direct Check (línea 418)
```python
# Este gate determina si se bypasean los checks de streak y jens
is_jenkins_direct = (
    fuerza_v >= 2.5               # JENKINS_DIRECT_ENTRY_FUERZA
    and score >= 25               # JENKINS_DIRECT_ENTRY_SCORE
    and not vol_decaying
    and mom_dir not in ("COLAPSANDO", "BAJANDO")
)
```

### GATE 9 — Pre-Pump Bypass (línea 431)
```python
is_pre_pump_bypass = (
    pre_pump_score >= 65.0
    and direction == "LONG"
    and mom_dir not in ("COLAPSANDO", "BAJANDO")
    and not vol_decaying
)
```

### GATE 10 — Streak Mínimo (línea 443)
```python
_min_streak = 1  # MIN_STREAK_LONG (LONG) o MIN_STREAK (SHORT) — ambos = 1
if not is_jenkins_direct and not is_pre_pump_bypass and streak < _min_streak:
    return reject(f"Streak {streak} < {_min_streak} minimo ({direction})")
```

### GATE 11 — MomDir Correcto (línea 452)
```python
# LONG: bloquear si momentum claramente bajista
if direction == "LONG" and not is_jenkins_direct:
    if mom_dir in ("BAJANDO", "COLAPSANDO"):
        return reject(f"MomDir {mom_dir} no valido para LONG")

# SHORT: requiere momentum bajista (salvo señal explícita REVERSAL/EXHAUSTED)
is_explicit_short = any(kw in signal for kw in ("REVERSAL", "EXHAUSTED", "REVERSI"))
if direction == "SHORT" and not is_explicit_short:
    if mom_dir not in ("COLAPSANDO", "BAJANDO"):
        return reject(f"MomDir {mom_dir} no valido para SHORT")
```

### GATE 12 — VAR24H (línea 468)
```python
# LONG
if direction == "LONG" and var_24h > 12.0:   # MAX_VAR24H_LONG
    return reject(...)
if direction == "LONG" and var_24h < -8.0:
    return reject(...)

# SHORT
min_v24_short = 5.0 if is_reversal_sig else 8.0   # MIN_VAR24H_SHORT_REVERSAL vs MIN_VAR24H_SHORT
if direction == "SHORT" and var_24h < min_v24_short:
    return reject(...)
```

### GATE 13 — BS Ratio & Funding Rate (línea 479)
```python
if direction == "LONG"  and bs_ratio < 0.45:       return reject(...)  # MIN_BS_RATIO_LONG
if direction == "SHORT" and not is_reversal and bs_ratio > 0.55: return reject(...)
if direction == "LONG"  and funding_rate > 0.10:   return reject(...)
if direction == "SHORT" and funding_rate < -0.05:  return reject(...)
```

### GATE 14 — Pipeline B/C (línea 495)
```python
# Pipeline C: liquidez/edad/concentración insuficiente → siempre rechazado
if pipeline == "C": return reject(...)

# Pipeline B: sector activo + validaciones adicionales
if pipeline == "B":
    if not _is_sect_active(sector, min_level=0.60): return reject(...)
    if var_24h > 8.0:    return reject(...)  # PIPELINE_B_MAX_VAR24H
    if vol_decaying:     return reject(...)
    if var_1h < 0.3:     return reject(...)  # PIPELINE_B_MIN_VAR1H
    if score < 30:       return reject(...)  # PIPELINE_B_MIN_SCORE
    if act_age_h > 4.0:  return reject(...)  # PIPELINE_B_MAX_ACT_AGE_H
```

### GATE 15 — Commodity (XAG/XAU) (línea 587)
```python
if is_commodity:
    if _commodity_session_blocked(): return reject("Commodity: ventana bloqueada")
    if direction == "LONG" and var_24h < 0.5: return reject(...)
```

### GATE 16 — Jens Score (línea 601)
```python
# Umbral según tipo de token
if is_commodity:   min_jens = 35   # COMMODITY_MIN_JENS
elif is_pipeline_b: min_jens = 30  # PIPELINE_B_MIN_JENS
elif is_jenkins_direct: min_jens = 25  # JENKINS_DIRECT_ENTRY_SCORE
else: min_jens = 20                # MIN_JENS_SCORE (LONG o SHORT) — bajado de 40

# Fuente del score (scanner_row tiene prioridad sobre dict jens)
jens_score_val = float(scanner_row.get("jens_score") or jens.get("score", 0.0))
if jens_score_val < min_jens:
    return reject(f"Jens Score {jens_score_val:.0f} < {min_jens} minimo")
```

### GATE 17 — Volumen 24h (línea 632)
```python
if vol_24h > 0 and vol_24h < 2_000_000:   # MIN_VOLUME_24H
    return reject(...)
```

### GATE 18 — Cálculo de Niveles + RR (línea 637)
```python
# Obtener ATR del scanner_row
price = scanner_row["price"]
atr   = scanner_row.get("atr_last", price * 0.02)

# Determinar multiplicador de SL por régimen de volatilidad
atr_pct = atr / price * 100
sl_mult = 2.5 if atr_pct > 5 else 2.0 if atr_pct > 3 else 1.5 if atr_pct > 1 else 2.0

# Calcular niveles (LONG)
sl   = price - atr * sl_mult       # SL debajo del precio
tp1  = price + atr * 2.5           # TP1_ATR_MULT
tp2  = price + atr * 4.5           # TP2_ATR_MULT
tp3  = price + atr * 8.0           # TP3_ATR_MULT
trail = price - atr * 1.5          # TRAILING_ATR_MULT

# Calcular niveles (SHORT): invertir signos
sl   = price + atr * sl_mult
tp1  = price - atr * 2.5
tp2  = price - atr * 4.5
tp3  = price - atr * 8.0
trail = price + atr * 1.5

# Ejemplo NORMAL (atr = 1000, precio = 50000, sl_mult = 1.5):
# LONG: sl=48500, tp1=52500, tp2=54500, tp3=58000, trail=48500
# RR = |tp3 - price| / |price - sl| = 8000 / 1500 = 5.33x ✓

# RR Mínimo
rr = abs(tp3 - price) / abs(price - sl)
if rr < 1.5:   # MIN_RR_RATIO
    return reject(f"RR {rr:.2f}x < 1.5x minimo")
```

**Multiplicadores alternativos por tipo de señal:**
| Tipo | sl_mult | tp1 | tp2 | tp3 |
|------|---------|-----|-----|-----|
| Normal | 1.5–2.5 (dinámico) | 2.5 | 4.5 | 8.0 |
| Jenkins Direct | 1.5–2.5 (dinámico) | 4.0 | 5.0 | 6.0 |
| Pipeline B | 2.0 | 2.0 | 4.0 | 6.0 |
| Commodity | 2.8 | 1.0 | 2.0 | 3.5 |

### GATE 19 — P(TP1) Probabilidad Mínima (línea 692)
```python
# Fórmula: Gambler's Ruin + ajuste por OFI (Order Flow Imbalance)
tp1_dist = abs(tp1 - price)
sl_dist  = abs(price - sl)
p_base   = sl_dist / (tp1_dist + sl_dist)      # Probabilidad base
# Ajuste OFI según el orderbook
if ofi > 0.30: p_final = p_base + 0.10
elif ofi < -0.30: p_final = p_base - 0.10
# ...
p_minima = (sl_dist + ROUND_TRIP_FEE) / (tp1_dist + sl_dist)
if p_final < p_minima:
    return reject(f"P(TP1)={p_final:.2%} < p_min={p_minima:.2%}")

# Jenkins Direct bypasea este gate
```

### GATE 20 — Macro Filter (línea 706)
```python
if df is not None and len(df) >= 20:
    approved_macro, macro_reason = macro_filter.check(df_1d=df, bot_direction=direction)
    if not approved_macro:
        return reject(macro_reason)
```

---

## SIZING DE POSICIÓN

### Fórmula completa (_calculate_position_size, risk_engine.py:934)

```python
# 1. Kelly: cuánto arriesgar de capital
kelly_f  = get_kelly_fraction(signal_type, direction, regime, jens_score)
# Fallback: RISK_PER_TRADE_PCT / 100 = 0.03 (3%)

risk_usdt = capital * kelly_f           # USDT a perder en el peor caso

# 2. Qty base: unidades para arriesgar ese monto
sl_dist   = abs(price - sl)             # Distancia al SL en precio
qty_base  = risk_usdt / sl_dist         # riesgo / distancia = unidades sin apalancar

# 3. USDT de margen necesario
usdt_raw  = qty_base * price

# 4. Ajuste por régimen de volatilidad (Engle GARCH)
regime_factor = {"EXTREME": 0.50, "HIGH": 0.75, "NORMAL": 1.00, "LOW": 0.80}[vol_regime]
usdt_adj  = usdt_raw * regime_factor

# 5. Caps de Thorp
max_usdt  = capital * 0.15              # MAX_POSITION_PCT: nunca > 15% del capital
usdt_fin  = min(usdt_adj, max_usdt, capital_free * 0.95)
qty_fin   = usdt_fin / price

# 6. Leverage (LeverageOptimizer)
lev = calculate_optimal_leverage(vol_regime, atr_pct, sl_dist_pct, rr, jens_score, mom_dir)
# Fallback: lev = 1

# 7. Qty apalancada (la que va en el Trade)
qty_leveraged = qty_fin * lev
# Notional controlado = qty_leveraged * price = usdt_fin * lev
```

**Constantes:**
```python
RISK_PER_TRADE_PCT   = 3.0    # % del capital como riesgo base
KELLY_MULT           = 0.25   # Quarter-Kelly (0.25×)
MAX_POSITION_PCT     = 0.15   # Cap máximo de posición (15%)
MAX_CAPITAL_DEPLOYED = 50.0   # No desplegar más del 50% simultáneamente
```

---

## LÓGICA DE SALIDA (update_all → _check_trade)

`update_all()` se llama cada 5 segundos con `live_prices` desde `price_updater_thread()`.

### Orden de prioridad de salida en _check_trade():

#### 1. Stop Loss (primera comprobación)
```python
# Usa max_price_seen y min_price_seen para simular candle high/low
if direction == "LONG"  and min_price_seen <= sl:
    close(price=min(current_price, sl), reason="SL", pct=1.0)
if direction == "SHORT" and max_price_seen >= sl:
    close(price=max(current_price, sl), reason="SL", pct=1.0)
```

#### 2. Max Time Limit
```python
max_h = max_hold_hours_override or (10 if LONG else 5)
if hold_hours() >= max_h:
    if unrealized_pnl > 0:
        # Activar trailing de emergencia 30 min (tight: 0.5×ATR)
        if emergency_trailing_deadline == 0:
            emergency_trailing_deadline = time.time() + 1800
            trailing_stop = max_seen - atr_entry * 0.5  # LONG
        elif time.time() >= emergency_trailing_deadline:
            close(reason="MAX_TIME")
    else:
        close(reason="MAX_TIME")  # Cierre inmediato si en pérdida
```

#### 3. TP1 (cierre parcial 40%)
```python
if LONG and max_price_seen >= tp1 and not tp1_hit:
    closed_qty = qty * 0.40
    pnl_usdt += (tp1 - entry) * closed_qty - fees
    qty_remaining -= closed_qty
    tp1_hit = True
    trailing_active = True          # Activa trailing
    sl = entry * (1 + 0.001)        # Mueve SL a breakeven + fees
```

#### 4. TP2 (cierre parcial 35%, requiere tp1_hit)
```python
if tp1_hit and not tp2_hit and (LONG and max_seen >= tp2):
    closed_qty = qty * 0.35         # 35% del qty ORIGINAL
    pnl_usdt += (tp2 - entry) * closed_qty - fees
    qty_remaining -= closed_qty
    tp2_hit = True
```

#### 5. TP3 (cierre total del remanente 25%, requiere tp2_hit)
```python
if tp2_hit and (LONG and max_seen >= tp3):
    close(price=tp3, reason="TP3", pct=1.0)  # Cierra qty_remaining
```

#### 6. Trailing Stop
```python
# Actualización (cada tick):
if trailing_active and atr_entry > 0:
    new_trail = max_price_seen - atr_entry * 1.5   # LONG: solo sube
    if new_trail > trailing_stop:
        trailing_stop = new_trail

# Cierre por trailing:
if trailing_active and LONG and current_price <= trailing_stop:
    close(reason="TRAILING")
```

#### 7. Reversión de Momentum (MOM_REVERSAL)
```python
# Thresholds dinámicos basados en ATR
atr_rel = atr_entry / entry_price
_mom_rev_colapsando = max(0.010, min(TP1_ATR_MULT * atr_rel * 0.80, 0.030))  # 1-3%
_mom_rev_bajando    = max(0.015, min(TP1_ATR_MULT * atr_rel * 1.5, 0.040))  # 1.5-4%
_retroceso_min = max(0.015, atr_rel * 1.0)

# Requiere 2 velas adversas consecutivas
contador_colapsando += 1 if mom_adverso else 0
_confirmado = contador_colapsando >= 2

# LONG: cerrar si ganancia > umbral Y retroceso > mínimo Y momentum adverso confirmado
if _confirmado and mom_dir in ("BAJANDO","COLAPSANDO") and ganancia >= _mom_rev_bajando and retroceso:
    close(reason="MOM_REVERSAL")
```

#### 8. TP Dinámico por Zonas (C2, solo antes de TP1)
```python
# Zonas según % avance hacia TP1
# Zona 0 (0-50%):   sin acción
# Zona 1 (50-75%):  mover SL a breakeven
# Zona 2 (75-90%):  trailing callback 0.05%
# Zona 3 (90-100%): cerrar si momentum negativo o 2+ retrocesos
```

#### 9. Expected Value Exit (I4, entre TP1 y TP2)
```python
# Fórmula:
ev_cerrar  = ganancia_actual_pct
ev_esperar = p_tp1_entrada * ganancia_tp2 - (1 - p_tp1_entrada) * perdida_sl
if ev_cerrar > ev_esperar:
    close(reason="EV_EXIT")
```

#### 10. ATR Timeout (I5)
```python
# Si el ATR actual colapsó 60% del ATR de entrada y llevamos 30+ min
if atr_actual / atr_entry < 0.40 and hold_seconds > 1800:
    close(reason="ATR_TIMEOUT")
```

#### 11. Stale Price (sin actualización 5+ min)
```python
if time.time() - price_update_ts > 300:
    close(reason="STALE_EXIT")
```

---

## CÁLCULO DE PnL

### Fórmula base (_calc_pnl)
```python
# LONG
gross = (exit_price - entry_price) * qty_to_close
# SHORT
gross = (entry_price - exit_price) * qty_to_close

fees   = 0.001 * entry_price * qty_to_close   # ROUND_TRIP_FEE = 0.10%
net    = gross - fees
```

### Acumulación en cierres parciales
```python
# En TP1 (40%):
pnl_usdt += _calc_pnl("LONG", entry, tp1, qty * 0.40)
# En TP2 (35%):
pnl_usdt += _calc_pnl("LONG", entry, tp2, qty * 0.35)
# En TP3 o cierre final (qty_remaining):
pnl_usdt += _calc_pnl("LONG", entry, exit_price, qty_remaining)
# pnl_pct = pnl_usdt / position_size * 100
```

### Update del RiskEngine tras cierre
```python
def update_after_close(pnl_usdt, won):
    capital          += pnl_usdt
    capital_peak      = max(capital_peak, capital)
    daily_loss_usdt  += min(0.0, pnl_usdt)  # Solo acumula pérdidas
    n_open_trades    -= 1
    capital_deployed -= position_size

    if not won:
        consecutive_loss += 1
        if consecutive_loss >= 3: _pause(hours=2)
    else:
        consecutive_loss = 0
```

---

## TODAS LAS CONSTANTES DE RISK ENGINE

```python
# Capital
PAPER_CAPITAL_USDT      = 1000.0
RISK_PER_TRADE_PCT      = 3.0
MAX_OPEN_TRADES         = 20
MAX_CAPITAL_DEPLOYED    = 50.0
MAX_POSITION_PCT        = 0.15
KELLY_MULT              = 0.25

# Stop Loss (por régimen ATR%)
SL_ATR_MULT_EXTREME     = 2.5   # ATR% > 5
SL_ATR_MULT_HIGH        = 2.0   # ATR% > 3
SL_ATR_MULT_NORMAL      = 1.5   # ATR% > 1
SL_ATR_MULT_LOW         = 2.0   # ATR% < 1 (squeeze)

# Take Profits
TP1_ATR_MULT            = 2.5  → cierra 40%
TP2_ATR_MULT            = 4.5  → cierra 35%
TP3_ATR_MULT            = 8.0  → cierra 25%

# Trailing
TRAILING_ATR_MULT       = 1.5
TRAILING_ACTIVATE_TP1   = True

# Tiempo máximo
MAX_HOLD_HOURS_LONG     = 10
MAX_HOLD_HOURS_SHORT    = 5

# Filtros de entrada (actuales, paper trading)
MIN_RR_RATIO            = 1.5
MIN_JENS_SCORE          = 20   # (real: 55, anterior: 40)
MIN_JENS_SCORE_LONG     = 20   # (real: 55, anterior: 40)
MIN_STREAK              = 1    # (real: 2-3, anterior: 2)
MIN_STREAK_LONG         = 1    # (real: 2-3, anterior: 2)
MAX_VAR24H_LONG         = 12.0
MIN_VAR24H_SHORT        = 8.0
MIN_VAR24H_SHORT_REVERSAL = 5.0
MIN_BS_RATIO_LONG       = 0.45
MAX_BS_RATIO_SHORT      = 0.55
MAX_FUNDING_RATE_LONG   = 0.10
MIN_FUNDING_RATE_SHORT  = -0.05
MIN_VOLUME_24H          = 2_000_000

# Circuit Breakers
DAILY_LOSS_LIMIT_PCT    = 5.0   → pausa 24h
CONSECUTIVE_LOSS_LIMIT  = 3     → pausa 2h
DRAWDOWN_PAUSE_PCT      = 8.0   → pausa 4h
DRAWDOWN_RESUME_PCT     = 5.0

# Fees
TAKER_FEE_PCT           = 0.0005  (0.05% por lado)
ROUND_TRIP_FEE          = 0.001   (0.10% total)

# Régimen de volatilidad (factor de sizing)
VOL_REGIME_FACTOR = {"EXTREME": 0.50, "HIGH": 0.75, "NORMAL": 1.00, "LOW": 0.80}

# Jenkins Direct
JENKINS_DIRECT_ENTRY_FUERZA = 2.5
JENKINS_DIRECT_ENTRY_SCORE  = 25
JENKINS_DIRECT_TP1_MULT     = 4.0
JENKINS_DIRECT_TP2_MULT     = 5.0
JENKINS_DIRECT_TP3_MULT     = 6.0

# Pipeline B
PIPELINE_B_MAX_VAR24H       = 8.0
PIPELINE_B_MAX_ACT_AGE_H    = 4.0
PIPELINE_B_MIN_VAR1H        = 0.3
PIPELINE_B_MIN_SCORE        = 30
PIPELINE_B_MIN_JENS         = 30
PIPELINE_B_SL_MULT          = 2.0
PIPELINE_B_TP1_MULT         = 2.0
PIPELINE_B_TP2_MULT         = 4.0
PIPELINE_B_TP3_MULT         = 6.0

# Commodity (XAG/XAU)
COMMODITY_SL_MULT           = 2.8
COMMODITY_TP1_MULT          = 1.0
COMMODITY_TP2_MULT          = 2.0
COMMODITY_TP3_MULT          = 3.5
COMMODITY_MIN_JENS          = 35
COMMODITY_MIN_VAR24H        = 0.5
```

---

## CONEXIONES ENTRE MÓDULOS

```
main.py
  ├── instancia: RiskEngine(capital=1000)
  ├── instancia: PaperTrader(risk_engine, fresh_start=True)
  └── llama: run_live_display(..., paper_trader)
       └── live_mode.py
            ├── Thread 1 (5s): price_updater_thread()
            │     └── paper_trader.update_all(live_prices, live_data)
            │           ├── _check_trade() → cierre por SL/TP/etc
            │           └── risk_engine.update_after_close()
            ├── Thread 2 (60s): top20_rescan_thread()
            │     └── analyze_symbol() → scanner_row
            │     └── paper_trader.process_signal(scanner_row, jens, df)
            │           ├── risk_engine.evaluate_entry()
            │           │     ├── [lazy] trading.macro_filter
            │           │     ├── [lazy] trading.kelly_optimizer
            │           │     ├── [lazy] trading.leverage_optimizer
            │           │     ├── [lazy] trading.regime_detector
            │           │     ├── [lazy] data.sector_map_loader
            │           │     └── [lazy] scanner.sector_detector
            │           └── Trade() → self.open[symbol]
            └── Thread 3 (300s): full_rescan_thread()
                  └── actualiza ranking completo

Estado compartido (thread-safe via RLock):
  paper_trader._lock protege: self.open, self.closed, self.rejected
  risk_engine: accedido solo desde paper_trader._lock o evaluate_entry()
```

---

## CIRCUIT BREAKERS

| Condición | Threshold | Acción | Duración |
|-----------|-----------|--------|----------|
| Pérdidas consecutivas | ≥ 3 | pause() | 2 horas |
| Daily loss | ≥ 5% del capital inicial | pause() | 24 horas |
| Drawdown desde pico | ≥ 8% | pause() | 4 horas |
| Precio sin actualizar | ≥ 300 segundos | close("STALE_EXIT") | — |
| Capital libre | < 5% | rechazar entrada | — |
| Capital desplegado | ≥ 50% | rechazar entrada | — |

---

## CAMPOS DEL scanner_row (input de process_signal)

| Campo | Tipo | Usado en Gate | Descripción |
|-------|------|--------------|-------------|
| symbol | str | 0,1 | Par de trading |
| signal | str | 7,11,12,13 | Tipo de señal ("HIGH PROB PUMP", etc.) |
| price | float | 18 | Precio actual |
| atr_last | float | 18 | ATR del período |
| score | float | 14 | Score del scanner (0-100) |
| jens_score | float | 16 | Jenkins score (prioridad sobre dict jens) |
| mom_dir | str | 8,9,11 | "NEUTRAL","SUBIENDO","BAJANDO","COLAPSANDO" |
| var_24h | float | 12,14,15 | Cambio precio 24h en % |
| vol_24h | float | 17 | Volumen 24h en USD |
| buy_ratio | float | 13 | Ratio compradores (0-1) |
| funding_rate | float | 13 | Funding rate de futuros |
| streak | int | 10 | Scans consecutivos con esta señal |
| fuerza_v | float | 8 | Fuerza Jenkins |
| vol_decaying | bool | 8,9,14 | Volumen disminuyendo? |
| pre_pump_score | float | 9 | Score del detector pre-pump (0-100) |
| var_1h | float | 14 | Cambio precio 1h en % (Pipeline B) |
| parab_label | str | 7 | "NEUTRAL","PARAB_UP","PARAB_DOWN" |

---

## NOTA SOBRE LOGGING

Desde el fix aplicado, `live_mode.py:1096` imprime en consola:
```
[PAPER][RECHAZADO] BTCUSDT              | RR 0.89x < 1.5x minimo
[PAPER][ABIERTO]   ETHUSDT              | dir=LONG entry=3241.2500
[PAPER][ERROR]     SOLUSDT              | <excepción>
```

Los rechazos también se acumulan en `paper_trader.rejected` (lista en memoria).
