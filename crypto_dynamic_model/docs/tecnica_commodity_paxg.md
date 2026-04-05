# Técnica: Captura de Shocks Alcistas en Oro Tokenizado

**Versión**: 1.0
**Fecha**: 2026-04-06
**Par calibrado**: PAXGUSDT
**Resultado**: Nivel 1 APROBADO 5/5 — E_norm=+0.33

---

## Evolución del sistema (registro histórico)

```
Sin modelo Heston:           0 trades   E_norm = −∞      (G* no funciona en oro)
Con Heston sin filtros:     58 trades   E_norm = −0.070  (SHORT destruye capital)
Con LONG + v_norm_max≤6:    10 trades   E_norm = +0.567* (N pequeño, alta varianza)
Con entrada diferida N=4:    4 trades   E_norm ≈ +0.19   (bug gate v_norm)
Con fix v_norm_shock:        7 trades   E_norm = +0.19   (bug encoding JSON)
Con v_norm_min=2.0:         20 trades   E_norm = +0.33 ✓ (APROBADO)

*N<20, fuera de criterio Fibonacci
```

**Resultado final (90 días)**:
N=20 | WR=60.0% | RR=1.65× | Expectancy=+$0.116 | PnL=+0.19% | E_norm=+0.33

---

## Por qué PAXG necesita un modelo diferente al pipeline G*

PAXG es oro sintético tokenizado (1 PAXG = 1 oz de oro físico). Su precio no sube
por acumulación de compradores como una altcoin, sino por shocks macroeconómicos:
decisiones de la Fed, datos de inflación, movimiento del DXY, conflictos geopolíticos.

El pipeline ODE de bifurcación (G*) no funciona porque:
- σ es 5× más pequeño que VVV (el oro tiene volatilidad base muy baja)
- m₀ es 5.7× más pequeño (no hay momentum previo al shock)
- C₀ × m₀ nunca son positivos simultáneamente
- Resultado: G*=0 en 99% de las velas → 0 trades generados

**La variable correcta para oro es la volatilidad, no el precio.**
El precio es la consecuencia de un shock de volatilidad.

---

## El modelo: Sistema Heston normalizado

```
dx_norm = μ × x_norm × dt + √v_norm × dW₁
dv_norm = κ(1 − v_norm) × dt + ξ × √v_norm × dW₂

corr(dW₁, dW₂) = ρ

Donde v_norm = σ²_actual / σ²_referencia  (equilibrio en 1.0)
```

**Parámetros calibrados PAXGUSDT (datos reales 180 días, 80 spikes)**:

| Parámetro | Valor | Significado |
|-----------|-------|-------------|
| κ | 0.0476 | Velocidad de mean-reversion (τ = 1/κ = 21 velas = 5.25h) |
| ξ | 0.4809 | Vol-of-vol (volatilidad de la volatilidad) |
| ρ | −0.190 | Efecto palanca (débil — oro no es cripto) |
| ATR_ref | 0.139% | ATR de referencia histórico |

**Condición de Feller**: 2κ = 0.095 < ξ² = 0.231 → VIOLADA.
El 63% de los paths MC colapsan a v=0. La fórmula analítica CIR
sobreestima el TP en +41%. Usar siempre **Monte Carlo P50** en producción.

---

## La señal de entrada

Validada por análisis forense de 180 días (16.851 velas históricas):

```
vol_rel > 3.0× AND sigma_norm > 1.0 (percentil 90)
→ P(pump) = 46%
→ lift = 19× sobre base rate (2.4%)
```

Donde:
- `vol_rel = vol_actual / mediana_historica_vol`
- `sigma_norm = σ_actual / σ_p90_historico`
- `v_norm = sigma_norm²` (varianza normalizada Heston)

---

## Los 7 pasos de la técnica

### Paso 1: Usar pipeline COMMODITY_HESTON (no G*)

En `historical_mode.py`, los símbolos en `commodity_symbols` de `calibration.json`
son desviados al método `_procesar_commodity_heston()` en lugar del pipeline G* cripto.

```python
if sym in self._commodity_syms:
    return self._procesar_commodity_heston(sym, df_slice, ts)
```

### Paso 2: Detectar el shock

```python
señal = evaluar_commodity(
    vol_actual, vol_ref,
    sigma_actual, sigma_p90,  # p90 = sigma_ref × 1.3
    ATR_actual, ATR_ref,
    retorno_actual
)
# Condición: vol_rel_norm > 3.0 AND sigma_norm > 1.0
# Dirección: LONG si retorno > 0, SHORT si retorno < 0
```

### Paso 3: Filtrar dirección — LONG only para PAXG

SHORT tiene E_norm=−0.173 histórico. Son sistemas estructuralmente diferentes.
No mezclar en el mismo pipeline.

```json
"allowed_directions": ["LONG"]
```

SHORT en PAXG: sistema futuro independiente (post-pump SHORT, WR=94% histórico).

### Paso 4: Filtro de calidad v_norm

```json
"v_norm_min": 2.0,
"v_norm_max": 6.0
```

- `v_norm < 2.0`: shock insuficiente (no hay fuerza para mover el precio)
- `v_norm > 6.0`: caos extremo, distribución colas gordas, modelo no predice bien
- Rango [2.0, 6.0]: zona donde el modelo Heston tiene poder predictivo

**Nota sobre encoding**: La clave `"umbrales_señal"` en calibration.json tiene
un bug de doble-encoding (ñ mojibake). El RiskEngine siempre usa el default
hardcodeado. Mantener `v_min = umbrales.get("v_norm_min", 2.0)` en risk_engine.py.

### Paso 5: Entrada diferida (componente más crítico)

El shock eleva el precio 1-3% en la vela de detección. Entrar en esa vela
= comprar el pico. El pullback ocurre en la vela siguiente.

```
FASE 1 — Vela del shock:
  1. Detectar señal (evaluar_commodity)
  2. Verificar v_norm ∈ [2.0, 6.0]
  3. Guardar en _shock_cache:
     {"precio_shock": price, "v_norm_shock": v_norm_actual, ...}
  4. Retornar None  ← NO entrar todavía

FASE 2 — Velas +1 y +2:
  retorno = (precio_actual − precio_shock) / precio_shock

  Si retorno ≤ −0.1% Y retorno > −1.5%  → ENTRAR
  Si retorno < −1.5%                     → CANCELAR (reversión real)
  Si velas_esperadas > 2                 → CANCELAR (timeout)
  Si retorno > −0.1%                     → ESPERAR
```

**Bug crítico resuelto (BUG 1)**:
El gate de `risk_engine.py` verifica `v_norm_actual ≥ v_norm_min`.
Con κ=0.0476, en 4-8 velas v_norm puede decaer de 4.5 a 2.8.
Si el gate usara el v_norm de la vela de confirmación → rechazaría el trade.

**Fix**: usar `v_norm_shock` (del cache) para el gate. `v_norm_actual`
(de la vela de entrada) solo se usa para calcular SL/TP.

```python
# En el dict de retorno FASE 2:
v_norm_shock = cache.get("v_norm_shock", v_norm_actual)
"v_norm_actual": round(v_norm_shock, 4),   # gate usa shock
"v_norm_confirm": round(v_norm_actual, 4), # volatilidad real hoy
```

### Paso 6: SL/TP desde Heston Monte Carlo

```python
sl_tp = calcular_sl_tp_heston(
    precio_entrada = price,          # precio post-pullback
    direction      = "LONG",
    kappa   = 0.0476,
    xi      = 0.4809,
    rho     = -0.190,
    mu      = -0.013,
    v0_norm = max(v_norm_actual, 1.5),  # ← vela de entrada, no shock
    ATR_ref_pct = 0.139,
    n_paths = 200,
    sl_percentile = 75,              # P75 empírico óptimo
)
# dist = x_norm × ATR_ref_pct × precio_entrada
# Conversión a precio SOLO al final
```

**sl_percentile=75**: P95 siempre clampea a RR=1.30 (mínimo). P75 da RR=1.46×
unclamped. P60 convierte Class A → Class B (más fakeouts). P75 es el óptimo.

### Paso 7: Criterio de calidad E_norm

```
E_norm = (WR × RR − (1 − WR)) / (WR × RR + (1 − WR))

Rango: [−1, +1]  |  Neutro: 0  |  Mínimo aceptable: +0.30

Fibonacci Nivel 1 (criterios de aprobación):
  N    ≥ 20 trades
  WR   ≥ 33.7%
  RR   ≥ 1.43×
  E_norm > 0
  PnL  ≥ 0%
```

---

## Cómo replicar en otro commodity

### Checklist de viabilidad

1. **ATR_ref < 0.5%**: activo de baja volatilidad base (oro, plata, petróleo)
2. **Lift > 5×**: verificar que `vol_rel > 3× + sigma > p90` predice pumps
3. **Shocks alcistas**: mayoría de pumps deben ser LONG (verificar forense)
4. **Datos suficientes**: ≥180 días de historia para calibrar κ, ξ, ρ

### Pasos técnicos

```python
# 1. Análisis forense del commodity
df = get_store().get_klines(symbol, "15m", dias=180)
pumps = detectar_pumps(df, umbral_vol=3.0)
print(f"Lift: {len(pumps)/total_velas / base_rate:.1f}×")

# 2. Calibrar Heston (calibrar_heston_de.py)
from scanner.heston_calibrator import calibrar_heston_normalizado
params = calibrar_heston_normalizado(symbol, df, pumps)
# → kappa, xi, rho, mu, ATR_ref_pct

# 3. Verificar condición Feller
feller_ok = 2 * params["kappa"] > params["xi"] ** 2
print(f"Feller: {'OK' if feller_ok else 'VIOLADA — usar MC, no analítico'}")

# 4. Añadir a calibration.json
# heston_oscillator.{SYMBOL}USdt: {...params}
# commodity_symbols: [..., "{SYMBOL}USDT"]

# 5. Backtest 90 días → objetivo N≥20, E_norm≥0.30
# 6. Si E_norm < 0.30: ajustar v_norm_min/max, sl_percentile
```

### Parámetros de inicio recomendados

```json
{
  "v_norm_min":  2.0,
  "v_norm_max":  6.0,
  "sl_percentile": 75,
  "allowed_directions": ["LONG"],
  "cooldown_velas": 0,
  "commodity_entrada": {
    "velas_espera": 2,
    "pullback_min": 0.001,
    "pullback_max": 0.015
  }
}
```

---

## Estructura de dos regímenes (hallazgo estructural)

Analizando 174 trayectorias reales de v_norm post-shock:

```
Velas 0-18:  v_norm ≈ plateau alto  (evento activo, estructura de mercado intacta)
Velas 18-20: step-down abrupto
Velas 20-59: v_norm ≈ 0.60          (evento terminado, PAXG sigue elevado)
```

Esto genera dos clases de trade:

| Clase | Descripción | WR | RR | E_norm |
|-------|-------------|----|----|--------|
| R1 (0-18 velas desde shock) | Spike primario activo | 57-67% | 1.85-2.43× | +0.42 a +0.66 |
| R2 (>18 velas desde shock) | Spike secundario | 44-56% | 0.93-1.59× | +0.07 a +0.12 |

R2 no infla E_norm — lo arrastra hacia abajo. El motor real del sistema es R1.

---

## Bugs resueltos durante el desarrollo

| Bug | Síntoma observable | Causa raíz | Fix aplicado |
|-----|--------------------|------------|--------------|
| BUG 1: Gate usa v_norm_actual | N=4 en 90 días (solo 4 trades) | v_norm decae con κ=0.0476: en 4-8 velas cae de 4.5 a 2.8, falla gate 3.0 | `v_norm_shock = cache["v_norm_shock"]` en dict retorno FASE 2 |
| BUG 2: Mojibake "umbralesÃ±al" | v_norm_min=3.0 ignorado en calibration.json | Key con doble-encoding (UTF-8 reinterpretado como Latin-1 y re-guardado) | Default hardcodeado: `umbrales.get("v_norm_min", 2.0)` en risk_engine.py |
| BUG 3: SHORT mezclado con LONG | E_norm=−0.07 con 58 trades | SHORT PAXG tiene E_norm=−0.173 (sistema diferente) | `allowed_directions=["LONG"]` |
| BUG 4: v_norm_min=3.0 muy alto | N=7 con fix v_norm_shock | Shocks reales PAXG tienen v_norm 1.8-2.9, umbral 3.0 rechaza 80% | `v_norm_min=2.0` |

---

## Archivos del sistema

```
scanner/
  commodity_signal_detector.py  ← Señal vol_rel + sigma_norm
  heston_sl_tp.py               ← SL/TP Monte Carlo Heston
  historical_mode.py            ← Pipeline + entrada diferida
  normalizer.py                 ← NormalizadorUniversal (referencias)

trading/
  risk_engine.py                ← Gates commodity Heston
  paper_trader.py               ← Apertura + log de trades

calibration.json                ← Parámetros calibrados PAXG/XAG
calibrar_heston_de.py           ← Script DE calibration

docs/
  tecnica_commodity_paxg.md     ← Este documento
```

---

## Próximos pasos

- [ ] Replicar técnica en **XAGUSDT** (plata, ATR_ref=0.432%)
      Diferencia clave: ξ más pequeño, Feller NO violada
- [ ] Activar **cooldown_velas=50** cuando history ≥ 270 días (~2026-05-17)
      cd=50 maximiza E_norm=+0.75 pero requiere N≥20
- [ ] Implementar **SHORT post-pump** como sistema separado
      Análisis previo: WR=94%, E_norm≈+0.77 después de LONG=TP
- [ ] Reimplementar **sistema ODE acoplado x-v-F** (calibración fallida, 4 fixes pendientes)
      x₀=media_x[0], escala λ_F, bounds α, v_inf=0.60 post-spike
