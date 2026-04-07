# Guia de replicacion — nuevo commodity

**Version**: 1.0
**Fecha**: 2026-04-07
**Basado en**: PAXG (proceso completo documentado)

## Tiempo estimado: 2-3 sesiones de trabajo

---

## PASO 1 — Diagnostico inicial (30 min)

```bash
python run_single_pair.py --symbols XAGUSDT --dias 90
```

Verificar:
- Pre-warmup OK (no "0 velas < 200")
- Trades generados (objetivo: N>=20)
- E_norm inicial

Si pre-warmup falla:
- Verificar historial disponible en MarketStore
- Reducir dias de backtest si es necesario

---

## PASO 2 — Calibrar v_norm_max (60 min)

XAG tiene distribucion de v_norm diferente a PAXG.
NO copiar v_norm_max=6.0 de PAXG.

```python
from data.market_store import get_store
import numpy as np

store = get_store()
df = store.get_klines('XAGUSDT', '15m', dias=180)
ret = df['close'].pct_change()
v   = ret.rolling(20).var() * 10000
vr  = v.rolling(500, min_periods=100).median()
vn  = v / (vr + 1e-10)

for p in [50, 75, 90, 95, 99]:
    print(f"p{p}: {np.nanpercentile(vn.dropna(), p):.2f}")
```

Usar p90 como v_norm_max candidato.
Verificar con grid search v_norm_max in [4, 6, 8, 10, 15].

---

## PASO 3 — Calibrar parametros Heston (90 min)

NO usar kappa=0.0476 ni xi=0.481 de PAXG.
Calibrar desde datos reales de XAG:

```bash
python calibrar_heston_de.py --symbol XAGUSDT --maxiter 50 --popsize 8
```

Verificar condicion de Feller: 2*kappa > xi^2

Actualizar calibration.json:
```json
"heston_oscillator": {
  "XAGUSDT": {
    "kappa": "[valor calibrado]",
    "xi":    "[valor calibrado]",
    "rho":   "[valor calibrado]",
    "v_norm_max": "[p90 calculado]",
    "allowed_directions": ["LONG"],
    "blocked_hours_utc": "[calibrar con datos XAG]"
  }
}
```

---

## PASO 4 — Blocked hours (60 min)

XAG puede tener horas de fakeout diferentes a PAXG.
NO copiar [8, 13, 14].

```python
# Correr backtest por hora UTC para XAG
# Buscar horas con WR < 40% en ventanas de 180d
# Validar con cross-window (2 ventanas independientes)
```

Solo bloquear horas que fallen en AMBAS ventanas.

---

## PASO 5 — Backtest baseline (30 min)

```bash
python run_single_pair.py --symbols XAGUSDT --dias 90
```

Objetivo minimo:
- N >= 20
- E_norm > 0
- PnL >= 0%

Si E_norm < 0:
- Analizar razones de salida (SL vs TP)
- Verificar allowed_directions=["LONG"] (o probar SHORT si ratio_down_up > 1.5)
- Ajustar v_norm_max

---

## PASO 6 — Feature engineering (120 min)

Con N>=100 de historial, buscar equivalentes.
NO asumir que son los mismos que PAXG.

Variables a probar:
- sigma_norm: threshold puede ser diferente a 1.33
- shock_duration: threshold puede ser diferente a 2
- hora_utc: XAG puede tener sesion diferente (es plata, no oro)
- activation_delay: verificar delay=1 vs delay=2

Usar feature_engineering_ab.py adaptado para XAGUSDT.

Criterio para implementar un filtro:
- E_norm mejora >= +0.05
- N no cae por debajo de 100
- Walk-forward estable (3 ventanas)
- Bootstrap CI90 no cruza cero

---

## PASO 7 — Sistema dual (60 min)

Si los features funcionan, construir sistema dual:

```python
# Verificar leakage:
premium = score>=3 AND filtro_XAG
ratio   = premium_dentro_filtro / premium_total
# ratio >= 0.95 para implementar
```

Simulacion de equity:
- Comparar plano vs dual 1.5x vs dual 2.0x
- Criterio principal: Calmar (PnL% / MaxDD%)
- Implementar solo si Calmar_dual > Calmar_plano * 1.05

---

## PASO 8 — Monitor (30 min)

Extender PaxgMonitor o crear instancia para XAG:

```python
monitor = PaxgMonitor(csv_path, cal_path, symbol="XAG/USDT")
monitor.imprimir_dashboard()
```

---

## CHECKLIST ANTES DE PRODUCCION

- [ ] Pre-warmup OK en 90 dias
- [ ] N >= 100 en backtest historico
- [ ] E_norm >= +0.20
- [ ] Walk-forward sin degradacion
- [ ] Filtro calidad implementado y validado
- [ ] v_norm_max calibrado desde datos propios
- [ ] blocked_hours calibrados desde datos propios
- [ ] Parametros Heston calibrados con DE desde datos propios
- [ ] Sistema dual validado (si aplica)
- [ ] Monitor funcionando
- [ ] Tests PASS

---

## LO QUE NO HACER

- Copiar v_norm_max=6.0 de PAXG
- Copiar sigma_norm_min=1.33 de PAXG
- Copiar kappa/xi/rho de PAXG
- Copiar blocked_hours de PAXG
- Asumir que la sesion horaria optima es la misma
- Implementar filtros con N < 50
- Combinar PAXG y XAG en el mismo analisis
  para compensar N bajo de uno con el otro
- Saltar el paso de feature engineering
  "porque PAXG ya lo tiene"
- Usar los mismos thresholds sin validar

---

## PARAMETROS QUE SI SE COMPARTEN

Estos son universales (validados en el modelo Heston):
- VOL_MIN = 3.0 (umbral de senal vol_rel)
- SIG_MIN = 1.0 (umbral de senal sigma_norm)
- V_MIN = 2.0 (v_norm minimo para shock)
- Pullback: -0.1% a -1.5% en 1-2 velas
- SL/TP: Heston Monte Carlo normalizado (200 paths)
- RR_MIN = 1.30 (garantia minima)
- sl_percentile = 75 (no 95)

Estos parametros salen de la estructura del modelo SDE,
no de PAXG especificamente, por eso son transferibles.
