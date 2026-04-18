# Crypto Dynamic Model — Unified Analyzer v1.0

Bot de trading algoritmico para **Binance Futures (USDT-M perpetuos)** que detecta acumulacion y construccion de momentum antes de movimientos explosivos. Combina modelos de ecuaciones diferenciales ordinarias (ODE), Early Warning Signals (EWS) de teoria de bifurcacion y un Hidden Markov Model (HMM) para clasificacion de regimen de volatilidad.

Opera actualmente en **paper trading** (`DETECTION_ONLY=true`).

---

## Estado actual

| Metrica | Valor |
|---|---|
| Tests sinteticos | 13/15 PASS (Test 4 BEAR off, Test 10 Diferida off) |
| Win Rate | ~36.7% |
| RR Real | 1.78x |
| Expectancy | +0.025 por trade |
| Trades calibracion | 4,506 |
| Trades simulados | 116,801 |
| Para live trader | WR >= 55%, PF >= 1.5, 2+ semanas paper |

---

## Estrategia

El sistema ejecuta dos bots en paralelo:

- **Bot 1** (hilo principal): Scanner de momentum sincrono en timeframe 1H. Escanea ~100 altcoins buscando condiciones de pre-pump mediante modelo ODE.
- **Bot 2** (hilo daemon): Detector de Pump & Dump asincrono en timeframe 1M via WebSocket.

Ambos comparten estado a traves de `SharedPDState` (thread-safe).

### Senales generadas

| Senal | Condicion |
|-------|-----------|
| HIGH_PROB_PUMP | Maxima probabilidad — 4 componentes activos |
| MOMENTUM_BUILD | Momentum en construccion (2-3 componentes) |
| ACCUMULATION | Energia pre-pump acumulandose |
| LATE_ENTRY | Ya en movimiento, mayor riesgo |
| SHORT_REVERSAL | Reversion para posiciones cortas |

### Modelo ODE

```
dP/dt = (k1*dA/dt + k2*ATR + k3*Vol + k4*Mom) / eta
```

Implementado con Ridge Regression. El score resultante (0-100) se pondera con:

| Componente | Peso |
|------------|------|
| MA Alignment | 30.51% |
| ATR Compression | 19.97% |
| Volume | 17.40% |
| Energy | 17.13% |
| Momentum | 14.98% |

---

## Estructura del proyecto

```
crypto_dynamic_model/                   <- RAIZ DEL PROYECTO
│
├── main_unified.py                     <- Entry point LIVE + HISTORICO
│
├── config/
│   ├── calibration.json                <- Pesos, Kelly, Markov, ODE, EWS (PRODUCCION)
│   ├── calibration_inner.json          <- Config alternativa (main.py)
│   ├── calibrator.py                   <- Script de calibracion manual
│   └── calibration_backup/             <- Backups automaticos
│
├── crypto_dynamic_model/               <- Paquete Python principal
│   ├── main.py                         <- Entry point secundario
│   ├── run_backtest_full.py            <- Lanzador de backtest completo
│   │
│   ├── scanner/
│   │   ├── momentum_scanner.py         <- Score ODE+EWS, clasificacion HPP/MOM/ACCUM
│   │   ├── live_mode.py                <- Motor 9 threads de produccion
│   │   ├── historical_mode.py          <- Simulacion historica (backtest)
│   │   ├── bs_taker.py                 <- Buy/Sell taker ratio real
│   │   ├── diagnostics.py              <- Panel de diagnostico UI
│   │   ├── sector_detector.py          <- Activaciones sectoriales
│   │   └── session_config.py           <- Configuracion de sesion
│   │
│   ├── trading/
│   │   ├── risk_engine.py              <- 16 gates + Kelly sizing + SL/TP
│   │   ├── paper_trader.py             <- Ciclo de vida Pool B + BasketManager Pool A
│   │   ├── trade_logger.py             <- CSV 43 cols + JSONL thread-safe
│   │   ├── stats_engine.py             <- WR, PF, health score cada 5min
│   │   ├── binance_calibrator.py       <- Recalibracion automatica cada 6h
│   │   ├── kelly_optimizer.py          <- Optimizacion de Kelly fraction
│   │   ├── leverage_optimizer.py       <- Leverage optimo por regimen
│   │   ├── macro_filter.py             <- CandlePatternAI + tendencia 1d
│   │   ├── harvest_cycle.py            <- Harvest de ganancias (umbral 200 USDT)
│   │   ├── pool_capital_tracker.py     <- Split capital 40% Pool A / 60% Pool B
│   │   ├── regime_detector.py          <- HMM shadow mode
│   │   └── live_trader.py              <- PLACEHOLDER (NotImplementedError)
│   │
│   ├── model/
│   │   ├── dynamic_model.py            <- Ridge regression ODE
│   │   └── market_energy.py            <- Ratio energetico OI/liquidity
│   │
│   ├── analysis/
│   │   ├── jenkins_parabolic.py        <- Deteccion de fuerza parabolica
│   │   ├── jens_score.py               <- Jens quality score (Gate 11)
│   │   ├── pump_detector.py            <- Deteccion P&D (Z, dZ/dt, d2Z/dt2)
│   │   └── pipeline_analysis.py        <- Analisis de pipeline A/B/C
│   │
│   ├── features/
│   │   ├── derivatives.py              <- Features de derivados
│   │   ├── liquidity.py                <- Metricas de liquidez
│   │   ├── open_interest.py            <- Open interest
│   │   └── volatility.py               <- Features de volatilidad
│   │
│   ├── training/                       <- Entrenamiento de modelos ML
│   │   ├── ai_entry.py                 <- CandlePatternAI
│   │   ├── hmm_trainer.py              <- Entrenamiento HMM
│   │   └── models/                     <- Modelos .pkl entrenados
│   │
│   ├── tests/
│   │   ├── synthetic_test.py           <- 15 tests + calibracion (CRITICO)
│   │   ├── diagnostico_rechazos.py     <- Analisis de rechazos
│   │   └── ...
│   │
│   ├── visualization/
│   │   └── market_3d_plot.py           <- Plot 3D de mercado
│   │
│   └── data/
│       ├── binance_connector.py        <- Conector CCXT Binance
│       ├── market_store.py             <- Almacen local OHLCV
│       └── sector_map.json             <- Mapa de sectores
│
├── crypto_pd_detector/                 <- Bot 2: detector P&D asincrono (1m)
│   ├── requirements.txt               <- Dependencias del proyecto
│   ├── .env.example                    <- Template de variables de entorno
│   └── .env                            <- Configuracion activa
│
├── data/                               <- Datos persistentes
│   ├── basket_state.json               <- Estado basket Pool A
│   ├── session_config.json             <- Config de sesion activa
│   └── scan_history/                   <- Historial de scans
│
├── results/
│   ├── trades/
│   │   ├── paper_trades.csv            <- Historial de trades (NO BORRAR)
│   │   └── trades_log.jsonl            <- Log JSONL completo
│   └── simulation_results/             <- CSVs de backtests
│
├── logs/                               <- Logs del sistema
│
└── docs/
    └── documentacion_tecnica_bot.pdf   <- Documentacion tecnica
```

---

## Requisitos

- Python 3.9+
- Cuenta Binance con API key (testnet o produccion)

### Dependencias

```
ccxt>=4.3.0
websockets>=12.0
pandas>=2.0.0
numpy>=1.24.0
ta>=0.11.0
pandas-ta>=0.3.14b0
rich>=13.0.0
aiohttp>=3.9.0
sqlalchemy>=2.0.0
python-telegram-bot>=21.0.0
python-dotenv>=1.0.0
aiosqlite>=0.19.0
```

---

## Instalacion

```bash
# 1. Crear entorno virtual
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Linux/Mac

# 2. Instalar dependencias
pip install -r crypto_pd_detector/requirements.txt

# 3. Configurar variables de entorno
cp crypto_pd_detector/.env.example crypto_pd_detector/.env
```

Editar `.env`:

```env
BINANCE_API_KEY=tu_api_key
BINANCE_SECRET=tu_secret
USE_TESTNET=true
DETECTION_ONLY=true
INITIAL_CAPITAL=10000
```

Variables opcionales:

```env
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=
DISCORD_WEBHOOK_URL=
COINGECKO_API_KEY=
```

---

## Uso

### Verificar sistema (siempre primero)

```bash
python crypto_dynamic_model/tests/synthetic_test.py
# Esperado: 13/15 PASS (Test 4 BEAR y Test 10 Diferida fallan por estar deshabilitados)
```

### Paper trading en vivo

```bash
python main_unified.py
```

Menu interactivo:
- `[1] MODO LIVE` — Operacion en tiempo real contra Binance
- `[2] MODO HISTORICO` — Backtest con datos historicos

En modo live se configuran: capital, max trades y porcentaje de capital desplegado.

### Otros comandos

```bash
# Modo live alternativo (solo Bot 1)
python crypto_dynamic_model/main.py

# Backtest rapido
python crypto_dynamic_model/run_backtest_full.py

# Calibracion automatica
python crypto_dynamic_model/tests/synthetic_test.py --apply-params

# Diagnostico de rechazos
python crypto_dynamic_model/tests/diagnostico_rechazos.py

# Recalibracion manual
python config/calibrator.py
```

Interfaz: terminal con Rich (paneles en tiempo real). Salir con Ctrl+C.

---

## Configuracion (calibration.json)

### Parametros principales

| Parametro | Valor | Descripcion |
|-----------|-------|-------------|
| win_rate | 0.367 | Win rate historico global |
| rr_real | 1.78 | Risk/Reward real promedio |
| kelly_fraction | 0.01 | Quarter-Kelly |
| leverage_optimo | 1 | Sin apalancamiento en produccion |
| SCORE_MIN_OPEN | 50 | Score minimo para abrir trade |
| TP1_ATR_MULT | 2.5 | Take Profit 1 (cierra 40%) |
| TP2_ATR_MULT | 4.5 | Take Profit 2 (cierra 35%) |
| TP3_ATR_MULT | 8.0 | Take Profit 3 (cierra 25%) |
| ode_config.enabled | true | Gate G* activo |
| ews_config.enabled | false | EWS en log-only |

### Costos de trading (Binance Futures)

| Concepto | Valor |
|----------|-------|
| Taker fee | 0.040% |
| Maker fee | 0.020% |
| Slippage | 0.030% |
| Funding rate (8h) | 0.010% |
| Round-trip total | ~0.08% |

### Mejores/peores horas (UTC)

- **Mejores**: 14, 15, 6, 5, 7, 0, 4, 3
- **Peores**: 22, 20, 16, 17

---

## Gestion de riesgo

### 16 Gates de decision

1. Min Jens Score (35+)
2. Min Risk/Reward (1.5x)
3. Min volumen 24h ($2M)
4. Max variacion 24h
5. Ratio compradores/vendedores
6. Limite funding rate
7. Filtro BEAR (deshabilitado)
8. Deteccion fuerza parabolica (Jenkins)
9. Validacion direccion momentum
10. Filtro macro (tendencia diaria + CandlePatternAI)
11. Posicionamiento Kelly
12. Bifurcacion EWS (solo log)
13. Gates energia ODE (G*)
14. Tracking activacion sectorial
15. Drawdown / perdida diaria
16. Rachas de perdidas consecutivas

### Circuit breakers

| Condicion | Accion |
|-----------|--------|
| Perdida diaria > 5% | Pausa 24 horas |
| 3 losses consecutivos | Pausa 2 horas |
| Drawdown > 8% | Pausa total (resume al 5%) |

### Stops y Take Profits (basados en ATR)

| Nivel | Multiplicador ATR | Accion |
|-------|--------------------|--------|
| Stop Loss | 1.5x (normal) a 2.5x (baja vol) | Cierre total |
| TP1 | 2.5x | Cierra 40% posicion |
| TP2 | 4.5x | Cierra 35% posicion |
| TP3 | 8.0x | Cierra 25% posicion |
| Trailing Stop | 1.5x | Activo tras TP1 |

### Capital management

- **Pool A (40%)**: Baskets coordinados con gestion conjunta
- **Pool B (60%)**: Trades individuales con harvest cycling
- **Harvest Cycle**: Cierre de posiciones rentables en umbrales de 200 USDT
- **Max posiciones**: 20 simultaneas
- **Max capital desplegado**: 50%

---

## Componentes especiales

| Componente | Descripcion |
|------------|-------------|
| Heston Oscillator | Modelo de volatilidad estocastica para PAXGUSDT y XAGUSDT |
| HMM Regime Detector | Clasifica mercado en EXTREME/HIGH/NORMAL/LOW volatilidad |
| Jenkins Parabolic | Deteccion de fuerza parabolica para movimientos extremos |
| CandlePatternAI | Red neuronal para patrones de velas (filtro macro) |
| Sector Detector | Identifica activaciones sectoriales coordinadas |

---

## Componentes deshabilitados

| Componente | Estado | Prerequisito para activar |
|------------|--------|---------------------------|
| BEAR Filter (Gate 7b) | Deshabilitado | Descomentar lineas 508-511 risk_engine.py |
| EWS Gate (Gate 12c) | Log-only | Phi_max > 0.50 en >= 500 ciclos de produccion |
| Entrada diferida | Desactivada | Validacion adicional con datos recientes |
| Live Trader | Placeholder | WR >= 55% + PF >= 1.5 + 2+ semanas paper |

---

## Criterios para pasar a Live

- Paper trading >= 2 semanas
- Win Rate >= 55%
- Profit Factor >= 1.5
- Max Drawdown <= 10%
- Total trades >= 20

---

## Persistencia y recuperacion

El bot persiste su estado completo en JSON para recuperarse de crashes:
- `data/basket_state.json` — Estado de baskets Pool A
- `data/session_config.json` — Configuracion de sesion activa
- `results/trades/paper_trades.csv` — Historial completo de trades
- `results/trades/trades_log.jsonl` — Log detallado JSONL (43 columnas)
