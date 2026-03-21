# DESIGN PROMPT — Integración Stats Engine + IA + Tabs [5] y [6]
## Objetivo: cerebro estadístico en tiempo real alimentando la IA con historial completo

---

## VISIÓN GENERAL

```
FUENTES DE DATOS
─────────────────────────────────────────────────────────────────
  paper_trades.csv          ← trades reales del bot (sesión actual)
  backtest_history.csv      ← 90 días de historial simulado (backtest_full.py)
  OHLCV Binance 15m/1h      ← velas históricas en tiempo real

          ↓ combinados
  ┌─────────────────────┐
  │   STATS ENGINE      │ ← stats_engine.py
  │  quality_score/trade│    corre cada vez que cierra un trade
  │  features históricas│    + re-scan completo cada 30 min
  └────────┬────────────┘
           │
    ┌──────┴──────┐
    ↓             ↓
┌───────┐    ┌──────────┐
│ Tab 5 │    │  Sampler │ ← sampler_v2.py
│ Stats │    │mejorado  │    usa quality_score como label
└───────┘    └────┬─────┘    añade features del stats engine
                  ↓
            ┌──────────┐
            │ IA train │ ← train_ai.py (sin cambios)
            │ LightGBM │
            └────┬─────┘
                 ↓
         ┌───────────────┐
         │ CandlePattern │ ← ai_inference_thread
         │ AI en vivo    │    predice sobre top20 cada 60s
         └───────┬───────┘
                 ↓
            ┌──────────┐
            │  Tab 6   │
            │    IA    │
            └──────────┘
```

---

## PARTE 1 — DATOS HISTÓRICOS: backtest como fuente de entrenamiento

### 1.1 — Fix en backtest_full.py: guardar MAE, MFE, signal_price

El backtest simula el bot vela a vela sobre 90 días. Ya calcula SL/TP/trailing.
Necesita guardar las mismas columnas críticas que el paper trader:

```python
# Columnas a AÑADIR en backtest_full.py al cerrar cada trade:
"signal_price"    : precio de la vela de entrada (close de la vela donde se detectó)
"max_price_seen"  : máximo precio visto durante el trade (para MFE)
"min_price_seen"  : mínimo precio visto durante el trade (para MAE)
"quality_score"   : calculado al cierre (ver fórmula en sección 2.3)
```

El output del backtest se guarda en `data/backtest_history.csv` con exactamente
las mismas columnas que `paper_trades.csv` — así el stats engine puede leer ambos
con el mismo código.

### 1.2 — Fix en trade_logger.py: mismas columnas nuevas

```python
# Añadir a COLUMNS en trade_logger.py:
"signal_price", "max_price_seen", "min_price_seen", "quality_score"

# Añadir al dataclass Trade en paper_trader.py:
signal_price  : float = 0.0   # precio del scanner al detectar señal
quality_score : float = 0.0   # calculado al cierre por stats engine
```

### 1.3 — Dataset combinado para IA

```python
# stats_engine.py — función de carga unificada:
def load_all_trades(
    paper_csv    : str = "paper_trades.csv",
    backtest_csv : str = "data/backtest_history.csv",
) -> pd.DataFrame:
    """
    Combina paper trades reales + historial de backtest.
    Ambos tienen las mismas columnas — pd.concat directo.
    Añade columna 'source': 'paper' | 'backtest'
    Filtra solo event == 'CLOSE'.
    """
```

**Beneficio cuantitativo:**
- Paper trades: ~10-50 trades/semana en los primeros días
- Backtest 90 días: ~500-2000 trades según configuración
- Dataset para IA: 10-50× más grande desde el día 1

---

## PARTE 2 — STATS ENGINE: quality_score y features para IA

### 2.1 — SharedStatsState (bridge thread-safe)

Igual que `SharedPDState` para el P&D Detector, necesitamos un bridge
thread-safe para que el stats engine comparta sus resultados con:
- Tab [5] del display (lectura)
- ai_inference_thread (lectura)
- sampler_v2 (lectura para features)

```python
# En main_unified.py — añadir clase:
class SharedStatsState:
    """Bridge thread-safe entre stats_engine_thread y el display."""

    def __init__(self):
        self._lock          = threading.Lock()
        self._global_stats  : dict       = {}
        self._by_signal     : dict       = {}   # {signal_type: stats_dict}
        self._recommendations: list[dict]= []
        self._health_score  : int        = 0
        self._health_label  : str        = "SIN DATOS"
        self._last_update   : float      = 0.0
        self._entry_quality : dict       = {}   # MAE/MFE/slippage summary
        self._n_trades      : int        = 0

    def update(self, stats: dict) -> None:
        with self._lock:
            self._global_stats   = stats.get("global", {})
            self._by_signal      = stats.get("by_signal", {})
            self._recommendations= stats.get("recommendations", [])
            self._health_score   = stats.get("health_score", 0)
            self._health_label   = stats.get("health_label", "SIN DATOS")
            self._entry_quality  = stats.get("entry_quality", {})
            self._n_trades       = stats.get("n_trades", 0)
            self._last_update    = time.time()

    def get_snapshot(self) -> dict:
        with self._lock:
            return {
                "global":        dict(self._global_stats),
                "by_signal":     dict(self._by_signal),
                "recommendations": list(self._recommendations),
                "health_score":  self._health_score,
                "health_label":  self._health_label,
                "entry_quality": dict(self._entry_quality),
                "n_trades":      self._n_trades,
                "last_update":   self._last_update,
            }
```

### 2.2 — stats_engine_thread

```python
# En main_unified.py:
def stats_engine_thread(
    shared_stats : SharedStatsState,
    stop_event   : threading.Event,
    paper_trader : Any = None,
) -> None:
    """
    Thread daemon que corre el stats engine periódicamente.

    Ciclo:
      - Al arrancar: carga backtest_history.csv + paper_trades.csv
      - Cada vez que paper_trader.closed aumenta (nuevo trade cerrado):
        re-corre el análisis completo en < 2 segundos
      - Como máximo: re-scan completo cada 5 minutos aunque no haya trades nuevos

    No bloquea el display — corre en thread separado.
    """
    STATS_INTERVAL = 300   # re-scan completo cada 5 min
    last_n_closed  = 0
    last_full_scan = 0.0

    stop_event.wait(timeout=10)   # stagger: esperar que el bot arranque

    while not stop_event.is_set():
        try:
            n_closed = len(paper_trader.closed) if paper_trader else 0
            now      = time.time()
            should_run = (
                n_closed != last_n_closed                   # nuevo trade cerrado
                or (now - last_full_scan) >= STATS_INTERVAL # timeout
            )

            if should_run:
                from stats_engine import run_stats_engine
                stats = run_stats_engine(
                    paper_csv    = "paper_trades.csv",
                    backtest_csv = "data/backtest_history.csv",
                    silent       = True,   # no imprimir a consola, devolver dict
                )
                shared_stats.update(stats)
                last_n_closed = n_closed
                last_full_scan = now

        except Exception:
            pass

        stop_event.wait(timeout=15)
```

### 2.3 — quality_score: el label para la IA

```python
# En stats_engine.py — calcular para cada trade cerrado:
def compute_quality_score(row: pd.Series) -> float:
    """
    Score 0.0-1.0 que mide la calidad COMPLETA del trade:
      - Entró bien (MAE bajo)
      - Capturó la ganancia disponible (MFE capturado alto)
      - RR real fue positivo

    Reemplaza el label binario ganó/perdió.
    Un trade puede ganar poco pero con MAE=0 y MFE capturado=90%
    y tener quality alto.
    Un trade puede ganar pero fue a -2% antes de recuperar
    y tener quality bajo (entrada mala aunque ganó).
    """
    atr      = row.get("atr_entry", 0.0)
    entry    = row.get("entry_price", 1.0)
    exit_p   = row.get("exit_price",  entry)
    sl       = row.get("sl", entry)
    pnl_pct  = row.get("pnl_pct", 0.0)
    direction= row.get("direction", "LONG")

    # MAE normalizado por ATR (0=perfecto, 1=tocó SL)
    if direction == "LONG":
        mae_pct = (entry - row.get("min_price_seen", entry)) / entry
        mfe_pct = (row.get("max_price_seen", entry) - entry) / entry
    else:
        mae_pct = (row.get("max_price_seen", entry) - entry) / entry
        mfe_pct = (entry - row.get("min_price_seen", entry)) / entry

    sl_dist  = abs(entry - sl) / entry if entry > 0 else 0.01
    mae_norm = min(mae_pct / sl_dist, 1.0) if sl_dist > 0 else 1.0

    # MFE capturado (cuánto del pico se llevó)
    mfe_cap  = min(pnl_pct / mfe_pct, 1.0) if mfe_pct > 0.001 else 0.0

    # RR real
    rr_norm  = min(max(row.get("rr_ratio", 0.0) / 3.0, 0.0), 1.0)

    score = (
        (1.0 - mae_norm) * 0.35   # bajo MAE = entrada limpia
        + mfe_cap        * 0.40   # alto MFE capturado = salida eficiente
        + rr_norm        * 0.25   # RR real bueno
    )
    return round(float(np.nan_to_num(score, 0.0)), 4)


# Label para IA:
def quality_to_label(score: float, threshold: float = 0.55) -> int:
    """
    score >= threshold → LABEL 1 (trade de calidad — digno de imitar)
    score <  threshold → LABEL 0 (trade de baja calidad — evitar)
    """
    return 1 if score >= threshold else 0
```

---

## PARTE 3 — SAMPLER v2: features del stats engine + quality label

### 3.1 — Nuevas features para el modelo IA

El sampler actual genera 26 features de velas. El sampler v2 añade:

```python
# sampler_v2.py — features adicionales por símbolo desde stats engine:

STATS_FEATURES = [
    # Rendimiento histórico del símbolo
    "sym_win_rate",          # win rate histórico de ese símbolo (0-1)
    "sym_avg_mae_atr",       # MAE promedio en múltiplos de ATR (calidad entrada histórica)
    "sym_avg_mfe_cap",       # MFE capturado promedio (calidad salida histórica)
    "sym_n_trades",          # número de trades históricos (confianza de la estimación)
    "sym_quality_avg",       # quality_score promedio del símbolo

    # Rendimiento por hora del día
    "hour_win_rate",         # win rate en esta hora UTC (0-1)
    "hour_expectancy",       # expectancy en esta hora (puede ser negativa)

    # Régimen de volatilidad actual
    "vol_regime_win_rate",   # win rate cuando vol_regime == actual

    # Señal de entrada
    "signal_type_quality",   # quality_score promedio de este signal_type

    # Contexto macro del stats engine
    "global_health_score",   # health score actual del bot (0-100) → /100
    "global_win_rate",       # win rate global del bot (0-1)
]
# Total features v2: 26 originales + 11 del stats engine = 37 features
```

### 3.2 — Integración en el pipeline de entrenamiento

```python
# sampler_v2.py:
def load_stats_profiles(stats_csv: str = "data/backtest_history.csv") -> dict:
    """
    Precalcula perfiles por símbolo, hora, signal_type y vol_regime.
    Retorna dict de dicts para lookup O(1) durante el sampling.
    """
    df = load_all_trades(stats_csv)
    profiles = {
        "by_symbol"     : _profile_by(df, "symbol"),
        "by_hour"       : _profile_by(df, "hour"),
        "by_signal"     : _profile_by(df, "signal_type"),
        "by_vol_regime" : _profile_by(df, "vol_regime"),
        "global"        : _global_profile(df),
    }
    return profiles

def extract_features_v2(
    df       : pd.DataFrame,
    symbol   : str,
    hour     : int,
    signal   : str,
    vol_reg  : str,
    profiles : dict,
) -> np.ndarray:
    """
    Combina las 26 features originales + 11 features del stats engine.
    Si no hay historial para un símbolo/hora, usa el promedio global.
    """
    base_feats  = extract_features(df)           # 26 originales
    stats_feats = _lookup_stats_features(        # 11 nuevas
        symbol, hour, signal, vol_reg, profiles
    )
    return np.concatenate([base_feats, stats_feats])
```

### 3.3 — Label mejorado: quality_score en vez de horizon fijo

```python
# En lugar de:
label = generate_label(df, idx, horizon=4, threshold=0.008)
# El sampler v2 usa (si el trade histórico existe):
label = quality_to_label(trade["quality_score"])

# Si no hay trade histórico para esa vela (la mayoría):
# Usar generate_label con horizon optimizado por timeframe:
HORIZON_OPTIMAL = {
    "1d":  4,    # sin cambio
    "1h":  6,    # 6h de outlook (antes 4)
    "15m": 12,   # 3h de outlook (antes 4 = 1h, demasiado corto)
}
THRESHOLD_OPTIMAL = {
    "1d":  0.012,
    "1h":  0.020,
    "15m": 0.015,
}
```

---

## PARTE 4 — AI INFERENCE THREAD

```python
# En main_unified.py:

class SharedAIState:
    """Bridge thread-safe para predicciones de la IA en tiempo real."""

    def __init__(self):
        self._lock        = threading.Lock()
        self._predictions : dict[str, dict] = {}  # {symbol: {direction, confidence, phase}}
        self._model_status: str  = "NO CARGADO"
        self._last_update : float = 0.0
        self._model_metrics: dict = {}

    def update_prediction(self, symbol: str, pred: dict) -> None:
        with self._lock:
            self._predictions[symbol] = pred
            self._last_update = time.time()

    def set_status(self, status: str, metrics: dict = None) -> None:
        with self._lock:
            self._model_status = status
            if metrics:
                self._model_metrics = metrics

    def get_snapshot(self) -> dict:
        with self._lock:
            return {
                "predictions" : dict(self._predictions),
                "status"      : self._model_status,
                "last_update" : self._last_update,
                "metrics"     : dict(self._model_metrics),
            }


def ai_inference_thread(
    shared_ai    : SharedAIState,
    state        : "LiveRankingState",
    exchange     : Any,
    stop_event   : threading.Event,
    shared_stats : SharedStatsState = None,
) -> None:
    """
    Thread daemon — corre CandlePatternAI sobre el top20 cada 60s.

    Para cada símbolo en s.ranking:
      1. Obtener df_1d (del cache _DF1D_CACHE)
      2. Obtener df_1h (fetch con límite 100 velas)
      3. Obtener df_15m (fetch con límite 100 velas)
      4. ai.predict(df_1d, df_1h, df_15m)
      5. Actualizar shared_ai

    Costo: 2 requests × 20 símbolos = 40 req/min (dentro de rate limits)
    Usa cache agresivo: df_1h y df_15m con TTL de 60s

    Si shared_stats disponible: añade health_score del stats engine
    como contexto adicional al display.
    """
    from training.ai_entry import CandlePatternAI
    from scanner.live_mode import _fetch_df_1d, _live_prices

    AI_INTERVAL = 60    # segundos entre ciclos
    _1H_CACHE : dict[str, tuple] = {}   # {sym: (ts, df)}
    _15M_CACHE: dict[str, tuple] = {}

    # Cargar modelo
    ai = CandlePatternAI()
    if ai.load():
        shared_ai.set_status("ACTIVO", ai.metrics)
    else:
        shared_ai.set_status("NO ENTRENADO")

    stop_event.wait(timeout=20)   # stagger

    while not stop_event.is_set():
        loop_start = time.time()
        if not ai.trained:
            stop_event.wait(timeout=AI_INTERVAL)
            continue

        try:
            with state.lock:
                symbols = [r["symbol"] for r in state.ranking[:20]]

            for sym in symbols:
                try:
                    now = time.time()
                    # df_1d desde cache existente
                    df_1d = _fetch_df_1d(exchange, sym)

                    # df_1h con cache propio de 60s
                    if sym not in _1H_CACHE or (now - _1H_CACHE[sym][0]) > 60:
                        _df = exchange.fetch_ohlcv(sym, "1h", limit=100)
                        if _df:
                            import pandas as pd
                            _df = pd.DataFrame(_df,
                                columns=["ts","open","high","low","close","volume"])
                            _1H_CACHE[sym] = (now, _df)
                    df_1h = _1H_CACHE.get(sym, (0, None))[1]

                    # df_15m con cache propio de 60s
                    if sym not in _15M_CACHE or (now - _15M_CACHE[sym][0]) > 60:
                        _df = exchange.fetch_ohlcv(sym, "15m", limit=100)
                        if _df:
                            import pandas as pd
                            _df = pd.DataFrame(_df,
                                columns=["ts","open","high","low","close","volume"])
                            _15M_CACHE[sym] = (now, _df)
                    df_15m = _15M_CACHE.get(sym, (0, None))[1]

                    pred = ai.predict(df_1d, df_1h, df_15m)
                    shared_ai.update_prediction(sym, pred)

                except Exception:
                    pass

        except Exception:
            pass

        elapsed = time.time() - loop_start
        stop_event.wait(timeout=max(0.0, AI_INTERVAL - elapsed))
```

---

## PARTE 5 — TAB [5] ESTADÍSTICA

### 5.1 — Función de construcción del panel

```python
# En scanner/live_mode.py — nueva función:
def build_stats_panel(shared_stats: "SharedStatsState") -> "Panel | None":
    """
    Tab [5] — Motor Estadístico en tiempo real.
    Actualización: cada vez que shared_stats cambia (trade cerrado o 5 min).
    """
    snap = shared_stats.get_snapshot()
    if snap["n_trades"] == 0:
        return Panel(
            "[dim]Sin trades aún. El stats engine arrancará cuando se cierre el primer trade.[/]",
            title="[5] ESTADÍSTICA",
            border_style="blue",
        )

    g       = snap["global"]
    eq      = snap["entry_quality"]
    recs    = snap["recommendations"]
    health  = snap["health_score"]
    label   = snap["health_label"]
    age_min = int((time.time() - snap["last_update"]) / 60)

    # Color del health score
    hcolor = "green" if health >= 60 else "yellow" if health >= 40 else "red"

    lines = []

    # ── Header ──────────────────────────────────────────────────
    lines.append(
        f"[bold {hcolor}]HEALTH: {health}/100  {label}[/]"
        f"  [dim]actualizado hace {age_min}m  N={snap['n_trades']} trades[/]"
    )
    lines.append("")

    # ── Métricas globales ────────────────────────────────────────
    exp_color = "green" if g.get("expectancy_usdt", 0) > 0 else "red"
    pf_color  = "green" if g.get("profit_factor", 0) >= 1.3 else "yellow"

    lines.append(
        f"  Expectancy  [{exp_color}]{g.get('expectancy_usdt', 0):+.2f} USDT[/]"
        f"  Win Rate  [bold]{g.get('win_rate', 0):.1%}[/]"
        f"  PF  [{pf_color}]{g.get('profit_factor', 0):.2f}[/]"
        f"  Sharpe  {g.get('sharpe', 0):.2f}"
    )
    lines.append(
        f"  TP1  {g.get('tp1_hit_rate', 0):.0%}"
        f"  TP2  {g.get('tp2_hit_rate', 0):.0%}"
        f"  SL   [red]{g.get('sl_rate', 0):.0%}[/]"
        f"  TIME {g.get('time_rate', 0):.0%}"
    )
    lines.append("")

    # ── Entrada vs Salida ────────────────────────────────────────
    if eq:
        slip_color = "green" if eq.get("avg_slippage_pct", 1) < 0.3 else "red"
        mfe_color  = "green" if eq.get("ratio_capturado", 0) > 0.6 else "yellow"
        mae_color  = "green" if eq.get("avg_mae_atr", 1) < 0.5 else "red"

        lines.append(
            f"  [bold]ENTRADA[/]  slip [{slip_color}]{eq.get('avg_slippage_pct',0):.2f}%[/]"
            f"  MAE [{mae_color}]{eq.get('avg_mae_atr',0):.2f}×ATR[/]"
            f"    [bold]SALIDA[/]  MFE cap [{mfe_color}]{eq.get('ratio_capturado',0):.0%}[/]"
            f"  devuelto {eq.get('avg_devuelto_pct',0):.2f}%"
        )
        dom = eq.get("problema_dominante", "?")
        dom_color = "red" if dom in ("ENTRADA","AMBOS") else "yellow"
        lines.append(f"  Problema dominante: [{dom_color}]{dom}[/]")
        lines.append("")

    # ── Por signal_type (compacto) ───────────────────────────────
    by_sig = snap["by_signal"]
    if by_sig:
        lines.append("  [dim]SEÑAL           N   Win%  Exp(USDT)[/]")
        for stype, sm in sorted(by_sig.items(), key=lambda x: -x[1].get("n",0)):
            if sm.get("n", 0) < 3:
                continue
            exp_c = "green" if sm.get("expectancy_usdt", 0) > 0 else "red"
            lines.append(
                f"  {stype:<16} {sm['n']:>3}  "
                f"{sm.get('win_rate',0):.0%}   "
                f"[{exp_c}]{sm.get('expectancy_usdt',0):+.2f}[/]"
            )
        lines.append("")

    # ── Top 3 recomendaciones ────────────────────────────────────
    if recs:
        lines.append("  [bold yellow]RECOMENDACIONES:[/]")
        for i, r in enumerate(recs[:3], 1):
            imp_color = "red" if r.get("impacto") == "ALTA" else "yellow"
            lines.append(
                f"  {i}. [{imp_color}]{r.get('impacto','?')}[/]  "
                f"{r.get('parametro','?')}: "
                f"{r.get('valor_actual','?')} → [bold]{r.get('valor_sugerido','?')}[/]"
                f"  [dim]{r.get('razon','')}[/]"
            )

    return Panel(
        "\n".join(lines),
        title="[bold blue][5] ESTADÍSTICA[/]",
        border_style="blue",
    )
```

---

## PARTE 6 — TAB [6] IA

### 6.1 — Función de construcción del panel

```python
# En scanner/live_mode.py — nueva función:
def build_ai_panel(
    shared_ai    : "SharedAIState",
    state        : "LiveRankingState",
    shared_stats : "SharedStatsState" = None,
) -> "Panel | None":
    """
    Tab [6] — CandlePatternAI en tiempo real.
    Muestra predicciones actuales + estado del modelo + recomendaciones IA.
    """
    snap   = shared_ai.get_snapshot()
    status = snap["status"]
    preds  = snap["predictions"]
    met    = snap["metrics"]
    age_s  = int(time.time() - snap["last_update"]) if snap["last_update"] else 0

    STATUS_COLOR = {
        "ACTIVO":       "bold green",
        "NO ENTRENADO": "bold red",
        "NO CARGADO":   "bold yellow",
    }
    sc = STATUS_COLOR.get(status, "dim")

    lines = []
    lines.append(
        f"  [{sc}]Modelo: {status}[/]"
        f"  [dim]actualizado hace {age_s}s[/]"
    )

    # Métricas del modelo
    if met:
        lines.append("")
        lines.append("  [dim]MÉTRICAS DEL MODELO (último entrenamiento):[/]")
        for tf, m in met.items():
            prec_l = m.get("precision_long", 0)
            prec_s = m.get("precision_short", 0)
            ok_l   = "green" if prec_l >= 0.60 else "red"
            ok_s   = "green" if prec_s >= 0.60 else "red"
            lines.append(
                f"  {tf:>3}  "
                f"LONG [{ok_l}]{prec_l:.0%}[/]  "
                f"SHORT [{ok_s}]{prec_s:.0%}[/]  "
                f"F1 {m.get('f1_macro',0):.0%}  "
                f"N={m.get('n_train',0):,}"
            )

    # Predicciones top20
    if preds:
        lines.append("")
        lines.append("  [dim]PREDICCIONES ACTUALES (top20 ranking):[/]")
        lines.append("  [dim]Símbolo          Dir     Conf   Fase          Votos[/]")

        with state.lock:
            ranked_syms = [r["symbol"] for r in state.ranking[:20]]

        for sym in ranked_syms:
            if sym not in preds:
                continue
            p     = preds[sym]
            d     = p.get("direction", "?")
            conf  = p.get("confidence", 0)
            phase = p.get("phase", "?")
            votes = p.get("tf_votes", {})

            dir_color = {
                "LONG": "green", "SHORT": "red", "NEUTRAL": "dim"
            }.get(d, "white")
            conf_color = "bold" if conf >= 0.62 else "dim"

            votes_str = " ".join(
                f"[{'green' if v=='LONG' else 'red' if v=='SHORT' else 'dim'}]{tf}:{v[0]}[/]"
                for tf, v in votes.items()
            )

            base = sym.split("/")[0]
            lines.append(
                f"  {base:<14}  [{dir_color}]{d:<7}[/]"
                f"[{conf_color}]{conf:.0%}[/]  "
                f"{phase:<14}  {votes_str}"
            )

    # Bloque de contexto del stats engine
    if shared_stats is not None:
        st_snap = shared_stats.get_snapshot()
        health  = st_snap.get("health_score", 0)
        h_color = "green" if health >= 60 else "yellow" if health >= 40 else "red"
        lines.append("")
        lines.append(
            f"  [dim]Stats Engine health:[/] [{h_color}]{health}/100[/]  "
            f"[dim]N={st_snap.get('n_trades',0)} trades  "
            f"fuente: paper+backtest[/]"
        )

        # IA advice basado en stats
        recs = st_snap.get("recommendations", [])
        ia_recs = [r for r in recs if r.get("impacto") == "ALTA"]
        if ia_recs:
            lines.append("")
            lines.append("  [bold yellow]LA IA RECOMIENDA (basado en stats):[/]")
            for r in ia_recs[:2]:
                lines.append(
                    f"  → {r.get('parametro','?')}: "
                    f"{r.get('valor_actual','?')} → [bold]{r.get('valor_sugerido','?')}[/]  "
                    f"[dim]{r.get('evidencia','')}[/]"
                )

    return Panel(
        "\n".join(lines),
        title="[bold magenta][6] IA[/]",
        border_style="magenta",
    )
```

---

## PARTE 7 — INTEGRACIÓN EN run_live_display y main_unified.py

### 7.1 — Cambios en LiveRankingState

```python
# view_names: añadir vistas 5 y 6
self.view_names = {
    1: "TRADING",
    2: "P&D DETECTOR",
    3: "PAPER TRADING",
    4: "JENKINS",
    5: "ESTADÍSTICA",
    6: "IA",
}
```

### 7.2 — Cambios en keyboard_listener_thread

```python
# Cambiar límites de navegación: min=1, max=6
if ch in ("1", "2", "3", "4", "5", "6"):
    s.current_view = int(ch)

elif ch2 == "K":   # flecha izquierda
    s.current_view = max(1, s.current_view - 1)
elif ch2 == "M":   # flecha derecha
    s.current_view = min(6, s.current_view + 1)    # ← era 4
```

### 7.3 — Cambios en build_status_bar

```python
_VIEWS = {
    1: ("[bold cyan][1]TRADING[/]",         "[dim][1]trading[/]"),
    2: ("[bold magenta][2]P&D[/]",          "[dim][2]p&d[/]"),
    3: ("[bold green][3]PAPER[/]",          "[dim][3]paper[/]"),
    4: ("[bold bright_green][4]JENKINS[/]", "[dim][4]jenkins[/]"),
    5: ("[bold blue][5]STATS[/]",           "[dim][5]stats[/]"),   # NUEVO
    6: ("[bold magenta][6]IA[/]",           "[dim][6]ia[/]"),      # NUEVO
}
```

### 7.4 — Cambios en el loop de display (run_live_display)

```python
# Añadir firma a run_live_display:
def run_live_display(
    exchange,
    initial_ranking,
    reversal_extra    = None,
    shared_pd         = None,
    paper_trader      = None,
    shared_stats      = None,    # NUEVO
    shared_ai         = None,    # NUEVO
):

# En el loop de render, añadir vistas 5 y 6:
elif view == 5:
    stats_panel = (
        build_stats_panel(shared_stats)
        if shared_stats is not None else None
    )
    if stats_panel:
        sections.append(Layout(stats_panel, name="stats"))
    # Tabla compacta abajo
    sections.append(Layout(
        build_compact_table(state),
        name="table_compact", size=9,
    ))

elif view == 6:
    ai_panel = (
        build_ai_panel(shared_ai, state, shared_stats)
        if shared_ai is not None else None
    )
    if ai_panel:
        sections.append(Layout(ai_panel, name="ai"))
    sections.append(Layout(
        build_compact_table(state),
        name="table_compact", size=9,
    ))
```

### 7.5 — Cambios en main_unified.py: lanzar los nuevos threads

```python
# En main():

# Crear bridges
shared_stats = SharedStatsState()
shared_ai    = SharedAIState()

# Crear paper_trader (ya existe antes del lanzamiento de Bot 2)
# ... (sin cambios)

# Lanzar stats_engine_thread
stats_thread = threading.Thread(
    target = stats_engine_thread,
    args   = (shared_stats, stop_event, paper_trader),
    name   = "live-stats",
    daemon = True,
)
stats_thread.start()

# Lanzar ai_inference_thread
ai_thread = threading.Thread(
    target = ai_inference_thread,
    args   = (shared_ai, state, exchange, stop_event, shared_stats),
    name   = "live-ai",
    daemon = True,
)
ai_thread.start()

# Pasar los nuevos shared al display
run_live_display(
    exchange,
    initial_ranking,
    shared_pd    = shared,
    paper_trader = paper_trader,
    shared_stats = shared_stats,    # NUEVO
    shared_ai    = shared_ai,       # NUEVO
)
```

---

## PARTE 8 — ORDEN DE IMPLEMENTACIÓN

```
PREREQUISITOS (sin estos nada funciona):
  P1. Fix trade_logger.py: añadir max_price_seen, min_price_seen, signal_price, quality_score
  P2. Fix paper_trader.py: añadir signal_price al dataclass y al log_open
  P3. Fix backtest_full.py: añadir las mismas 4 columnas al CSV de salida

FASE 1 — Stats engine standalone (1-2 días):
  F1.1 stats_engine.py completo con quality_score
  F1.2 Verificar con backtest_history.csv existente
  F1.3 SharedStatsState en main_unified.py
  F1.4 stats_engine_thread en main_unified.py

FASE 2 — Tab [5] Estadística (1 día):
  F2.1 build_stats_panel() en live_mode.py
  F2.2 Vista 5 en run_live_display
  F2.3 Teclado: 5 y → hasta 6 en keyboard_listener_thread
  F2.4 Status bar: añadir [5]STATS

FASE 3 — AI inference en tiempo real (1 día):
  F3.1 SharedAIState en main_unified.py
  F3.2 ai_inference_thread en main_unified.py
  F3.3 build_ai_panel() en live_mode.py
  F3.4 Vista 6 en run_live_display
  F3.5 Status bar: añadir [6]IA

FASE 4 — Sampler v2 + reentrenamiento (2-3 días):
  F4.1 sampler_v2.py con stats_features + quality_label
  F4.2 Reentrenar con quality_score como label
  F4.3 Verificar precision 1h/15m mejorada (objetivo >= 60%)
  F4.4 Activar CandlePatternAI.should_enter() completo en risk_engine
```

---

## RESUMEN DEL FLUJO COMPLETO

```
Binance OHLCV          paper_trades.csv
    ↓                       ↓
backtest_full.py      stats_engine_thread  ←──── cierre de trade
    ↓                       ↓
backtest_history.csv  SharedStatsState
    ↓                       ↓          ↓
sampler_v2.py        Tab [5] STATS   ai_inference_thread
  quality_score             ↓              ↓
  stats_features     recomendaciones  SharedAIState
    ↓                  al operador         ↓
train_ai.py                           Tab [6] IA
    ↓                              predicciones top20
candle_ai.pkl                      + advice del stats
    ↓
risk_engine (MacroFilter + should_enter)
    → menos trades malos
    → expectancy sube
```
