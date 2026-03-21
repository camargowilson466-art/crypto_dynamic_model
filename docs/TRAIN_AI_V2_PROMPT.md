# PROMPT PARA CLAUDE — Integración y extensión del pipeline Train AI v2

## CONTEXTO

Este proyecto tiene un sistema de IA para predecir calidad de entradas en trading de criptomonedas.
El sistema ya tiene los siguientes archivos creados y funcionales:

```
training/sampler_v2.py          <- genera dataset desde trades reales (paper + backtest)
training/sampler_historical.py  <- genera dataset desde historial de Binance (SIN esperar trades)
training/train_ai_v2.py         <- entrena LightGBM regression sobre quality_score
```

El label de entrenamiento es `quality_score` (float 0.0–1.0):
```
quality_score = (1-mae_norm)*0.35 + mfe_captured*0.40 + rr_norm*0.25
  mae_norm     = cuanto fue en contra vs distancia al SL (0=perfecto, 1=toco SL)
  mfe_captured = que % del movimiento favorable capturamos vs TP3
  rr_norm      = RR real normalizado (3:1 = 1.0)
```

Los modelos entrenados se guardan en:
```
training/models_v2/
    quality_model_15m.pkl
    quality_model_1h.pkl
    quality_model_1d.pkl
    metadata_v2.json
```

Cada .pkl contiene:
```python
{
    "model"     : LGBMRegressor,   # modelo entrenado
    "feat_cols" : list[str],       # 37 feature names (mismo orden que sampler_v2)
    "timeframe" : str,
    "thresholds": {
        "threshold_enter": float,  # qs_pred >= X -> entrada permitida
        "threshold_skip" : float,  # qs_pred <  X -> rechazada
    },
    "trained_at": str,
    "n_samples" : int,
    "mae_test"  : float,
}
```

---

## TAREA: Integrar el predictor en risk_engine.py como check #16

### Archivo a modificar
`crypto_dynamic_model/trading/risk_engine.py`

### Que hace risk_engine.evaluate_entry()
Recibe `scanner_row` (dict con datos del scanner) y `df` (DataFrame OHLCV 1d).
Tiene 15 checks de filtrado. Si todos pasan, aprueba la entrada.
El check #15 ya es el MacroFilter (LightGBM 1d de clasificacion).

### Lo que hay que implementar

**Paso 1 — Lazy loader del predictor** (similar a `_get_macro_filter()`):

```python
_QUALITY_MODELS: dict = {}
_QUALITY_LOCK = threading.Lock()

def _get_quality_model(timeframe: str):
    """Carga el modelo quality_score para el timeframe dado. Thread-safe."""
    global _QUALITY_MODELS
    if timeframe in _QUALITY_MODELS:
        return _QUALITY_MODELS[timeframe]
    with _QUALITY_LOCK:
        if timeframe in _QUALITY_MODELS:
            return _QUALITY_MODELS[timeframe]
        try:
            import pickle
            from pathlib import Path
            path = Path(__file__).parent.parent / "training" / "models_v2" / f"quality_model_{timeframe}.pkl"
            if not path.exists():
                _QUALITY_MODELS[timeframe] = None
                return None
            with open(path, "rb") as f:
                bundle = pickle.load(f)
            _QUALITY_MODELS[timeframe] = bundle
            log.info(f"QualityPredictor {timeframe} cargado (MAE={bundle['mae_test']:.4f})")
        except Exception as e:
            log.debug(f"QualityPredictor {timeframe} no disponible: {e}")
            _QUALITY_MODELS[timeframe] = None
    return _QUALITY_MODELS[timeframe]
```

**Paso 2 — Funcion de extraccion de features** (usa extract_features_v2 de sampler_v2):

```python
def _extract_quality_features(df: pd.DataFrame, timeframe: str = "1h") -> "np.ndarray | None":
    """Extrae 37 features del DataFrame para el predictor quality_score."""
    if df is None or len(df) < 20:
        return None
    try:
        from training.sampler_v2 import extract_features_v2
        feats = extract_features_v2(df)
        return feats.reshape(1, -1)
    except Exception as e:
        log.debug(f"Error extrayendo features quality: {e}")
        return None
```

**Paso 3 — Check #16 en evaluate_entry()**, justo despues del check #15 (MacroFilter):

```python
# Check 16: Quality Score predictor (solo si modelo disponible)
# Solo activo si MAE test < 0.12 (modelo suficientemente preciso)
QS_CONFIDENCE_THRESHOLD = 0.12   # MAE minimo para confiar en el modelo

# df ya es 1d (lo que recibe evaluate_entry) — usar quality_model_1d
bundle_1d = _get_quality_model("1d")
if bundle_1d is not None and bundle_1d.get("mae_test", 1.0) < QS_CONFIDENCE_THRESHOLD:
    feats = _extract_quality_features(df, "1d")
    if feats is not None:
        try:
            qs_pred = float(bundle_1d["model"].predict(feats)[0])
            qs_pred = max(0.0, min(1.0, qs_pred))
            threshold_skip = bundle_1d["thresholds"]["threshold_skip"]
            if qs_pred < threshold_skip:
                return self._reject(
                    f"QualityPredictor: qs_pred={qs_pred:.3f} < "
                    f"threshold={threshold_skip} (entrada predeciblemente mala)"
                )
        except Exception as e:
            log.debug(f"QualityPredictor error: {e}")
```

### Notas importantes de implementacion

1. **Solo activar si MAE < 0.12**: Un MAE de 0.15+ significa que el modelo no es
   suficientemente preciso para filtrar entradas. La condicion `mae_test < 0.12`
   asegura que solo filtra cuando el modelo es confiable.

2. **Solo usa threshold_skip, no threshold_enter**: No queremos bloquear entradas
   que el scanner detecto correctamente. Solo rechazamos las que el predictor
   identifica como claramente malas. threshold_enter se usa solo en modo agresivo.

3. **Fail-open**: Si el modelo no esta disponible o falla, la entrada se aprueba
   (no bloquear el bot por un modelo opcional).

4. **Usar el timeframe que corresponde al df disponible**: `evaluate_entry()` recibe
   `df` que es un DataFrame 1d — usar `quality_model_1d` con ese df. Si se quiere
   usar el modelo 1h, hay que fetchear `df_1h` por separado (mas costoso).

---

## TAREA: Agregar qs_pred al scanner_row para display

En `live_mode.py`, cuando top20_rescan_thread evalua una señal, agregar el
quality_score predicho al estado para que se muestre en el panel [5]:

```python
# En top20_rescan_thread, despues de construir scanner_row:
try:
    from training.sampler_v2 import extract_features_v2
    from trading.risk_engine import _get_quality_model
    bundle = _get_quality_model("1h")
    if bundle is not None and df_1h is not None and len(df_1h) >= 20:
        feats   = extract_features_v2(df_1h).reshape(1, -1)
        qs_pred = float(bundle["model"].predict(feats)[0])
        scanner_row["qs_pred"] = round(max(0.0, min(1.0, qs_pred)), 3)
except Exception:
    pass
```

---

## TAREA: Crear un script de evaluacion post-entrenamiento

Crear `training/evaluate_models_v2.py` que:
1. Carga los modelos entrenados de models_v2/
2. Carga datos de test frescos (paper_trades recientes)
3. Calcula MAE real en trades reales (no en datos de entrenamiento)
4. Muestra distribucion de qs_pred vs quality_score real
5. Recalibra umbrales si el MAE real difiere del MAE de entrenamiento > 0.05

```python
# Estructura esperada del script:
def evaluate_on_paper_trades():
    """Evalua el modelo en los ultimos N paper trades cerrados."""
    from trading.stats_engine import load_all_trades
    from training.sampler_v2  import extract_features_v2
    ...

def recalibrate_if_needed(bundle, mae_real):
    """Si MAE real > MAE entrenamiento + 0.05, recalibra umbrales."""
    ...
```

---

## ORDEN DE EJECUCION RECOMENDADO

```bash
# 1. Generar datos historicos (primera vez, ~30-60 min con 80 simbolos 365 dias)
python -m training.sampler_historical --symbols 80 --days 365 --workers 4

# Modo rapido para probar (40 simbolos, 180 dias, ~15-20 min):
python -m training.sampler_historical --fast

# 2. (Opcional) Generar datos desde trades reales si ya tienes backtest CSV
python -m training.sampler_v2   # requiere conexion a Binance

# 3. Entrenar modelos (usa todo lo disponible en samples_v2/ y samples_hist/)
python -m training.train_ai_v2

# 4. Verificar que los modelos se guardaron correctamente
ls training/models_v2/
cat training/models_v2/metadata_v2.json

# 5. Integrar en risk_engine.py (ver tarea arriba)
# 6. Correr el bot y monitorear trades rechazados por QualityPredictor
```

---

## CRITERIOS DE CALIDAD DEL MODELO

| Metrica | Minimo aceptable | Bueno | Excelente |
|---------|-----------------|-------|-----------|
| MAE test | < 0.15 | < 0.12 | < 0.09 |
| Correlacion predicho/real | > 0.25 | > 0.40 | > 0.55 |
| Precision en "buenas entradas" | > 0.55 | > 0.65 | > 0.75 |
| Recall en "malas entradas" | > 0.50 | > 0.65 | > 0.75 |

Si el MAE es > 0.15, el modelo no debe activarse en el pipeline.
Causas comunes de MAE alto:
- Pocos datos (< 1000 samples por timeframe)
- Datos de un solo regimen de mercado (solo bull o solo bear)
- Overfitting: reducir n_estimators o aumentar min_child_samples

---

## ARCHIVOS RELEVANTES EN EL PROYECTO

```
training/sampler_v2.py          <- extract_features_v2(), compute_quality_label()
training/sampler_historical.py  <- run_historical_sampler(), fetch_ohlcv_history()
training/train_ai_v2.py         <- run_training(), calibrate_thresholds()
training/models_v2/             <- modelos .pkl + metadata_v2.json  (se crea al entrenar)
trading/risk_engine.py          <- evaluate_entry() — agregar check #16 aqui
trading/stats_engine.py         <- compute_quality_score() — formula del label
scanner/live_mode.py            <- top20_rescan_thread — puede agregar qs_pred al row
```
