# AUDITORÍA DE train_ai_v2 — sampler_historical + train_ai_v2 + TRAIN_AI_V2_PROMPT

## INSTRUCCIÓN PARA CLAUDE

Lee los tres archivos indicados, audita cada uno en las dimensiones listadas,
corrige todos los errores encontrados en el código, y al terminar ejecuta
este mismo prompt sobre los archivos corregidos para confirmar que los errores
fueron resueltos. Si encuentras errores nuevos en la segunda pasada, corrígelos
también antes de terminar.

---

## ARCHIVOS A AUDITAR

```
crypto_dynamic_model/training/sampler_historical.py
crypto_dynamic_model/training/train_ai_v2.py
docs/TRAIN_AI_V2_PROMPT.md
```

## CONTEXTO DEL SISTEMA

```
sampler_v2.py               <- referencia — extract_features_v2(), build_dataset_from_df()
trading/risk_engine.py      <- destino final del predictor (check #16)
trading/stats_engine.py     <- compute_quality_score() — formula del label
data/binance_connector.py   <- connect() — como se conecta al exchange
```

Directorio de trabajo al ejecutar: `crypto_dynamic_model/` (raíz del proyecto)
Exchange: ccxt Binance Futures (símbolos formato `/USDT:USDT`)

---

## DIMENSIONES DE AUDITORÍA

### D1 — COMPATIBILIDAD DE IMPORTS

```
VERIFICAR en sampler_historical.py:
  - _import_sampler_v2() hace `from training.sampler_v2 import ...`
    ¿Funciona cuando se ejecuta como `python -m training.sampler_historical`
    desde el directorio crypto_dynamic_model/?
  - ¿El sys.path.insert al inicio del archivo apunta al directorio correcto?
  - ¿El fallback con importlib.util funciona si el primer import falla?
  - ¿La funcion _work() dentro de run_historical_sampler() captura correctamente
    el parametro build_fn del scope exterior o hay un closure bug?

VERIFICAR en train_ai_v2.py:
  - Los imports de lightgbm son lazy (dentro de la funcion). ¿Hay un import
    a nivel de modulo que pueda fallar al importar el archivo?
  - ¿load_samples() puede importar correctamente desde el contexto de ejecucion?
```

### D2 — MEMORIA Y RENDIMIENTO

```
VERIFICAR en sampler_historical.py:
  - frames: Dict[str, List[pd.DataFrame]] acumula TODOS los DataFrames en RAM.
    Para 80 simbolos × 365 dias × 15m = ~35,000 velas × ~35,000 rows de features
    por simbolo = potencialmente cientos de miles de rows por timeframe × 37 floats.
    ¿Cuánta RAM usa esto? ¿Puede causar MemoryError?

  - ACCION: En lugar de acumular en RAM, guardar cada DataFrame en un archivo
    temporal y hacer pd.concat al final desde disco, o acumular solo las stats
    y escribir al parquet incrementalmente con append.
    Alternativa simple: limitar el sliding window — no todas las posiciones, sino
    cada N velas (stride), reduciendo rows sin perder diversidad.

VERIFICAR en train_ai_v2.py:
  - X = df[feat_cols].values.astype(np.float32) — para 200,000 rows × 37 features
    = 200K × 37 × 4 bytes = ~30 MB. Aceptable. Sin problema.
```

### D3 — RATE LIMITING Y ROBUSTEZ DE RED

```
VERIFICAR en sampler_historical.py:
  - fetch_ohlcv_history() hace multiples llamadas paginadas con time.sleep(0.15).
    Con 4 workers × 3 timeframes × N paginas por simbolo, ¿cuántas llamadas
    simultaneas se hacen? ¿Pueden causar HTTP 429 (rate limit)?

  - Binance Futures tiene limite de 2400 requests/minuto = 40 req/segundo.
    4 workers × 3 timeframes = 12 calls casi simultaneas. 0.15s de sleep
    entre paginas POR HILO, pero los 4 hilos no se coordinan entre sí.

  - ¿Hay manejo de HTTP 429 con retry + backoff exponencial?
  - ¿Si una llamada falla a mitad de la paginacion, se pierde todo el simbolo?
  - El exchange ccxt generalmente lanza ccxt.RateLimitExceeded — ¿se captura?

ACCION: Añadir retry con backoff en fetch_ohlcv_history():
  MAX_RETRIES = 3
  for attempt in range(MAX_RETRIES):
      try:
          bars = exchange.fetch_ohlcv(...)
          break
      except Exception as e:
          if "429" in str(e) or "rate" in str(e).lower():
              time.sleep(2 ** attempt * 1.0)
          else:
              raise
```

### D4 — CORRECTITUD DE LÓGICA

```
VERIFICAR en sampler_historical.py:
  - build_dataset_from_df(df, tf) de sampler_v2 espera un DataFrame con
    columnas open/high/low/close/volume y un indice numerico o DatetimeIndex.
    fetch_ohlcv_history() retorna df con DatetimeIndex (ts como indice).
    ¿build_dataset_from_df funciona correctamente con DatetimeIndex?
    Verificar que compute_quality_label usa df["close"].iloc[idx] (posicional) —
    si es así, DatetimeIndex no causa problema. Si usa .loc[idx], sí causa problema.

  - La funcion _work() modifica la lista `frames[tf]` bajo lock. ¿Es correcta
    la sincronizacion? ¿Puede haber condicion de carrera en el append?

VERIFICAR en train_ai_v2.py:
  - get_feature_cols() excluye {quality_score, timeframe, symbol, _source}.
    ¿Pero que pasa si hay otras columnas no-numericas que llegaron del parquet?
    model.fit() fallara si hay columnas string en X.
    ACCION: filtrar solo columnas numericas:
      feat_cols = [c for c in df.columns
                   if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]

  - temporal_split() toma los primeros 80% como train. Pero sampler_historical
    ya shufflea los datos antes de guardar al parquet (sample(frac=1.0)).
    ¿Tiene sentido un split temporal sobre datos ya shuffleados? No hay data
    leakage en este dataset (cada row es independiente), pero el split temporal
    no añade valor si los datos ya estan mezclados.
    ACCION: documentar que es un random split en este caso, y que funciona
    correctamente a pesar del nombre "temporal".

  - LGBMRegressor callbacks: lgb.early_stopping y lgb.log_evaluation son la
    API moderna (LightGBM >= 3.3). En versiones anteriores se usa el parametro
    early_stopping_rounds directamente en fit(). ¿Hay manejo de compatibilidad?
    ACCION: añadir try/except para compatibilidad con versiones antiguas:
      try:
          callbacks = [lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)]
      except AttributeError:
          callbacks = None  # versión antigua — usar parámetro directo

VERIFICAR en TRAIN_AI_V2_PROMPT.md:
  - El check #16 propuesto usa `df` (el DataFrame 1d que recibe evaluate_entry).
    Pero propone usar el modelo "1h" (`_get_quality_model("1h")`).
    Hay una incoherencia: si df es 1d, los features extraidos seran de velas 1d,
    pero el modelo fue entrenado con features de velas 1h.
    ACCION: usar el modelo que corresponde al timeframe del df disponible.
    En evaluate_entry, df es 1d → usar quality_model_1d.
    Si se quiere 1h, hay que fetchar df_1h por separado (mas costoso).
    Corregir el prompt para usar quality_model_1d con df (que ya es 1d).
```

### D5 — COMPLETITUD DEL OUTPUT

```
VERIFICAR en sampler_historical.py:
  - Si todos los simbolos fallan (exchange no disponible), ¿el script termina
    con un error claro o silenciosamente guarda un parquet vacio?
  - Si SAMPLE_DIR_H ya tiene parquets de una ejecucion anterior, ¿los sobreescribe
    o los acumula? Actualmente sobreescribe. ¿Es el comportamiento deseado?
    ACCION: añadir flag --append para acumular en lugar de sobreescribir.

VERIFICAR en train_ai_v2.py:
  - Si MAE > 0.15 (modelo poco confiable), ¿el script lo indica claramente?
    Actualmente guarda el modelo sin advertencia sobre calidad.
    ACCION: en run_training(), despues de entrenar cada timeframe, imprimir
    advertencia prominente si mae_test > 0.15:
      if r["mae_test"] > 0.15:
          log.warning(f"ADVERTENCIA: MAE {r['mae_test']:.4f} > 0.15 — "
                      f"modelo NO RECOMENDADO para produccion")
```

### D6 — INTEGRACION CON EL PIPELINE EXISTENTE

```
VERIFICAR coherencia entre los tres archivos:
  - sampler_historical guarda en training/data/samples_hist/
    train_ai_v2 lee de training/data/samples_hist/
    ¿Coinciden exactamente los paths? Verificar que SAMPLE_HIST en train_ai_v2
    apunta al mismo directorio que SAMPLE_DIR_H en sampler_historical.

  - Los parquets de sampler_historical tienen columna "symbol".
    Los parquets de sampler_v2 ¿tambien tienen "symbol"?
    Si no, el pd.concat puede fallar o producir NaN en esa columna.
    ACCION: en load_samples(), asegurar que "symbol" sea opcional:
      if "symbol" not in combined.columns:
          combined["symbol"] = "unknown"

  - ¿El formato del parquet (.parquet con snappy) es compatible entre
    sampler_historical (pyarrow/fastparquet) y train_ai_v2 (pd.read_parquet)?
    Si pyarrow no esta instalado, pd.to_parquet falla. Añadir fallback a CSV.
```

---

## FORMATO DE RESPUESTA

Para cada problema encontrado:
```
[ARCHIVO:FUNCION] SEVERIDAD: descripcion
  CAUSA: por que ocurre
  FIX: codigo exacto
```

Severidades: CRITICO / ALTO / MEDIO / INFO

Al terminar las correcciones, volver a ejecutar este prompt como segunda pasada
sobre los archivos ya corregidos para confirmar que no quedan errores.
Si la segunda pasada esta limpia, reportar "AUDITORIA COMPLETADA — sin errores pendientes".
