"""
analisis_stop_limit.py
======================
Analisis estadistico de entradas anticipatorias con stop-limit en PAXGUSDT.

En lugar de entrar DESPUES del shock (reactivo), detectar condiciones
pre-pump y colocar stop-limit ENCIMA del precio actual para capturar
el inicio del movimiento.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import pandas as pd
from data.market_store import get_store, KLINES_DIR


def main() -> None:
    store = get_store()
    df = store.get_klines("PAXGUSDT", "15m", dias=2200)

    if df is None or len(df) < 500:
        print("ERROR: Sin datos suficientes de PAXGUSDT")
        return

    N = len(df)
    dias_total = N * 15 / 60 / 24
    print(f"PAXG: {N:,} velas ({dias_total:.1f} dias)")
    print(f"  Desde: {df.index[0]}")
    print(f"  Hasta: {df.index[-1]}")

    # ====================================================================
    # PASO 1 — Variables normalizadas y deteccion de pumps
    # ====================================================================

    retornos  = df["close"].pct_change()
    v_actual  = retornos.rolling(20).var() * 10_000
    v_ref     = v_actual.rolling(500, min_periods=100).median()
    v_norm    = (v_actual / (v_ref + 1e-10)).fillna(1.0)

    vol_ref   = df["volume"].rolling(96).median()
    vol_norm  = (df["volume"] / (vol_ref + 1e-10)).fillna(1.0)

    sigma_act = retornos.rolling(20).std()
    sigma_ref = retornos.rolling(500, min_periods=100).std()
    sigma_norm = (sigma_act / (sigma_ref + 1e-10)).fillna(1.0)

    atr_raw   = (df["high"] - df["low"]) / df["close"]
    ATR_ref   = atr_raw.rolling(500, min_periods=100).median()
    ATR_norm  = (atr_raw / (ATR_ref + 1e-10)).fillna(1.0)

    # ── Pumps LONG > 1% en 4h (16 velas de 15m) ──────────────────────────
    ret_4h = df["close"].pct_change(16) * 100
    pumps_mask = ret_4h > 1.0

    pumps_idx: list[int] = []
    last_pump = -20
    for i in range(16, N):
        if pumps_mask.iloc[i] and i - last_pump >= 16:
            pumps_idx.append(i)
            last_pump = i

    n_pumps = len(pumps_idx)
    freq_velas = N / max(n_pumps, 1)
    print(f"\nPumps LONG detectados (>1% en 4h): {n_pumps}")
    print(f"Frecuencia: 1 pump cada {freq_velas:.1f} velas = {freq_velas * 15 / 60:.1f}h")

    # ====================================================================
    # PASO 2 — Analisis pre-pump: que pasa ANTES del shock?
    # ====================================================================

    print("\n" + "=" * 65)
    print("  PASO 2 — CONDICIONES PRE-PUMP")
    print("=" * 65)
    print(f"\nMedianas normalizadas N velas ANTES del pump:")
    print(f"{'Variable':<18} {'t-1':>8} {'t-2':>8} {'t-4':>8} {'t-8':>8} {'t-16':>8} {'base':>8}")
    print("-" * 70)

    lags = [1, 2, 4, 8, 16]
    resultados_pre: list[dict] = []

    for t_pump in pumps_idx:
        if t_pump < 20:
            continue
        row: dict = {}
        for lag in lags:
            t = t_pump - lag
            if t < 0:
                continue
            row[f"v_norm_t{lag}"]     = float(v_norm.iloc[t])
            row[f"vol_norm_t{lag}"]   = float(vol_norm.iloc[t])
            row[f"sigma_norm_t{lag}"] = float(sigma_norm.iloc[t])
            row[f"ATR_norm_t{lag}"]   = float(ATR_norm.iloc[t])
            row[f"ret_4h_t{lag}"]     = float(ret_4h.iloc[t])
        row["pump_pct"] = float(ret_4h.iloc[t_pump])
        row["t_pump"]   = t_pump
        resultados_pre.append(row)

    df_pre = pd.DataFrame(resultados_pre)

    # Calcular base rate (mediana de todas las velas, no solo pre-pump)
    base_v_norm     = float(v_norm.median())
    base_vol_norm   = float(vol_norm.median())
    base_sigma_norm = float(sigma_norm.median())
    base_ATR_norm   = float(ATR_norm.median())

    variables = ["v_norm", "vol_norm", "sigma_norm", "ATR_norm"]
    bases     = [base_v_norm, base_vol_norm, base_sigma_norm, base_ATR_norm]

    for var, base_val in zip(variables, bases):
        vals = []
        for lag in lags:
            col = f"{var}_t{lag}"
            if col in df_pre.columns:
                vals.append(f"{df_pre[col].median():>8.3f}")
            else:
                vals.append(f"{'N/A':>8}")
        vals.append(f"{base_val:>8.3f}")
        print(f"  {var:<18}" + "".join(vals))

    # ── Detectabilidad pre-pump ───────────────────────────────────────────
    print(f"\n--- Detectabilidad pre-pump ---\n")

    # Umbrales relajados para pre-pump (el shock aun no llego)
    thresholds = [
        ("vol>=3.0 & sigma>=1.5", lambda r, l: r[f"vol_norm_t{l}"] >= 3.0 and r[f"sigma_norm_t{l}"] >= 1.5),
        ("vol>=2.0 & sigma>=1.2", lambda r, l: r[f"vol_norm_t{l}"] >= 2.0 and r[f"sigma_norm_t{l}"] >= 1.2),
        ("v_norm>=2.0 & vol>=1.5", lambda r, l: r[f"v_norm_t{l}"] >= 2.0 and r[f"vol_norm_t{l}"] >= 1.5),
        ("vol>=1.5 & ATR>=1.3",   lambda r, l: r[f"vol_norm_t{l}"] >= 1.5 and r[f"ATR_norm_t{l}"] >= 1.3),
    ]

    for label, cond_fn in thresholds:
        print(f"  Umbral: {label}")
        for lag in [1, 2, 4, 8]:
            n_det = 0
            n_total = 0
            for _, row in df_pre.iterrows():
                col_check = f"vol_norm_t{lag}"
                if col_check not in row or pd.isna(row[col_check]):
                    continue
                n_total += 1
                try:
                    if cond_fn(row, lag):
                        n_det += 1
                except (KeyError, TypeError):
                    pass
            pct = n_det / max(n_total, 1) * 100
            print(f"    t-{lag:>2}: {n_det:>4}/{n_total:<4} pumps detectables ({pct:>5.1f}%)")
        print()

    # ====================================================================
    # PASO 3 — Nivel optimo del stop-limit
    # ====================================================================

    print("=" * 65)
    print("  PASO 3 — NIVEL OPTIMO DEL STOP-LIMIT")
    print("=" * 65)

    retrocesos:  list[float] = []
    avances_max: list[float] = []
    pump_pcts:   list[float] = []

    for t_pump in pumps_idx:
        if t_pump < 20 or t_pump + 16 >= N:
            continue

        precio_base = float(df["close"].iloc[t_pump - 1])

        # Minimo en las 4 velas anteriores al pump
        min_previo = float(df["low"].iloc[t_pump - 4 : t_pump].min())
        retroceso  = (min_previo - precio_base) / precio_base * 100

        # Maximo en las 16 velas del pump
        max_pump   = float(df["high"].iloc[t_pump : t_pump + 16].max())
        avance_max = (max_pump - precio_base) / precio_base * 100

        retrocesos.append(retroceso)
        avances_max.append(avance_max)
        pump_pcts.append(float(ret_4h.iloc[t_pump]))

    retrocesos_arr  = np.array(retrocesos)
    avances_arr     = np.array(avances_max)

    print(f"\nN pumps analizados: {len(retrocesos)}\n")

    print("Retroceso ANTES del pump (% desde close t-1):")
    for p in [5, 10, 25, 50, 75, 90, 95]:
        val = np.percentile(retrocesos_arr, p)
        print(f"  p{p:>2}: {val:+.4f}%")

    print(f"\nAvance MAXIMO del pump (% en 16 velas post):")
    for p in [5, 10, 25, 50, 75, 90, 95]:
        val = np.percentile(avances_arr, p)
        print(f"  p{p:>2}: {val:+.4f}%")

    # ── Simular diferentes niveles de stop ────────────────────────────────
    print(f"\n--- Simulacion de niveles de stop-limit ---\n")
    print(f"{'Stop%':>8} {'Activados':>10} {'NoActiv':>10} "
          f"{'%Captura':>10} {'AvgMFE':>10} {'AvgSlip':>10}")
    print("-" * 62)

    stop_levels = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]

    best_stop = 0.10
    best_score = -1

    for stop_pct in stop_levels:
        n_activados = 0
        n_no_activ  = 0
        mfes        = []
        slips       = []

        for j, t_pump in enumerate(pumps_idx):
            if t_pump < 20 or t_pump + 16 >= N:
                continue

            precio_base = float(df["close"].iloc[t_pump - 1])
            nivel_stop  = precio_base * (1 + stop_pct / 100)

            # El stop se activa si el high de alguna de las 16 velas
            # del pump supera el nivel
            activado = False
            t_activacion = -1
            for k in range(16):
                t = t_pump + k
                if t >= N:
                    break
                if float(df["high"].iloc[t]) >= nivel_stop:
                    activado = True
                    t_activacion = k
                    break

            if activado:
                n_activados += 1
                # MFE: max avance desde activacion
                precio_entrada = nivel_stop  # slippage = 0 ideal
                max_post = float(df["high"].iloc[t_pump + t_activacion : min(t_pump + 16, N)].max())
                mfe = (max_post - precio_entrada) / precio_entrada * 100
                mfes.append(mfe)
                # Slippage: cuanto avanza la vela de activacion por encima del stop
                open_activ = float(df["open"].iloc[t_pump + t_activacion])
                slip = max(0, (open_activ - nivel_stop) / nivel_stop * 100) if open_activ > nivel_stop else 0
                slips.append(slip)
            else:
                n_no_activ += 1

        captura = n_activados / max(n_activados + n_no_activ, 1) * 100
        avg_mfe = np.mean(mfes) if mfes else 0
        avg_slip = np.mean(slips) if slips else 0

        # Score = captura * avg_mfe / (1 + avg_slip)
        score = captura * avg_mfe / (1 + avg_slip * 10)
        if score > best_score:
            best_score = score
            best_stop = stop_pct

        print(f"  {stop_pct:>6.2f}% {n_activados:>10} {n_no_activ:>10} "
              f"{captura:>9.1f}% {avg_mfe:>9.3f}% {avg_slip:>9.4f}%")

    print(f"\n  Mejor stop por score compuesto: +{best_stop:.2f}%")

    # ====================================================================
    # PASO 4 — Timeout optimo de cancelacion
    # ====================================================================

    stop_min = best_stop

    print(f"\n{'=' * 65}")
    print(f"  PASO 4 — TIMEOUT OPTIMO (stop = +{stop_min:.2f}%)")
    print("=" * 65)

    # Para pumps reales: cuantas velas desde t_pump-8 hasta que el stop
    # se activa? Esto simula colocar el stop 8 velas antes.
    tiempos_activacion: list[int] = []

    for t_pump in pumps_idx:
        if t_pump < 20 or t_pump + 16 >= N:
            continue

        # Colocar stop 8 velas antes del pump
        t_colocacion = t_pump - 8
        if t_colocacion < 0:
            continue

        precio_base = float(df["close"].iloc[t_colocacion])
        nivel_stop  = precio_base * (1 + stop_min / 100)

        activado = False
        for k in range(24):  # buscar en 24 velas desde colocacion
            t = t_colocacion + k
            if t >= N:
                break
            if float(df["high"].iloc[t]) >= nivel_stop:
                tiempos_activacion.append(k)
                activado = True
                break

        if not activado:
            tiempos_activacion.append(99)  # no activado

    tiempos_arr = np.array(tiempos_activacion)
    activados   = tiempos_arr[tiempos_arr < 99]

    print(f"\nDistribucion de tiempo hasta activacion del stop:")
    print(f"  (colocando stop 8 velas antes del pump detectado)\n")
    print(f"  Total pumps: {len(tiempos_arr)}")
    print(f"  Activados:   {len(activados)} ({len(activados)/len(tiempos_arr)*100:.1f}%)")
    print(f"  No activados: {len(tiempos_arr) - len(activados)}")

    if len(activados) > 0:
        print(f"\n  Distribucion de activados:")
        for p in [10, 25, 50, 75, 90]:
            val = np.percentile(activados, p)
            print(f"    p{p:>2}: {val:>5.1f} velas = {val * 15 / 60:.1f}h")

        timeout_rec = int(np.percentile(activados, 80))
        print(f"\n  Timeout recomendado: {timeout_rec} velas = {timeout_rec * 15 / 60:.1f}h")
        print(f"  (p80: captura 80% de pumps que van a activar)")
    else:
        timeout_rec = 12
        print(f"\n  Sin datos suficientes. Timeout default: {timeout_rec} velas")

    # ====================================================================
    # PASO 5 — Tasa de falsas activaciones (CRITICO)
    # ====================================================================

    print(f"\n{'=' * 65}")
    print(f"  PASO 5 — FALSAS ACTIVACIONES (stop = +{stop_min:.2f}%)")
    print("=" * 65)

    # Definir zonas de pump real: +/- 8 velas alrededor de cada pump
    pump_zone = set()
    for t_pump in pumps_idx:
        for k in range(-8, 17):
            pump_zone.add(t_pump + k)

    # Recorrer todas las velas: si el stop se activaria,
    # estamos en zona de pump o no?
    verdaderas   = 0
    falsas       = 0
    total_checks = 0

    # Solo evaluar en velas donde habria condicion pre-pump
    # (v_norm o vol_norm ligeramente elevados — proxy simple)
    for i in range(500, N - 16):
        # Condicion minima para colocar stop: algo de actividad
        vn = float(v_norm.iloc[i])
        voln = float(vol_norm.iloc[i])
        if vn < 1.3 and voln < 1.3:
            continue  # sin condicion pre-pump

        total_checks += 1
        precio_base = float(df["close"].iloc[i])
        nivel_stop  = precio_base * (1 + stop_min / 100)

        # Se activa en las siguientes timeout_rec velas?
        activado = False
        for k in range(1, timeout_rec + 1):
            if i + k >= N:
                break
            if float(df["high"].iloc[i + k]) >= nivel_stop:
                activado = True
                break

        if not activado:
            continue

        # Se activo — es pump real?
        if any((i + k) in pump_zone for k in range(timeout_rec + 1)):
            verdaderas += 1
        else:
            falsas += 1

    total_activ = verdaderas + falsas
    precision   = verdaderas / max(total_activ, 1)

    print(f"\n  Condicion pre-pump: v_norm>=1.3 OR vol_norm>=1.3")
    print(f"  Velas evaluadas:       {total_checks:>8,}")
    print(f"  Stop activados (total): {total_activ:>8,}")
    print(f"    Verdaderos (pump real): {verdaderas:>6,}")
    print(f"    Falsos (sin pump):      {falsas:>6,}")
    print(f"  Precision: {precision * 100:.1f}%")
    print(f"  Falsas por verdadera: {falsas / max(verdaderas, 1):.1f}x")

    # ── Precision por nivel de filtro ─────────────────────────────────────
    print(f"\n--- Precision por nivel de filtro pre-pump ---\n")
    print(f"{'Filtro':<35} {'Verdad':>7} {'Falsa':>7} {'Prec%':>7} {'FalsePerTrue':>12}")
    print("-" * 72)

    filtros = [
        ("v>=1.3 | vol>=1.3 (baseline)",  1.3, 1.3, "or"),
        ("v>=1.5 & vol>=1.5",             1.5, 1.5, "and"),
        ("v>=2.0 & vol>=1.5",             2.0, 1.5, "and"),
        ("v>=2.0 & vol>=2.0",             2.0, 2.0, "and"),
        ("v>=2.5 & vol>=2.0",             2.5, 2.0, "and"),
        ("v>=3.0 & vol>=2.0",             3.0, 2.0, "and"),
        ("v>=2.0 & vol>=2.0 & sig>=1.2",  2.0, 2.0, "and_sig"),
    ]

    best_filter_prec = 0
    best_filter_label = ""

    for label, v_th, vol_th, mode in filtros:
        v_true = 0
        v_false = 0

        for i in range(500, N - 16):
            vn   = float(v_norm.iloc[i])
            voln = float(vol_norm.iloc[i])
            sn   = float(sigma_norm.iloc[i])

            if mode == "or":
                cond = vn >= v_th or voln >= vol_th
            elif mode == "and":
                cond = vn >= v_th and voln >= vol_th
            elif mode == "and_sig":
                cond = vn >= v_th and voln >= vol_th and sn >= 1.2
            else:
                cond = False

            if not cond:
                continue

            precio_base = float(df["close"].iloc[i])
            nivel_stop  = precio_base * (1 + stop_min / 100)

            activado = False
            for k in range(1, timeout_rec + 1):
                if i + k >= N:
                    break
                if float(df["high"].iloc[i + k]) >= nivel_stop:
                    activado = True
                    break
            if not activado:
                continue

            if any((i + k) in pump_zone for k in range(timeout_rec + 1)):
                v_true += 1
            else:
                v_false += 1

        prec = v_true / max(v_true + v_false, 1)
        fpt  = v_false / max(v_true, 1)
        print(f"  {label:<33} {v_true:>7} {v_false:>7} {prec*100:>6.1f}% {fpt:>11.1f}x")

        if prec > best_filter_prec and v_true >= 10:
            best_filter_prec = prec
            best_filter_label = label

    print(f"\n  Mejor filtro: {best_filter_label} (precision={best_filter_prec*100:.1f}%)")

    # ====================================================================
    # PASO 6 — Comparacion entrada diferida vs stop-limit
    # ====================================================================

    print(f"\n{'=' * 65}")
    print(f"  PASO 6 — COMPARACION SISTEMA ACTUAL vs STOP-LIMIT")
    print("=" * 65)

    # Simular ambos sistemas sobre los mismos pumps
    # Sistema A: entrada diferida (pullback -0.1% a -1.5% post-shock)
    # Sistema B: stop-limit anticipatorio

    sl_pct_heston = 0.22  # SL tipico del Heston calibrado

    resultados_A: list[dict] = []
    resultados_B: list[dict] = []

    for t_pump in pumps_idx:
        if t_pump < 20 or t_pump + 32 >= N:
            continue

        precio_pre = float(df["close"].iloc[t_pump - 1])

        # ── Sistema A: entrada diferida ───────────────────────────────
        # Buscar pullback -0.1% a -1.5% en las 8 velas post-pump
        precio_peak = float(df["high"].iloc[t_pump])
        entrada_A = None
        t_entrada_A = None

        for k in range(1, 9):
            t = t_pump + k
            if t >= N:
                break
            low_k = float(df["low"].iloc[t])
            pullback_pct = (low_k - precio_peak) / precio_peak * 100
            if -1.5 <= pullback_pct <= -0.1:
                entrada_A = low_k + (precio_peak - low_k) * 0.5  # mid pullback
                t_entrada_A = t
                break

        if entrada_A is not None and t_entrada_A is not None:
            sl_A = entrada_A * (1 - sl_pct_heston / 100)
            tp_A = entrada_A * (1 + sl_pct_heston * 1.55 / 100)  # RR=1.55

            # Resultado: que pasa en las 32 velas post-entrada?
            max_post = float(df["high"].iloc[t_entrada_A:min(t_entrada_A + 32, N)].max())
            min_post = float(df["low"].iloc[t_entrada_A:min(t_entrada_A + 32, N)].min())

            if min_post <= sl_A:
                pnl_A = -sl_pct_heston
            elif max_post >= tp_A:
                pnl_A = sl_pct_heston * 1.55
            else:
                # Cierre al final
                close_final = float(df["close"].iloc[min(t_entrada_A + 32, N - 1)])
                pnl_A = (close_final - entrada_A) / entrada_A * 100

            resultados_A.append({
                "pnl": pnl_A,
                "entrada": entrada_A,
                "win": 1 if pnl_A > 0 else 0,
            })

        # ── Sistema B: stop-limit anticipatorio ──────────────────────
        nivel_stop_B = precio_pre * (1 + stop_min / 100)
        entrada_B = None
        t_entrada_B = None

        for k in range(timeout_rec + 1):
            t = t_pump - 4 + k  # colocar 4 velas antes
            if t < 0 or t >= N:
                continue
            if float(df["high"].iloc[t]) >= nivel_stop_B:
                entrada_B = nivel_stop_B
                t_entrada_B = t
                break

        if entrada_B is not None and t_entrada_B is not None:
            sl_B = entrada_B * (1 - sl_pct_heston / 100)
            tp_B = entrada_B * (1 + sl_pct_heston * 1.55 / 100)

            max_post = float(df["high"].iloc[t_entrada_B:min(t_entrada_B + 32, N)].max())
            min_post = float(df["low"].iloc[t_entrada_B:min(t_entrada_B + 32, N)].min())

            if min_post <= sl_B:
                pnl_B = -sl_pct_heston
            elif max_post >= tp_B:
                pnl_B = sl_pct_heston * 1.55
            else:
                close_final = float(df["close"].iloc[min(t_entrada_B + 32, N - 1)])
                pnl_B = (close_final - entrada_B) / entrada_B * 100

            resultados_B.append({
                "pnl": pnl_B,
                "entrada": entrada_B,
                "win": 1 if pnl_B > 0 else 0,
            })

    # ── Resultados ────────────────────────────────────────────────────
    df_A = pd.DataFrame(resultados_A) if resultados_A else pd.DataFrame({"pnl": [], "win": []})
    df_B = pd.DataFrame(resultados_B) if resultados_B else pd.DataFrame({"pnl": [], "win": []})

    print(f"\n  Sistema A (entrada diferida post-shock):")
    if len(df_A) > 0:
        wr_A = df_A["win"].mean()
        pnl_total_A = df_A["pnl"].sum()
        avg_win_A = df_A.loc[df_A["pnl"] > 0, "pnl"].mean() if (df_A["pnl"] > 0).any() else 0
        avg_loss_A = df_A.loc[df_A["pnl"] < 0, "pnl"].mean() if (df_A["pnl"] < 0).any() else 0
        rr_A = abs(avg_win_A / avg_loss_A) if avg_loss_A != 0 else 0
        print(f"    Trades: {len(df_A)}")
        print(f"    WR:     {wr_A * 100:.1f}%")
        print(f"    RR:     {rr_A:.2f}x")
        print(f"    PnL:    {pnl_total_A:+.2f}%")
        print(f"    E_norm: {(wr_A * avg_win_A + (1 - wr_A) * avg_loss_A):.4f}")
    else:
        print(f"    Sin trades")

    print(f"\n  Sistema B (stop-limit anticipatorio, stop=+{stop_min:.2f}%):")
    if len(df_B) > 0:
        wr_B = df_B["win"].mean()
        pnl_total_B = df_B["pnl"].sum()
        avg_win_B = df_B.loc[df_B["pnl"] > 0, "pnl"].mean() if (df_B["pnl"] > 0).any() else 0
        avg_loss_B = df_B.loc[df_B["pnl"] < 0, "pnl"].mean() if (df_B["pnl"] < 0).any() else 0
        rr_B = abs(avg_win_B / avg_loss_B) if avg_loss_B != 0 else 0
        print(f"    Trades: {len(df_B)}")
        print(f"    WR:     {wr_B * 100:.1f}%")
        print(f"    RR:     {rr_B:.2f}x")
        print(f"    PnL:    {pnl_total_B:+.2f}%")
        print(f"    E_norm: {(wr_B * avg_win_B + (1 - wr_B) * avg_loss_B):.4f}")
    else:
        print(f"    Sin trades")

    # ── Ventaja del stop-limit en precio de entrada ──────────────────
    if len(df_A) > 0 and len(df_B) > 0:
        avg_entrada_A = df_A["entrada"].mean()
        avg_entrada_B = df_B["entrada"].mean()
        ventaja_pct = (avg_entrada_A - avg_entrada_B) / avg_entrada_A * 100
        print(f"\n  Ventaja en precio de entrada:")
        print(f"    Entrada media A: ${avg_entrada_A:.2f}")
        print(f"    Entrada media B: ${avg_entrada_B:.2f}")
        print(f"    Diferencia: {ventaja_pct:+.3f}% (positivo = B entra mas barato)")

    # ====================================================================
    # PASO 7 — Conclusion y parametros
    # ====================================================================

    print(f"\n{'=' * 65}")
    print(f"  PASO 7 — CONCLUSION Y PARAMETROS")
    print("=" * 65)

    print(f"\n  Parametros calibrados:")
    print(f"    stop_nivel_pct:       +{stop_min:.2f}%")
    print(f"    timeout_velas:        {timeout_rec}")
    print(f"    precision_activacion: {precision * 100:.1f}%")
    print(f"    mejor_filtro:         {best_filter_label}")
    print(f"    precision_filtrada:   {best_filter_prec * 100:.1f}%")

    if len(df_B) > 0:
        print(f"\n  Veredicto:")
        e_norm_B = wr_B * avg_win_B + (1 - wr_B) * avg_loss_B

        if best_filter_prec >= 0.40 and e_norm_B > 0:
            print(f"    VIABLE — E_norm={e_norm_B:.4f}, precision={best_filter_prec*100:.1f}%")
            print(f"    Siguiente paso: implementar en pipeline commodity")
            print(f"    y comparar con entrada diferida en paper trading")
        elif best_filter_prec >= 0.25 and e_norm_B > 0:
            print(f"    MARGINAL — E_norm={e_norm_B:.4f}, precision={best_filter_prec*100:.1f}%")
            print(f"    Necesita filtros adicionales para reducir falsas")
            print(f"    Opciones: hora UTC, v_norm minimo, score compuesto")
        else:
            print(f"    NO VIABLE en forma pura — precision={best_filter_prec*100:.1f}%")
            print(f"    Demasiadas falsas activaciones")
            print(f"    Mantener sistema diferido como principal")
            if e_norm_B > 0:
                print(f"    Pero E_norm={e_norm_B:.4f} > 0: explorar como complemento")
            else:
                print(f"    E_norm={e_norm_B:.4f} <= 0: descartar")
    else:
        print(f"\n  Sin trades suficientes para evaluar Sistema B")


if __name__ == "__main__":
    main()
