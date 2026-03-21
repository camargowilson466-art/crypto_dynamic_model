# AUDIT_STATS_ENGINE — Auditoría y rediseño del motor estadístico

## INSTRUCCION PARA CLAUDE — MODO AUTO-ITERATIVO

Este prompt se auto-ejecuta. Al terminar cada pasada:
  1. Releer todos los archivos modificados
  2. Verificar cada criterio de completitud numerado al final
  3. Si algún criterio falla → corregir y hacer otra pasada
  4. Repetir hasta criterios = 8/8
  5. Reportar "OBJETIVO ALCANZADO" cuando criterios = 8/8

---

## ERRORES ENCONTRADOS EN stats_engine.py

### BUG 1 — `_load_backtest_trades()` línea 116: filtro incorrecto

```python
# ACTUAL (incorrecto): df.get() en un DataFrame retorna una columna, no un escalar
df = df[df.get("approved", True) == True].copy()

# CORRECTO:
if "approved" in df.columns:
    df = df[df["approved"] == True].copy()
```

### BUG 2 — `_segment_stats()` líneas 322-325: fórmula de expectancy incompleta

```python
# ACTUAL: expresión condicional compleja que no cubre todos los casos correctamente
exp = win_rate * group[group["win"]]["pnl_pct"].mean() \
    + (1 - win_rate) * group[~group["win"]]["pnl_pct"].mean() \
    if len(group[group["win"]]) > 0 and len(group[~group["win"]]) > 0 \
    else win_rate * group[group["win"]]["pnl_pct"].mean() if len(group[group["win"]]) > 0 else 0.0

# CORRECTO: cálculo limpio con defaults
wins_grp   = group[group["win"]]["pnl_pct"]
losses_grp = group[~group["win"]]["pnl_pct"]
avg_w = float(wins_grp.mean())   if len(wins_grp)   > 0 else 0.0
avg_l = float(losses_grp.mean()) if len(losses_grp) > 0 else 0.0
exp   = win_rate * avg_w + (1 - win_rate) * avg_l
```

### BUG 3 — `global_stats()` drawdown con NaN en pnl_usdt

```python
# ACTUAL: si pnl_usdt tiene NaN, cumsum() produce NaN acumulados → drawdown = NaN
equity = closed["pnl_usdt"].cumsum()

# CORRECTO: fillna antes de cumsum
equity = closed["pnl_usdt"].fillna(0.0).cumsum() if "pnl_usdt" in closed.columns else pd.Series([0.0])
```

---

## TAREA 1 — Corregir los 3 bugs en `trading/stats_engine.py`

Aplicar las 3 correcciones descritas arriba.

---

## TAREA 2 — Añadir estadísticas de impacto en PnL a `stats_engine.py`

### 2a. Añadir `get_pnl_drivers(df)` — qué factores hacen crecer el PnL

```python
def get_pnl_drivers(df: pd.DataFrame) -> dict:
    """
    Analiza qué factores están correlacionados con PnL positivo.
    Retorna breakdown por: dirección, leverage, exit reason, hora, vol_regime.
    """
    if df.empty or "pnl_pct" not in df.columns:
        return {}

    out = {}

    # Por dirección (LONG vs SHORT)
    if "direction" in df.columns:
        dir_stats = {}
        for d, grp in df.groupby("direction"):
            w = grp[grp["win"] == True]
            l = grp[grp["win"] == False]
            dir_stats[str(d)] = {
                "n"        : len(grp),
                "win_rate" : round(grp["win"].mean(), 4) if len(grp) > 0 else 0,
                "avg_pnl"  : round(float(grp["pnl_pct"].mean()), 4),
                "sum_pnl"  : round(float(grp["pnl_pct"].sum()), 2),
            }
        out["by_direction"] = dir_stats

    # Por leverage (qué nivel de leverage genera más PnL)
    if "leverage" in df.columns and df["leverage"].notna().any():
        lev_stats = {}
        df_lev = df.copy()
        df_lev["leverage"] = pd.to_numeric(df_lev["leverage"], errors="coerce").fillna(1).astype(int)
        for lv, grp in df_lev.groupby("leverage"):
            if len(grp) < 3:
                continue
            lev_stats[int(lv)] = {
                "n"        : len(grp),
                "win_rate" : round(grp["win"].mean(), 4),
                "avg_pnl"  : round(float(grp["pnl_pct"].mean()), 4),
                "sum_pnl"  : round(float(grp["pnl_pct"].sum()), 2),
            }
        out["by_leverage"] = lev_stats

    # Por exit reason (qué salida genera más PnL)
    exit_col = "exit_reason" if "exit_reason" in df.columns else None
    if exit_col:
        exit_stats = {}
        for er, grp in df.groupby(exit_col):
            if len(grp) < 2:
                continue
            exit_stats[str(er)] = {
                "n"        : len(grp),
                "win_rate" : round(grp["win"].mean(), 4),
                "avg_pnl"  : round(float(grp["pnl_pct"].mean()), 4),
                "sum_pnl"  : round(float(grp["pnl_pct"].sum()), 2),
            }
        out["by_exit_reason"] = exit_stats

    # Mejor hora UTC (top 3)
    if "entry_hour" in df.columns and df["entry_hour"].notna().any():
        hr_pnl = df.groupby("entry_hour")["pnl_pct"].agg(["mean", "sum", "count"])
        hr_pnl = hr_pnl[hr_pnl["count"] >= 3].sort_values("mean", ascending=False)
        out["best_hours"] = [
            {"hour": int(h), "avg_pnl": round(float(row["mean"]), 3), "n": int(row["count"])}
            for h, row in hr_pnl.head(3).iterrows()
        ]
        out["worst_hours"] = [
            {"hour": int(h), "avg_pnl": round(float(row["mean"]), 3), "n": int(row["count"])}
            for h, row in hr_pnl.tail(2).iterrows()
        ]

    # Leverage promedio winners vs losers
    if "leverage" in df.columns and df["leverage"].notna().any():
        df_l2 = df.copy()
        df_l2["leverage"] = pd.to_numeric(df_l2["leverage"], errors="coerce").fillna(1)
        w_lev = df_l2[df_l2["win"] == True]["leverage"].mean()
        l_lev = df_l2[df_l2["win"] == False]["leverage"].mean()
        out["avg_leverage_winners"] = round(float(w_lev), 2) if not np.isnan(w_lev) else None
        out["avg_leverage_losers"]  = round(float(l_lev), 2) if not np.isnan(l_lev) else None

    return out
```

### 2b. Incluir `pnl_drivers` en `run_stats_engine()`

```python
drivers = get_pnl_drivers(df)
# Y añadir al return dict:
"pnl_drivers": drivers,
```

---

## TAREA 3 — Rediseñar `build_stats_panel()` en `scanner/live_mode.py`

### 3a. ELIMINAR la sección "Por señal" (TOP RANKING)

Buscar y eliminar el bloque:
```python
# ── Por tipo de señal ──
by_sig = result.get("by_signal", {})
if by_sig:
    lines.append("[dim]" + "─" * 70 + "[/]")
    lines.append("[dim]Por señal:[/]")
    for sig, st in sorted(by_sig.items(), ...):
        ...
```

### 3b. AÑADIR en su lugar: sección "QUÉ MUEVE EL PNL"

Después de las métricas globales, añadir:

```python
# ── Drivers del PnL ──────────────────────────────────────────────────────────
drivers = result.get("pnl_drivers", {})
if drivers:
    lines.append("[dim]" + "─" * 70 + "[/]")
    lines.append("[bold cyan]QUE MUEVE EL PNL[/]")

    # LONG vs SHORT
    by_dir = drivers.get("by_direction", {})
    if by_dir:
        parts = []
        for d, s in sorted(by_dir.items()):
            color = "green" if s["avg_pnl"] >= 0 else "red"
            parts.append(
                f"[white]{d}[/] n={s['n']}  "
                f"WR:[white]{s['win_rate']:.0%}[/]  "
                f"avg:[{color}]{s['avg_pnl']:+.2f}%[/]  "
                f"sum:[{color}]{s['sum_pnl']:+.1f}%[/]"
            )
        lines.append("  [dim]Dir:[/]  " + "   |   ".join(parts))

    # Exit reason breakdown
    by_exit = drivers.get("by_exit_reason", {})
    if by_exit:
        sorted_exits = sorted(by_exit.items(), key=lambda x: -x[1]["sum_pnl"])
        exit_parts = []
        for er, s in sorted_exits[:5]:
            color = "green" if s["avg_pnl"] >= 0 else "red"
            exit_parts.append(f"[white]{er}[/]:[{color}]{s['avg_pnl']:+.2f}%[/](n={s['n']})")
        lines.append("  [dim]Salidas:[/]  " + "  ".join(exit_parts))

    # Leverage breakdown
    by_lev = drivers.get("by_leverage", {})
    if by_lev:
        sorted_levs = sorted(by_lev.items(), key=lambda x: -x[1]["sum_pnl"])
        lev_parts = []
        for lv, s in sorted_levs[:5]:
            color = "green" if s["avg_pnl"] >= 0 else "red"
            lev_parts.append(f"[cyan]{lv}x[/]:[{color}]{s['avg_pnl']:+.2f}%[/](n={s['n']})")
        lines.append("  [dim]Leverage:[/]  " + "  ".join(lev_parts))

        # Avg leverage winners vs losers
        w_lev = drivers.get("avg_leverage_winners")
        l_lev = drivers.get("avg_leverage_losers")
        if w_lev and l_lev:
            lines.append(
                f"  [dim]LEV ganadores:[/] [green]{w_lev:.1f}x[/]   "
                f"[dim]LEV perdedores:[/] [red]{l_lev:.1f}x[/]"
            )

    # Mejores/peores horas
    best_h  = drivers.get("best_hours", [])
    worst_h = drivers.get("worst_hours", [])
    if best_h:
        bh_str = "  ".join(f"{h['hour']:02d}h([green]{h['avg_pnl']:+.2f}%[/])" for h in best_h)
        wh_str = "  ".join(f"{h['hour']:02d}h([red]{h['avg_pnl']:+.2f}%[/])" for h in worst_h)
        lines.append(f"  [dim]Mejores horas UTC:[/] {bh_str}   [dim]Peores:[/] {wh_str}")
```

---

## CRITERIOS DE COMPLETITUD

```
[ ] 1. Bug 1 corregido: _load_backtest_trades() usa "approved" in df.columns
[ ] 2. Bug 2 corregido: _segment_stats() usa avg_w/avg_l con defaults
[ ] 3. Bug 3 corregido: global_stats() usa fillna(0.0).cumsum()
[ ] 4. get_pnl_drivers() existe en stats_engine.py con by_direction/by_leverage/by_exit_reason
[ ] 5. run_stats_engine() incluye "pnl_drivers" en el dict de retorno
[ ] 6. build_stats_panel() NO muestra la sección "Por señal" / "top ranking"
[ ] 7. build_stats_panel() muestra sección "QUE MUEVE EL PNL" con dirección, salidas, leverage
[ ] 8. build_stats_panel() muestra mejores/peores horas UTC compacto
```

Si criterios = 8/8: "OBJETIVO ALCANZADO"
