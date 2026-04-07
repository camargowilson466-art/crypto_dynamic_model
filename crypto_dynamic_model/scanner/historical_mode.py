"""
scanner/historical_mode.py
==========================
Simulación histórica completa usando datos del MarketStore.

Usa exactamente los mismos módulos que el modo live:
    - scanner/momentum_scanner.py  (_compute_metrics, compute_scanner_score)
    - trading/risk_engine.py       (RiskEngine)
    - trading/paper_trader.py      (PaperTrader)

Sin look-ahead: en cada tick t solo se ven velas hasta t inclusive.

Uso standalone:
    python historical_mode.py --dias 90 --top_n 50 --capital 1000

Uso desde main_unified.py:
    from scanner.historical_mode import main_historico
    main_historico(dias=60, top_n=50, capital=1000.0)
"""
from __future__ import annotations

import argparse
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy  as np
import pandas as pd

# ── Path setup ─────────────────────────────────────────────────────────────────
# Este archivo vive en  crypto_dynamic_model/scanner/
# Los módulos a importar están en  crypto_dynamic_model/{trading,data,scanner}/
import sys as _sys
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)

from data.market_store             import get_store, KLINES_DIR
# FIX commodity Heston normalizado — 2026-04-05
from scanner.commodity_signal_detector import evaluar_commodity
from scanner.heston_sl_tp              import calcular_sl_tp_heston, calcular_sl_tp_analitico_cir
from scanner.momentum_scanner      import (
    _compute_metrics, compute_scanner_score, score_to_signal,
    _compute_ode_metrics, _compute_ews_metrics,   # ACTIVADO BT11 — 2026-04-04
    _gestionar_entrada_diferida,                   # ACTIVADO BT11 — 2026-04-04
    _compute_G_star_norm_v3,                       # FIX G*_norm v3 — 2026-04-05
)
from scanner.normalizer import (
    NormalizadorUniversal,
    precalentar_normalizador,      # Opción A — pre-calentamiento 2026-04-05
)
from trading.risk_engine           import RiskEngine
from trading.paper_trader          import PaperTrader

# ── Constantes de la simulación ────────────────────────────────────────────────
SCORE_MIN_OPEN   = 25.0   # FIX umbral ACCUM — 2026-04-03: 50→25 para permitir señales ACCUMULATION (score 25–44)
SCAN_EVERY_TICKS = 4      # ejecutar scanner cada 4 ticks (4 × 15min = 1h)
MIN_CANDLES      = 50     # mínimo de velas para calcular métricas
WARMUP_EXTRA     = 30     # días extra de historial antes del inicio de simulación

# Directorio donde se guardan los CSV de cada corrida
_RESULTS_DIR = Path(__file__).resolve().parent.parent.parent / "simulation_results"


# ══════════════════════════════════════════════════════════════════════════════
class HistoricalSimulator:
    """
    Reproduce la estrategia completa sobre datos históricos del MarketStore.

    Parámetros
    ----------
    dias        : ventana de simulación (los últimos N días del store)
    top_n       : cuántos pares incluir (ordenados alfabéticamente)
    capital     : capital inicial en USDT
    display_cada: imprimir progreso cada N ticks
    """

    def __init__(
        self,
        dias           : int             = 90,
        top_n          : int             = 50,
        capital        : float           = 1000.0,
        display_cada   : int             = 100,
        symbols_filter : "list[str] | None" = None,
    ):
        self.dias           = dias
        self.top_n          = top_n
        self.capital        = capital
        self.display_cada   = display_cada
        # Lista blanca de símbolos en formato store ("PAXGUSDT").
        # None = todos los pares del universo (comportamiento original).
        self.symbols_filter = [s.upper().strip() for s in symbols_filter] \
                              if symbols_filter else None

        self._store       = get_store()
        self._pt: "PaperTrader | None" = None
        self._data: "dict[str, pd.DataFrame]" = {}   # {sym_store: DataFrame}
        self._sim_csv     = ""
        self._streaks: "dict[str, int]" = {}         # {ccxt_sym: scans_consecutivos}
        self._current_phase: str = "UNKNOWN"         # FIX market_phase — 2026-04-03
        # PERF FIX — 2026-04-04: caché de BTC phase por fecha (resample es O(n) en slice)
        self._btc_phase_cache: "dict[str, str]" = {}  # {date_str: phase}
        # ACTIVADO BT11 — 2026-04-04: contador de scans para tick_actual
        self._scan_tick: int = 0
        self._diag_enviadas: int = 0
        # FIX G*_norm v3 — 2026-04-05: historial de G*_raw por símbolo
        # PERF — 2026-04-05: deque(maxlen) en lugar de list + slice O(n)
        self._G_raw_cache: "dict[str, deque]" = {}
        self._G_RAW_CACHE_MAX: int = 600
        # FIX norm universal — 2026-04-05: normalizador por instancia de simulacion
        # (no singleton — evita contaminacion entre corridas)
        self._norm_ode: "NormalizadorUniversal" = NormalizadorUniversal()
        # FIX commodity Heston normalizado — 2026-04-05
        # Set de símbolos commodity — se rellena en run() tras cargar calib
        self._commodity_syms: "set[str]" = set()
        # Cooldown post-spike: {sym_store: scan_tick_de_ultima_entrada}
        self._cooldown_tracker: "dict[str, int]" = {}
        # FIX entrada diferida commodity — 2026-04-05
        # {sym_store: {"precio_shock": float, "senal": dict, "F_norm": float,
        #              "v_norm_shock": float, "velas_esperadas": int}}
        self._shock_cache: "dict[str, dict]" = {}

    # ─────────────────────────────────────────────────────────────────────────
    # Punto de entrada
    # ─────────────────────────────────────────────────────────────────────────

    def run(self) -> dict:
        """Ejecuta la simulación completa y retorna dict con métricas."""
        _RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        ts_str        = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
        self._sim_csv = str(_RESULTS_DIR / f"sim_{ts_str}.csv")

        # FIX G*_norm v3 — 2026-04-05: cargar calibration.json una sola vez
        # para evitar I/O por tick (se usa en _compute_tick para ode_config_norm)
        try:
            import json as _json_run
            _cp = Path(__file__).resolve().parent.parent / "calibration.json"
            with open(_cp, encoding="utf-8") as _f_run:
                self._calib_json: dict = _json_run.load(_f_run)
        except Exception:
            self._calib_json = {}

        _filtro_str = ",".join(self.symbols_filter) if self.symbols_filter \
                      else f"top-{self.top_n}"
        print()
        print("  ╔══════════════════════════════════════════════════════╗")
        print("  ║     MODO HISTÓRICO — MarketStore Simulator          ║")
        print(f"  ║  Periodo: {self.dias}d  |  Pares: {_filtro_str}  |  Capital: ${self.capital:,.0f}".ljust(57) + "║")
        print("  ╚══════════════════════════════════════════════════════╝")

        # 1. Cargar datos
        print("\n[1/4] Cargando datos desde MarketStore...")
        t0 = time.time()
        self._data = self._load_data()
        if not self._data:
            print("  ERROR: MarketStore vacío. Ejecuta populate_store.py primero.")
            return {}
        print(f"  {len(self._data)} pares cargados en {time.time()-t0:.1f}s")

        # FIX commodity Heston normalizado — 2026-04-05: cargar lista de commodities
        self._commodity_syms = set(self._calib_json.get("commodity_symbols", []))

        # FIX commodity Heston normalizado — 2026-04-05
        # PERF — 2026-04-05: precalentamiento commodity fusionado con el universal
        # (paso [2.5]) que ya cubre PAXG/XAG con dias_total=180 > dias+WARMUP_EXTRA.
        # La llamada separada era redundante y duplicaba 2×N_velas de actualizar().
        if self._commodity_syms:
            _csyms_en_data = [s for s in self._commodity_syms if s in self._data]
            if _csyms_en_data:
                print(f"[2.6/4] Commodities incluidas en precalentamiento universal: "
                      f"{_csyms_en_data}")

        # 2.5. Pre-calentar normalizador (Opción A — 2026-04-05)
        # Solo activo cuando force_raw_norm=False en calibration.json.
        # Con force_raw_norm=True (estado actual) este bloque se omite.
        _force_raw_precal = self._calib_json.get("force_raw_norm", True)
        if not _force_raw_precal:
            print("[2.5/4] Pre-calentando normalizador universal...")
            _symbols_precal = list(self._data.keys())
            _res_precal = precalentar_normalizador(
                symbols       = _symbols_precal,
                normalizador  = self._norm_ode,
                store         = self._store,
                dias_backtest = self.dias,
                dias_total    = 180,
                verbose       = True,
            )
            _n_norm = sum(1 for r in _res_precal.values() if r.get("ok"))
            _n_raw  = len(_res_precal) - _n_norm
            print(f"  Normalización activa: {_n_norm} pares  |  Modo RAW: {_n_raw} pares")

        # 2. Construir timeline
        print("[2/4] Construyendo timeline...")
        timeline = self._build_timeline()
        if not timeline:
            print("  ERROR: timeline vacía — no hay datos en el periodo solicitado.")
            return {}
        print(f"  {len(timeline):,} ticks ({self.dias} días de velas 15m)")

        # 3. Inicializar PaperTrader aislado
        print("[3/4] Inicializando PaperTrader (fresh_start=True)...")
        self._pt = self._init_paper_trader()
        # FIX limpiar cache entrada diferida — 2026-04-05
        self._shock_cache = {}
        print(f"  Capital: ${self.capital:,.2f}  →  {self._sim_csv}")

        # 4. Loop principal
        print("[4/4] Simulando...\n")
        t_sim = time.time()
        self._main_loop(timeline)
        elapsed = time.time() - t_sim

        return self._generate_report(elapsed)

    # ─────────────────────────────────────────────────────────────────────────
    # Carga de datos
    # ─────────────────────────────────────────────────────────────────────────

    def _load_data(self) -> "dict[str, pd.DataFrame]":
        """
        Carga klines 15m de los top_n pares del universo.
        Carga (dias + WARMUP_EXTRA) días para tener historial de warm-up
        antes del inicio de la ventana de simulación.
        """
        universe = self._store.get_universe()

        # Fallback: listar parquets disponibles si el universo está vacío
        if not universe:
            if KLINES_DIR.exists():
                universe = [
                    f.stem.replace("_15m", "")
                    for f in sorted(KLINES_DIR.glob("*_15m.parquet"))
                ]

        if not universe:
            return {}

        if self.symbols_filter:
            # Modo filtrado: usar exactamente los símbolos pedidos (ignorar top_n)
            symbols = [s for s in self.symbols_filter if s in set(universe)]
            missing = [s for s in self.symbols_filter if s not in set(universe)]
            if missing:
                print(f"  AVISO: {missing} no están en el universo del MarketStore.")
        else:
            symbols = sorted(universe)[: self.top_n]

        data: "dict[str, pd.DataFrame]" = {}
        for sym in symbols:
            df = self._store.get_klines(sym, "15m", dias=self.dias + WARMUP_EXTRA)
            if df is not None and len(df) >= MIN_CANDLES:
                data[sym] = df

        return data

    # ─────────────────────────────────────────────────────────────────────────
    # Timeline
    # ─────────────────────────────────────────────────────────────────────────

    def _build_timeline(self) -> "list[pd.Timestamp]":
        """
        Timestamps únicos del periodo de simulación (últimos `dias` días).
        El warm-up previo existe en self._data pero no se simula.
        """
        cutoff  = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=self.dias)
        all_ts: set = set()
        for df in self._data.values():
            sim_idx = df.index[df.index >= cutoff]
            all_ts.update(sim_idx.tolist())
        return sorted(all_ts)

    # ─────────────────────────────────────────────────────────────────────────
    # Inicializar PaperTrader aislado
    # ─────────────────────────────────────────────────────────────────────────

    def _init_paper_trader(self) -> PaperTrader:
        risk = RiskEngine(capital=self.capital)
        return PaperTrader(risk_engine=risk, csv_path=self._sim_csv, fresh_start=True)

    # ─────────────────────────────────────────────────────────────────────────
    # Loop principal
    # ─────────────────────────────────────────────────────────────────────────

    def _main_loop(self, timeline: "list[pd.Timestamp]") -> None:
        total     = len(timeline)
        t_display = time.time()

        for i, ts in enumerate(timeline):

            # ── Precios actuales (último cierre ≤ ts, sin look-ahead) ──────
            live_prices: "dict[str, float]" = {}
            for sym, df in self._data.items():
                loc = df.index.searchsorted(ts, side="right")
                if loc > 0:
                    price = float(df.iloc[loc - 1]["close"])
                    if price > 0:
                        live_prices[f"{sym[:-4]}/USDT"] = price   # "BTCUSDT" → "BTC/USDT"

            # ── Actualizar posiciones abiertas ────────────────────────────
            if live_prices:
                self._pt.update_all(live_prices)

            # ── Simulación: desactivar circuit breakers ───────────────────
            # En live protegen capital real. En histórico queremos todos los
            # trades posibles para estadísticas válidas.
            # La pausa usa time.time() (reloj real) → 2h real = toda la sim.
            # Reseteamos DESPUÉS de update_all (que puede cerrar trades) y
            # ANTES del scanner (que abre nuevos).
            _r = self._pt.risk
            _r.trading_paused   = False
            _r.consecutive_loss = 0
            _r.daily_loss_usdt  = 0.0
            _r.pause_until_ts   = 0.0

            # ── Scanner cada SCAN_EVERY_TICKS ────────────────────────────
            if i % SCAN_EVERY_TICKS == 0:
                self._run_scanner_at(ts)

            # ── Progreso ──────────────────────────────────────────────────
            if i % self.display_cada == 0 or i == total - 1:
                now    = time.time()
                dt     = now - t_display
                speed  = self.display_cada / dt if dt > 0 else 0.0
                pct    = (i + 1) / total * 100.0
                cap    = self._pt.risk.capital
                n_open = len(self._pt.open)
                n_cls  = len(self._pt.closed)
                print(
                    f"  {pct:5.1f}%  [{i+1:>7,}/{total:,}]  "
                    f"cap=${cap:,.2f}  abiert={n_open}  cerr={n_cls}  "
                    f"({speed:.0f} ticks/s)          ",
                    end="\r",
                )
                t_display = now

        print()  # nueva línea tras el \r final

    # ─────────────────────────────────────────────────────────────────────────
    # Scanner en timestamp histórico
    # ─────────────────────────────────────────────────────────────────────────

    def _get_btc_phase_at(self, ts: pd.Timestamp) -> str:
        """
        FIX market_phase — 2026-04-03
        Calcula BULL/BEAR desde datos BTC del MarketStore, sin API call.
        Resamplea 15m a diario y computa SMA(min(200, dias_disponibles)).
        Retorna "UNKNOWN" si BTC no está en self._data o hay pocos datos.

        PERF FIX — 2026-04-04: caché por fecha (string YYYY-MM-DD).
        La fase BTC cambia a escala de días, no de minutos.
        Antes: resample+rolling en cada uno de los 2,160 scan events (90d).
        Ahora: máximo 90 resample+rolling ops (1 por día de simulación).
        """
        # Caché por día — la fase no cambia dentro de un mismo día
        _day_key = str(ts.date())
        if _day_key in self._btc_phase_cache:
            return self._btc_phase_cache[_day_key]

        df_btc = self._data.get("BTCUSDT")  # FIX market_phase — 2026-04-03
        if df_btc is None:
            self._btc_phase_cache[_day_key] = "UNKNOWN"
            return "UNKNOWN"
        loc = df_btc.index.searchsorted(ts, side="right")
        if loc < 10:
            self._btc_phase_cache[_day_key] = "UNKNOWN"
            return "UNKNOWN"
        df_slice  = df_btc.iloc[:loc]
        daily     = df_slice["close"].resample("1D").last().dropna()  # FIX market_phase — 2026-04-03
        if len(daily) < 10:
            self._btc_phase_cache[_day_key] = "UNKNOWN"
            return "UNKNOWN"
        window    = min(200, len(daily))          # FIX market_phase — 2026-04-03: SMA200 o lo que haya
        ma        = float(daily.rolling(window).mean().iloc[-1])
        btc_price = float(daily.iloc[-1])
        if np.isnan(ma):
            self._btc_phase_cache[_day_key] = "UNKNOWN"
            return "UNKNOWN"
        phase = "BULL" if btc_price >= ma else "BEAR"  # FIX market_phase — 2026-04-03
        self._btc_phase_cache[_day_key] = phase
        return phase

    def _run_scanner_at(self, ts: pd.Timestamp) -> None:
        """
        Evalúa todos los pares en el tick ts. Sin look-ahead.

        Dos fases:
          1. Recolectar filas con score >= SCORE_MIN_OPEN
          2. Actualizar streaks → asignar al row → enviar al PaperTrader

        El streak cuenta scans consecutivos en que el símbolo superó el umbral.
        MIN_STREAK_LONG=1 exige streak>=1; con este contador la primera aparición
        ya tiene streak=1 y pasa el gate.
        """
        # FIX market_phase — 2026-04-03: calcular fase BTC desde MarketStore
        # y propagar al global de momentum_scanner para que risk_engine la use.
        self._current_phase = self._get_btc_phase_at(ts)
        try:
            import scanner.momentum_scanner as _ms_mod
            _ms_mod._current_market_phase = self._current_phase  # FIX market_phase — 2026-04-03
        except Exception:
            pass

        # ── Fase 1: recolectar señales que superan el umbral ─────────────
        rows_ok: "dict[str, dict]" = {}   # {ccxt_sym: row}
        for sym, df in self._data.items():
            row = self._analyze_symbol_historico(sym, df, ts)
            if row is None:
                continue
            if float(row["score"]) < SCORE_MIN_OPEN:
                continue
            rows_ok[row["symbol"]] = row

        # ── Fase 2: actualizar streaks ────────────────────────────────────
        # Símbolos que estaban en el tracker pero no aparecieron → reset
        for ccxt_sym in list(self._streaks):
            if ccxt_sym not in rows_ok:
                self._streaks[ccxt_sym] = 0
        # Símbolos con señal → incrementar
        for ccxt_sym, row in rows_ok.items():
            self._streaks[ccxt_sym] = self._streaks.get(ccxt_sym, 0) + 1
            row["streak"] = self._streaks[ccxt_sym]

        # ── Fase 3: ACTIVADO BT11 — entrada diferida (idéntico al live path) ───
        # _gestionar_entrada_diferida convierte ACCUMULATION en PREPUMP_DIFERIDO
        # tras GAP_VELAS_DIFERIDA ticks, o devuelve None si todavía en espera.
        self._scan_tick += 1
        rows_final: "dict[str, dict]" = {}
        for ccxt_sym, row in rows_ok.items():
            sym_store = ccxt_sym.replace("/USDT", "") + "USDT"
            try:
                sig_final, es_dif = _gestionar_entrada_diferida(
                    symbol      = sym_store,
                    tick_actual = self._scan_tick,
                    score       = float(row.get("score", 0.0)),
                    signal      = row.get("signal", ""),
                    metrics     = row,
                )
            except Exception:
                sig_final, es_dif = row.get("signal", ""), False
            if sig_final is None:
                continue   # esperando el gap — no enviar este tick
            row["signal"]     = sig_final
            row["es_diferida"] = es_dif
            rows_final[ccxt_sym] = row

        # ── Fase 4: enviar al PaperTrader ────────────────────────────────
        for row in rows_final.values():
            row["bar_ts"] = ts   # FIX commodity historical 2026-04-04: simulated timestamp
            jens = {"score": row["jens_score"]}
            try:
                self._pt.process_signal(row, jens)
            except Exception:
                pass

    # ─────────────────────────────────────────────────────────────────────────
    # Análisis de símbolo en timestamp histórico
    # ─────────────────────────────────────────────────────────────────────────

    def _analyze_symbol_historico(
        self,
        sym: str,
        df : pd.DataFrame,
        ts : pd.Timestamp,
    ) -> "dict | None":
        """
        Calcula métricas y score para `sym` usando solo velas hasta `ts`.
        Retorna dict compatible con process_signal, o None si datos insuficientes.
        """
        # Posición del primer elemento DESPUÉS de ts (O(log n))
        loc = df.index.searchsorted(ts, side="right")
        if loc < MIN_CANDLES:
            return None

        # Hasta 200 velas terminando en ts — sin look-ahead
        df_slice = df.iloc[max(0, loc - 200): loc]
        if len(df_slice) < MIN_CANDLES:
            return None

        price = float(df_slice["close"].iloc[-1])
        if price <= 0:
            return None

        # FIX commodity Heston normalizado — 2026-04-05
        # Desvío: commodities usan el pipeline Heston en lugar del pipeline G* cripto.
        # Restricción: si sym no está en commodity_syms → pipeline cripto sin cambio.
        if sym in self._commodity_syms:
            return self._procesar_commodity_heston(sym, df_slice, ts)

        # Volumen 24h en USDT (96 velas × 15m = 24h)
        _v24    = df_slice.tail(96)
        vol_24h = float((_v24["volume"] * _v24["close"]).sum())

        # Variación 24h %
        if len(df_slice) >= 96:
            p_24h   = float(df_slice["close"].iloc[-96])
            var_24h = (price / p_24h - 1.0) * 100.0 if p_24h > 0 else 0.0
        else:
            var_24h = 0.0

        # Métricas idénticas al scanner live
        try:
            m = _compute_metrics(df_slice, oi=0.0, vol_24h=vol_24h, window=20)
        except Exception:
            return None

        # ACTIVADO BT11 — 2026-04-04: calcular ODE y EWS para que los gates
        # 12b y 12c de risk_engine tengan las claves ode_G_long y ews_Phi.
        # Sin este bloque enabled=true en calibration.json no tiene efecto:
        # los gates usan defaults de backcompat (-1.0 y None) y nunca rechazan.
        try:
            # Opción A ACTIVA (2026-04-05): normalizador pre-calentado en paso [2.5/4].
            # VVVUSDT: force_raw_norm=false → Modo NORM desde vela 1.
            # ALGO/PAXG/ADA/HBAR: force_raw_norm=true → Modo RAW puro.
            # Activar siguiente par: cambiar force_raw_norm en ode_config_por_par.
            m.update(_compute_ode_metrics(
                m, symbol=sym, normalizador=self._norm_ode
            ))
        except Exception:
            pass
        try:
            m.update(_compute_ews_metrics(m))
        except Exception:
            pass

        # FIX G*_norm v3 — 2026-04-05: acumular G*_raw en cache por par
        # y calcular G*_norm cuando haya suficiente historial (N_warmup=500).
        # ode_config_norm.enabled=false → G*_norm se calcula pero no se aplica.
        # Solo log cuando haya datos para monitorizar la convergencia.
        try:
            _calib_norm = getattr(self, "_calib_json", {}).get("ode_config_norm", {})
            _norm_enabled = _calib_norm.get("enabled", False)
            _N_warmup   = int(_calib_norm.get("N_warmup",      500))
            _pct        = float(_calib_norm.get("percentil_p90", 90.0))

            _g_raw_actual = float(m.get("ode_G_long", 0.0))

            # Actualizar cache del par
            # PERF — 2026-04-05: deque(maxlen) auto-trunca sin slice O(n)
            if sym not in self._G_raw_cache:
                self._G_raw_cache[sym] = deque(maxlen=self._G_RAW_CACHE_MAX)
            self._G_raw_cache[sym].append(_g_raw_actual)

            # Calcular G*_norm (siempre, para log; solo aplicar si enabled)
            _norm_result = _compute_G_star_norm_v3(
                G_raw_history = self._G_raw_cache[sym],
                G_raw_actual  = _g_raw_actual,
                N_warmup      = _N_warmup,
                percentil     = _pct,
            )

            if _norm_result["suficientes_datos"]:
                if _norm_enabled:
                    # Sobreescribir ode_G_long con valor normalizado
                    m["ode_G_long"]  = _norm_result["G_norm"]
                    # ode_sizing_long se recalcula via gate 12b (usa G_norm)
                m["ode_G_norm"]   = _norm_result["G_norm"]  # siempre loggear
                m["ode_G_p90"]    = _norm_result["p90"]
        except Exception:
            pass

        score, _ = compute_scanner_score(
            dZdt_last = m["dZdt_last"],
            dZdt_mean = m["dZdt_mean"],
            dZdt_std  = m["dZdt_std"],
            atr_last  = m["atr_last"],
            atr_mean  = m["atr_mean"],
            mom_last  = m["mom"],
            vol_last  = m["vol_last"],
            vol_mean  = m["vol_mean"],
            ma_score  = m["ma_score"],
            symbol    = sym,
            atr_arr   = m["atr_arr"],
        )

        # Proxy Jenkins (sin modelo): transformación lineal del score
        jens_proxy = max(35.0, min(float(score) * 0.85, 90.0))

        # Señal: usar la misma función que el scanner live para que los nombres
        # coincidan exactamente con los que acepta _determine_direction()
        signal = score_to_signal(float(score))
        if signal == "NORMAL":
            return None   # score < SCORE_ACCUMULATION (30) — no operable

        mom_dir = m.get("mom_dir", "NEUTRAL")

        # buy_ratio: proxy simple basado en var_1h
        var_1h    = float(m.get("var_1h", 0.0))
        buy_ratio = float(min(max(0.5 + var_1h * 5.0, 0.05), 0.95))

        ccxt_sym = f"{sym[:-4]}/USDT"   # "BTCUSDT" → "BTC/USDT"

        return {
            # ── Obligatorios para _validar_scanner_row ──
            "symbol"         : ccxt_sym,
            "score"          : float(score),
            "buy_ratio"      : buy_ratio,
            "atr_last"       : float(m["atr_last"]),
            "price"          : price,
            "mom_dir"        : mom_dir,
            "signal"         : signal,
            # ── Usados por RiskEngine ────────────────────
            "var_24h"        : var_24h,
            "var_1h"         : var_1h,
            "vol_24h"        : vol_24h,
            "streak"         : 0,
            "fuerza_v"       : 0.0,
            "vol_decaying"   : bool(m.get("vol_decaying", False)),
            "pre_pump_score" : 0.0,
            "funding_rate"   : 0.0,
            "jens_score"     : jens_proxy,
            "parab_label"    : str(m.get("parab_label", "NEUTRAL")),
            "is_parab_down"  : False,
            "market_phase"   : self._current_phase,  # FIX market_phase — 2026-04-03
            # ACTIVADO BT11 — 2026-04-04: claves ODE (gate 12b)
            "ode_G_long"      : float(m.get("ode_G_long",      0.0)),
            "ode_G_short"     : float(m.get("ode_G_short",     0.0)),
            "ode_sizing_long" : float(m.get("ode_sizing_long",  1.0)),
            "ode_sizing_short": float(m.get("ode_sizing_short", 1.0)),
            "ode_C0"          : float(m.get("ode_C0",          0.0)),
            "ode_sigma"       : float(m.get("ode_sigma",        1.0)),
            "ode_R0"          : float(m.get("ode_R0",           0.5)),
            # ACTIVADO BT11 — 2026-04-04: claves EWS (gate 12c)
            "ews_Phi"         : float(m.get("ews_Phi",         0.0)),
            "ews_dPhi_dt"     : float(m.get("ews_dPhi_dt",     0.0)),
            "ews_AR1"         : float(m.get("ews_AR1",         0.0)),
            "ews_VarRatio"    : float(m.get("ews_VarRatio",    1.0)),
            "ews_Skewness"    : float(m.get("ews_Skewness",    0.0)),
            "ews_signal"      : str(m.get("ews_signal",        "NEUTRAL")),
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Pipeline Heston normalizado para commodities
    # FIX commodity Heston normalizado — 2026-04-05
    # ─────────────────────────────────────────────────────────────────────────

    def _procesar_commodity_heston(
        self,
        sym      : str,
        df_slice : "pd.DataFrame",
        bar_ts   : "pd.Timestamp",
    ) -> "dict | None":
        """
        Pipeline Heston normalizado para commodities (PAXG, XAG).

        Sistema: "Captura de shocks alcistas en oro tokenizado"
        Documentación completa: docs/tecnica_commodity_paxg.md

        ARQUITECTURA:
          Variable principal : v_norm (volatilidad normalizada, adimensional)
          Variable secundaria: x_norm (precio normalizado)
          Conversión a precio: SOLO al final en calcular_sl_tp_heston()

        FLUJO:
          FASE 1 (vela del shock):
            vol_rel > 3× AND sigma > p90 → detectar señal
            v_norm ∈ [v_norm_min, v_norm_max] → filtrar calidad
            Guardar en _shock_cache con v_norm_shock → NO entrar todavía

          FASE 2 (velas +1 a +velas_espera):
            Gate usa cache["v_norm_shock"] — NO v_norm_actual (ya decayó)
            pullback ∈ [pullback_min, pullback_max] → ENTRAR
            SL/TP usan v_norm_actual (volatilidad real en el momento de entrada)

        RESULTADO CALIBRADO (PAXGUSDT, 90 días):
          N=20, WR=60%, RR=1.65×, E_norm=+0.33 (Nivel 1 APROBADO 5/5)

        BUGS RESUELTOS:
          BUG 1: Gate FASE 2 usaba v_norm_actual (decaído con κ=0.0476)
                 en lugar de v_norm_shock. Fix: cache["v_norm_shock"] → gate.
          BUG 2: Key "umbralesÃ±al" doble-encoded → get() usaba default.
                 Fix: default hardcodeado en risk_engine.py cambiado a 2.0.

        Parámetros via calibration.json → heston_oscillator.{sym}.commodity_entrada:
          velas_espera : 2      (máximo velas a esperar pullback)
          pullback_min : 0.001  (0.1% retroceso mínimo para entrar)
          pullback_max : 0.015  (1.5% máximo — si más, es reversión real)

        FIX commodity Heston pipeline — 2026-04-05
        """
        calib    = self._calib_json
        h_params = calib.get("heston_oscillator", {}).get(sym, {})
        if not h_params:
            self._shock_cache.pop(sym, None)
            return None

        # ── Calcular variables absolutas del tick actual ───────────────────────
        closes   = df_slice["close"].values.astype(float)
        highs    = df_slice["high"].values.astype(float)
        lows     = df_slice["low"].values.astype(float)
        vols     = df_slice["volume"].values.astype(float)

        price = float(closes[-1])
        if price <= 0:
            return None

        # ATR simplificado = high - low / close (igual que precalentar_normalizador)
        atr_raw      = highs - lows
        atr_pct_arr  = atr_raw / (closes + 1e-9)
        atr_last     = float(atr_pct_arr[-1])

        # sigma_0 = squeeze ratio: atr_last / mean(atr_prev_20)
        n_back       = min(20, len(atr_raw) - 1)
        atr_mean     = float(np.mean(atr_raw[-n_back - 1:-1])) if n_back > 0 else atr_raw[-1]
        atr_last_abs = float(atr_raw[-1])
        sigma_0      = float(np.clip(
            atr_last_abs / (atr_mean + 1e-9), 0.1, 5.0
        ))

        vol_actual = float(vols[-1])
        m0_actual  = float((closes[-1] - closes[-2]) / (closes[-2] + 1e-9)) \
                     if len(closes) > 1 else 0.0
        ret_actual = m0_actual * 100.0

        # ── Actualizar normalizer ─────────────────────────────────────────────
        # SIEMPRE actualizar — el pipeline G* se salta para commodities.
        self._norm_ode.actualizar(
            symbol  = sym,
            sigma   = sigma_0,
            atr_pct = atr_last,
            vol     = vol_actual,
            mom     = m0_actual,
        )

        if not self._norm_ode.tiene_historial(sym):
            return None

        # ── Referencias del normalizador (medianas históricas) ─────────────────
        refs      = self._norm_ode.obtener_referencias(sym)
        sigma_ref = refs.get("sigma_ref", 0.0)
        vol_ref   = refs.get("vol_ref",   0.0)
        ATR_ref   = refs.get("atr_ref",   0.0)

        if sigma_ref <= 0 or vol_ref <= 0 or ATR_ref <= 0:
            return None

        # ── Variables normalizadas (espacio adimensional) ──────────────────────
        sigma_norm    = sigma_0    / (sigma_ref + 1e-10)
        vol_rel_norm  = vol_actual / (vol_ref   + 1e-10)
        ATR_norm      = atr_last   / (ATR_ref   + 1e-10)
        v_norm_actual = sigma_norm ** 2
        F_norm        = vol_rel_norm * sigma_norm

        # ── Parámetros de entrada diferida (desde calibration.json) ───────────
        entrada_cfg  = h_params.get("commodity_entrada", {})
        VELAS_ESPERA = int(  entrada_cfg.get("velas_espera",  2))
        PULLBACK_MIN = float(entrada_cfg.get("pullback_min",  0.001))
        PULLBACK_MAX = float(entrada_cfg.get("pullback_max",  0.015))

        # ══════════════════════════════════════════════════════════════════════
        # FASE 2: hay un shock pendiente → verificar pullback o breakout
        # FIX sistema hibrido — 2026-04-07
        # ══════════════════════════════════════════════════════════════════════
        if sym in self._shock_cache:
            cache           = self._shock_cache[sym]
            velas_esp       = cache.get("velas_esperadas", 0) + 1
            precio_shock    = cache["precio_shock"]
            ret_desde_shock = (price - precio_shock) / precio_shock
            _signal_id      = cache.get("signal_id", "")
            _skew_shock     = cache.get("skew_shock", 0.5)

            # ── Cargar parametros del sistema hibrido ─────────────────────
            _sl_cfg         = calib.get("stop_limit_dinamico_paxg", {})
            _SKEW_THRESHOLD = float(_sl_cfg.get("skew_min", 0.3))
            _SL_K           = float(_sl_cfg.get("k", 0.4))
            _SL_TIMEOUT     = int(_sl_cfg.get("timeout", 5))
            # FIX desactivar Path B — 2026-04-07: grid search definitivo
            # mostro ALL_PULLBACK E=+0.25 vs ALL_BREAKOUT E=+0.026.
            # Hibrido optimo E=+0.2508, delta vs pullback puro = +0.0008.
            # Path B no anade edge. enabled=false en calibration.json.
            _is_breakout    = (
                _skew_shock >= _SKEW_THRESHOLD
                and bool(_sl_cfg)
                and _sl_cfg.get("enabled", False)
            )

            # ── Determinar timeout segun path ─────────────────────────────
            _timeout_actual = _SL_TIMEOUT if _is_breakout else VELAS_ESPERA

            # — timeout: demasiadas velas sin activacion —
            if velas_esp > _timeout_actual:
                del self._shock_cache[sym]
                # fall through a FASE 1 para detectar nuevo shock si aplica

            # ══════════════════════════════════════════════════════════════
            # PATH B — BREAKOUT (skew >= threshold)
            # FIX sistema hibrido — 2026-04-07
            # ══════════════════════════════════════════════════════════════
            elif _is_breakout:
                # Stop dinamico: entry = precio_shock * (1 + k * sqrt(v_norm) * ATR_ref/100)
                _v_norm_shock = cache.get("v_norm_shock", v_norm_actual)
                _ATR_ref_pct  = float(h_params["ATR_ref_pct"])
                _ATR_ref_dec  = _ATR_ref_pct / 100.0
                _stop_dist    = _SL_K * (max(_v_norm_shock, 0.01) ** 0.5) * _ATR_ref_dec
                _precio_stop  = precio_shock * (1.0 + _stop_dist)

                _high_actual = float(highs[-1])

                if _high_actual < _precio_stop:
                    # Stop no activado aun — seguir esperando
                    self._shock_cache[sym]["velas_esperadas"] = velas_esp
                    return None

                # ── ACTIVACION del stop-limit — entrar ────────────────────
                # Aplicar blocked_hours
                blocked_hours = h_params.get("blocked_hours_utc", [])
                if blocked_hours and bar_ts is not None:
                    try:
                        if bar_ts.hour in blocked_hours:
                            del self._shock_cache[sym]
                            return None
                    except Exception:
                        pass

                # Cooldown
                cooldown = int(h_params.get("cooldown_velas", 0))
                if cooldown > 0:
                    ultima      = self._cooldown_tracker.get(sym, -cooldown - 1)
                    velas_trans = self._scan_tick - ultima
                    if velas_trans < cooldown:
                        del self._shock_cache[sym]
                        return None
                    self._cooldown_tracker[sym] = self._scan_tick

                F_norm_cache = cache.get("F_norm", F_norm)
                direction    = cache["senal"]["direction"]
                del self._shock_cache[sym]

                # SL/TP del modelo Heston (entrada al precio del stop)
                v0_norm = max(v_norm_actual, 1.5)
                sl_tp   = calcular_sl_tp_heston(
                    precio_entrada = _precio_stop,
                    direction      = direction,
                    kappa          = float(h_params["kappa"]),
                    xi             = float(h_params["xi"]),
                    rho            = float(h_params["rho"]),
                    mu             = float(h_params.get("mu", 0.0)),
                    v0_norm        = v0_norm,
                    ATR_ref_pct    = _ATR_ref_pct,
                    n_paths        = 200,
                    sl_percentile  = int(h_params.get("sl_percentile", 95)),
                )

                ccxt_sym      = f"{sym[:-4]}/USDT"
                atr_last_usdt = atr_last * _precio_stop
                score         = 60.0 + min(F_norm_cache * 10.0, 40.0)

                print(f"  [{sym}] BREAKOUT ENTRY "
                      f"skew={_skew_shock:.2f} "
                      f"stop={_precio_stop:.2f} "
                      f"vela+{velas_esp}")

                return {
                    "symbol"          : ccxt_sym,
                    "score"           : score,
                    "buy_ratio"       : 0.75 if direction == "LONG" else 0.25,
                    "atr_last"        : atr_last_usdt,
                    "price"           : _precio_stop,
                    "mom_dir"         : "SUBIENDO" if direction == "LONG" else "BAJANDO",
                    "signal"          : "COMMODITY_HESTON_BREAKOUT",
                    "var_24h"         : 0.0,
                    "var_1h"          : ret_actual,
                    "vol_24h"         : vol_actual * _precio_stop,
                    "streak"          : 1,
                    "fuerza_v"        : 0.0,
                    "vol_decaying"    : False,
                    "pre_pump_score"  : 0.0,
                    "funding_rate"    : 0.0,
                    "jens_score"      : score,
                    "parab_label"     : "NEUTRAL",
                    "is_parab_down"   : False,
                    "market_phase"    : self._current_phase,
                    "ode_G_long"      : F_norm_cache if direction == "LONG"  else 0.0,
                    "ode_G_short"     : F_norm_cache if direction == "SHORT" else 0.0,
                    "ode_sizing_long" : 0.6 if direction == "LONG"  else 0.0,
                    "ode_sizing_short": 0.6 if direction == "SHORT" else 0.0,
                    "ode_C0"          : 0.0,
                    "ode_sigma"       : sigma_norm,
                    "ode_R0"          : 0.5,
                    "ews_Phi"         : 0.0,
                    "ews_dPhi_dt"     : 0.0,
                    "ews_AR1"         : 0.0,
                    "ews_VarRatio"    : 1.0,
                    "ews_Skewness"    : 0.0,
                    "ews_signal"      : "NEUTRAL",
                    "sl_override"     : sl_tp["sl"],
                    "tp1_override"    : sl_tp["tp1"],
                    "tp2_override"    : sl_tp["tp2"],
                    "tp3_override"    : sl_tp["tp3"],
                    "sl_pct"          : sl_tp["sl_pct"],
                    "tp1_pct"         : sl_tp["tp1_pct"],
                    "rr"              : sl_tp["rr"],
                    "prob_tp"         : sl_tp["prob_tp"],
                    "v_norm_actual"   : round(_v_norm_shock, 4),
                    "sigma_norm"      : round(cache.get("sigma_norm_shock", sigma_norm), 4),
                    "vol_rel_norm"    : round(cache.get("vol_rel_shock", vol_rel_norm), 4),
                    "ATR_norm"        : round(ATR_norm, 4),
                    "F_norm"          : round(F_norm_cache, 4),
                    "pipeline"        : "COMMODITY_HESTON",
                    "direction"       : direction,
                    "bar_ts"          : bar_ts,
                    # FIX sistema hibrido — 2026-04-07
                    "signal_id"       : _signal_id,
                    "system_type"     : "breakout",
                    "entry_type"      : "stop_limit",
                    "skew"            : round(_skew_shock, 4),
                    "activation_delay": velas_esp,
                    "risk_factor"     : 0.5,
                }

            # ══════════════════════════════════════════════════════════════
            # PATH A — PULLBACK (skew < threshold, sistema original)
            # ══════════════════════════════════════════════════════════════

            # — caída excesiva: señal inválida (no fue pullback, fue reversión) —
            elif ret_desde_shock < -PULLBACK_MAX:
                del self._shock_cache[sym]
                return None

            # — pullback válido → ENTRAR —
            elif ret_desde_shock <= -PULLBACK_MIN:
                # Aplicar blocked_hours al candle de entrada real
                blocked_hours = h_params.get("blocked_hours_utc", [])
                if blocked_hours and bar_ts is not None:
                    try:
                        if bar_ts.hour in blocked_hours:
                            del self._shock_cache[sym]
                            return None
                    except Exception:
                        pass

                # Aplicar cooldown al candle de entrada real
                cooldown = int(h_params.get("cooldown_velas", 0))
                if cooldown > 0:
                    ultima      = self._cooldown_tracker.get(sym, -cooldown - 1)
                    velas_trans = self._scan_tick - ultima
                    if velas_trans < cooldown:
                        del self._shock_cache[sym]
                        return None

                # Registrar tick de entrada para cooldown
                if cooldown > 0:
                    self._cooldown_tracker[sym] = self._scan_tick

                F_norm_cache = cache.get("F_norm", F_norm)
                direction    = cache["senal"]["direction"]
                # FIX v_norm entrada diferida — 2026-04-05
                v_norm_shock = cache.get("v_norm_shock", v_norm_actual)
                del self._shock_cache[sym]

                # Calcular SL/TP con precio actual y volatilidad actual (post-pullback)
                v0_norm = max(v_norm_actual, 1.5)
                sl_tp   = calcular_sl_tp_heston(
                    precio_entrada = price,
                    direction      = direction,
                    kappa          = float(h_params["kappa"]),
                    xi             = float(h_params["xi"]),
                    rho            = float(h_params["rho"]),
                    mu             = float(h_params.get("mu", 0.0)),
                    v0_norm        = v0_norm,
                    ATR_ref_pct    = float(h_params["ATR_ref_pct"]),
                    n_paths        = 200,
                    sl_percentile  = int(h_params.get("sl_percentile", 95)),
                )

                ccxt_sym      = f"{sym[:-4]}/USDT"
                atr_last_usdt = atr_last * price
                score         = 60.0 + min(F_norm_cache * 10.0, 40.0)

                # FIX sistema dual base+premium — 2026-04-07
                # Completar score con componente delay
                _score_parcial = cache.get("score_parcial", 0)
                _DELAY_TARGET  = int(calib.get("stop_limit_dinamico_paxg", {})
                                     .get("premium_componentes", {})
                                     .get("delay_equal", 2))
                _quality_score = _score_parcial + (1 if velas_esp == _DELAY_TARGET else 0)
                _quality_score = min(_quality_score, 3)

                # Determinar tier y risk_factor desde calibration.json
                _sl_dual2       = calib.get("stop_limit_dinamico_paxg", {})
                _SCORE_MIN_PREM = int(_sl_dual2.get("premium_score_min", 3))
                _MULTIPLIER     = float(_sl_dual2.get("premium_multiplier", 1.5))
                _tier           = "premium" if _quality_score >= _SCORE_MIN_PREM else "base"
                _risk_factor    = _MULTIPLIER if _tier == "premium" else 1.0

                print(f"  [{sym}] PULLBACK ENTRY "
                      f"pullback={ret_desde_shock*100:.2f}% "
                      f"tier={_tier} score={_quality_score} "
                      f"risk={_risk_factor:.1f}x "
                      f"vela+{velas_esp}")

                return {
                    # Obligatorios para _validar_scanner_row
                    "symbol"          : ccxt_sym,
                    "score"           : score,
                    "buy_ratio"       : 0.75 if direction == "LONG" else 0.25,
                    "atr_last"        : atr_last_usdt,
                    "price"           : price,
                    "mom_dir"         : "SUBIENDO" if direction == "LONG" else "BAJANDO",
                    "signal"          : "COMMODITY_HESTON_DIFERIDA",
                    # Campos del RiskEngine
                    "var_24h"         : 0.0,
                    "var_1h"          : ret_actual,
                    "vol_24h"         : vol_actual * price,
                    "streak"          : 1,
                    "fuerza_v"        : 0.0,
                    "vol_decaying"    : False,
                    "pre_pump_score"  : 0.0,
                    "funding_rate"    : 0.0,
                    "jens_score"      : score,
                    "parab_label"     : "NEUTRAL",
                    "is_parab_down"   : False,
                    "market_phase"    : self._current_phase,
                    # ODE keys (backcompat)
                    "ode_G_long"      : F_norm_cache if direction == "LONG"  else 0.0,
                    "ode_G_short"     : F_norm_cache if direction == "SHORT" else 0.0,
                    "ode_sizing_long" : 0.6 if direction == "LONG"  else 0.0,
                    "ode_sizing_short": 0.6 if direction == "SHORT" else 0.0,
                    "ode_C0"          : 0.0,
                    "ode_sigma"       : sigma_norm,
                    "ode_R0"          : 0.5,
                    # EWS keys (backcompat)
                    "ews_Phi"         : 0.0,
                    "ews_dPhi_dt"     : 0.0,
                    "ews_AR1"         : 0.0,
                    "ews_VarRatio"    : 1.0,
                    "ews_Skewness"    : 0.0,
                    "ews_signal"      : "NEUTRAL",
                    # Override SL/TP del sistema Heston normalizado
                    "sl_override"     : sl_tp["sl"],
                    "tp1_override"    : sl_tp["tp1"],
                    "tp2_override"    : sl_tp["tp2"],
                    "tp3_override"    : sl_tp["tp3"],
                    # Variables normalizadas
                    "sl_pct"          : sl_tp["sl_pct"],
                    "tp1_pct"         : sl_tp["tp1_pct"],
                    "rr"              : sl_tp["rr"],
                    "prob_tp"         : sl_tp["prob_tp"],
                    # FIX v_norm entrada diferida — 2026-04-05
                    "v_norm_actual"   : round(v_norm_shock,  4),
                    "sigma_norm"      : round(sigma_norm,    4),
                    "vol_rel_norm"    : round(vol_rel_norm,  4),
                    "ATR_norm"        : round(ATR_norm,      4),
                    "F_norm"          : round(F_norm_cache,  4),
                    # Metadatos del pipeline
                    "pipeline"        : "COMMODITY_HESTON",
                    "direction"       : direction,
                    "bar_ts"          : bar_ts,
                    # Campos específicos de entrada diferida
                    "velas_espera"    : velas_esp,
                    "pullback_pct"    : round(ret_desde_shock * 100, 3),
                    "v_norm_confirm"  : round(v_norm_actual, 4),
                    # FIX sistema hibrido — 2026-04-07
                    "signal_id"       : _signal_id,
                    "system_type"     : "pullback",
                    "entry_type"      : "market",
                    "skew"            : round(_skew_shock, 4),
                    "activation_delay": float(velas_esp),
                    # FIX sistema dual base+premium — 2026-04-07
                    "risk_factor"     : _risk_factor,
                    "tier"            : _tier,
                    "quality_score"   : _quality_score,
                    "shock_duration"  : cache.get("shock_duration", 0),
                    "upper_wick"      : round(cache.get("upper_wick", 0.5), 4),
                    "hora_utc_shock"  : cache.get("hora_utc", 0),
                }

            else:
                # No hay suficiente pullback aún — esperar siguiente vela
                self._shock_cache[sym]["velas_esperadas"] = velas_esp
                return None

        # ══════════════════════════════════════════════════════════════════════
        # FASE 1: detectar nuevo shock
        # ══════════════════════════════════════════════════════════════════════

        # sigma_p90 ≈ sigma_ref × 1.3 (p90 ≈ mediana × 1.3 para log-normal)
        señal = evaluar_commodity(
            vol_actual   = vol_actual,
            vol_ref      = vol_ref,
            sigma_actual = sigma_0,
            sigma_p90    = sigma_ref * 1.3,
            ATR_actual   = atr_last,
            ATR_ref      = ATR_ref,
            retorno      = ret_actual,
        )

        if not señal.get("senal", False):   # key es "senal" sin ñ
            return None

        # v_norm_max: cap en tamaño del shock (v_norm<=6 → E_norm=+0.57)
        v_norm_max = float(h_params.get("v_norm_max", 1e9))
        if v_norm_actual > v_norm_max:
            return None

        # allowed_directions: PAXG solo LONG
        allowed_dirs = h_params.get("allowed_directions", None)
        if allowed_dirs and señal["direction"] not in allowed_dirs:
            return None

        # blocked_hours_utc: no cachear shocks de horas estructuralmente malas
        # (h8=London, h13=US pre-open, h14=NYSE — 75-80% fakeout)
        blocked_hours = h_params.get("blocked_hours_utc", [])
        if blocked_hours and bar_ts is not None:
            try:
                if bar_ts.hour in blocked_hours:
                    return None
            except Exception:
                pass

        # FIX sistema hibrido — 2026-04-07: calcular skew y signal_id en FASE 1
        _high_last = float(highs[-1])
        _low_last  = float(lows[-1])
        _rango     = _high_last - _low_last
        if _rango > 1e-10:
            _skew_shock = (price - _low_last) / _rango
        else:
            _skew_shock = 0.5

        _signal_id = str(uuid.uuid5(
            uuid.NAMESPACE_DNS,
            f"{sym}_{bar_ts}_{v_norm_actual:.4f}",
        ))

        # FIX sistema dual base+premium — 2026-04-07
        # Filtro A: sigma_norm >= 1.33 AND shock_duration <= 2
        _fc = calib.get("heston_oscillator", {}).get(sym, {}).get("filtro_calidad", {})
        _SIGMA_MIN = float(_fc.get("sigma_norm_min", 1.33))
        _DUR_MAX   = int(_fc.get("shock_dur_max", 2))

        # shock_duration: cuantas velas consecutivas subiendo antes del shock
        _shock_dur = 1
        _tick_idx  = len(closes) - 1  # indice de la vela actual en el slice
        for _k in range(1, 8):
            _t_back = _tick_idx - _k
            if _t_back < 0:
                break
            if closes[_t_back] < closes[_t_back + 1]:
                _shock_dur = _k + 1
            else:
                break

        _filtro_A = sigma_norm >= _SIGMA_MIN and _shock_dur <= _DUR_MAX

        # upper_wick = (high - max(open, close)) / rango
        _open_last = float(df_slice["open"].iloc[-1]) if len(df_slice) > 0 else price
        _upper_wick = (_high_last - max(_open_last, price)) / _rango if _rango > 1e-10 else 0.5

        # Score parcial (hora + UW; delay se anade en FASE 2)
        _score_parcial = 0
        _sl_dual = calib.get("stop_limit_dinamico_paxg", {})
        _HORA_MIN = int(_sl_dual.get("premium_componentes", {}).get("hora_utc_min", 16))
        _UW_MAX   = float(_sl_dual.get("premium_componentes", {}).get("upper_wick_max", 0.18))
        _hora_utc = bar_ts.hour if hasattr(bar_ts, "hour") else 0
        if _hora_utc >= _HORA_MIN:
            _score_parcial += 1
        if _upper_wick <= _UW_MAX:
            _score_parcial += 1

        # Si no pasa Filtro A -> no cachear el shock
        if not _filtro_A:
            return None

        # Guardar shock en cache — NO entrar en la vela del shock
        self._shock_cache[sym] = {
            "precio_shock"    : price,
            "senal"           : señal,
            "F_norm"          : F_norm,
            "v_norm_shock"    : v_norm_actual,
            "vol_rel_shock"   : vol_rel_norm,
            "sigma_norm_shock": sigma_norm,
            "skew_shock"      : _skew_shock,
            "signal_id"       : _signal_id,
            "bar_ts_shock"    : bar_ts,
            "velas_esperadas" : 0,
            # FIX sistema dual base+premium — 2026-04-07
            "shock_duration"  : _shock_dur,
            "upper_wick"      : _upper_wick,
            "score_parcial"   : _score_parcial,
            "hora_utc"        : _hora_utc,
        }

        print(f"  [{sym}] SHOCK DETECTADO — sigma={sigma_norm:.2f} "
              f"dur={_shock_dur} uw={_upper_wick:.2f} "
              f"vol_rel={vol_rel_norm:.1f}x "
              f"v_norm={v_norm_actual:.2f} "
              f"precio={price:.2f}")

        return None  # FIX entrada diferida commodity — 2026-04-05

    # ─────────────────────────────────────────────────────────────────────────
    # Reporte final
    # ─────────────────────────────────────────────────────────────────────────

    def _generate_report(self, elapsed_s: float) -> dict:
        """Lee trades cerrados y genera métricas de rendimiento."""
        print("\n" + "═" * 62)
        print("  REPORTE DE SIMULACIÓN HISTÓRICA")
        print("═" * 62)

        closed     = self._pt.closed
        n_closed   = len(closed)
        cap_final  = self._pt.risk.capital
        pnl_total  = cap_final - self.capital
        pnl_pct    = pnl_total / self.capital * 100.0 if self.capital > 0 else 0.0

        wins   = [t for t in closed if getattr(t, "pnl_usdt", 0) > 0]
        losses = [t for t in closed if getattr(t, "pnl_usdt", 0) <= 0]
        win_rate  = len(wins) / n_closed * 100.0 if n_closed > 0 else 0.0
        avg_win   = (
            sum(getattr(t, "pnl_usdt", 0) for t in wins)  / len(wins)
            if wins else 0.0
        )
        avg_loss  = (
            sum(getattr(t, "pnl_usdt", 0) for t in losses) / len(losses)
            if losses else 0.0
        )
        expectancy = win_rate / 100.0 * avg_win + (1.0 - win_rate / 100.0) * avg_loss

        print(f"  Periodo simulado  : {self.dias} días")
        print(f"  Pares analizados  : {len(self._data)}")
        print(f"  Capital inicial   : ${self.capital:>10,.2f}")
        print(f"  Capital final     : ${cap_final:>10,.2f}")
        print(f"  PnL total         : ${pnl_total:>+10,.2f}  ({pnl_pct:+.1f}%)")
        print(f"  Trades cerrados   : {n_closed}")
        if n_closed > 0:
            print(f"  Win rate          : {win_rate:.1f}%  ({len(wins)}W / {len(losses)}L)")
            print(f"  Avg WIN           : ${avg_win:+.2f}  |  Avg LOSS: ${avg_loss:+.2f}")
            print(f"  Expectancy/trade  : ${expectancy:+.3f}")
        print(f"  Tiempo de cómputo : {elapsed_s:.1f}s")
        print(f"  CSV               : {self._sim_csv}")

        # Desglose de razones de salida desde el CSV
        try:
            df_csv = pd.read_csv(self._sim_csv)
            if not df_csv.empty and "exit_reason" in df_csv.columns:
                print("\n  Razones de salida:")
                for reason, count in df_csv["exit_reason"].value_counts().items():
                    pct = count / len(df_csv) * 100.0
                    avg_p = (
                        df_csv.loc[df_csv["exit_reason"] == reason, "pnl_usdt"].mean()
                        if "pnl_usdt" in df_csv.columns else float("nan")
                    )
                    print(f"    {reason:<22} {count:>4}  ({pct:.0f}%)  avg=${avg_p:+.2f}")
        except Exception:
            pass

        # ── Razones de rechazo de los gates (diagnóstico) ────────────────
        gate_rechazos = getattr(self._pt.risk, "_gate_rechazos", {})
        if gate_rechazos:
            print("\n  Gates que más rechazaron:")
            for k, v in sorted(gate_rechazos.items(), key=lambda x: -x[1])[:12]:
                print(f"    {k:<45} {v:>6}")
        elif self._diag_enviadas > 0:
            print("\n  [DIAG] _gate_rechazos no disponible en RiskEngine")

        # ── Análisis Fibonacci (cuando symbols_filter está activo) ──────────
        rr_real = abs(avg_win / avg_loss) if avg_loss != 0 and wins and losses else 0.0
        _fib_result: "dict | None" = None
        if self.symbols_filter and n_closed > 0:
            _fib_result = self._fibonacci_analysis(closed, rr_real, pnl_pct)

        print("═" * 62)

        result = {
            "capital_final" : cap_final,
            "pnl_usdt"      : pnl_total,
            "pnl_pct"       : pnl_pct,
            "trades"        : n_closed,
            "win_rate"      : win_rate,
            "rr_real"       : rr_real,
            "expectancy"    : expectancy,
            "csv_path"      : self._sim_csv,
            "pares"         : list(self._data.keys()),
        }
        if _fib_result:
            result["fibonacci"] = _fib_result
        return result

    # ─────────────────────────────────────────────────────────────────────────
    # Análisis Fibonacci por par
    # ─────────────────────────────────────────────────────────────────────────

    # Criterios de aprobación por nivel  — FIX criterios dinámicos 2026-04-04
    _FIB_RR_MIN      = 1.43   # RR mínimo absoluto siempre
    _FIB_EXPECT_MIN  = 0.00   # Expectancy mínima por trade ($) siempre
    _FIB_TRADES_MIN  = 20     # Mínimo trades para validez estadística siempre
    _FIB_PNL_MIN     = 0.0    # PnL mínimo % sobre capital siempre
    _FIB_WR_BUFFER   = 1.20   # WR debe superar el break-even en un 20%
    # WR_MIN = (1/(1+RR)) × 1.20  — dinámico según el RR real observado

    def _fibonacci_analysis(
        self,
        closed   : list,
        rr_real  : float,
        pnl_pct  : float,
    ) -> dict:
        """
        Evalúa los criterios de aprobación Fibonacci y guarda en fibonacci_tracking.json.
        Llamado automáticamente cuando symbols_filter está activo.
        """
        import json as _json
        from datetime import date as _date

        pares      = self.symbols_filter or []
        n_pares    = len(pares)
        nivel      = self._fibonacci_nivel(n_pares)

        wins   = [t for t in closed if getattr(t, "pnl_usdt", 0) > 0]
        losses = [t for t in closed if getattr(t, "pnl_usdt", 0) <= 0]
        n      = len(closed)
        wr     = len(wins) / n * 100.0 if n > 0 else 0.0
        avg_w  = sum(getattr(t, "pnl_usdt", 0) for t in wins)   / len(wins)   if wins   else 0.0
        avg_l  = sum(getattr(t, "pnl_usdt", 0) for t in losses)  / len(losses) if losses else 0.0
        exp    = wr / 100.0 * avg_w + (1.0 - wr / 100.0) * avg_l
        rr     = abs(avg_w / avg_l) if avg_l != 0 and wins and losses else 0.0

        # WR mínimo dinámico basado en el RR real observado
        wr_breakeven = 1.0 / (1.0 + rr) * 100.0 if rr > 0 else 50.0
        wr_min       = wr_breakeven * self._FIB_WR_BUFFER

        c_wr     = wr      >= wr_min
        c_rr     = rr      >= self._FIB_RR_MIN
        c_exp    = exp     >= self._FIB_EXPECT_MIN
        c_trades = n       >= self._FIB_TRADES_MIN
        c_pnl    = pnl_pct >= self._FIB_PNL_MIN
        criterios = [c_wr, c_rr, c_exp, c_trades, c_pnl]
        n_pass    = sum(criterios)
        aprobado  = all(criterios)

        # Desglose por par
        # Trade.symbol está en formato ccxt "PAXG/USDT"; pares están en store "PAXGUSDT"
        por_par: dict = {}
        for sym in pares:
            ccxt_fmt = f"{sym[:-4]}/USDT"   # "PAXGUSDT" → "PAXG/USDT"
            t_sym = [t for t in closed if getattr(t, "symbol", "") == ccxt_fmt]
            if not t_sym:
                por_par[sym] = {"trades": 0}
                continue
            w_s   = [t for t in t_sym if getattr(t, "pnl_usdt", 0) > 0]
            l_s   = [t for t in t_sym if getattr(t, "pnl_usdt", 0) <= 0]
            wr_s  = len(w_s) / len(t_sym) * 100
            avg_ws = sum(t.pnl_usdt for t in w_s) / len(w_s) if w_s else 0.0
            avg_ls = sum(t.pnl_usdt for t in l_s) / len(l_s) if l_s else 0.0
            rr_s  = abs(avg_ws / avg_ls) if avg_ls != 0 and w_s and l_s else 0.0
            exp_s = sum(t.pnl_usdt for t in t_sym) / len(t_sym)
            pnl_s = sum(t.pnl_usdt for t in t_sym)
            por_par[sym] = {
                "trades"   : len(t_sym),
                "wr"       : round(wr_s,  1),
                "rr"       : round(rr_s,  2),
                "expect"   : round(exp_s, 3),
                "pnl_usdt" : round(pnl_s, 2),
            }

        # Imprimir sección
        sep = "═" * 62
        print(f"\n{sep}")
        print(f"  ANÁLISIS FIBONACCI — Nivel {nivel} ({n_pares} par{'es' if n_pares > 1 else ''})")
        print(f"  Pares: {', '.join(pares)}")
        print(sep)
        print(f"  Trades:     {n:>6}   {'✓' if c_trades else '✗'} >= {self._FIB_TRADES_MIN}")
        print(f"  Win rate:   {wr:>5.1f}%  {'✓' if c_wr  else '✗'} >= {wr_min:.1f}%"
              f"  (break-even {wr_breakeven:.1f}% + 20% buffer)")
        print(f"  RR real:    {rr:>5.2f}x  {'✓' if c_rr  else '✗'} >= {self._FIB_RR_MIN}x")
        print(f"  Expectancy: ${exp:>+.4f}  {'✓' if c_exp else '✗'} >= ${self._FIB_EXPECT_MIN:.2f}")
        print(f"  PnL:        {pnl_pct:>+.2f}%  {'✓' if c_pnl else '✗'} >= {self._FIB_PNL_MIN:.1f}%")

        # Desglose por par
        if n_pares > 1:
            print(f"\n  DESGLOSE POR PAR:")
            print(f"  {'Par':<15} {'Trades':>7} {'WR':>7} {'RR':>7} {'Expect':>9} {'PnL':>9}")
            print(f"  {'─'*58}")
            for sym, d in por_par.items():
                if d["trades"] == 0:
                    print(f"  {sym:<15} {'0':>7} {'N/A':>7} {'N/A':>7} {'N/A':>9} {'N/A':>9}")
                else:
                    print(f"  {sym:<15} {d['trades']:>7} "
                          f"{d['wr']:>6.1f}% {d['rr']:>6.2f}x "
                          f"{d['expect']:>+8.3f} {d['pnl_usdt']:>+8.2f}")

        siguiente = self._fibonacci_siguiente(n_pares)
        if aprobado:
            print(f"\n  ✓ NIVEL {nivel} APROBADO ({n_pass}/5) "
                  f"— avanzar a {siguiente} pares")
        else:
            fallidos = []
            if not c_wr:     fallidos.append(f"WR {wr:.1f}%<{wr_min:.1f}%")
            if not c_rr:     fallidos.append(f"RR {rr:.2f}x<{self._FIB_RR_MIN}x")
            if not c_exp:    fallidos.append(f"Expect ${exp:+.4f}")
            if not c_trades: fallidos.append(f"Trades {n}<{self._FIB_TRADES_MIN}")
            if not c_pnl:    fallidos.append(f"PnL {pnl_pct:+.2f}%")
            print(f"\n  ✗ NIVEL {nivel} NO APROBADO ({n_pass}/5) "
                  f"— ajustar: {', '.join(fallidos)}")

        # Guardar en fibonacci_tracking.json
        tracking_path = _RESULTS_DIR.parent / "fibonacci_tracking.json"
        try:
            existing: dict = {}
            if tracking_path.exists():
                with open(tracking_path, encoding="utf-8") as _f:
                    existing = _json.load(_f)
        except Exception:
            existing = {}

        nivel_key = f"nivel_{nivel}"
        existing[nivel_key] = {
            "pares"             : pares,
            "n_pares"           : n_pares,
            "trades"            : n,
            "wr"                : round(wr,          2),
            "rr"                : round(rr,          3),
            "expectancy"        : round(exp,         4),
            "pnl_pct"           : round(pnl_pct,     2),
            "wr_min_requerido"  : round(wr_min,      2),
            "wr_breakeven"      : round(wr_breakeven, 2),
            "aprobado"          : aprobado,
            "criterios"         : {
                "wr": c_wr, "rr": c_rr, "expectancy": c_exp,
                "trades": c_trades, "pnl": c_pnl,
            },
            "siguiente_nivel"   : siguiente,
            "dias_simulados"    : self.dias,
            "fecha"             : str(_date.today()),
            "por_par"           : por_par,
        }

        try:
            with open(tracking_path, "w", encoding="utf-8") as _f:
                _json.dump(existing, _f, indent=2, ensure_ascii=False)
            print(f"\n  Guardado en: {tracking_path.name}")
        except Exception as _e:
            print(f"\n  [!] No se pudo guardar fibonacci_tracking.json: {_e}")

        return existing[nivel_key]

    @staticmethod
    def _fibonacci_nivel(n_pares: int) -> int:
        """Retorna el número Fibonacci correspondiente al número de pares."""
        seq = [1, 2, 3, 5, 8, 13, 21, 34, 55]
        for v in seq:
            if n_pares <= v:
                return v   # Devuelve el valor (ej. 5), no el índice (4)
        return seq[-1]

    @staticmethod
    def _fibonacci_siguiente(n_pares: int) -> int:
        """Retorna el número de pares del siguiente nivel Fibonacci."""
        seq = [1, 2, 3, 5, 8, 13, 21, 34, 55]
        for v in seq:
            if v > n_pares:
                return v
        return seq[-1]


# ══════════════════════════════════════════════════════════════════════════════
# Punto de entrada desde main_unified.py
# ══════════════════════════════════════════════════════════════════════════════

def main_historico(
    dias           : int              = 90,
    top_n          : int              = 50,
    capital        : float            = 1000.0,
    display_cada   : int              = 100,
    symbols_filter : "list[str]|None" = None,
) -> dict:
    """
    Llamado desde main_unified.py cuando el usuario elige modo [2] HISTÓRICO.
    Retorna el dict de métricas del reporte.

    symbols_filter: lista de símbolos (ej. ["PAXGUSDT"]) o None=todos.
    """
    sim = HistoricalSimulator(
        dias=dias, top_n=top_n,
        capital=capital, display_cada=display_cada,
        symbols_filter=symbols_filter,
    )
    return sim.run()


# ══════════════════════════════════════════════════════════════════════════════
# CLI standalone
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Simulación histórica del Momentum Scanner sobre MarketStore"
    )
    parser.add_argument(
        "--dias",         type=int,   default=90,
        help="Días a simular (def: 90)"
    )
    parser.add_argument(
        "--top_n",        type=int,   default=50,
        help="Número de pares a incluir (def: 50)"
    )
    parser.add_argument(
        "--capital",      type=float, default=1000.0,
        help="Capital inicial USDT (def: 1000)"
    )
    parser.add_argument(
        "--display_cada", type=int,   default=100,
        help="Imprimir progreso cada N ticks (def: 100)"
    )
    parser.add_argument(
        "--symbols", type=str, default="",
        help="Pares a simular separados por coma (ej: PAXGUSDT,XAGUSDT). Vacío=todos"
    )
    args = parser.parse_args()
    symbols_filter = [s.strip() for s in args.symbols.split(",") if s.strip()] \
                     if args.symbols else None
    main_historico(
        dias           = args.dias,
        top_n          = args.top_n,
        capital        = args.capital,
        display_cada   = args.display_cada,
        symbols_filter = symbols_filter,
    )
