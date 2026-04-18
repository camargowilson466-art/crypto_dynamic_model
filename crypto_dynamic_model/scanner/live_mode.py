"""
live_mode.py — Modo de actualización en vivo (CRYPTO ANALYZER v5.4)
================================================================
Arquitectura de 3 threads sobre el ranking del scan inicial:

  Thread 1 — price_updater  (cada   5s) : Precio, Var1h%, L/S%, MomDir
  Thread 2 — top20_rescan   (cada  60s) : Score, Señal, todos los componentes
  Thread 3 — full_rescan    (cada  20m) : Re-ranking completo del mercado
  Thread 0 — display        (continuo)  : Tabla Rich en pantalla (1 FPS)

Consumo estimado de requests/hora:
  Price update : 20 símbolos × 2 calls × 720  =  28,800 /h
  Top20 rescan : 20 símbolos × 8 calls × 60   =   9,600 /h
  Full rescan  : 146 símbols × 8 calls × 3    =   3,504 /h
  ─────────────────────────────────────────────────────────
  TOTAL estimado                              ~  41,904 /h
  Límite Binance Spot API (1,200 req/min)        72,000 /h  ✅
================================================================
"""

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import TYPE_CHECKING

# ── Diagnóstico en tiempo real — Vista [0] ───────────────────────────────────
try:
    from scanner.diagnostics import diag as _diag, build_diag_panel
    _diag.install_logging_handler()
    _diag.install_thread_excepthook()
    _DIAG_AVAILABLE = True
except Exception:
    _DIAG_AVAILABLE = False
    _diag           = None
    def build_diag_panel(state=None):  # type: ignore
        return Panel("[dim]Módulo de diagnóstico no disponible[/]",
                     title="[0] DIAGNÓSTICO", border_style="red")

if TYPE_CHECKING:
    from trading.paper_trader import PaperTrader

from trading.risk_engine import (
    MAX_OPEN_TRADES, MIN_STREAK, MIN_JENS_SCORE,
    JENKINS_DIRECT_ENTRY_FUERZA, JENKINS_DIRECT_ENTRY_SCORE,
)

import numpy as np
from rich             import box
from rich.console     import Console
from rich.layout      import Layout
from rich.live        import Live
from rich.panel       import Panel
from rich.table       import Table
from rich.text        import Text

from scanner.sector_detector import sector_detector_thread
from scanner.momentum_scanner import (
    MAX_WORKERS,
    MIN_VOLUME_USDT,
    MOM_DIR_PERIODS,
    REVERSAL_MIN_CONDITIONS,
    REVERSAL_WATCH_CONDITIONS,
    REVERSAL_MONITOR_CONDITIONS,
    TOP_N_SYMBOLS,
    _calculate_reversal_levels,
    _check_reversal_candidate,
    _fetch_orderbook_data,
    _fetch_ohlcv,                 # FIX BUG 3: necesario para fetch_mom_dir_for_extremes
    analyze_symbol,
    get_active_symbols,
    get_momentum_direction,
    get_usdt_symbols,
    # EXTREME MOVES
    EXTREME_VAR24H_MIN,
    EXTREME_MAX_SHOW,
    SHOW_EXTREME_MOVES,
    classify_extreme,
    collect_extreme_moves,
    fetch_mom_dir_for_extremes,   # FIX 1
    # FIX 2 + FIX 3
    REVERSAL_INVALID_MOM_DIRS,
    _calculate_reversal_score,
)


import pandas as pd

# ─────────────────────────────────────────────────────────────────
# ── CONFIG v5.4 — LIVE MODE ──────────────────────────────────────
# ─────────────────────────────────────────────────────────────────
# LIVE MODE: Intervalos de actualización
# Umbral de score mínimo para enrutar reversiones al paper trader como SHORT
REV_SCORE_MIN          = 35     # TRB(42) y GWEI(36) pasan; ruido < 35 filtrado

LIVE_MODE_ENABLED      = True   # activar modo live tras el scan
PRICE_UPDATE_INTERVAL  = 5      # segundos entre updates de precio/BS/MomDir

TOP20_RESCAN_INTERVAL  = 60     # segundos entre re-scan completo top 20
FULL_RESCAN_INTERVAL   = 300    # FIX TIMING: 5 min — detectar pumps antes de que escapen
JENKINS_SCAN_INTERVAL  = 30     # Jenkins independiente — scan rápido 80 tokens

# LIVE MODE: Parámetros de scanning
TOP_N_LIVE             = 20     # símbolos visibles en la tabla live
PRICE_UPDATE_WORKERS   = 6      # threads paralelos para actualización de precio
LIVE_OB_DEPTH          = 10     # niveles de orderbook en modo live (más ligero)
CLOSES_BUFFER          = 50     # precios a mantener en buffer por símbolo
RATE_LIMIT_BACKOFF     = 10     # segundos de espera al recibir rate limit (429)

# MEJORA 2: Ticker Watcher — Thread 4
TICKER_WATCH_ENABLED   = True   # activar watcher del mercado completo
LIVE_COMPACT_MODE      = False  # True = ocultar E%/M%/A%/V%/MA% para ganar espacio
TICKER_WATCH_INTERVAL  = 60     # segundos entre llamadas a fetch_tickers
TICKER_WATCH_DELTA_MIN = 2.0    # % cambio mínimo en 60s para alertar
TICKER_WATCH_DELTA_PUMP= 4.0    # % cambio en 60s → alerta fuerte (PUMP ⚡)
TICKER_WATCH_MAX_SHOW  = 5      # máximo de alertas a mostrar en el panel


# ─────────────────────────────────────────────────────────────────
# ── MacroFilter: caché de DataFrames diarios ─────────────────────
# ─────────────────────────────────────────────────────────────────
_DF1D_TTL    = 1800   # 30 min — los datos diarios cambian lento
_DF1D_CACHE: dict = {}   # {symbol: (timestamp, DataFrame)}


def _fetch_df_1d(exchange, symbol: str) -> "pd.DataFrame | None":
    """
    Descarga 50 velas diarias del símbolo para el MacroFilter.
    Cachea el resultado 30 minutos para no saturar el API.
    Retorna None si falla — el MacroFilter lo maneja como pass-through.
    """
    now = time.time()
    cached = _DF1D_CACHE.get(symbol)
    if cached and (now - cached[0]) < _DF1D_TTL:
        return cached[1]

    try:
        raw = exchange.fetch_ohlcv(symbol, timeframe="1d", limit=50)
        if not raw or len(raw) < 20:
            return None
        df = pd.DataFrame(
            raw,
            columns=["timestamp", "open", "high", "low", "close", "volume"],
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df = df.set_index("timestamp").astype(float)
        _DF1D_CACHE[symbol] = (now, df)
        return df
    except Exception:
        return None


def _route_reversal_shorts(
    s            : "LiveRankingState",
    paper_trader : "PaperTrader",
    exchange,
) -> int:
    """
    Enruta candidatos del panel de reversiones al paper trader como SHORTs.

    Lee de DOS fuentes:
      - s.ranking      — top 20 del scan (tokens con var24h <= 12%)
      - s.reversal_extra — tokens extremos (var24h > 12%)

    Aplica los mismos filtros que build_reversal_panel + REV_SCORE_MIN.
    El signal="REVERSAL" fuerza dirección SHORT en evaluate_entry.
    Retorna el número de señales procesadas (aprobadas + rechazadas).
    """
    with s.lock:
        all_candidates = list(s.ranking) + list(s.reversal_extra)

    seen: set = set()
    n_sent = 0

    for r in all_candidates:
        sym = r.get("symbol", "")
        if sym in seen:
            continue
        seen.add(sym)

        # Mismo filtro que build_reversal_panel
        mom_dir = r.get("mom_dir", "NEUTRAL")
        if mom_dir in REVERSAL_INVALID_MOM_DIRS:
            continue
        if r.get("var_24h", 0.0) <= 0:
            continue

        is_high, is_watch, n_cond, _ = _check_reversal_candidate(r)
        if not (is_high or is_watch or n_cond >= REVERSAL_MONITOR_CONDITIONS):
            continue

        rev_sc = _calculate_reversal_score(r)
        if rev_sc < REV_SCORE_MIN:
            continue

        try:
            short_row = dict(r)
            # Normalizar símbolo a formato futures (/USDT → /USDT:USDT)
            sym_futures = sym
            if sym.endswith("/USDT") and not sym.endswith("/USDT:USDT"):
                sym_futures = sym.replace("/USDT", "/USDT:USDT")
            short_row["symbol"] = sym_futures

            # FIX S2+S3: el precio en `r` puede ser spot y tener hasta 5 min
            # de antigüedad (capturado al inicio del full_rescan_silent).
            # Fetcher un ticker futures fresco para usar precio real de ejecución.
            # Si falla, se usa el precio del scan como fallback.
            try:
                _ticker = exchange.fetch_ticker(sym_futures)
                _live_price = float(_ticker.get("last") or _ticker.get("close") or 0)
                if _live_price > 0:
                    short_row["price"] = _live_price
            except Exception:
                pass   # fallback: precio del scan

            # Campos requeridos por evaluate_entry
            short_row["signal"]  = "REVERSAL"
            short_row["var_24h"] = short_row.pop("var24h", short_row.get("var_24h", 0.0))
            short_row["vol_24h"] = short_row.get("volume", short_row.get("vol_24h", 0.0))
            short_row.setdefault("streak",       MIN_STREAK)
            short_row.setdefault("buy_ratio",    0.45)
            short_row.setdefault("atr_last",     0.0)
            short_row.setdefault("fuerza_v",     0.0)
            short_row.setdefault("vol_decaying", r.get("vol_decaying", False))
            # FIX: usar max(jens_score_actual, rev_sc, MIN_JENS_SCORE) en vez de
            # setdefault que no sobreescribe valores existentes < threshold.
            # Si analyze_symbol ya puso jens_score=35 y el rev_sc=55, el setdefault
            # dejaba 35 → rechazo. Ahora usamos el más alto de los tres valores.
            _existing_jens = float(short_row.get("jens_score", 0.0))
            short_row["jens_score"] = max(_existing_jens, float(rev_sc), MIN_JENS_SCORE)
            jens  = {"score": short_row["jens_score"]}
            paper_trader.process_signal(short_row, jens, df=None)
            n_sent += 1
        except Exception:
            pass

    return n_sent


# ─────────────────────────────────────────────────────────────────
# ── Estilos Rich para MomDir ─────────────────────────────────────
# ─────────────────────────────────────────────────────────────────
_MOM_STYLES: dict[str, tuple[str, str]] = {
    "ACELERANDO": ("↑↑", "bold bright_green"),
    "SUBIENDO":   ("↑",  "green"),
    "LATERAL":    ("→",  "yellow"),
    "BAJANDO":    ("↓",  "red"),
    "COLAPSANDO": ("↓↓", "bold bright_red"),
    "NEUTRAL":    ("—",  "dim"),
}


def _fmt_price(price: float) -> str:
    """LIVE MODE: Formatea precio con número adecuado de decimales."""
    if price >= 1000:  return f"${price:,.2f}"
    if price >= 1:     return f"${price:.4f}"
    if price >= 0.01:  return f"${price:.5f}"
    return f"${price:.6f}"


# ─────────────────────────────────────────────────────────────────
# ── LIVE MODE: Estado compartido entre threads ───────────────────
# ─────────────────────────────────────────────────────────────────

class LiveRankingState:
    """
    LIVE MODE: Contenedor de estado compartido entre los 3 threads
    de actualización y el thread de display.

    Todo acceso a `ranking` debe hacerse con el lock adquirido.
    Los métodos `update_*` adquieren el lock internamente.
    """

    def __init__(self) -> None:
        self.lock               = threading.Lock()
        self.ranking: list[dict] = []

        # Timestamps de última actualización (float epoch)
        self.last_price_update  = 0.0
        self.last_top20_rescan  = 0.0
        self.last_full_rescan   = 0.0

        # Estado del full rescan en curso
        self.is_rescanning      = False
        self.rescan_progress    = 0       # 0–100

        # Último error para mostrar en la status bar
        self.error_message      = ""

        # EXTREME MOVES: snapshot inicial, actualizado en run_live_display startup
        self.extreme_moves: list[dict] = []

        # FIX REVERSAL: tokens con var24h > 12% del scan paralelo
        # No estan en self.ranking pero son los mejores candidatos a reversion
        self.reversal_extra: list[dict] = []

        # MEJORA 2: alertas del Ticker Watcher (tokens fuera del ranking)
        self.ticker_alerts: list[dict] = []

        # KEYBOARD NAV: vista activa
        self.current_view: int = 1
        self.view_names = {
            1: "TRADING",
            2: "P&D DETECTOR",
            3: "PAPER TRADING",
            4: "JENKINS",
            5: "ESTADÍSTICA",
            6: "IA",
        }

        # JENKINS v5.4: resultados del escaneo autónomo de fuerza parabólica
        self.jenkins_results: list = []
        self.last_jenkins_scan: float = 0.0   # timestamp del último scan Jenkins

        # FIX E0: racha de señales LONG consecutivas por símbolo.
        # analyze_symbol no retorna "streak" — lo mantenemos aquí entre ciclos.
        # Se incrementa cada vez que el símbolo tiene una señal LONG válida;
        # se resetea a 0 cuando la señal cae (NORMAL, EXHAUSTED, etc.).
        self._streak: dict[str, int] = {}

    # ── Actualizaciones parciales ─────────────────────────────────

    def update_prices(self, updates: "dict[str, dict]") -> None:
        """
        LIVE MODE: Actualiza precio, var_1h, buy_ratio, mom_dir, mom_dir_sym,
        has_wall y wall_size para múltiples símbolos en una sola adquisición del lock.

        `updates` = {symbol: {price, var_1h, buy_ratio, mom_dir, mom_dir_sym,
                               has_wall, wall_size}}
        """
        with self.lock:
            for row in self.ranking:
                sym = row["symbol"]
                if sym not in updates:
                    continue
                u = updates[sym]
                row["price"]       = u["price"]
                row["var_1h"]      = u["var_1h"]
                row["buy_ratio"]   = u["buy_ratio"]
                row["has_wall"]    = u.get("has_wall",  False)  # FIX BUG 1: muro actualizado cada 5s
                row["wall_size"]   = u.get("wall_size", 0.0)    # FIX BUG 1: para score magnitud
                row["mom_dir"]     = u["mom_dir"]
                row["mom_dir_sym"] = u["mom_dir_sym"]
                # Mantener closes_buffer actualizado con el nuevo precio
                buf = row.setdefault("_closes_buf", list(row.get("price_arr", [])))
                buf.append(u["price"])
                if len(buf) > CLOSES_BUFFER:
                    buf[:] = buf[-CLOSES_BUFFER:]
            self.last_price_update = time.time()

    def update_top20(self, new_data: "list[dict]") -> None:
        """
        LIVE MODE: Actualiza los datos completos de los top 20 y reordena.
        Preserva el closes_buffer de cada símbolo.
        """
        with self.lock:
            sym_to_new = {r["symbol"]: r for r in new_data}
            for i, row in enumerate(self.ranking[:TOP_N_LIVE]):
                if row["symbol"] not in sym_to_new:
                    continue
                new_row = sym_to_new[row["symbol"]]
                new_row["_closes_buf"] = row.get("_closes_buf", [])
                self.ranking[i] = new_row
            # Reordenar solo el top 20, no mover el resto
            top20 = sorted(
                self.ranking[:TOP_N_LIVE],
                key=lambda x: x["score"], reverse=True,
            )
            self.ranking = top20 + self.ranking[TOP_N_LIVE:]
            self.last_top20_rescan = time.time()

    def update_full_ranking(self, new_ranking: "list[dict]") -> None:
        """
        LIVE MODE: Reemplaza el ranking completo (full rescan o inicialización).
        Inicializa el closes_buffer de cada símbolo con su price_arr.
        """
        with self.lock:
            for row in new_ranking:
                row["_closes_buf"] = list(row.get("price_arr", []))
            self.ranking = new_ranking
            self.last_full_rescan = time.time()


# Instancia global — compartida entre todos los threads del proceso.
state = LiveRankingState()


# ─────────────────────────────────────────────────────────────────
# ── LIVE MODE: Construcción de la tabla Rich ─────────────────────
# ─────────────────────────────────────────────────────────────────

def build_live_table(s: LiveRankingState) -> Table:
    """
    LIVE MODE: Construye la tabla Rich con los datos actuales del estado.
    Rich gestiona internamente el diff — solo reconstruimos el objeto Table.
    Se llama desde el thread de display cada segundo.
    """
    table = Table(
        title="[bold cyan]ALTCOIN MOMENTUM SCANNER  v5.4 FUTUROS  —  ● LIVE[/]",
        box=box.SIMPLE,
        show_header=True,
        header_style="bold cyan",
        border_style="cyan",
        expand=True,
        padding=(0, 0),
    )
    table.add_column("#",       style="dim",  width=3,  justify="right")
    table.add_column("Symbol",               width=10)
    table.add_column("Precio",               width=11, justify="right")
    table.add_column("Var1h%",               width=7,  justify="right")
    table.add_column("Var24h%", style="dim", width=7,  justify="right")
    table.add_column("L/S%",                 width=5,  justify="right")
    table.add_column("MomDir",               width=6,  justify="center")
    table.add_column("Score",                width=6,  justify="right")
    table.add_column("Señal",                width=20)
    if not LIVE_COMPACT_MODE:
        table.add_column("E%",  style="dim", width=4,  justify="right")
        table.add_column("M%",  style="dim", width=4,  justify="right")
        table.add_column("A%",  style="dim", width=4,  justify="right")
        table.add_column("V%",  style="dim", width=4,  justify="right")
        table.add_column("MA%", style="dim", width=4,  justify="right")
    table.add_column("Jens",    style="dim", width=5,  justify="right")
    table.add_column("Curv",    style="dim", width=4,  justify="center")
    table.add_column("Fza",                 width=5,  justify="right")   # JENKINS v5.4

    with s.lock:
        rows = list(s.ranking[:TOP_N_LIVE])

    for i, row in enumerate(rows, 1):
        # ── Var1h% ───────────────────────────────────────────────
        v1h = row.get("var_1h", 0.0)
        t_v1h = Text(f"{v1h:+.1f}%")
        t_v1h.stylize("green" if v1h >= 0 else "red")

        # ── Var24h% ──────────────────────────────────────────────
        v24 = row.get("var_24h", 0.0)
        t_v24 = Text(f"{v24:+.1f}%")
        t_v24.stylize("dim green" if v24 >= 0 else "dim red")

        # ── L/S% ──────────────────────────────────────────────────
        bs = row.get("buy_ratio", 0.5) * 100
        t_bs = Text(f"{bs:.0f}%")
        t_bs.stylize(
            "green" if bs >= 55 else "red" if bs <= 45 else "yellow"
        )

        # ── MomDir ───────────────────────────────────────────────
        mom_key = row.get("mom_dir", "NEUTRAL")
        sym_vis, mom_color = _MOM_STYLES.get(mom_key, ("—", "dim"))
        t_mom = Text(sym_vis, style=mom_color)

        # ── Score + Señal ────────────────────────────────────────
        score  = row.get("score", 0.0)
        signal = row.get("signal", "NORMAL")
        notes  = " ".join(row.get("signal_notes", []))
        signal_full = f"{signal} {notes}".strip()

        if   "HIGH PROB PUMP" in signal: ss = "bold bright_green"
        elif "MOMENTUM BUILD"  in signal: ss = "green"
        elif "SHORT SQUEEZE"   in signal: ss = "bold bright_cyan"   # v5.4
        elif "EXHAUSTED"       in signal: ss = "bold bright_red"
        elif "LATE ENTRY"      in signal: ss = "yellow"
        elif "ACCUMULATION"    in signal: ss = "cyan"
        else:                            ss = "dim"

        # ── Componentes ──────────────────────────────────────────
        comp  = row.get("components", {})

        # Jens Score — acepta dict o valor numérico directo
        jens_val  = ""
        jens_data = row.get("jens")
        if isinstance(jens_data, dict):
            jens_val = f"{jens_data.get('score', 0):.0f}"
        elif isinstance(jens_data, (int, float)):
            jens_val = f"{jens_data:.0f}"

        # Curvatura parabólica como símbolo
        curv_sym = row.get("curv_sym", "→")

        base_row = [
            str(i),
            row["symbol"].split("/")[0],
            _fmt_price(row["price"]),
            t_v1h,
            t_v24,
            t_bs,
            t_mom,
            Text(f"{score:.1f}", style=ss),
            Text(signal_full,    style=ss),
        ]
        if not LIVE_COMPACT_MODE:
            base_row += [
                f"{comp.get('energy',   0.0):.0f}%",
                f"{comp.get('momentum', 0.0):.0f}%",
                f"{comp.get('atr_comp', 0.0):.0f}%",
                f"{comp.get('volume',   0.0):.0f}%",
                f"{comp.get('ma_align', 0.0):.0f}%",
            ]
        # ── Fza (Fuerza volumétrica Jenkins) ────────────────────
        fuerza_v = row.get("fuerza_v", 0.0)
        if fuerza_v >= 5.0:
            fza_text = Text(f"{fuerza_v:.1f}x", style="bright_red")
        elif fuerza_v >= 2.5:
            fza_text = Text(f"{fuerza_v:.1f}x", style="bright_green")
        elif fuerza_v >= 1.1:
            fza_text = Text(f"{fuerza_v:.1f}x", style="yellow")
        else:
            fza_text = Text("─", style="dim")

        base_row += [jens_val, curv_sym, fza_text]
        table.add_row(*base_row)

    return table


def build_status_bar(s: LiveRankingState) -> Panel:
    """
    LIVE MODE: Panel inferior con countdown timers y estado del sistema.
    """
    now = time.time()
    np_ = max(0.0, PRICE_UPDATE_INTERVAL - (now - s.last_price_update))
    nt  = max(0.0, TOP20_RESCAN_INTERVAL  - (now - s.last_top20_rescan))
    nf  = max(0.0, FULL_RESCAN_INTERVAL   - (now - s.last_full_rescan))

    if s.is_rescanning:
        rescan_txt = (
            f"[yellow]🔄 Full rescan en curso... {s.rescan_progress}%[/]"
        )
    else:
        m, sec = divmod(int(nf), 60)
        rescan_txt = f"[dim]Full rescan en: {m:02d}:{sec:02d}[/]"

    err_txt = f"  [bold red]{s.error_message}[/]" if s.error_message else ""

    body = (
        f"[cyan]Precio:[/] [white]{np_:.0f}s[/]   "
        f"[cyan]Top20:[/] [white]{nt:.0f}s[/]   "
        f"{rescan_txt}"
        f"[dim]   {time.strftime('%H:%M:%S')} UTC[/]"
        f"{err_txt}"
    )
    return Panel(body, style="dim", height=3)


def build_jenkins_panel(s: LiveRankingState) -> "Panel | None":
    """
    JENKINS v5.4: Panel con el ranking de fuerza parabólica.
    Muestra los tokens con mayor fuerza volumétrica detectados por
    el escaneo autónomo Jenkins (top 180 por volumen).
    """
    from rich.panel import Panel as _Panel

    with s.lock:
        jenkins_results = list(s.jenkins_results)

    if not jenkins_results:
        return None

    lines = []
    for r in jenkins_results[:8]:
        sym   = r.symbol.split("/")[0]
        fuerza = r.fuerza_v
        score  = r.score_jenkins
        dir_c  = "bright_green" if r.direccion == "LONG" else "bright_red"
        dir_s  = "↑LONG" if r.direccion == "LONG" else "↓SHORT"
        lev    = r.lev_sug
        poc    = r.poc_4h

        if fuerza >= 5.0:
            fc, fi = "bright_red", "💥"
        elif fuerza >= 2.5:
            fc, fi = "bright_green", "🚀"
        else:
            fc, fi = "yellow", "⚡"

        lines.append(
            f"[{fc}]{fi} {sym:<10}[/]  "
            f"[white]Fuerza:{fuerza:>5.1f}x[/]  "
            f"[{fc}]Score:{score:>8.5f}[/]  "
            f"[{dir_c}]{dir_s}[/]  "
            f"[dim]Lev:{lev}x  POC:{poc:.5f}[/]"
        )

    if not lines:
        return None

    return _Panel(
        "\n".join(lines),
        title="[bold bright_green]🏛️ JENKINS — Fuerza Parabólica (Top Volumen)[/]",
        border_style="bright_green",
        expand=True,
    )


def build_status_bar_with_view(s: LiveRankingState) -> Panel:
    """
    KEYBOARD NAV: Status bar con indicadores de 8 vistas.
    Teclas: 1=TRADING  2=P&D  3=PAPER  4=JENKINS  5=STATS  6=IA  7=PTC  ←/→ navegar
    """
    now = time.time()
    np_ = max(0.0, PRICE_UPDATE_INTERVAL - (now - s.last_price_update))
    nt  = max(0.0, TOP20_RESCAN_INTERVAL  - (now - s.last_top20_rescan))
    nf  = max(0.0, FULL_RESCAN_INTERVAL   - (now - s.last_full_rescan))

    if s.is_rescanning:
        rescan_txt = f"[yellow]Rescan {s.rescan_progress}%[/]"
    else:
        m, sec = divmod(int(nf), 60)
        rescan_txt = f"[dim]Rescan:{m:02d}:{sec:02d}[/]"

    err_txt = f"  [bold red]{s.error_message}[/]" if s.error_message else ""

    # J⚡: segundos desde el último scan Jenkins
    last_j = getattr(s, "last_jenkins_scan", 0)
    if last_j > 0:
        j_ago = int(time.time() - last_j)
        j_str = f"  [bright_green]J⚡:{j_ago}s[/]"
    else:
        j_str = "  [dim]J⚡:--[/]"

    cv = s.current_view
    _VIEWS = {
        0: ("[bold red][0]DIAG[/]",               "[dim][0]diag[/]"),
        1: ("[bold cyan][1]TRADING[/]",            "[dim][1]trading[/]"),
        2: ("[bold magenta][2]P&D[/]",             "[dim][2]p&d[/]"),
        3: ("[bold green][3]PAPER[/]",             "[dim][3]paper[/]"),
        4: ("[bold bright_green][4]JENKINS[/]",    "[dim][4]jenkins[/]"),
        5: ("[bold yellow][5]ESTADÍSTICA[/]",      "[dim][5]stats[/]"),
        6: ("[bold bright_cyan][6]IA[/]",          "[dim][6]ia[/]"),
        7: ("[bold bright_yellow][7]PTC[/]",       "[dim][7]ptc[/]"),
        8: ("[bold white][8]LIFECYCLE[/]",         "[dim][8]lifecycle[/]"),
        9: ("[bold bright_blue][9]DECISIONS[/]",  "[dim][9]decisions[/]"),
    }
    view_bar = "  ".join(on if i == cv else off for i, (on, off) in _VIEWS.items())

    body = (
        f"{view_bar}   "
        f"[dim]←/→[/]   "
        f"[bold yellow]Q[/][dim] salir[/]   "
        f"[cyan]Precio:[/][white]{np_:.0f}s[/]  "
        f"[cyan]Top20:[/][white]{nt:.0f}s[/]  "
        f"{rescan_txt}"
        f"{j_str}"
        f"[dim]  {time.strftime('%H:%M:%S')}[/]"
        f"{err_txt}"
    )
    return Panel(body, style="dim", height=3)


def build_reversal_panel(s: LiveRankingState) -> "Panel | None":
    """
    LIVE MODE: Panel compacto de reversiones para el display en vivo.

    Lee de DOS fuentes:
      1. s.ranking       — top 20 del scan LONG (var24h <= 12%)
      2. s.reversal_extra — tokens con var24h > 12% del scan paralelo
         (son los mejores candidatos a reversion — REZ, etc.)

    FIX BUG 2: Excluye MomDir subiendo y var_24h <= 0
    FIX BUG 1: Score diferenciado por magnitud
    """
    with s.lock:
        all_candidates = list(s.ranking) + list(s.reversal_extra)

    lines: list[str] = []
    seen: set[str] = set()  # evitar duplicados si un token aparece en ambas listas

    for r in all_candidates:
        sym = r.get("symbol", "")
        if sym in seen:
            continue
        seen.add(sym)

        # FIX BUG 2a: excluir tokens con momentum subiendo
        mom_dir = r.get("mom_dir", "NEUTRAL")
        if mom_dir in REVERSAL_INVALID_MOM_DIRS:
            continue

        # FIX BUG 2b: excluir tokens con var_24h negativa o cero
        if r.get("var_24h", 0.0) <= 0:
            continue

        is_high, is_watch, n_cond, flags = _check_reversal_candidate(r)
        if not (is_high or is_watch or n_cond >= REVERSAL_MONITOR_CONDITIONS):
            continue

        # FIX BUG 1: score por magnitud — diferencia tokens
        rev_sc = _calculate_reversal_score(r)
        if rev_sc < 25:   # umbral bajo para no filtrar candidatos válidos
            continue

        v24     = r.get("var_24h",  0.0)
        bs_pct  = r.get("buy_ratio", 0.5) * 100
        sym_vis, _ = _MOM_STYLES.get(mom_dir, ("—", "dim"))
        icons   = "".join("✅" if f else "⬜" for f in flags)
        sym_display = sym.split("/")[0]

        if rev_sc >= 70:
            color, label = "bright_red",  "ALTA PROB"
        elif rev_sc >= 50:
            color, label = "yellow",      "WATCHLIST"
        elif n_cond >= REVERSAL_WATCH_CONDITIONS:
            color, label = "yellow",      "WATCHLIST"
        else:
            color, label = "cyan",        "MONITORING"

        lines.append(
            f"[{color}]{sym_display:<10}[/]  "
            f"[dim]{v24:+.1f}% {bs_pct:.0f}% {sym_vis}[/]  "
            f"[white]{rev_sc}/100[/]  {icons}  [{color}]{label}[/]"
        )

    if not lines:
        return None

    return Panel(
        "\n".join(lines),
        title="[bold red]🔴 REVERSIONES POTENCIALES[/]",
        border_style="red",
        expand=True,
    )


# EXTREME MOVES: helper para colectar extremos desde tickers (1 call al startup)
def _collect_extremes_for_live(exchange, active_symbols) -> list[dict]:
    """
    # EXTREME MOVES: Descarga tickers una sola vez al inicio del live mode
    y extrae tokens con var24h >= EXTREME_VAR24H_MIN.
    Aplica los mismos filtros de calidad que get_usdt_symbols.
    MomDir se marca '?' — el live mode no tiene OHLCV de estos tokens.
    """
    try:
        tickers = exchange.fetch_tickers(params={"type": "spot"})
    except Exception:
        return []

    _STABLE = {
        "USDC", "BUSD", "TUSD", "FDUSD", "DAI",  "USDP",  "PAX",
        "USD1", "EUR",  "USDD", "FRAX",  "LUSD", "GUSD",  "USDJ",
        "USDE", "PYUSD", "USDCE", "EURC", "AEUR", "CEUR",
    }
    _LEV = {"UP", "DOWN", "BULL", "BEAR", "2L", "2S", "3L", "3S"}
    _EXCL = {
        "USDCUSDT", "BUSDUSDT", "TUSDUSDT", "FDUSDUSDT",
        "USDTUSDT", "BTCDOMUSDT", "DEFIUSDT", "ALTUSDT",
        "USD1USDT", "EURUSDT",
    }

    extremes: list[dict] = []
    for sym, ticker in tickers.items():
        if not sym.endswith("/USDT"):
            continue
        base = sym.split("/")[0]
        if (base + "USDT") in _EXCL or base in _STABLE:
            continue
        if any(t in base for t in _LEV):
            continue
        if active_symbols and (base + "USDT") not in active_symbols:
            continue
        last_price = float(ticker.get("last") or ticker.get("close") or 0)
        if last_price <= 0:
            continue
        var_24h = float(ticker.get("percentage") or 0)
        if var_24h < EXTREME_VAR24H_MIN:
            continue
        extremes.append({
            "symbol":  sym,
            "price":   last_price,
            "var24h":  var_24h,
            "var1h":   0.0,
            "volume":  float(ticker.get("quoteVolume") or 0),
            "mom_dir": "?",
            "mom_sym": "?",
        })

    extremes.sort(key=lambda x: x["var24h"], reverse=True)
    return extremes[:EXTREME_MAX_SHOW]


def build_extreme_moves_text(extremes: list[dict]) -> "Panel | None":
    """
    # EXTREME MOVES: Panel compacto de una línea por token para el live mode.
    Muestra los top 3 extremos. Retorna None si no hay ninguno.
    """
    if not extremes:
        return None

    parts: list[str] = []
    for row in extremes[:3]:
        label, color = classify_extreme(row)
        sym    = row["symbol"].split("/")[0]
        v24    = row["var24h"]
        mom    = row["mom_sym"]
        parts.append(f"[{color}]{sym} +{v24:.1f}%{mom}  {label}[/{color}]")

    body = "  ⚡ EXTREMOS: " + "   ".join(parts)
    if len(extremes) > 3:
        body += f"  [dim]…+{len(extremes)-3} más[/dim]"

    return Panel(
        body,
        title=f"[bold yellow]⚡ MOVIMIENTOS EXTREMOS (var24h>{EXTREME_VAR24H_MIN:.0f}%) — Solo contexto[/]",
        border_style="yellow",
        height=3,
    )


# ─────────────────────────────────────────────────────────────────
# ── LIVE MODE: Thread 1 — Actualización de precios (cada 5s) ─────
# ─────────────────────────────────────────────────────────────────

def _fetch_live_symbol_data(
    exchange,
    symbol: str,
    current_price: float,
) -> "dict | None":
    """
    LIVE MODE: Fetch ligero de ticker + orderbook para un símbolo.
    Retorna dict con price, var_24h, buy_ratio, has_wall, wall_price, wall_size.
    Re-lanza excepciones de rate limit para que el caller las gestione.
    """
    try:
        ticker  = exchange.fetch_ticker(symbol)
        price   = float(
            ticker.get("last")
            or ticker.get("lastPrice")
            or current_price
        )
        var_24h = float(
            ticker.get("percentage")
            or ticker.get("priceChangePercent")
            or 0.0
        )
        _ob_buy_ratio, has_wall, wall_size, wall_price = _fetch_orderbook_data(
            exchange, symbol, price
        )

        # C1: Reemplazar orderbook buy_ratio por taker volume real
        # El OB se mantiene solo para wall detection (has_wall, wall_size, wall_price).
        try:
            from scanner.bs_taker import get_bs_ratio_combinado as _get_bs_taker
            buy_ratio = _get_bs_taker(symbol)
        except Exception:
            buy_ratio = _ob_buy_ratio   # fallback silencioso — no interrumpir el ciclo de precios

        return {
            "price":      price,
            "var_24h":    var_24h,
            "buy_ratio":  buy_ratio,
            "has_wall":   has_wall,
            "wall_size":  wall_size,
            "wall_price": wall_price,
        }
    except Exception as exc:
        msg = str(exc).lower()
        if "429" in msg or "rate limit" in msg or "too many" in msg:
            raise   # re-lanzar para backoff en el caller
        return None


def price_updater_thread(
    exchange,
    s: LiveRankingState,
    stop_event: threading.Event,
    paper_trader: "PaperTrader | None" = None,
    shared_stats: "object | None" = None,
) -> None:
    """
    LIVE MODE: Thread 1 — Actualiza precio, var_1h, L/S%, MomDir
    para los top TOP_N_LIVE símbolos cada PRICE_UPDATE_INTERVAL segundos.

    var_1h se estima comparando el precio actual con el que había
    ~60s atrás en el closes_buffer (12 entradas × 5s = 60s).

    Costo: 20 × 2 calls × 720 ciclos/hora = 28,800 requests/hora.
    """
    while not stop_event.is_set():
        loop_start = time.time()
        if _diag: _diag.heartbeat("price_updater")

        # Obtener snapshot de símbolos y precios actuales
        with s.lock:
            symbols_prices = [
                (r["symbol"], r["price"])
                for r in s.ranking[:TOP_N_LIVE]
            ]

        # FIX FROZEN TRADES: añadir símbolos de trades abiertos que NO estén
        # en el top 20. El updater solo fetchea precios del ranking — si un
        # trade fue abierto en un símbolo que salió del top 20, su precio
        # nunca se actualiza y queda congelado en entry_price para siempre.
        if paper_trader is not None:
            try:
                ranked_syms = {sym for sym, _ in symbols_prices}
                for t in list(paper_trader.open.values()):
                    sym      = t.symbol
                    sym_spot = sym.replace("/USDT:USDT", "/USDT")
                    sym_fut  = sym.replace("/USDT", "/USDT:USDT") if "/USDT:USDT" not in sym else sym
                    if sym not in ranked_syms and sym_spot not in ranked_syms and sym_fut not in ranked_syms:
                        # Usar formato FUTURES para el fetch — el exchange es USDM Futures
                        # y rechaza símbolos en formato spot "/USDT" sin el sufijo ":USDT"
                        symbols_prices.append((sym_fut, t.current_price))
            except Exception:
                pass   # nunca bloquear el updater

        updates: dict[str, dict] = {}

        try:
            with ThreadPoolExecutor(max_workers=PRICE_UPDATE_WORKERS) as ex:
                future_map = {
                    ex.submit(_fetch_live_symbol_data, exchange, sym, cur): sym
                    for sym, cur in symbols_prices
                }
                for future in as_completed(future_map):
                    sym = future_map[future]
                    try:
                        data = future.result()
                    except Exception as exc:
                        msg = str(exc).lower()
                        if "429" in msg or "rate limit" in msg:
                            s.error_message = "⚠ Rate limit — esperando 10s"
                            stop_event.wait(timeout=RATE_LIMIT_BACKOFF)
                            s.error_message = ""
                        continue

                    if data is None:
                        continue

                    # Leer closes_buffer actual (sin lock completo)
                    with s.lock:
                        row_ref = next(
                            (r for r in s.ranking if r["symbol"] == sym), None
                        )
                        buf = list(row_ref.get("_closes_buf", [])) if row_ref else []

                    # var_1h ≈ cambio vs precio de hace ~60s (12 entradas × 5s)
                    if len(buf) >= 12 and buf[-12] != 0:
                        var_1h = (data["price"] - buf[-12]) / buf[-12] * 100.0
                    elif len(buf) >= 2 and buf[0] != 0:
                        var_1h = (data["price"] - buf[0]) / buf[0] * 100.0
                    else:
                        var_1h = 0.0

                    # MomDir recalculado con el buffer + nuevo precio
                    new_buf = buf + [data["price"]]
                    if len(new_buf) > CLOSES_BUFFER:
                        new_buf = new_buf[-CLOSES_BUFFER:]
                    mom_dir, _, mom_sym = get_momentum_direction(
                        np.array(new_buf, dtype=float), n=MOM_DIR_PERIODS
                    )

                    updates[sym] = {
                        "price":       data["price"],
                        "var_1h":      var_1h,
                        "buy_ratio":   data["buy_ratio"],
                        "mom_dir":     mom_dir,
                        "mom_dir_sym": mom_sym,
                    }

        except Exception as exc:
            s.error_message = f"Error updater: {str(exc)[:50]}"

        if updates:
            s.update_prices(updates)
            prices = {sym: d["price"] for sym, d in updates.items()}

            # ── Módulo [3] Paper Trading — actualizar SL/TP ──────────────────
            if paper_trader is not None:
                try:
                    closed_now = paper_trader.update_all(prices, live_data=updates, exchange=exchange)
                    # Disparar stats engine cuando se cierra un trade
                    if closed_now and shared_stats is not None:
                        try:
                            shared_stats._trigger.set()
                        except Exception:
                            pass
                except Exception:
                    pass   # nunca crashear el price updater

        elapsed = time.time() - loop_start
        stop_event.wait(timeout=max(0.0, PRICE_UPDATE_INTERVAL - elapsed))


# ─────────────────────────────────────────────────────────────────
# ── LIVE MODE: Thread 2 — Re-scan top 20 (cada 60s) ─────────────
# ─────────────────────────────────────────────────────────────────

def top20_rescan_thread(
    exchange,
    s: LiveRankingState,
    stop_event: threading.Event,
    shared_pd: "object | None" = None,
    paper_trader: "PaperTrader | None" = None,
) -> None:
    """
    LIVE MODE: Thread 2 — Re-escanea los top TOP_N_LIVE símbolos cada 60s.
    Actualiza Score, Señal, E%, M%, A%, V%, MomDir, vol_decaying.
    Re-ordena el top 20 por score tras el rescan.

    Costo: 20 × 8 calls × 60 ciclos/hora = 9,600 requests/hora.
    """
    # FIX L1: espera corta al inicio para que price_updater_thread arranque primero
    # y los precios en s.ranking ya estén frescos antes del primer scan.
    # El ranking inicial del scan estático ya tiene datos válidos, así que no
    # es necesario esperar 60s completos antes del primer análisis de señales.
    stop_event.wait(timeout=5)

    while not stop_event.is_set():
        loop_start = time.time()
        if _diag: _diag.heartbeat("top20_rescan")

        with s.lock:
            scan_list = [
                (r["symbol"], r.get("vol_24h", 1_000_000.0), r.get("var_24h", 0.0))
                for r in s.ranking[:TOP_N_LIVE]
            ]

        new_data: list[dict] = []

        # Señales LONG que incrementan el streak (alineadas con _determine_direction)
        _LONG_STREAK_KW = (
            "HIGH PROB PUMP", "MOMENTUM BUILD", "PARABOLIC INICIO",
            "SHORT SQUEEZE", "JENKINS_DIRECT", "ACCUMULATION",
            "LATE ENTRY", "PARABÓLICA INMINENTE",
        )

        # FIX L3: snapshot de precios live ANTES de lanzar el scan.
        # price_updater_thread actualiza s.ranking["price"] cada 5s — hasta 12x
        # más fresco que el precio que retorna analyze_symbol (del OHLCV del scan).
        with s.lock:
            _live_prices  = {r["symbol"]: r["price"] for r in s.ranking}
            _scan_symbols = [r["symbol"] for r in s.ranking[:TOP_N_LIVE]]

        # FIX L5/F: pre-calentar cache de df_1d en paralelo ANTES del scan.
        # En cold start (primera vez que se ve un símbolo), _fetch_df_1d hace
        # una llamada HTTP de ~500ms por símbolo. Si se hacen en serie dentro
        # del as_completed loop, añaden hasta 10s de latencia serial.
        # Al pre-fetcharlos en paralelo aquí, el loop principal solo hace hits
        # de cache (retorno inmediato del dict _DF1D_CACHE).
        _now = time.time()
        _cold_syms = [
            sym for sym in _scan_symbols
            if sym not in _DF1D_CACHE
            or (_now - _DF1D_CACHE[sym][0]) >= _DF1D_TTL
        ]
        if _cold_syms:
            try:
                with ThreadPoolExecutor(max_workers=6) as _pre_ex:
                    _pre_futures = [
                        _pre_ex.submit(_fetch_df_1d, exchange, sym)
                        for sym in _cold_syms
                    ]
                    for _f in _pre_futures:
                        try:
                            _f.result()
                        except Exception:
                            pass
            except Exception:
                pass

        try:
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                future_map = {
                    ex.submit(analyze_symbol, exchange, sym, vol, v24): sym
                    for sym, vol, v24 in scan_list
                }
                for future in as_completed(future_map):
                    try:
                        row = future.result()
                        if row is None:
                            continue
                        new_data.append(row)

                        # FIX E0: streak por símbolo — sin esto evaluate_entry
                        # siempre ve streak=0 y rechaza todos los longs.
                        sym = row.get("symbol", "")
                        sig = row.get("signal", "")
                        if any(kw in sig for kw in _LONG_STREAK_KW):
                            s._streak[sym] = s._streak.get(sym, 0) + 1
                        else:
                            s._streak[sym] = 0
                        row["streak"] = s._streak[sym]

                        # FIX L3: sustituir precio del scan por precio live
                        live_p = _live_prices.get(sym, 0.0)
                        if live_p > 0:
                            row["price"] = live_p

                        # FIX A: procesar señal inmediatamente sin esperar
                        # a que terminen los otros 19 símbolos del batch.
                        jens  = {"score": row.get("jens_score", 0.0)}
                        df_1d = _fetch_df_1d(exchange, sym)

                        if paper_trader is not None:
                            _sig   = row.get("signal", "NORMAL")
                            _score = row.get("jens_score", 0.0)
                            _mom   = row.get("mom_dir", "?")
                            _stk   = row.get("streak", 0)
                            _v24   = row.get("var_24h", 0.0)
                            try:
                                _result = paper_trader.process_signal(row, jens, df=df_1d)
                                if _result and not _result.get("opened"):
                                    _reason = _result.get('reason', '?')
                                    # Suprimir spam de NORMAL (siempre rechazada)
                                    if "no operable" not in _reason:
                                        print(f"[PAPER][RECHAZADO] {sym:20s} | {_reason}")
                                elif _result and _result.get("opened"):
                                    _t = _result.get("trade")
                                    _e = _result.get("eval", {})
                                    _dir   = _t.direction   if _t else _e.get("direction", "?")
                                    _entry = _t.entry_price if _t else _e.get("entry", 0.0)
                                    _sl    = _t.sl          if _t else _e.get("sl", 0.0)
                                    _tp1   = _t.tp1         if _t else _e.get("tp1", 0.0)
                                    print(f"[PAPER][ABIERTO]   {sym:20s} | {_dir} entry={_entry:.4f} sl={_sl:.4f} tp1={_tp1:.4f}")
                            except Exception as _e:
                                print(f"[PAPER][ERROR]     {sym:20s} | {_e}")

                    except Exception as exc:
                        msg = str(exc).lower()
                        if "429" in msg or "rate limit" in msg:
                            s.error_message = "⚠ Rate limit (top20) — esperando 10s"
                            stop_event.wait(timeout=RATE_LIMIT_BACKOFF)
                            s.error_message = ""
        except Exception as exc:
            s.error_message = f"Error top20: {str(exc)[:50]}"

        if new_data:
            s.update_top20(new_data)

            # Actualizar régimen de mercado (RegimeDetector — cada ciclo ~60s)
            # Usa el ranking actual como ranking_snap (fallback por reglas si HMM no disponible)
            try:
                from trading.regime_detector import detect_regime as _detect_regime
                with s.lock:
                    _ranking_snap = [
                        {
                            "mom_dir": r.get("mom_dir", "NEUTRAL"),
                            "atr_pct": (r.get("atr_last", 0) / r["price"] if r.get("price") else None),
                        }
                        for r in s.ranking[:TOP_N_LIVE]
                        if r.get("price")
                    ]
                _detect_regime(ranking_snap=_ranking_snap)
            except Exception:
                pass

            # Notificar al P&D Detector con los tokens del ranking actual
            if shared_pd is not None:
                try:
                    with s.lock:
                        symbols = [r["symbol"] for r in s.ranking[:TOP_N_LIVE]]
                        _lc_rows = [
                            {
                                "symbol":          r["symbol"],
                                "pre_pump_score":  r.get("pre_pump_score", 0.0),
                                "pre_pump_label":  r.get("pre_pump_label", "NORMAL"),
                                "phase_name":      r.get("signal", "UNKNOWN"),
                                "var_1h":          r.get("var_1h", 0.0),
                                "oi_change_pct":   r.get("oi_change_pct", 0.0),
                                "funding_rate":    r.get("funding_rate", 0.0),
                            }
                            for r in s.ranking[:TOP_N_LIVE]
                        ]
                    shared_pd.update_watchlist(symbols)
                    if hasattr(shared_pd, "update_pre_pump_bulk"):
                        shared_pd.update_pre_pump_bulk(_lc_rows)
                except Exception:
                    pass

            # FIX S1: evaluar reversiones SHORT en el ciclo de 60s.
            # full_rescan_thread solo corre cada 300s — los tokens que ya están
            # en el ranking y muestran señales de agotamiento (EXHAUSTED, var24h>5%,
            # MomDir bajista) se pierden durante 5 minutos sin este check.
            if paper_trader is not None:
                try:
                    _route_reversal_shorts(s, paper_trader, exchange)
                except Exception:
                    pass

        elapsed = time.time() - loop_start
        stop_event.wait(timeout=max(0.0, TOP20_RESCAN_INTERVAL - elapsed))


# ─────────────────────────────────────────────────────────────────
# ── LIVE MODE: Thread 3 — Re-scan completo (cada 20 minutos) ─────
# ─────────────────────────────────────────────────────────────────

def _run_full_scan_silent(
    exchange,
    s: LiveRankingState,
    stop_event: threading.Event,
) -> "list[dict] | None":
    """
    LIVE MODE: Ejecuta un scan completo del mercado sin ningún print.
    Actualiza s.rescan_progress (0–100) durante la ejecución.
    Retorna la lista de resultados ordenada por score, o None si falla.
    """
    try:
        s.rescan_progress = 5
        active_syms = get_active_symbols()

        s.rescan_progress = 10
        # FIX REVERSAL SCAN: get_usdt_symbols ahora retorna (long_list, reversal_list)
        sym_vol_list, _reversal_list = get_usdt_symbols(
            exchange,
            min_vol_usdt=MIN_VOLUME_USDT,
            top_n=TOP_N_SYMBOLS,
            active_symbols=active_syms,
        )
        if not sym_vol_list:
            return None

        total   = len(sym_vol_list)
        done    = 0
        results: list[dict] = []

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            future_map = {
                ex.submit(analyze_symbol, exchange, sym, vol, v24): sym
                for sym, vol, v24 in sym_vol_list
            }
            for future in as_completed(future_map):
                if stop_event.is_set():
                    return None     # cancelar si se solicitó parada
                try:
                    result = future.result()
                    if result is not None:
                        results.append(result)
                except Exception as exc:
                    msg = str(exc).lower()
                    if "429" in msg or "rate limit" in msg:
                        stop_event.wait(timeout=RATE_LIMIT_BACKOFF)
                done += 1
                s.rescan_progress = 10 + int(done / total * 85)

        results.sort(key=lambda x: x["score"], reverse=True)
        s.rescan_progress = 100
        return results

    except Exception as exc:
        s.error_message = f"Error full rescan: {str(exc)[:50]}"
        return None


def full_rescan_thread(
    exchange,
    s: LiveRankingState,
    stop_event: threading.Event,
    shared_pd: "object | None" = None,
    paper_trader: "PaperTrader | None" = None,
) -> None:
    """
    LIVE MODE: Thread 3 — Re-scan completo del mercado cada FULL_RESCAN_INTERVAL.
    Reemplaza el ranking entero (re-ranking total).

    Costo: ~146 símbols × 8 calls × 3 ciclos/hora = 3,504 requests/hora.
    """
    stop_event.wait(timeout=FULL_RESCAN_INTERVAL)

    while not stop_event.is_set():
        if _diag: _diag.heartbeat("full_rescan")
        s.is_rescanning   = True
        s.rescan_progress = 0
        s.error_message   = ""

        new_ranking = _run_full_scan_silent(exchange, s, stop_event)

        if new_ranking:
            s.update_full_ranking(new_ranking)
            # Notificar al P&D Detector con el nuevo ranking completo
            if shared_pd is not None:
                try:
                    symbols = [r["symbol"] for r in new_ranking[:TOP_N_LIVE]]
                    shared_pd.update_watchlist(symbols)
                    if hasattr(shared_pd, "update_pre_pump_bulk"):
                        _lc_rows_full = [
                            {
                                "symbol":         r["symbol"],
                                "pre_pump_score": r.get("pre_pump_score", 0.0),
                                "pre_pump_label": r.get("pre_pump_label", "NORMAL"),
                                "phase_name":     r.get("signal", "UNKNOWN"),
                                "var_1h":         r.get("var_1h", 0.0),
                                "oi_change_pct":  r.get("oi_change_pct", 0.0),
                                "funding_rate":   r.get("funding_rate", 0.0),
                            }
                            for r in new_ranking[:TOP_N_LIVE]
                        ]
                        shared_pd.update_pre_pump_bulk(_lc_rows_full)
                except Exception:
                    pass

        # Actualizar extremos siempre — independiente de si el scan principal tuvo éxito
        if SHOW_EXTREME_MOVES:
            try:
                _active = get_active_symbols()
                new_extremes = _collect_extremes_for_live(exchange, _active)
                fetch_mom_dir_for_extremes(exchange, new_extremes)
                with s.lock:
                    s.extreme_moves  = new_extremes
                    s.reversal_extra = [
                        r for r in new_extremes
                        if r.get("mom_dir") not in ("ACELERANDO", "SUBIENDO", "?")
                    ]
                # Enrutar reversiones SHORT FUERA del lock (evita bloquear el display)
                if paper_trader is not None:
                    try:
                        _route_reversal_shorts(s, paper_trader, exchange)
                    except Exception:
                        pass
            except Exception:
                pass  # mantener los anteriores si falla

        s.is_rescanning   = False
        s.rescan_progress = 0
        stop_event.wait(timeout=FULL_RESCAN_INTERVAL)


# ─────────────────────────────────────────────────────────────────
# ── LIVE MODE: Thread 4 — Ticker Watcher (cada 60s) ──────────────
# ─────────────────────────────────────────────────────────────────

# MEJORA 2: filtros de tokens para el watcher (igual que _collect_extremes_for_live)
_WATCH_STABLE = {
    "USDC", "BUSD", "TUSD", "FDUSD", "DAI",  "USDP",  "PAX",
    "USD1", "EUR",  "USDD", "FRAX",  "LUSD", "GUSD",  "USDJ",
    "USDE", "PYUSD", "USDCE", "EURC", "AEUR", "CEUR",
}
_WATCH_LEV    = {"UP", "DOWN", "BULL", "BEAR", "2L", "2S", "3L", "3S"}
_WATCH_EXCL   = {
    "USDCUSDT", "BUSDUSDT", "TUSDUSDT", "FDUSDUSDT",
    "USDTUSDT", "BTCDOMUSDT", "DEFIUSDT", "ALTUSDT",
    "USD1USDT", "EURUSDT",
}


def ticker_watcher_thread(
    exchange,
    s: LiveRankingState,
    stop_event: threading.Event,
    paper_trader=None,
) -> None:
    """
    MEJORA 2: Thread 4 — Ticker Watcher.
    Llama a fetch_tickers() UNA VEZ cada 60s y detecta tokens FUERA del
    ranking que están moviéndose significativamente (delta ≥ TICKER_WATCH_DELTA_MIN).

    El delta se calcula comparando el precio actual con el del ciclo anterior
    (~60s antes), lo que equivale aproximadamente a un cambio por minuto.

    Almacena hasta TICKER_WATCH_MAX_SHOW alertas en s.ticker_alerts.
    Costo: 1 request / 60s = 60 requests/hora. ✅ (prácticamente gratis)
    """
    _price_cache: dict[str, float] = {}   # {symbol: precio del ciclo anterior}

    stop_event.wait(timeout=15)   # stagger: evita colisión con Jenkins en t=0
    while not stop_event.is_set():
        loop_start = time.time()

        try:
            tickers = exchange.fetch_tickers(params={"type": "spot"})

            with s.lock:
                ranked_syms = {r["symbol"] for r in s.ranking}

            new_alerts: list[dict] = []

            for sym, ticker in tickers.items():
                if not sym.endswith("/USDT"):
                    continue
                if sym in ranked_syms:
                    _price_cache[sym] = float(ticker.get("last") or ticker.get("close") or 0)
                    continue   # ya en el ranking visible — no duplicar alerta

                base = sym.split("/")[0]
                if (base + "USDT") in _WATCH_EXCL or base in _WATCH_STABLE:
                    continue
                if any(t in base for t in _WATCH_LEV):
                    continue

                price = float(ticker.get("last") or ticker.get("close") or 0)
                if price <= 0:
                    continue

                var_24h = float(ticker.get("percentage") or 0)

                # Calcular delta vs ciclo anterior (~60s)
                prev = _price_cache.get(sym)
                delta_60s = ((price - prev) / prev * 100.0) if (prev and prev > 0) else 0.0
                _price_cache[sym] = price

                if abs(delta_60s) < TICKER_WATCH_DELTA_MIN:
                    continue

                new_alerts.append({
                    "symbol":  sym,
                    "price":   price,
                    "delta":   delta_60s,
                    "var_24h": var_24h,
                })

                # FIX D: emitir señal LONG para pumps fuertes fuera del ranking
                if paper_trader is not None and delta_60s >= TICKER_WATCH_DELTA_PUMP:
                    try:
                        sym_futures = sym.replace("/USDT", "/USDT:USDT")
                        vol_24h = float(ticker.get("quoteVolume") or 0)
                        row = analyze_symbol(exchange, sym_futures, sym_futures)
                        if row is not None:
                            if price > 0:   # P1-C: usar `price` local (era _live_prices — NameError)
                                row["price"] = price
                            jens = {"score": row.get("jens_score", 0.0)}
                            df_1d = _fetch_df_1d(exchange, sym_futures)
                            paper_trader.process_signal(row, jens, df=df_1d)
                    except Exception:
                        pass

            # Ordenar por |delta| descendente, conservar top N
            new_alerts.sort(key=lambda x: abs(x["delta"]), reverse=True)

            with s.lock:
                s.ticker_alerts = new_alerts[:TICKER_WATCH_MAX_SHOW]

        except Exception:
            pass   # no crítico — mantener alertas previas

        elapsed = time.time() - loop_start
        stop_event.wait(timeout=max(0.0, TICKER_WATCH_INTERVAL - elapsed))


def build_ticker_alerts_panel(s: LiveRankingState) -> "Panel | None":
    """
    MEJORA 2: Panel compacto con las alertas del Ticker Watcher.
    Muestra tokens fuera del ranking que se están moviendo en este momento.
    Retorna None si no hay alertas activas.
    """
    with s.lock:
        alerts = list(s.ticker_alerts)

    if not alerts:
        return None

    parts: list[str] = []
    for a in alerts:
        sym     = a["symbol"].split("/")[0]
        delta   = a["delta"]
        v24     = a["var_24h"]
        if abs(delta) >= TICKER_WATCH_DELTA_PUMP:
            color  = "bold bright_green" if delta > 0 else "bold bright_red"
            icon   = "⚡"
        else:
            color  = "green" if delta > 0 else "red"
            icon   = "▲" if delta > 0 else "▼"
        parts.append(
            f"[{color}]{icon}{sym} {delta:+.1f}% [dim](24h:{v24:+.1f}%)[/dim][/{color}]"
        )

    body = "  👁  " + "   ".join(parts)
    return Panel(
        body,
        title="[bold magenta]👁 TICKER WATCHER — Fuera del ranking (Δ60s)[/]",
        border_style="magenta",
        height=3,
    )


# ─────────────────────────────────────────────────────────────────
# ── KEYBOARD NAV: Thread de escucha de teclado ───────────────────
# ─────────────────────────────────────────────────────────────────

def keyboard_listener_thread(
    s            : LiveRankingState,
    stop_event   : threading.Event,
    paper_trader : "PaperTrader | None" = None,
    reset_event  : "threading.Event | None" = None,
) -> None:
    """
    KEYBOARD NAV: Escucha teclas 1-9, ←/→ para cambiar vista, Q para salir, R para reset.
    Compatible con Windows (msvcrt) y Linux/Mac (termios).
    Se ejecuta como thread daemon — no bloquea si falla.
    """
    try:
        if sys.platform == "win32":
            import msvcrt
            while not stop_event.is_set():
                if msvcrt.kbhit():
                    ch = msvcrt.getwch()
                    if ch in ("0", "1", "2", "3", "4", "5", "6", "7", "8", "9"):
                        s.current_view = int(ch)
                    elif ch in ("q", "Q"):
                        stop_event.set()
                    elif ch in ("r", "R"):
                        if reset_event is not None:
                            reset_event.set()
                        stop_event.set()
                    elif ch in ("x", "X"):         # cierre manual de posiciones
                        if paper_trader is not None and paper_trader.open:
                            paper_trader.close_all_at_market()
                    elif ch in ("\x00", "\xe0"):   # prefijo tecla especial
                        ch2 = msvcrt.getwch()
                        if ch2 == "K":             # flecha izquierda
                            s.current_view = max(1, s.current_view - 1)
                        elif ch2 == "M":           # flecha derecha
                            s.current_view = min(9, s.current_view + 1)
                stop_event.wait(timeout=0.05)
        else:
            import termios
            import tty
            import select
            fd  = sys.stdin.fileno()
            old = termios.tcgetattr(fd)
            try:
                tty.setraw(fd)
                while not stop_event.is_set():
                    rlist, _, _ = select.select([sys.stdin], [], [], 0.05)
                    if not rlist:
                        continue
                    ch = sys.stdin.read(1)
                    if ch in ("0", "1", "2", "3", "4", "5", "6", "7", "8", "9"):
                        s.current_view = int(ch)
                    elif ch in ("q", "Q"):
                        stop_event.set()
                    elif ch in ("r", "R"):
                        if reset_event is not None:
                            reset_event.set()
                        stop_event.set()
                    elif ch in ("x", "X"):         # cierre manual de posiciones
                        if paper_trader is not None and paper_trader.open:
                            paper_trader.close_all_at_market()
                    elif ch == "\x1b":
                        ch2 = sys.stdin.read(1) if select.select([sys.stdin], [], [], 0.05)[0] else ""
                        if ch2 == "[":
                            ch3 = sys.stdin.read(1) if select.select([sys.stdin], [], [], 0.05)[0] else ""
                            if ch3 == "D":         # flecha izquierda
                                s.current_view = max(1, s.current_view - 1)
                            elif ch3 == "C":       # flecha derecha
                                s.current_view = min(9, s.current_view + 1)
            finally:
                termios.tcsetattr(fd, termios.TCSADRAIN, old)
    except Exception:
        pass   # teclado no disponible — continuar sin navegación


# ─────────────────────────────────────────────────────────────────
# ── LIVE MODE: Thread Jenkins independiente ───────────────────────
# ─────────────────────────────────────────────────────────────────

def jenkins_scanner_thread(
    state           : LiveRankingState,
    exchange,
    stop_event      : threading.Event,
    paper_trader    : "PaperTrader | None" = None,
) -> None:
    """
    Thread independiente que corre el Jenkins scan cada JENKINS_SCAN_INTERVAL.
    Igual que el Jenkins standalone — datos siempre frescos (máx 60s).
    No depende del full rescan del scanner principal.

    FIX JENKINS FREEZE (doble capa de protección):
      Capa 1 — jenkins_parabolic.py: pool.shutdown(wait=False, cancel_futures=True)
               evita que el ThreadPoolExecutor interno bloquee al salir del `with`.
      Capa 2 — aquí: _run_jenkins corre en un daemon thread con join(timeout=28).
               Si la capa 1 falla por cualquier razón, T6 nunca se bloquea más
               de 28 segundos. El daemon thread queda huérfano pero no impide
               que el bot continue ni que el proceso termine limpiamente.

    FIX C: si paper_trader está disponible, los resultados con fuerza_v >= 2.5
    se envían a process_signal directamente desde este thread (ciclo 30s)
    en lugar de esperar al top20_rescan_thread (ciclo 60s).
    """
    try:
        from analysis.jenkins_parabolic import run_jenkins_scan as _run_jenkins
    except ImportError:
        return   # Jenkins no disponible — salir silenciosamente

    stop_event.wait(timeout=30)   # stagger: evita colisión con T1/T4 en t=0
    while not stop_event.is_set():
        t_start = time.time()
        try:
            # Capa 2: daemon thread con timeout duro — T6 nunca bloquea > 28s
            _result_holder: list = [None]

            def _run_safe() -> None:
                try:
                    _result_holder[0] = _run_jenkins(
                        exchange, top_n=30, scan_n=80, workers=4
                    )
                except Exception:
                    pass

            _t = threading.Thread(target=_run_safe, daemon=True, name="jenkins-inner")
            _t.start()
            _t.join(timeout=28)   # espera máx 28s — luego T6 sigue sin bloquearse

            results = _result_holder[0]
            if results:
                with state.lock:
                    state.jenkins_results   = results
                    state.last_jenkins_scan = time.time()

                # FIX C: enrutar directamente a paper_trader resultados con
                # fuerza parabólica suficiente para is_jenkins_direct bypass.
                # Esto da resolución de 30s vs 60s del top20_rescan_thread.
                if paper_trader is not None:
                    for jk in results:
                        try:
                            fuerza = float(getattr(jk, "fuerza_v",
                                           jk.get("fuerza_v", 0.0)
                                           if isinstance(jk, dict) else 0.0))
                            score  = float(getattr(jk, "score",
                                           jk.get("score", 0.0)
                                           if isinstance(jk, dict) else 0.0))
                            if fuerza < JENKINS_DIRECT_ENTRY_FUERZA:
                                continue
                            if score < JENKINS_DIRECT_ENTRY_SCORE:
                                continue
                            sym = (jk.get("symbol") if isinstance(jk, dict)
                                   else getattr(jk, "symbol", ""))
                            if not sym:
                                continue
                            price = (jk.get("price") if isinstance(jk, dict)
                                     else getattr(jk, "price", 0.0))
                            # S1-7: var_1h para Pipeline B gate (era campo ausente)
                            _jk_var_1h = (jk.get("var_1h") if isinstance(jk, dict)
                                          else getattr(jk, "var_1h", None))
                            if _jk_var_1h is None:
                                # Fallback: usar var_24h / 24 como estimacion conservadora
                                _jk_var_24h = (jk.get("var_24h") if isinstance(jk, dict)
                                               else getattr(jk, "var_24h", 0.0)) or 0.0
                                _jk_var_1h = abs(_jk_var_24h) / 24.0
                            scanner_row = {
                                "symbol":       sym,
                                "price":        float(price or 0),
                                "signal":       "JENKINS_DIRECT",
                                "fuerza_v":     fuerza,
                                "score":        score,
                                "streak":       MIN_STREAK,
                                "jens_score":   score,
                                "var_1h":       float(_jk_var_1h),
                                "var_24h":      (jk.get("var_24h") if isinstance(jk, dict)
                                                 else getattr(jk, "var_24h", 0.0)) or 0.0,
                                "vol_24h":      (jk.get("vol_24h") if isinstance(jk, dict)
                                                 else getattr(jk, "vol_24h", 0.0)) or 0.0,
                                "buy_ratio":    (jk.get("buy_ratio") if isinstance(jk, dict)
                                                 else getattr(jk, "buy_ratio", 0.5)) or 0.5,
                                "mom_dir":      (jk.get("mom_dir") if isinstance(jk, dict)
                                                 else getattr(jk, "mom_dir", None)) or (
                                                 "ACELERANDO" if getattr(jk, "direccion", "LONG") == "LONG"
                                                 else "COLAPSANDO"),
                                "atr_last":     (jk.get("atr_last") if isinstance(jk, dict)
                                                 else getattr(jk, "atr_last", 0.0)) or 0.0,
                                "vol_decaying": False,
                                "funding_rate": 0.0,
                            }
                            jens_d = {"score": score}
                            # Obtener df_1d para que MacroFilter pueda evaluar (check #15)
                            # _fetch_df_1d tiene cache de 30min — no satura el API
                            sym_f = (sym if "/USDT:USDT" in sym
                                     else sym.replace("/USDT", "/USDT:USDT"))
                            df_1d_jk = _fetch_df_1d(exchange, sym_f)
                            paper_trader.process_signal(scanner_row, jens_d, df=df_1d_jk)
                        except Exception:
                            pass
        except Exception:
            pass   # fallo silencioso — nunca crashear el live mode

        elapsed = time.time() - t_start
        if _diag:
            _diag.heartbeat("jenkins")
        wait = max(5, JENKINS_SCAN_INTERVAL - elapsed)
        stop_event.wait(timeout=wait)


# ─────────────────────────────────────────────────────────────────
# ── LIVE MODE: Resumen de sesión ─────────────────────────────────
# ─────────────────────────────────────────────────────────────────

def _print_session_summary(
    paper_trader: "PaperTrader | None",
    state: "LiveRankingState",
    console: "Console",
) -> None:
    """Muestra resumen al salir (Q o Ctrl+C). Siempre visible."""
    from datetime import datetime, timezone
    SEP = "─" * 50

    console.print(f"\n  [bold]{'═'*50}[/]")
    console.print(f"  [bold]RESUMEN DE SESIÓN[/]")
    console.print(f"  [dim]{SEP}[/]")

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    console.print(f"  Cerrado: [dim]{ts}[/]")

    if paper_trader is not None:
        try:
            status = paper_trader.risk.get_status()
            perf   = paper_trader.get_performance()
            capital = status["capital"]
            pnl     = status["pnl_usdt"]
            trades  = perf["total_trades"]
            open_p  = len(paper_trader.open)

            pnl_color = "green" if pnl >= 0 else "red"
            console.print(f"  [dim]{SEP}[/]")
            console.print(f"  [bold]PAPER TRADING:[/]")
            console.print(f"    Capital final  : [bold]${capital:,.2f}[/]")
            console.print(f"    PnL sesión     : [{pnl_color}]${pnl:+.2f}[/]")
            console.print(f"    Trades cerrados: {trades}")
            if open_p > 0:
                console.print(
                    f"    [yellow]⚠️  Posiciones abiertas: {open_p}"
                    f" (se guardarán para la próxima sesión)[/]"
                )
        except Exception:
            pass

    try:
        with state.lock:
            top5 = [
                r["symbol"].replace("/USDT:USDT", "").replace("/USDT", "").replace("USDT", "")
                for r in state.ranking[:5]
            ]
        if top5:
            console.print(f"  [dim]{SEP}[/]")
            console.print(f"  Top 5 al cerrar: [cyan]{', '.join(top5)}[/]")
    except Exception:
        pass

    console.print(f"  [bold]{'═'*50}[/]\n")


# ─────────────────────────────────────────────────────────────────
# ── LIVE MODE: Función principal de display ──────────────────────
# ─────────────────────────────────────────────────────────────────

def run_live_display(
    exchange,
    initial_ranking  : "list[dict]",
    reversal_extra   : "list[dict] | None" = None,   # FIX REVERSAL: tokens var24h>12%
    paper_trader     : "PaperTrader | None" = None,  # ENHANCED: modulo de riesgo
    shared_pd        : "object | None"     = None,   # UNIFIED: SharedPDState del Bot 2
    jenkins_results  : "list | None"       = None,   # JENKINS v5.4: resultados del scan inicial
    shared_stats     : "object | None"     = None,   # STATS: SharedStatsState
    shared_ai        : "object | None"     = None,   # AI: SharedAIState
    ai_symbols_ref   : "list | None"       = None,   # AI: lista mutable de símbolos activos
    basket_manager   : "object | None"     = None,   # PTC NEW: BasketManager del Pool A
) -> "str | None":
    """
    LIVE MODE: Punto de entrada del modo en vivo.

    1. Inicializa el estado compartido con el ranking del scan inicial.
    2. Almacena reversal_extra (tokens var24h>12%) para el panel de reversiones.
    3. Lanza los 3 threads de actualización como daemons.
    4. Mantiene la tabla Rich en pantalla (1 FPS) hasta Ctrl+C / Q / R.
    5. Al recibir Q o Ctrl+C: retorna None (salida normal).
       Al recibir R: retorna "reset" (el caller relanza el bot inmediatamente).

    Consumo total estimado: ~41,904 requests/hora
    Límite Binance Spot API: 72,000 requests/hora  ✅
    """
    console    = Console()
    stop_event = threading.Event()

    reset_event = threading.Event()   # R → reset inmediato sin salir del proceso

    # ── Inicializar estado ────────────────────────────────────────
    state.update_full_ranking(initial_ranking)

    # FIX REVERSAL: almacenar tokens con var24h > 12% para el panel de reversiones
    # Estos son los mejores candidatos (ej: REZ +52%) que no estan en s.ranking
    state.reversal_extra = list(reversal_extra) if reversal_extra else []

    # JENKINS v5.4: pre-cargar resultados del scan inicial → panel visible desde el primer segundo
    if jenkins_results:
        state.jenkins_results = list(jenkins_results)

    now = time.time()
    state.last_price_update = now
    state.last_top20_rescan  = now
    state.last_full_rescan   = now

    # Sincronización inicial: notificar al P&D Detector con el ranking de arranque
    if shared_pd is not None:
        try:
            symbols_init = [r["symbol"] for r in initial_ranking[:TOP_N_LIVE]]
            shared_pd.update_watchlist(symbols_init)
            if hasattr(shared_pd, "update_pre_pump_bulk"):
                _lc_rows_init = [
                    {
                        "symbol":         r["symbol"],
                        "pre_pump_score": r.get("pre_pump_score", 0.0),
                        "pre_pump_label": r.get("pre_pump_label", "NORMAL"),
                        "phase_name":     r.get("signal", "UNKNOWN"),
                        "var_1h":         r.get("var_1h", 0.0),
                        "oi_change_pct":  r.get("oi_change_pct", 0.0),
                        "funding_rate":   r.get("funding_rate", 0.0),
                    }
                    for r in initial_ranking[:TOP_N_LIVE]
                ]
                shared_pd.update_pre_pump_bulk(_lc_rows_init)
        except Exception:
            pass

    # Sincronización inicial: pasar símbolos al AI inference thread
    if ai_symbols_ref is not None:
        try:
            _syms = [r["symbol"] for r in initial_ranking[:20]]
            ai_symbols_ref[:] = _syms
        except Exception:
            pass

    # EXTREME MOVES: colectar una vez al inicio + rellenar MomDir (FIX 1)
    if SHOW_EXTREME_MOVES:
        try:
            _active = get_active_symbols()
            state.extreme_moves = _collect_extremes_for_live(exchange, _active)
            fetch_mom_dir_for_extremes(exchange, state.extreme_moves)  # FIX BUG 3
        except Exception:
            state.extreme_moves = []

    # ── Lanzar los 4 threads como daemons ────────────────────────
    threads = [
        threading.Thread(
            target=price_updater_thread,
            args=(exchange, state, stop_event, paper_trader, shared_stats),
            name="live-price",
            daemon=True,
        ),
        threading.Thread(
            target=top20_rescan_thread,
            args=(exchange, state, stop_event, shared_pd, paper_trader),
            name="live-top20",
            daemon=True,
        ),
        threading.Thread(
            target=full_rescan_thread,
            args=(exchange, state, stop_event, shared_pd, paper_trader),
            name="live-full",
            daemon=True,
        ),
    ]
    # MEJORA 2: Thread 4 — Ticker Watcher (1 req/min, detecta tokens fuera ranking)
    if TICKER_WATCH_ENABLED:
        threads.append(threading.Thread(
            target=ticker_watcher_thread,
            args=(exchange, state, stop_event, paper_trader),
            name="live-ticker",
            daemon=True,
        ))
    # KEYBOARD NAV: Thread 5 — Escucha de teclado para cambio de vista, Q salir, R reset
    threads.append(threading.Thread(
        target=keyboard_listener_thread,
        args=(state, stop_event, paper_trader, reset_event),
        name="live-keyboard",
        daemon=True,
    ))
    # JENKINS v5.5: Thread 6 — Escaneo independiente cada JENKINS_SCAN_INTERVAL (60s)
    threads.append(threading.Thread(
        target=jenkins_scanner_thread,
        args=(state, exchange, stop_event, paper_trader),
        name="jenkins-scanner",
        daemon=True,
    ))
    # SECTOR DETECTOR: Thread 7 — Detección de activaciones sectoriales (shadow mode, 10min)
    threads.append(threading.Thread(
        target=sector_detector_thread,
        args=(state, stop_event),
        name="sector-detector",
        daemon=True,
    ))
    # BINANCE CALIBRATOR: Thread 8 — Recalibración desde Binance cada 6 horas
    def _recalibration_thread() -> None:
        """Recalibra desde Binance cada 6 horas mientras el bot corre."""
        stop_event.wait(timeout=6 * 3600)   # esperar 6 horas antes de primera ejecución
        while not stop_event.is_set():
            try:
                from trading.binance_calibrator import calibrar_desde_binance
                calibrar_desde_binance(exchange=exchange, dias=7, top_n=100, forzar=True)
            except Exception as _e:
                pass   # fallo silencioso — nunca crashear por recalibración
            stop_event.wait(timeout=6 * 3600)

    threads.append(threading.Thread(
        target=_recalibration_thread,
        name="binance-recalibrator",
        daemon=True,
    ))

    # Thread 9 — HMM shadow mode (solo observa, no bloquea trades)
    def _hmm_thread() -> None:
        """
        Detecta régimen de mercado cada 1h usando el HMM entrenado.
        SHADOW MODE: solo log, no bloquea ningún trade.
        Una vez validado manualmente (~1 semana de datos), se puede conectar a los gates.
        """
        import pickle as _pickle
        import logging as _log_hmm
        _hmm_log = _log_hmm.getLogger("hmm-regime")
        pkl_path  = "data/regime_detector.pkl"
        _hmm_model_data = None

        while not stop_event.is_set():
            try:
                if _hmm_model_data is None and os.path.exists(pkl_path):
                    with open(pkl_path, "rb") as _fhmm:
                        _hmm_model_data = _pickle.load(_fhmm)
                    _hmm_log.info("[HMM] Modelo cargado — iniciando detección de régimen (shadow)")

                if _hmm_model_data is not None:
                    # Descargar últimas 30 velas 1h de BTCUSDT para el régimen global
                    try:
                        import requests as _req_hmm
                        import numpy as _np_hmm
                        _r_hmm = _req_hmm.get(
                            "https://fapi.binance.com/fapi/v1/klines",
                            params={"symbol": "BTCUSDT", "interval": "1h", "limit": 30},
                            timeout=10,
                        )
                        if _r_hmm.ok:
                            _k1h = _r_hmm.json()
                            _closes = [float(k[4]) for k in _k1h]
                            _vols   = [float(k[5]) for k in _k1h]
                            _rets   = [((_closes[j] - _closes[j-1]) / _closes[j-1]) if _closes[j-1] > 0 else 0
                                       for j in range(1, len(_closes))]
                            _vol_m  = sum(_vols[:20]) / 20 if len(_vols) >= 20 else sum(_vols) / len(_vols)
                            _feat   = _np_hmm.array([[
                                _rets[-1] if _rets else 0,
                                _vols[-1] / (_vol_m or 1),
                                1.0, 0.0, 0.0,
                            ]], dtype=float)
                            _means = _hmm_model_data.get("means", _np_hmm.zeros(5))
                            _stds  = _hmm_model_data.get("stds",  _np_hmm.ones(5))
                            _stds[_stds < 1e-9] = 1.0
                            _feat_norm = (_feat - _means) / _stds
                            _model = _hmm_model_data["model"]
                            _state = _model.predict(_feat_norm)[0]
                            _state_names = {0: "BULL_TRENDING", 1: "LATERAL", 2: "BEAR"}
                            _hmm_log.info(
                                "[HMM] Régimen detectado: %s (estado=%d) — SHADOW",
                                _state_names.get(_state, "?"), _state,
                            )
                    except Exception:
                        pass

            except Exception as _he:
                _hmm_log.debug("[HMM] Error en ciclo: %s", _he)

            stop_event.wait(timeout=3600)   # cada 1 hora

    threads.append(threading.Thread(
        target=_hmm_thread,
        name="hmm-regime",
        daemon=True,
    ))

    for t in threads:
        t.start()

    console.print(
        "[dim]💡 Tip: Maximiza la terminal (F11 o Windows+↑) "
        "para ver todas las columnas[/dim]"
    )
    console.print(
        "\n[bold cyan]▶ Modo LIVE activado[/]  "
        "[dim]— Teclas 1-8 o ←/→ para cambiar vista  "
        "— [bold yellow]Q[/][dim] salir   "
        "— [bold bright_cyan]R[/][dim] salir limpio (nuevo código)   "
        "Ctrl+C salida forzada[/]\n"
    )

    # ── Display loop con Rich Live ────────────────────────────────
    try:
        with Live(
            console=console,
            refresh_per_second=1,   # 1 FPS — suficiente para datos financieros
            screen=True,            # full-screen: limpia terminal anterior
        ) as live:
            while not stop_event.is_set():

                view     = state.current_view
                layout   = Layout()
                sections = []

                # ── Vista 0: DIAGNÓSTICO EN TIEMPO REAL ──────────────────
                if view == 0:
                    sections.append(Layout(build_diag_panel(state), name="diag"))

                # ── Vista 1: TRADING — igual que antes, SIN Jenkins ────────
                elif view == 1:
                    sections.append(Layout(build_live_table(state), name="table"))

                    rev_panel = build_reversal_panel(state)
                    if rev_panel is not None:
                        sections.append(Layout(rev_panel, name="reversal", size=6))

                    ext_panel = (
                        build_extreme_moves_text(state.extreme_moves)
                        if SHOW_EXTREME_MOVES else None
                    )
                    if ext_panel is not None:
                        sections.append(Layout(ext_panel, name="extremes", size=3))

                    watch_panel = (
                        build_ticker_alerts_panel(state)
                        if TICKER_WATCH_ENABLED else None
                    )
                    if watch_panel is not None:
                        sections.append(Layout(watch_panel, name="watcher", size=3))

                # ── Vista 2: P&D DETECTOR ─────────────────────────────────
                elif view == 2:
                    _pd_panel = None
                    if shared_pd is not None:
                        try:
                            _mu = sys.modules.get("__main__")
                            if _mu and hasattr(_mu, "build_pd_panel"):
                                _pd_panel = _mu.build_pd_panel(shared_pd)
                        except Exception as _pd_err:
                            import logging as _lg
                            _lg.getLogger("live_mode").error(
                                "build_pd_panel error: %s", _pd_err, exc_info=True
                            )
                    if _pd_panel is not None:
                        sections.append(Layout(_pd_panel, name="pd_detector"))
                    else:
                        sections.append(Layout(
                            Panel(
                                "[dim]  P&D Detector no disponible o sin datos aún.\n"
                                "  Asegúrate de correr el bot desde main_unified.py[/dim]",
                                title="[bold magenta]🚨 PUMP & DUMP DETECTOR[/]",
                                border_style="magenta",
                            ),
                            name="pd_placeholder",
                        ))

                # ── Vista 3: PAPER TRADING ────────────────────────────────
                elif view == 3:
                    paper_panel = (
                        build_paper_trading_panel(paper_trader)
                        if paper_trader is not None else None
                    )
                    if paper_panel is not None:
                        sections.append(Layout(paper_panel, name="paper"))
                    else:
                        sections.append(Layout(
                            Panel(
                                "[dim]  Paper Trading no disponible.[/dim]",
                                title="[bold cyan]PAPER TRADING[/]",
                                border_style="cyan",
                            ),
                            name="paper_placeholder",
                        ))

                # ── Vista 4: JENKINS — Fuerza Parabólica ─────────────────
                elif view == 4:
                    jenkins_panel = build_jenkins_panel(state)
                    if jenkins_panel is not None:
                        sections.append(Layout(jenkins_panel, name="jenkins"))
                    else:
                        sections.append(Layout(
                            Panel(
                                "[dim]Jenkins scan en progreso...\n"
                                "Los datos aparecerán después del primer scan.[/dim]",
                                title="[bold bright_green]🏛️ JENKINS — Fuerza Parabólica V25[/]",
                                border_style="bright_green",
                            ),
                            name="jenkins_placeholder",
                        ))
                    ext_panel = (
                        build_extreme_moves_text(state.extreme_moves)
                        if SHOW_EXTREME_MOVES else None
                    )
                    if ext_panel is not None:
                        sections.append(Layout(ext_panel, name="extremes", size=3))

                # ── Vista 5: ESTADÍSTICA ──────────────────────────────────
                elif view == 5:
                    _stats_panel = build_stats_panel(shared_stats)
                    sections.append(Layout(_stats_panel, name="stats"))

                # ── Vista 6: IA ───────────────────────────────────────────
                elif view == 6:
                    _ai_panel = build_ai_panel(shared_ai)
                    sections.append(Layout(_ai_panel, name="ai"))

                # ── Vista 7: PTC — Portfolio Trailing Capture ─────────────
                elif view == 7:
                    _ptc_panel = build_ptc_panel(basket_manager)
                    sections.append(Layout(_ptc_panel, name="ptc"))

                # ── Vista 8: LIFECYCLE — Ciclo completo de pump ───────────
                elif view == 8:
                    _lc_panel = None
                    if shared_pd is not None:
                        try:
                            _mu = sys.modules.get("__main__")
                            if _mu and hasattr(_mu, "build_lifecycle_panel"):
                                _lc_panel = _mu.build_lifecycle_panel(shared_pd)
                        except Exception as _lc_err:
                            import logging as _lg
                            _lg.getLogger("live_mode").error(
                                "build_lifecycle_panel error: %s", _lc_err, exc_info=True
                            )
                    if _lc_panel is not None:
                        sections.append(Layout(_lc_panel, name="lifecycle"))
                    else:
                        from rich.panel import Panel as _Panel
                        sections.append(Layout(
                            _Panel("[dim]Bot 2 no conectado o lifecycle_panel no disponible[/]",
                                   title="[8] LIFECYCLE", border_style="dim"),
                            name="lifecycle",
                        ))

                # Actualizar símbolos para AI inference en cada render
                if ai_symbols_ref is not None:
                    try:
                        _cur_syms = [r["symbol"] for r in state.ranking[:20]]
                        if _cur_syms and _cur_syms != ai_symbols_ref[:len(_cur_syms)]:
                            ai_symbols_ref[:] = _cur_syms
                    except Exception:
                        pass

                # Status bar siempre visible con los 6 indicadores de vista
                sections.append(Layout(
                    build_status_bar_with_view(state), name="status", size=3
                ))
                layout.split_column(*sections)
                live.update(layout)
                time.sleep(1)

    except KeyboardInterrupt:
        pass    # salida limpia

    finally:
        stop_event.set()
        for t in threads:
            t.join(timeout=6)   # esperar max 6s a que terminen el ciclo actual
        if paper_trader is not None and paper_trader.open:
            n = len(paper_trader.open)
            console.print(f"[yellow]  {n} posicion(es) preservadas — se recargarán en el próximo inicio.[/]")
        _print_session_summary(paper_trader, state, console)

    if reset_event.is_set():
        console.print(
            "\n[bold bright_cyan]🔄 Saliendo para recargar código — "
            "corre: python main_unified.py[/]\n"
        )
        return "reset"

    console.print(
        "\n[yellow]⏹  Modo LIVE detenido limpiamente.[/] "
        "[dim]Volviendo al menú post-scan...[/]\n"
    )
    return None


# ─────────────────────────────────────────────────────────────────
# ── STATS PANEL ──────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────


def build_stats_panel(shared_stats: "object | None") -> "Panel":
    """Panel [5] ESTADÍSTICA — muestra health score, métricas globales y recomendaciones."""
    from rich.panel import Panel

    if shared_stats is None:
        return Panel(
            "[dim]  Stats Engine no disponible.\n"
            "  Asegúrate de correr desde main_unified.py[/dim]",
            title="[bold yellow]📊 ESTADÍSTICA[/]",
            border_style="yellow",
        )

    try:
        result = shared_stats.read()
    except Exception:
        result = {}

    if not result or not result.get("ok"):
        n  = result.get("n_trades", 0)
        er = result.get("error", "")
        if er:
            body = f"[red]Error: {er}[/]"
        elif n == 0:
            body = (
                "[dim]  Sin datos de trades todavía.\n"
                "  El módulo cargará automáticamente cuando haya trades cerrados.\n"
                "  Fuentes: paper_trades.csv + backtest_full_*.csv[/dim]"
            )
        else:
            body = f"[dim]  Calculando estadísticas ({n} trades)...[/dim]"
        return Panel(body, title="[bold yellow]📊 ESTADÍSTICA[/]", border_style="yellow")

    gs    = result.get("global", {})
    recs  = result.get("recs", [])
    hs    = result.get("health", 0)
    n     = gs.get("n_trades", 0)
    elapsed = result.get("elapsed_s", 0)

    # Health score color
    if hs >= 70:
        hs_color = "bright_green"
    elif hs >= 45:
        hs_color = "yellow"
    else:
        hs_color = "bright_red"

    lines = []

    # ── Header: health score + trade count ──
    lines.append(
        f"[{hs_color}]● Health Score: {hs}/100[/]  "
        f"[dim]|[/]  [white]{n} trades[/]  "
        f"[dim]({gs.get('source_paper', 0)} paper + {gs.get('source_backtest', 0)} backtest)[/]  "
        f"[dim]calc:{elapsed:.1f}s[/]"
    )
    lines.append("[dim]" + "─" * 70 + "[/]")

    # ── Métricas globales (2 columnas) ──
    def _fmt(v, fmt=".2f", suf=""):
        return f"{v:{fmt}}{suf}" if v is not None else "--"

    exp  = gs.get("expectancy_pct")
    wr   = gs.get("win_rate")
    pf   = gs.get("profit_factor")
    aw   = gs.get("avg_win_pct")
    al   = gs.get("avg_loss_pct")
    qs   = gs.get("quality_avg")
    mae  = gs.get("mae_avg_pct")
    mfe  = gs.get("mfe_avg_pct")
    slip = gs.get("slippage_avg")
    hold = gs.get("hold_avg_hours")
    dd   = gs.get("max_drawdown")
    mcl  = gs.get("max_consec_loss", 0)

    exp_color = "bright_green" if (exp or 0) > 0 else "bright_red"
    pf_color  = "bright_green" if (pf or 0) >= 1.3 else ("yellow" if (pf or 0) >= 1.0 else "bright_red")

    lines.append(
        f"[cyan]Expectancy:[/] [{exp_color}]{_fmt(exp, '+.2f', '%')}[/]   "
        f"[cyan]Win Rate:[/] [white]{_fmt(wr, '.0%')}[/]   "
        f"[cyan]PF:[/] [{pf_color}]{_fmt(pf, '.2f')}[/]   "
        f"[cyan]Avg W/L:[/] [green]{_fmt(aw, '+.2f', '%')}[/]/[red]{_fmt(al, '+.2f', '%')}[/]"
    )
    lines.append(
        f"[cyan]Quality:[/] [white]{_fmt(qs, '.3f')}[/]   "
        f"[cyan]MAE avg:[/] [white]{_fmt(mae, '.2f', '%')}[/]   "
        f"[cyan]MFE avg:[/] [white]{_fmt(mfe, '.2f', '%')}[/]   "
        f"[cyan]Slippage:[/] [white]{_fmt(slip, '+.3f', '%')}[/]   "
        f"[cyan]Hold:[/] [white]{_fmt(hold, '.1f', 'h')}[/]   "
        f"[cyan]DD:[/] [white]{_fmt(dd, '.1f', '$')}[/]   "
        f"[cyan]MaxConsecLoss:[/] [white]{mcl}[/]"
    )

    # ── QUÉ MUEVE EL PNL ─────────────────────────────────────────────────────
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
            lines.append("  [dim]Dirección:[/]  " + "   |   ".join(parts))

        # Exit reason breakdown (ordenado por suma de PnL)
        by_exit = drivers.get("by_exit_reason", {})
        if by_exit:
            sorted_exits = sorted(by_exit.items(), key=lambda x: -x[1]["sum_pnl"])
            exit_parts = []
            for er, s in sorted_exits[:5]:
                color = "green" if s["avg_pnl"] >= 0 else "red"
                exit_parts.append(
                    f"[white]{er}[/]:[{color}]{s['avg_pnl']:+.2f}%[/](n={s['n']})"
                )
            lines.append("  [dim]Salidas:[/]   " + "  ".join(exit_parts))

        # Leverage breakdown (ordenado por suma de PnL)
        by_lev = drivers.get("by_leverage", {})
        if by_lev:
            sorted_levs = sorted(by_lev.items(), key=lambda x: -x[1]["sum_pnl"])
            lev_parts = []
            for lv, s in sorted_levs[:6]:
                color = "green" if s["avg_pnl"] >= 0 else "red"
                lev_parts.append(
                    f"[cyan]{lv}x[/]:[{color}]{s['avg_pnl']:+.2f}%[/](n={s['n']})"
                )
            lines.append("  [dim]Leverage:[/]  " + "  ".join(lev_parts))
            w_lev = drivers.get("avg_leverage_winners")
            l_lev = drivers.get("avg_leverage_losers")
            if w_lev is not None and l_lev is not None:
                lines.append(
                    f"  [dim]LEV ganadores avg:[/] [green]{w_lev:.1f}x[/]   "
                    f"[dim]LEV perdedores avg:[/] [red]{l_lev:.1f}x[/]"
                )

        # Mejores/peores horas UTC
        best_h  = drivers.get("best_hours",  [])
        worst_h = drivers.get("worst_hours", [])
        if best_h:
            bh_str = "  ".join(
                f"{h['hour']:02d}h([green]{h['avg_pnl']:+.2f}%[/])" for h in best_h
            )
            wh_str = "  ".join(
                f"{h['hour']:02d}h([red]{h['avg_pnl']:+.2f}%[/])" for h in worst_h
            )
            lines.append(
                f"  [dim]Mejores horas UTC:[/] {bh_str}"
                + (f"   [dim]Peores:[/] {wh_str}" if wh_str else "")
            )

    # ── Perfil del trade ganador ──────────────────────────────────────────────
    ws = result.get("winner_stats", {})
    if ws and ws.get("n_winners", 0) > 0:
        lines.append("[dim]" + "─" * 70 + "[/]")
        lines.append("[bold bright_green]🏆 PERFIL DEL TRADE GANADOR[/]")

        wr_pct   = ws.get("win_rate_pct", 0)
        n_w      = ws.get("n_winners", 0)
        n_tot    = ws.get("n_total", 0)
        avg_pnl  = ws.get("avg_pnl_pct", 0)
        pnl_p25  = ws.get("pnl_p25", 0)
        pnl_max  = ws.get("pnl_max", 0)
        hold_h   = ws.get("avg_hold_hours", 0)
        jens     = ws.get("avg_jens_score", 0)
        qs_w     = ws.get("avg_quality_score", 0)
        exit_r   = ws.get("best_exit_reason", "—")
        signal   = ws.get("best_signal_type", "—")
        hour_r   = ws.get("best_hour_range", "—")
        vol_r    = ws.get("best_vol_regime", "—")

        pnl_col = "bold bright_green" if avg_pnl >= 3 else ("green" if avg_pnl >= 1 else "yellow")
        qs_col  = "bold green" if qs_w >= 0.65 else ("yellow" if qs_w >= 0.45 else "red")
        wr_col  = "bright_green" if wr_pct >= 55 else ("yellow" if wr_pct >= 45 else "red")

        lines.append(
            f"  [cyan]Ganadores:[/] [{wr_col}]{n_w} de {n_tot} ({wr_pct:.0f}%)[/]   "
            f"[cyan]PnL promedio:[/] [{pnl_col}]+{avg_pnl:.2f}%[/]   "
            f"[cyan]Rango:[/] [dim]+{pnl_p25:.1f}% → +{pnl_max:.1f}%[/]"
        )
        lines.append(
            f"  [cyan]Hold promedio:[/] [white]{hold_h:.1f}h[/]   "
            f"[cyan]Jens Score:[/] [white]{jens:.0f}[/]   "
            f"[cyan]Quality Score:[/] [{qs_col}]{qs_w:.3f}[/]   "
            f"[cyan]Mejor salida:[/] [white]{exit_r}[/]"
        )
        lines.append(
            f"  [cyan]Mejor señal:[/] [bright_white]{signal}[/]   "
            f"[cyan]Mejor hora:[/] [white]{hour_r}[/]   "
            f"[cyan]Mejor régimen:[/] [white]{vol_r}[/]"
        )

    # ── Configuración de sesión ───────────────────────────────────────────────
    try:
        from scanner.session_config import load_session_config
        _scfg = load_session_config()
        if _scfg:
            _cap   = _scfg.get("capital", 0)
            _mt    = _scfg.get("max_trades", 0)
            _st    = _scfg.get("started_at", "")[:16].replace("T", " ")
            lines.append("[dim]" + "─" * 70 + "[/]")
            lines.append(
                f"[dim]Sesión: Capital ${_cap:,.0f}  |  Max {_mt} trades  "
                f"|  Iniciada: {_st} UTC[/]"
            )
    except Exception:
        pass

    # ── Hold time por tipo de salida ─────────────────────────────────────────
    hold_stats = result.get("hold_stats", {})
    if hold_stats:
        def _fh(v):
            if v is None or (isinstance(v, float) and v != v):  # nan check
                return "[dim]─[/]"
            return f"{v:.1f}h"

        lines.append("[dim]" + "─" * 70 + "[/]")
        lines.append("[bold cyan]HOLD TIME PROMEDIO[/]")
        lines.append(
            f"  [cyan]Todas las posiciones:[/] [white]{_fh(hold_stats.get('avg_hold_hours_all'))}[/]   "
            f"[cyan]Ganadoras:[/] [white]{_fh(hold_stats.get('avg_hold_hours_win'))}[/]"
        )
        lines.append(
            f"  [cyan]Cualquier TP:[/] [green]{_fh(hold_stats.get('avg_hold_hours_tp'))}[/]   "
            f"[cyan]Solo TP1:[/] [green]{_fh(hold_stats.get('avg_hold_hours_tp1'))}[/]   "
            f"[cyan]SL:[/] [red]{_fh(hold_stats.get('avg_hold_hours_sl'))}[/]"
        )

    # ── Recomendaciones ──
    if recs:
        lines.append("[dim]" + "─" * 70 + "[/]")
        lines.append("[dim]Recomendaciones:[/]")
        _PRIO_COLOR = {"CRITICAL": "bold bright_red", "HIGH": "bold yellow",
                       "MEDIUM": "cyan", "INFO": "dim"}
        for r in recs[:8]:
            pc = _PRIO_COLOR.get(r["priority"], "white")
            lines.append(
                f"  [{pc}][{r['priority'][:4]}][/]  "
                f"[white]{r['rule']}[/]  "
                f"{r['message'][:65]}"
            )
            lines.append(f"         [dim]→ {r['action']}[/]")

    return Panel(
        "\n".join(lines),
        title="[bold yellow]📊 ESTADÍSTICA — Motor de Decisiones[/]",
        border_style="yellow",
        expand=True,
    )


# ─────────────────────────────────────────────────────────────────
# ── AI PANEL ─────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────


def build_ai_panel(shared_ai: "object | None") -> "Panel":
    """Panel [6] IA — muestra scores de inferencia del CandlePatternAI por símbolo."""
    from rich.panel import Panel

    if shared_ai is None:
        return Panel(
            "[dim]  AI Inference no disponible.\n"
            "  Asegúrate de correr desde main_unified.py[/dim]",
            title="[bold bright_cyan]🤖 IA — CandlePatternAI[/]",
            border_style="bright_cyan",
        )

    try:
        scores  = shared_ai.get_scores()
        log     = shared_ai.get_log()
        status  = shared_ai.get_status()
        last_run = shared_ai.get_last_run()
    except Exception:
        scores, log, status, last_run = {}, [], "Error", 0.0

    lines = []

    # Header
    age_str = ""
    if last_run > 0:
        age = int(time.time() - last_run)
        age_str = f"  [dim]última inferencia: {age}s ago[/]"
    lines.append(f"[white]{status}[/]{age_str}")
    # Línea de info dinámica según estado real del modelo
    if "✅" in status:
        _model_line = "[dim]Modelo activo: 1d | 1h/15m entrenados (prec<43% — inactivos)[/]"
    elif "🔴" in status or "Error" in status:
        _model_line = "[dim][red]Modelo no cargado — inferencia deshabilitada[/][/dim]"
    else:
        _model_line = "[dim]Modelo: iniciando...[/]"
    lines.append(_model_line)
    lines.append("[dim]" + "─" * 70 + "[/]")

    if not scores:
        lines.append("[dim]  Sin inferencias todavía. El thread corre cada 60s.[/dim]")
    else:
        lines.append(
            f"[dim]{'Símbolo':<16}  {'Dir':<6}  {'Señal':<14}  {'Razón':<30}[/]"
        )
        lines.append("[dim]" + "─" * 70 + "[/]")
        for sym, sc in sorted(scores.items(), key=lambda x: x[0]):
            direction = sc.get("direction", "?")
            signal    = sc.get("signal",    "?")
            reason    = sc.get("reason",    "")
            conf      = sc.get("confidence", 0.0)

            if signal == "MACRO_BLOCK":
                dir_color = "bright_red"
                icon      = "🚫"
            else:
                dir_color = "bright_green"
                icon      = "✅"

            sym_short = sym.split("/")[0] if "/" in sym else sym
            conf_str  = f" ({conf:.0%})" if conf > 0 else ""
            reason_short = str(reason)[:30] if reason else ""

            lines.append(
                f"  [{dir_color}]{icon} {sym_short:<12}[/]  "
                f"[white]{direction:<6}[/]  "
                f"[white]{signal:<14}[/]{conf_str}  "
                f"[dim]{reason_short}[/]"
            )

    # Log reciente
    if log:
        lines.append("[dim]" + "─" * 70 + "[/]")
        lines.append("[dim]Log reciente:[/]")
        for entry in log[-6:]:
            lines.append(f"  [dim]{entry}[/]")

    # Info de mejora futura
    lines.append("[dim]" + "─" * 70 + "[/]")
    lines.append(
        "[dim]Para activar 1h/15m: reentrenar con horizon=6/12 + features RSI/MACD/OI[/]"
    )

    return Panel(
        "\n".join(lines),
        title="[bold bright_cyan]🤖 IA — CandlePatternAI (MacroFilter 1d)[/]",
        border_style="bright_cyan",
        expand=True,
    )


# ─────────────────────────────────────────────────────────────────
# ── PAPER TRADING PANEL ──────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────

def build_paper_trading_panel(pt: "PaperTrader") -> "Panel | None":
    """
    Panel del paper trading con estilo visual del bot.
    Muestra capital, posiciones abiertas, rechazadas y estadisticas.
    """
    try:
        import trading.risk_engine as _re_module
        status = pt.risk.get_status()
        perf   = pt.get_performance()
        opens  = list(pt.open.values())
        rejected_today = pt.get_rejected_today()

        lines = []

        # Header
        pnl_color = "bright_green" if status["pnl_usdt"] >= 0 else "bright_red"
        cb_color  = "bright_red"   if status["trading_paused"] else "bright_green"
        cb_status = (f"CB: {status['pause_reason'][:30]}"
                     if status["trading_paused"] else "CB: OK")

        LIVE_MIN_JENS = 35
        n_live_ready  = sum(1 for t in opens if getattr(t, "jens_score", 0) >= LIVE_MIN_JENS)
        n_paper_only  = len(opens) - n_live_ready
        trades_detail = (f"  ({n_live_ready} live-ready, {n_paper_only} paper-only)"
                         if opens else "")
        lines.append(
            f"[white]Capital:[/] [bold]${status['capital']:,.2f}[/]  "
            f"[{pnl_color}]PnL: {status['pnl_usdt']:+.2f} "
            f"({status['pnl_pct']:+.1f}%)[/]  "
            f"[{cb_color}]{cb_status}[/]  "
            f"[dim]Trades: {len(opens)}/{_re_module.MAX_OPEN_TRADES}{trades_detail}[/]"
        )

        # Posiciones abiertas — todas visibles (Fix 1: sin límite artificial)
        if opens:
            lines.append("[dim]" + "-" * 60 + "[/]")
            for t in opens:
                upnl      = t.unrealized_pnl()
                total_pnl = t.pnl_usdt + upnl
                upct      = total_pnl / t.position_size * 100 if t.position_size else 0
                color     = "bright_green" if total_pnl >= 0 else "bright_red"
                tp_st     = ("TP2" if t.tp2_hit else "TP1" if t.tp1_hit else "OPEN")
                sym       = t.symbol.split("/")[0]
                ep        = t.entry_price
                d         = t.direction
                lev_val   = getattr(t, "leverage", 1)
                lev_color = (
                    "bright_red"  if lev_val >= 7 else
                    "yellow"      if lev_val >= 4 else
                    "cyan"
                )
                # Fix 3: % precio (no apalancado) separado del % margen (apalancado)
                pct_price = (t.current_price - ep) / ep * 100 if ep > 0 else 0.0
                if d == "SHORT":
                    pct_price = -pct_price

                # Fix 4: alerta SL próximo (gap < 0.5% del precio actual)
                sl_val   = getattr(t, "sl", 0.0)
                sl_gap   = abs(t.current_price - sl_val) / t.current_price * 100 if t.current_price > 0 else 100
                sl_alert = (f"  [bold red][!SL {sl_gap:.2f}%][/bold red]"
                            if sl_gap < 0.5 else "")

                # Fix 4: marker [PAPER] si Jens < umbral live
                paper_tag = (f"  [dim yellow][PAPER][/dim yellow]"
                             if getattr(t, "jens_score", 0) < LIVE_MIN_JENS else "")

                lines.append(
                    f"[bold]{sym: <8}[/] [{color}]{d: <5}[/]"
                    f" ${ep:.6f} -> ${t.current_price:.6f}"
                    f"  {pct_price:+.2f}% precio"
                    f"  [{color}][{upct:+.1f}% ×{lev_val}x] (${total_pnl:+.2f})[/]"
                    f"  RR:{t.rr_ratio:.1f}x"
                    f"  [{lev_color}]LEV:{lev_val}x[/]"
                    f"  J:{t.jens_score:.0f}"
                    f"  {tp_st}"
                    f"  [dim]{t.hold_hours():.1f}h[/]"
                    f"{sl_alert}{paper_tag}"
                )
                # Línea de detalle — niveles del trade
                sl  = getattr(t, "sl",            0.0)
                tp1 = getattr(t, "tp1",           0.0)
                tp2 = getattr(t, "tp2",           0.0)
                tp3 = getattr(t, "tp3",           0.0)
                pos = getattr(t, "position_size", 0.0)
                atr = getattr(t, "atr_entry",     0.0)

                sl_type  = "ATR" if atr > 0 else "fijo"
                sl_pct   = abs(ep - sl) / ep * 100 if ep > 0 else 0
                lev_d    = getattr(t, "leverage", 1)
                notional = pos * lev_d

                def _pct(target, entry, direction):
                    if entry <= 0 or target <= 0:
                        return "?"
                    p = (target - entry) / entry * 100
                    return f"{-p if direction == 'SHORT' else p:+.1f}%"

                lines.append(
                    f"  [dim]Margen:[/] [white]${pos:.2f}[/]"
                    f"  [dim][cyan]LEV {lev_d}x → ${notional:.2f} notional[/][/]"
                    f"  [dim]SL:[/] [red]${sl:.6f}[/][dim]({sl_type} -{sl_pct:.1f}%)[/]  "
                    f"[dim]TP1:[/][yellow]${tp1:.6f}[/][dim]{_pct(tp1,ep,d)}[/]  "
                    f"[dim]TP2:[/][green]${tp2:.6f}[/][dim]{_pct(tp2,ep,d)}[/]  "
                    f"[dim]TP3:[/][bright_green]${tp3:.6f}[/][dim]{_pct(tp3,ep,d)}[/]"
                )
            lines.append(
                "[dim]─── Presiona [/dim][bold yellow][X][/bold yellow][dim] para cerrar todas las posiciones ───[/dim]"
            )

        # Rechazadas hoy (ultimas 3)
        if rejected_today:
            lines.append("[dim]" + "-" * 60 + "[/]")
            for r in rejected_today[-3:]:
                sym = r["symbol"].split("/")[0]
                lines.append(
                    f"  [dim]{sym: <8} -> {r['reason'][:45]}[/]"
                )

        # Stats
        if perf["total_trades"] > 0:
            lines.append("[dim]" + "-" * 60 + "[/]")
            ready_color = "bright_green" if perf["ready_phase2"] else "yellow"
            lines.append(
                f"[dim]STATS ({perf['total_trades']} trades)"
                f"  WR:{perf['win_rate']:.1f}%"
                f"  PF:{perf['profit_factor']:.2f}"
                f"  DD:-{status['drawdown_pct']:.1f}%"
                f"  J+:{perf['jens_winners']:.0f}"
                f"  J-:{perf['jens_losers']:.0f}[/]"
                f"  [{ready_color}]"
                f"{'LISTO FASE 2' if perf['ready_phase2'] else 'Acumulando datos'}"
                f"[/]"
            )

        if not lines:
            lines.append("[dim]Paper Trading activo — esperando señales...[/]")

        return Panel(
            "\n".join(lines),
            title="[bold cyan]PAPER TRADING — Modulo de Riesgo Activo[/]",
            border_style="cyan",
            expand=True,
        )
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────
# ── PTC PANEL ────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────


def build_ptc_panel(basket_manager: "object | None") -> "Panel":
    """
    Panel [7] PTC — Portfolio Trailing Capture.
    Muestra el estado del basket (Pool A) y los dos pools de capital.
    """
    from rich.panel import Panel

    if basket_manager is None:
        return Panel(
            "[dim]  BasketManager no disponible.\n"
            "  Asegúrate de correr desde main.py con PTC activado.[/dim]",
            title="[bold bright_yellow]⚡ PTC — Portfolio Trailing Capture[/]",
            border_style="bright_yellow",
        )

    try:
        st   = basket_manager.get_status()
        pct  = basket_manager.pool_capital_tracker

        state_val = st.get("state", "?")
        n_pos     = st.get("n_posiciones", 0)
        pnl_est   = st.get("pnl_neto_est", 0.0)
        peak      = st.get("peak_pnl",   0.0)
        floor_pnl = st.get("floor_pnl",  0.0)
        target    = st.get("target",     0.0)
        trailing  = st.get("trailing_on", False)
        cb_paused = st.get("cb_pausado",  False)
        ultimo    = st.get("ultimo_ciclo", {})

        # Colores por estado
        _STATE_COLOR = {
            "libre":    "dim",
            "activo":   "bright_green",
            "cerrando": "yellow",
            "cooldown": "bright_yellow",
        }
        sc = _STATE_COLOR.get(state_val, "white")

        lines = []

        # ── Pool A — estado del basket ──────────────────────────────
        lines.append(
            f"[{sc}]●  BASKET: {state_val.upper():<10}[/]  "
            f"[white]Posiciones: {n_pos}[/]  "
            f"[{'bright_green' if pnl_est >= 0 else 'bright_red'}]"
            f"PnL est: {pnl_est:+.3f} USDT[/]"
        )

        if state_val == "activo":
            trail_txt = "[bright_green]ON ✓[/]" if trailing else "[dim]esperando[/]"
            lines.append(
                f"   [dim]Peak:[/] [white]{peak:+.3f}[/]  "
                f"[dim]Floor:[/] [white]{floor_pnl:+.3f}[/]  "
                f"[dim]Target:[/] [white]{target:.3f}[/]  "
                f"[dim]Trailing:[/] {trail_txt}"
            )

        if cb_paused:
            lines.append("[bold bright_red]  ⚠ CIRCUIT BREAKER ACTIVO — Pool A pausado[/]")

        lines.append("[dim]" + "─" * 68 + "[/]")

        # ── Capital por pool ────────────────────────────────────────
        try:
            a_total = pct.pool_a_total
            a_disp  = pct.pool_a_disponible
            a_loss  = pct.pool_a_daily_loss
            b_total = pct.pool_b_total
            b_disp  = pct.pool_b_disponible
            b_loss  = pct.pool_b_daily_loss

            a_loss_pct = (a_loss / a_total * 100) if a_total > 0 else 0
            b_loss_pct = (b_loss / b_total * 100) if b_total > 0 else 0

            lines.append(
                f"[cyan]Pool A[/]  Total:[white]{a_total:>8.2f}[/]  "
                f"Disp:[white]{a_disp:>8.2f}[/]  "
                f"DailyLoss:[{'bright_red' if a_loss_pct > 2 else 'dim'}]"
                f"{a_loss_pct:>5.1f}%[/]"
            )
            lines.append(
                f"[cyan]Pool B[/]  Total:[white]{b_total:>8.2f}[/]  "
                f"Disp:[white]{b_disp:>8.2f}[/]  "
                f"DailyLoss:[{'bright_red' if b_loss_pct > 3 else 'dim'}]"
                f"{b_loss_pct:>5.1f}%[/]"
            )
        except Exception:
            lines.append("[dim]  Capital no disponible[/]")

        # ── Último ciclo cerrado ────────────────────────────────────
        if ultimo:
            lines.append("[dim]" + "─" * 68 + "[/]")
            u_pnl     = ultimo.get("pnl_neto", 0.0)
            u_reason  = ultimo.get("exit_reason", "?")
            u_dur     = ultimo.get("duracion",  0.0)
            u_npos    = ultimo.get("n_pos",     0)
            u_fees    = ultimo.get("fees_total", 0.0)
            u_color   = "bright_green" if u_pnl >= 0 else "bright_red"
            lines.append(
                f"[dim]Último ciclo:[/]  "
                f"[{u_color}]{u_pnl:+.3f} USDT[/]  "
                f"[dim]{u_reason}  {u_dur:.0f}s  {u_npos} pos  "
                f"fees:{u_fees:.3f}[/]"
            )

        return Panel(
            "\n".join(lines),
            title="[bold bright_yellow]⚡ PTC — Portfolio Trailing Capture[/]",
            border_style="bright_yellow",
            expand=True,
        )
    except Exception as _ptc_exc:
        import traceback as _tb
        _err_txt = _tb.format_exc(limit=4)
        return Panel(
            f"[bright_red]  Error al leer estado del BasketManager:[/]\n"
            f"[dim]{_err_txt[:600]}[/]",
            title="[bold bright_yellow]⚡ PTC — Portfolio Trailing Capture[/]",
            border_style="bright_red",
        )


