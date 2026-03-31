"""
lifecycle_panel.py – Sprint 5
Ciclo completo ANTES → DURANTE → DESPUÉS → ONDAS en un panel Rich.

Renderiza un Panel de 3 columnas:
  Col 1 — ANTES     : PrePumpPredictor scores (pre_pump_label, score, señales)
  Col 2 — DURANTE   : PhaseDetector + MarketPhase actual
  Col 3 — DESPUÉS   : PostPumpAnalyzer (Wyckoff, Fibonacci, VPVR) + WaveDetector

No hace IO propio: consume SharedPDState.get_lifecycle_data() y los atributos
primitivos ya existentes en AnalysisResult para construir el panel.

Uso
---
from crypto_pd_detector.monitoring.lifecycle_panel import build_lifecycle_panel
panel = build_lifecycle_panel(shared_pd)   # Rich Panel listo para Layout
"""

from __future__ import annotations

from typing import Any, Optional, List

from rich import box
from rich.columns import Columns
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


# ---------------------------------------------------------------------------
# Colores y etiquetas por fase
# ---------------------------------------------------------------------------

_PHASE_STYLE: dict[str, str] = {
    "UNKNOWN":           "dim",
    "ACCUMULATION":      "bold cyan",
    "IGNITION":          "bold yellow",
    "PUMP":              "bold green",
    "DISTRIBUTION":      "bold orange3",
    "DUMP":              "bold red",
    "GENUINE_BREAKOUT":  "bold bright_green",
}

_PHASE_EMOJI: dict[str, str] = {
    "UNKNOWN":           "⚪",
    "ACCUMULATION":      "🔵",
    "IGNITION":          "🟡",
    "PUMP":              "🟢",
    "DISTRIBUTION":      "🟠",
    "DUMP":              "🔴",
    "GENUINE_BREAKOUT":  "💚",
}

_PREPUMP_STYLE = {
    "PRE-PUMP": "bold magenta",
    "WATCH":    "bold yellow",
    "NORMAL":   "dim",
}

_WYCKOFF_STYLE = {
    "UTAD":         "bold red",
    "SOW":          "bold orange3",
    "LPSY":         "bold yellow",
    "DISTRIBUTION": "bold magenta",
    "NONE":         "dim",
    "UNKNOWN":      "dim",
}

_WAVE_STYLE = {
    "ABC_CORRECTION":    "bold cyan",
    "WAVE_5_EXTENSION":  "bold green",
    "CHOPPY":            "dim yellow",
    "INCOMPLETE":        "dim",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fmt_pct(val: float, decimals: int = 1, sign: bool = True) -> str:
    fmt = f"+{val:.{decimals}f}%" if (sign and val >= 0) else f"{val:.{decimals}f}%"
    return fmt


def _bar(fraction: float, width: int = 10, char: str = "█") -> str:
    filled = max(0, min(width, round(fraction * width)))
    return char * filled + "░" * (width - filled)


# ---------------------------------------------------------------------------
# Column builders
# ---------------------------------------------------------------------------

def _build_antes_table(lifecycle_rows: List[dict]) -> Table:
    """
    Column 1 — ANTES DEL PUMP
    Uses pre_pump_label, pre_pump_score, cvd_signal, ask_signal from lifecycle data.
    """
    t = Table(
        box=box.SIMPLE,
        show_header=True,
        header_style="bold magenta",
        padding=(0, 1),
        expand=True,
    )
    t.add_column("Símbolo",   style="bold white",  width=12)
    t.add_column("Score",     justify="right",      width=6)
    t.add_column("Label",     width=12)
    t.add_column("CVD",       justify="center",     width=4)
    t.add_column("AskDrain",  justify="center",     width=8)

    if not lifecycle_rows:
        t.add_row("[dim]Sin datos[/]", "", "", "", "")
        return t

    for row in lifecycle_rows[:15]:
        sym         = row.get("symbol", "?")
        score       = float(row.get("pre_pump_score", 0.0))
        label       = row.get("pre_pump_label", "NORMAL")
        cvd_active  = bool(row.get("cvd_divergence", False))
        ask_active  = bool(row.get("ask_drain_active", False))

        style = _PREPUMP_STYLE.get(label, "dim")
        score_bar = _bar(score / 100.0, width=6)

        t.add_row(
            f"[{style}]{sym}[/]",
            f"[{style}]{score:.0f}[/]",
            f"[{style}]{label}[/]",
            "[green]✓[/]" if cvd_active  else "[dim]–[/]",
            "[red]↓[/]"   if ask_active  else "[dim]–[/]",
        )

    return t


def _build_durante_table(lifecycle_rows: List[dict]) -> Table:
    """
    Column 2 — DURANTE EL PUMP
    Uses phase_name, var_1h, signal, oi_change_pct, funding_rate from lifecycle data.
    """
    t = Table(
        box=box.SIMPLE,
        show_header=True,
        header_style="bold green",
        padding=(0, 1),
        expand=True,
    )
    t.add_column("Símbolo",  style="bold white", width=12)
    t.add_column("Fase",     width=13)
    t.add_column("1h%",      justify="right",    width=7)
    t.add_column("OI%",      justify="right",    width=6)
    t.add_column("Fund",     justify="right",    width=7)

    if not lifecycle_rows:
        t.add_row("[dim]Sin datos[/]", "", "", "", "")
        return t

    for row in lifecycle_rows[:15]:
        sym      = row.get("symbol", "?")
        phase    = row.get("phase_name", "UNKNOWN")
        var_1h   = float(row.get("var_1h", 0.0))
        oi_pct   = float(row.get("oi_change_pct", 0.0))
        funding  = float(row.get("funding_rate", 0.0)) * 100.0  # → %

        p_style  = _PHASE_STYLE.get(phase, "dim")
        p_emoji  = _PHASE_EMOJI.get(phase, "⚪")
        var_col  = f"[green]{_fmt_pct(var_1h)}[/]" if var_1h >= 0 else f"[red]{_fmt_pct(var_1h)}[/]"
        oi_col   = f"[green]{_fmt_pct(oi_pct)}[/]" if oi_pct >= 0 else f"[red]{_fmt_pct(oi_pct)}[/]"
        fund_col = f"[red]{_fmt_pct(funding, 4)}[/]" if funding > 0.01 else f"[dim]{_fmt_pct(funding, 4)}[/]"

        t.add_row(
            f"[{p_style}]{sym}[/]",
            f"{p_emoji} [{p_style}]{phase[:10]}[/]",
            var_col,
            oi_col,
            fund_col,
        )

    return t


def _build_despues_table(lifecycle_rows: List[dict]) -> Table:
    """
    Column 3 — DESPUÉS DEL PUMP
    Uses wyckoff_phase, fib_nearest_level, wave_pattern, next_bounce_target,
    next_bounce_probability from lifecycle data.
    """
    t = Table(
        box=box.SIMPLE,
        show_header=True,
        header_style="bold orange3",
        padding=(0, 1),
        expand=True,
    )
    t.add_column("Símbolo",  style="bold white", width=12)
    t.add_column("Wyckoff",  width=13)
    t.add_column("Fib",      justify="right",    width=7)
    t.add_column("Onda",     width=16)
    t.add_column("Target",   justify="right",    width=10)

    if not lifecycle_rows:
        t.add_row("[dim]Sin datos[/]", "", "", "", "")
        return t

    for row in lifecycle_rows[:15]:
        sym        = row.get("symbol", "?")
        wyckoff    = row.get("wyckoff_phase", "NONE")
        fib_level  = row.get("fib_nearest_level", None)   # float or None
        wave_pat   = row.get("wave_pattern", "INCOMPLETE")
        nbt        = row.get("next_bounce_target", None)   # float or None
        nbp        = float(row.get("next_bounce_probability", 0.0))

        w_style    = _WYCKOFF_STYLE.get(wyckoff, "dim")
        wv_style   = _WAVE_STYLE.get(wave_pat, "dim")

        fib_col    = (
            f"[bold cyan]{fib_level:.3f}[/]"
            if fib_level is not None
            else "[dim]–[/]"
        )
        target_col = (
            f"[bold yellow]${nbt:.4f}[/] [dim]({nbp:.0%})[/]"
            if nbt is not None
            else "[dim]–[/]"
        )
        wave_short = {
            "ABC_CORRECTION":    "ABC",
            "WAVE_5_EXTENSION":  "W5",
            "CHOPPY":            "CHOP",
            "INCOMPLETE":        "?",
        }.get(wave_pat, wave_pat[:6])

        t.add_row(
            f"[{w_style}]{sym}[/]",
            f"[{w_style}]{wyckoff}[/]",
            fib_col,
            f"[{wv_style}]{wave_short}[/]",
            target_col,
        )

    return t


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------

def build_lifecycle_panel(shared_pd: Any) -> Panel:
    """
    Construye el Panel [8] LIFECYCLE completo con 3 columnas.

    Parameters
    ----------
    shared_pd : SharedPDState
        Puente thread-safe del main_unified. Debe tener get_lifecycle_data().

    Returns
    -------
    Rich Panel apto para Layout
    """
    if shared_pd is None:
        return Panel(
            "[dim]SharedPDState no disponible[/]",
            title="[8] LIFECYCLE",
            border_style="dim",
        )

    # Get lifecycle data; falls back gracefully if method not yet added
    try:
        lifecycle_rows: List[dict] = shared_pd.get_lifecycle_data()
    except AttributeError:
        # SharedPDState not yet extended — use get_results() and flatten
        lifecycle_rows = _flatten_results(shared_pd)
    except Exception:
        lifecycle_rows = []

    # Build 3 column tables
    antes_table   = _build_antes_table(lifecycle_rows)
    durante_table = _build_durante_table(lifecycle_rows)
    despues_table = _build_despues_table(lifecycle_rows)

    antes_panel = Panel(
        antes_table,
        title="[bold magenta]🔮 ANTES[/]",
        border_style="magenta",
        expand=True,
    )
    durante_panel = Panel(
        durante_table,
        title="[bold green]⚡ DURANTE[/]",
        border_style="green",
        expand=True,
    )
    despues_panel = Panel(
        despues_table,
        title="[bold orange3]📉 DESPUÉS / ONDAS[/]",
        border_style="orange3",
        expand=True,
    )

    # Combine side-by-side with Columns
    three_cols = Columns(
        [antes_panel, durante_panel, despues_panel],
        equal=True,
        expand=True,
    )

    # Status line
    n = len(lifecycle_rows)
    status = shared_pd.get_status() if hasattr(shared_pd, "get_status") else "–"
    footer = Text(f"  {n} símbolos monitoreados  |  Bot 2: {status}", style="dim")

    body = Group(three_cols, footer)

    return Panel(
        body,
        title="[bold white][8] LIFECYCLE — Ciclo completo de pump[/]",
        border_style="bright_white",
    )


# ---------------------------------------------------------------------------
# Fallback: flatten AnalysisResult objects (no get_lifecycle_data yet)
# ---------------------------------------------------------------------------

def _flatten_results(shared_pd: Any) -> List[dict]:
    """
    Extracts primitive attributes from AnalysisResult objects stored in
    SharedPDState. Used when get_lifecycle_data() is not yet available.
    """
    rows: List[dict] = []
    try:
        results = shared_pd.get_results()
    except Exception:
        return rows

    for r in results:
        sym = getattr(r, "symbol", "?")
        phase_obj = getattr(r, "phase_result", None)
        phase_name = getattr(phase_obj, "phase", "UNKNOWN")
        if hasattr(phase_name, "name"):          # MarketPhase enum → str
            phase_name = phase_name.name

        row: dict = {
            "symbol":       sym,
            # ANTES
            "pre_pump_score":  getattr(r, "pre_pump_score",  0.0),
            "pre_pump_label":  getattr(r, "pre_pump_label",  "NORMAL"),
            "cvd_divergence":  False,
            "ask_drain_active": False,
            # DURANTE
            "phase_name":      phase_name,
            "var_1h":          getattr(r, "price_change_1h", 0.0),
            "oi_change_pct":   getattr(r, "oi_change_pct",  0.0),
            "funding_rate":    getattr(r, "funding_rate",    0.0),
            # DESPUÉS
            "wyckoff_phase":           "NONE",
            "fib_nearest_level":       None,
            "wave_pattern":            "INCOMPLETE",
            "next_bounce_target":      None,
            "next_bounce_probability": 0.0,
        }
        rows.append(row)

    return rows
