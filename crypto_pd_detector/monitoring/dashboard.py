"""
monitoring/dashboard.py — Real-time terminal dashboard using Rich.

Refreshes every DASHBOARD_REFRESH_SECONDS showing:
  - Watchlist with phase, type, score, and action
  - Active positions with PnL
  - Recent signal log
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from datetime import datetime, timezone
from typing import Optional

from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

import config
from analysis.momentum_classifier import MovementType
from analysis.pattern_scorer import AnalysisResult
from analysis.phase_detector import MarketPhase, PHASE_COLORS, PHASE_LABELS
from execution.exit_manager import ExitState

logger = logging.getLogger(__name__)

_PHASE_EMOJI = {
    MarketPhase.UNKNOWN:        "⚪",
    MarketPhase.ACCUMULATION:   "⚪",
    MarketPhase.IGNITION:       "🟡",
    MarketPhase.PUMP:           "🟢",
    MarketPhase.DISTRIBUTION:   "🟠",
    MarketPhase.DUMP:           "🔴",
    MarketPhase.GENUINE_BREAKOUT: "🟢",
}

_TYPE_LABELS = {
    MovementType.PUMP_AND_DUMP:     "P&D",
    MovementType.GENUINE_MOMENTUM:  "ORGANIC",
    MovementType.UNKNOWN:           "UNKNOWN",
    MovementType.SECTOR_ROTATION:   "ROTATION",
}

_ACTION_STYLE = {
    "SHORT_NOW":     "bold red",
    "PREPARE_SHORT": "bold yellow",
    "WATCH_PD":      "bold orange3",
    "WATCH":         "cyan",
    "AVOID":         "dim",
}


class Dashboard:
    """Terminal dashboard controller."""

    def __init__(self):
        self._results: dict[str, AnalysisResult] = {}
        self._positions: dict[str, ExitState] = {}
        self._log: deque[str] = deque(maxlen=20)
        self._console = Console()
        self._live: Optional[Live] = None
        self._running = False

    # ------------------------------------------------------------------
    # Data update methods (called from main loop)
    # ------------------------------------------------------------------

    def update_result(self, result: AnalysisResult) -> None:
        self._results[result.symbol] = result

    def update_position(self, state: ExitState) -> None:
        self._positions[state.symbol] = state

    def remove_position(self, symbol: str) -> None:
        self._positions.pop(symbol, None)

    def log_signal(self, msg: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
        self._log.appendleft(f"[{ts}] {msg}")

    # ------------------------------------------------------------------
    # Start / stop
    # ------------------------------------------------------------------

    async def start(self) -> None:
        self._running = True
        try:
            # screen=False permite scroll normal en la terminal
            with Live(self._render(), refresh_per_second=1, screen=False, console=self._console) as live:
                self._live = live
                while self._running:
                    try:
                        live.update(self._render())
                    except Exception:
                        pass  # render error no debe matar el dashboard
                    await asyncio.sleep(config.DASHBOARD_REFRESH_SECONDS)
        except Exception:
            # Terminal no soporta Rich Live (ej: sin TTY) — fallback a loop silencioso
            logger.warning("Dashboard Rich Live no disponible — corriendo en modo silencioso")
            while self._running:
                await asyncio.sleep(config.DASHBOARD_REFRESH_SECONDS)

    def stop(self) -> None:
        self._running = False

    # ------------------------------------------------------------------
    # Render
    # ------------------------------------------------------------------

    def _render(self) -> Layout:
        # Adaptar la Watchlist al tamaño real de la terminal
        term_height = self._console.size.height
        # Reservar: 3 header + 8 positions + 10 log + 2 márgenes = 23 líneas fijas
        watchlist_rows = max(5, term_height - 23)

        layout = Layout()
        layout.split_column(
            Layout(self._render_header(), size=3),
            Layout(self._render_watchlist(max_rows=watchlist_rows), size=watchlist_rows + 3),
            Layout(self._render_positions(), size=8),
            Layout(self._render_log(), size=10),
        )
        return layout

    def _render_header(self) -> Panel:
        now = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
        mode = "🔍 DETECTION ONLY" if config.DETECTION_ONLY else "⚡ LIVE TRADING"
        net = "TESTNET" if config.USE_TESTNET else "MAINNET"
        title = Text(
            f"  CRYPTO P&D DETECTOR  |  {mode}  |  {net}  |  "
            f"Active: {len(self._results)} symbols  |  {now}",
            style="bold white on dark_blue",
        )
        return Panel(title, style="blue")

    def _render_watchlist(self, max_rows: int = 15) -> Panel:
        table = Table(
            show_header=True,
            header_style="bold magenta",
            border_style="dim",
            expand=True,
        )
        table.add_column("SYMBOL", style="bold", width=10)
        table.add_column("PHASE", width=14)
        table.add_column("PH%", width=5)
        table.add_column("TYPE", width=9)
        table.add_column("P&D SCORE", width=14)
        table.add_column("CONF", width=6)
        table.add_column("VOL", width=6)
        table.add_column("ACTION", width=12)

        all_results = sorted(
            self._results.values(),
            key=lambda r: r.pd_score,
        )
        total = len(all_results)
        sorted_results = all_results[:max_rows]

        for r in sorted_results:
            phase_label = PHASE_LABELS.get(r.current_phase, "?")
            phase_emoji = _PHASE_EMOJI.get(r.current_phase, "⚪")
            phase_color = PHASE_COLORS.get(r.current_phase, "white")
            phase_text = Text(f"{phase_emoji} {phase_label}", style=phase_color)

            type_label = _TYPE_LABELS.get(r.movement_type, "?")
            type_style = "red" if r.movement_type == MovementType.PUMP_AND_DUMP else (
                "green" if r.movement_type == MovementType.GENUINE_MOMENTUM else "dim"
            )
            type_text = Text(type_label, style=type_style)

            # Score bar
            score = r.pd_score
            bar_len = int(abs(score) / 100 * 8)
            bar = "█" * bar_len
            score_color = "red" if score < 0 else "green"
            score_text = Text(f"{score:+.0f} {bar}", style=score_color)

            ph_conf_text = Text(f"{r.phase_confidence*100:.0f}%", style=phase_color)
            conf_text = Text(f"{r.overall_confidence*100:.0f}%", style="yellow")

            spike = r.volume_spike_ratio
            bar_len = min(4, int((spike - 1) / 8))
            vol_bar = "█" * bar_len
            vol_color = "red" if spike >= 20 else ("yellow" if spike >= 5 else "dim")
            vol_text = Text(f"{spike:.0f}x {vol_bar}" if spike >= 2 else "·", style=vol_color)

            action_style = _ACTION_STYLE.get(r.recommended_action, "white")
            action_text = Text(r.recommended_action, style=action_style)

            table.add_row(
                r.symbol, phase_text, ph_conf_text,
                type_text, score_text, conf_text, vol_text, action_text
            )

        title = "[bold]WATCHLIST[/bold]"
        if total > max_rows:
            title += f"  [dim][mostrando {max_rows} de {total} símbolos][/dim]"
        return Panel(table, title=title, border_style="blue")

    def _render_positions(self) -> Panel:
        if not self._positions:
            return Panel("[dim]No active positions[/dim]", title="[bold]ACTIVE POSITIONS[/bold]", border_style="yellow")

        lines: list[str] = []
        for sym, state in self._positions.items():
            if state.closed:
                continue
            pos = state.position
            tranches_filled = sum(1 for t in state.tranches if t.filled)
            realized_pnl = state.total_pnl()

            # Mark-to-market: use last known price from watchlist results
            current_price = 0.0
            last_result = self._results.get(sym)
            if last_result and last_result.entry_price:
                current_price = last_result.entry_price  # approximation: last analysis price
            elif last_result:
                current_price = 0.0

            unrealized = state.unrealized_pnl(current_price) if current_price > 0 else 0.0
            total_pnl = realized_pnl + unrealized

            pnl_color = "green" if total_pnl >= 0 else "red"
            realized_str = f"[green]${realized_pnl:.2f}[/green]" if realized_pnl >= 0 else f"[red]${realized_pnl:.2f}[/red]"
            unrealized_str = (
                f" + [yellow]${unrealized:.2f}U[/yellow]" if unrealized != 0.0 else ""
            )
            lines.append(
                f"  [bold]SHORT {sym}[/bold] @ [cyan]{pos.entry_price:.6f}[/cyan] | "
                f"Stop: [yellow]{state.current_stop:.6f}[/yellow] | "
                f"PnL: {realized_str}{unrealized_str} | "
                f"Tranches: {tranches_filled}/4"
            )
        content = "\n".join(lines) if lines else "[dim]No active positions[/dim]"
        return Panel(content, title="[bold]ACTIVE POSITIONS[/bold]", border_style="yellow")

    def _render_log(self) -> Panel:
        lines = list(self._log)[:8]
        content = "\n".join(f"[dim]{l}[/dim]" for l in lines) if lines else "[dim]No signals yet[/dim]"
        return Panel(content, title="[bold]LAST SIGNALS[/bold]", border_style="dim")
