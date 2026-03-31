"""
session_config.py — Configuración de sesión interactiva al arranque
====================================================================
Muestra una pantalla Rich que pregunta al usuario:
  1. Capital inicial (USDT ficticio)
  2. Trades simultáneos máximos

Retorna un dict que main_unified.py usa para configurar
RiskEngine y parchear las constantes de módulo en tiempo de ejecución.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

from rich.console import Console
from rich.panel   import Panel
from rich.table   import Table
from rich.text    import Text
from rich         import box

SESSION_CONFIG_FILE      = "data/session_config.json"
MAX_POSITION_PCT         = 10.0    # cada trade usa el 10% del capital (constante del sistema)
CAPITAL_WARNING_THRESHOLD = 20_000  # confirmar explícitamente si capital > $20k


def ask_session_config() -> dict:
    """
    Pantalla interactiva Rich. Pide capital y trades simultáneos.
    Valida entradas. Muestra resumen antes de confirmar.

    Retorna:
        {
            "capital"             : float,   # USDT iniciales
            "max_trades"          : int,     # trades simultáneos máximos
            "capital_deployed_pct": float,   # max_trades * 10.0
            "position_pct"        : float,   # siempre 10.0
        }
    """
    console = Console()
    console.print()
    console.print(Panel(
        "[bold white]CRYPTO ANALYZER — Configuración de sesión[/]\n"
        "[dim]El capital es ficticio. El bot no ejecuta órdenes reales.[/]",
        border_style="cyan",
        expand=False,
    ))
    console.print()

    # ── Input 1: Capital ────────────────────────────────────────────────────
    capital = _ask_capital(console)

    # ── Input 2: Trades simultáneos ─────────────────────────────────────────
    max_trades = _ask_max_trades(console, capital)

    # ── Resumen antes de confirmar ───────────────────────────────────────────
    capital_deployed_pct = min(max_trades * MAX_POSITION_PCT, 100.0)
    capital_max_deployed = capital * capital_deployed_pct / 100.0
    capital_per_trade    = capital * MAX_POSITION_PCT / 100.0

    _show_summary(console, capital, max_trades,
                  capital_per_trade, capital_deployed_pct, capital_max_deployed)

    console.print("[dim]Presiona Enter para continuar...[/]", end=" ")
    try:
        input()
    except (EOFError, KeyboardInterrupt):
        pass
    console.print()

    return {
        "capital"             : float(capital),
        "max_trades"          : int(max_trades),
        "capital_deployed_pct": float(capital_deployed_pct),
        "position_pct"        : MAX_POSITION_PCT,
    }


def save_session_config(cfg: dict) -> None:
    """Guarda la configuración elegida en JSON para referencia del stats engine."""
    try:
        os.makedirs("data", exist_ok=True)
        cfg_with_meta = {
            **cfg,
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        with open(SESSION_CONFIG_FILE, "w") as f:
            json.dump(cfg_with_meta, f, indent=2)
    except Exception:
        pass


def load_session_config() -> dict:
    """Lee la configuración guardada. Retorna {} si no existe."""
    try:
        with open(SESSION_CONFIG_FILE) as f:
            return json.load(f)
    except Exception:
        return {}


# ── Helpers internos ─────────────────────────────────────────────────────────

def _ask_capital(console: Console) -> float:
    console.print("[bold cyan]Capital inicial de la cuenta (ficticio):[/]")
    console.print("[dim]  Mínimo: $100  |  Máximo: $1,000,000[/]")
    while True:
        try:
            raw = console.input("  [bold]> Capital en USDT[/] [dim][default 1000][/]: ").strip()
            if raw == "":
                return 1000.0
            val = float(raw.replace(",", "").replace("$", ""))
            if val < 100:
                console.print("  [yellow]⚠ Mínimo $100. Ingresa un valor mayor.[/]")
                continue
            if val > 1_000_000:
                console.print("  [yellow]⚠ Máximo $1,000,000. Ajustando a $1,000,000.[/]")
                return 1_000_000.0
            if val >= CAPITAL_WARNING_THRESHOLD:
                console.print(
                    f"  [bold red]⚠ ADVERTENCIA: capital ${val:,.0f} es inusualmente alto "
                    f"para paper trading. Un error de configuración con este capital puede "
                    f"generar posiciones de ${val * MAX_POSITION_PCT / 100:,.0f} USDT por trade.[/]"
                )
                confirm = console.input(
                    "  [bold]¿Confirmar capital alto? (escribe SI para continuar):[/] "
                ).strip().upper()
                if confirm != "SI":
                    console.print("  [dim]Ingresa el capital nuevamente.[/]")
                    continue
            return val
        except ValueError:
            console.print("  [red]✗ Valor inválido. Ingresa solo números (ej: 1000)[/]")

def _ask_max_trades(console: Console, capital: float) -> int:
    console.print()
    console.print("[bold cyan]Trades simultáneos máximos:[/]")
    console.print(f"  [dim]Cada trade usa ~${capital * MAX_POSITION_PCT / 100:.0f} "
                  f"(10% de ${capital:,.0f})[/]")
    console.print(f"  [dim]3 trades → ${capital * 0.30:,.0f} desplegados (30%)[/]")
    console.print(f"  [dim]5 trades → ${capital * 0.50:,.0f} desplegados (50%)[/]")
    console.print(f"  [dim]Rango: 1 – 20[/]")
    while True:
        try:
            raw = console.input("  [bold]> Trades simultáneos[/] [dim][default 3][/]: ").strip()
            if raw == "":
                return 3
            val = int(raw)
            if val < 1:
                console.print("  [yellow]⚠ Mínimo 1 trade. Usando 1.[/]")
                return 1
            if val > 20:
                console.print("  [yellow]⚠ Máximo 20 trades. Ajustando a 20.[/]")
                return 20
            return val
        except ValueError:
            console.print("  [red]✗ Valor inválido. Ingresa un número entero (ej: 3)[/]")


def _show_summary(console: Console, capital: float, max_trades: int,
                  per_trade: float, deployed_pct: float, deployed_usdt: float) -> None:
    console.print()
    t = Table(box=box.ROUNDED, show_header=False, border_style="cyan",
              padding=(0, 2), expand=False)
    t.add_column("k", style="dim",         width=22)
    t.add_column("v", style="bold white",  width=20)

    qs_col = "green" if deployed_pct <= 50 else "yellow"

    t.add_row("Capital inicial",    f"[bold green]${capital:,.2f} USDT[/]")
    t.add_row("Trades simultáneos", f"[bold white]{max_trades}[/]")
    t.add_row("Capital por trade",  f"~${per_trade:,.2f}")
    t.add_row("Capital máx en uso", f"[{qs_col}]${deployed_usdt:,.2f} ({deployed_pct:.0f}%)[/]")
    t.add_row("Apalancamiento",     "[dim]Sin leverage (paper trading)[/]")

    console.print(Panel(t, title="[bold]✅ Configuración elegida[/]",
                        border_style="green", expand=False))
