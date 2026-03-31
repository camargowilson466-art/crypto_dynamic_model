"""
diagnostics.py — Panel de diagnóstico en tiempo real [0]
=========================================================
Captura todos los eventos del bot en tiempo real:
  - Errores y excepciones de cualquier módulo o thread
  - Señales rechazadas con razón exacta
  - Circuit breakers activados
  - Desconexión entre módulos (df=None, precio no encontrado)
  - Anomalías de lógica (RR bajo, trailing agresivo, etc.)
  - Latencia de threads y errores de API
  - Contadores de filtros más rechazados en la sesión

Vista: tecla 0 en live_mode.py
"""

from __future__ import annotations

import logging
import re
import threading
import time
import traceback
from collections import deque, defaultdict
from dataclasses import dataclass, field

from rich.console import Group
from rich.panel   import Panel
from rich.table   import Table
from rich.text    import Text
from rich         import box


# ──────────────────────────────────────────────────────────────────────────────
# CONSTANTES
# ──────────────────────────────────────────────────────────────────────────────

# Eventos que representan cierre total de una posición (no parcial)
_FULL_CLOSE_EVENTS = frozenset({
    "TP3", "SL", "TRAILING", "MAX_TIME", "MOM_REVERSAL", "BOT_EXIT", "CLOSE",
})

# Etiquetas legibles para eventos de trade
_TRADE_LABELS: dict[str, str] = {
    "SL"          : "SL hit",
    "TP1"         : "TP1 parcial",
    "TP2"         : "TP2 parcial",
    "TP3"         : "TP3 hit",
    "TRAILING"    : "Trailing stop",
    "MAX_TIME"    : "Max tiempo",
    "MOM_REVERSAL": "Mom reversal",
    "BOT_EXIT"    : "Bot exit",
    "CLOSE"       : "Cerrado",
    "OPEN"        : "Abierto",
}


# ──────────────────────────────────────────────────────────────────────────────
# EVENTO
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class DiagEvent:
    ts        : float
    level     : str    # ERROR | WARN | CIRCUIT | API | TRADE | INFO
    module    : str
    category  : str    # FILTER | CIRCUIT | API | THREAD | LOGIC | TRADE
    msg       : str
    detail    : str = ""
    count     : int = 1

    def age_str(self) -> str:
        s = int(time.time() - self.ts)
        if s < 60:   return f"{s}s"
        if s < 3600: return f"{s//60}m{s%60:02d}s"
        return f"{s//3600}h{(s%3600)//60}m"

    def ts_str(self) -> str:
        return time.strftime("%H:%M:%S", time.localtime(self.ts))


# ──────────────────────────────────────────────────────────────────────────────
# LOGGING HANDLER — intercepta root logger sin modificar ningún módulo
# ──────────────────────────────────────────────────────────────────────────────

class _DiagHandler(logging.Handler):
    def __init__(self, collector: "DiagnosticsCollector"):
        super().__init__()
        self._col = collector

    def emit(self, record: logging.LogRecord):
        try:
            if record.levelno < logging.WARNING:
                return

            level  = "ERROR" if record.levelno >= logging.ERROR else "WARN"
            module = record.name.split(".")[-1] if record.name else "unknown"
            msg    = record.getMessage()[:150]

            # Categoría por palabras clave
            ml = msg.lower()
            if any(k in ml for k in ("429", "rate limit", "too many", "timeout",
                                      "connection", "ddos", "network")):
                cat = "API"
            elif any(k in ml for k in ("pausa", "circuit", "drawdown",
                                        "perdida", "consecutiv", "daily loss")):
                cat = "CIRCUIT"
            elif any(k in ml for k in ("rechaz", "reject", "senal no",
                                        "filtro", "< minimo", "> limite",
                                        "insuficiente", "invalido")):
                cat = "FILTER"
            elif any(k in ml for k in ("thread", "daemon", "crash", "exception")):
                cat = "THREAD"
            else:
                cat = "LOGIC"

            self._col.add(level, module, cat, msg)
        except Exception:
            pass   # nunca crashear por el handler


# ──────────────────────────────────────────────────────────────────────────────
# COLLECTOR PRINCIPAL
# ──────────────────────────────────────────────────────────────────────────────

class DiagnosticsCollector:
    MAX_EVENTS = 200

    def __init__(self):
        self._events: deque[DiagEvent] = deque(maxlen=self.MAX_EVENTS)
        self._lock   = threading.Lock()
        self._reject_counts: dict[str, int] = defaultdict(int)  # razón → count
        self._handler_installed = False
        self._health = {
            "price_thread_last" : 0.0,
            "top20_thread_last" : 0.0,
            "full_thread_last"  : 0.0,
            "jenkins_last"      : 0.0,
            "api_errors_1h"     : 0,
            "api_error_window"  : [],   # lista de timestamps — no exponer en get_health()
            "signals_rejected"  : 0,
            "signals_approved"  : 0,
            "circuit_breaks"    : 0,
            "trades_opened"     : 0,
            "trades_closed"     : 0,
        }

    # ── API pública ──────────────────────────────────────────────────────────

    def add(self, level: str, module: str, category: str,
            msg: str, detail: str = "") -> None:
        """Añade evento. Deduplica si el mismo mensaje ya está en los últimos 5."""
        try:
            with self._lock:
                # Deduplicar: buscar igual en los últimos 5
                recent = list(self._events)[-5:]
                for ev in reversed(recent):
                    if ev.msg == msg and ev.module == module:
                        ev.count += 1
                        ev.ts = time.time()   # renovar timestamp
                        return
                self._events.append(DiagEvent(
                    ts=time.time(), level=level, module=module,
                    category=category, msg=msg, detail=detail,
                ))
        except Exception:
            pass

    def add_rejection(self, symbol: str, reason: str, signal: str = "") -> None:
        """Registra señal rechazada con razón y actualiza contadores."""
        try:
            with self._lock:
                self._health["signals_rejected"] += 1
                key = _normalize_reject_reason(reason)
                self._reject_counts[key] += 1

            detail = symbol
            if signal:
                detail += f" [{signal}]"
            self.add("WARN", "risk_engine", "FILTER",
                     f"RECHAZADO: {reason[:80]}", detail)
        except Exception:
            pass

    def add_approval(self, symbol: str) -> None:
        """Registra señal aprobada."""
        try:
            with self._lock:
                self._health["signals_approved"] += 1
        except Exception:
            pass

    def add_api_error(self, module: str, error: str) -> None:
        """Registra error de API y actualiza contador de errores 1h."""
        try:
            now = time.time()
            with self._lock:
                w = self._health["api_error_window"]
                self._health["api_error_window"] = [t for t in w if now - t < 3600]
                self._health["api_error_window"].append(now)
                self._health["api_errors_1h"] = len(self._health["api_error_window"])
            self.add("API", module, "API", error[:120])
        except Exception:
            pass

    def add_circuit_break(self, reason: str, hours: float) -> None:
        """Registra activación de circuit breaker con nivel CIRCUIT (no ERROR)."""
        try:
            with self._lock:
                self._health["circuit_breaks"] += 1
            # FIX: level "CIRCUIT" para que _LEVEL_STYLE["CIRCUIT"] lo coloree
            self.add("CIRCUIT", "risk_engine", "CIRCUIT",
                     f"CIRCUIT BREAK ({hours:.0f}h): {reason[:80]}")
        except Exception:
            pass

    def add_trade_event(self, symbol: str, event: str, detail: str = "") -> None:
        """
        Registra evento de trade.
        Solo incrementa trades_closed para cierres totales (TP3, SL, etc.).
        TP1 y TP2 son cierres parciales — no cuentan como cierre de posición.
        """
        try:
            with self._lock:
                if event == "OPEN":
                    self._health["trades_opened"] += 1
                elif event in _FULL_CLOSE_EVENTS:
                    self._health["trades_closed"] += 1
                # TP1/TP2 son parciales — no modifican el contador
            ev_label = _TRADE_LABELS.get(event, event)
            self.add("TRADE", "paper_trader", "TRADE",
                     f"{ev_label}: {symbol}", detail)
        except Exception:
            pass

    def heartbeat(self, thread_name: str) -> None:
        """Actualiza el timestamp del último ciclo del thread."""
        try:
            key_map = {
                "price_updater" : "price_thread_last",
                "top20_rescan"  : "top20_thread_last",
                "full_rescan"   : "full_thread_last",
                "jenkins"       : "jenkins_last",
            }
            key = key_map.get(thread_name)
            if key:
                with self._lock:
                    self._health[key] = time.time()
        except Exception:
            pass

    def get_events(self, max_n: int = 50) -> list[DiagEvent]:
        with self._lock:
            return list(self._events)[-max_n:]

    def get_health(self) -> dict:
        """
        Retorna copia del estado de salud.
        No expone la lista mutable api_error_window para evitar corrupción externa.
        """
        with self._lock:
            h = {k: v for k, v in self._health.items()
                 if k != "api_error_window"}
        return h

    def get_top_rejections(self, top_n: int = 5) -> list[tuple[str, int]]:
        with self._lock:
            return sorted(self._reject_counts.items(),
                          key=lambda x: x[1], reverse=True)[:top_n]

    # ── Instalación de hooks ──────────────────────────────────────────────────

    def install_logging_handler(self) -> None:
        """Intercepta el root logger. Solo instala una vez. Thread-safe."""
        # Fast path sin lock
        if self._handler_installed:
            return
        # Double-checked locking para thread-safety
        with self._lock:
            if self._handler_installed:
                return
            try:
                handler = _DiagHandler(self)
                handler.setLevel(logging.WARNING)
                root = logging.getLogger()
                for h in root.handlers:
                    if isinstance(h, _DiagHandler):
                        self._handler_installed = True
                        return
                root.addHandler(handler)
                self._handler_installed = True
            except Exception:
                pass

    def install_thread_excepthook(self) -> None:
        """Captura excepciones no manejadas en threads."""
        try:
            _original = getattr(threading, "excepthook", None)
            _self = self

            def _hook(args):
                try:
                    tb = "".join(traceback.format_exception(
                        args.exc_type, args.exc_value, args.exc_traceback
                    ))
                    tname = args.thread.name if args.thread else "unknown"
                    _self.add(
                        "ERROR", tname, "THREAD",
                        f"Thread crash: {args.exc_type.__name__}: {str(args.exc_value)[:80]}",
                        detail=tb[-200:],
                    )
                except Exception:
                    pass
                if _original:
                    _original(args)

            threading.excepthook = _hook
        except Exception:
            pass


# ──────────────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def _normalize_reject_reason(reason: str) -> str:
    """Elimina valores numéricos para agrupar razones similares."""
    r = re.sub(r"\d+\.?\d*%?", "X", reason)
    r = re.sub(r"\$[\d,.]+", "X", r)
    return r[:60].strip()


def _thread_status(last_ts: float, expected_interval: float) -> tuple[str, str]:
    """Retorna (texto_estado, color) según el lag del thread."""
    if last_ts == 0:
        return "sin datos", "dim"
    lag = time.time() - last_ts
    if lag <= expected_interval * 1.5:
        return f"OK ({lag:.0f}s)", "green"
    if lag <= expected_interval * 3:
        return f"LENTO ({lag:.0f}s)", "yellow"
    return f"MUERTO ({lag:.0f}s)", "bold red"


# ──────────────────────────────────────────────────────────────────────────────
# ESTILOS
# ──────────────────────────────────────────────────────────────────────────────

_LEVEL_STYLE: dict[str, str] = {
    "ERROR"  : "bold red",
    "WARN"   : "yellow",
    "CIRCUIT": "bold red",   # FIX: ahora se alcanza — add_circuit_break usa level "CIRCUIT"
    "API"    : "magenta",
    "TRADE"  : "bright_white",
    "INFO"   : "dim",
}

_CAT_STYLE: dict[str, str] = {
    "FILTER" : "cyan",
    "CIRCUIT": "bold red",
    "API"    : "magenta",
    "THREAD" : "red",
    "LOGIC"  : "bright_cyan",
    "TRADE"  : "bright_white",
}


# ──────────────────────────────────────────────────────────────────────────────
# PANEL RICH — build_diag_panel()
# ──────────────────────────────────────────────────────────────────────────────

def build_diag_panel(state=None) -> Panel:
    """
    Construye el panel completo de diagnóstico para la vista [0].
    Tres secciones: Salud del Bot | Errores recientes | Filtros rechazados

    FIX: usa Group en vez de Layout anidado en Panel.
    Layout requiere acceso directo a dimensiones de consola;
    dentro de un Panel no funciona correctamente.
    """
    health  = diag.get_health()
    events  = diag.get_events(max_n=40)
    top_rej = diag.get_top_rejections(top_n=8)

    # ── Sección 1: Salud del bot ─────────────────────────────────────────────
    health_table = _build_health_section(health, state)

    # ── Sección 2: Tabla de eventos ──────────────────────────────────────────
    ev_table = _build_events_table(events)

    # ── Sección 3: Top filtros rechazados ────────────────────────────────────
    rej_table = _build_rejections_table(top_rej)

    body = Group(
        Panel(health_table, title="[bold]SALUD DEL BOT[/]",
              border_style="dim", expand=True),
        Panel(ev_table,     title="[bold red]ERRORES EN TIEMPO REAL[/]",
              border_style="red", expand=True),
        Panel(rej_table,    title="[bold yellow]FILTROS MÁS RECHAZADOS[/]",
              border_style="yellow", expand=True),
    )

    return Panel(
        body,
        title=(
            "[bold red][0] DIAGNÓSTICO EN TIEMPO REAL[/]  "
            "[dim]— errores, bugs y anomalías del bot[/]"
        ),
        border_style="red",
        expand=True,
    )


def _build_health_section(health: dict, state=None) -> Table:
    """
    Muestra 4 threads + señales + circuit breaks + API errors + trades.

    FIX: usa state (LiveRankingState) como fuente de verdad para los timestamps
    de threads cuando los heartbeats aún no han disparado (timestamp == 0.0).
    """
    # Complementar con timestamps del state si los heartbeats aún están a 0
    if state is not None:
        try:
            if health.get("price_thread_last", 0.0) == 0.0:
                health["price_thread_last"] = getattr(state, "last_price_update", 0.0)
            if health.get("top20_thread_last", 0.0) == 0.0:
                health["top20_thread_last"] = getattr(state, "last_top20_rescan", 0.0)
            if health.get("full_thread_last", 0.0) == 0.0:
                health["full_thread_last"]  = getattr(state, "last_full_rescan", 0.0)
        except Exception:
            pass

    t = Table(box=box.SIMPLE, show_header=False, expand=True, padding=(0, 1))
    t.add_column("k",  style="dim",   width=20)
    t.add_column("v",  style="white", width=20)
    t.add_column("k2", style="dim",   width=20)
    t.add_column("v2", style="white", width=20)
    t.add_column("k3", style="dim",   width=20)
    t.add_column("v3", style="white")

    # ── Fila 1: Threads de scanning ─────────────────────────────────────────
    p_txt, p_col = _thread_status(health.get("price_thread_last", 0.0), 5)
    r_txt, r_col = _thread_status(health.get("top20_thread_last", 0.0), 60)
    f_txt, f_col = _thread_status(health.get("full_thread_last",  0.0), 300)
    t.add_row(
        "Price thread:",  Text(p_txt, style=p_col),
        "Top20 rescan:",  Text(r_txt, style=r_col),
        "Full rescan:",   Text(f_txt, style=f_col),
    )

    # ── Fila 2: Jenkins + API + Circuit breaks ────────────────────────────────
    j_txt, j_col = _thread_status(health.get("jenkins_last", 0.0), 300)
    api_col = "yellow" if health.get("api_errors_1h", 0) > 5 else "green"
    cb_col  = "bold red" if health.get("circuit_breaks", 0) > 0 else "green"
    t.add_row(
        "Jenkins scan:",   Text(j_txt, style=j_col),
        "API errors/1h:",  Text(str(health.get("api_errors_1h", 0)), style=api_col),
        "Circuit breaks:", Text(str(health.get("circuit_breaks", 0)), style=cb_col),
    )

    # ── Fila 3: Señales + Trades activos ─────────────────────────────────────
    tot     = health.get("signals_approved", 0) + health.get("signals_rejected", 0)
    rej_pct = (health.get("signals_rejected", 0) / tot * 100) if tot > 0 else 0
    rej_col = "yellow" if rej_pct > 85 else ("green" if rej_pct < 70 else "white")
    open_n  = max(0, health.get("trades_opened", 0) - health.get("trades_closed", 0))
    t.add_row(
        "Aprobadas:",       Text(str(health.get("signals_approved", 0)), style="green"),
        "Rechazadas:",      Text(f"{health.get('signals_rejected', 0)} ({rej_pct:.0f}%)",
                                 style=rej_col),
        "Trades abiertos:", Text(f"{open_n} / cerrados: {health.get('trades_closed', 0)}",
                                 style="white"),
    )

    return t


def _build_events_table(events: list[DiagEvent]) -> Table:
    t = Table(
        box=box.SIMPLE,
        show_header=True,
        header_style="dim cyan",
        expand=True,
        padding=(0, 1),
    )
    t.add_column("Hora",    width=8,  style="dim")
    t.add_column("Nivel",   width=8)
    t.add_column("Módulo",  width=14, style="dim")
    t.add_column("Cat",     width=8)
    t.add_column("Mensaje", min_width=30)
    t.add_column("Detalle", style="dim", overflow="fold")

    if not events:
        t.add_row("—", "", "", "", Text("Sin eventos aún...", style="dim"), "")
        return t

    for ev in reversed(events):   # más reciente primero
        lv_style = _LEVEL_STYLE.get(ev.level, "white")
        ct_style = _CAT_STYLE.get(ev.category, "white")

        # FIX: Text.assemble() para combinar estilos sin markup literal en string
        if ev.count > 1:
            msg_cell = Text.assemble(
                Text(ev.msg[:80], style=lv_style),
                Text(f" (×{ev.count})", style="dim"),
            )
        else:
            msg_cell = Text(ev.msg[:80], style=lv_style)

        t.add_row(
            ev.ts_str(),
            Text(f"[{ev.level[:6]:<6}]", style=lv_style),
            ev.module[:14],
            Text(ev.category[:7], style=ct_style),
            msg_cell,
            ev.detail[:40] if ev.detail else "",
        )

    return t


def _build_rejections_table(top_rej: list) -> Table:
    t = Table(
        box=box.SIMPLE,
        show_header=True,
        header_style="dim yellow",
        expand=True,
        padding=(0, 1),
    )
    t.add_column("#",                width=3,  style="dim", justify="right")
    t.add_column("Razón de rechazo", min_width=40)
    t.add_column("Cant.",            width=6,  justify="right")
    t.add_column("Barra",            min_width=20)

    if not top_rej:
        t.add_row("—", Text("Sin rechazos registrados aún", style="dim"), "", "")
        return t

    max_count = top_rej[0][1] if top_rej else 1
    for i, (reason, count) in enumerate(top_rej, 1):
        bar_len = int(count / max_count * 20)
        bar     = "█" * bar_len
        color   = "red" if i == 1 else ("yellow" if i <= 3 else "dim")
        t.add_row(
            str(i),
            Text(reason[:50], style=color),
            Text(str(count),  style=color),
            Text(bar,         style=color),
        )

    return t


# ──────────────────────────────────────────────────────────────────────────────
# INSTANCIA GLOBAL
# ──────────────────────────────────────────────────────────────────────────────

diag = DiagnosticsCollector()
