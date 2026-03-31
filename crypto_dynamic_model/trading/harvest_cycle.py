"""
trading/harvest_cycle.py
════════════════════════
HARVEST CYCLE — Módulo 8

Motor de ciclos rápidos parabólicos. Abre hasta 10 posiciones simultáneas
en tokens con señales de tipo parabólico (LONG/SHORT), fija target +$1 y
stop-loss -$1, y cicla continuamente con 5 s de cooldown entre ciclos.

No genera llamadas de red: usa el caché del momentum_scanner
(_ultimo_precio_por_token, _ultimo_signal_por_token, _ultimo_score_por_token).
"""

from __future__ import annotations

import threading
import logging
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from enum import Enum

# ─────────────────────────────────────────────────────────────────
# ── CONSTANTES ───────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────

HARVEST_CAPITAL_DEFAULT  = 200.0   # USDT dedicados al módulo
HARVEST_MAX_POSITIONS    = 10
HARVEST_TARGET_USD       = 1.00    # cerrar si PnL >= +$1
HARVEST_SL_USD           = 1.00    # cerrar si PnL <= -$1
HARVEST_FEES_PCT         = 0.0004  # 0.04% por lado (Binance taker)
HARVEST_COOLDOWN_SECONDS = 5
HARVEST_MAX_HISTORIAL    = 20

# Señales parabólicas → LONG
HARVEST_LONG_KW = [
    "HIGH PROB PUMP", "MOMENTUM BUILD", "PARABOLIC INICIO",
    "SHORT SQUEEZE", "JENKINS_DIRECT", "ACCUMULATION",
    "LATE ENTRY", "PARABÓLICA INMINENTE",
]
# Señales parabólicas → SHORT
HARVEST_SHORT_KW = [
    "EXHAUSTED", "REVERSAL",
]

_log = logging.getLogger("harvest.cycle")


# ─────────────────────────────────────────────────────────────────
# ── ENUMS Y DATACLASSES ──────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────

class HarvestState(Enum):
    LIBRE    = "libre"
    ACTIVO   = "activo"
    CERRANDO = "cerrando"
    COOLDOWN = "cooldown"


@dataclass
class HarvestPos:
    symbol        : str
    direction     : str
    size          : float
    precio_entrada: float
    ts_open       : datetime = field(default_factory=datetime.now)
    pnl_actual    : float = 0.0


@dataclass
class HarvestCiclo:
    numero    : int
    resultado : float
    duracion_s: float
    n_longs   : int
    n_shorts  : int
    ganado    : bool


# ─────────────────────────────────────────────────────────────────
# ── MANAGER PRINCIPAL ─────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────

class HarvestCycleManager:
    """
    Motor de ciclos HARVEST.

    Uso típico (desde un thread daemon):
        hm = HarvestCycleManager(capital=200.0)
        while not stop_event.is_set():
            hm.tick()
            stop_event.wait(timeout=1)
    """

    def __init__(self, capital: float = HARVEST_CAPITAL_DEFAULT) -> None:
        self._lock              = threading.RLock()
        self.capital            = capital
        self._state             = HarvestState.LIBRE
        self.posiciones: list[HarvestPos]   = []
        self.ciclo_num          = 0
        self.historial: list[HarvestCiclo] = []
        self.pnl_total          = 0.0
        self.ciclos_ganados     = 0
        self._ts_open_ciclo: datetime | None = None
        self._cooldown_end: datetime | None  = None
        self._pnl_cierre        = 0.0   # PnL en el momento del trigger de cierre

    # ── Properties ───────────────────────────────────────────────

    @property
    def state(self) -> HarvestState:
        with self._lock:
            return self._state

    # ── Helpers estáticos ─────────────────────────────────────────

    @staticmethod
    def _direction_from_signal(signal: str) -> str | None:
        """Retorna 'LONG', 'SHORT' o None según keywords en la señal."""
        su = signal.upper()
        for kw in HARVEST_LONG_KW:
            if kw in su:
                return "LONG"
        for kw in HARVEST_SHORT_KW:
            if kw in su:
                return "SHORT"
        return None

    @staticmethod
    def _pnl_pos(pos: HarvestPos) -> float:
        """
        PnL estimado de una posición usando el caché del scanner.
        No genera llamadas de red.
        Retorna 0.0 si el símbolo aún no tiene precio en caché.
        """
        try:
            from scanner.momentum_scanner import get_last_price
            precio_actual = get_last_price(pos.symbol)
            variacion = (precio_actual - pos.precio_entrada) / pos.precio_entrada
            if pos.direction == "SHORT":
                variacion = -variacion
            fee = pos.size * HARVEST_FEES_PCT * 2
            return pos.size * variacion - fee
        except KeyError:
            return 0.0

    # ── PnL agregado (calculado fuera del lock) ───────────────────

    @property
    def pnl_neto_actual(self) -> float:
        """Suma del PnL estimado de todas las posiciones abiertas."""
        with self._lock:
            snapshot = list(self.posiciones)
        total = 0.0
        for p in snapshot:
            total += self._pnl_pos(p)
        return total

    # ── Motor principal ───────────────────────────────────────────

    def tick(self) -> None:
        """Llamar cada 1 segundo desde el thread daemon."""
        estado = self.state   # lee bajo lock
        if estado == HarvestState.LIBRE:
            self._try_open()
        elif estado == HarvestState.ACTIVO:
            self._check_pnl()
        elif estado == HarvestState.CERRANDO:
            self._retry_close()
        elif estado == HarvestState.COOLDOWN:
            self._check_cooldown()

    # ── Transiciones de estado ────────────────────────────────────

    def _try_open(self) -> None:
        """Intenta abrir un ciclo nuevo si hay candidatos con señales válidas."""
        import scanner.momentum_scanner as _ms

        # 1. Leer caché de señales y scores
        try:
            signal_snap = dict(_ms._ultimo_signal_por_token)
            score_snap  = dict(_ms._ultimo_score_por_token)
        except Exception:
            return

        # 2. Filtrar candidatos con dirección válida
        candidatos = []
        for symbol, signal in signal_snap.items():
            direction = self._direction_from_signal(signal)
            if direction is not None:
                score = score_snap.get(symbol, 0)
                candidatos.append((symbol, direction, score))

        if not candidatos:
            return

        # 3. Ordenar por score DESC y tomar los primeros HARVEST_MAX_POSITIONS
        candidatos.sort(key=lambda x: x[2], reverse=True)
        candidatos = candidatos[:HARVEST_MAX_POSITIONS]

        # 4. Crear posiciones (skip si no hay precio en caché)
        from scanner.momentum_scanner import get_last_price
        nuevas: list[HarvestPos] = []
        size_por_pos = self.capital / HARVEST_MAX_POSITIONS
        for symbol, direction, _ in candidatos:
            try:
                precio = get_last_price(symbol)
            except KeyError:
                continue
            nuevas.append(HarvestPos(
                symbol=symbol,
                direction=direction,
                size=size_por_pos,
                precio_entrada=precio,
            ))

        if not nuevas:
            return

        # 5. Registrar ciclo
        with self._lock:
            self.ciclo_num     += 1
            self.posiciones     = nuevas
            self._ts_open_ciclo = datetime.now()
            self._state         = HarvestState.ACTIVO

        _log.info("[HARVEST] Ciclo %d abierto: %d posiciones", self.ciclo_num, len(nuevas))

    def _check_pnl(self) -> None:
        """Verifica si se alcanzó target o stop-loss."""
        pnl = self.pnl_neto_actual

        # Actualizar pnl_actual en cada posición bajo lock
        with self._lock:
            snapshot = list(self.posiciones)
        for pos in snapshot:
            pos.pnl_actual = self._pnl_pos(pos)

        # Comprobar trigger
        if pnl >= HARVEST_TARGET_USD or pnl <= -HARVEST_SL_USD:
            with self._lock:
                self._pnl_cierre = pnl
                self._state      = HarvestState.CERRANDO
            _log.info(
                "[HARVEST] Trigger cierre ciclo %d: PnL=%.3f",
                self.ciclo_num, pnl,
            )

    def _retry_close(self) -> None:
        """
        Intenta confirmar el cierre de cada posición pendiente.
        Las posiciones con precio disponible se marcan como cerradas;
        las que lanzan KeyError se dejan para el próximo tick.
        """
        with self._lock:
            pnl_cierre = self._pnl_cierre
            pendientes = list(self.posiciones)

        from scanner.momentum_scanner import get_last_price
        cerradas: list[HarvestPos] = []
        for pos in pendientes:
            try:
                get_last_price(pos.symbol)   # confirma disponibilidad de precio
                cerradas.append(pos)
            except KeyError:
                pass   # dejar pendiente — reintentar en el próximo tick

        if cerradas:
            with self._lock:
                for pos in cerradas:
                    if pos in self.posiciones:
                        self.posiciones.remove(pos)

        with self._lock:
            quedan = len(self.posiciones)

        if quedan == 0:
            self._registrar_ciclo()

    def _registrar_ciclo(self) -> None:
        """Registra el ciclo en el historial y entra en cooldown."""
        with self._lock:
            pnl_final = self._pnl_cierre
            ts_open   = self._ts_open_ciclo
            snap_pos  = list(self.posiciones)
            num       = self.ciclo_num

        duracion_s = (datetime.now() - ts_open).total_seconds() if ts_open else 0.0
        ganado     = pnl_final >= 0
        n_longs    = sum(1 for p in snap_pos if p.direction == "LONG")
        n_shorts   = sum(1 for p in snap_pos if p.direction == "SHORT")

        ciclo = HarvestCiclo(
            numero=num,
            resultado=pnl_final,
            duracion_s=duracion_s,
            n_longs=n_longs,
            n_shorts=n_shorts,
            ganado=ganado,
        )

        with self._lock:
            self.historial.append(ciclo)
            if len(self.historial) > HARVEST_MAX_HISTORIAL:
                self.historial = self.historial[-HARVEST_MAX_HISTORIAL:]
            self.pnl_total     += pnl_final
            if ganado:
                self.ciclos_ganados += 1
            self.posiciones        = []
            self._cooldown_end     = datetime.now() + timedelta(seconds=HARVEST_COOLDOWN_SECONDS)
            self._state            = HarvestState.COOLDOWN

        _log.info(
            "[HARVEST] Ciclo %d cerrado: PnL=%.3f  dur=%.1fs  %s",
            num, pnl_final, duracion_s, "WIN" if ganado else "LOSS",
        )

    def _check_cooldown(self) -> None:
        """Pasa a LIBRE cuando expira el cooldown."""
        with self._lock:
            if self._cooldown_end and datetime.now() >= self._cooldown_end:
                self._state = HarvestState.LIBRE

    # ── API pública ───────────────────────────────────────────────

    def get_status(self) -> dict:
        """
        Snapshot del estado completo para el panel Rich.
        El PnL neto se calcula FUERA del lock para no bloquear.
        """
        with self._lock:
            estado_val      = self._state.value
            ciclo_num       = self.ciclo_num
            posiciones_snap = list(self.posiciones)
            historial_snap  = list(self.historial)
            pnl_total       = self.pnl_total
            ganados         = self.ciclos_ganados
            capital         = self.capital

        # PnL en tiempo real fuera del lock
        pnl = 0.0
        for pos in posiciones_snap:
            pnl += self._pnl_pos(pos)

        n_longs  = sum(1 for p in posiciones_snap if p.direction == "LONG")
        n_shorts = sum(1 for p in posiciones_snap if p.direction == "SHORT")

        completados = len(historial_snap)
        win_rate = round(ganados / completados * 100, 1) if completados > 0 else 0.0

        dur_list = [c.duracion_s for c in historial_snap]
        dur_prom = round(sum(dur_list) / len(dur_list), 1) if dur_list else 0.0

        hist_dicts = [
            {
                "numero"    : c.numero,
                "resultado" : c.resultado,
                "duracion_s": c.duracion_s,
                "ganado"    : c.ganado,
            }
            for c in historial_snap
        ]

        return {
            "estado"      : estado_val,
            "ciclo_num"   : ciclo_num,
            "pnl_actual"  : round(pnl, 4),
            "n_posiciones": len(posiciones_snap),
            "n_longs"     : n_longs,
            "n_shorts"    : n_shorts,
            "historial"   : hist_dicts,
            "completados" : completados,
            "win_rate"    : win_rate,
            "pnl_total"   : round(pnl_total, 4),
            "dur_prom_s"  : dur_prom,
            "capital"     : capital,
        }


# ─────────────────────────────────────────────────────────────────
# ── SINGLETON — acceso directo sin pasar por la cadena de params ──
# ─────────────────────────────────────────────────────────────────

_instance: "HarvestCycleManager | None" = None


def register_instance(hm: "HarvestCycleManager") -> None:
    """Registra la instancia global. Llamar desde main.py tras crear el manager."""
    global _instance
    _instance = hm


def get_instance() -> "HarvestCycleManager | None":
    """Retorna la instancia registrada, o None si aún no se creó."""
    return _instance
