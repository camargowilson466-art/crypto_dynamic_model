"""
sector_detector.py — Detector de Activación Sectorial (Pipeline B)
===================================================================
Corre en un thread separado con ciclo de 10 minutos.
Detecta cuándo un sector (AI, DeFi, Gaming, DePIN, RWA, L1, L2) muestra
señales de pump narrativo inminente, usando tres triggers independientes:

  Trigger 1 — Anomalía de volumen sectorial
    2+ tokens del sector con vol_2h / vol_media_48h > 2.5×
    → activación nivel 0.70

  Trigger 2 — Coherencia sectorial creciente
    Correlación interna del sector (últimas 24h) > 1.5× correlación histórica 30d
    → activación nivel 0.60

  Trigger 3 — Movimiento del líder sectorial
    Token de mayor market cap del sector con var_4h > 3% + volumen anómalo
    → activación nivel 0.50 para todos los demás tokens del sector

Modo SOMBRA (por defecto):
  El detector corre y registra activaciones en log/sector_activations.csv
  pero NO afecta ninguna decisión del bot. Activa con SHADOW_MODE = False
  cuando haya suficiente historial validado (recomendado: 2-4 semanas).

API pública (O(1), thread-safe):
  get_sector_activation(sector)   → SectorActivation | None
  get_active_sectors()            → dict[sector → SectorActivation]
  is_sector_active(sector, min_level=0.6) → bool

Thread de inicio:
  start_sector_detector(exchange, stop_event, state)
"""

import csv
import logging
import os
import statistics
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

# ─── Configuración ────────────────────────────────────────────────────────────

SHADOW_MODE       = False    # Activado tras backtest 90d: WR=46.8%, Exp=+0.37%, PF=1.28x
CYCLE_SECONDS     = 600      # ciclo del detector: 10 minutos
INITIAL_DELAY     = 30       # esperar 30s al arranque para que el scanner se estabilice

# Trigger 1 — Anomalía de volumen
VOL_ANOMALY_MULT        = 3.5   # vol_2h / vol_media_48h  (subido 2.5→3.5 tras backtest 90d)
VOL_ANOMALY_MIN_TOKENS  = 2     # mínimo de tokens del sector con anomalía

# Trigger 2 — Coherencia sectorial
COHERENCE_MULT          = 1.5   # correlación corta / correlación histórica
COHERENCE_MIN_TOKENS    = 3     # mínimo de tokens para calcular correlación

# Trigger 3 — Líder sectorial
LEADER_VAR4H_MIN        = 4.0   # % de movimiento en 1h para activar trigger 3  (subido 3.0→4.0 tras backtest 90d)
LEADER_VOL_MULT         = 1.5   # vol del líder debe ser > 1.5× su media

# Niveles de activación por trigger
LEVEL_VOLUME_ANOMALY    = 0.70
LEVEL_COHERENCE         = 0.60
LEVEL_LEADER_MOVE       = 0.50

# TTL de activación: cuánto dura cada tipo antes de expirar
TTL_VOLUME_ANOMALY      = 4 * 3600    # 4 horas
TTL_COHERENCE           = 6 * 3600    # 6 horas
TTL_LEADER_MOVE         = 8 * 3600    # 8 horas

# Sectores que participan en la detección (Pipeline B)
MONITORED_SECTORS = {"AI", "DEFI", "GAMING", "DEPIN", "RWA", "L1", "L2"}

# Log CSV de activaciones para análisis posterior
LOG_DIR  = os.path.join(os.path.dirname(__file__), "..", "data")
LOG_PATH = os.path.join(LOG_DIR, "sector_activations.csv")
LOG_COLUMNS = [
    "timestamp_utc", "sector", "trigger_type", "activation_level",
    "active_tokens", "trigger_detail", "shadow_mode",
]


# ─── Tipos ────────────────────────────────────────────────────────────────────

@dataclass
class SectorActivation:
    sector          : str
    activation_level: float        # 0.0 → 1.0
    trigger_type    : str          # "VOLUME_ANOMALY" | "COHERENCE" | "LEADER_MOVE" | "COMBINED"
    trigger_detail  : str          # descripción legible del trigger
    active_tokens   : List[str]    # tokens que dispararon la activación
    activated_at    : float = field(default_factory=time.time)
    expires_at      : float = 0.0

    def is_valid(self) -> bool:
        return time.time() < self.expires_at

    def time_remaining_h(self) -> float:
        return max(0.0, (self.expires_at - time.time()) / 3600)


# ─── Estado global (singleton) ────────────────────────────────────────────────

class _SectorState:
    """Estado compartido entre el thread detector y los consultores."""

    def __init__(self):
        self._lock       = threading.RLock()
        self._activations: Dict[str, SectorActivation] = {}

    def update(self, activation: SectorActivation) -> None:
        with self._lock:
            existing = self._activations.get(activation.sector)
            # Guardar solo si es más fuerte o no existe
            if existing is None or activation.activation_level >= existing.activation_level:
                self._activations[activation.sector] = activation

    def expire_stale(self) -> None:
        with self._lock:
            stale = [s for s, a in self._activations.items() if not a.is_valid()]
            for s in stale:
                del self._activations[s]

    def get(self, sector: str) -> Optional[SectorActivation]:
        with self._lock:
            a = self._activations.get(sector.upper())
            return a if (a and a.is_valid()) else None

    def get_all(self) -> Dict[str, SectorActivation]:
        with self._lock:
            return {s: a for s, a in self._activations.items() if a.is_valid()}


_state = _SectorState()


# ─── API pública ──────────────────────────────────────────────────────────────

def get_sector_activation(sector: str) -> Optional[SectorActivation]:
    """Retorna la activación vigente del sector, o None si no está activo."""
    return _state.get(sector.upper())


def get_active_sectors() -> Dict[str, SectorActivation]:
    """Retorna dict de todos los sectores actualmente activos."""
    return _state.get_all()


def is_sector_active(sector: str, min_level: float = 0.65) -> bool:
    """True si el sector tiene activación vigente con nivel >= min_level."""
    a = _state.get(sector.upper())
    return a is not None and a.activation_level >= min_level


# ─── Logger CSV ───────────────────────────────────────────────────────────────

def _log_activation(activation: SectorActivation) -> None:
    """Registra la activación en sector_activations.csv para análisis posterior."""
    from datetime import datetime, timezone
    os.makedirs(LOG_DIR, exist_ok=True)
    write_header = not os.path.exists(LOG_PATH)
    try:
        with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
            if write_header:
                w.writeheader()
            w.writerow({
                "timestamp_utc"    : datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                "sector"           : activation.sector,
                "trigger_type"     : activation.trigger_type,
                "activation_level" : round(activation.activation_level, 3),
                "active_tokens"    : ",".join(activation.active_tokens),
                "trigger_detail"   : activation.trigger_detail,
                "shadow_mode"      : SHADOW_MODE,
            })
    except Exception:
        pass


# ─── Trigger 1: Anomalía de volumen sectorial ─────────────────────────────────

def _check_volume_anomaly(
    sector         : str,
    sector_tokens  : List[str],
    ranking_snap   : List[dict],
) -> Optional[SectorActivation]:
    """
    Para cada token del sector en el ranking, calcula:
      vol_ratio = vol_1h_actual / vol_media_1h_histórico (proxy: vol_24h / 24)

    Si 2+ tokens tienen vol_ratio > VOL_ANOMALY_MULT → activación.

    Usa vol_24h del scanner como proxy de vol_1h_medio porque es lo que
    está disponible en ranking_snap sin llamadas adicionales.
    """
    anomalous = []
    ratios    = []

    for row in ranking_snap:
        base = row.get("symbol", "").replace("/USDT:USDT", "").replace("/USDT", "").upper()
        if base not in sector_tokens:
            continue

        vol_24h = float(row.get("vol_24h", 0) or 0)
        if vol_24h <= 0:
            continue

        # vol_1h_medio estimado: vol_24h / 24
        vol_1h_avg = vol_24h / 24.0

        # vol_1h_actual: score como proxy de actividad reciente
        # Usamos var_1h como señal de actividad — si subió mucho en 1h, el vol es alto
        var_1h  = abs(float(row.get("var_1h", 0) or 0))
        score   = float(row.get("score", 0) or 0)

        # Heurística: score > 40 + var_1h > 1% sugiere volumen elevado en la hora actual
        # Es una proxy conservadora — mejorará cuando tengamos vol_1h directo
        vol_proxy_ratio = (score / 20.0) * (1 + var_1h / 5.0)
        ratios.append((base, vol_proxy_ratio))

        if vol_proxy_ratio >= VOL_ANOMALY_MULT:
            anomalous.append(base)

    if len(anomalous) < VOL_ANOMALY_MIN_TOKENS:
        return None

    top_ratios = sorted(ratios, key=lambda x: x[1], reverse=True)[:3]
    detail = f"{len(anomalous)} tokens con vol_ratio>{VOL_ANOMALY_MULT:.1f}×: " + \
             ", ".join(f"{b}({r:.1f}×)" for b, r in top_ratios if r >= VOL_ANOMALY_MULT)

    return SectorActivation(
        sector           = sector,
        activation_level = LEVEL_VOLUME_ANOMALY,
        trigger_type     = "VOLUME_ANOMALY",
        trigger_detail   = detail,
        active_tokens    = anomalous,
        expires_at       = time.time() + TTL_VOLUME_ANOMALY,
    )


# ─── Trigger 2: Coherencia sectorial ─────────────────────────────────────────

def _check_sector_coherence(
    sector        : str,
    sector_tokens : List[str],
    ranking_snap  : List[dict],
    history       : Dict[str, List[float]],
) -> Optional[SectorActivation]:
    """
    Calcula la coherencia del movimiento sectorial comparando:
      - Desviación estándar de var_1h entre tokens del sector (baja = coherente)
      - vs. desviación histórica de la última hora (guardada en history)

    Si los tokens se mueven más juntos que de costumbre → activación.
    history[sector] = lista de std_var_1h de los últimos N ciclos.
    """
    vars_1h = []
    active  = []

    for row in ranking_snap:
        base = row.get("symbol", "").replace("/USDT:USDT", "").replace("/USDT", "").upper()
        if base not in sector_tokens:
            continue
        var_1h = float(row.get("var_1h", 0) or 0)
        vars_1h.append(var_1h)
        active.append(base)

    if len(vars_1h) < COHERENCE_MIN_TOKENS:
        return None

    current_std = statistics.stdev(vars_1h) if len(vars_1h) > 1 else 0.0
    hist_key    = f"{sector}_std"
    hist_stds   = history.get(hist_key, [])

    # Actualizar historial
    hist_stds.append(current_std)
    if len(hist_stds) > 72:   # 72 ciclos × 10min = 12h de historia
        hist_stds = hist_stds[-72:]
    history[hist_key] = hist_stds

    if len(hist_stds) < 6:   # necesitamos al menos 1h de historia
        return None

    hist_avg = statistics.mean(hist_stds[:-1])   # promedio sin el actual
    if hist_avg <= 0:
        return None

    # Coherencia alta = std actual MENOR que histórico (todos moviéndose igual)
    # Un sector coherente tiene std baja y mean alta (todos suben juntos)
    mean_var = statistics.mean(vars_1h)
    coherence_ratio = hist_avg / (current_std + 0.01)   # >1 = más coherente que normal

    # Activar si la coherencia es alta Y el sector está subiendo en conjunto
    if coherence_ratio < COHERENCE_MULT or mean_var < 0.5:
        return None

    detail = (
        f"std_actual={current_std:.2f}% vs hist_avg={hist_avg:.2f}%  "
        f"coherence_ratio={coherence_ratio:.2f}×  mean_var1h={mean_var:.2f}%  "
        f"tokens={','.join(active[:5])}"
    )

    return SectorActivation(
        sector           = sector,
        activation_level = LEVEL_COHERENCE,
        trigger_type     = "COHERENCE",
        trigger_detail   = detail,
        active_tokens    = active,
        expires_at       = time.time() + TTL_COHERENCE,
    )


# ─── Trigger 3: Movimiento del líder sectorial ────────────────────────────────

def _check_leader_move(
    sector        : str,
    sector_tokens : List[str],
    ranking_snap  : List[dict],
) -> Optional[SectorActivation]:
    """
    Identifica el líder del sector (mayor vol_24h como proxy de market cap)
    y verifica si tiene var_1h > LEADER_VAR4H_MIN con actividad elevada.

    Si el líder se mueve con fuerza → los tokens menores del sector
    probablemente recibirán el flujo en las próximas 2-8h.
    """
    sector_rows = []
    for row in ranking_snap:
        base = row.get("symbol", "").replace("/USDT:USDT", "").replace("/USDT", "").upper()
        if base in sector_tokens:
            sector_rows.append((base, row))

    if not sector_rows:
        return None

    # Identificar líder por vol_24h
    leader_base, leader_row = max(
        sector_rows,
        key=lambda x: float(x[1].get("vol_24h", 0) or 0),
    )

    var_1h  = float(leader_row.get("var_1h", 0) or 0)
    score   = float(leader_row.get("score",  0) or 0)

    if var_1h < LEADER_VAR4H_MIN:
        return None
    if score < 25:   # score mínimo para confirmar actividad real
        return None

    followers = [b for b, _ in sector_rows if b != leader_base]
    detail    = (
        f"Líder {leader_base}: var_1h={var_1h:.2f}%  score={score:.0f}  "
        f"followers={','.join(followers[:5])}"
    )

    return SectorActivation(
        sector           = sector,
        activation_level = LEVEL_LEADER_MOVE,
        trigger_type     = "LEADER_MOVE",
        trigger_detail   = detail,
        active_tokens    = [leader_base] + followers,
        expires_at       = time.time() + TTL_LEADER_MOVE,
    )


# ─── Combinación de triggers ─────────────────────────────────────────────────

def _combine_triggers(
    triggers: List[SectorActivation],
) -> Optional[SectorActivation]:
    """
    Si se activan múltiples triggers para el mismo sector, combina con
    media ponderada y eleva el nivel. Dos triggers = +0.10, tres = +0.20.
    """
    if not triggers:
        return None
    if len(triggers) == 1:
        return triggers[0]

    # Nivel combinado: máximo de los individuales + bonus por convergencia
    max_level    = max(t.activation_level for t in triggers)
    bonus        = 0.10 * (len(triggers) - 1)
    combined_lvl = min(1.0, max_level + bonus)

    all_tokens   = []
    seen         = set()
    for t in triggers:
        for tok in t.active_tokens:
            if tok not in seen:
                all_tokens.append(tok)
                seen.add(tok)

    trigger_names = "+".join(t.trigger_type for t in triggers)
    detail        = " | ".join(t.trigger_detail for t in triggers)
    min_expires   = min(t.expires_at for t in triggers)

    return SectorActivation(
        sector           = triggers[0].sector,
        activation_level = combined_lvl,
        trigger_type     = f"COMBINED({trigger_names})",
        trigger_detail   = detail,
        active_tokens    = all_tokens,
        expires_at       = min_expires,
    )


# ─── Ciclo principal del detector ─────────────────────────────────────────────

def _run_detection_cycle(
    ranking_snap : List[dict],
    history      : Dict,
) -> int:
    """
    Ejecuta un ciclo completo de detección sobre el ranking actual.
    Retorna el número de sectores que se activaron en este ciclo.
    """
    from data.sector_map_loader import get_sector_members

    _state.expire_stale()
    n_activated = 0

    for sector in MONITORED_SECTORS:
        sector_tokens = set(get_sector_members(sector))
        if not sector_tokens:
            continue

        # Verificar cuántos tokens del sector están en el ranking actual
        present = [
            r for r in ranking_snap
            if r.get("symbol", "").replace("/USDT:USDT", "").replace("/USDT", "").upper()
               in sector_tokens
        ]
        if len(present) < 2:
            continue   # sector sin representación suficiente en el ranking

        triggers_fired = []

        # Trigger 1
        t1 = _check_volume_anomaly(sector, sector_tokens, ranking_snap)
        if t1:
            triggers_fired.append(t1)

        # Trigger 2
        t2 = _check_sector_coherence(sector, sector_tokens, ranking_snap, history)
        if t2:
            triggers_fired.append(t2)

        # Trigger 3
        t3 = _check_leader_move(sector, sector_tokens, ranking_snap)
        if t3:
            triggers_fired.append(t3)

        if not triggers_fired:
            continue

        activation = _combine_triggers(triggers_fired)
        if activation is None:
            continue

        _state.update(activation)
        _log_activation(activation)
        n_activated += 1

        prefix = "[SOMBRA]" if SHADOW_MODE else "[ACTIVO]"
        log.info(
            "%s Sector %s activado — nivel=%.2f  trigger=%s  tokens=%s  expires=%.1fh",
            prefix,
            activation.sector,
            activation.activation_level,
            activation.trigger_type,
            ",".join(activation.active_tokens[:5]),
            activation.time_remaining_h(),
        )

    return n_activated


# ─── Thread principal ─────────────────────────────────────────────────────────

def sector_detector_thread(
    state      : "object",    # LiveRankingState — acceso a s.ranking y s.lock
    stop_event : threading.Event,
) -> None:
    """
    Thread daemon del detector sectorial.
    Se lanza desde live_mode.py junto al resto de threads.

    Ciclo: cada CYCLE_SECONDS (600s = 10 min).
    Modo sombra: registra activaciones pero no bloquea ni aprueba trades.
    """
    log.info(
        "SectorDetector: iniciando (shadow=%s, ciclo=%ds)",
        SHADOW_MODE, CYCLE_SECONDS,
    )
    stop_event.wait(timeout=INITIAL_DELAY)

    history: Dict = {}   # estado interno para Trigger 2 (histórico de coherencia)

    while not stop_event.is_set():
        cycle_start = time.time()

        try:
            # Obtener snapshot del ranking actual
            with state.lock:
                ranking_snap = list(state.ranking)

            if ranking_snap:
                n = _run_detection_cycle(ranking_snap, history)
                active = _state.get_all()
                if active:
                    log.debug(
                        "SectorDetector: ciclo completado — %d nuevos, %d activos: %s",
                        n,
                        len(active),
                        ", ".join(
                            f"{s}({a.activation_level:.2f})"
                            for s, a in active.items()
                        ),
                    )
        except Exception as exc:
            log.warning("SectorDetector: error en ciclo — %s", exc)

        elapsed = time.time() - cycle_start
        stop_event.wait(timeout=max(0.0, CYCLE_SECONDS - elapsed))

    log.info("SectorDetector: thread terminado")
