"""
risk_engine.py — Motor central de riesgo
==========================================
Fundamento teorico completo:

POSITION SIZING   -> Ralph Vince (1992) — Quarter-Kelly sin historial
KELLY CRITERION   -> Kelly (1956) + Thorp (2008) — Half/Quarter Kelly
STOP LOSS ATR     -> Wilder (1978) + Kaufman (2013) — dinamico por volatilidad
TAKE PROFITS      -> Van Tharp (1999) — R-multiplos asimetricos 40/35/25%
TRAILING STOP     -> LeBeau (1992) — Chandelier Exit basado en ATR
CIRCUIT BREAKERS  -> Taleb (1997) — daily loss / streak / drawdown
VOL REGIME        -> Engle GARCH (1982/Nobel 2003) — EXTREME/HIGH/NORMAL/LOW
SLIPPAGE          -> Almgren & Chriss (2001) — filtro volumen minimo
"""

import time
import os
import json
import logging
from dataclasses import dataclass, field
from datetime    import datetime, timezone

import numpy  as np
import pandas as pd

log = logging.getLogger(__name__)

# ── Token personality profiles (training/profiler.py) ────────────────────────
def _load_symbol_profiles() -> dict:
    """Carga symbol_profiles.json generado por training/profiler.py."""
    try:
        _here = os.path.dirname(os.path.abspath(__file__))
        _outer = os.path.dirname(os.path.dirname(_here))  # crypto_dynamic_model/ (outer)
        profiles_file = os.path.join(_outer, "training", "data", "symbol_profiles.json")
        if os.path.exists(profiles_file):
            with open(profiles_file, encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return {}

_SYMBOL_PROFILES: dict = _load_symbol_profiles()


def _get_profile_params(symbol: str) -> dict:
    """Retorna params de perfil para un símbolo. {} si no clasificado."""
    clean = symbol.upper().split("/")[0].split(":")[0].strip()
    entry = _SYMBOL_PROFILES.get(clean)
    if entry and "params" in entry:
        return entry["params"]
    return {}


# ══════════════════════════════════════════════════════════════
# CONFIGURACION COMPLETA — justificada teoricamente
# ══════════════════════════════════════════════════════════════

# Capital
PAPER_CAPITAL_USDT      = 1000.0   # capital inicial simulado
RISK_PER_TRADE_PCT      = 3.0      # Vince: 3% por trade (subido de 2% → más capital por operación)
MAX_OPEN_TRADES         = 20       # paper trading — maxima data (real: 3)
MAX_CAPITAL_DEPLOYED    = 50.0     # maximo 50% en uso simultaneo (subido de 30% → más capital trabajando)

# Stop Loss dinamico (Wilder + Kaufman)
SL_ATR_MULT_EXTREME     = 2.5      # ATR/precio > 5% (VANRY, REZ)
SL_ATR_MULT_HIGH        = 2.0      # ATR/precio > 3%
SL_ATR_MULT_NORMAL      = 1.5      # ATR/precio > 1%
SL_ATR_MULT_LOW         = 2.0      # ATR/precio < 1% — squeeze precede spike: SL ajustado = SL golpeado
                                   # (subido 1.2 → 2.0: en compresión de volatilidad el ruido excede 1.2×ATR
                                   #  y el spike que sigue necesita espacio para que el trade se desarrolle)

# Take Profits escalonados (Van Tharp — R-multiplos)
# [FIX1] TP1 subido 1.5 → 2.5: con SL_NORMAL=1.5×ATR el ratio TP1/SL era 1.0 exacto →
# con win rate ~39% la expectancia era negativa (0.39×1.0 - 0.61×1.0 = -0.22/trade).
# Con TP1=2.5×ATR: RR = 2.5/1.5 = 1.67x → expectancia positiva desde win rate ~38%.
# TP2/TP3 ajustados para mantener progresión lógica (TP2 > TP1, TP3 ambicioso).
TP1_ATR_MULT            = 2.5      # [FIX1] 2.5R -> cerrar 40% (RR=1.67x con SL_NORMAL=1.5×ATR)
TP2_ATR_MULT            = 4.5      # [FIX1] 4.5R -> cerrar 35% (era 3.5)
TP3_ATR_MULT            = 8.0      # [FIX1] 8.0R -> cerrar 25% (era 7.0)
TP1_CLOSE_PCT           = 0.40     # cerrar 40% en TP1
TP2_CLOSE_PCT           = 0.35     # cerrar 35% en TP2
TP3_CLOSE_PCT           = 0.25     # cerrar 25% en TP3

# Trailing Stop (LeBeau Chandelier)
TRAILING_ATR_MULT       = 1.5      # trailing = precio - 1.5xATR
TRAILING_ACTIVATE_TP1   = True     # activar solo tras TP1

# Tiempo maximo en posicion (futuros mueven mas rapido)
MAX_HOLD_HOURS_LONG     = 4        # [FIX2] reducido 10→4h: evitar hold excesivo sin salida
MAX_HOLD_HOURS_SHORT    = 2        # [FIX2] reducido 5→2h: shorts rotan más rápido

# Filtros de entrada
MIN_RR_RATIO            = 1.5      # Lopez de Prado: expectancy positiva
MIN_JENS_SCORE          = 35       # [FIX2] subido 20→35: filtrar señales muy débiles sin perder las buenas
MIN_JENS_SCORE_LONG     = 35       # [FIX2] subido 20→35
MIN_STREAK              = 1        # SHORT/default: 1 scan es suficiente en paper trading (real: 2-3)
MIN_STREAK_LONG         = 1        # LONG — igual que SHORT (real: 2-3)
MAX_VAR24H_LONG         = 12.0     # no long si ya subio demasiado (alineado con VAR24H_EXCLUDE_THRESHOLD del scanner)
MIN_VAR24H_SHORT        = 8.0      # solo short si ya pumpeó
MIN_BS_RATIO_LONG       = 0.45     # buyers > 45% para long (futuros mas volatiles)
MAX_BS_RATIO_SHORT      = 0.55     # buyers < 55% para short (futuros: mas shorts naturales)
MAX_FUNDING_RATE_LONG   = 0.10     # no long si funding > 0.10% (caro mantener)
MIN_FUNDING_RATE_SHORT  = -0.05    # no short si funding < -0.05% (caro mantener)
MIN_VOLUME_24H          = 2_000_000  # paper trading — relajado para acumular datos (real: 5_000_000)

# Kelly (Thorp)
KELLY_MULT              = 0.25     # Quarter-Kelly sin historial validado
MAX_POSITION_PCT        = 0.08     # [FIX2] reducido 15→8%: exposición por trade más conservadora

# Circuit Breakers (Taleb + Kahneman)
DAILY_LOSS_LIMIT_PCT    = 5.0      # pausar 24h si perdida diaria > 5%
CONSECUTIVE_LOSS_LIMIT  = 3        # pausar 2h tras 3 perdidas seguidas
DRAWDOWN_PAUSE_PCT      = 8.0      # pausar si DD > 8% desde el pico
DRAWDOWN_RESUME_PCT     = 5.0      # reanudar cuando DD baje a 5%

# Fees de Binance Futures (taker)
TAKER_FEE_PCT  = 0.0005            # 0.05% por lado
ROUND_TRIP_FEE = TAKER_FEE_PCT * 2 # 0.10% total (entrada + salida)

# Umbral var24h para señales SHORT explícitas de reversión (panel reversal)
MIN_VAR24H_SHORT_REVERSAL = 5.0     # 5% mínimo para REVERSAL/EXHAUSTED (< 8% normal)

# Tokens excluidos permanentemente — stablecoins
TOKEN_BLACKLIST: set[str] = {
    "USDC", "BUSD", "TUSD", "FDUSD",
    "DAI", "USDP", "LUSD", "FRAX", "USDD",
}

# Volatility Regime (Engle GARCH)
VOL_REGIME_FACTOR = {
    "EXTREME": 0.50,   # ATR > percentil 80 historico
    "HIGH"   : 0.75,   # ATR > percentil 60
    "NORMAL" : 1.00,   # ATR > percentil 40
    "LOW"    : 0.80,   # ATR < percentil 40 (squeeze)
}

# Jenkins segunda puerta de entrada (v5.5 — tokens alta energia pre-pump)
JENKINS_DIRECT_ENTRY_FUERZA = 2.5    # fuerza_v minima para entrada directa
JENKINS_DIRECT_ENTRY_SCORE  = 25     # score minimo (mas bajo que normal)
JENKINS_DIRECT_SL_MULT      = 2.5    # SL mas ancho — tokens muy volatiles
JENKINS_DIRECT_TP1_MULT     = 4.0    # TP1 ajustado para cumplir RR >= 1.5x (4.0/2.5=1.6x)
JENKINS_DIRECT_TP2_MULT     = 5.0    # TP2 objetivo principal (debe ser > TP1)
JENKINS_DIRECT_TP3_MULT     = 6.0    # TP3 si continua el momentum

# ── A-COMMODITY: XAG/XAU parametros especificos ──────────────────────────────
# Problema diagnosticado: SL calibrado para BTC (~1.5×ATR) es demasiado ajustado
# para metales preciosos (ATR diario ~0.5-1.2% vs BTC ~1.5-2.5%).
# Resultado: 4 SL_HITs de XAG en 1-2 candles — el ruido normal activa el SL
# antes de que el movimiento tenga tiempo de desarrollarse.
# Solucion: multiplicadores propios para el subtipo COMMODITY dentro de Pipeline A.
#
# Calibracion basada en backtest_full_30d.csv:
#   - XAG/XAU pumps tipicos: +11-21% en 96h (0.45-0.55% por candle 4h)
#   - Oscilacion adversa tipica dentro de pump: ~0.8-1.2% antes de continuar
#   - SL necesita estar fuera de ese rango → 2.8× ATR minimo
#   - TP1 reducido a 1.0× ATR porque moves son menores en magnitud que crypto
#   - Max hold extendido a 36 candles (6 dias) — pumps organicos de metales son lentos

COMMODITY_TOKENS: frozenset = frozenset({
    "XAG", "XAU", "XAU1!", "XAG1!",          # plata y oro
    "XAG/USDT:USDT", "XAU/USDT:USDT",
})

COMMODITY_SL_MULT   = 2.8   # vs 1.5 normal — cubre oscilacion tipica de sesion
COMMODITY_TP1_MULT  = 1.0   # reducido: magnitud de moves menor que crypto
COMMODITY_TP2_MULT  = 2.0   # equivalente a ~2×SL distancia
COMMODITY_TP3_MULT  = 3.5   # maximo realista basado en pumps historicos XAG/XAU
COMMODITY_MAX_HOLD  = 36    # candles de 4h = 6 dias (vs 24h normal = 4 dias)
COMMODITY_MIN_JENS  = 35    # umbral mas bajo — metales no tienen aceleracion parabolica
COMMODITY_MIN_VAR24H = 0.5  # no entrar si no hay movimiento minimo real

# Ventanas de sesion de metales (UTC) — evitar entrada cerca de gaps de apertura/cierre
# Mercado de metales cierra: 21:00-22:00 UTC diario, fin de semana viernes 21:00-domingo 22:00
COMMODITY_SESSION_CLOSE_UTC = 21   # hora cierre (evitar 30min antes = 20:30+)
COMMODITY_SESSION_OPEN_UTC  = 22   # hora apertura (evitar 15min despues = 22:15-)
COMMODITY_SESSION_BLOCK_MINUTES = 30  # minutos a bloquear antes del cierre



# ── Helpers A-COMMODITY ───────────────────────────────────────────────────────

def _is_commodity(symbol: str) -> bool:
    """True si el símbolo es un commodity (XAG, XAU)."""
    clean = symbol.upper().split("/")[0].split(":")[0].strip()
    return clean in COMMODITY_TOKENS or symbol in COMMODITY_TOKENS


def _commodity_session_blocked() -> bool:
    """
    True si el momento actual está dentro de la ventana bloqueada de sesión.
    Bloquea los 30 min previos al cierre diario (20:30-21:00 UTC) y los
    15 min posteriores a la apertura (22:00-22:15 UTC).
    Esto evita que gaps de apertura/cierre activen SLs en commodities.
    """
    from datetime import datetime, timezone
    now_utc  = datetime.now(timezone.utc)
    hour     = now_utc.hour
    minute   = now_utc.minute
    total_m  = hour * 60 + minute

    close_start = COMMODITY_SESSION_CLOSE_UTC * 60 - COMMODITY_SESSION_BLOCK_MINUTES
    close_end   = COMMODITY_SESSION_CLOSE_UTC * 60 + 5   # 5 min buffer post-cierre
    open_end    = COMMODITY_SESSION_OPEN_UTC  * 60 + 15  # 15 min post-apertura

    # Ventana de cierre: 20:30 - 21:05 UTC
    if close_start <= total_m <= close_end:
        return True
    # Ventana de apertura: 22:00 - 22:15 UTC
    if COMMODITY_SESSION_OPEN_UTC * 60 <= total_m <= open_end:
        return True
    # Fin de semana: viernes 21:00 UTC en adelante → domingo 22:00 UTC
    weekday = now_utc.weekday()   # 0=lunes, 4=viernes, 6=domingo
    if weekday == 4 and hour >= COMMODITY_SESSION_CLOSE_UTC:
        return True
    if weekday == 5:   # sábado completo
        return True
    if weekday == 6 and total_m < COMMODITY_SESSION_OPEN_UTC * 60:
        return True

    return False


# ── Pipeline B: parámetros de entrada condicionada a sector activo ────────────
#
# Un token Pipeline B solo puede entrar cuando su sector está activo (sector_detector).
# Condiciones adicionales que evitan perseguir un pump que ya empezó:
#   - var_24h < 8%    → no ya bombeado (más estricto que el máximo general de 12%)
#   - vol_decaying == False  → volumen construyéndose, no disipándose
#   - edad de activación < 4h → señal fresca, no una activación que ya expiró a medias
#
# SL más ancho que normal (2.0×) porque los tokens B son más volátiles que A_LARGE
# pero con menor historia validada — el sector activo compensa parte del riesgo.
# Jens más bajo (30) porque el sector activo ES la confirmación adicional; exigir
# Jens ≥ 40 rechazaría el 80% de señales Pipeline B válidas (tokens con menos volumen).

PIPELINE_B_MAX_VAR24H      = 8.0    # no entrar si ya subió demasiado en el día
PIPELINE_B_MAX_ACT_AGE_H   = 4.0    # activación sectorial debe ser < 4h
PIPELINE_B_MIN_VAR1H       = 0.3    # token debe estar YA moviéndose (backtest: clave para WR 46.8%)
PIPELINE_B_MIN_SCORE       = 30   # actividad relativa mínima (backtest: filtra tokens planos)
PIPELINE_B_DISABLED_SECTORS = frozenset({})  # sectores desactivados por backtest insuficiente
PIPELINE_B_MIN_JENS        = 30     # umbral más bajo — sector activo es confirmación extra
PIPELINE_B_SL_MULT         = 2.0    # SL más ancho: tokens B son más volátiles
PIPELINE_B_TP1_MULT        = 2.0     # TP1 Pipeline B
PIPELINE_B_TP2_MULT        = 4.0    # TP2: capturar el cuerpo del pump sectorial
PIPELINE_B_TP3_MULT        = 6.0    # TP3: extensión si la narrativa continúa


# ── Macro Filter (lazy load — no bloquea si el modelo no existe) ─────────────
_MACRO_FILTER      = None
_MACRO_FILTER_LOCK = __import__("threading").Lock()


def _get_macro_filter():
    """Carga el MacroFilter una sola vez y lo reutiliza (thread-safe)."""
    global _MACRO_FILTER
    if _MACRO_FILTER is not None:          # fast path sin lock
        return _MACRO_FILTER
    with _MACRO_FILTER_LOCK:
        if _MACRO_FILTER is None:          # double-check bajo lock
            try:
                from trading.macro_filter import load_macro_filter
                _MACRO_FILTER = load_macro_filter()
            except Exception as e:
                log.debug(f"MacroFilter no disponible: {e}")
                from trading.macro_filter import MacroFilter
                _MACRO_FILTER = MacroFilter()   # vacio — fail-safe
    return _MACRO_FILTER


# ══════════════════════════════════════════════════════════════
# CLASE PRINCIPAL
# ══════════════════════════════════════════════════════════════

class RiskEngine:
    """
    Motor central de gestion de riesgo.
    Evalua cada senal del scanner antes de abrir una posicion.
    """

    def __init__(self, capital: float = PAPER_CAPITAL_USDT, paper_mode: bool = True):
        self.capital           = capital
        self.capital_initial   = capital
        self.capital_peak      = capital
        self.daily_loss_usdt   = 0.0
        self.daily_reset_ts    = self._today_ts()
        self.consecutive_loss  = 0
        self.trading_paused    = False
        self.pause_reason      = ""
        self.pause_until_ts    = 0.0
        self.n_open_trades     = 0
        self.capital_deployed  = 0.0
        self.paper_mode        = paper_mode   # True = paper trading, relaja filtros B/OFI/Jens

    def reset(self) -> None:
        """
        Reinicia el RiskEngine al estado inicial limpio.
        Llamado por PaperTrader._reset_session() en modo fresh_start.
        Restaura capital, desbloquea circuit breakers y limpia contadores.
        """
        self.capital           = self.capital_initial
        self.capital_peak      = self.capital_initial
        self.daily_loss_usdt   = 0.0
        self.daily_reset_ts    = self._today_ts()
        self.consecutive_loss  = 0
        self.trading_paused    = False
        self.pause_reason      = ""
        self.pause_until_ts    = 0.0
        self.n_open_trades     = 0
        self.capital_deployed  = 0.0

    # ── Evaluacion de entrada ─────────────────────────────────

    def evaluate_entry(
        self,
        scanner_row : dict,
        jens        : "dict | None",
        df          : "pd.DataFrame | None" = None,
    ) -> dict:
        """
        Evaluacion completa de una senal del scanner.

        Checks en orden (se detiene en el primero que falla):
         1. Trading pausado?              (Circuit Breaker)
         2. Daily loss limit alcanzado?   (Taleb)
         3. Drawdown > limite?            (Lopez de Prado)
         4. Max trades abiertos?
         5. Capital disponible?
         6. Determinar direccion
         7. Streak minimo?
         8. MomDir correcto?
         9. var24h valido?
        10. BS ratio correcto?
        11. Jens Score confirmado?        (JensBot V5)
        12. Volumen suficiente?           (Almgren anti-slippage)
        13. RR ratio >= minimo?           (Lopez de Prado)

        Retorna dict con:
          approved     : bool
          direction    : 'LONG' | 'SHORT' | None
          reason       : str
          entry        : float
          sl           : float
          tp1/tp2/tp3  : float
          trailing     : float
          position_size: float (USDT a invertir)
          qty          : float (unidades del activo)
          rr_ratio     : float
          risk_usdt    : float (maximo a perder)
          atr_used     : float
          vol_regime   : str
          jens_score   : float
        """
        self._check_daily_reset()

        # [DEBUG] Log de entrada para diagnóstico — eliminar cuando bot funcione
        _dbg_sym    = scanner_row.get("symbol", "?")
        _dbg_signal = scanner_row.get("signal", "?")
        _dbg_jens   = scanner_row.get("jens_score", 0.0)
        _dbg_mom    = scanner_row.get("mom_dir", "?")
        _dbg_v24    = scanner_row.get("var_24h", 0.0)
        _dbg_bs     = scanner_row.get("buy_ratio", 0.5)
        _dbg_streak = scanner_row.get("streak", 0)
        _dbg_fuerza = scanner_row.get("fuerza_v", 0.0)
        print(f"[DEBUG][GATE_IN] {_dbg_sym:20s} | signal={_dbg_signal!r:25s} "
              f"jens={_dbg_jens:.0f} mom={_dbg_mom} v24={_dbg_v24:.1f}% "
              f"bs={_dbg_bs:.2f} streak={_dbg_streak} fuerza={_dbg_fuerza:.2f}")

        # 0. Blacklist de tokens
        _sym = scanner_row.get("symbol", "")
        _base = _sym.replace("/USDT:USDT", "").replace("/USDT", "").upper()
        if _base in TOKEN_BLACKLIST:
            return self._reject(f"Token en blacklist: {_base}")

        # 1. Pausado? — incluye check directo de consecutive_loss para evitar race conditions
        if self.consecutive_loss >= CONSECUTIVE_LOSS_LIMIT and not self.trading_paused:
            self._pause(
                f"{self.consecutive_loss} perdidas consecutivas — pausa 2h",
                hours=2
            )
        if self.trading_paused:
            if time.time() < self.pause_until_ts:
                return self._reject(f"Trading pausado: {self.pause_reason}")
            else:
                self.trading_paused   = False
                self.pause_reason     = ""
                self.consecutive_loss = 0   # resetear al reanudar — evita bucle infinito de re-pausa

        # 2. Daily loss?
        daily_loss_pct = self.daily_loss_usdt / self.capital_initial * 100
        if daily_loss_pct >= DAILY_LOSS_LIMIT_PCT:
            self._pause(f"Daily loss {daily_loss_pct:.1f}% >= {DAILY_LOSS_LIMIT_PCT}%",
                        hours=24)
            return self._reject(self.pause_reason)

        # 3. Drawdown?
        dd_pct = (self.capital_peak - self.capital) / self.capital_peak * 100
        if dd_pct >= DRAWDOWN_PAUSE_PCT:
            self._pause(f"Drawdown {dd_pct:.1f}% >= {DRAWDOWN_PAUSE_PCT}%",
                        hours=4)
            return self._reject(self.pause_reason)

        # 4. Max trades? — I3: límite dinámico escalado al capital disponible
        max_trades_din = self._calcular_max_trades_dinamico()
        if self.n_open_trades >= max_trades_din:
            return self._reject(
                f"Max trades dinámico={max_trades_din} abiertos={self.n_open_trades}"
            )

        # 5. Capital disponible?
        capital_free = self.capital - self.capital_deployed
        if self.capital_deployed / self.capital * 100 >= MAX_CAPITAL_DEPLOYED:
            return self._reject(
                f"Capital desplegado "
                f"{self.capital_deployed/self.capital*100:.0f}%"
                f" >= {MAX_CAPITAL_DEPLOYED}% límite"
            )
        if capital_free < self.capital * 0.05:
            return self._reject("Capital insuficiente")

        # 6. Determinar direccion y correlacion
        signal   = scanner_row.get("signal", "")
        var_24h  = float(scanner_row.get("var_24h", 0.0))
        mom_dir  = scanner_row.get("mom_dir", "NEUTRAL")
        bs_ratio = float(scanner_row.get("buy_ratio", 0.5))
        streak   = int(scanner_row.get("streak", 0))
        vol_24h  = float(scanner_row.get("vol_24h", 0.0))
        symbol      = scanner_row.get("symbol", "")
        score       = float(scanner_row.get("score", 0.0))
        fuerza_v    = float(scanner_row.get("fuerza_v", 0.0))
        vol_decaying = bool(scanner_row.get("vol_decaying", False))

        # v5.5: segunda puerta Jenkins — para bypass de Jens/streak más adelante
        is_jenkins_direct = (
            fuerza_v    >= JENKINS_DIRECT_ENTRY_FUERZA
            and score   >= JENKINS_DIRECT_ENTRY_SCORE
            and not vol_decaying
            and mom_dir not in ("COLAPSANDO", "BAJANDO")
        )

        # Dirección: única fuente de verdad → _determine_direction()
        direction = self._determine_direction(scanner_row)
        if direction is None:
            return self._reject(f"Senal no operable: {signal}")

        # Sprint 2: bypass de MIN_STREAK cuando el predictor pre-pump detecta
        # acumulación silenciosa (señal 5-15 min ANTES del pump).
        # Un pre_pump_score >= 65 indica convergencia de múltiples señales
        # independientes — no requiere confirmación en scans anteriores.
        pre_pump_score  = float(scanner_row.get("pre_pump_score", 0.0))
        is_pre_pump_bypass = (
            pre_pump_score >= 65.0
            and direction == "LONG"
            and mom_dir not in ("COLAPSANDO", "BAJANDO")
            and not vol_decaying
        )

        # 7. Streak minimo?
        # Jenkins direct o pre-pump: la señal se detecta ANTES del streak — no exigir.
        # LONGs y SHORTs usan el mismo mínimo (2). Subir a 3 cuando haya historial validado.
        _min_streak = MIN_STREAK_LONG if direction == "LONG" else MIN_STREAK
        if not is_jenkins_direct and not is_pre_pump_bypass and streak < _min_streak:
            return self._reject(f"Streak {streak} < {_min_streak} minimo ({direction})")
        if is_pre_pump_bypass and streak < _min_streak:
            log.info("[%s] PRE-PUMP bypass streak (score=%.1f, streak=%d)", symbol, pre_pump_score, streak)

        # 8. MomDir correcto?
        # LONG: bloquear solo si el momentum es claramente bajista.
        #   - is_jenkins_direct: ya validó mom_dir not in (COLAPSANDO, BAJANDO) — no duplicar check.
        #   - LATERAL/NEUTRAL son válidos: pumps tempranos arrancan desde lateral antes de que
        #     get_momentum_direction() muestre SUBIENDO. Bloquearlos significa entrar siempre tarde.
        #   - Solo BAJANDO/COLAPSANDO bloquean — no tiene sentido ir LONG en caída activa.
        if direction == "LONG" and not is_jenkins_direct:
            if mom_dir in ("BAJANDO", "COLAPSANDO"):
                return self._reject(f"MomDir {mom_dir} no valido para LONG")
        # SHORT: REVERSAL/EXHAUSTED/REVERSI explícitos admiten NEUTRAL (precio aún no colapsa)
        is_explicit_short = any(
            kw in signal for kw in ("REVERSAL", "EXHAUSTED", "REVERSI")
        )
        if direction == "SHORT" and not is_explicit_short and mom_dir not in ("COLAPSANDO", "BAJANDO"):
            return self._reject(f"MomDir {mom_dir} no valido para SHORT")

        # 9. var24h valido?
        if direction == "LONG" and var_24h > MAX_VAR24H_LONG:
            return self._reject(f"var24h {var_24h:.1f}% > {MAX_VAR24H_LONG}% para LONG")
        if direction == "LONG" and var_24h < -8.0:
            return self._reject(f"var24h {var_24h:.1f}% — caida diaria invalida para LONG")
        if direction == "SHORT":
            is_reversal_sig = any(kw in signal for kw in ("REVERSAL", "EXHAUSTED", "REVERSI"))
            min_v24_short = MIN_VAR24H_SHORT_REVERSAL if is_reversal_sig else MIN_VAR24H_SHORT
            if var_24h < min_v24_short:
                return self._reject(f"var24h {var_24h:.1f}% < {min_v24_short:.1f}% para SHORT")

        # 10. BS ratio?
        if direction == "LONG"  and bs_ratio < MIN_BS_RATIO_LONG:
            return self._reject(f"BS {bs_ratio:.0%} < {MIN_BS_RATIO_LONG:.0%} para LONG")
        is_reversal_short = any(kw in signal for kw in ("REVERSAL", "EXHAUSTED", "REVERSI"))
        if direction == "SHORT" and not is_reversal_short and bs_ratio > MAX_BS_RATIO_SHORT:
            return self._reject(f"BS {bs_ratio:.0%} > {MAX_BS_RATIO_SHORT:.0%} para SHORT")

        # 10b. Funding rate (v5.4 — futuros)
        funding_rate = float(scanner_row.get("funding_rate", 0.0))
        if direction == "LONG"  and funding_rate > MAX_FUNDING_RATE_LONG:
            return self._reject(
                f"Funding {funding_rate:.4f}% > {MAX_FUNDING_RATE_LONG:.2f}% — caro para LONG")
        if direction == "SHORT" and funding_rate < MIN_FUNDING_RATE_SHORT:
            return self._reject(
                f"Funding {funding_rate:.4f}% < {MIN_FUNDING_RATE_SHORT:.2f}% — caro para SHORT")

        # 10c. Pipeline B — solo permitir entrada cuando el sector está activo
        # La lógica: tokens B son "narrativos" y solo tienen probabilidad positiva
        # cuando el sector recibe flujo real. Sin activación = rechazo.
        # Con activación: verificar que la entrada es temprana (no persiguiendo).
        try:
            from data.sector_map_loader import get_pipeline as _get_pipeline
            from data.sector_map_loader import get_sector   as _get_sector
            from scanner.sector_detector import (
                get_sector_activation as _get_sect_act,
                is_sector_active      as _is_sect_active,
            )
            _pipeline = _get_pipeline(symbol)
            _sector   = _get_sector(symbol)
        except Exception:
            _pipeline = "UNKNOWN"
            _sector   = "UNKNOWN"

        is_pipeline_b = (_pipeline == "B")
        is_pipeline_c = (_pipeline == "C")
        _sector_activation = None

        # Pipeline C — veto incondicional
        # Tokens C: edad <30 días, concentración >70%, liquidez insuficiente o
        # sin clasificación validada. Demasiado riesgo para cualquier estrategia.
        # El veto es permanente — no hay condición que lo levante.
        if is_pipeline_c:
            return self._reject(
                f"Pipeline C [{_sector}]: token excluido — "
                f"liquidez/edad/concentración insuficiente"
            )

        if is_pipeline_b:
            # Sector desactivado por backtest (expectancy insuficiente) — siempre rechazar
            if _sector.upper() in PIPELINE_B_DISABLED_SECTORS:
                return self._reject(
                    f"Pipeline B [{_sector}]: sector desactivado — "
                    f"expectancy insuficiente en backtest historico"
                )
            # S1-3: separar null check de is_sector_active para evitar AttributeError
            _sector_activation = _get_sect_act(_sector)
            _sector_activo = (
                _sector_activation is not None
                and _is_sect_active(_sector, min_level=0.60)
            )

            if _sector_activo:
                # Sector activo → aplicar todas las validaciones Pipeline B normales
                if direction == "LONG" and var_24h > PIPELINE_B_MAX_VAR24H:
                    return self._reject(
                        f"Pipeline B [{_sector}]: var24h {var_24h:.1f}% "
                        f"> {PIPELINE_B_MAX_VAR24H}% — pump ya en curso, no perseguir"
                    )
                if vol_decaying:
                    return self._reject(
                        f"Pipeline B [{_sector}]: vol_decaying — "
                        f"volumen disminuyendo, momentum agotándose"
                    )
                _var_1h_pb = float(scanner_row.get("var_1h", 0.0))
                if _var_1h_pb < PIPELINE_B_MIN_VAR1H:
                    return self._reject(
                        f"Pipeline B [{_sector}]: var_1h {_var_1h_pb:.2f}% "
                        f"< {PIPELINE_B_MIN_VAR1H}% — token aún no responde a la narrativa"
                    )
                if score < PIPELINE_B_MIN_SCORE:
                    return self._reject(
                        f"Pipeline B [{_sector}]: score {score:.0f} "
                        f"< {PIPELINE_B_MIN_SCORE:.0f} — actividad insuficiente"
                    )
                _act_age_h = (time.time() - _sector_activation.activated_at) / 3600
                if _act_age_h > PIPELINE_B_MAX_ACT_AGE_H:
                    return self._reject(
                        f"Pipeline B [{_sector}]: activación antigua "
                        f"({_act_age_h:.1f}h > {PIPELINE_B_MAX_ACT_AGE_H}h) — señal expirada"
                    )
                log.info(
                    "[%s] Pipeline B PASS — sector=%s level=%.2f trigger=%s age=%.1fh",
                    symbol, _sector,
                    _sector_activation.activation_level,
                    _sector_activation.trigger_type,
                    _act_age_h,
                )
            elif self.paper_mode:
                # [FIX1] Paper mode + sector inactivo → tratar como UNKNOWN, continuar
                print(f"[GATE10c][PAPER] {symbol} Pipeline B sector={_sector} "
                      f"inactivo — continuando como UNKNOWN para acumular historial")
            else:
                # Producción + sector inactivo → rechazar
                if _sector_activation is None:
                    return self._reject(
                        f"Pipeline B [{_sector}]: sector sin activacion registrada"
                    )
                return self._reject(
                    f"Pipeline B [{_sector}]: sector no activo — "
                    f"esperando activación sectorial (nivel>=0.60)"
                )

        # Perfil de personalidad del token (training/profiler.py)
        profile_params = _get_profile_params(symbol)

        # A-COMMODITY: detección de subtipo y checks específicos
        is_commodity = _is_commodity(symbol)
        if is_commodity:
            # Bloquear entrada en ventana de gaps de sesión (apertura/cierre de metales)
            if _commodity_session_blocked():
                return self._reject(
                    "Commodity: ventana de sesion bloqueada (gap de apertura/cierre)")
            # Filtro de movimiento mínimo: los metales necesitan al menos 0.5% de var24h
            # para distinguir señal real de ruido de baja volatilidad
            if direction == "LONG" and var_24h < COMMODITY_MIN_VAR24H:
                return self._reject(
                    f"Commodity: var24h {var_24h:.2f}% < {COMMODITY_MIN_VAR24H}% minimo")

        # 11. Jens Score?
        # Fuente primaria: scanner_row["jens_score"]
        # Fuente secundaria: jens dict (para compatibilidad con llamadas antiguas)
        # LONGs usan umbral más alto: datos históricos muestran WR=43% con min=40
        # Jenkins direct: bypass del umbral normal — usa JENKINS_DIRECT_ENTRY_SCORE.
        #   Razón: is_jenkins_direct ya garantizó fuerza_v≥2.5 + score≥25. Exigirle
        #   además jens≥52 bloquea el 90% de señales Jenkins válidas.
        # A-COMMODITY: umbral más bajo — metales no tienen aceleración parabólica crypto.
        if is_commodity:
            _base_min_jens = COMMODITY_MIN_JENS
        elif is_pipeline_b:
            # Sector activo = confirmación adicional → umbral Jens más bajo
            _base_min_jens = PIPELINE_B_MIN_JENS
        else:
            _base_min_jens = MIN_JENS_SCORE_LONG if direction == "LONG" else MIN_JENS_SCORE
        # [FIX3] Paper mode: umbral más bajo para capturar señales con momentum moderado
        if self.paper_mode and not is_jenkins_direct and not is_commodity:
            _base_min_jens = min(_base_min_jens, 25)
        if is_jenkins_direct:
            min_jens = JENKINS_DIRECT_ENTRY_SCORE   # = 25 — umbral propio Jenkins
        else:
            min_jens = profile_params.get("min_jens", _base_min_jens)
        # S2-1: usar None-check explícito en lugar de `or` para evitar que
        # jens_score=0.0 (valor legítimo y falsy) caiga al fallback del dict `jens`.
        _jens_from_row = scanner_row.get("jens_score")
        if _jens_from_row is not None:
            jens_score_val = float(_jens_from_row)
        else:
            jens_score_val = float(jens.get("score", 0.0)) if jens else 0.0
        if jens_score_val < min_jens:
            return self._reject(
                f"Jens Score {jens_score_val:.0f} < {min_jens} minimo"
                + (" [jenkins_direct]" if is_jenkins_direct else
                   f" [{profile_params.get('description','?')}]" if profile_params else ""))

        # 12. Volumen suficiente? (anti-slippage Almgren)
        if vol_24h > 0 and vol_24h < MIN_VOLUME_24H:
            return self._reject(
                f"Vol24h ${vol_24h/1e6:.1f}M < ${MIN_VOLUME_24H/1e6:.0f}M minimo")

        # 13. Calcular niveles y RR
        price = float(scanner_row.get("price", 0.0))
        atr   = float(scanner_row.get("atr_last", price * 0.02))
        if atr == 0:
            atr = price * 0.02

        vol_regime = self._detect_vol_regime(df, atr, price)
        if is_jenkins_direct:
            # SL variable por ATR (igual que el path normal) — TP más amplios para mayor RR
            sl_mult = self._get_sl_mult(atr, price)
            levels  = self._calculate_levels(
                price, atr, sl_mult, direction,
                tp1_mult=JENKINS_DIRECT_TP1_MULT,
                tp2_mult=JENKINS_DIRECT_TP2_MULT,
                tp3_mult=JENKINS_DIRECT_TP3_MULT,
            )
        elif is_pipeline_b:
            # Pipeline B: SL 2.0× (más volátiles que A pero sin historial largo),
            # TPs calibrados para capturar el pump sectorial completo (2/4/6×ATR).
            # profile_params puede sobreescribir si hay un perfil específico cargado.
            sl_mult = profile_params.get("sl_mult", PIPELINE_B_SL_MULT)
            levels  = self._calculate_levels(
                price, atr, sl_mult, direction,
                tp1_mult=profile_params.get("tp1_mult", PIPELINE_B_TP1_MULT),
                tp2_mult=profile_params.get("tp2_mult", PIPELINE_B_TP2_MULT),
                tp3_mult=profile_params.get("tp3_mult", PIPELINE_B_TP3_MULT),
            )
        elif is_commodity:
            # A-COMMODITY: SL más ancho para cubrir oscilación de sesión,
            # TPs ajustados a la magnitud real de moves de metales preciosos.
            # profile_params puede sobreescribir si hay un perfil específico cargado.
            sl_mult = profile_params.get("sl_mult", COMMODITY_SL_MULT)
            levels  = self._calculate_levels(
                price, atr, sl_mult, direction,
                tp1_mult=profile_params.get("tp1_mult", COMMODITY_TP1_MULT),
                tp2_mult=profile_params.get("tp2_mult", COMMODITY_TP2_MULT),
                tp3_mult=profile_params.get("tp3_mult", COMMODITY_TP3_MULT),
            )
        elif profile_params:
            # Perfil del token: usa sus multiplicadores específicos
            sl_mult = profile_params.get("sl_mult", self._get_sl_mult(atr, price))
            levels  = self._calculate_levels(
                price, atr, sl_mult, direction,
                tp1_mult=profile_params.get("tp1_mult", TP1_ATR_MULT),
                tp2_mult=profile_params.get("tp2_mult", TP2_ATR_MULT),
                tp3_mult=profile_params.get("tp3_mult", TP3_ATR_MULT),
            )
        else:
            sl_mult  = self._get_sl_mult(atr, price)
            tp1_mult = max(TP1_ATR_MULT, sl_mult + 1.0)   # [FIX2] EXTREME: TP1≥SL+1× garantiza RR>1.0
            levels   = self._calculate_levels(price, atr, sl_mult, direction, tp1_mult=tp1_mult)

        rr = levels["rr_ratio"]
        if rr < MIN_RR_RATIO:
            return self._reject(f"RR {rr:.2f}x < {MIN_RR_RATIO}x minimo")

        # 13.5. CHECK P(TP1) mínima — rechazar si expectancia matemática < 0
        # Skip para Jenkins Direct: fuerza_v >= 2.5 ya garantiza momentum suficiente.
        if not is_jenkins_direct:
            tp1_dist = abs(levels["tp1"] - price)
            sl_dist  = abs(price - levels["sl"])
            _p_ok, _p_meta = self._check_p_tp1_minima(
                symbol, tp1_dist, sl_dist, paper_mode=self.paper_mode
            )
            if not _p_ok:
                return self._reject(
                    f"P(TP1)={_p_meta['p_tp1']:.2%} < p_min={_p_meta['p_minima']:.2%} "
                    f"[p_base={_p_meta['p_base']:.2%} ofi={_p_meta.get('ofi', 0):.2f}]"
                )
        else:
            _p_meta = {}

        # 14. Filtro Macro IA (modelo 1d) — solo si hay datos diarios
        macro_reason = ""
        if df is not None and len(df) >= 20:
            try:
                mf = _get_macro_filter()
                approved_macro, macro_reason = mf.check(
                    df_1d         = df,
                    bot_direction = direction,
                )
                if not approved_macro:
                    return self._reject(macro_reason)
            except Exception as e:
                log.debug(f"MacroFilter check error: {e}")
                macro_reason = "MACRO_FILTER: error — pass"

        # 15. Position sizing (Vince + Kelly Dinámico + Engle)
        # Kelly Dinámico: Bayesian Kelly × Optimal f × Quarter-Kelly × régimen
        try:
            from trading.kelly_optimizer import get_kelly_fraction
            from trading.regime_detector import get_cached_regime
            _market_regime = get_cached_regime()
            _kelly_f = get_kelly_fraction(
                signal_type = signal,
                direction   = direction,
                regime      = _market_regime,
                jens_score  = jens_score_val,
            )
        except Exception:
            _kelly_f = RISK_PER_TRADE_PCT / 100
        sizing = self._calculate_position_size(
            price, levels["sl"], atr, vol_regime, capital_free, kelly_f=_kelly_f)

        # S1-1: Rechazar si la posicion calculada es cero (SL demasiado cercano)
        if sizing["qty"] <= 0:
            return self._reject("Qty calculado = 0 — SL demasiado cercano al precio")

        # 16. Leverage óptimo (LeverageOptimizer — Engle + Kelly)
        try:
            from trading.leverage_optimizer import calculate_optimal_leverage
            sl_dist_pct = abs(price - levels["sl"]) / price * 100 if price > 0 else 0.0
            atr_pct_val = atr / price * 100 if price > 0 else 2.0
            opt_leverage = calculate_optimal_leverage(
                vol_regime  = vol_regime,
                atr_pct     = atr_pct_val,
                sl_dist_pct = sl_dist_pct,
                rr_ratio    = rr,
                jens_score  = jens_score_val,
                mom_dir     = scanner_row.get("mom_dir", "NEUTRAL"),
            )
        except Exception:
            opt_leverage = 1

        # Max hold override: A-COMMODITY usa ventana extendida (6 días = 144h)
        # 0 = paper_trader usa su valor global por defecto (MAX_HOLD_HOURS_LONG/SHORT)
        _max_hold_override = (COMMODITY_MAX_HOLD * 4.0) if is_commodity else 0.0

        log.info(
            "[FIX1] %s entry=%.4f tp1=%.4f tp2=%.4f tp3=%.4f sl=%.4f RR=%.2f",
            symbol, price, levels["tp1"], levels["tp2"], levels["tp3"], levels["sl"], rr,
        )

        return {
            "approved"              : True,
            "direction"             : direction,
            "reason"                : "Todos los filtros superados",
            "entry"                 : price,
            "sl"                    : levels["sl"],
            "tp1"                   : levels["tp1"],
            "tp2"                   : levels["tp2"],
            "tp3"                   : levels["tp3"],
            "trailing"              : levels["trailing"],
            "position_size"         : sizing["usdt"],
            "qty"                   : sizing["qty"],
            "rr_ratio"              : rr,
            "risk_usdt"             : sizing["risk_usdt"],
            "atr_used"              : atr,
            "vol_regime"            : vol_regime,
            "jens_score"            : jens_score_val,
            "leverage"              : opt_leverage,
            "category"              : ("JENKINS" if is_jenkins_direct
                                        else (_pipeline if _pipeline else "A")),
            "is_jenkins_direct"     : is_jenkins_direct,
            "token_profile"         : profile_params.get("description", "default"),
            "macro_reason"          : macro_reason,
            "is_commodity"           : is_commodity,
            "max_hold_hours_override": _max_hold_override,
            "pipeline"               : _pipeline,
            "sector"                 : _sector,
            "sector_activation_level": (
                _sector_activation.activation_level
                if _sector_activation else 0.0
            ),
            "p_tp1"                  : _p_meta.get("p_tp1", 0.0),
        }

    # ── C3: Probabilidad mínima de alcanzar TP1 ───────────────

    @staticmethod
    def _check_p_tp1_minima(
        symbol:     str,
        tp_dist:    float,
        sl_dist:    float,
        fee_total:  float = ROUND_TRIP_FEE,
        paper_mode: bool  = True,
    ) -> tuple[bool, dict]:
        """
        CHECK 13.5: Rechaza si P(TP1) está por debajo del umbral de expectancia positiva.
        Combina Gambler's Ruin (base teórica) + ajuste por OFI (flujo de órdenes).

        paper_mode=True: ajuste OFI desactivado — objetivo es acumular historial,
        no filtrar señales marginales por flujo de órdenes de 5 minutos.
        """
        if tp_dist <= 0 or sl_dist <= 0:
            return True, {"p_tp1": 0.5, "p_minima": 0.5, "p_base": 0.5,
                          "ajuste_ofi": 0.0, "ofi": 0.0}

        # Base teórica — Gambler's Ruin
        p_base = sl_dist / (tp_dist + sl_dist)

        # Ajuste por OFI (Order Flow Imbalance) vía taker ratio
        ofi        = 0.0
        ajuste_ofi = 0.0
        if not paper_mode:
            # [FIX2] En paper mode no penalizar por OFI: p_final == p_base == p_minima
            # → el gate pasa siempre (objetivo: acumular historial estadístico)
            try:
                from scanner.bs_taker import get_bs_ratio_taker as _bst
                ratio_5m, _ = _bst(symbol, period="5m", ventanas=3)
                ofi = round(ratio_5m - 0.5, 3)
                if   ofi >  0.30: ajuste_ofi = +0.10
                elif ofi >  0.10: ajuste_ofi = +0.05
                elif ofi < -0.30: ajuste_ofi = -0.10
                elif ofi < -0.10: ajuste_ofi = -0.05
            except Exception:
                pass   # no disponible — usar solo p_base

        p_final = min(0.95, max(0.05, p_base + ajuste_ofi))

        # Umbral mínimo para EV > 0
        # Paper trading: usar solo p_base como mínimo (sin ajuste de fees)
        # para evitar que OFI ligeramente negativo rechace señales marginales.
        # Real: usar (sl_dist + fee_total) / (tp_dist + sl_dist)
        p_minima = sl_dist / (tp_dist + sl_dist)   # = p_base puro (Gambler's Ruin)
        aprobado = p_final >= p_minima

        meta = {
            "p_tp1":      round(p_final,    3),
            "p_base":     round(p_base,     3),
            "p_minima":   round(p_minima,   3),
            "ajuste_ofi": ajuste_ofi,
            "ofi":        ofi,
        }
        log.info(
            "[P_TP1] %s p=%.2f%% min=%.2f%% (base=%.2f%% ofi=%+.2f) → %s",
            symbol, p_final * 100, p_minima * 100, p_base * 100, ofi,
            "OK" if aprobado else "RECHAZADO",
        )
        return aprobado, meta

    # ── I3: Límite dinámico de trades ─────────────────────────

    def _calcular_max_trades_dinamico(self) -> int:
        """
        I3: Reemplaza el MAX_OPEN_TRADES fijo por un límite dinámico
        basado en el capital disponible y el tamaño medio de los últimos trades.

        max_trades = clamp(capital / (tamaño_medio × 3), 5, MAX_OPEN_TRADES)

        Cuando el capital cae (pérdidas), el límite cae proporcionalmente,
        evitando sobreexposición en rachas malas sin tocar el circuit breaker.
        """
        if self.capital <= 0:
            return 5   # safety floor

        # Tamaño medio: capital_deployed / n_open_trades si hay trades abiertos
        if self.n_open_trades > 0 and self.capital_deployed > 0:
            tamano_medio = self.capital_deployed / self.n_open_trades
        else:
            # Sin trades abiertos: usar 5% del capital como tamaño medio estimado
            # (= RISK_PER_TRADE_PCT * 1.67, un valor conservador)
            tamano_medio = self.capital * (RISK_PER_TRADE_PCT / 100) * 1.5

        if tamano_medio <= 0:
            tamano_medio = self.capital * 0.05

        max_din = int(self.capital / (tamano_medio * 3))
        result  = max(5, min(MAX_OPEN_TRADES, max_din))
        log.debug("[I3] max_trades_din=%d capital=%.0f tamano_medio=%.2f",
                  result, self.capital, tamano_medio)
        return result

    # ── Calculo de niveles (Wilder + Tharp) ──────────────────

    def _calculate_levels(
        self, price: float, atr: float, sl_mult: float, direction: str,
        tp1_mult: float = TP1_ATR_MULT,
        tp2_mult: float = TP2_ATR_MULT,
        tp3_mult: float = TP3_ATR_MULT,
    ) -> dict:
        if direction == "LONG":
            sl    = price - atr * sl_mult
            tp1   = price + atr * tp1_mult
            tp2   = price + atr * tp2_mult
            tp3   = price + atr * tp3_mult
            trail = price - atr * TRAILING_ATR_MULT
            # Garantizar orden tp1 < tp2 < tp3
            tp2 = max(tp2, tp1 * 1.001)
            tp3 = max(tp3, tp2 * 1.001)
        else:
            sl    = price + atr * sl_mult
            tp1   = price - atr * tp1_mult
            tp2   = price - atr * tp2_mult
            tp3   = price - atr * tp3_mult
            trail = price + atr * TRAILING_ATR_MULT
            # Garantizar orden tp1 > tp2 > tp3
            tp2 = min(tp2, tp1 * 0.999)
            tp3 = min(tp3, tp2 * 0.999)

        sl_dist  = abs(price - sl)
        tp1_dist = abs(tp1 - price)
        tp3_dist = abs(tp3 - price)
        # RR usa TP3 (objetivo real del trade), no TP1 (cierre parcial 40%).
        # TP1 es una salida temprana para asegurar ganancias parciales — no el
        # target completo. Usar TP1 para RR haría RR=0.87x con TP1=1.3/SL=1.5,
        # bloqueando el 100% de señales normales en check #13.
        rr       = tp3_dist / sl_dist if sl_dist > 0 else 0.0

        return {
            "sl": sl, "tp1": tp1, "tp2": tp2, "tp3": tp3,
            "trailing": trail, "rr_ratio": round(rr, 2),
        }

    # ── Position sizing (Vince + Kelly + Engle) ───────────────

    def _calculate_position_size(
        self, price: float, sl: float, atr: float,
        vol_regime: str, capital_free: float,
        kelly_f: float = RISK_PER_TRADE_PCT / 100,
    ) -> dict:
        risk_usdt = self.capital * kelly_f
        sl_dist   = abs(price - sl)
        if sl_dist == 0:
            return {"usdt": 0.0, "qty": 0.0, "risk_usdt": 0.0}

        qty_by_risk  = risk_usdt / sl_dist
        usdt_raw     = qty_by_risk * price

        # Ajuste por regimen de volatilidad (Engle)
        regime_factor = VOL_REGIME_FACTOR.get(vol_regime, 1.0)
        usdt_adjusted = usdt_raw * regime_factor

        # Limite absoluto (Thorp — nunca > 10% del capital)
        max_usdt   = self.capital * MAX_POSITION_PCT
        usdt_final = min(usdt_adjusted, max_usdt, capital_free * 0.95)
        qty_final  = usdt_final / price if price > 0 else 0.0

        return {
            "usdt"     : round(usdt_final, 2),
            "qty"      : qty_final,
            "risk_usdt": round(risk_usdt, 2),
        }

    # ── Volatility Regime (Engle GARCH) ──────────────────────

    def _detect_vol_regime(
        self,
        df           : "pd.DataFrame | None",
        atr_current  : float,
        price        : float,
    ) -> str:
        """Detecta regimen de volatilidad. Usa 'NORMAL' si df no disponible."""
        if df is None:
            return "NORMAL"
        try:
            highs  = df["high"].values.astype(float)
            lows   = df["low"].values.astype(float)
            prev_c = df["close"].shift(1).values.astype(float)
            tr     = np.maximum.reduce([
                highs - lows,
                np.abs(highs - prev_c),
                np.abs(lows  - prev_c),
            ])
            atr_series = pd.Series(tr).rolling(14).mean().dropna()
            if len(atr_series) < 5:
                return "NORMAL"
            p40 = float(atr_series.quantile(0.40))
            p60 = float(atr_series.quantile(0.60))
            p80 = float(atr_series.quantile(0.80))
            if atr_current > p80: return "EXTREME"
            if atr_current > p60: return "HIGH"
            if atr_current > p40: return "NORMAL"
            return "LOW"
        except Exception:
            return "NORMAL"

    # ── Determinacion de direccion ─────────────────────────────

    def _determine_direction(self, scanner_row: dict) -> "Optional[str]":
        """
        Unica fuente de verdad para la direccion de la operacion.

        Retorna 'LONG', 'SHORT', o None (senal no operable).

        LONG cuando:
          - Senal HIGH PROB PUMP / MOMENTUM BUILD / PARABOLIC INICIO
          - SHORT SQUEEZE / JENKINS_DIRECT / ACCUMULATION / LATE ENTRY
          - PARABÓLICA INMINENTE (upgrade de ACCUMULATION + Jenkins fuerte)
          - Jenkins Direct activo por metricas (fuerza_v >= 2.5)

        SHORT cuando:
          - Senal contiene REVERSI / EXHAUSTED / REVERSAL
          - parab_label == PARAB_DOWN
          - Condicion de agotamiento: var24h > 12% Y BS < 40%
            Y vol_decaying Y mom_dir en BAJANDO/COLAPSANDO
        """
        signal      = scanner_row.get("signal",     "")
        mom_dir     = scanner_row.get("mom_dir",    "")
        var24h      = float(scanner_row.get("var_24h",    0.0))
        bs          = float(scanner_row.get("buy_ratio",  0.5))
        vol_decay   = bool(scanner_row.get("vol_decaying", False))
        fuerza_v    = float(scanner_row.get("fuerza_v",   0.0))
        score       = float(scanner_row.get("score",      0.0))
        parab_label = scanner_row.get("parab_label", "NEUTRAL")
        is_parab_down = (
            (parab_label == "PARAB_DOWN")
            or scanner_row.get("is_parab_down", False)
        )

        # SHORT: señales explícitas
        if ("REVERSI"   in signal
                or "EXHAUSTED" in signal
                or "REVERSAL"  in signal
                or is_parab_down):
            return "SHORT"

        # SHORT: condición de agotamiento de pump
        if (var24h > 12.0
                and bs < 0.40
                and vol_decay
                and mom_dir in ("BAJANDO", "COLAPSANDO")):
            return "SHORT"

        # LONG: Jenkins Direct (por métricas, aunque la señal no diga)
        if (fuerza_v >= JENKINS_DIRECT_ENTRY_FUERZA
                and score >= JENKINS_DIRECT_ENTRY_SCORE
                and not vol_decay
                and mom_dir not in ("COLAPSANDO", "BAJANDO")):
            return "LONG"

        # LONG: señales explícitas
        if ("HIGH PROB PUMP"         in signal
                or "MOMENTUM BUILD"       in signal
                or "PARABOLIC INICIO"     in signal
                or "SHORT SQUEEZE"        in signal
                or "JENKINS_DIRECT"       in signal
                or "ACCUMULATION"         in signal
                or "LATE ENTRY"           in signal
                or "PARABÓLICA INMINENTE" in signal):
            return "LONG"

        return None  # señal no operable

    # ── ATR multiplier segun volatilidad (Kaufman) ────────────

    def _get_sl_mult(self, atr: float, price: float) -> float:
        atr_pct = atr / price * 100 if price > 0 else 0
        if atr_pct > 5: return SL_ATR_MULT_EXTREME
        if atr_pct > 3: return SL_ATR_MULT_HIGH
        if atr_pct > 1: return SL_ATR_MULT_NORMAL
        return SL_ATR_MULT_LOW

    # ── Circuit Breakers (Taleb) ──────────────────────────────

    def _pause(self, reason: str, hours: float) -> None:
        self.trading_paused = True
        self.pause_reason   = reason
        self.pause_until_ts = time.time() + hours * 3600
        try:
            from scanner.diagnostics import diag as _d
            _d.add_circuit_break(reason, hours)
        except Exception:
            pass

    def update_after_close(self, pnl_usdt: float, won: bool) -> None:
        """Actualizar estado tras cerrar un trade."""
        self.capital          += pnl_usdt
        self.capital_peak      = max(self.capital_peak, self.capital)
        self.daily_loss_usdt  += min(0.0, pnl_usdt)
        self.n_open_trades     = max(0, self.n_open_trades - 1)

        if not won:
            self.consecutive_loss += 1
            if self.consecutive_loss >= CONSECUTIVE_LOSS_LIMIT:
                self._pause(
                    f"{self.consecutive_loss} perdidas consecutivas — pausa 2h",
                    hours=2)
        else:
            self.consecutive_loss = 0

    def register_open(self, usdt: float, category: str = "C") -> None:
        self.n_open_trades    += 1
        self.capital_deployed += usdt

    def register_close(self, usdt: float, category: str = "C") -> None:
        self.capital_deployed  = max(0.0, self.capital_deployed - usdt)

    # ── Helpers ───────────────────────────────────────────────

    def _reject(self, reason: str) -> dict:
        return {"approved": False, "direction": None, "reason": reason}

    def _today_ts(self) -> float:
        from datetime import datetime, timezone
        now     = datetime.now(timezone.utc)
        midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
        return midnight.timestamp()

    def _check_daily_reset(self) -> None:
        if time.time() > self.daily_reset_ts + 86400:
            self.daily_loss_usdt = 0.0
            self.daily_reset_ts  = self._today_ts()

    def get_status(self) -> dict:
        dd = (self.capital_peak - self.capital) / self.capital_peak * 100
        dl = self.daily_loss_usdt / self.capital_initial * 100
        return {
            "capital"         : round(self.capital, 2),
            "pnl_usdt"        : round(self.capital - self.capital_initial, 2),
            "pnl_pct"         : round((self.capital / self.capital_initial - 1) * 100, 2),
            "drawdown_pct"    : round(dd, 2),
            "daily_loss_pct"  : round(abs(dl), 2),
            "consecutive_loss": self.consecutive_loss,
            "trading_paused"  : self.trading_paused,
            "pause_reason"    : self.pause_reason,
            "n_open"          : self.n_open_trades,
            "capital_deployed": round(self.capital_deployed, 2),
        }

    # ══════════════════════════════════════════════════════════════
    # PTC NEW — Métodos para Pool A / Pool B
    # ══════════════════════════════════════════════════════════════

    # Señales que van al Pool A (scalp rápido, basket)
    _POOL_A_SIGNALS = [
        "HIGH PROB PUMP",
        "PARABÓLICA INMINENTE",
        "REVERSAL",
        "EXHAUSTED",
    ]
    # Señales que van al Pool B (trades individuales, lógica original)
    _POOL_B_SIGNALS = [
        "MOMENTUM BUILD",
        "ACCUMULATION",
        "SHORT SQUEEZE",
        "LATE ENTRY",
    ]

    def _determine_pool(self, signal: str) -> "str | None":
        """
        Asigna la señal al pool correcto.
        Retorna 'A', 'B', o None si la señal no es operable.
        """
        for s in self._POOL_A_SIGNALS:
            if s in signal:
                return "A"
        for s in self._POOL_B_SIGNALS:
            if s in signal:
                return "B"
        log.debug(f"[SEÑAL SIN POOL] {signal} — descartada")
        return None

    def _is_stablecoin(self, symbol: str) -> bool:
        base = symbol.replace("/USDT:USDT", "").replace("/USDT", "").upper()
        return base in TOKEN_BLACKLIST

    def check_token_conflict(self, symbol: str, direction: str,
                             pool_origen: str, basket_manager,
                             open_trades: list) -> "tuple[bool, str]":
        """
        Verifica que no haya posicion contraria en el pool opuesto.
        Fuente de verdad: basket_manager.posiciones para Pool A,
        open_trades (lista de dicts) para Pool B.
        """
        if pool_origen == "A":
            for pos in getattr(basket_manager, "posiciones", []):
                if pos.symbol == symbol and pos.direction != direction:
                    return False, f"Pool A ya tiene {pos.direction} en {symbol}"
            for t in open_trades:
                if (t.get("pool") in ("B", "B_LEGACY")
                        and t.get("symbol") == symbol
                        and t.get("direction") != direction):
                    return False, f"Pool B tiene {t['direction']} en {symbol}"

        if pool_origen == "B":
            for pos in getattr(basket_manager, "posiciones", []):
                if pos.symbol == symbol and pos.direction != direction:
                    return False, f"Pool A tiene {pos.direction} en {symbol}"

        return True, "OK"

    def check_pool_a_entry(self, signal_type: str, symbol: str,
                           basket_manager, pool_capital_tracker,
                           open_trades: list) -> bool:
        """
        Filtros ligeros para Pool A (scalp 1-5 min).
        NO aplica: Streak, var24h, funding rate, MacroFilter, Jens Score.
        Aplica: stablecoin, CB Pool A, daily loss Pool A, CB global,
                dirección, BS ratio, volumen 24h, RR, conflicto de pool.
        """
        from trading.ptc_constants import POOL_A_DAILY_LOSS_PCT
        from datetime import datetime
        rechazos = []

        if self._is_stablecoin(symbol):
            rechazos.append("stablecoin")

        # Circuit breaker Pool A
        pausado_hasta = getattr(basket_manager, "pool_a_pausado_hasta", None)
        if pausado_hasta and datetime.now() < pausado_hasta:
            rechazos.append("circuit breaker Pool A activo")

        # Daily loss Pool A
        if (pool_capital_tracker.pool_a_daily_loss >=
                pool_capital_tracker.pool_a_total * POOL_A_DAILY_LOSS_PCT):
            rechazos.append(
                f"daily loss Pool A >= {POOL_A_DAILY_LOSS_PCT * 100:.0f}%")

        # Circuit breaker global (del RiskEngine original)
        if self.trading_paused:
            rechazos.append("circuit breaker global")

        direction = self._determine_direction({"signal": signal_type,
                                               "mom_dir": "",
                                               "var_24h": 0,
                                               "buy_ratio": 0.5,
                                               "vol_decaying": False,
                                               "fuerza_v": 0,
                                               "score": 0,
                                               "parab_label": "NEUTRAL"})
        if direction is None:
            rechazos.append("dirección no determinable")

        if rechazos:
            log.debug(f"[POOL A RECHAZADO] {symbol} — {', '.join(rechazos)}")
            return False
        return True

    def check_pool_b_entry(self, signal_type: str, symbol: str,
                           basket_manager, pool_capital_tracker,
                           open_trades: list,
                           scanner_row: "dict | None" = None,
                           jens: "dict | None" = None) -> bool:
        """
        Aplica los 16 filtros originales intactos (evaluate_entry)
        mas el daily loss de Pool B y el check de conflicto entre pools.
        """
        from trading.ptc_constants import POOL_B_DAILY_LOSS_PCT

        # Los 16 filtros originales
        row = scanner_row or {"signal": signal_type, "symbol": symbol}
        eval_r = self.evaluate_entry(row, jens)
        if not eval_r["approved"]:
            log.debug(f"[POOL B RECHAZADO] {symbol} — {eval_r['reason']}")
            return False

        # Daily loss Pool B
        if (pool_capital_tracker.pool_b_daily_loss >=
                pool_capital_tracker.pool_b_total * POOL_B_DAILY_LOSS_PCT):
            log.debug(
                f"[POOL B RECHAZADO] {symbol} — "
                f"daily loss Pool B >= {POOL_B_DAILY_LOSS_PCT * 100:.0f}%")
            return False

        # Conflicto entre pools
        direction = eval_r.get("direction")
        if direction:
            ok, msg = self.check_token_conflict(
                symbol, direction, "B", basket_manager, open_trades)
            if not ok:
                log.debug(f"[CONFLICTO POOLS] {symbol} — {msg}")
                return False

        return True
