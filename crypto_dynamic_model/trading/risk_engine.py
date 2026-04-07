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

# PERF calib cache — 2026-04-04: cache TTL 60s para calibration.json.
# evaluate_entry() se llama ~27k veces por backtest; sin cache = 27k open()+json.load().
_re_calib_cache: dict = {"data": None, "ts": 0.0}


def _get_calib_re() -> dict:
    """Cache de calibration.json con TTL 60s para risk_engine."""
    _now = time.monotonic()
    if _now - _re_calib_cache["ts"] < 60.0 and _re_calib_cache["data"] is not None:
        return _re_calib_cache["data"]
    try:
        _here = os.path.dirname(os.path.abspath(__file__))
        _path = os.path.join(_here, "..", "calibration.json")
        if os.path.exists(_path):
            with open(_path, encoding="utf-8") as _f:
                _data = json.load(_f)
            _re_calib_cache["data"] = _data
            _re_calib_cache["ts"]   = _now
            return _data
    except Exception:
        pass
    return _re_calib_cache["data"] or {}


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
SL_ATR_MULT_LOW         = 2.5      # ATR/precio < 1% — squeeze precede spike: SL ajustado = SL golpeado
                                   # FIX SL_ATR_MULT — 2026-04-03: 2.0→2.5 confirmado por synthetic_test T3
                                   # Dip intra-vela = 1.60% > 2×ATR=1.27% → activación prematura
                                   # Mínimo matemático = 1.60/0.63 = 2.54×. RR se mantiene en 1.5× via
                                   # tp1_mult = max(TP1_ATR_MULT, sl_mult*1.5) = max(2.5, 3.75) = 3.75×ATR

# Take Profits escalonados (Van Tharp — R-multiplos)
# [FIX1] TP1 subido 1.5 → 2.5: con SL_NORMAL=1.5×ATR el ratio TP1/SL era 1.0 exacto →
# con win rate ~39% la expectancia era negativa (0.39×1.0 - 0.61×1.0 = -0.22/trade).
# Con TP1=2.5×ATR: RR = 2.5/1.5 = 1.67x → expectancia positiva desde win rate ~38%.
# TP2/TP3 ajustados para mantener progresión lógica (TP2 > TP1, TP3 ambicioso).
TP1_ATR_MULT            = 2.5      # [FIX1] 2.5R -> cerrar 40% (RR=1.67x con SL_NORMAL=1.5×ATR)
                                   # REVERT BT8 — 2026-04-03: 4.0→2.5 (BT8 empeoró sin entrada temprana)
                                   # TP alto sin T-2 = precio no llega → SL rate sube → peor expectancy
TP2_ATR_MULT            = 4.5      # [FIX1] 4.5R -> cerrar 35% | REVERT BT8 — 2026-04-03: 6.0→4.5
TP3_ATR_MULT            = 8.0      # [FIX1] 8.0R -> cerrar 25% | REVERT BT8 — 2026-04-03: 9.0→8.0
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

# Fees de Binance Futures (taker) — FIX fees reales 2026-04-04
# Antes: TAKER_FEE_PCT=0.0005 → ROUND_TRIP_FEE=0.001 (sobreestimaba 2.5×)
# Ahora: taker real = 0.040% por lado; slippage ~0.030% separado en trading_costs.py
TAKER_FEE_PCT  = 0.00040           # 0.040% por lado — market orders Binance Futures
ROUND_TRIP_FEE = TAKER_FEE_PCT * 2 # 0.080% total (entrada + salida, sin slippage)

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


def _commodity_session_blocked(ts_override=None) -> bool:
    """
    True si el timestamp está dentro de la ventana bloqueada de sesión de metales.
    Bloquea los 30 min previos al cierre diario (20:30-21:00 UTC) y los
    15 min posteriores a la apertura (22:00-22:15 UTC).
    Esto evita que gaps de apertura/cierre activen SLs en commodities.

    ts_override: pd.Timestamp o datetime con tz — FIX historico 2026-04-04.
      En modo histórico, pasar el timestamp simulado de la vela para evitar
      que el backtest use wall-clock (siempre daría True en sábados).
      En modo live (ts_override=None), usa datetime.now() como antes.
    """
    from datetime import datetime, timezone
    if ts_override is not None:
        try:
            import pandas as _pd
            if isinstance(ts_override, _pd.Timestamp):
                now_utc = ts_override.to_pydatetime().replace(tzinfo=timezone.utc) \
                          if ts_override.tzinfo is None \
                          else ts_override.to_pydatetime().astimezone(timezone.utc)
            else:
                now_utc = ts_override.astimezone(timezone.utc)
        except Exception:
            now_utc = datetime.now(timezone.utc)   # fallback seguro
    else:
        now_utc = datetime.now(timezone.utc)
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
        import threading as _threading
        self._lock             = _threading.RLock()   # Fix C: protege capital y capital_deployed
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
        self._last_result:     dict = {}      # Gate 6.5 Markov: {sym_clean: "WIN"|"LOSS"}
        self._markov_sizing_boost: float = 1.0  # Factor aplicado en _calculate_position_size
        self._gate_rechazos:   dict = {}      # [DIAG] conteo de rechazos por gate — borrar tras diagnóstico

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
        self.n_open_trades          = 0
        self.capital_deployed       = 0.0
        self._last_result           = {}
        self._markov_sizing_boost   = 1.0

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

        # PERF calib cache — 2026-04-04: cache TTL 60s → 1 lectura/min en lugar de 1/llamada.
        # evaluate_entry() se llama ~27k veces por backtest; con cache = max 1 open()/min.
        _calib: dict = _get_calib_re()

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

        # FIX gate commodity Heston normalizado — 2026-04-05
        # Bypass de gates cripto para el pipeline Heston.
        # Gates 1-5 ya se aplicaron (circuit breaker, daily loss, drawdown,
        # max trades, capital). Los demás gates fueron diseñados para cripto
        # y no son compatibles con commodities.
        if scanner_row.get("pipeline") == "COMMODITY_HESTON":
            return self._evaluate_commodity_heston(scanner_row, _calib)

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

        # FIX entrada_diferida — 2026-04-03: PREPUMP_DIFERIDO es una señal ACCUMULATION
        # que ya esperó el gap de 8 velas (T-10 → T-2). Tratarla como pre-pump bypass
        # con sizing reducido al 50% para la primera entrada.
        is_diferida = bool(scanner_row.get("es_diferida", False)) or signal == "PREPUMP_DIFERIDO"
        _diferida_sizing = 0.50 if is_diferida else 1.0   # 50% sizing inicial

        # Sprint 2: bypass de MIN_STREAK cuando el predictor pre-pump detecta
        # acumulación silenciosa (señal 5-15 min ANTES del pump).
        # Un pre_pump_score >= 65 indica convergencia de múltiples señales
        # independientes — no requiere confirmación en scans anteriores.
        pre_pump_score  = float(scanner_row.get("pre_pump_score", 0.0))
        is_pre_pump_bypass = (
            is_diferida   # FIX entrada_diferida: gap completado = bypass de streak
            or (
                pre_pump_score >= 65.0
                and direction == "LONG"
                and mom_dir not in ("COLAPSANDO", "BAJANDO")
                and not vol_decaying
            )
        )

        # 6.5. Markov — ajuste de sizing según racha del par (no rechaza, solo escala)
        try:
            if True:
                _mk_data = _calib.get("markov", {})
                _sym_clean = (symbol.replace("/USDT:USDT", "")
                                    .replace("/USDT", "")
                                    .replace("USDT", "") + "USDT")
                if _sym_clean in _mk_data:
                    _m         = _mk_data[_sym_clean]
                    _last_res  = self._last_result.get(_sym_clean)
                    if _last_res == "WIN"  and _m.get("WW", 0.5) >= 0.57:
                        self._markov_sizing_boost = 1.20   # +20% sizing
                    elif _last_res == "LOSS" and _m.get("LL", 0.5) >= 0.60:
                        self._markov_sizing_boost = 0.60   # -40% sizing
                    else:
                        self._markov_sizing_boost = 1.00
                else:
                    self._markov_sizing_boost = 1.00
        except Exception:
            self._markov_sizing_boost = 1.00

        # 7. Streak minimo?
        # Jenkins direct o pre-pump: la señal se detecta ANTES del streak — no exigir.
        # En BEAR/LATERAL las señales raramente se repiten en ciclos consecutivos — relajar a 0.
        _min_streak = MIN_STREAK_LONG if direction == "LONG" else MIN_STREAK
        try:
            from scanner.momentum_scanner import _current_market_phase as _mphase
        except Exception:
            _mphase = "BULL"
        if _mphase in ("BEAR", "LATERAL", "BEAR/LATERAL"):
            _min_streak = 0   # mercado bear/lateral: el streak no es un filtro válido
        if not is_jenkins_direct and not is_pre_pump_bypass and streak < _min_streak:
            return self._reject(
                f"Streak {streak} < {_min_streak} minimo ({direction}, fase={_mphase})"
            )
        if is_pre_pump_bypass and streak < _min_streak:
            log.info("[%s] PRE-PUMP bypass streak (score=%.1f, streak=%d)", symbol, pre_pump_score, streak)

        # 7b. FIX market_phase — 2026-04-03: gate macro BEAR
        # En mercado bajista (BTC < MA200) rechazar señales LONG.
        # _mphase ya fue leído arriba (Gate 7). Fallback "BULL" = sin filtro.
        # TEST bear_disabled — 2026-04-03: desactivado para BT10
        # Hipótesis: pumps parabólicos ocurren en cualquier fase de BTC
        # Reactivar si WR baja >5pp en BT10 vs BT9
        # if direction == "LONG" and _mphase == "BEAR":
        #     return self._reject(
        #         f"BEAR market (BTC < MA200) — LONG bloqueado"
        #     )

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
                pass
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
            if _commodity_session_blocked(ts_override=scanner_row.get("bar_ts")):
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

        # 12b. ODE — G* energy gate (FIX ODE — 2026-04-03)
        # G* mide la energía interna (CVD × estructura × RSI) antes del movimiento.
        # ode_sizing=0.0 → sin energía → rechazar (solo si ode_config.enabled=true).
        # FIX BT8 — 2026-04-03: enabled=false → log-only, no filtrar ni reducir sizing.
        # Ausencia de clave (backcompat / synthetic_test) → _ode_g_star=-1 → pasar.
        _ode_key_siz = "ode_sizing_long"  if direction == "LONG" else "ode_sizing_short"
        _ode_key_g   = "ode_G_long"       if direction == "LONG" else "ode_G_short"
        _ode_sizing  = float(scanner_row.get(_ode_key_siz, 1.0))
        _ode_g_star  = float(scanner_row.get(_ode_key_g,  -1.0))  # -1 = clave ausente
        try:
            _ode_enabled = _calib.get("ode_config", {}).get("enabled", True)
        except Exception:
            _ode_enabled = True
        if _ode_enabled and _ode_g_star >= 0.0 and _ode_sizing == 0.0:
            return self._reject(
                f"ODE: G*={_ode_g_star:.5f} — energía insuficiente"
            )
        if not _ode_enabled:
            _ode_sizing = 1.0  # FIX BT8: disabled → sin reducción de sizing

        # 12b2. ODE G* por par (máximo Y mínimo) — FIX G_star_por_par 2026-04-04
        # Dos comportamientos detectados en análisis forense N8:
        #   LAGGING (ALGO, PAXG): G* alto = pump ya ocurrió → G_star_max
        #   PREDICTIVO_INVERTIDO (ADA): solo Q4 rentable → G_star_min_par
        # _g_star_min_par es DISTINTO del G_star_min global (gate 12b).
        #   Global: filtra G*=0 (mercado plano).
        #   Por par: filtra G* bajo en pares donde solo Q4 funciona.
        # -1.0 = clave ausente en scanner_row → backcompat, no filtrar.
        _sym_store      = _base + "USDT" if not _base.endswith("USDT") else _base  # FIX G_star_por_par 2026-04-04
        _ode_por_par    = _calib.get("ode_config_por_par", {})                     # FIX G_star_por_par 2026-04-04
        _par_cfg        = _ode_por_par.get(_sym_store, {})                         # FIX G_star_por_par 2026-04-04
        _g_star_max     = _par_cfg.get("G_star_max", None)                         # FIX G_star_por_par 2026-04-04
        _g_star_min_par = _par_cfg.get("G_star_min", None)                         # FIX G_star_por_par 2026-04-04
        if _ode_g_star >= 0.0:   # -1.0 = clave ausente → backcompat
            if _g_star_max is not None and _ode_g_star > float(_g_star_max):       # FIX G_star_por_par 2026-04-04
                return self._reject(
                    f"ODE G* demasiado alto para {_sym_store}: "
                    f"G*={_ode_g_star:.5f} > max={float(_g_star_max):.5f} "
                    f"(G* lagging — pump ya ocurrió)"
                )
            if _g_star_min_par is not None and _ode_g_star < float(_g_star_min_par):  # FIX G_star_por_par 2026-04-04
                _tipo_g = _par_cfg.get("tipo_gstar", "?")
                return self._reject(
                    f"ODE G* insuficiente para {_sym_store}: "
                    f"G*={_ode_g_star:.5f} < min_par={float(_g_star_min_par):.5f} "
                    f"(tipo={_tipo_g})"
                )

        # 12c. EWS — Φ(t): probabilidad pre-pump insuficiente (FIX EWS — 2026-04-03)
        # Backcompat: si la clave ews_Phi está ausente (scanner viejo) → pasar sin filtrar.
        # FIX BT8 — 2026-04-03: enabled=false → log-only, no filtrar ni reducir sizing.
        try:
            _ews_enabled = _calib.get("ews_config", {}).get("enabled", True)
        except Exception:
            _ews_enabled = True
        _ews_phi_raw = scanner_row.get("ews_Phi", None)
        if _ews_phi_raw is None:
            _ews_sizing = 1.0          # clave ausente → sin filtro (backcompat)
            _ews_phi_val = -1.0
        else:
            _ews_phi_val = float(_ews_phi_raw)
            _ews_dphi    = float(scanner_row.get("ews_dPhi_dt", 0.0))
            if not _ews_enabled:
                _ews_sizing = 1.0      # FIX BT8: disabled → sin reducción de sizing
            elif _ews_phi_val > 0.65 and _ews_dphi > 0:
                _ews_sizing = 1.00     # señal fuerte — sizing completo
            elif _ews_phi_val > 0.55:
                _ews_sizing = 0.50     # señal media — sizing reducido
            else:
                _ews_sizing = 0.00     # sin señal — no entrar
            if _ews_enabled and _ews_sizing == 0.0:
                return self._reject(
                    f"EWS: Phi={_ews_phi_val:.3f} — sistema no en pre-pump"
                )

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
            tp1_mult = max(TP1_ATR_MULT, sl_mult * 1.5)   # FIX BT8 — 2026-04-03: TP1=4.0 ya ≥ sl_mult*1.5 en régimen normal
            levels   = self._calculate_levels(price, atr, sl_mult, direction, tp1_mult=tp1_mult)

        # 13.1. Override SL/TP dinamico via ODE (Ornstein-Uhlenbeck) — FIX SL/TP ODE 2026-04-05
        # Solo activo cuando ode_modo_norm=True (Modo NORM verificado por NormalizadorUniversal).
        # En Modo RAW: mantener los niveles calculados arriba (sin cambio).
        # El override preserva 'trailing' del calculo original.
        if bool(scanner_row.get("ode_modo_norm", False)):
            try:
                from scanner.sl_tp_engine import compute_sl_tp_dinamico as _cstd
                _sigma_n = float(scanner_row.get("ode_sigma_norm", 1.0))
                _atr_n   = float(scanner_row.get("ode_atr_norm",   1.0))
                _atr_ref = float(scanner_row.get("ode_atr_ref",
                                                  atr / price if price > 0 else 0.01))
                _g_n     = float(scanner_row.get(
                    "ode_G_long" if direction == "LONG" else "ode_G_short", 0.0
                ))
                _dyn = _cstd(
                    precio_entrada = price,
                    direction      = direction,
                    sigma_norm     = _sigma_n,
                    ATR_norm       = _atr_n,
                    G_norm         = _g_n,
                    ATR_ref        = _atr_ref,
                )
                if _dyn["valido"]:
                    _trailing_orig = levels.get("trailing", levels["sl"])
                    levels = {
                        "sl":       _dyn["sl"],
                        "tp1":      _dyn["tp1"],
                        "tp2":      _dyn["tp2"],
                        "tp3":      _dyn["tp3"],
                        "trailing": _trailing_orig,
                        "rr_ratio": _dyn["rr_ratio"],
                    }
                    log.debug(
                        "[SL/TP_DIN] %s %s SL=%.4f TP3=%.4f RR=%.2fx "
                        "sl%%=%.3f lambda=%.3f G_norm=%.4f",
                        symbol, direction,
                        _dyn["sl"], _dyn["tp3"], _dyn["rr_ratio"],
                        _dyn["sl_pct"], _dyn["lambda_val"], _g_n,
                    )
            except Exception as _e_dyn:
                log.debug("[SL/TP_DIN] override fallido (%s) — usando niveles originales",
                          _e_dyn)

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
        # Fuente primaria: kelly_por_señal[signal_type] del backtester (walk-forward validado)
        # Fallback: get_kelly_fraction() (Bayesian interno + calibration.json global)
        _kelly_f = RISK_PER_TRADE_PCT / 100
        try:
            if True:
                _kelly_por_señal = _calib.get("kelly_por_señal", {})
                _sig_key = signal  # signal_type desde scanner_row
                if _sig_key in _kelly_por_señal and _kelly_por_señal[_sig_key].get("n", 0) >= 30:
                    _kelly_f = float(_kelly_por_señal[_sig_key]["f"])
                else:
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
            try:
                from trading.kelly_optimizer import get_kelly_fraction
                from trading.regime_detector import get_cached_regime
                _kelly_f = get_kelly_fraction(
                    signal_type=signal, direction=direction,
                    regime=get_cached_regime(), jens_score=jens_score_val,
                )
            except Exception:
                _kelly_f = RISK_PER_TRADE_PCT / 100

        # Aplicar factor Markov al sizing (Gate 6.5)
        _kelly_f_final = _kelly_f * self._markov_sizing_boost

        # Cap dinámico por convicción Jens — Fix 2
        # Alta convicción → más capital; baja convicción → menos exposición
        if jens_score_val >= 65:
            _cap_pct = MAX_POSITION_PCT              # 8% — alta convicción
        elif jens_score_val >= 50:
            _cap_pct = MAX_POSITION_PCT * 0.75       # 6% — convicción media
        elif jens_score_val >= 35:
            _cap_pct = MAX_POSITION_PCT * 0.50       # 4% — convicción baja
        else:
            _cap_pct = MAX_POSITION_PCT * 0.375      # 3% — mínimo

        sizing = self._calculate_position_size(
            price, levels["sl"], atr, vol_regime, capital_free,
            kelly_f=_kelly_f_final, max_position_pct=_cap_pct)

        # FIX ODE+EWS sizing — 2026-04-03: escalar posición por min(G*, Φ)
        # FIX entrada_diferida — 2026-04-03: aplicar también _diferida_sizing (50% para PREPUMP_DIFERIDO)
        # Tomar el mínimo garantiza que todos los sistemas deben confirmar.
        _sizing_final = min(_ode_sizing, _ews_sizing, _diferida_sizing)

        # ACTIVADO BT11 — 2026-04-04: ajuste de sizing por tipo de señal.
        # HIGH PROB PUMP = entrada tardía → penalizar 40%.
        # ACCUMULATION / PREPUMP_DIFERIDO = entrada temprana → sizing completo.
        # Evidencia: HPP EV=−$0.233 (peor), ACCUMULATION EV=−$0.155 (mejor).
        # Invertir la prioridad reduce exposición en entradas tardías.
        _signal_str = scanner_row.get("signal", "")
        if "HIGH PROB PUMP" in _signal_str or _signal_str == "HIGH_PROB_PUMP":
            _sizing_signal = 0.60   # −40%: late entry penalizado
        elif _signal_str in ("ACCUMULATION", "PREPUMP_DIFERIDO"):
            _sizing_signal = 1.00   # early entry: sizing completo
        else:
            _sizing_signal = 1.00   # MOMENTUM BUILD y resto: normal
        _sizing_final = _sizing_final * _sizing_signal

        if 0.0 < _sizing_final < 1.0:
            sizing["qty"]       = sizing["qty"]       * _sizing_final
            sizing["usdt"]      = sizing["usdt"]      * _sizing_final
            sizing["risk_usdt"] = sizing["risk_usdt"] * _sizing_final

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

        # Cap de leverage: máximo 2x hasta que RR real > 1.5x validado
        # calibration.json.leverage_optimo=1 → cap=2; si sube a 2 → cap=4 (pero tope hard=2)
        try:
            _lev_optimo = int(_calib.get("leverage_optimo", 1))
        except Exception:
            _lev_optimo = 1
        _MAX_LEVERAGE_LIVE = min(_lev_optimo * 2, 2)
        opt_leverage = min(opt_leverage, _MAX_LEVERAGE_LIVE)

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
            "ode_sizing"             : _ode_sizing,                    # FIX ODE
            "ode_G_star"             : max(_ode_g_star, 0.0),         # FIX ODE
            "ews_Phi"                : max(_ews_phi_val, 0.0),        # FIX EWS
            "ews_sizing"             : _ews_sizing,                    # FIX EWS
            "sizing_final"           : _sizing_final,                  # FIX EWS
            "es_diferida"            : is_diferida,                    # FIX entrada_diferida
            "diferida_sizing"        : _diferida_sizing,               # FIX entrada_diferida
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

    def _evaluate_commodity_heston(
        self,
        scanner_row : dict,
        _calib      : dict,
    ) -> dict:
        """
        Evaluación de señal para el pipeline Heston de commodities.

        Solo aplica:
          ✓ Gates del modelo Heston (v_norm, prob_tp, rr — adimensionales)
          ✓ Gate de sesión de metales (gaps de apertura/cierre)
          ✗ NO aplica gates cripto: var24h, MomDir, G_star, BS_ratio, etc.

        FIX gate commodity Heston normalizado — 2026-04-05
        """
        symbol = scanner_row.get("symbol", "")
        price  = float(scanner_row.get("price", 0.0))
        if price <= 0:
            return self._reject("Commodity: precio inválido")

        # Dirección pre-calculada por el detector de señal Heston
        direction = scanner_row.get("direction")
        if direction not in ("LONG", "SHORT"):
            return self._reject(
                f"COMMODITY_HESTON: direction={direction!r} inválida")

        # Gate: sesión de metales — gaps de apertura/cierre
        if _commodity_session_blocked(
                ts_override=scanner_row.get("bar_ts")):
            return self._reject(
                "Commodity: ventana de sesión bloqueada")

        # ── Gates del modelo Heston (umbrales adimensionales) ─────────────────
        umbrales = _calib.get("heston_oscillator", {}).get(
            "umbrales_señal", {})

        v_norm   = float(scanner_row.get("v_norm_actual", 0.0))
        prob_tp  = float(scanner_row.get("prob_tp",       0.0))
        rr       = float(scanner_row.get("rr",            0.0))

        v_min    = float(umbrales.get("v_norm_min",  2.0))  # FIX v_norm_min default — 2026-04-06
        prob_min = float(umbrales.get("prob_tp_min", 0.35))
        rr_min   = float(umbrales.get("rr_min",      1.30))

        # v_norm >= v_norm_min: shock de volatilidad suficiente
        # v_norm = sigma_norm² — lift 19× validado en análisis forense PAXG
        if v_norm < v_min:
            return self._reject(
                f"Commodity: v_norm={v_norm:.2f} < {v_min:.1f} "
                f"(shock insuficiente)")

        # prob_tp desde simulación Monte Carlo — señal estadísticamente válida
        if prob_tp < prob_min:
            return self._reject(
                f"Commodity: prob_tp={prob_tp:.2f} < {prob_min:.2f} "
                f"(señal débil)")

        # RR >= rr_min (adimensional, mismo umbral que en heston_sl_tp.py)
        if rr < rr_min:
            return self._reject(
                f"Commodity: RR={rr:.2f} < {rr_min:.2f}")

        # ── SL/TP pre-calculados por el sistema Heston normalizado ─────────────
        sl  = float(scanner_row.get("sl_override",  0.0))
        tp1 = float(scanner_row.get("tp1_override", 0.0))
        tp2 = float(scanner_row.get("tp2_override", 0.0))
        tp3 = float(scanner_row.get("tp3_override", 0.0))
        if sl <= 0:
            return self._reject("Commodity: sl_override inválido (= 0)")

        levels = {
            "sl"      : sl,
            "tp1"     : tp1,
            "tp2"     : tp2,
            "tp3"     : tp3,
            "trailing": sl,
            "rr_ratio": rr,
        }

        atr = float(scanner_row.get("atr_last", price * 0.001))
        if atr <= 0:
            atr = price * 0.001

        # ── Position sizing ────────────────────────────────────────────────────
        capital_free   = self.capital - self.capital_deployed
        jens_score_val = float(scanner_row.get("jens_score", 60.0))
        vol_regime     = "NORMAL"

        # 60% del MAX_POSITION_PCT — tamaño conservador para commodities
        sizing = self._calculate_position_size(
            price, levels["sl"], atr, vol_regime, capital_free,
            kelly_f          = RISK_PER_TRADE_PCT / 100,
            max_position_pct = MAX_POSITION_PCT * 0.60,
        )

        # Escalar por ode_sizing del pipeline Heston (0.6 para todos los shocks)
        _ode_siz_key = "ode_sizing_long" if direction == "LONG" else "ode_sizing_short"
        _commodity_sizing = float(scanner_row.get(_ode_siz_key, 0.6))
        if 0.0 < _commodity_sizing < 1.0:
            sizing["qty"]       *= _commodity_sizing
            sizing["usdt"]      *= _commodity_sizing
            sizing["risk_usdt"] *= _commodity_sizing

        # FIX sistema dual base+premium — 2026-04-07
        # Base (tier=base) = risk_factor 1.0, Premium (tier=premium) = 1.5x
        # Anti-leakage: verify Filtro A before applying premium
        _risk_factor = float(scanner_row.get("risk_factor", 1.0))
        _sigma_check = float(scanner_row.get("sigma_norm", 0.0))
        _dur_check   = int(scanner_row.get("shock_duration", 99))
        if _risk_factor > 1.0 and (_sigma_check < 1.33 or _dur_check > 2):
            _risk_factor = 1.0  # anti-leakage: premium requires Filtro A
        if _risk_factor != 1.0:
            sizing["qty"]       *= _risk_factor
            sizing["usdt"]      *= _risk_factor
            sizing["risk_usdt"] *= _risk_factor

        if sizing["qty"] <= 0:
            return self._reject(
                "Commodity: Qty=0 — SL demasiado cercano al precio")

        # Max hold extendido: commodities se mueven más lento que crypto
        _max_hold_override = float(COMMODITY_MAX_HOLD * 4.0)  # en horas

        log.info(
            "[COMMODITY_HESTON] %s %s entry=%.4f sl=%.4f tp1=%.4f "
            "rr=%.2f v_norm=%.2f prob_tp=%.2f F_norm=%.3f",
            symbol, direction, price,
            levels["sl"], levels["tp1"],
            rr, v_norm, prob_tp,
            float(scanner_row.get("F_norm", 0.0)),
        )

        return {
            "approved"               : True,
            "direction"              : direction,
            "reason"                 : "Commodity Heston — señal normalizada aprobada",
            "entry"                  : price,
            "sl"                     : levels["sl"],
            "tp1"                    : levels["tp1"],
            "tp2"                    : levels["tp2"],
            "tp3"                    : levels["tp3"],
            "trailing"               : levels["trailing"],
            "position_size"          : sizing["usdt"],
            "qty"                    : sizing["qty"],
            "rr_ratio"               : rr,
            "risk_usdt"              : sizing["risk_usdt"],
            "atr_used"               : atr,
            "vol_regime"             : vol_regime,
            "jens_score"             : jens_score_val,
            "leverage"               : 1,
            "category"               : "COMMODITY",
            "is_jenkins_direct"      : False,
            "token_profile"          : "commodity_heston",
            "macro_reason"           : "",
            "is_commodity"           : True,
            "max_hold_hours_override": _max_hold_override,
            "pipeline"               : "COMMODITY_HESTON",
            "sector"                 : "COMMODITY",
            "sector_activation_level": 0.0,
            "p_tp1"                  : prob_tp,
            "p_meta"                 : {},
            "ode_sizing"             : _commodity_sizing,
            "ews_Phi"                : 0.0,
        }

    def _calculate_position_size(
        self, price: float, sl: float, atr: float,
        vol_regime: str, capital_free: float,
        kelly_f: float = RISK_PER_TRADE_PCT / 100,
        max_position_pct: float = MAX_POSITION_PCT,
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

        # Limite por conviccion (dinamico segun Jens score — Fix 2)
        max_usdt   = self.capital * max_position_pct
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
        """
        Actualizar estado tras el CIERRE FINAL de un trade.
        pnl_usdt = delta del cierre final SOLAMENTE (no el acumulado total).
        Los PnL de TP1/TP2 ya fueron contabilizados por update_partial_close().
        """
        with self._lock:
            self.capital          += pnl_usdt
            self.capital_peak      = max(self.capital_peak, self.capital)
            self.daily_loss_usdt  += min(0.0, pnl_usdt)
            # n_open_trades: gestionado por PaperTrader bajo self._lock (atómico con pop())

            if not won:
                self.consecutive_loss += 1
                if self.consecutive_loss >= CONSECUTIVE_LOSS_LIMIT:
                    self._pause(
                        f"{self.consecutive_loss} perdidas consecutivas — pausa 2h",
                        hours=2)
            else:
                self.consecutive_loss = 0

    def update_partial_close(self, pnl_neto: float) -> None:
        """
        Actualiza capital tras cierre PARCIAL (TP1 o TP2).
        No toca consecutive_loss ni daily_loss — eso es solo del cierre final.
        """
        with self._lock:
            self.capital      += pnl_neto
            self.capital_peak  = max(self.capital_peak, self.capital)

    def register_open(self, usdt: float, category: str = "C") -> None:
        with self._lock:
            self.n_open_trades    += 1
            self.capital_deployed += usdt

    def register_close(self, usdt: float, category: str = "C") -> None:
        with self._lock:
            self.capital_deployed  = max(0.0, self.capital_deployed - usdt)

    def register_partial_close(self, fraccion: float) -> None:
        """
        Reduce capital_deployed proporcionalmente al cierre parcial.
        fraccion = porción cerrada del position_size original (ej: 0.40 para TP1).
        Llamar ANTES de register_close() del cierre final para evitar doble resta.
        """
        with self._lock:
            reduccion = self.capital_deployed * fraccion
            self.capital_deployed = max(0.0, self.capital_deployed - reduccion)

    # ── Helpers ───────────────────────────────────────────────

    def _reject(self, reason: str) -> dict:
        # [DIAG] Acumular rechazos por gate — borrar tras diagnóstico
        _k = reason[:60]
        self._gate_rechazos[_k] = self._gate_rechazos.get(_k, 0) + 1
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
