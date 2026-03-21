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
RISK_PER_TRADE_PCT      = 2.0      # Vince: 2% por trade
MAX_OPEN_TRADES         = 20       # paper trading — maxima data (real: 3)
MAX_CAPITAL_DEPLOYED    = 30.0     # maximo 30% en uso simultaneo

# Stop Loss dinamico (Wilder + Kaufman)
SL_ATR_MULT_EXTREME     = 2.5      # ATR/precio > 5% (VANRY, REZ)
SL_ATR_MULT_HIGH        = 2.0      # ATR/precio > 3%
SL_ATR_MULT_NORMAL      = 1.5      # ATR/precio > 1%
SL_ATR_MULT_LOW         = 1.2      # ATR/precio < 1%

# Take Profits escalonados (Van Tharp — R-multiplos)
TP1_ATR_MULT            = 2.5      # 2.5R -> cerrar 40%
TP2_ATR_MULT            = 4.5      # 4.5R -> cerrar 35%
TP3_ATR_MULT            = 8.0      # 8.0R -> cerrar 25%
TP1_CLOSE_PCT           = 0.40     # cerrar 40% en TP1
TP2_CLOSE_PCT           = 0.35     # cerrar 35% en TP2
TP3_CLOSE_PCT           = 0.25     # cerrar 25% en TP3

# Trailing Stop (LeBeau Chandelier)
TRAILING_ATR_MULT       = 1.5      # trailing = precio - 1.5xATR
TRAILING_ACTIVATE_TP1   = True     # activar solo tras TP1

# Tiempo maximo en posicion (futuros mueven mas rapido)
MAX_HOLD_HOURS_LONG     = 8        # longs: futures aceleran mas rapido
MAX_HOLD_HOURS_SHORT    = 4        # shorts: reversiones muy rapidas en futures

# Filtros de entrada
MIN_RR_RATIO            = 1.5      # Lopez de Prado: expectancy positiva
MIN_JENS_SCORE          = 40       # paper trading — relajado para acumular datos (real: 55)
MIN_STREAK              = 2        # senal debe aparecer 2+ scans seguidos
MAX_VAR24H_LONG         = 12.0     # no long si ya subio demasiado (alineado con VAR24H_EXCLUDE_THRESHOLD del scanner)
MIN_VAR24H_SHORT        = 8.0      # solo short si ya pumpeó
MIN_BS_RATIO_LONG       = 0.45     # buyers > 45% para long (futuros mas volatiles)
MAX_BS_RATIO_SHORT      = 0.55     # buyers < 55% para short (futuros: mas shorts naturales)
MAX_FUNDING_RATE_LONG   = 0.10     # no long si funding > 0.10% (caro mantener)
MIN_FUNDING_RATE_SHORT  = -0.05    # no short si funding < -0.05% (caro mantener)
MIN_VOLUME_24H          = 2_000_000  # paper trading — relajado para acumular datos (real: 5_000_000)

# Kelly (Thorp)
KELLY_MULT              = 0.25     # Quarter-Kelly sin historial validado
MAX_POSITION_PCT        = 0.10     # nunca > 10% del capital por trade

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

    def __init__(self, capital: float = PAPER_CAPITAL_USDT):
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
                self.trading_paused = False
                self.pause_reason   = ""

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

        # 4. Max trades?
        if self.n_open_trades >= MAX_OPEN_TRADES:
            return self._reject(f"Max trades abiertos ({MAX_OPEN_TRADES})")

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

        # 7. Streak minimo?
        # Jenkins direct: la energia se detecta antes del streak — no exigir
        if not is_jenkins_direct and streak < MIN_STREAK:
            return self._reject(f"Streak {streak} < {MIN_STREAK} minimo")

        # 8. MomDir correcto?
        if direction == "LONG" and mom_dir not in ("ACELERANDO", "SUBIENDO"):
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

        # Perfil de personalidad del token (training/profiler.py)
        profile_params = _get_profile_params(symbol)

        # 11. Jens Score? — sin excepciones ni bypasses
        # Fuente primaria: scanner_row["jens_score"]
        # Fuente secundaria: jens dict (para compatibilidad con llamadas antiguas)
        min_jens = profile_params.get("min_jens", MIN_JENS_SCORE)
        jens_score_val = (
            float(scanner_row.get("jens_score", 0.0))
            or (float(jens.get("score", 0.0)) if jens else 0.0)
            or 0.0
        )
        if jens_score_val < min_jens:
            return self._reject(
                f"Jens Score {jens_score_val:.0f} < {min_jens} minimo"
                + (f" [{profile_params.get('description','?')}]" if profile_params else ""))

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
            sl_mult = self._get_sl_mult(atr, price)
            levels  = self._calculate_levels(price, atr, sl_mult, direction)

        rr = levels["rr_ratio"]
        if rr < MIN_RR_RATIO:
            return self._reject(f"RR {rr:.2f}x < {MIN_RR_RATIO}x minimo")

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

        # 15. Position sizing (Vince + Kelly + Engle)
        sizing = self._calculate_position_size(
            price, levels["sl"], atr, vol_regime, capital_free)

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

        return {
            "approved"          : True,
            "direction"         : direction,
            "reason"            : "Todos los filtros superados",
            "entry"             : price,
            "sl"                : levels["sl"],
            "tp1"               : levels["tp1"],
            "tp2"               : levels["tp2"],
            "tp3"               : levels["tp3"],
            "trailing"          : levels["trailing"],
            "position_size"     : sizing["usdt"],
            "qty"               : sizing["qty"],
            "rr_ratio"          : rr,
            "risk_usdt"         : sizing["risk_usdt"],
            "atr_used"          : atr,
            "vol_regime"        : vol_regime,
            "jens_score"        : jens_score_val,
            "leverage"          : opt_leverage,
            "category"          : "C",
            "is_jenkins_direct" : is_jenkins_direct,
            "token_profile"     : profile_params.get("description", "default"),
            "macro_reason"      : macro_reason,
        }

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
        rr       = tp1_dist / sl_dist if sl_dist > 0 else 0.0

        return {
            "sl": sl, "tp1": tp1, "tp2": tp2, "tp3": tp3,
            "trailing": trail, "rr_ratio": round(rr, 2),
        }

    # ── Position sizing (Vince + Kelly + Engle) ───────────────

    def _calculate_position_size(
        self, price: float, sl: float, atr: float,
        vol_regime: str, capital_free: float
    ) -> dict:
        risk_usdt = self.capital * (RISK_PER_TRADE_PCT / 100)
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
          - SHORT SQUEEZE / JENKINS_DIRECT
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
        if ("HIGH PROB PUMP"    in signal
                or "MOMENTUM BUILD"  in signal
                or "PARABOLIC INICIO" in signal
                or "SHORT SQUEEZE"   in signal
                or "JENKINS_DIRECT"  in signal
                or "ACCUMULATION"    in signal
                or "LATE ENTRY"      in signal):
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
