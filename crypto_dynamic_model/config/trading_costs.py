"""
config/trading_costs.py
=======================
Modelo de costos de trading para Binance Futures.

Costos reales (nivel estándar sin BNB discount):
  Taker fee: 0.040% por lado (market orders — lo que usa el bot)
  Maker fee: 0.020% por lado (limit orders)

Costos estimados adicionales:
  Slippage: 0.03% promedio por trade
            (spread bid/ask + market impact en altcoins)

  Funding rate: cobrado cada 8h en posiciones abiertas
                positivo = longs pagan a shorts
                negativo = shorts pagan a longs
                Promedio histórico altcoins: 0.010% / 8h
                Máximo observado en altcoins volátiles: 0.050% / 8h

Historial de versiones:
  v1 (legacy): ROUND_TRIP_FEE = 0.001 (0.10%) — sobreestimaba 2.5×
  v2 (actual): TAKER_FEE = 0.00040 (0.040%) — correcto para market orders
"""
from __future__ import annotations

# ── Fees de exchange (Binance Futures, nivel estándar) ────────────────────────
TAKER_FEE_PCT  = 0.00040   # 0.040% por lado — market orders (taker)
MAKER_FEE_PCT  = 0.00020   # 0.020% por lado — limit orders (maker)

# ── Slippage estimado ─────────────────────────────────────────────────────────
# Conservador: 0.03% del notional por entrada y por salida.
# Incluye: spread bid/ask + market impact en órdenes pequeñas (<$500 USDT).
# Para posiciones grandes (>$5k) considerar SLIPPAGE_PCT * 2.
SLIPPAGE_PCT   = 0.00030   # 0.030% por entrada/salida

# ── Funding rate (posiciones overnight en Binance Futures) ───────────────────
# Cobrado cada 8 horas al mark price del momento.
# En backtesting usar el promedio base (conservador y representativo).
FUNDING_RATE_8H_BASE = 0.00010   # 0.010% / 8h  — promedio histórico altcoins
FUNDING_RATE_8H_MAX  = 0.00050   # 0.050% / 8h  — extremos en mercados alcistas
FUNDING_INTERVAL_H   = 8.0       # cada 8 horas

# ── Modelo legacy (para comparación y retrocompatibilidad) ───────────────────
# Era TAKER_FEE_PCT = 0.0005 → ROUND_TRIP_FEE = 0.001 en risk_engine.py
FEE_LEGACY      = 0.00100   # 0.100% round-trip que usaba el bot
# Ratio: FEE_LEGACY = 2.5× TAKER_FEE_PCT (sobreestimaba costos)


def calcular_fees(
    entry_price      : float,
    exit_price       : float,
    qty              : float,
    hold_hours       : float = 0.0,
    direction        : str   = "LONG",
    order_type       : str   = "taker",
    incluir_slippage : bool  = True,
    incluir_funding  : bool  = True,
) -> dict:
    """
    Calcula el costo total realista de un trade en Binance Futures.

    Parámetros
    ----------
    entry_price      : precio de entrada
    exit_price       : precio de salida
    qty              : cantidad de unidades del activo (no notional)
    hold_hours       : horas que el trade estuvo abierto
    direction        : "LONG" | "SHORT"
    order_type       : "taker" (market) | "maker" (limit)
    incluir_slippage : añadir slippage estimado (recomendado en backtest)
    incluir_funding  : añadir funding rate (solo relevante si hold > 8h)

    Retorna dict con:
      fee_entrada     : fee al abrir (entry_price × qty × fee_pct)
      fee_salida      : fee al cerrar (exit_price × qty × fee_pct)
      slippage_total  : slippage entrada + salida
      funding_total   : funding cobrado durante el hold
      costo_total     : suma de todos los costos
      costo_pct       : costo total como % del notional de entrada
    """
    fee_pct = TAKER_FEE_PCT if order_type == "taker" else MAKER_FEE_PCT

    notional_entrada = entry_price * qty
    notional_salida  = exit_price  * qty

    # Fees de exchange
    fee_entrada = notional_entrada * fee_pct
    fee_salida  = notional_salida  * fee_pct

    # Slippage estimado (entrada + salida)
    if incluir_slippage:
        slippage_total = (notional_entrada + notional_salida) * SLIPPAGE_PCT
    else:
        slippage_total = 0.0

    # Funding rate (solo si hold >= 8h — cada periodo completo)
    funding_total = 0.0
    if incluir_funding and hold_hours >= FUNDING_INTERVAL_H:
        n_periodos    = hold_hours / FUNDING_INTERVAL_H
        notional_avg  = (notional_entrada + notional_salida) / 2.0
        funding_total = notional_avg * FUNDING_RATE_8H_BASE * n_periodos

    costo_total = fee_entrada + fee_salida + slippage_total + funding_total
    costo_pct   = costo_total / notional_entrada * 100 if notional_entrada > 0 else 0.0

    return {
        "fee_entrada"   : round(fee_entrada,    6),
        "fee_salida"    : round(fee_salida,      6),
        "slippage_total": round(slippage_total,  6),
        "funding_total" : round(funding_total,   6),
        "costo_total"   : round(costo_total,     6),
        "costo_pct"     : round(costo_pct,       4),
    }


def calcular_pnl_realista(
    entry_price : float,
    exit_price  : float,
    qty         : float,
    direction   : str   = "LONG",
    hold_hours  : float = 0.0,
    order_type  : str   = "taker",
) -> dict:
    """
    Calcula el PnL realista incluyendo todos los costos de Binance Futures.

    Incluye comparación directa con el modelo legacy del bot (0.1% round-trip)
    para cuantificar el impacto del cambio.

    Retorna dict con:
      pnl_bruto       : ganancia/pérdida bruta sin costos
      pnl_neto_real   : PnL descontando fees + slippage + funding reales
      pnl_neto_legacy : PnL con el modelo anterior (0.1% round-trip)
      diferencia      : pnl_neto_real - pnl_neto_legacy (siempre positivo)
      costos          : dict detallado de costos (de calcular_fees())
      fee_legacy      : total de fees con modelo legacy
    """
    # PnL bruto (sin costos)
    if direction == "LONG":
        pnl_bruto = (exit_price - entry_price) * qty
    else:
        pnl_bruto = (entry_price - exit_price) * qty

    # Costos reales
    costos = calcular_fees(
        entry_price  = entry_price,
        exit_price   = exit_price,
        qty          = qty,
        hold_hours   = hold_hours,
        direction    = direction,
        order_type   = order_type,
    )

    pnl_neto_real = pnl_bruto - costos["costo_total"]

    # Modelo legacy: 0.1% aplicado sobre el notional de entrada solamente
    # (así lo calculaba _calc_pnl en paper_trader: ROUND_TRIP_FEE * entry * qty)
    fee_legacy      = FEE_LEGACY * entry_price * qty
    pnl_neto_legacy = pnl_bruto - fee_legacy

    diferencia = pnl_neto_real - pnl_neto_legacy

    return {
        "pnl_bruto"       : round(pnl_bruto,          4),
        "pnl_neto_real"   : round(pnl_neto_real,       4),
        "pnl_neto_legacy" : round(pnl_neto_legacy,     4),
        "diferencia"      : round(diferencia,           4),
        "costos"          : costos,
        "fee_legacy"      : round(fee_legacy,           6),
    }
