"""
ptc_constants.py — Constantes del Portfolio Trailing Capture (PTC)
==================================================================
Pool A : scalp rapido (1-5 min), basket de posiciones simultaneas
Pool B : trades individuales con TP1/TP2/TP3 (logica original)
"""

# ── Basket (Pool A) ───────────────────────────────────────────────────────────
BASKET_SL_PCT             = 0.015   # 1.5% del Pool A → cierre forzado del basket
BASKET_TIMEOUT_SECONDS    = 300     # 5 minutos maximo por ciclo
BASKET_COOLDOWN_SECONDS   = 10      # espera entre ciclos
BASKET_TRAILING_FLOOR_PCT = 0.65    # floor = 65% del peak
BASKET_TARGET_MIN_USD     = 0.80    # target minimo absoluto en dolares
BASKET_TARGET_PCT         = 0.004   # 0.4% del capital desplegado

# ── Costos de transaccion ─────────────────────────────────────────────────────
FEES_PCT      = 0.0004   # 0.04% taker Binance por lado
SLIPPAGE_PCT  = 0.001    # 0.1% slippage estimado conservador

# ── Llenado parcial ───────────────────────────────────────────────────────────
MAX_PENDING_SCANS = 2    # scans de espera para llenado parcial

# ── Cooldowns ─────────────────────────────────────────────────────────────────
TOKEN_COOLDOWN_MINUTES = 5    # cooldown tras SL individual
PD_COOLDOWN_MINUTES    = 30   # cooldown tras deteccion P&D

# ── Leverage Pool A ───────────────────────────────────────────────────────────
LEVERAGE_MAX_POOL_A = 5   # cap de leverage para Pool A (estimacion Y apertura real)

# ── Circuit Breakers Pool A ───────────────────────────────────────────────────
POOL_A_CB_CICLOS    = 3    # ciclos negativos consecutivos → pausa Pool A
POOL_A_CB_PAUSA_MIN = 15   # minutos de pausa tras circuit breaker Pool A

# ── Daily Loss Limits ─────────────────────────────────────────────────────────
POOL_A_DAILY_LOSS_PCT  = 0.03   # 3% del capital Pool A → parar Pool A el dia
POOL_B_DAILY_LOSS_PCT  = 0.04   # 4% del capital Pool B → parar Pool B el dia
GLOBAL_DAILY_LOSS_PCT  = 0.05   # 5% capital total → parar todo
GLOBAL_DRAWDOWN_PCT    = 0.08   # 8% drawdown global → parar todo

# ── Robustez del monitor ──────────────────────────────────────────────────────
BASKET_MONITOR_ERRORS_MAX = 5   # errores consecutivos del monitor → cerrar basket
