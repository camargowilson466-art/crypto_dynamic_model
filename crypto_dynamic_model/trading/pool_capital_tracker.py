"""
pool_capital_tracker.py — Gestor de capital para los dos pools del PTC
======================================================================
Pool A : capital reservado para baskets de scalp rapido (5 min)
Pool B : capital para trades individuales con TP/SL (logica original)

Invariantes de diseño:
  - pool_a_total + pool_b_total == capital_total
  - pool_a_desplegado <= pool_a_total  (el tracker no valida esto — lo hace can_open)
  - pnl_actual de cada Posicion es PRE-CALCULADO por el scanner,
    NUNCA se calcula dentro de un lock (riesgo de timeout de red)
  - Solo se guardan fuentes — nunca valores derivados — en el JSON
"""

import json
import os
import threading
from datetime import datetime, timezone

_DATA_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")
_PCT_FILE  = os.path.join(_DATA_DIR, "pool_capital.json")


class PoolCapitalTracker:

    def __init__(self, capital_total: float,
                 pct_pool_a: float = 0.40,
                 pct_pool_b: float = 0.60):
        # RLock: permite re-adquisicion desde el mismo thread sin deadlock
        self._lock = threading.RLock()

        self.capital_total = capital_total
        self.pool_a_total  = capital_total * pct_pool_a
        self.pool_b_total  = capital_total * pct_pool_b

        self.pool_a_desplegado = 0.0
        self.pool_b_desplegado = 0.0

        self.pool_a_daily_loss = 0.0
        self.pool_b_daily_loss = 0.0

        # pnl_actual de cada posicion es pre-calculado por el scanner
        # y actualizado periodicamente — NUNCA calculado dentro del lock
        self.posiciones_abiertas_pool_a: list = []
        self.posiciones_abiertas_pool_b: list = []

        # Flag para postponer reset diario si hay basket activo al dar las 00:00 UTC
        self.reset_pending_after_basket = False

    # ── Capital disponible ────────────────────────────────────────────────────

    @property
    def pool_a_disponible(self) -> float:
        with self._lock:
            # Solo ajusta con perdidas flotantes (conservador)
            # pnl_actual es un campo pre-calculado, nunca genera llamadas de red
            pnl_flotante = sum(p.pnl_actual for p in self.posiciones_abiertas_pool_a)
            ajuste = min(pnl_flotante, 0)
            return self.pool_a_total - self.pool_a_desplegado + ajuste

    @property
    def pool_b_disponible(self) -> float:
        with self._lock:
            pnl_flotante = sum(p.pnl_actual for p in self.posiciones_abiertas_pool_b)
            ajuste = min(pnl_flotante, 0)
            return self.pool_b_total - self.pool_b_desplegado + ajuste

    def puede_abrir_pool_a(self, size: float) -> bool:
        return self.pool_a_disponible >= size

    def puede_abrir_pool_b(self, size: float) -> bool:
        return self.pool_b_disponible >= size

    # ── Registro de operaciones ───────────────────────────────────────────────

    def registrar_apertura(self, pool: str, size: float, posicion) -> None:
        with self._lock:
            if pool == "A":
                self.pool_a_desplegado += size
                self.posiciones_abiertas_pool_a.append(posicion)
            else:
                self.pool_b_desplegado += size
                self.posiciones_abiertas_pool_b.append(posicion)
        self.save()

    def revertir_apertura(self, pool: str, size: float, posicion) -> None:
        """
        Revierte apertura fallida sin registrarla como perdida
        ni afectar daily_loss. Usado cuando open_basket() falla
        despues de haber registrado algunas posiciones parcialmente.
        """
        with self._lock:
            if pool == "A":
                self.pool_a_desplegado = max(0.0, self.pool_a_desplegado - size)
                self.posiciones_abiertas_pool_a = [
                    p for p in self.posiciones_abiertas_pool_a
                    if p.symbol != posicion.symbol
                ]
            else:
                self.pool_b_desplegado = max(0.0, self.pool_b_desplegado - size)
                self.posiciones_abiertas_pool_b = [
                    p for p in self.posiciones_abiertas_pool_b
                    if p.symbol != posicion.symbol
                ]
        self.save()

    def registrar_cierre(self, pool: str, size: float,
                         pnl_neto: float, posicion) -> None:
        with self._lock:
            if pool == "A":
                self.pool_a_desplegado = max(0.0, self.pool_a_desplegado - size)
                self.posiciones_abiertas_pool_a = [
                    p for p in self.posiciones_abiertas_pool_a
                    if p.symbol != posicion.symbol
                ]
                if pnl_neto < 0:
                    self.pool_a_daily_loss += abs(pnl_neto)
            else:
                self.pool_b_desplegado = max(0.0, self.pool_b_desplegado - size)
                self.posiciones_abiertas_pool_b = [
                    p for p in self.posiciones_abiertas_pool_b
                    if p.symbol != posicion.symbol
                ]
                if pnl_neto < 0:
                    self.pool_b_daily_loss += abs(pnl_neto)
        self.save()

    # ── Reset diario ──────────────────────────────────────────────────────────

    def reset_daily_loss(self, basket_activo: bool = False) -> None:
        """
        Resetea contadores a las 00:00 UTC.
        Si hay basket activo, pospone hasta que cierre para no perder
        perdidas del basket en curso sin contabilizar.
        """
        if basket_activo:
            self.reset_pending_after_basket = True
            return
        with self._lock:
            self.pool_a_daily_loss = 0.0
            self.pool_b_daily_loss = 0.0
            self.reset_pending_after_basket = False
        self.save()

    def aplicar_reset_pendiente_si_corresponde(self) -> None:
        if self.reset_pending_after_basket:
            self.reset_daily_loss(basket_activo=False)

    # ── Persistencia ─────────────────────────────────────────────────────────

    def save(self) -> None:
        """Solo guarda fuentes — nunca valores derivados."""
        os.makedirs(_DATA_DIR, exist_ok=True)
        data = {
            "capital_total":              self.capital_total,
            "pool_a_total":               self.pool_a_total,
            "pool_b_total":               self.pool_b_total,
            "pool_a_desplegado":          self.pool_a_desplegado,
            "pool_b_desplegado":          self.pool_b_desplegado,
            "pool_a_daily_loss":          self.pool_a_daily_loss,
            "pool_b_daily_loss":          self.pool_b_daily_loss,
            "reset_pending_after_basket": self.reset_pending_after_basket,
        }
        try:
            with open(_PCT_FILE, "w") as f:
                json.dump(data, f, indent=2)
        except Exception:
            pass  # no interrumpir el flujo por error de disco

    @classmethod
    def load(cls, capital_total: float,
             pct_pool_a: float = 0.40,
             pct_pool_b: float = 0.60) -> "PoolCapitalTracker":
        """
        Carga desde disco si existe. Solo restaura contadores —
        las posiciones abiertas se re-registran desde BasketManager.on_startup().
        """
        try:
            with open(_PCT_FILE) as f:
                data = json.load(f)
            tracker = cls(capital_total, pct_pool_a, pct_pool_b)
            tracker.pool_a_daily_loss          = data.get("pool_a_daily_loss", 0.0)
            tracker.pool_b_daily_loss          = data.get("pool_b_daily_loss", 0.0)
            tracker.reset_pending_after_basket = data.get("reset_pending_after_basket", False)
            return tracker
        except FileNotFoundError:
            return cls(capital_total, pct_pool_a, pct_pool_b)
        except Exception:
            return cls(capital_total, pct_pool_a, pct_pool_b)

    # ── Status para el dashboard ──────────────────────────────────────────────

    def get_status(self) -> dict:
        return {
            "capital_total":       self.capital_total,
            "pool_a_total":        self.pool_a_total,
            "pool_b_total":        self.pool_b_total,
            "pool_a_desplegado":   self.pool_a_desplegado,
            "pool_b_desplegado":   self.pool_b_desplegado,
            "pool_a_disponible":   self.pool_a_disponible,
            "pool_b_disponible":   self.pool_b_disponible,
            "pool_a_daily_loss":   self.pool_a_daily_loss,
            "pool_b_daily_loss":   self.pool_b_daily_loss,
            "n_pos_a":             len(self.posiciones_abiertas_pool_a),
            "n_pos_b":             len(self.posiciones_abiertas_pool_b),
        }
