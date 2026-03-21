"""
test_history.py — Tests para persistencia de historial CSV (CRYPTO ANALYZER v5.3).

Valida: save_scan_to_history (crea archivo, append, columnas),
load_streaks_from_history (racha consecutiva, corte, archivo inexistente),
encoding UTF-8, CSV corrupto, sin contaminación de archivos de producción.
"""

import pytest
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import scanner.momentum_scanner as ms
from scanner.momentum_scanner import (
    save_scan_to_history,
    load_streaks_from_history,
    SCORE_ACCUMULATION,
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_result(symbol="BTC/USDT", score=50.0, signal="MOMENTUM BUILD",
                 var_1h=0.5, var_24h=2.0, buy_ratio=0.55, price=30000.0):
    return {
        "symbol":    symbol,
        "price":     price,
        "score":     score,
        "signal":    signal,
        "var_1h":    var_1h,
        "var_24h":   var_24h,
        "buy_ratio": buy_ratio,
        "components": {
            "energy":   40.0,
            "momentum": 60.0,
            "atr_comp": 50.0,
            "volume":   55.0,
            "ma_align": 30.0,
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# TEST 1 — Crea archivo si no existe
# ─────────────────────────────────────────────────────────────────────────────

def test_creates_file_if_not_exists(tmp_path, monkeypatch):
    """
    Si el archivo de historial no existe, save_scan_to_history debe crearlo
    con cabecera CSV correcta en la primera escritura.
    """
    csv_path = str(tmp_path / "history.csv")
    monkeypatch.setattr(ms, "HISTORY_FILE", csv_path)

    save_scan_to_history([_make_result()], timestamp="2024-01-01 00:00:00")

    assert os.path.isfile(csv_path), "El archivo debe existir tras la primera escritura"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 2 — Escribe cabecera solo una vez
# ─────────────────────────────────────────────────────────────────────────────

def test_header_written_only_once(tmp_path, monkeypatch):
    """
    La cabecera CSV no debe duplicarse al hacer múltiples appends.
    Dos llamadas → 1 fila de cabecera + 2 filas de datos.
    """
    csv_path = str(tmp_path / "history.csv")
    monkeypatch.setattr(ms, "HISTORY_FILE", csv_path)

    save_scan_to_history([_make_result("ETH/USDT")], timestamp="2024-01-01 00:00:00")
    save_scan_to_history([_make_result("SOL/USDT")], timestamp="2024-01-01 00:01:00")

    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.reader(f))

    header_count = sum(1 for r in rows if r and r[0] == "timestamp")
    assert header_count == 1, "La cabecera debe aparecer exactamente una vez"
    assert len(rows) == 3   # 1 header + 2 data rows


# ─────────────────────────────────────────────────────────────────────────────
# TEST 3 — Append sin sobreescribir
# ─────────────────────────────────────────────────────────────────────────────

def test_append_does_not_overwrite(tmp_path, monkeypatch):
    """
    Llamadas sucesivas deben acumular filas, no reemplazarlas.
    Después de 3 scans debe haber 3 filas de datos.
    """
    csv_path = str(tmp_path / "history.csv")
    monkeypatch.setattr(ms, "HISTORY_FILE", csv_path)

    for i, sym in enumerate(["BTC/USDT", "ETH/USDT", "BNB/USDT"]):
        save_scan_to_history([_make_result(sym)],
                             timestamp=f"2024-01-01 00:0{i}:00")

    with open(csv_path, encoding="utf-8") as f:
        data_rows = [r for r in csv.DictReader(f)]

    assert len(data_rows) == 3
    symbols = [r["symbol"] for r in data_rows]
    assert "BTC/USDT" in symbols
    assert "ETH/USDT" in symbols
    assert "BNB/USDT" in symbols


# ─────────────────────────────────────────────────────────────────────────────
# TEST 4 — Columnas CSV correctas (v5.3)
# ─────────────────────────────────────────────────────────────────────────────

def test_csv_columns_complete(tmp_path, monkeypatch):
    """
    El CSV debe incluir todas las columnas de v5.3:
    timestamp, symbol, price, var_1h, var_24h, buy_ratio,
    score, signal, e_pct, m_pct, a_pct, v_pct, ma_pct.
    """
    csv_path = str(tmp_path / "history.csv")
    monkeypatch.setattr(ms, "HISTORY_FILE", csv_path)

    save_scan_to_history([_make_result()], timestamp="2024-01-01 00:00:00")

    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames

    required = {
        "timestamp", "symbol", "price", "var_1h", "var_24h",
        "buy_ratio", "score", "signal",
        "e_pct", "m_pct", "a_pct", "v_pct", "ma_pct",
    }
    missing = required - set(fieldnames or [])
    assert not missing, f"Columnas faltantes: {missing}"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 5 — Valores guardados correctamente
# ─────────────────────────────────────────────────────────────────────────────

def test_values_saved_correctly(tmp_path, monkeypatch):
    """
    Los valores numéricos y de texto deben guardarse con la precisión correcta.
    buy_ratio con 3 decimales, score con 1, price con hasta 6.
    """
    csv_path = str(tmp_path / "history.csv")
    monkeypatch.setattr(ms, "HISTORY_FILE", csv_path)

    r = _make_result("XRP/USDT", score=63.7, signal="HIGH PROB PUMP",
                     var_24h=3.14, buy_ratio=0.573, price=0.612345)
    save_scan_to_history([r], timestamp="2024-06-15 12:00:00")

    with open(csv_path, encoding="utf-8") as f:
        row = list(csv.DictReader(f))[0]

    assert row["symbol"]    == "XRP/USDT"
    assert row["signal"]    == "HIGH PROB PUMP"
    assert float(row["score"])     == pytest.approx(63.7, abs=0.1)
    assert float(row["var_24h"])   == pytest.approx(3.14, abs=0.01)
    assert float(row["buy_ratio"]) == pytest.approx(0.573, abs=0.001)
    assert float(row["price"])     == pytest.approx(0.612345, abs=1e-6)


# ─────────────────────────────────────────────────────────────────────────────
# TEST 6 — Encoding UTF-8 con símbolos especiales
# ─────────────────────────────────────────────────────────────────────────────

def test_utf8_encoding(tmp_path, monkeypatch):
    """
    Señales con caracteres Unicode (❌, ⚡, ⛔) deben guardarse y leerse
    correctamente en UTF-8 sin UnicodeEncodeError.
    """
    csv_path = str(tmp_path / "history.csv")
    monkeypatch.setattr(ms, "HISTORY_FILE", csv_path)

    r = _make_result(signal="EXHAUSTED ❌")
    try:
        save_scan_to_history([r], timestamp="2024-01-01 00:00:00")
    except UnicodeEncodeError as exc:
        pytest.fail(f"UnicodeEncodeError al guardar: {exc}")

    with open(csv_path, encoding="utf-8") as f:
        row = list(csv.DictReader(f))[0]
    assert "EXHAUSTED" in row["signal"]


# ─────────────────────────────────────────────────────────────────────────────
# TEST 7 — Lista vacía no crashea y no crea archivo
# ─────────────────────────────────────────────────────────────────────────────

def test_empty_results_no_crash(tmp_path, monkeypatch):
    """
    save_scan_to_history([]) no debe lanzar excepción ni crear archivo vacío.
    """
    csv_path = str(tmp_path / "empty_history.csv")
    monkeypatch.setattr(ms, "HISTORY_FILE", csv_path)

    save_scan_to_history([])  # no debe crashear
    assert not os.path.isfile(csv_path), "No debe crear archivo con lista vacía"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 8 — load_streaks sin archivo → dict vacío
# ─────────────────────────────────────────────────────────────────────────────

def test_load_streaks_no_file_returns_empty(tmp_path, monkeypatch):
    """
    Si el archivo de historial no existe, load_streaks_from_history
    debe retornar {} sin error ni excepción.
    """
    csv_path = str(tmp_path / "nonexistent.csv")
    monkeypatch.setattr(ms, "HISTORY_FILE", csv_path)

    streaks = load_streaks_from_history()
    assert streaks == {}


# ─────────────────────────────────────────────────────────────────────────────
# TEST 9 — Racha 0: un único scan → dict vacío (streak mínimo = 2)
# ─────────────────────────────────────────────────────────────────────────────

def test_single_scan_no_streak(tmp_path, monkeypatch):
    """
    Un solo scan no genera racha (mínimo 2 apariciones consecutivas).
    load_streaks_from_history debe retornar {}.
    """
    csv_path = str(tmp_path / "history.csv")
    monkeypatch.setattr(ms, "HISTORY_FILE", csv_path)

    save_scan_to_history([_make_result("BTC/USDT", score=50.0)],
                         timestamp="2024-01-01 00:00:00")

    streaks = load_streaks_from_history()
    assert streaks == {}


# ─────────────────────────────────────────────────────────────────────────────
# TEST 10 — Racha N: N scans consecutivos con score activo
# ─────────────────────────────────────────────────────────────────────────────

def test_streak_n_consecutive_scans(tmp_path, monkeypatch):
    """
    3 scans consecutivos con score >= SCORE_ACCUMULATION → streak = 3.
    """
    csv_path = str(tmp_path / "history.csv")
    monkeypatch.setattr(ms, "HISTORY_FILE", csv_path)

    active_score = float(SCORE_ACCUMULATION) + 5.0   # claramente activo

    for i in range(3):
        save_scan_to_history(
            [_make_result("ETH/USDT", score=active_score)],
            timestamp=f"2024-01-01 00:0{i}:00",
        )

    streaks = load_streaks_from_history()
    assert streaks.get("ETH/USDT", 0) == 3


# ─────────────────────────────────────────────────────────────────────────────
# TEST 11 — Racha se corta cuando score cae bajo el umbral
# ─────────────────────────────────────────────────────────────────────────────

def test_streak_resets_when_score_drops(tmp_path, monkeypatch):
    """
    Secuencia: high, high, LOW, high → racha reciente = 1, no reportada.
    El último scan activo es solo 1 → no llega al mínimo de 2.
    """
    csv_path = str(tmp_path / "history.csv")
    monkeypatch.setattr(ms, "HISTORY_FILE", csv_path)

    active = float(SCORE_ACCUMULATION) + 10.0
    inactive = float(SCORE_ACCUMULATION) - 5.0

    timestamps = [
        "2024-01-01 00:00:00",
        "2024-01-01 00:01:00",
        "2024-01-01 00:02:00",   # caída
        "2024-01-01 00:03:00",
    ]
    scores = [active, active, inactive, active]

    for ts, sc in zip(timestamps, scores):
        save_scan_to_history([_make_result("SOL/USDT", score=sc)], timestamp=ts)

    streaks = load_streaks_from_history()
    # El scan más reciente (ts=00:03:00) tiene score activo pero el anterior (00:02:00) no.
    # La racha desde el más reciente hacia atrás: 1 solo scan → no debe aparecer.
    assert streaks.get("SOL/USDT", 0) < 2


# ─────────────────────────────────────────────────────────────────────────────
# TEST 12 — Racha solo cuenta símbolo con score activo consecutivo MÁS RECIENTE
# ─────────────────────────────────────────────────────────────────────────────

def test_streak_counts_most_recent_window(tmp_path, monkeypatch):
    """
    Secuencia: LOW, LOW, HIGH, HIGH → racha = 2 (los 2 más recientes activos).
    """
    csv_path = str(tmp_path / "history.csv")
    monkeypatch.setattr(ms, "HISTORY_FILE", csv_path)

    active   = float(SCORE_ACCUMULATION) + 10.0
    inactive = float(SCORE_ACCUMULATION) - 5.0

    data = [
        ("2024-01-01 00:00:00", inactive),
        ("2024-01-01 00:01:00", inactive),
        ("2024-01-01 00:02:00", active),
        ("2024-01-01 00:03:00", active),
    ]
    for ts, sc in data:
        save_scan_to_history([_make_result("ADA/USDT", score=sc)], timestamp=ts)

    streaks = load_streaks_from_history()
    assert streaks.get("ADA/USDT", 0) == 2


# ─────────────────────────────────────────────────────────────────────────────
# TEST 13 — Símbolo que no aparece en scan más reciente → racha 0
# ─────────────────────────────────────────────────────────────────────────────

def test_symbol_absent_from_latest_scan_no_streak(tmp_path, monkeypatch):
    """
    Si un símbolo no aparece en el scan más reciente, su racha se corta.
    BTC en 2 scans anteriores, ausente en el más reciente.
    """
    csv_path = str(tmp_path / "history.csv")
    monkeypatch.setattr(ms, "HISTORY_FILE", csv_path)

    active = float(SCORE_ACCUMULATION) + 10.0

    # 2 scans con BTC activo
    save_scan_to_history([_make_result("BTC/USDT", score=active)],
                         timestamp="2024-01-01 00:00:00")
    save_scan_to_history([_make_result("BTC/USDT", score=active)],
                         timestamp="2024-01-01 00:01:00")
    # Scan más reciente sin BTC (solo ETH)
    save_scan_to_history([_make_result("ETH/USDT", score=active)],
                         timestamp="2024-01-01 00:02:00")

    streaks = load_streaks_from_history()
    assert streaks.get("BTC/USDT", 0) == 0


# ─────────────────────────────────────────────────────────────────────────────
# TEST 14 — CSV corrupto no lanza excepción
# ─────────────────────────────────────────────────────────────────────────────

def test_corrupted_csv_returns_empty(tmp_path, monkeypatch):
    """
    Un CSV con contenido inválido (sin cabecera, líneas malformadas) no debe
    lanzar excepción. Retorna {} de forma segura.
    """
    csv_path = str(tmp_path / "corrupted.csv")
    monkeypatch.setattr(ms, "HISTORY_FILE", csv_path)

    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("this is not,valid csv\n\x00\x00\x00\ngarbage data\n")

    try:
        streaks = load_streaks_from_history()
        assert isinstance(streaks, dict)
    except Exception as exc:
        pytest.fail(f"CSV corrupto lanzó excepción: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# TEST 15 — Múltiples símbolos en mismo scan
# ─────────────────────────────────────────────────────────────────────────────

def test_multiple_symbols_same_scan(tmp_path, monkeypatch):
    """
    Un scan con 3 símbolos debe guardar 3 filas con el mismo timestamp.
    """
    csv_path = str(tmp_path / "history.csv")
    monkeypatch.setattr(ms, "HISTORY_FILE", csv_path)

    results = [
        _make_result("BTC/USDT", score=65.0),
        _make_result("ETH/USDT", score=55.0),
        _make_result("BNB/USDT", score=40.0),
    ]
    ts = "2024-03-15 10:00:00"
    save_scan_to_history(results, timestamp=ts)

    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 3
    assert all(r["timestamp"] == ts for r in rows)


# ─────────────────────────────────────────────────────────────────────────────
# TEST 16 — Racha de 2 símbolos independientes en mismo historial
# ─────────────────────────────────────────────────────────────────────────────

def test_two_symbols_independent_streaks(tmp_path, monkeypatch):
    """
    BTC con racha 3, ETH con racha 2 en el mismo historial.
    Las rachas deben calcularse independientemente.
    """
    csv_path = str(tmp_path / "history.csv")
    monkeypatch.setattr(ms, "HISTORY_FILE", csv_path)

    active = float(SCORE_ACCUMULATION) + 10.0

    timestamps = [
        "2024-01-01 00:00:00",
        "2024-01-01 00:01:00",
        "2024-01-01 00:02:00",
    ]
    for i, ts in enumerate(timestamps):
        results = [_make_result("BTC/USDT", score=active)]
        if i >= 1:  # ETH solo en últimos 2 scans
            results.append(_make_result("ETH/USDT", score=active))
        save_scan_to_history(results, timestamp=ts)

    streaks = load_streaks_from_history()
    assert streaks.get("BTC/USDT", 0) == 3
    assert streaks.get("ETH/USDT", 0) == 2
