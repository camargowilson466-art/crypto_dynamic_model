import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

def smoke_test():
    import numpy as np
    import pandas as pd

    SEP = "-" * 52
    print(f"\n  SMOKE TEST -- sin conexion a Binance")
    print(f"  {SEP}")

    checks = []

    # 1. Imports principales
    try:
        from scanner.momentum_scanner import run_scanner
        from scanner.live_mode        import run_live_display
        checks.append(("Imports principales",               True,  ""))
    except Exception as e:
        checks.append(("Imports principales",               False, str(e)))

    # 2. Modulo parabola
    try:
        from analysis.parabola_detector import detect_parabola
        t    = np.arange(30)
        c    = 0.005 + 0.0001*t + 0.00001*t**2
        curv = detect_parabola(c)
        checks.append(("detect_parabola()",                 True,  f"curv={curv:.4f}"))
    except Exception as e:
        checks.append(("detect_parabola()",                 False, str(e)))

    # 3. Modulo jens
    try:
        from analysis.jens_score import calculate_jens_score
        closes = 0.005 + np.linspace(0, 0.002, 200)
        df = pd.DataFrame({
            "open":   np.roll(closes, 1),
            "high":   closes * 1.002,
            "low":    closes * 0.998,
            "close":  closes,
            "volume": np.full(200, 2e6),
        })
        res = calculate_jens_score(df, atr=0.00010)
        checks.append(("calculate_jens_score()",            True,
                       f"score={res['score']:.1f} [{res['quality']}]"))
    except Exception as e:
        checks.append(("calculate_jens_score()",            False, str(e)))

    # 4. Caso VANRY completo
    try:
        from analysis.parabola_detector import (
            detect_parabola, is_parabolic_inicio)
        base  = np.full(20, 0.0050)
        t2    = np.arange(10)
        pump  = 0.0052 + 0.0001*t2 + 0.000015*t2**2
        c2    = np.concatenate([base, pump])
        curv2 = detect_parabola(c2)
        ok    = is_parabolic_inicio(curv2, 3.2, "ACELERANDO", 85)
        checks.append(("Caso VANRY end-to-end",             True,
                       f"curv={curv2:.4f} inicio={ok}"))
    except Exception as e:
        checks.append(("Caso VANRY end-to-end",             False, str(e)))

    # 5. Trading modules (opcionales)
    try:
        from trading.risk_engine  import RiskEngine
        from trading.paper_trader import PaperTrader
        checks.append(("Modulos trading",                   True,  ""))
    except ImportError:
        checks.append(("Modulos trading",                   None,
                       "No implementados aun -- OK"))
    except Exception as e:
        checks.append(("Modulos trading",                   False, str(e)))

    # Resultados
    print()
    ok_count = err_count = 0
    for name, status, detail in checks:
        icon = "OK " if status is True else "ERR" if status is False else "WRN"
        det  = f"  ({detail})" if detail else ""
        print(f"  [{icon}]  {name}{det}")
        if status is True:  ok_count  += 1
        if status is False: err_count += 1

    print(f"\n  {SEP}")
    if err_count == 0:
        print(f"  SMOKE TEST PASADO -- {ok_count} checks OK")
        print(f"  Bot listo para correr")
    else:
        print(f"  SMOKE TEST FALLIDO -- {err_count} errores criticos")
        print(f"  Corregir antes de usar el bot")
    print(f"  {SEP}\n")


if __name__ == "__main__":
    smoke_test()
