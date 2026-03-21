"""
train_ai.py — Script de entrenamiento completo
===============================================
Entrena CandlePatternAI y muestra reporte final.
Ejecutar despues de sampler.py

Uso:
  python training/train_ai.py
  python training/train_ai.py --horizon 4 --threshold 0.008
"""

import sys
import argparse
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

# UTF-8 en consola Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt= "%H:%M:%S",
)

from training.ai_entry import CandlePatternAI, SAMPLE_DIR, MODEL_DIR


def parse_args():
    p = argparse.ArgumentParser(
        description="Entrenar CandlePatternAI con datos del sampler"
    )
    p.add_argument(
        "--horizon",
        type    = int,
        default = 4,
        help    = "Velas adelante para generar label (default: 4)",
    )
    p.add_argument(
        "--threshold",
        type    = float,
        default = 0.008,
        help    = "Movimiento minimo para LONG/SHORT (default: 0.008 = 0.8%%)",
    )
    return p.parse_args()


def verify_dataset():
    """Verifica que el dataset del sampler existe y es valido."""
    import glob, json

    meta_path = SAMPLE_DIR / "metadata.json"
    if not meta_path.exists():
        print()
        print("ERROR: metadata.json no encontrado.")
        print(f"  Buscado en: {meta_path}")
        print("  Correr primero: python training/sampler.py")
        sys.exit(1)

    with open(meta_path) as f:
        meta = json.load(f)

    files = glob.glob(str(SAMPLE_DIR / "*.parquet"))

    print()
    print("╔══════════════════════════════════════════╗")
    print("║   DATASET DEL SAMPLER                   ║")
    print("╠══════════════════════════════════════════╣")
    print(f"║  Tokens            : {meta.get('n_tokens_ok', meta.get('n_tokens', '?')):>6}              ║")
    print(f"║  Total velas       : {meta.get('total_velas', 0):>9,}         ║")
    print(f"║  Correlacion final : {meta.get('correlacion_final', 0):.3f}               ║")
    print(f"║  Archivos parquet  : {len(files):>6}              ║")
    print("╚══════════════════════════════════════════╝")
    print()

    if meta.get("correlacion_final", 1.0) >= 0.6:
        print("ADVERTENCIA: correlacion entre tokens >= 0.6")
        print("  Los tokens no son suficientemente diversos.")

    if meta.get("total_velas", 0) < 100_000:
        print("ADVERTENCIA: pocas velas en el dataset.")
        print("  Considera correr sampler.py con mas tokens.")

    if not files:
        print("ERROR: no hay archivos parquet.")
        sys.exit(1)

    return meta, len(files)


if __name__ == "__main__":
    args = parse_args()

    print()
    print("╔══════════════════════════════════════════╗")
    print("║   ENTRENAMIENTO CandlePatternAI         ║")
    print("║   LightGBM Multi-timeframe              ║")
    print("╚══════════════════════════════════════════╝")

    meta, n_files = verify_dataset()

    print(f"  horizon   = {args.horizon} velas")
    print(f"  threshold = {args.threshold:.1%}")
    print()

    ai = CandlePatternAI()
    ai.train(
        horizon   = args.horizon,
        threshold = args.threshold,
    )
    ai.save()

    # Verificar modelo guardado
    import pickle, os
    model_path = MODEL_DIR / "candle_ai.pkl"
    if model_path.exists():
        size_mb = os.path.getsize(model_path) / 1_048_576
        with open(model_path, "rb") as f:
            saved = pickle.load(f)

        print()
        print("╔══════════════════════════════════════════╗")
        print("║   ENTRENAMIENTO COMPLETADO              ║")
        print("╠══════════════════════════════════════════╣")
        print(f"║  Modelos guardados : {list(saved['models'].keys())}  ║")
        print(f"║  Archivo           : candle_ai.pkl      ║")
        print(f"║  Tamano            : {size_mb:.1f} MB               ║")
        print("╠══════════════════════════════════════════╣")
        for tf, m in saved["metrics"].items():
            ok = (
                m["precision_long"]  >= 0.60
                and m["precision_short"] >= 0.60
            )
            mark = "OK" if ok else "REVISAR"
            print(
                f"║  {tf:>3}  "
                f"L:{m['precision_long']:.1%}  "
                f"S:{m['precision_short']:.1%}  "
                f"F1:{m['f1_macro']:.1%}  "
                f"{mark:>7}  ║"
            )
        print("╠══════════════════════════════════════════╣")
        print("║  Siguiente paso:                        ║")
        print("║    Integrar en trading/risk_engine.py   ║")
        print("║    (solo si precision >= 60%)           ║")
        print("╚══════════════════════════════════════════╝")
        print()
    else:
        print("ERROR: el modelo no se guardo correctamente.")
        sys.exit(1)
