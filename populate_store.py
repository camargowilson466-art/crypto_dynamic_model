"""
populate_store.py
=================
Descarga historial completo de 180 días para los top-200 pares por volumen.
Ejecutar UNA vez antes de arrancar el bot en modo live.

    cd crypto_dynamic_model
    python populate_store.py

Tiempo estimado primera vez: 20-45 minutos.
Ejecuciones siguientes (incremental): < 1 minuto.
"""

import sys
sys.path.insert(0, "crypto_dynamic_model")

from data.market_store import get_store

store = get_store()

print("=== POPULATE STORE ===")
print("Descargando historial 180d para 200 pares...")
print("(Si ya hay datos, solo descargará candles nuevas)\n")

resumen = store.update_all(top_n=200, verbose=True)

print("\n=== RESULTADO ===")
print(f"  Pares OK:      {resumen['pares_ok']}")
print(f"  Pares error:   {resumen['pares_error']}")
print(f"  Velas nuevas:  {resumen['velas_nuevas']}")
print(f"  Primera vez:   {resumen['primera_vez']}")

st = store.status()
print(f"\n  Archivos 15m:  {st['archivos_15m']}")
print(f"  Archivos 1h:   {st['archivos_1h']}")
print(f"  Tamaño total:  {st['tamanio_mb']:.1f} MB")
print("\nStore listo. Arranca el bot con: python main.py")
