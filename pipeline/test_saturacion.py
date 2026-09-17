"""
test_saturacion.py
===================
Revisa si alguna banda de una toma especifica llego a saturar el sensor
(valores muy cerca del maximo de 16 bits = 65535), lo cual invalidaria
esos pixeles independientemente de cualquier correccion posterior.

Ajusta CARPETA_TOMA mas abajo y corre: python test_saturacion.py
"""

import importlib.util
from pathlib import Path

import numpy as np
import tifffile

spec = importlib.util.spec_from_file_location("lote", "05_lote_indices.py")
lote = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lote)


# ============================================================
# Ajusta esto a la toma que quieras revisar
# ============================================================
CARPETA_TOMA = Path(
    r"C:\Users\vic_a\Documents\Chlorophyll_Image_Analysis\datos"
    r"\planta_01\visita_2026-07-20"
)


if __name__ == "__main__":
    prefijo = lote.encontrar_prefijo(CARPETA_TOMA)
    print(f"Prefijo: {prefijo}\n")

    for banda in ["G", "R", "RE", "NIR"]:
        ruta = CARPETA_TOMA / f"{prefijo}_{banda}.TIF"
        img = tifffile.imread(str(ruta))
        saturados = int(np.sum(img > 60000))
        pct_saturados = 100 * saturados / img.size
        print(f"{banda:3s}: max={int(img.max()):6d}  "
              f"p99.9={np.percentile(img, 99.9):8.0f}  "
              f"pixeles>60000={saturados:8d} ({pct_saturados:.2f}%)")

    print("\nSi 'max' anda cerca de 65535 y el % de pixeles saturados es "
          "notorio (no solo un puñado), hay saturacion real que puede "
          "estar afectando el indice en esa zona.")
