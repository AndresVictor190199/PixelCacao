"""
22_ingesta_mision4.py
=====================
Incorpora la Mision 4 (2026-08-04) a `datos/` y genera su mascara SAM2
DIRECTAMENTE sobre la foto RGB nativa, para que los scripts 19 y 20 (severidad
por color) la puedan procesar. El script 21 (GNDVI) la omite: no hay NIR.

POR QUE ES UN CAMINO APARTE
---------------------------
La Mision 4 solo tiene la foto RGB (`*_D.JPG`); las 4 bandas MS no se
guardaron (ver CLAUDE.md, "4 visitas"). Sin banda G no hay homografia RGB->MS,
sin cubo no hay marco MS y sin NIR no hay crecimiento por NIR ni filtro de
sombra. Por eso la mascara de M4 vive en el MARCO RGB NATIVO (5280x3956), no en
el marco MS (2592x1944) de las Misiones 1-3. La clave `forma` del .npz lo dice,
y los scripts 19/20 lo detectan por la ausencia de `*_MS_G.TIF`.

PASOS
-----
  1. Copia (no mueve) cada JPG de `datos_crudos/Mision4_040822026/...` a
     `datos/planta_XX/visita_2026-08-04/`. El nombre original DJI se conserva:
     es la misma convencion de las Misiones 1-3 y los scripts buscan `*_D.JPG`.
     El mapeo foto -> planta es `MISION_4` del script 16 (numero de piedras).
  2. SAM2 con prompt de caja sobre la foto nativa. La caja NO es la del prior
     ExG a secas (`11.segmentar_rgb_sam2`): en M4 hay hoja canela con ExG
     negativo y esa caja se quedaba corta (medido: cubria 69 % del follaje de
     planta_02 y 83 % de planta_05). Tampoco la del follaje por tono del 16 a
     secas: recoge manchas de los bordes y la caja abarca media lona (SAM2
     segmentaba la LONA en 5 de 8). Se usan los componentes del follaje del 16
     CONECTADOS al prior ExG: cobertura del follaje 94-99 %, score 0.87-0.97.
  3. `prod_sam2` = SAM2 menos pixeles de lona azul menos pixeles V < 30.
     Es el analogo, sin NIR, de lo que produccion hace en M1-M3 (veto de lona
     + filtro de sombra por NIR): SAM2 rellena la maceta, cuya tierra negra
     caeria como "necrosis" en el 19 e inflaria la severidad. La capa `sam2`
     cruda se guarda al lado para poder comparar.

LIMITACION: la mascara de M4 NO es metodologicamente identica a la de M1-M3
(sin crecimiento NIR, filtro de sombra por brillo visible en vez de NIR). Las
severidades por color de M4 son comparables en tendencia, no al decimal.

Uso (desde pipeline/):
    python 22_ingesta_mision4.py
"""
import importlib.util
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))
import rutas


def _importar(ruta, nombre):
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MR = _importar(BASE / "11_mascara_rgb.py", "mr")
S16 = _importar(BASE / "16_color_rgb_misiones.py", "s16")

FECHA_M4 = S16.FECHA_M4
LONA_H, LONA_S_MIN = (100, 135), 50     # mismo criterio que la referencia de fondo (5a ronda)
V_MIN_OSCURO = 30                        # tierra de la maceta / sombra profunda


def caja_prompt(rgb):
    """Caja = follaje (verde + senescente, script 16) conectado al prior ExG."""
    prior = MR.segmentar_rgb_exg(rgb)
    follaje = S16.mascara_follaje(rgb)
    semilla = cv2.dilate(prior.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)
    cerrado = cv2.morphologyEx(follaje.astype(np.uint8), cv2.MORPH_CLOSE,
                               np.ones((31, 31), np.uint8))
    n, etiq, _, _ = cv2.connectedComponentsWithStats(cerrado, connectivity=8)
    conectados = [i for i in range(1, n) if semilla[etiq == i].any()]
    zona = np.isin(etiq, conectados) | prior
    x, y, w, h = cv2.boundingRect(zona.astype(np.uint8))
    return np.array([x, y, x + w, y + h]), follaje


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    pred = MR.predictor_sam2()
    carpeta_npz = rutas.segmentacion("mascaras")
    print(f"=== Ingesta de la Mision 4 ({FECHA_M4}) -- SAM2 sobre RGB nativo ===")
    for planta, nombre in S16.MISION_4.items():
        origen = S16.M4_DIR / nombre
        destino_dir = rutas.DATOS / planta / f"visita_{FECHA_M4}"
        destino_dir.mkdir(parents=True, exist_ok=True)
        destino = destino_dir / nombre
        if not destino.exists():
            shutil.copy2(origen, destino)
        rgb = np.array(Image.open(destino).convert("RGB"))

        caja, follaje = caja_prompt(rgb)
        pred.set_image(rgb)
        m, score, _ = pred.predict(box=caja[None, :], multimask_output=False)
        sam2 = m[0].astype(bool)

        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        lona = ((hsv[..., 0] >= LONA_H[0]) & (hsv[..., 0] <= LONA_H[1])
                & (hsv[..., 1] > LONA_S_MIN))
        oscuro = hsv[..., 2] < V_MIN_OSCURO
        prod = sam2 & ~lona & ~oscuro

        n = max(int(sam2.sum()), 1)
        print(f"  {planta} <- {nombre} | score {float(score[0]):.3f} | caja {caja.tolist()} | "
              f"SAM2 {sam2.sum():,} px, cubre {100 * (sam2 & follaje).sum() / max(follaje.sum(), 1):.1f} "
              f"% del follaje | veto lona {100 * (sam2 & lona).sum() / n:.2f} % | "
              f"veto V<{V_MIN_OSCURO} {100 * (sam2 & oscuro & ~lona).sum() / n:.2f} % | "
              f"prod_sam2 {prod.sum():,} px")
        np.savez_compressed(carpeta_npz / f"{planta}_{FECHA_M4}_mascaras.npz",
                            forma=np.array(prod.shape),
                            sam2=np.packbits(sam2), prod_sam2=np.packbits(prod))
    print(f"\nFotos en {rutas.DATOS}/planta_XX/visita_{FECHA_M4}/, mascaras en {carpeta_npz}")


if __name__ == "__main__":
    main()
