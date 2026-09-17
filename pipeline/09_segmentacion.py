"""
09_segmentacion.py
===================
Segmentacion de la planta con backends intercambiables, para reemplazar la
parte de la mascara que resuelve "esto es planta o es fondo".

POR QUE HACE FALTA
------------------
La mascara actual (`mascara_hoja()` en el script 02) contesta esa pregunta
por via ESPECTRAL, y ahi es justo donde falla: en este dataset el fondo
(lona azul) da NDVI=0.697 vs. 0.715 de hoja sana. Hubo que apilar tres
parches encima -- criterio CI_RE, apertura extra y filtro de tamano de
region -- y aun asi descarta hoja real desconectada.

Un segmentador de objetos ataca el problema por via GEOMETRICA (forma,
borde, textura), que es informacion INDEPENDIENTE de la espectral. Para una
planta compacta y centrada sobre una lona uniforme, es un problema facil.

ARQUITECTURA
------------
La segmentacion de objeto NO reemplaza a toda la mascara: reemplaza solo el
paso de fondo. Los filtros de sombra propia y de reflejo especular siguen
siendo necesarios, porque contestan otra pregunta ("este pixel de planta es
usable"), no la de fondo. El flujo hibrido queda:

    objeto (grabcut/sam)  ->  filtro de sombra  ->  filtro especular

y desaparecen el criterio CI_RE, la apertura extra y el filtro de tamano de
region, que existian solo para compensar la debilidad espectral.

BACKENDS
--------
    "espectral"  la mascara actual del script 02 (referencia de comparacion)
    "grabcut"    OpenCV GrabCut. Sin dependencias nuevas, corre en segundos.
    "sam"        SAM / SAM2 / MobileSAM. Requiere torch + pesos; se activa
                 solo si estan instalados (ver notas al final del archivo).

Uso:
    python 09_segmentacion.py            compara backends sobre las 24 tomas
    from importlib ... import segmentar  para usarlo desde otro script

Requisitos: numpy, opencv-python (ya presentes). SAM es opcional.
"""

import importlib.util
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).parent
import sys
sys.path.insert(0, str(Path(__file__).parent))
import rutas


def _importar(ruta, nombre):
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


prep = _importar(BASE / "01_preprocesamiento.py", "prep")
seg = _importar(BASE / "02_mascara_e_indices.py", "seg")

IDX = seg.IDX


# --------------------------------------------------------------------------
# PASO 9.1 - COMPOSICION EN FALSO COLOR (entrada de los segmentadores)
# --------------------------------------------------------------------------

def falso_color(cubo, bandas=("NIR", "RE", "R")):
    """
    Convierte el cubo de 4 bandas a una imagen RGB de 8 bits.

    Tanto GrabCut como SAM esperan una imagen de 3 canales de 8 bits: no
    saben nada de reflectancia. Se usa NIR-RE-R porque maximiza el contraste
    planta/lona (la vegetacion sale roja intensa, la lona azul queda oscura),
    que es lo unico que necesita un segmentador que trabaja por forma y borde.

    Importante: se compone a partir de las bandas YA CO-REGISTRADAS del cubo,
    no de la camara RGB del M3M. Eso evita tener que registrar un sensor
    fisico distinto -- que era la objecion que habia archivado esta via.

    Los NaN (pixeles saturados) se rellenan con la mediana de su banda: solo
    afecta a la busqueda del contorno, no a los indices, que se calculan
    despues sobre el cubo original intacto.
    """
    canales = []
    for b in bandas:
        x = cubo[..., IDX[b]].astype(np.float64)
        if np.isnan(x).any():
            x = np.where(np.isnan(x), np.nanmedian(x), x)
        lo, hi = np.nanpercentile(x, [2, 98])
        x = np.clip((x - lo) / (hi - lo + 1e-9), 0, 1)
        canales.append((x * 255).astype(np.uint8))
    return np.dstack(canales)


def _limpiar(mascara, cierre_px=7):
    """Cierra huecos, quita motas y se queda con la region conectada mayor."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cierre_px, cierre_px))
    m = cv2.morphologyEx(mascara.astype(np.uint8), cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return m.astype(bool)
    mayor = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return etiquetas == mayor


# --------------------------------------------------------------------------
# PASO 9.2 - BACKEND: GRABCUT
# --------------------------------------------------------------------------

def segmentar_grabcut(cubo, margen=0.12, iteraciones=5, escala=4):
    """
    GrabCut de OpenCV: corte de grafo con un rectangulo como inicializacion.

    Encaja bien con este montaje concreto porque el problema es facil desde
    el punto de vista geometrico: UN objeto compacto, centrado, sobre un
    fondo casi uniforme. GrabCut modela fondo y objeto como mezclas de
    gaussianas en color y busca el corte de minima energia; con una planta
    roja sobre lona oscura en falso color, converge en pocas iteraciones.

    `margen` es la fraccion del encuadre que se declara fondo seguro por
    cada lado. 0.12 es conservador: la planta nunca llega al borde en estas
    tomas (ver los recortes de la seccion de mapas).

    `escala` reduce la imagen antes de segmentar y devuelve la mascara al
    tamano original. GrabCut construye un grafo con un nodo por pixel, asi
    que su coste crece con el area: a resolucion completa (2592x1944 = 5 Mpx)
    tarda ~90 s por toma, y con escala=4 baja a ~4 s. La perdida de precision
    es de +/-4 px en el contorno, que es irrelevante aqui porque despues se
    erosiona el borde 5 px de todas formas (la orla donde el pixel mezcla
    hoja y fondo no sirve). Poner escala=1 para trabajar a resolucion plena.

    No requiere instalar nada: OpenCV ya es dependencia del pipeline.

    RESULTADO EN ESTE DATASET: NO FUNCIONA. Se dejo implementado porque en
    otro montaje (otro fondo) es una opcion razonable y sin dependencias,
    pero aqui NO debe usarse. Se probaron tres inicializaciones distintas y
    las tres fallan (comprobado visualmente, no solo por metrica):

      1. Rectangulo central (GC_INIT_WITH_RECT): mete la mitad derecha de la
         lona dentro de la mascara. planta_08/M1 daba 1.33 M px contra 294 k
         de la mascara espectral, casi todo lona vacia.
      2. Prior de NDVI: peor todavia (2.5-3.0 M px, IoU 0.11-0.18). Era
         previsible -- el NDVI del fondo es 0.697 y el de hoja sana 0.715
         (ver Problema A), asi que sembrar con NDVI siembra el error.
      3. Prior de CI_RE, que si separa fondo de hoja: sigue fallando
         (IoU 0.00-0.68); GrabCut se expande desde la semilla hacia la lona.

    LA CAUSA no es la inicializacion, es la imagen de entrada. GrabCut
    modela fondo y objeto como mezclas de gaussianas EN COLOR. En el falso
    color NIR-RE-R la lona es marron-rojiza y la planta roja-naranja: poco
    contraste. Y el gradiente de iluminacion sobre la lona abarca MAS
    variacion de color que la que separa planta de lona. Con eso, cualquier
    agrupamiento por color mete parte de la lona en el objeto.

    Esto acota bien el problema: hace falta un segmentador que use rasgos
    aprendidos de objeto y borde, no estadistica de color por pixel. Es
    justo la diferencia de SAM (ver segmentar_sam mas abajo).
    """
    img = falso_color(cubo)
    h0, w0 = img.shape[:2]
    if escala > 1:
        img = cv2.resize(img, (w0 // escala, h0 // escala), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    rect = (int(w * margen), int(h * margen),
            int(w * (1 - 2 * margen)), int(h * (1 - 2 * margen)))
    mask = np.zeros((h, w), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(img, mask, rect, bgd, fgd, iteraciones, cv2.GC_INIT_WITH_RECT)
    obj = np.isin(mask, [cv2.GC_FGD, cv2.GC_PR_FGD]).astype(np.uint8)
    if escala > 1:
        obj = cv2.resize(obj, (w0, h0), interpolation=cv2.INTER_NEAREST)
    return _limpiar(obj)


# --------------------------------------------------------------------------
# PASO 9.3 - BACKEND: SAM / SAM2 / MobileSAM  (opcional)
# --------------------------------------------------------------------------

def _sam_disponible():
    return (importlib.util.find_spec("torch") is not None
            and (importlib.util.find_spec("sam2") is not None
                 or importlib.util.find_spec("segment_anything") is not None))


def segmentar_sam(cubo, checkpoint=None, modelo="vit_b", puntos=None):
    """
    Segmentacion con SAM (Meta). Se activa solo si torch y los pesos estan
    instalados; si no, avisa y no rompe el pipeline.

    Se le pasa un prompt de puntos en vez de dejarlo en modo automatico:
    con "generar todas las mascaras" habria que decidir despues cual de las
    decenas de regiones es la planta, que es justo el problema que se quiere
    evitar. Con 1 punto positivo en el centro del encuadre y 4 negativos en
    las esquinas (que siempre son lona) la respuesta queda determinada.

    Nota sobre SAM2 frente a SAM1: la mejora principal de SAM2 es la memoria
    temporal para seguir un objeto entre fotogramas de VIDEO. Aqui las tomas
    son 8 plantas distintas fotografiadas 3 veces, no una secuencia, asi que
    esa ventaja no aplica. Para imagen fija sueltan calidad equivalente.
    """
    if not _sam_disponible():
        raise RuntimeError(
            "SAM no esta instalado. Para habilitarlo:\n"
            "  pip install torch torchvision\n"
            "  pip install git+https://github.com/facebookresearch/sam2.git\n"
            "  (o 'pip install mobile-sam' para la variante ligera de ~40 MB)\n"
            "y descargar el checkpoint correspondiente.")

    import torch  # noqa: F401  (solo para confirmar que carga)
    img = falso_color(cubo)
    h, w = img.shape[:2]
    if puntos is None:
        puntos = np.array([[w // 2, h // 2],
                           [int(w * .04), int(h * .04)], [int(w * .96), int(h * .04)],
                           [int(w * .04), int(h * .96)], [int(w * .96), int(h * .96)]])
        etiquetas = np.array([1, 0, 0, 0, 0])
    else:
        etiquetas = np.array([1] * len(puntos))

    if importlib.util.find_spec("sam2") is not None:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        predictor = SAM2ImagePredictor(build_sam2(modelo, checkpoint))
    else:
        from segment_anything import SamPredictor, sam_model_registry
        predictor = SamPredictor(sam_model_registry[modelo](checkpoint=checkpoint))

    predictor.set_image(img)
    mascaras, scores, _ = predictor.predict(point_coords=puntos,
                                            point_labels=etiquetas,
                                            multimask_output=True)
    return _limpiar(mascaras[int(np.argmax(scores))])


# --------------------------------------------------------------------------
# PASO 9.4 - MASCARA HIBRIDA
# --------------------------------------------------------------------------

def mascara_hibrida(cubo, backend="grabcut", pct_sombra=15, pct_especular=99.5,
                    erosion_px=5, **kw):
    """
    Mascara final: objeto segmentado + los dos filtros que siguen haciendo
    falta.

    Lo que se conserva del script 02 y por que:
      - filtro de SOMBRA: la hoja auto-sombreada tiene la misma forma
        espectral pero menos brillo, y sin panel queda subestimada. Nada que
        ver con separar fondo.
      - filtro ESPECULAR: el reflejo de cuticula es reflexion superficial,
        no lleva informacion de pigmento.
      - una EROSION de borde, para quitar la orla donde el pixel mezcla hoja
        y fondo.

    Lo que desaparece y por que:
      - criterio CI_RE, apertura extra y filtro de tamano de region: los tres
        existian para compensar que NDVI/GNDVI no separaban la lona. Con el
        objeto ya delimitado geometricamente, sobran -- y con ellos se va la
        perdida de hoja real desconectada que documentaba el script 02.
    """
    if backend == "espectral":
        return seg.mascara_hoja(cubo, **kw)
    obj = segmentar_grabcut(cubo, **kw) if backend == "grabcut" else segmentar_sam(cubo, **kw)

    if erosion_px:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erosion_px, erosion_px))
        obj = cv2.erode(obj.astype(np.uint8), k, iterations=1).astype(bool)

    NIR = cubo[..., IDX["NIR"]]
    if obj.sum() == 0:
        raise ValueError("La segmentacion de objeto salio vacia.")

    # Los pixeles con NIR saturado (NaN) hay que sacarlos ANTES de los
    # percentiles: un solo NaN hace que np.percentile devuelva NaN y la
    # comparacion siguiente vacie la mascara entera. La mascara espectral del
    # script 02 no sufria esto porque su criterio de vegetacion ya los habia
    # descartado. No se descarta por RE saturada -- eso agravaria el Problema
    # B sin necesidad, porque GNDVI no usa esa banda.
    obj &= np.isfinite(NIR)
    if obj.sum() == 0:
        raise ValueError("Sin pixeles con NIR valido dentro del objeto.")

    obj &= NIR > np.nanpercentile(NIR[obj], pct_sombra)
    brillo = np.nansum(cubo, axis=2)
    obj &= brillo < np.nanpercentile(brillo[obj], pct_especular)
    return obj


def comparar(a, b):
    """IoU y Dice entre dos mascaras booleanas."""
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return {"iou": inter / union if union else np.nan,
            "dice": 2 * inter / (a.sum() + b.sum()) if (a.sum() + b.sum()) else np.nan}


if __name__ == "__main__":
    import pandas as pd

    PLANTAS = [f"planta_{i:02d}" for i in range(1, 9)]
    VISITAS = ["2026-07-06", "2026-07-14", "2026-07-20"]

    print("=" * 66)
    print("Comparacion de backends de segmentacion sobre las 24 tomas")
    print(f"SAM disponible: {'si' if _sam_disponible() else 'no (se omite ese backend)'}")
    print("=" * 66)

    filas = []
    for planta in PLANTAS:
        for visita in VISITAS:
            cubo = np.load(rutas.cubo(planta, visita))
            indices = seg.calcular_indices(cubo)
            m_esp = seg.mascara_hoja(cubo)
            m_gc = mascara_hibrida(cubo, backend="grabcut")

            def med(m):
                v = indices["GNDVI"][m]
                return float(np.median(v[np.isfinite(v)]))

            c = comparar(m_esp, m_gc)
            filas.append({"planta": planta, "visita": visita,
                          "px_espectral": int(m_esp.sum()), "px_grabcut": int(m_gc.sum()),
                          "razon_area": m_gc.sum() / m_esp.sum(),
                          "iou": c["iou"], "dice": c["dice"],
                          "gndvi_espectral": med(m_esp), "gndvi_grabcut": med(m_gc)})
            print(f"  {planta} {visita}: IoU={c['iou']:.3f}  "
                  f"area x{filas[-1]['razon_area']:.2f}  "
                  f"GNDVI {filas[-1]['gndvi_espectral']:.3f} -> {filas[-1]['gndvi_grabcut']:.3f}")

    df = pd.DataFrame(filas)
    df.to_csv(rutas.segmentacion("tablas") / "comparacion_segmentacion.csv", index=False)
    print(f"\ncomparacion_segmentacion.csv  ({len(df)} filas)")
    print(f"\n  IoU medio                  : {df.iou.mean():.3f}")
    print(f"  area GrabCut / espectral   : x{df.razon_area.mean():.2f}")
    print(f"  cambio medio de GNDVI      : {(df.gndvi_grabcut - df.gndvi_espectral).mean():+.4f}")
    print(f"  correlacion entre metodos  : r={df.gndvi_espectral.corr(df.gndvi_grabcut):.3f}")
