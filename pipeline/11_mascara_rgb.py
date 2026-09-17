"""
11_mascara_rgb.py
==================
Segmenta la planta sobre la foto RGB y transfiere la mascara al cubo
multiespectral. Resuelve el Problema A por una via completamente distinta a
la espectral.

POR QUE FUNCIONA ESTA VIA
-------------------------
El Problema A existe porque en las bandas MS el fondo (lona azul) es casi
indistinguible de hoja: NDVI 0.697 vs 0.715. En la foto RGB, en cambio, la
lona es azul saturado y la hoja verde: la separacion es trivial. La
dificultad nunca estuvo en el algoritmo de segmentacion sino en la imagen
que se le daba (ver 09_segmentacion.py, donde GrabCut falla sobre el falso
color MS por falta de contraste).

EL PASO QUE HACE FALTA: REGISTRO
--------------------------------
La camara RGB y el modulo multiespectral son sensores FISICOS DISTINTOS del
Mavic 3M, con centro optico y campo de vision propios. NO estan
co-registrados de fabrica:

    RGB : 5280 x 3956 px, campo de vision amplio
    MS  : 2592 x 1944 px, campo mas cerrado (recorte central del RGB)

Medido sobre estas tomas, el marco MS cubre aprox. el 84 % del ancho del RGB
y la escala entre ambos es ~1.63 (no 2.04, que seria la razon de pixeles: esa
cuenta ingenua falla porque los campos de vision son distintos).

El registro se estima con SIFT + RANSAC entre la foto RGB y la banda G
(la mas cercana espectralmente al canal verde del RGB). Se valida por numero
de inliers, no se asume.

QUE SEGMENTADOR USAR
--------------------
    "exg"   (por defecto) indice de exceso de verde sobre el RGB, umbral de
            Otsu. Sin dependencias, ~1 s por toma.
    "sam2"  SAM 2 de Meta con prompt de caja. Requiere torch + checkpoint.

Se comprobo empiricamente sobre estas imagenes que ExG da MEJOR mascara para
este proposito, aunque SAM2 funcione bien (score 0.89-0.98). La razon no es
que SAM2 falle: es que contesta otra pregunta. SAM2 segmenta EL OBJETO
PLANTA, asi que rellena los huecos entre hojas -- y esos huecos contienen
maceta, tierra y sombra, no hoja. ExG sigue el borde de cada hoja, que es lo
que se necesita para promediar indices foliares. SAM2 seria la opcion
correcta si lo que se quisiera medir fuera area de dosel o crecimiento.

Requisitos: numpy, opencv, scikit-image, Pillow, tifffile.
SAM2 opcional: torch + sam2 + checkpoint en modelos/.
"""

import glob
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image
from skimage.filters import threshold_otsu

BASE = Path(__file__).parent
import sys
sys.path.insert(0, str(BASE))
import rutas

MODELOS = rutas.MODELOS


def _importar(ruta, nombre):
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


prep = _importar(BASE / "01_preprocesamiento.py", "prep")
seg = _importar(BASE / "02_mascara_e_indices.py", "seg")


# --------------------------------------------------------------------------
# PASO 11.1 - SEGMENTACION SOBRE RGB
# --------------------------------------------------------------------------

def exceso_de_verde(rgb):
    """
    ExG normalizado: (2G - R - B) / (R + G + B).

    Es alto en vegetacion y NEGATIVO en la lona azul (porque B domina), asi
    que las dos poblaciones quedan a lados opuestos del cero. Medido en estas
    tomas: p99 de hoja = +0.82, p05 de lona = -0.07. Esa separacion es la que
    no existe en las bandas MS.
    """
    f = rgb.astype(np.float32) + 1e-6
    return (2 * f[:, :, 1] - f[:, :, 0] - f[:, :, 2]) / f.sum(2)


def segmentar_rgb_exg(rgb, cierre_px=9, area_min_px=3000):
    """
    Mascara de planta sobre el RGB: Otsu sobre ExG + descarte de motas.

    NO se queda con la region conectada mayor, a proposito. Se probo esa
    version y reproduce exactamente el defecto que tiene la mascara espectral
    del script 02: en las tomas donde el dosel se ve mas fragmentado (hojas
    separadas por sombra), la "region mayor" es un solo racimo de hojas y se
    tira el resto de la planta. Medido: planta_03/M2 caia a 1.6 % del
    encuadre contra 9.0 % en M1, un factor de 6 que no corresponde a ningun
    cambio real de la planta.

    Aqui ese filtro no hace falta porque el ExG ya separa la lona de forma
    fiable (hoja +0.82 vs lona -0.07): lo unico que hay que quitar son motas
    sueltas, y para eso basta un area minima absoluta. `area_min_px` esta
    referido a la resolucion del RGB (5280x3956), donde 3000 px es una
    fraccion despreciable del encuadre pero mayor que cualquier mota.
    """
    exg = exceso_de_verde(rgb)
    m = (exg > threshold_otsu(exg)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cierre_px, cierre_px))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)

    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    salida = np.zeros_like(m, dtype=bool)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= area_min_px:
            salida |= (lab == i)
    return salida


def rellenar_huecos_foliares(mascara, rgb, frac_fondo_max=0.02):
    """
    Rellena los huecos ENCERRADOS por la mascara que no contengan lona.

    Por que hace falta: el ExG sigue el borde de cada hoja, pero deja
    agujeros DENTRO de las hojas -- venas, reflejos puntuales, sombras
    pequenas -- que son hoja real y quedaban fuera del promedio. Medido:
    recuperarlos sube el recobrado del verde inequivoco de 66.4 % a 71.1 %.

    Por que se filtra POR COLOR y no por area, que seria lo obvio: hay dos
    tipos de hueco encerrado y solo uno es hoja.
      - vena / reflejo / sombra propia -> es hoja, hay que rellenarlo
      - claro entre dos hojas que se cruzan -> es LONA, rellenarlo
        reintroduce justo el fondo que toda la via RGB existe para evitar
    Un umbral de area no los separa: hay claros de lona pequenos y venas
    grandes. El color si -- se rellena el hueco solo si menos del
    `frac_fondo_max` de sus pixeles es azul de lona.

    Medido sobre las 24 tomas, contra un corte por area equivalente:
        por area (<=2000 px) : recobrado 70.2 %, lona 0.138 % (max 0.298)
        por color (este)     : recobrado 71.1 %, lona 0.006 % (max 0.020)
    Mejor en las dos columnas a la vez, no es un intercambio.

    NOTA: esto NO es lo que hace SAM2. SAM2 rellena TODO el interior del
    objeto planta, claros de lona incluidos (3.8 % de fondo). Aqui cada
    hueco se juzga por separado y el que es lona se deja fuera.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lona = (hsv[..., 0] >= 100) & (hsv[..., 0] <= 135) & (hsv[..., 1] > 50)

    inv = (~mascara).astype(np.uint8)
    n, etiquetas = cv2.connectedComponents(inv, connectivity=4)
    # la componente que toca el borde del encuadre es el exterior, no un hueco
    del_borde = set(np.unique(np.concatenate([etiquetas[0], etiquetas[-1],
                                              etiquetas[:, 0], etiquetas[:, -1]])))
    rellenables = [i for i in range(1, n)
                   if i not in del_borde and lona[etiquetas == i].mean() <= frac_fondo_max]
    return (mascara | np.isin(etiquetas, rellenables)) if rellenables else mascara


def crecer_por_nir(mascara, nir, rgb_ms, k=4.5, iteraciones=25):
    """
    Extiende la mascara hacia vecinos brillantes en NIR que NO sean fondo.

    ESTE PASO USA INFORMACION QUE EL RGB NO TIENE. Todo lo anterior de la
    via RGB decide con color visible, y por construccion no puede ver hoja
    que la foto RGB no percibe como verde -- hoja en sombra propia, hoja
    oscura, hoja al borde del dosel. El NIR si la ve: la vegetacion es muy
    reflectiva en 860 nm independientemente de como se vea en verde.

    POR QUE HACEN FALTA LOS DOS VETOS. El NIR solo no alcanza: la lona azul
    tambien es brillante en NIR (por eso un Otsu global sobre NIR marca como
    hoja el 37-56 % del encuadre en la Mision 1). Medido creciendo sin veto:
    el 25 % de lo que agrega es lona, y la mascara acaba con 6.9 % de fondo.
    Con veto de lona sola, la maceta se cuela (12 % de lo agregado). Con los
    dos vetos -- lona azul y maceta gris/parda, ambos del RGB registrado --
    el crecimiento solo puede avanzar sobre lo que ningun sensor llama
    fondo.

    Es crecimiento REGIONAL, no umbral global: solo avanza desde pixeles ya
    confirmados como hoja, asi que una mancha de lona brillante lejos de la
    planta nunca entra aunque pase el umbral de NIR.

    Medido sobre las 24 tomas (k=4.5, con el filtro de sombra aplicado
    DESPUES, ver mascara_desde_rgb):
        recobrado del verde inequivoco   71.1 % -> 85.5 %
        fondo dentro de la mascara       0.669 % -> 0.540 %  (BAJA)
        pureza                           98.8 % -> 95.3 %
    Sube el recobrado y baja el fondo a la vez. Los 3.5 puntos de pureza que
    se pierden son pixeles que no son verde inequivoco NI fondo: hoja oscura
    y borde de hoja, que es exactamente lo que este paso busca recuperar.

    `k` controla cuanto se relaja el umbral de NIR respecto a la mediana de
    la hoja ya confirmada (mediana - k*MAD). El crecimiento se satura solo
    hacia k=8 por el veto y la conectividad; k=4.5 es el punto conservador.
    """
    v = nir[mascara]
    v = v[np.isfinite(v)]
    if v.size == 0:
        return mascara
    mediana = np.median(v)
    mad = np.median(np.abs(v - mediana)) + 1e-9

    hsv = cv2.cvtColor(rgb_ms, cv2.COLOR_RGB2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lona = (H >= 100) & (H <= 135) & (S > 50)
    maceta = ((S < 50) & (V < 110)) | ((H < 25) & (S > 50))

    candidato = (np.nan_to_num(nir, nan=-np.inf) > mediana - k * mad) & ~(lona | maceta)

    kernel = np.ones((3, 3), np.uint8)
    salida = mascara.copy()
    for _ in range(iteraciones):
        nuevo = salida | (cv2.dilate(salida.astype(np.uint8), kernel, 1).astype(bool) & candidato)
        if nuevo.sum() == salida.sum():
            break
        salida = nuevo
    return salida


def filtro_sombra_adaptativo(mascara, nir, k=2.5):
    """
    Descarta la hoja genuinamente en sombra, en vez de un percentil fijo.

    El filtro original cortaba `NIR > percentil 15` -- por construccion tira
    el 15 % de la mascara SIEMPRE, haya sombra o no. En una toma pareja eso
    es hoja perfectamente buena descartada por definicion, y era la mayor
    perdida individual del pipeline (11 puntos de recobrado).

    Aqui el corte es absoluto respecto a la propia poblacion de hoja:
    mediana - k*MAD sobre NIR. Se usa MAD y no desviacion estandar porque
    la distribucion de NIR dentro de la hoja tiene cola (reflejos), y la SD
    se infla con ellos. Si la toma no tiene sombra, no quita casi nada.

    Medido: sube el recobrado de 62.7 % a 66.4 % con 0.00 % de lona
    incorporada -- es ganancia sin contrapartida.
    """
    v = nir[mascara]
    v = v[np.isfinite(v)]
    if v.size == 0:
        return mascara
    mediana = np.median(v)
    mad = np.median(np.abs(v - mediana)) + 1e-9
    return mascara & (np.nan_to_num(nir, nan=-np.inf) > mediana - k * mad)


_PREDICTOR_SAM2 = None


def predictor_sam2(checkpoint=None, config="configs/sam2.1/sam2.1_hiera_b+.yaml"):
    """
    Construye el predictor de SAM2 una sola vez por PROCESO y lo reutiliza.

    Reconstruir la red (leer 324 MB de pesos) en cada toma domina el tiempo
    de un lote de 24 sin aportar nada -- se cachea a nivel de modulo, no por
    llamada. Los imports de torch/sam2 quedan DENTRO de esta funcion a
    proposito: asi ningun script que solo use "espectral" o "exg" necesita
    tener torch instalado.
    """
    global _PREDICTOR_SAM2
    if _PREDICTOR_SAM2 is None:
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        if checkpoint is None:
            checkpoint = str(MODELOS / "sam2.1_hiera_base_plus.pt")
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _PREDICTOR_SAM2 = SAM2ImagePredictor(build_sam2(config, checkpoint, device=dev))
    return _PREDICTOR_SAM2


def segmentar_rgb_sam2(rgb, checkpoint=None, config="configs/sam2.1/sam2.1_hiera_b+.yaml"):
    """
    SAM 2 con prompt de CAJA, derivada del prior ExG.

    Solo caja, sin puntos: se probo con 24 puntos positivos repartidos mas 8
    negativos y el resultado era peor (score 0.27, mascara fragmentada). Con
    caja sola los scores suben a 0.89-0.98. Demasiados prompts sobre un
    objeto de borde complicado se estorban entre si.

    Devuelve el objeto planta CON los huecos entre hojas rellenos -- ver la
    nota de cabecera sobre por que eso no es lo que se quiere aqui. Medido
    en la comparativa del script 12: 3.8% de contaminacion por lona en
    promedio (rellena maceta/tierra/sombra), contra ~0% de la via ExG --
    ver evaluacion_mascaras.csv antes de usar esto para calcular indices.
    """
    prior = segmentar_rgb_exg(rgb)
    x, y, w, h = cv2.boundingRect(prior.astype(np.uint8))

    pred = predictor_sam2(checkpoint, config)
    pred.set_image(rgb)
    m, score, _ = pred.predict(box=np.array([[x, y, x + w, y + h]]),
                               multimask_output=False)
    return m[0].astype(bool), float(score[0])


# --------------------------------------------------------------------------
# PASO 11.2 - REGISTRO RGB -> MS
# --------------------------------------------------------------------------

def registrar_rgb_a_ms(rgb, banda_ms, min_inliers=25, nfeatures=6000):
    """
    Homografia que lleva coordenadas del marco MS al marco RGB.

    Se usa SIFT porque la escala entre ambas camaras es desconocida a priori
    y distinta de la razon de pixeles: metodos como ECC, que parten de la
    identidad, no convergen (se probo: ECC = 0.02, o sea nada).

    Se empareja el RGB en escala de grises contra la banda G, que es la mas
    proxima espectralmente. Se ecualiza el histograma de ambas para que la
    diferencia de respuesta radiometrica entre sensores no domine el
    descriptor.

    Devuelve (H, n_inliers). H mapea MS -> RGB, que es el sentido util:
    para llevar la mascara del RGB al marco MS se aplica warpPerspective con
    WARP_INVERSE_MAP.
    """
    def n8(x):
        lo, hi = np.percentile(x, [2, 98])
        return (np.clip((x - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype(np.uint8)

    a = cv2.equalizeHist(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    b = cv2.equalizeHist(n8(banda_ms.astype(np.float64)))

    sift = cv2.SIFT_create(nfeatures=nfeatures)
    ka, da = sift.detectAndCompute(a, None)
    kb, db = sift.detectAndCompute(b, None)
    if da is None or db is None:
        raise RuntimeError("SIFT no encontro descriptores")

    pares = cv2.BFMatcher().knnMatch(db, da, k=2)
    buenos = [x for x, y in pares if x.distance < 0.75 * y.distance]
    if len(buenos) < min_inliers:
        raise RuntimeError(f"solo {len(buenos)} correspondencias tras ratio test")

    src = np.float32([kb[x.queryIdx].pt for x in buenos]).reshape(-1, 1, 2)
    dst = np.float32([ka[x.trainIdx].pt for x in buenos]).reshape(-1, 1, 2)
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    n_inl = int(inl.sum()) if inl is not None else 0
    if H is None or n_inl < min_inliers:
        raise RuntimeError(f"registro pobre: {n_inl} inliers")
    return H, n_inl


def transferir_mascara(mascara_rgb, H, forma_ms):
    """Lleva la mascara del marco RGB al marco MS con la homografia inversa."""
    h, w = forma_ms
    m = cv2.warpPerspective(mascara_rgb.astype(np.uint8), H, (w, h),
                            flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return m.astype(bool)


# --------------------------------------------------------------------------
# PASO 11.3 - MASCARA COMPLETA
# --------------------------------------------------------------------------

def mascara_desde_rgb(carpeta, prefijo, cubo, metodo="exg",
                      pct_especular=99.5, erosion_px=7,
                      rellenar_huecos=True, sombra_adaptativa=True,
                      crecer_nir=True, k_nir=4.5,
                      k_mad=2.5, pct_sombra=15):
    """
    Mascara de hoja valida en el marco MS, partiendo del RGB.

    Se conservan los filtros de sombra propia y de reflejo especular del
    script 02, porque contestan una pregunta distinta de la de fondo: cual
    pixel de hoja es USABLE. Lo que desaparece es todo el andamiaje que
    existia solo para separar lona de hoja -- criterio CI_RE, apertura extra
    y filtro de tamano de region -- y con el, la perdida de hoja real
    desconectada que ese filtro provocaba.

    RECOBRADO -- por que los dos parametros nuevos (decima ronda). Se midio
    de donde venia la hoja que la mascara dejaba fuera, paso a paso, contra
    el verde inequivoco del RGB:

        ExG transferida ................... 84.8 %
        + erosion 7 px .................... 74.1 %   (-10.7 pts)
        + sombra por percentil fijo p15 ... 63.0 %   (-11.0 pts)
        + especular p99.5 ................. 62.7 %   ( -0.3 pts)

    Dos de esas perdidas eran evitables sin dejar entrar fondo:
      `sombra_adaptativa=True` cambia el percentil fijo por mediana-k*MAD
        -> 62.7 % a 66.4 %, con 0.00 % de lona (ver filtro_sombra_adaptativo)
      `rellenar_huecos=True` recupera venas y reflejos encerrados por hoja,
        descartando por color los claros que son lona
        -> 66.4 % a 71.1 %, con 0.006 % de lona (ver rellenar_huecos_foliares)
      `crecer_nir=True` extiende la mascara con la banda NIR, que ve hoja
        que el RGB no llama verde (sombra propia, hoja oscura, borde de
        dosel), vetando lona y maceta
        -> 71.1 % a 85.5 %, y el fondo BAJA de 0.669 % a 0.540 %
           (ver crecer_por_nir)

    La erosion NO se toco: se probo corregir el desplazamiento residual
    medido y bajarla a 3 px, y mete 4.95 % de lona sin ganar recobrado. Los
    7 px se quedan.

    Para reproducir el comportamiento anterior a la decima ronda:
        mascara_desde_rgb(..., rellenar_huecos=False, sombra_adaptativa=False,
                          crecer_nir=False)

    Devuelve (mascara, info) con las metricas de control del registro.
    """
    carpeta = Path(carpeta)
    jpgs = sorted(glob.glob(str(carpeta / "*_D.JPG")))
    if not jpgs:
        raise FileNotFoundError(f"no hay foto RGB (*_D.JPG) en {carpeta}")
    rgb = np.array(Image.open(jpgs[0]).convert("RGB"))
    banda_g = tifffile.imread(str(carpeta / f"{prefijo}_G.TIF"))

    if metodo == "sam2":
        m_rgb, score = segmentar_rgb_sam2(rgb)
    else:
        m_rgb, score = segmentar_rgb_exg(rgb), np.nan

    # se rellena en el marco RGB, donde esta el color para juzgar cada hueco
    if rellenar_huecos:
        m_rgb = rellenar_huecos_foliares(m_rgb, rgb)

    H, n_inl = registrar_rgb_a_ms(rgb, banda_g)
    m = transferir_mascara(m_rgb, H, cubo.shape[:2])

    if erosion_px:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erosion_px, erosion_px))
        m = cv2.erode(m.astype(np.uint8), k, iterations=1).astype(bool)

    NIR = cubo[..., seg.IDX["NIR"]]
    m &= np.isfinite(NIR)          # NaN de saturacion: rompen los percentiles
    if m.sum() == 0:
        raise ValueError("mascara vacia tras transferir")

    # ORDEN IMPORTANTE: crecer ANTES de filtrar sombra. Si se hace al reves,
    # el crecimiento devuelve pixeles que el filtro de sombra ya habia
    # descartado por oscuros, y se pierde el sentido del filtro. Asi, primero
    # se busca TODA la hoja y despues se descarta la radiometricamente
    # inservible.
    if crecer_nir:
        rgb_ms = cv2.warpPerspective(rgb, H, (cubo.shape[1], cubo.shape[0]),
                                     flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        m = crecer_por_nir(m, NIR, rgb_ms, k_nir) & np.isfinite(NIR)

    m = (filtro_sombra_adaptativo(m, NIR, k_mad) if sombra_adaptativa
         else m & (NIR > np.nanpercentile(NIR[m], pct_sombra)))
    brillo = np.nansum(cubo, axis=2)
    m &= brillo < np.nanpercentile(brillo[m], pct_especular)

    return m, {"px_rgb": int(m_rgb.sum()), "px_ms": int(m.sum()),
               "inliers": n_inl, "score_sam": score,
               "pct_encuadre": 100 * m.mean()}


if __name__ == "__main__":
    import pandas as pd

    PLANTAS = [f"planta_{i:02d}" for i in range(1, 9)]
    VISITAS = ["2026-07-06", "2026-07-14", "2026-07-20"]
    DATOS = rutas.DATOS

    print("=" * 68)
    print("Mascara desde RGB con transferencia al marco multiespectral")
    print("=" * 68)

    filas = []
    for planta in PLANTAS:
        for visita in VISITAS:
            carpeta = DATOS / planta / f"visita_{visita}"
            cubo = np.load(rutas.cubo(planta, visita))
            prefijo = sorted(glob.glob(str(carpeta / "*_MS_NIR.TIF")))[0]
            prefijo = Path(prefijo).name.replace("_NIR.TIF", "")
            try:
                m, info = mascara_desde_rgb(carpeta, prefijo, cubo)
            except Exception as e:
                print(f"  {planta} {visita}: ERROR -> {e}")
                continue
            m_esp = seg.mascara_hoja(cubo)
            indices = seg.calcular_indices(cubo)

            def med(mask):
                v = indices["GNDVI"][mask]
                v = v[np.isfinite(v)]
                return float(np.median(v)) if v.size else np.nan

            inter = np.logical_and(m, m_esp).sum()
            union = np.logical_or(m, m_esp).sum()
            filas.append({"planta": planta, "visita": visita,
                          "inliers": info["inliers"],
                          "px_rgb": info["px_ms"], "px_espectral": int(m_esp.sum()),
                          "razon_area": info["px_ms"] / m_esp.sum(),
                          "iou": inter / union,
                          "gndvi_rgb": med(m), "gndvi_espectral": med(m_esp)})
            print(f"  {planta} {visita}: inliers={info['inliers']:3d}  "
                  f"IoU={filas[-1]['iou']:.3f}  area x{filas[-1]['razon_area']:.2f}  "
                  f"GNDVI {filas[-1]['gndvi_espectral']:.3f} -> {filas[-1]['gndvi_rgb']:.3f}")

    df = pd.DataFrame(filas)
    df.to_csv(rutas.segmentacion("tablas") / "comparacion_mascara_rgb.csv", index=False)
    print(f"\ncomparacion_mascara_rgb.csv ({len(df)} filas)")
    print(f"  inliers de registro : min {df.inliers.min()}, mediana {int(df.inliers.median())}")
    print(f"  IoU medio con la mascara espectral : {df.iou.mean():.3f}")
    print(f"  area RGB / espectral               : x{df.razon_area.mean():.2f}")
    print(f"  cambio medio de GNDVI              : {(df.gndvi_rgb - df.gndvi_espectral).mean():+.4f}")
    print(f"  correlacion entre metodos          : r={df.gndvi_rgb.corr(df.gndvi_espectral):.3f}")
